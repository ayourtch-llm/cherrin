# `FV51MAC1` weight format

How `neutrino-2-mac.weights` is laid out. Fermion doesn't document this; see
[NOTES.md](NOTES.md) for how each part was worked out. Items are **verified**
unless they appear under "Not decoded yet".

## Container

| Bytes | Content |
|---|---|
| 0..8 | magic `FV51MAC1` |
| 8..16 | little-endian u64 JSON length |
| 16.. | JSON header |

`entries` lists 1,149 tensors as `name`, absolute `offset`, `nbytes`, numpy-style
`dtype` and `shape`. The header also has the model `config` and `attn_bits`.

## Expert matrices

Tensors per layer `LNN.moe.*`; 128 experts per layer.

- `meta`: u32 `[128, 4]` = gate/up rate, down rate, gate/up offset, down offset.
  Offsets are bytes into `gu_pay` / `dn_pay`.
- `gu_al`, `dn_al`: f16 `[128, 2304]`, one scale per output row.
- Gate/up is 2304x2304 (gate is rows 0..1152, up is 1152..2304). Down is 2304x1152.

**Rate** is bits per group of 4 weights, 4 to 8 (1 to 2 bits per weight).

### Bit stream

Each row is cut into chunks of 576 weights (4 for gate/up, 2 for down). Each chunk
is its own stream of 144 steps, `rate` bits per step, 4 weights per step.

Streams are stored in blocks of 32 rows: block = `(row / 32) * chunks + chunk`,
each `32 * 18 * rate` bytes. A block has 9 iterations of `64 * rate` bytes (16 steps
for each of the 32 rows). Within an iteration, all 32 rows' first segments come
first, then all 32 second segments, and so on:

| Rate | Segments per row |
|---|---|
| 4 | 2 x u32 |
| 5 | 2 x u32, u16 |
| 6 | 2 x u32, u32 |
| 7 | 2 x u32, u32, u16 |
| 8 | 4 x u32 |

Words are little-endian; bits are consumed from the most significant end.

### State to weights

The state is the last 16 bits read, including the current step. The stream is
tail-biting: before step 0 the state is the stream's final 16 bits. Then, in u16
arithmetic:

```
x ^= x >> 8;  x *= 0x88B5;  x ^= x >> 7;  x *= 0xDB2D;  x ^= x >> 9
row      = x & 1023
sign[i]  = bit 10 + i          (set = negative), i = 0..3
rotation = x >> 14
weight[i] = sign[i] * exp_lut_i8[row][(i + rotation) % 4] / 32
```

Multiply by `8/9` and the row scale.

`exp_cb128k` is redundant: index bits 0..10 are the table row, bits 10 and 11 the
signs of components 0 and 1, bits 12..14 the rotation.

### Input rotation

Decoded weights expect a rotated input. For an input `x` of size `n`:

```
x' = (Q kron H) * (sg * x)
```

- `sg`: `LNN.sg.gu` / `LNN.sg.dn`, signs of +1 or -1
- `Q`: `LNN.Q.gu` / `LNN.Q.dn`, orthogonal 9x9
- `H`: Sylvester-order Hadamard of size `n / 9` (256 or 128), divided by its square root

Outputs are not rotated.

## Grouped formats (attention and vocabulary)

Codes index a symmetric level table (f16 bits in `src/grouped.rs`; not standard NF4),
times one f16 scale per group. Codes run from the most negative level to the most positive.

Block layout: 32 rows interleaved, one group at a time. Block = `(row / 32) * groups + group`.
Scales are ordered by block, then row within the block.

| Bits | Group | Segments per row | Code |
|---|---|---|---|
| 3 | 128 | 16, 16, 16 bytes | two low bits packed, then a plane of high bits |
| 4 | 128 | 16, 16, 16, 16 bytes | nibbles, low first |
| 5 | 64 | 16, 16, 8 bytes | nibbles, low first, then a plane of high bits |

### Attention: `LNN.attn.{q,k,v,o,og,rel}.{pay,sc}`

Bit widths are in `attn_bits`. `og` is the output gate, `rel` the position bias projection.
Inputs use rotation `attn_in`, except `o`, which uses `o_in` (3x3 `Q`, 1024 Hadamard).

`eora_A`, `eora_B` (looped q and o) are rank-32 corrections in the **unrotated** basis: add
`A * (B * x)` to the output.

### Embedding

`tier_of_tok` picks the tier and `row_of_tok` the row. Rows here are contiguous, not interleaved.

| Tier | Tokens | Format |
|---|---|---|
| 0 | 16,384 | 4-bit, nibbles low first |
| 1 | 32,768 | 3-bit, packed from the least significant bit (no planes) |
| 2 | 150,848 | trellis rate 7, 4 streams of 126 bytes, most significant bit first, `vocab_lut_i8` |
| 3 | 58 | exact f32, unrotated |

### Output head

Rows are `t1` (32,768, 4-bit), `t2` (65,536, 3-bit), `t3` (101,696, trellis rate 8 with
`vocab_lut_i8`), then `t0` (58, exact, unrotated). `inv_perm[token]` is the token's row.
t1 to t3 use the block layouts above.

The expert table fits both vocabulary trellis tiers equally well apart from a 2.5% scale
difference. `vocab_lut_i8` was chosen by its name; the embedding's scale supports it.

## Side tensors

`side.*` are plain f16/f32 tensors with Hugging Face `transformers` names. `router_bias` is
`[24, 128]`.

## Composable LoRA cartridges (`CHRLORA1`)

Hot-swappable LoRA adapters reuse the same container layout and the unrotated attention
`eora_A` / `eora_B` low-rank path:

| Bytes | Content |
|---|---|
| 0..8 | magic `CHRLORA1` |
| 8..16 | little-endian u64 JSON length |
| 16.. | JSON header, zero-padded to 16 bytes, then 16-byte-aligned tensor payloads |

Header fields:
- `format`: `"cherrin_lora_v1"`
- `config`: `{ "rank": <int>, "alpha": <float> }` (effective header scale `alpha / rank`; defaults to `1.0` if omitted)
- `entries`: list of `<f2` (f16) or `<f4` (f32) tensors with 2D shapes.

Supported tensor names (for any subset of layers `00`..`23`):
- `LNN.attn.q.lora_A`: `[3072, r]` and `LNN.attn.q.lora_B`: `[r, 2304]`
- `LNN.attn.o.lora_A`: `[2304, r]` and `LNN.attn.o.lora_B`: `[r, 3072]`

Like `eora_A` / `eora_B`, a pair adds `(scale * A) * (B * x)` to the projection output in the
**unrotated** basis, where `scale = (alpha / rank) * cli_scale`. Note that Hugging Face PEFT
uses the opposite matrix names (`lora_A: [r, in]`, `lora_B: [out, r]`), so PEFT matrices swap
roles (`Cherrin A = PEFT B`, `Cherrin B = PEFT A`) when exporting.

At load time, odd ranks are zero-padded to a multiple of 4, weights are rounded to `f16` so CPU,
Metal, and CUDA evaluate identical values, multiple cartridges compose additively by concatenating
columns of `A` and rows of `B` onto any existing rank-32 EoRA slot, and each cartridge + effective
scale is mixed into the model's session fingerprint so saved sessions and disk prefix caches stay
isolated per adapter stack.

## Post-hoc CPU-`mmap` Engram memory cartridges (`CHRENGR1`)

Sparse N-gram keyed hidden-state memory cartridges share the same container layout while keeping
the lookup table in host RAM via `mmap` (zero GPU VRAM for the table):

| Bytes | Content |
|---|---|
| 0..8 | magic `CHRENGR1` |
| 8..16 | little-endian u64 JSON length |
| 16.. | JSON header, zero-padded to 16 bytes, then 16-byte-aligned tensor payloads |

Header fields:
- `format`: `"cherrin_engram_v1"`
- `config`:
  - `inject_run`: integer `0..=48` (`0` = input embedding, `1..=48` = after layer run `r - 1`; default `48`, right after final full-attention layer `L23`).
  - `ngram_min`, `ngram_max`: N-gram suffix range (`1..=4`, default `2..=4`).
  - `buckets`: power-of-two open-addressing hash table slot count (`PROBE_LIMIT = 8`).
  - `gate_temp`, `gate_bias`: cosine-similarity context gate parameters (default `12.0`, `-6.0`).
- `entries` (all 16-byte aligned):
  - `engram.tags`: `<u8` (`u64`) `[buckets]` — deterministic SplitMix64 N-gram hash tags (`0` = empty slot, guaranteeing exact `0.0` delta on misses).
  - `engram.keys`: `<f2` (`f16`) `[buckets, 2304]` — reference hidden-state context keys.
  - `engram.values`: `<f2` (`f16`) `[buckets, 2304]` — memory residual deltas `Δh`.

Hash function (`ngram_hash(tokens: &[u32]) -> u64`) and probing:

```text
h = (len * 0x9e3779b97f4a7c15) ^ 0xbf58476d1ce4e5b9
for t in tokens:
    h ^= u64(t) + 0x9e3779b97f4a7c15
    h  = (h ^ (h >> 30)) * 0xbf58476d1ce4e5b9
    h  = (h ^ (h >> 27)) * 0x94d049bb133111eb
    h ^= h >> 31
if h == 0: h = 1
```

Lookup probes `slot = (h + step) & (buckets - 1)` for `step in 0..8`, stopping on `tags[slot] == 0`
(miss) or `tags[slot] == h` (hit). When multiple lengths in `ngram_min..=ngram_max` hit for the
same token, their `keys` and `values` are averaged in ascending `n` order for fixed-order
determinism.

Before each batch step, the CPU looks up matching N-grams (`ngram_min..=ngram_max`) from the
`mmap`'d table using the session's rolling 3-token history and stages only the matched batch rows
into GPU memory (zero CPU<->GPU stalls mid-layer). At `inject_run`, the GPU applies:

```text
cos   = (h · k) / (sqrt(||h||^2 + 1e-12) * sqrt(||k||^2 + 1e-12))
alpha = sigmoid(clamp(cos * gate_temp + gate_bias, -40, 40))   // 1.0 if ||k||^2 <= 1e-12
h    += scale * alpha * v
```

Each cartridge + scale is mixed into the model's session fingerprint; when any Engram is active,
saved `.session` files append a 16-byte trailing footer (`[len: u32, tok0: u32, tok1: u32, tok2: u32]`,
little-endian, oldest-first, zero-padded past `len <= 3`) so continuations across batch and session
boundaries stay bit-identical while non-engram `.session` files remain byte-for-byte unchanged.

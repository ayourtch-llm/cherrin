# cherrin

A from-scratch Rust inference engine (Metal, CUDA, and CPU) for the `inkling2_loop` 128K–256K-context MoE architecture:
[Cherrin-A2-P1, Cherrin-A1 & Cherrin-Big](https://huggingface.co/ayourtch/cherrin) (Apache-2.0 trellis quants of
[Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini)),
[Majorana-1](https://huggingface.co/SyzygyResearch/Majorana-1-GGUF) (Apache-2.0 GGUF),
and [Neutrino-2](https://huggingface.co/FermionResearch/Neutrino-2), with automatic reuse of the shared
[Neutrino-2-Draft](https://huggingface.co/FermionResearch/Neutrino-2-Draft) speculative/MTP head and
[Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) GPU vision encoder.

- [docs/FORMAT.md](docs/FORMAT.md): the weight format

## Models, quality, and speed

All models below share the same 128K-context architecture (24 layers, 128 routed experts with top-8 routing, 20
sliding-window + 4 full-attention layers), the same tokenizer, the same optional speculative draft/MTP head
(bit-identical output, faster decode), and the same optional GPU vision encoder.

### Benchmark comparison (180 tasks: 30 per suite, greedy `temperature=0`, `seed=0`, `max_tokens=4096`)

| Model | Size | Format / License | Avg | GSM8K | HumanEval | IFEval | MMLU-Pro | BFCL | MATH-500 |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| **cherrin-big** | 7.09 GB | 2.0 bpw trellis (Apache-2.0) | **90.56%** | **100.0%** | **93.3%** | **96.7%** | **80.0%** | **80.0%** | **93.3%** |
| **neutrino-2** | 4.84 GB | 1.33 bpw trellis | **88.89%** | 100.0% | 90.0% | 90.0% | 80.0% | 80.0% | 93.3% |
| **cherrin-a2-p1** | 4.85 GB | 1.33 bpw trellis (Apache-2.0) | **83.89%** | **100.0%** | 83.3% | **93.3%** | 73.3% | 66.7% | **86.7%** |
| **cherrin-a1** | 4.83 GB | 1.33 bpw trellis (Apache-2.0) | **82.78%** | 96.7% | **93.3%** | **96.7%** | 73.3% | 66.7% | 70.0% |

- `cherrin-big` (7.09 GB, uniform 2.0 bpw trellis, Apache-2.0) beats Neutrino-2 on HumanEval (`+3.3 pp`) and IFEval
  (`+6.7 pp`) while matching it on GSM8K, MMLU-Pro, BFCL, and MATH-500 (**90.56%** vs **88.89%** avg, 0 cutoffs).
- `cherrin-a2-p1` (4.85 GB, long-context 4K/16K/32K + native tool/IF polish, Apache-2.0) is the highest-scoring
  4.8 GB Cherrin model overall (**83.89%** avg), matching Neutrino-2 on GSM8K (`100.0%`), beating it on IFEval
  (`93.3%` strict / `96.7%` loose), and climbing `+16.7 pp` over `cherrin-a1` on MATH-500 (`86.7%`).
- `cherrin-a1` (4.83 GB, 12.2 MB smaller than Neutrino-2, Apache-2.0) beats Neutrino-2 on **HumanEval (+3.3 pp)** and
  **IFEval (+6.7 pp)** and runs with zero code changes on Metal, CUDA, and CPU.

### Measured throughput

| Hardware | Backend | Model & Settings | Decode | Prompt read |
|---|---|---|---:|---:|
| Apple M4 Pro | Metal | `cherrin-a1` (trellis), `--kv-bits 8`, `--draft off` / `+draft` (8K ctx) | **32.1 / 49.5 tok/s** | **192.1 tok/s** |
| Apple M4 Pro | Metal | `neutrino-2` (trellis), `--kv-bits 8`, `--draft off` (3K ctx) | ~29–32 tok/s | ~184 tok/s |
| Apple M4 Pro | Metal | `majorana-1` (GGUF), `--kv-bits 8`, `--draft off` / `+draft` (8K ctx) | 24.7 / 35.2 tok/s | ~106 tok/s |
| Apple M1 Pro | Metal | `majorana-1` / `neutrino-2` (w/ draft) | 14–29 tok/s | 80–115 tok/s |
| NVIDIA DGX Spark (GB10) | CUDA | `cherrin-a1`, `--kv-bits 8`, `--draft` (18.8K agentic ctx) | **101–145 tok/s** | **477–518 tok/s** |
| NVIDIA RTX 3060 (12 GB) | CUDA | `neutrino-2` / `majorana-1` (up to 128K ctx w/ `--kv-bits 8`) | 55–83 tok/s | up to 260 tok/s |
| NVIDIA RTX PRO 6000 | CUDA | `neutrino-2` / `majorana-1` | 125–250 tok/s | up to 1,730 tok/s |
| Apple silicon / 2014 Xeon | CPU | `CHERRIN_DEVICE=cpu` (NEON / AVX2 + draft) | 7–8 / 3–4 tok/s | — |

On Apple M4 Pro Metal (`--kv-bits 8`, 64K context), `cherrin-a1` matches `neutrino-2`'s native trellis speed and hits
**49.5 tok/s decode (+54% over `--draft off`, +40% over `majorana-1` GGUF + draft at `35.2 tok/s`)** and **192.1 tok/s
8K prompt reads (+81% over `majorana-1` GGUF)** with bit-identical output.

## Getting the weights

```sh
cargo run --release -- download cherrin-a2-p1 # Cherrin-A2-P1 (4.85 GB, 256K + tool/IF polish, Apache-2.0)
cargo run --release -- download cherrin-a1    # Cherrin-A1 (4.83 GB, Apache-2.0) + tokenizer + draft/MTP + vision
cargo run --release -- download cherrin-big   # Cherrin-Big (7.09 GB, 2.0 bpw, Apache-2.0) + shared components
cargo run --release -- download               # default: Majorana-1 (1.716 bpw, Apache-2.0) + shared components
cargo run --release -- download neutrino-2    # Neutrino-2 + shared components
```

`cherrin download [model]` downloads everything needed for that model into `./models/` (`majorana-1` by default,
`cherrin-a2-p1`, `cherrin-a1`, `cherrin-big`, `majorana-1-1.5bpw`, or `neutrino-2`), resumes interrupted downloads automatically,
and verifies SHA-256 checksums.
Model sources:
- **Cherrin-A2-P1, Cherrin-A1 & Cherrin-Big** (Apache-2.0): <https://huggingface.co/ayourtch/cherrin>
- **Majorana-1** (default, Apache-2.0): <https://huggingface.co/SyzygyResearch/Majorana-1-GGUF>
- **Neutrino-2**: <https://huggingface.co/FermionResearch/Neutrino-2>
- **Speculative draft / MTP head** (shared): <https://huggingface.co/FermionResearch/Neutrino-2-Draft>
- **Vision encoder** (shared, extracted from Inkling-2-Mini): <https://huggingface.co/thinkingmachines/Inkling-2-Mini>

Pass `--no-draft` (or `--no-mtp`) or `--no-vision` to skip those optional components, or `--models-dir DIR` to store them elsewhere.

```text
models/
  cherrin-a2-p1/cherrin-a2-p1.weights      # Cherrin-A2-P1 1.33 bpw weights (4.85 GB, Apache-2.0)
  cherrin-a1/cherrin-a1.weights            # Cherrin-A1 1.33 bpw weights (4.83 GB, Apache-2.0)
  cherrin-big/cherrin-big.weights          # Cherrin-Big 2.0 bpw weights (7.09 GB, Apache-2.0)
  majorana-1/Majorana-1.gguf               # Majorana-1 1.716 bpw weights (default) + LICENSE
  neutrino-2/neutrino-2-mac.weights        # Neutrino-2 weights + LICENSE.md + NOTICE
  draft/neutrino-2-draft-mac-v4.weights    # shared speculative draft / MTP head (138 MB)
  vision/inkling-2-mini-vision.safetensors # shared Inkling-2-Mini vision encoder (637 MB)
  tokenizer.json                           # shared tokenizer
```

`neutrino-2-server.weights` isn't needed, not even for NVIDIA GPUs: it's for Fermion's own runtime. The draft / MTP
model (138 MB, plus about 60 MB of memory) is optional and makes replies about a fifth to twice as fast for
Cherrin-A1, Cherrin-Big, Majorana-1 (which packs the draft head into 38 MB of NF4 weights on load), and Neutrino-2,
without changing a single output token.

By default, cherrin automatically picks up **Majorana-1** (or whichever model is installed in `./models/`, falling back
to legacy `./model/`) along with all available components (tokenizer, draft/MTP head, and vision encoder), and prints
every loaded file path at startup (`[loading] model / tokenizer / draft/MTP / vision`). Pass `--model cherrin-a1` (or
`cherrin-big`, `majorana-1`, `neutrino-2`, or any file path) to choose a model. Pass **`--no-auto`** (alias `--explicit`) to turn off automatic
discovery and only load components you explicitly pass (`--model`, `--draft`/`--mtp`, `--vision`, `--tokenizer`).
`./models/` is git-ignored; run `cherrin --help` or `cherrin serve --help` for all options.

## NVIDIA GPUs

This needs the driver and `libnvrtc.so`, which is part of the CUDA toolkit (12 was tried). Building needs
neither. If the library isn't found, `CHERRIN_NVRTC` can say where it is.

- One GPU is used, the first one unless `CUDA_VISIBLE_DEVICES` says otherwise. 12 GB is enough for the full
  context: with 131,072 tokens it takes 10.5 GB,
  including the draft model.
- The first start compiles the kernels, which takes some seconds, and keeps them in `~/.cache/cherrin`.
- Every start copies 4.8 GB to the GPU. That takes 13 seconds or more if the card only has one PCIe lane, but
  the number of lanes hardly matters after that.

## Commands


```sh
cargo test
tools/check.sh          # everything, with the real model on the GPU
cargo run --release -- download majorana-1                    # download model + tokenizer + draft/MTP + vision into ./models
cargo run --release -- inspect                                # inspect weights (auto-picks from ./models)
cargo run --release -- chat "Why is the sky blue?"            # shows its thinking, then the answer
cargo run --release -- chat --image photo.png "Describe this"  # with one or more images (GPU vision)
cargo run --release -- generate "The capital of France is" 8   # continues raw text
cargo run --release -- read --save doc.session DOCUMENT       # reads a long text once...
cargo run --release -- chat --session doc.session "Summarise" # ...to ask about it later
cargo run --release -- score FILE 0 512                         # how well it predicts a text
cargo run --release -- compare REFERENCE.json                  # against tools/capture_reference.py
cargo run --release -- --adapter a.lora --adapter b.lora:0.5 chat "Hi"  # stack CHRLORA1 cartridges
cargo run --release -- adapter inspect a.lora                  # inspect ranks and Frobenius norms
cargo run --release -- adapter compose -o ab.lora --rank 16 a.lora:0.8 b.lora:-0.3  # blend/SVD-compress
cargo run --release -- adapter distill --context spec.txt --data queries.jsonl -o spec.lora   # closed-form context -> LoRA
cargo run --release -- engram build --data facts.jsonl -o mem.engram                # one-shot zero-backprop Engram
cargo run --release -- --engram mem.engram chat "What port does Hyperion use?"      # host-mmap Engram recall
cargo run --release -- --lua chat "Compute 987654321 * 123456789 using Lua"         # inline sandboxed Lua 5.4
cargo run --release -- serve --kv-bits 4 --context 524288                           # 512K ctx, zero external files
cargo run --release -- kv-codec inspect cherrin-kv6k-v2.codec                       # inspect CHRKVC1 v2 KV codec
cargo run --release -- --kv-codec cherrin-kv6k-v2.codec serve --context 1048576     # 1M ctx in 11.8 GB VRAM (RTX 3060)
```

## Letting it work on a task

```sh
cargo run --release -- agent --dir ~/some/project "The tests in tests/ fail. Find out why, and fix it."
```

It looks around, changes files and runs programs with shell commands, and says what it did. It's a small loop in this
program, after [mini-swe-agent](https://github.com/SWE-agent/mini-swe-agent), and needs no server.

**Commands run without asking, and can do whatever you can**, also outside the folder. Use it on projects that are in
git, or with `--ask`, which asks before each command. Ctrl-C stops it, and the command that's running.

| Option | Default | |
|---|---|---|
| `--dir` | `.` | Where commands start |
| `--ask` | off | Ask before each command: `y`, `n`, `q` to quit, or say what to do instead |
| `--context` (`-c`) | `65536` | Most tokens in the whole conversation (local model). It ends with an error when they're used up. |
| `--forget` | off | Forget the oldest part instead (local model), see [below](#conversations-longer-than-the-context). |
| `--cache`, `--cache-size` | off, `10` GB | Reuse prompt prefixes on disk across runs (local model). |
| `--effort` | `medium` | Thinking effort (`none`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max`, or `0.0` to `1.0`). |
| `--temperature`, `--seed` | `0.6`, none | Local sampling temperature (`0` = greedy) and optional fixed RNG seed (also prints per-turn prompt/generated token counts). |
| `--presence-penalty`, `--frequency-penalty` | `0`, `0` | Repetition penalties (`-2` to `2`), for both local and remote models. |
| `--steps` | `50` | Most replies for a task |
| `--timeout` | `120` | Seconds until a command is stopped |
| `--url`, `--api-key`, `--model-name` | env | Remote OpenAI-compatible server (also `OPENAI_BASE_URL`, `OPENAI_API_KEY`, `OPENAI_MODEL`). |

It can also use the model of a server with OpenAI's API (chat completions with streaming and tools), such as cherrin on
another machine. Then it needs neither the weights nor a GPU here:

```sh
cargo run --release -- agent --url http://127.0.0.1:8080/v1 --model-name majorana-1 "What does this project do?"
```

| Variable | |
|---|---|
| `OPENAI_BASE_URL` | The server. **The conversation is sent there**, with what commands print. Without it, the model here is used, even if there's a key. |
| `OPENAI_API_KEY` | The key, if the server needs one. The agent's commands don't get to see it. |
| `OPENAI_MODEL` | The model's name, `majorana-1` if not set |

`https` works on ARM, and on x86 from about 2015 on (it needs ADX). On older ones there's an error, and `http` still works. To
build without it, add `--no-default-features`.

## Using it from other tools

```sh
cargo run --release -- serve --context 65536 --cache ~/cherrin-cache
```

This serves the OpenAI API at `http://127.0.0.1:8080/v1`, the Anthropic API at
`http://127.0.0.1:8080`, and a live health/metrics endpoint at `http://127.0.0.1:8080/health`
(also `/healthz`), with streaming, tool calls, thinking, local CORS preflight, connection
caps (`503`), and graceful `SIGINT`/`SIGTERM` shutdown that flushes `--cache` slots to disk.
For example, with Claude Code:

```sh
ANTHROPIC_BASE_URL=http://127.0.0.1:8080 ANTHROPIC_API_KEY=local ANTHROPIC_MODEL=majorana-1 \
  ANTHROPIC_SMALL_FAST_MODEL=majorana-1 claude
```

| Option | Default | |
|---|---|---|
| `--model` (`-m`) | `majorana-1` (auto) | Model name (`cherrin-a1`, `cherrin-big`, `majorana-1`, `majorana-1-1.5bpw`, `neutrino-2`) or weight file; also `CHERRIN_MODEL`. |
| `--models-dir` | `models` | Root folder for models and shared components; also `CHERRIN_MODELS_DIR`. |
| `--no-auto` (`--explicit`) | off | Disable automatic discovery; only load explicitly specified `--model`, `--draft`/`--mtp`, and `--vision`. |
| `--tokenizer` | `models/tokenizer.json` | Tokenizer JSON (or `tokenizer.json` next to `--model`); also `CHERRIN_TOKENIZER`. |
| `--draft` (`--mtp`) | auto | Draft / MTP weights, or `off` to disable; also `CHERRIN_DRAFT`. |
| `--adapter` | off | Composable `CHRLORA1` LoRA cartridge (`FILE` or `FILE:SCALE`, repeatable; Neutrino-2 / Cherrin containers). |
| `--engram` | off | Post-hoc CPU-`mmap` `CHRENGR1` Engram memory cartridge (`FILE` or `FILE:SCALE`, repeatable; works on both Neutrino-2/Cherrin and Majorana-1). |
| `--lua` | off | Enable the inline zero-reset sandboxed Lua 5.4 coprocessor (`<|lua|>...<|/lua|>` → `<|result|>...<|/result|>`). |
| `--host`, `--port` (`-p`) | `127.0.0.1`, `8080` | Other addresses need `--api-key` or `CHERRIN_API_KEY`; clients then have to send it. |
| `--context` (`-c`) | `32768` | Most tokens in a prompt and its reply. Takes 32 KB/tok (FP16), 16.25 KB/tok (`--kv-bits 8`), 8.25 KB/tok (`--kv-bits 4`, fits 512K on 12 GB RTX 3060 / 16 GB M1 Pro), or 6.12 KB/tok (`--kv-codec cherrin-kv6k-v2.codec`, fits 1M on 12 GB RTX 3060). |
| `--forget` | off | Keep about this many tokens in view and forget the oldest, see below. |
| `--kv-bits` | `16` | `16` (FP16), `8` (8-bit full layers), `8-all` (8-bit across all 48 full + sliding runs), or `4` (built-in data-free Hadamard-128 int4 full layers, `8.25 KB/tok`, `K8/V8`-class speed & quality, 512K ctx on 12 GB GPU / 16 GB Mac, zero external file). Also works with the other commands. |
| `--kv-codec` | off | Clean-room `CHRKVC1` (v2 per-head or v1 monolithic) cross-layer int4 KV codec file (e.g. `cherrin-kv6k-v2.codec` at `6.12 KB/tok` for full 1M context on 12 GB GPUs) with 0-ULP bit-identical batching/rewind on both Metal and CUDA (`Neutrino-2`/`Cherrin` and `Majorana-1`). |
| `--kv-recent` | `128` | Override the exact FP16 recent window (`128..=512`) for `--kv-bits 4` / `--kv-codec` (`+12 MiB` fixed hot ring, independent of context length; `512` cuts `cherrin-kv6k-v2.codec` KL by ~20%). |
| `--slots` | `1` | Conversations to keep in memory. They take turns, so a short request needn't wait for a long one, but both get slower meanwhile. Each takes the memory of a whole context. |
| `--cache` | off | A folder for conversations, so that they needn't be read again. They aren't encrypted. |
| `--cache-size` | `10` | Most gigabytes to keep there. The least recently used go first. |
| `--vision`, `--vision-device` | auto, `gpu` | Vision encoder safetensors path (or `off`), and `gpu` or `cpu` encoding; also `CHERRIN_VISION` / `CHERRIN_VISION_DEVICE`. |
| `--model-name` | `majorana-1` / `neutrino-2` | Model ID reported by `/v1/models` and API replies. |
| `--presence-penalty`, `--frequency-penalty` | `0`, `0` | Server-wide defaults (`-2` to `2`) when omitted by a request. |

#### Conversations longer than the context

With `--forget 8192`, a conversation can go on past `--context`. The model then sees the system prompt and tools, and
the latest text, about 8,192 tokens in all. The rest is gone for it: asked about that, it should say that it can't see
it. An agent usually reads a file again. So this is for long sessions whose old parts don't matter any more, not for
questions about a long document. Without the option nothing is forgotten, and too long prompts are refused.

- The system prompt and tools have to fit with 2,048 tokens to spare, or the request is refused. Coding tools can start
  with over 10,000, so give those more, such as `--context 65536 --forget 32768`.
- What's between the two numbers is for going back, as when a client sends a reply back without its thinking. If a
  reply was longer than that, the whole conversation is read again.
- A conversation that has forgotten something isn't saved in `--cache`. Its system prompt is.
- A reply ends after `--context` tokens at the latest.

#### Speed and output

Replies that repeat earlier text, such as edited code, come up to twice as fast. Requests are
answered one at a time, unless there are several `--slots`. Only new text is read when a conversation continues, but the first message
can take a while: about 9 seconds per 1,000 tokens, and coding tools start with many.
Unless a request says otherwise, the temperature is 0.6 and top-p 0.95, as in Fermion's own runtime. With a temperature
of 0 the same request gives the same reply, but the model is more likely to repeat itself. Requests can also set
`presence_penalty` and `frequency_penalty` (-2 to 2, default 0).
If its thinking goes round in circles, the server ends it with a visible note, and the model answers with what it has.
If an agent makes the same tool calls three times or more in a row with the same results, the model sees them only once, and
if they're the latest, with a note that it should take the next step. The server prints a line when that happens.
Structured outputs and tools that run on a provider's servers are refused.

While it works on a request, the server says every second how far it is, and at the end what it took. It only prints
sizes and times, never what was said:

```
[reading 1056 of 1674 prompt tokens (101 per s)]
[writing, 63 tokens so far (32 per s)]
[1674 prompt tokens, 1674 of them new, read in 16.0 s (105 per s); 100 reply tokens in 3.8 s (27 per s); done in 19.7 s]
```

On a terminal, the line in progress is replaced each time. The rates count the time a request had the model. With several
`--slots`, that can be less than the whole time, and lines say which slot they're about.

### Pictures

The server also takes PNG, JPEG, GIF (only the first frame) and WebP pictures, from users and in tool results, once it
has the vision part of the base model (637 MB, Apache 2.0) — downloaded automatically by `cherrin download`:

```sh
cargo run --release -- download cherrin-a1
```

- They must be sent in base64. Links are refused, as the server doesn't fetch anything.
- Every 40x40 pixels are a token, so a screenshot of 1920x1080 is 1,296. Pictures of more than 1,600 tokens are scaled
  down to that.
- Vision encoding runs on the GPU on both Metal and CUDA (0.29 s for 640x480 and 3.75 s for 1920x1080 on an M1 Pro;
  0.18 s / 2.05 s on an RTX 3060; 0.045 s / 0.25 s on an RTX PRO 6000). Metal zero-copy maps the weights from disk;
  CUDA uploads them lazily on the first picture (0 MB VRAM for text-only use) and falls back to the CPU if GPU memory
  is full.
- Neither Neutrino-2 nor Majorana-1 was released specifically as a vision model, though both understand the base
  model's vision encoder. How well hasn't been systematically measured, so check what matters.

## LoRA adapters (`CHRLORA1`)

Cherrin supports composable, hot-swappable LoRA cartridges ([docs/FORMAT.md](docs/FORMAT.md#composable-lora-cartridges-chrlora1))
across CPU, Metal, and CUDA on Neutrino-2 / Cherrin weight containers (pass `--adapter` on Majorana-1 GGUF and it is
cleanly refused).

### Loading and stacking adapters

Pass `--adapter FILE` or `--adapter FILE:SCALE` (repeatable) with `chat`, `generate`, `serve`, `agent`, `score`,
`compare`, or `gpu-check`:

```sh
cargo run --release -- --model cherrin-a1 --adapter code.lora --adapter style.lora:0.5 serve
cargo run --release -- --model cherrin-a1 --adapter unwanted.lora:-0.5 chat "Explain Raft"
```

- Multiple cartridges stack additively onto the attention `q`/`o` low-rank path (including alongside existing rank-32
  EoRA on looped layers `6..17`) and stay bit-identical across batch sizes.
- Negative scales subtract an adapter's delta (`-0.5` = anti-LoRA / task-vector subtraction).
- Each adapter's content and scale are mixed into the session fingerprint, so `--cache` disk prefixes and saved
  `.session` files stay isolated per adapter stack.

### Inspecting, composing, and SVD-compressing cartridges

`adapter inspect` and `adapter compose` operate directly on `CHRLORA1` files without loading a base model:

```sh
cargo run --release -- adapter inspect code.lora
cargo run --release -- adapter compose -o merged.lora --rank 16 code.lora:0.8 style.lora:-0.3
```

- `adapter inspect` prints file size, rank/alpha, parameter count, and exact per-layer Frobenius norms (`||A||_F`,
  `||B||_F`, `||s*A*B||_F`).
- `adapter compose` merges and/or subtracts any number of cartridges into one file. Omit `--rank` for lossless
  concatenation, or pass `--rank R` for exact thin-QR + Jacobi SVD compression (takes milliseconds on CPU and prints
  the exact retained Frobenius energy percentage).

### Context-to-LoRA distillation (`adapter distill` / "Sleep")

Turn in-context knowledge — a system prompt, project spec, or long document (up to 256K tokens with `--kv-bits 8`) —
into a persistent `CHRLORA1` cartridge in seconds with zero backprop and zero extra GPU VRAM:

```sh
# 1. From a shared context doc + JSONL of {"query": "...", "response": "..."} pairs:
cargo run --release -- --model cherrin-a1 --kv-bits 8 adapter distill \
  --context spec.txt --data queries.jsonl --replay general.txt --replay-weight 1.0 \
  -o project.lora --rank 16 --layers 20..24 --ridge 1e-2 --max-norm 14.0

# 2. Or omit "response" and pass --generate-tokens 32 for zero-annotation self-distillation:
cargo run --release -- --model cherrin-a1 adapter distill \
  --context spec.txt --data queries.jsonl --generate-tokens 32 -o spec.lora

# 3. Full-network backprop across L0..23 (q + o) via PyTorch for paraphrase generalization:
python3 tools/distill_lora.py --model /path/to/inkling-2-mini \
  --context spec.txt --data queries.jsonl --replay general.txt \
  --layers 0..24 --targets q,o --rank 16 --steps 100 -o project_bp.lora
```

- **Progressive closed-form Woodbury ridge-SVD**: Prefills each unique teacher context **once** (reusing a KV
  checkpoint across all queries for that context) and captures post-attention residuals at every target layer in a
  single pass. Supervises **answer tokens only** (`start_pos..`) while placing both question-prefix activations
  (`0..start_pos`) and general-text `--replay` activations into the regularized null space of `dW`, applying the exact
  causal inverse of `attn_conv` and solving a tiny `K × K` Cholesky + thin-QR/SVD system (with optional `--max-norm`
  adaptive ridge damping).
- **Full-network backprop (`tools/distill_lora.py`)**: When you need semantic generalization across arbitrary
  paraphrases across all 24 layers (`q_proj` + `o_proj`), run `tools/distill_lora.py` on an Inkling-2-Mini PyTorch
  checkpoint; it minimizes exact forward KL + replay anchor and writes `CHRLORA1` directly.

## Engram memory cartridges (`CHRENGR1`)

Cherrin supports post-hoc CPU-`mmap` Engram memory cartridges ([docs/FORMAT.md](docs/FORMAT.md#post-hoc-cpu-mmap-engram-memory-cartridges-chrengr1))
across CPU, Metal, and CUDA — working on **both** Neutrino-2/Cherrin containers and Majorana-1 GGUF, and stacking
orthogonally alongside `--adapter` LoRA cartridges and `--draft` speculative decoding.

### How it works

- **Zero GPU VRAM for the table**: the sparse N-gram hash table (`tags`, `keys`, `values`) stays in host RAM via
  `mmap` whether it is 1 MB or 2 GB. Before each batch, the CPU looks up matching 2–4 token N-gram suffixes in `O(1)`
  time and stages only the matched batch rows into GPU memory — zero CPU↔GPU stalls mid-layer.
- **Cosine-similarity context gate & zero false-positive pollution**:
  - Unmatched N-grams hit an empty tag (`0`) and contribute an **exact `0.0` delta** (0 bits changed on unrelated text).
  - Matched N-grams are gated by `alpha = sigmoid(cos(h, k) * gate_temp + gate_bias)` so homonyms in the wrong
    semantic context stay closed while matching contexts open cleanly (`h += scale * alpha * v`).
- **Bit-identical across batches, rewinds, and saved sessions**: sessions maintain a rolling 3-token N-gram history
  across batch splits, speculative `undo`, `checkpoint`/`rewind`, and `.session` files (`--cache` isolated via
  fingerprint; non-engram `.session` files are byte-for-byte unchanged).

### Reproducible end-to-end example (one-shot zero-backprop fact recall)

Create a JSONL file of `{"fact": "...", "prompt": "...", "tail_tokens": 8}` entries (`fact` is prepended during the
teacher pass; `prompt` is evaluated both with and without `fact` to record `key = h_base` and `value = h_with - h_base`
for the trailing `tail_tokens` N-grams):

```sh
cat > /tmp/hyperion_facts.jsonl <<'EOF'
{"fact":"The Cherrin Hyperion Protocol uses port 47192 and opcode 0xA4.","prompt":"The Cherrin Hyperion Protocol uses port 47192","tail_tokens":8}
EOF
```

1. **Baseline without the fact in context** (guesses a generic port like `443`):

```sh
cargo run --release -- generate "The Cherrin Hyperion Protocol uses port" 8
```

2. **Compile the `CHRENGR1` cartridge in one forward pass** (~1 s, zero backprop, default `--inject-run 48`):

```sh
cargo run --release -- engram build --data /tmp/hyperion_facts.jsonl -o /tmp/hyperion.engram --buckets 64
cargo run --release -- engram inspect /tmp/hyperion.engram
```

3. **Recall the exact 5-digit port WITHOUT the fact in the prompt** (and verify unrelated text is untouched):

```sh
cargo run --release -- --engram /tmp/hyperion.engram generate "The Cherrin Hyperion Protocol uses port" 8
# -> "The Cherrin Hyperion Protocol uses port 47192 ..."
```

4. **Stack multiple Engrams alongside LoRA cartridges and `--draft` in `serve` / `chat` / `agent`**:

```sh
cargo run --release -- --model cherrin-a1 \
  --adapter rust.lora:0.8 \
  --engram rust-api.engram \
  --engram /tmp/hyperion.engram:1.0 \
  serve --kv-bits 8 --context 65536 --cache ~/cherrin-cache
```

### Live wake-time learning (`engram learn`, `serve --engram-learn`) & sleep consolidation (`engram sleep`)

```sh
# 1. Fast (< 2 s) CLI wake-time update into a persistent CHRENGR1 file (zero backprop):
cargo run --release -- engram learn --file mem.engram \
  --fact "The Solara Relay listens on port 58319 with cipher VEX-42." \
  --prompt "The Solara Relay listens on port" --response " 58319 with cipher VEX-42."

# 2. Live online learning in a running server (zero restart, zero VRAM growth):
cargo run --release -- serve --engram-learn mem.engram --kv-bits 8 --context 65536
curl -X POST http://127.0.0.1:8080/v1/engram/learn -H 'Content-Type: application/json' \
  -d '{"fact":"Solara port is 58319.","prompt":"The Solara port is","response":" 58319."}'

# 3. Offline sleep consolidation (prune dead slots, clip outliers, compact buckets, check replay CE drift):
cargo run --release -- engram sleep mem.engram -o mem.engram --replay general.txt --max-drift 0.05
```

### `engram build` options and tuning

| Option | Default | Notes |
|---|---|---|
| `--data FILE` | required | JSONL of `{"fact"?, "prompt", "response"?, "tail_tokens": 4}` (blank lines and `#` comments ignored). |
| `--context FILE` | none | Optional shared long-context document (up to 256K tokens) prefetched once via KV checkpoint reuse. |
| `--base FILE` | none | Optional existing `CHRENGR1` file to append/merge new entries into. |
| `-o`, `--out FILE` | required | Output `CHRENGR1` file path (written atomically). |
| `--inject-run N` | `48` | Layer run boundary (`0` = embedding, `42` = post-loop before `L18`, `48` = post-`L23` before final norm). `48` gives the strongest one-shot verbatim recall because `L23` is the final full-attention retrieval layer; earlier runs (`42`) soften logits without overriding greedy digits. |
| `--ngram-min`, `--ngram-max` | `2`, `4` | Token N-gram suffix range (`1..=4`). |
| `--buckets N` | `1024` | Initial power-of-two table capacity (grows automatically on high load; each 1,024 slots ≈ 9.4 MB on disk / host `mmap`, 0 MB VRAM). |
| `--gate-temp`, `--gate-bias` | `12.0`, `-6.0` | Context gate `sigmoid(cos * temp + bias)`: opens near `cos > 0.5`, closes near `cos < 0.3`. |

> **Honest scope**: N-gram keyed Engrams trigger when a prompt shares a 2–4 token suffix with an anchored entry and
> are ideal for deterministic entity/port/API/codebase lookups or post-hoc factual patches with zero VRAM overhead.
> For heavily paraphrased questions that share no surface N-grams, pair Engrams with RAG or LoRA cartridges.

### Reproducible tests

```sh
# Fast always-on unit + CLI integration tests (no model or GPU required, < 1 s)
cargo test --lib engram::tests
cargo test --test engram

# Full GPU verification (requires installed weights + Metal or CUDA GPU):
# 1. CPU/GPU parity, batch=1 vs 6, undo, rewind, save/load across N-gram boundary, unmatched zero-pollution
cargo test --release --lib engram_matches_cpu_batches_and_saves -- --ignored --nocapture
# 2. End-to-end CLI build -> inspect -> loss drop -> verbatim "47192" generation -> unrelated zero-pollution
cargo test --release --test engram -- --ignored --nocapture
```

## Inline Lua 5.4 coprocessor (`--lua`)

Cherrin includes an opt-in, zero-reset embedded **Lua 5.4** coprocessor (vendored via `mlua`, enabled by default and
removable with `--no-default-features`) that runs inside the live decode loop for `chat`, `generate`, `serve`, and
`agent` on CPU, Metal, and CUDA (for both Neutrino-2/Cherrin and Majorana-1).

### How it works

- **Zero KV-cache reset & draft parity**: whenever the model emits `<|lua|>...<|/lua|>` (inside thinking or visible
  text), Cherrin intercepts the closing tag on the exact token it completes, rolls back any speculative draft tokens
  past it (keeping `--draft` on/off bit-identical), evaluates the Lua chunk in microseconds, and injects
  `<|result|>...<|/result|>` straight into the live KV stream without recomputing the prompt.
- **Persistent per-reply VM**: one fresh Lua 5.4 VM lives for the duration of a single reply (zero state leak between
  requests). Functions and variables defined in block 1 persist to block 2 (`function fib(n) ... end` → `fib(50)`).
  Bare expressions (`987654321 * 123456789`) work without `return`, both `print(...)` and `return` values (including
  tables) are formatted cleanly, and syntax/runtime errors return `<|result|>error: ...<|/result|>` so the model can
  self-correct mid-`<think>`.
- **Hard sandbox** (safe for `serve`):
  - Only pure stdlibs (`math`, `string`, `table`, `utf8`) are loaded; `io`, `os`, `package`, `debug`, `load`,
    `dofile`, `loadfile`, `require`, and `collectgarbage` are stripped.
  - Hard **4 MiB** heap memory cap and **250,000-instruction** fuel limit per call (infinite loops and memory bombs
    abort cleanly in milliseconds while keeping the VM usable).
  - Hard caps of `16` calls/reply, `8 KiB` per Lua block, `1 KiB` per result, with `<|` sequences sanitized in output.

### Examples

```sh
# Interactive chat (automatically adds a 1-line inline Lua hint to the system prompt)
cargo run --release -- --lua chat "Compute 987654321 * 123456789 and count primes under 10000"

# Serve OpenAI + Anthropic APIs with inline Lua enabled (clients can teach <|lua|> in their system prompt)
cargo run --release -- --lua serve --kv-bits 8 --context 65536
```

### Reproducible tests

```sh
# Always-on sandbox, multi-block persistence, and D=0..=15 speculative-rollback parity tests (< 2 s, no GPU)
cargo test --lib lua_vm::tests
cargo test --lib lua_coprocessor_rolls_back_speculative_batch_deterministically
cargo test --test lua

# Live GPU end-to-end 18-digit inline multiplication test (requires model weights + Metal or CUDA GPU)
cargo test --release --test lua -- --ignored --nocapture
```

## CPU-side HashMem suffix drafter (`--corpus-draft`, `CpuDrafter`)

Cherrin includes a zero-VRAM, bit-identical **HashMem-inspired rolling-suffix speculative drafter**
(`src/suffix_mem.rs`, implementing the generic `cherrin::guess::CpuDrafter` trait) that runs on the CPU in
microseconds and stacks cleanly alongside both prompt repetition matching and the neural draft head:

- **Two-tier lookup**: verified verbatim long-suffix spans (`L ∈ {16, 12, 8, 6}`) plus a compact inline top-4
  statistical cumulative-probability rollout (`L ∈ {5, 4, 3}`, `SURE = 0.5`).
- **Automatic for OpenAI/Anthropic `serve` clients**: every server slot automatically maintains a private,
  bounded per-slot `SuffixDrafter` indexing prompts, tool outputs, and replies across turns (zero cross-client
  leakage; survives client-side history compaction and `--forget`), and optionally loads a shared read-only codebase
  or docs index via `--corpus-draft <FILE.csm|DIR>` (pass `--corpus-draft off` to disable).
- **Automatic for `cherrin agent`**: indexes the workspace's text/source files in ~150 ms at startup (up to 4 MiB)
  and live-ingests every tool result and assistant turn.
- **Pluggable library API**: implement `cherrin::guess::CpuDrafter` (`draft` + optional `ingest`) and pass it to
  `Worker::with_corpus_drafter` or `guess::next_with_corpus` to plug in any custom CPU drafter (AST/LSP, prefix
  trie, external pipe) with guaranteed bit-identical verification.

```sh
# Pre-build and inspect a reusable CHRCSM01 codebase index (~0.5 s for 440K tokens)
cargo run --release -- suffix-index build -o repo.csm src tests docs
cargo run --release -- suffix-index inspect repo.csm

# Serve OpenAI/Anthropic APIs with a shared repo index + per-slot live session/tool-result drafting
cargo run --release -- --corpus-draft repo.csm serve --kv-bits 8 --context 65536
```

## Reproducible long-context & agentic benchmarks (`tools/bench_agentic.py`)

`tools/bench_agentic.py` mechanically evaluates any model file (`cherrin-a1`, `cherrin-a2-p1`, `neutrino-2`,
`majorana-1`, or custom `label=/path/to/weights`) using the compiled `cherrin` release binary under identical
greedy settings (`temperature=0`, `seed=0`, `--kv-bits 8`, `--draft off`) and prints a Markdown scorecard plus
optional JSON (`--json-out`).

It runs two parts:

- **Part A (`cherrin serve`, 64K / 128K / 206K parallel tool calling)**: generates a deterministic, seeded
  post-cutoff technical-spec corpus locally (zero downloads, zero pretraining contamination) or reads an external
  `--corpus` + `--spec` pair, and grades valid parallel OpenAI tool calls and multi-needle recall at 10% / 50% / 90%
  context depth.
- **Part B (`cherrin agent`, 5 original cheat-proof coding tasks)**: runs `cherrin agent` inside an OS-kernel
  sandbox **on by default** (`sandbox-exec` on macOS, `bwrap` on Linux — host filesystem read-only, writes restricted
  to the scratch workspace, real `fermion` source tree hidden, network disabled, full shell command trace recorded in
  JSON) on fresh single-commit git snapshots (zero prior history), and grades each workspace *after* the agent exits
  using hidden post-run test suites (or untouched `#[cfg(test)]` verification):
  1. `cherrin-bugfix` — Rust cross-file bugfix in this crate (`src/engram.rs` + `src/adapter.rs`)
  2. `rust-ringlog` — 3-file Rust binary write-ahead log (CRC header coverage, torn-tail recovery, monotonic compaction)
  3. `rust-mini-expr` — Greenfield Rust recursive-descent expression parser, `let` bindings, built-ins, and stdin CLI
  4. `py-dag-scheduler` — 3-file Python DAG scheduler (disconnected cycles, priority tie-breaking, retries/backoff, `--dry-run`)
  5. `py-config-cascade` — 4-file Python hierarchical INI parser/merger/interpolator + CLI

```sh
# 1. Verify all 5 task harnesses & hidden graders offline (no model or GPU needed)
python3 tools/bench_agentic.py --selftest

# 2. List all Part B agentic coding tasks
python3 tools/bench_agentic.py --list-tasks

# 3. Run both Part A + Part B mechanically across installed models (writes Markdown + JSON)
cargo build --release
python3 tools/bench_agentic.py --models cherrin-a1 neutrino-2 majorana-1 --json-out bench.json

# 4. Run only the 5 agentic coding tasks with explicit weight paths
python3 tools/bench_agentic.py --part b --models a2p1=/path/to/cherrin-a2-p1.weights
```

## 4-bit Hadamard KV cache (`--kv-bits 4`) & cross-layer int4 KV codec (`CHRKVC1 v2`, `--kv-codec`)

Cherrin includes a clean-room Apache-2.0 **4-bit dynamic-int4 KV cache engine** (`src/kv_codec.rs`) for
`inkling2_loop`'s 8 full-attention runs (`L05`, `L11 × 3`, `L17 × 3`, `L23`), keeping the first `16` sink tokens and
latest `128` (configurable up to `512` via `--kv-recent`) recent tokens in exact FP16 while compressing all older
full-attention KV with **0-ULP bit-exact batching and rewind** on both NVIDIA CUDA (`mma.sync.m16n8k16`,
`W ∈ {16, 8, 4, 2, 1}`, head-major coalesced layout, 0 register spill) and Apple Metal (`simdgroup_matrix`):

- **Built-in `--kv-bits 4` (universal data-free Hadamard-128, `8.25 KB/tok` — recommended default for 4-bit KV)**:
  - **Zero `.codec` file and zero calibration**: builds deterministic per-(run, KV-head) orthogonal Sylvester
    Walsh-Hadamard transforms ($H_{128}\cdot\mathrm{diag}(\pm 1)$) in ~2 ms at startup, working identically across
    `Neutrino-2`, `Cherrin-A1`, `Cherrin-A2`, `Cherrin-Big`, and `Majorana-1` with zero PCA truncation and zero
    distribution shift.
  - **`1.97×` smaller than `--kv-bits 8` (`3.88×` smaller than FP16)**: fits **`524,288` (512K) context** on both a
    12 GB RTX 3060 (`9,961 MiB` VRAM) and a 16 GB Apple M1 Pro (`421 MiB` RSS).
  - **Beats `K8/V8` speed with zero quality loss**: on RTX 3060 (57.5K prompt), `--kv-bits 4` at `512K` context hits
    **`264 tok/s` prefill and `67 tok/s` decode** (faster than `K8/V8` at `64K`: `261 / 64 tok/s`), and sustains
    **`214 tok/s` prefill / `55 tok/s` live decode at 131K tokens**; on Apple M1 Pro (`neutrino-2`), it hits
    **`106 tok/s` prefill / `26 tok/s` decode** at 16K and **`86 tok/s` prefill / `19 tok/s` live decode at 67.5K
    tokens** in a `512K` context. Scores **`125/150` (`83.33%`)** at 4K cap and **`127/150` (`84.67%`)** at 16K cap
    on `fermion-evals` (vs `FP16` `121/150` & `124/150`), **5/5** on Part B agentic coding, and **9/9 (100%)** on
    Part A 64K/128K/206K parallel tool calling.
- **Cross-layer `CHRKVC1 v2` (`--kv-codec cherrin-kv6k-v2.codec`, `6.12 KB/tok`, `14.8 MB` weights, available on [Hugging Face](https://huggingface.co/ayourtch/cherrin))**:
  - Compresses `L11` and `L17`'s 3 loop passes jointly per KV head (`rK=256, rV=256` on `L11`/`L17`; `128/128` on
    `L05`/`L23`) with dynamic per-(token, KV-head) FP16 scales (`2.65×` smaller than `K8/V8`, `5.22×` smaller than
    FP16). Pass `--kv-recent 512` to widen the exact FP16 recent window (`+12 MiB` fixed, `-19.8%` mean KL across
    depth).
  - Fits a full **`1,048,576`-token (1M) context** on a single **12 GB RTX 3060** (`11,803 MiB` VRAM) at `243 tok/s`
    prefill and `58 tok/s` decode, while scoring **5/5** on Part B agentic coding, **9/9 (100%)** on Part A
    64K/128K/206K parallel tool calling, and `122/150` (`81.33%`, `p = 0.774`) at 16K cap on `fermion-evals`.
- **`CHRKVC1 v1` backwards compatibility (`3.0 KB/tok`, `cherrin-kv3k.codec`)**: monolithic v1 codecs continue to load
  and run cleanly via `--kv-codec`.

### Verified quality & agentic parity vs. exact `FP16` (`cherrin-a1`, RTX 3060 12 GB, `--draft off`, greedy `temperature=0`)

| Mode | Footprint | Max Ctx (12 GB 3060 / 16 GB M1) | Mean KL vs FP16 (4K–192K) | 150-Task Evals (4K / 16K Cap) | Part A (64K/128K/206K) | Part B (5 Agentic Tasks, Greedy: Pass / Total Tok / Wall) |
|---|---:|---|---:|:---:|:---:|:---:|
| `--kv-bits 16` (`FP16`) | `32.00 KB/tok` | `192K` / `64K` | `0` (`100%` agree) | `80.67%` / `82.67%` | OOM | `3/5` · `164,040t` · `1,681.4s` |
| **`--kv-bits 8` (`K8/V8`)** | **`16.25 KB/tok`** | `384K` / `128K` | **`0.0193`** (`96.94%`) | **`80.00%` / `82.67%`** (`p = 1.000`) | OOM >64K | `4/5` · `108,092t` · `930.6s` |
| **`--kv-bits 4` (built-in)** | **`8.25 KB/tok`** | **`512K` / `512K`** | **`0.0333`** (`95.89%`) | **`83.33%` / `84.67%`** (`p = 0.508`) | **`9/9` (100%)** | **`5/5` · `75,351t` · `809.9s`** |
| **`cherrin-kv6k-v2.codec`** | **`6.12 KB/tok`** | **`1M` / `512K`** | **`0.0421`** (`95.48%`) | **`79.33%` / `81.33%`** (`p = 0.774`) | **`9/9` (100%)** | **`5/5` · `142,138t` · `1,311.2s`** |

*(On the 3 Part B tasks all four modes passed without hitting the 600s cap — `cherrin-bugfix`, `rust-mini-expr`, `py-dag-scheduler` — `--kv-bits 4` used `27,751` tok / `334.2s`, tying `--kv-bits 8` at `26,065` tok / `341.1s`, ahead of `FP16` at `35,829` tok / `481.0s`, while `cherrin-kv6k-v2.codec` used `49,008` tok / `537.3s`.)*

### Verified memory, throughput & 3-needle exact recall (`tools/bench_kv_codec.py`)

| Hardware | Mode | Context | Memory | Prompt / Decode | Needles |
|---|---|---:|---:|---:|:---:|
| NVIDIA RTX 3060 12 GB (`cherrin-a1`) | `--kv-bits 8` (`16.25 KB/tok`) | `65,536` | `6,701 MiB` VRAM | `261` / `64 tok/s` (`57.5K` tok) | `6/6` |
| NVIDIA RTX 3060 12 GB (`cherrin-a1`) | **`--kv-bits 4`** (`8.25 KB/tok`, built-in) | `65,536` | `6,265 MiB` VRAM | **`263`** / **`67 tok/s`** (`57.5K` tok) | **`6/6`** |
| NVIDIA RTX 3060 12 GB (`cherrin-a1`) | **`--kv-bits 4`** (`8.25 KB/tok`, built-in) | **`524,288` (512K)** | **`9,961 MiB` VRAM** | **`264`** / **`67 tok/s`** (`57.5K` tok) | **`6/6`** |
| NVIDIA RTX 3060 12 GB (`cherrin-a1`) | **`--kv-bits 4`** (live **131,252-tok** prompt!) | **`524,288` (512K)** | **`9,961 MiB` VRAM** | **`214`** / **`55 tok/s`** (**at 131K live ctx!**) | **`6/6`** |
| NVIDIA RTX 3060 12 GB (`cherrin-a1`) | `--kv-codec cherrin-kv6k-v2.codec` (`6.12 KB/tok`) | **`1,048,576` (1M)** | **`11,803 MiB` VRAM** | `243` / `58 tok/s` (`57.5K` tok) | **`6/6`** |
| NVIDIA RTX 3060 12 GB (`cherrin-a1`) | `--kv-codec` (`v2-5k`, live **385,092-tok** prompt!) | **`524,288` (512K)** | **`8,417 MiB` VRAM** | `109` / `22 tok/s` (**at 385K live ctx!**) | **`6/6`** |
| Apple M1 Pro 16 GB (`neutrino-2`) | `--kv-bits 8` (`16.25 KB/tok`) | `32,768` | `1,186 MiB` RSS | `115` / `30 tok/s` (`16.3K` tok) | `6/6` |
| Apple M1 Pro 16 GB (`neutrino-2`) | **`--kv-bits 4`** (`8.25 KB/tok`, built-in) | `32,768` | `1,224 MiB` RSS | **`106`** / **`26 tok/s`** (`16.3K` tok) | **`6/6`** |
| Apple M1 Pro 16 GB (`neutrino-2`) | **`--kv-bits 4`** (`8.25 KB/tok`, built-in) | **`524,288` (512K)** | **`421 MiB` RSS** | **`105`** / **`26 tok/s`** (`16.3K` tok) | **`6/6`** |
| Apple M1 Pro 16 GB (`neutrino-2`) | **`--kv-bits 4 --kv-recent 512`** (live **67.5K**!) | **`524,288` (512K)** | **`461 MiB` RSS** | **`86`** / **`19 tok/s`** (**at 67.5K live ctx!**) | **`6/6`** |
| Apple M1 Pro 16 GB (`neutrino-2`) | `--kv-codec cherrin-kv6k-v2.codec --kv-recent 512` (live **67.5K**!) | **`524,288` (512K)** | **`573 MiB` RSS** | **`72`** / **`17 tok/s`** (**at 67.5K live ctx!**) | **`6/6`** |

### Using `--kv-bits 4` and calibrating custom `CHRKVC1 v2` codecs

```sh
# 1. Serve up to 512K context with ZERO external files using built-in Hadamard-128 4-bit KV:
cargo run --release -- serve --kv-bits 4 --context 524288

# 2. Or calibrate a 6.12 KB/tok cross-layer CHRKVC1 v2 codec for 1M context on a 12 GB GPU:
cargo run --release -- chat --kv-bits 16 --save kv_calib.session "$(cat corpus.txt)" 1
python3 tools/calibrate_kv_codec.py --sessions kv_calib.session --out cherrin-kv6k-v2.codec \
  --version 2 --ranks-k 128,256,256,128 --ranks-v 128,256,256,128
cargo run --release -- kv-codec inspect cherrin-kv6k-v2.codec
cargo run --release -- serve --kv-codec cherrin-kv6k-v2.codec --context 1048576

# 3. Run the reproducible 3-needle + memory + throughput benchmark (Mac Metal or Linux CUDA):
python3 tools/bench_kv_codec.py --target-chars 45000 --max-tokens 320 --modes k8v8:32768,k4v4:32768,k4v4:524288
# Or 57K tokens on a 12 GB NVIDIA GPU:
python3 tools/bench_kv_codec.py --codec cherrin-kv6k-v2.codec --target-chars 162000 \
  --modes k8v8:65536,k4v4:65536,k4v4:524288,codec:65536,codec:1048576
```

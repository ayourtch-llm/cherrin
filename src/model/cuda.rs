//! The forward pass on an NVIDIA GPU. Kernels of a batch are queued in order; experts are picked on the
//! GPU, and only batches of several tokens come back to the CPU to group them.
//!
//! Mirrors the CPU version in the parent module, which is the reference for tests.

use std::{
    borrow::Cow,
    cell::{Cell, RefCell},
    ops::Range,
};

use half::f16;

pub use super::gpu_common::{Comparison, KvFormat, MAX_BATCH, MAX_UNDO};
use super::{
    gpu_common::*,
    pieces::{PIECE, Pieces},
    *,
};
use crate::cuda::{
    Address, Buffer, Copies, Gpu, Job, Kernel, MUL_THREADS, Multiplier, NARROW, Table, WIDE_BLOCK, WIDE_LEAST, WIDTHS,
};
use crate::{
    container::DRAFT_FORMAT,
    gguf::Gguf,
    majorana::TrellisWeight,
    pick::{Candidate, near},
    trellis::LANES,
};

#[path = "saved.rs"]
mod saved;
pub use saved::Checkpoint;
#[path = "cuda_draft.rs"]
mod draft;
use draft::{Draft, DraftSession};

/// Threads in most blocks, as in the kernels.
const THREADS: usize = 256;
const WARPS: usize = MUL_THREADS / LANES;
/// Warps that share the attention over earlier tokens, for each key and value head.
const FULL_SPLITS: usize = 64;
const SLIDING_SPLITS: usize = 16;
/// Lists of pieces for the kernels. Each serves the splits that read the same pieces, 8 tokens of each per split.
const LISTS: usize = FULL_SPLITS * 8 / PIECE;
/// Tokens that share the message gates' weights when blending.
const BLEND_WIDTHS: [usize; 2] = [8, 1];
/// Tokens that share one pass over the keys and values.
const ATTEND_WIDTHS: [usize; 3] = [4, 2, 1];
const PICKS: usize = MAX_BATCH * TOP_K;
/// Words for a run's tasks, and then their picks. Filling up tasks adds less than 8 for each expert.
const TASKS_LEN: usize = 2 * PICKS + 8 * EXPERTS;
/// Up to this many tokens, experts aren't grouped.
const UNGROUPED: usize = 3;
/// Most tokens in a shortlist, as in the kernels, and how many are copied before knowing if there are more.
const NEAREST: usize = 4096;
const FIRST_NEAREST: usize = 256;
/// Full layers' capacity is a multiple of this.
const CHUNK_KEYS: usize = 128;

// Parameter blocks, matching the structs in cherrin.cu.

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct RotationAt {
    signs: Address,
    q: Address,
    blocks: u32,
    size: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Mix {
    states: [Address; MAX_STATES],
    query: Address,
    down: Address,
    message_low: Address,
    low: Address,
    scale: Address,
    norm: Address,
    rotation: RotationAt,
    out: Address,
    rotated: Address,
    count: u32,
    gated: u32,
}

#[repr(C)]
struct PrepareMessages {
    states: [Address; 2],
    query: Address,
    down: Address,
    messages: Address,
    lows: Address,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Blend {
    x: Address,
    message: Address,
    low: Address,
    forget: Address,
    gain: Address,
}

#[repr(C)]
struct Blends {
    blend: [Blend; 3],
    first: u32,
    unused: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct LowRankAt {
    a: Address,
    /// Where `b * x` goes. Zero if there's no correction.
    z: Address,
    /// Combined rank (multiple of 4), or 0 if there's no correction.
    rank: u32,
    unused: u32,
}

#[repr(C)]
struct PrepareQ {
    q: Address,
    rel: Address,
    q_scale: Address,
    rel_scale: Address,
    low: LowRankAt,
    q_out: Address,
    rel_out: Address,
    log_scale_floor: f32,
    position: u32,
}

#[repr(C)]
struct PrepareKv {
    raw: Address,
    input: Address,
    conv: ConvAt,
    history: History,
    cache: Address,
    scales: Address,
    dynamic: u32,
    is_key: u32,
    tokens: u32,
    small: u32,
    saved: u32,
    first_entry: u32,
    boundary: u32,
    next_entry: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ConvAt {
    weight: Address,
    /// Projects the input to the taps of a dynamic convolution. Zero for fixed ones.
    project: Address,
}

/// The last three convolution inputs before this batch, and where to save the last ones for the next.
#[repr(C)]
#[derive(Clone, Copy)]
struct History {
    last: Address,
    next: Address,
}

#[repr(C)]
struct PrepareHeads {
    q: PrepareQ,
    kv: [PrepareKv; 2],
}

#[repr(C)]
struct Attend {
    q: Address,
    rel: Address,
    sinks: Address,
    gate: Address,
    profiles: Address,
    keys: Address,
    values: Address,
    key_scales: Address,
    value_scales: Address,
    scores: Address,
    sums: Address,
    out: Address,
    capacity: u32,
    position: u32,
    window: u32,
    splits: u32,
    first: u32,
    list_len: u32,
    lists: Address,
}

#[repr(C)]
struct Rotate {
    input: Address,
    rotation: RotationAt,
    rotated: Address,
}

#[repr(C)]
struct FinishAttention {
    raw: Address,
    low: LowRankAt,
    conv: Address,
    history: History,
    hidden: Address,
    out: Address,
    tokens: u32,
    saved: u32,
}

#[repr(C)]
struct Router {
    logits: Address,
    bias: Address,
    experts: Address,
    weights: Address,
}

#[repr(C)]
struct ExpertMul {
    payload: Address,
    lut: Address,
    table: Address,
    scales: Address,
    x: Address,
    out: Address,
    tasks: Address,
    users: Address,
    experts: Address,
    count: u32,
    part: u32,
    chunks: u32,
    x_stride: u32,
}

#[repr(C)]
struct FinishLogits {
    rows: [Address; 4],
    starts: [u32; 5],
    tokens: u32,
    row_of_token: Address,
    out: Address,
}

#[repr(C)]
struct Shortlist {
    logits: Address,
    out: Address,
    tokens: u32,
    margin: f32,
}

#[repr(C)]
struct FinishMlp {
    parts: Address,
    weights: Address,
    conv: Address,
    history: History,
    residual: Address,
    out: Address,
    tokens: u32,
    saved: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct MajoranaWeightAt {
    codes: Address,
    desc: Address,
    gamma: Address,
    signs: Address,
    scale: Address,
    rbs: Address,
    io_scale: Address,
    head_rs: Address,
    m: u32,
    n: u32,
    n_part: u32,
    rot_in: u32,
    rot_out: u32,
    rbs_groups: u32,
}

#[repr(C)]
struct MajoranaRotIn {
    w: MajoranaWeightAt,
    x: Address,
    xr: Address,
    experts: Address,
    x_per_token: u32,
    blk: u32,
}

#[repr(C)]
struct MajoranaMm {
    w: MajoranaWeightAt,
    lut: Address,
    xr: Address,
    z: Address,
    out: Address,
    tasks: Address,
    users: Address,
    experts: Address,
    first: u32,
    count: u32,
    is_moe: u32,
    total_items: u32,
}

#[repr(C)]
struct MajoranaAttn5 {
    w: [MajoranaWeightAt; 5],
    x: [Address; 5],
    xr: [Address; 5],
    z: [Address; 5],
    out: [Address; 5],
    lut: Address,
    first: u32,
    count: u32,
    total_items: u32,
    unused: u32,
}

#[repr(C)]
struct MajoranaRotOut {
    w: MajoranaWeightAt,
    z: Address,
    out: Address,
    experts: Address,
    blk: u32,
    unused1: u32,
}

#[repr(C)]
struct MajoranaMoeMid {
    gu: MajoranaWeightAt,
    dn: MajoranaWeightAt,
    z_gu: Address,
    xr_dn: Address,
    experts: Address,
}

#[repr(C)]
struct VisionGemm {
    w: Address,
    b: Address,
    x: Address,
    out: Address,
    m: u32,
    n: u32,
    k: u32,
    flags: u32,
}

#[repr(C)]
struct VisionNorm {
    w: Address,
    b: Address,
    x: Address,
    out: Address,
    rows: u32,
    width: u32,
}

#[repr(C)]
struct VisionRope {
    q: Address,
    k: Address,
    angles: Address,
    rows: u32,
    unused: u32,
}

#[repr(C)]
struct VisionAttend {
    q: Address,
    k: Address,
    v: Address,
    out: Address,
    rows: u32,
    unused: u32,
}

#[repr(C)]
struct VisionAddScaled {
    gamma: Address,
    more: Address,
    x: Address,
    count: u32,
    width: u32,
}

struct MajoranaLayerAt {
    /// q, rel, out_gate, k, v, o
    attn: [MajoranaWeightAt; 6],
    attn5_hash: bool,
    o_hash: bool,
    gate_up: MajoranaWeightAt,
    down: MajoranaWeightAt,
}

struct MajoranaGpu {
    lut: Address,
    layers: Vec<MajoranaLayerAt>,
    head_tiers: [MajoranaWeightAt; 3],
    head_hash: [bool; 3],
    head_dense_rows: usize,
    _trellis: Buffer,
}

enum Source<'a> {
    Neutrino(&'a Model<'a>),
    Majorana(&'a majorana::MajoranaModel<'a>),
}

impl Source<'_> {
    fn vocab_len(&self) -> usize {
        match self {
            Self::Neutrino(m) => m.head.row_of_token.len(),
            Self::Majorana(m) => m.head.row_of_token.len(),
        }
    }

    fn head_rows(&self) -> [usize; 4] {
        match self {
            Self::Neutrino(m) => std::array::from_fn(|n| match m.head.tiers.get(n) {
                Some(tier) => tier.rows(),
                None => m.head.special.len() / HIDDEN,
            }),
            Self::Majorana(m) => std::array::from_fn(|n| match m.head.tiers.get(n) {
                Some(tier) => tier.rows_total(),
                None => m.head.dense.len() / HIDDEN + 1,
            }),
        }
    }

    fn is_majorana(&self) -> bool {
        matches!(self, Self::Majorana(_))
    }

    fn layer_full(&self, i: usize) -> bool {
        match self {
            Self::Neutrino(m) => m.layers[i].full,
            Self::Majorana(m) => m.layers[i].full,
        }
    }

    fn log_scale_floor(&self, i: usize) -> f32 {
        match self {
            Self::Neutrino(m) => m.layers[i].log_scale_floor,
            Self::Majorana(m) => m.layers[i].log_scale_floor,
        }
    }
}

/// Streams raw Majorana trellis byte slices into one 16-byte-aligned GPU buffer without duplicating them on the host.
struct TrellisArena {
    buf: Buffer,
    offset: usize,
}

impl TrellisArena {
    fn size_weight(w: &TrellisWeight, head_rs_len: usize) -> usize {
        let mut sz = 0usize;
        let mut add = |n: usize| sz += n.next_multiple_of(16);
        add(w.codes.len());
        add(w.desc.len() * 8 * 4);
        add(w.gamma_raw.len());
        add(w.signs.len());
        add(w.scale.len() * 4);
        if let Some((rbs, _)) = &w.rbs {
            add(rbs.len() * 4);
        }
        if let Some(io) = &w.io_scale {
            add(io.len() * 4);
        }
        if head_rs_len > 0 {
            add(head_rs_len * 4);
        }
        sz
    }

    fn new(gpu: &Gpu, bytes: usize) -> Result<Self> {
        Ok(Self {
            buf: gpu
                .allocate(bytes.max(16))
                .context("the weights don't fit on the GPU")?,
            offset: 0,
        })
    }

    fn put_bytes(&mut self, bytes: &[u8]) -> Result<Address> {
        let at = self.buf.address() + self.offset as u64;
        self.buf.write(self.offset, bytes)?;
        self.offset += bytes.len().next_multiple_of(16);
        Ok(at)
    }

    fn put_f32(&mut self, xs: &[f32]) -> Result<Address> {
        let at = self.buf.address() + self.offset as u64;
        self.buf.write(self.offset, xs)?;
        self.offset += (xs.len() * 4).next_multiple_of(16);
        Ok(at)
    }

    fn put_i32(&mut self, xs: &[i32]) -> Result<Address> {
        let words: Vec<u32> = xs.iter().map(|&v| v as u32).collect();
        let at = self.buf.address() + self.offset as u64;
        self.buf.write(self.offset, &words)?;
        self.offset += (words.len() * 4).next_multiple_of(16);
        Ok(at)
    }

    fn put_weight(&mut self, w: &TrellisWeight, head_rs: Option<&[f32]>) -> Result<MajoranaWeightAt> {
        ensure!(
            (w.cols / 16).is_multiple_of(4),
            "Majorana matrix column tile count {} must be divisible by 4",
            w.cols / 16
        );
        for d in &w.desc {
            ensure!(
                d[0] == crate::majorana::KIND_NVFP4 || (d[2] as u32).is_multiple_of(2),
                "Majorana trellis word_off {} must be 4-byte aligned",
                d[2]
            );
        }
        let codes = self.put_bytes(w.codes)?;
        let desc_flat: Vec<i32> = w.desc.iter().flat_map(|d| *d).collect();
        let desc = self.put_i32(&desc_flat)?;
        let gamma = self.put_bytes(w.gamma_raw)?;
        let signs = self.put_bytes(w.signs)?;
        let scale = self.put_f32(&w.scale)?;
        let (rbs, rbs_groups) = match &w.rbs {
            Some((vals, groups)) => (self.put_f32(vals)?, *groups as u32),
            None => (0, 0),
        };
        let io_scale = match &w.io_scale {
            Some(vals) => self.put_f32(vals)?,
            None => 0,
        };
        let head_rs = match head_rs {
            Some(vals) => self.put_f32(vals)?,
            None => 0,
        };
        Ok(MajoranaWeightAt {
            codes,
            desc,
            gamma,
            signs,
            scale,
            rbs,
            io_scale,
            head_rs,
            m: w.rows_per_part as u32,
            n: w.cols as u32,
            n_part: w.n_part as u32,
            rot_in: w.rot_in as u32,
            rot_out: w.rot_out as u32,
            rbs_groups,
        })
    }
}

/// Small weights, gathered into one buffer. Positions become addresses once it's uploaded, so the buffer
/// is allocated first, with more than enough room.
struct Weights {
    base: Address,
    words: Vec<u32>,
}

impl Weights {
    fn add(&mut self, x: &[f32]) -> Address {
        self.add_words(x.iter().map(|x| x.to_bits()))
    }

    /// Store as f16, for tensors that are f16 in the file as well.
    fn add_half(&mut self, x: &[f32]) -> Result<Address> {
        ensure!(
            x.len().is_multiple_of(2) && x.iter().all(|&x| f16::from_f32(x).to_f32() == x),
            "weights that should be f16 aren't"
        );
        let bits = |x: f32| u32::from(f16::from_f32(x).to_bits());
        Ok(self.add_words(x.chunks_exact(2).map(|x| bits(x[0]) | bits(x[1]) << 16)))
    }

    /// Store as f16, rounding from f32 (for GGUF weights stored in f32 that run in f16 kernels).
    fn add_half_rounded(&mut self, x: &[f32]) -> Result<Address> {
        ensure!(x.len().is_multiple_of(2), "half weight count must be even");
        let bits = |x: f32| u32::from(f16::from_f32(x).to_bits());
        Ok(self.add_words(x.chunks_exact(2).map(|x| bits(x[0]) | bits(x[1]) << 16)))
    }

    fn add_words(&mut self, words: impl Iterator<Item = u32>) -> Address {
        let at = self.base + self.words.len() as u64 * 4;
        self.words.extend(words);
        self.words.resize(self.words.len().next_multiple_of(16), 0);
        at
    }

    fn rotation(&mut self, r: &Rotation) -> RotationAt {
        RotationAt {
            signs: self.add(&r.signs),
            q: self.add(&r.q),
            blocks: r.n as u32,
            size: (r.signs.len() / r.n) as u32,
        }
    }

    /// Where `a` and `b` are, and their combined rank, if there is a correction.
    fn low_rank(&mut self, low: &Option<LowRank>) -> Result<Option<(Address, Address, u32)>> {
        let low = low.as_ref();
        low.map(|low| Ok((self.add_half(&low.a)?, self.add_half(&low.b)?, low.rank as u32)))
            .transpose()
    }

    fn conv(&mut self, conv: &Conv) -> ConvAt {
        match conv {
            Conv::Fixed(weight) => ConvAt {
                weight: self.add(weight),
                project: 0,
            },
            Conv::Dynamic { fixed, project } => ConvAt {
                weight: self.add(fixed),
                project: self.add(project),
            },
        }
    }
}

/// Where a layer's weights are.
struct LayerAt {
    /// Scales of q, rel, out gate, k, v and o.
    scales: [Address; 6],
    q_low: Option<(Address, Address, u32)>,
    o_low: Option<(Address, Address, u32)>,
    attn_rotation: RotationAt,
    o_rotation: RotationAt,
    q_scale: Address,
    rel_scale: Address,
    profiles: Address,
    sink: Address,
    k_conv: ConvAt,
    v_conv: ConvAt,
    attn_conv: Address,
    mlp_conv: Address,
    input_norms: Vec<Address>,
    mlp_norm: Address,
    attn_input: Vec<Address>,
    mlp_input: Address,
    router: Address,
    router_bias: Address,
    gate_up_rotation: RotationAt,
    down_rotation: RotationAt,
    /// Payload and scales for gate/up and down.
    experts: [(Address, Address); 2],
}

/// Positions in the activations, in floats. Except for history, each has room for a whole batch.
struct Layout {
    embedding: u32,
    /// Hidden state and attention residual after each layer run.
    hidden: Vec<u32>,
    residual: Vec<u32>,
    /// Per run: keys, values, attention and MLP convolution inputs of the last tokens,
    /// newest first. There are two copies, used in turn.
    history: Vec<[[u32; 2]; 4]>,
    inputs: [u32; 3],
    rotated_inputs: [u32; 3],
    messages: u32,
    message_lows: u32,
    /// Gate inner vectors for query, key, value and MLP.
    gate_lows: [u32; 4],
    /// What normalizes each of those inputs.
    gate_scales: [u32; 4],
    /// Inner vectors of the q and o corrections.
    q_low: u32,
    o_low: u32,
    router: u32,
    /// Outputs of q, rel, out gate, k, v and o.
    raw: [u32; 6],
    q: u32,
    rel: u32,
    sinks: u32,
    /// Attention results before the splits are combined.
    scores: u32,
    sums: u32,
    attended: u32,
    rotated_o: u32,
    mlp: u32,
    rotated_mlp: u32,
    gate_up: u32,
    rotated_down: u32,
    down: u32,
    /// Weights of the picked experts, for each run.
    expert_weights: u32,
    last: u32,
    /// Scores of the output layer's rows, by tier and then for special tokens.
    rows: [u32; 4],
    logits: u32,
    /// For each token: the length of its shortlist, an unused word, then pairs of token and score.
    nearest: u32,
    /// Scratch buffers for Majorana-1 rotated inputs and pre-FWHT outputs (zero for Neutrino-2).
    majorana_xr: u32,
    majorana_z: u32,
    floats: usize,
}

struct Kernels {
    mix_inputs: Kernel,
    prepare_messages: Kernel,
    project_gates: Kernel,
    /// By width.
    blend_messages: [Kernel; BLEND_WIDTHS.len()],
    prepare_heads: Kernel,
    /// By format, then width.
    /// By per-layer precision (16-bit, 8-bit), then width.
    attend: [[Kernel; ATTEND_WIDTHS.len()]; 2],
    finish_attend: Kernel,
    rotate_attended: Kernel,
    finish_attention: Kernel,
    route: Kernel,
    /// By width.
    expert_mul: [Kernel; WIDTHS.len()],
    activate_experts: Kernel,
    finish_mlp: Kernel,
    finish_logits: Kernel,
    shortlist: Kernel,
    majorana_rotate_in: Kernel,
    majorana_mm: [Kernel; WIDTHS.len()],
    majorana_hash_mm: [Kernel; WIDTHS.len()],
    majorana_rotate_out: Kernel,
    majorana_moe_mid: Kernel,
    majorana_attn5_rot_in: Kernel,
    majorana_attn5_mm: [Kernel; WIDTHS.len()],
    majorana_attn5_rot_out: Kernel,
    vision_gemm: Kernel,
    vision_layernorm: Kernel,
    vision_rope: Kernel,
    vision_attend: Kernel,
    vision_add_scaled: Kernel,
    apply_engram: Kernel,
    kv_codec_encode: Kernel,
    kv_codec_fold_q: Kernel,
    kv_codec_attend_2k: Kernel,
    kv_codec_attend_4k: Kernel,
    kv_codec_finish: Kernel,
    kv_codec2_encode: Kernel,
    kv_codec2_fold_q: Kernel,
    kv_codec2_attend_w16_r128: Kernel,
    kv_codec2_attend_w8_r128: Kernel,
    kv_codec2_attend_w4_r128: Kernel,
    kv_codec2_attend_w2_r128: Kernel,
    kv_codec2_attend_w1_r128: Kernel,
    kv_codec2_attend_w8: Kernel,
    kv_codec2_attend_w4: Kernel,
    kv_codec2_attend_w2: Kernel,
    kv_codec2_attend_w1: Kernel,
}

const KVC_SPLITS: usize = 16;
const KVC_CHUNK: usize = 8;
const KVC2_CHUNK: usize = 16;

#[repr(C)]
struct KvCodecEncode {
    enc: Address,
    bias: Address,
    cache_k: [Address; 3],
    cache_v: [Address; 3],
    codes: Address,
    rank: u32,
    n_runs: u32,
    start_pos: u32,
    sinks: u32,
    count: u32,
    _pad: u32,
}

#[repr(C)]
struct KvCodecFoldQ {
    q: Address,
    wk: Address,
    mu_k: Address,
    q_tilde: Address,
    b_mean: Address,
    first_tok: u32,
    rank: u32,
    chunk: u32,
    _pad: u32,
}

#[repr(C)]
struct KvCodecAttend {
    rel: Address,
    profiles: Address,
    codes: Address,
    q_tilde: Address,
    b_mean: Address,
    scores: Address,
    sums: Address,
    first_tok: u32,
    position: u32,
    sinks: u32,
    recent: u32,
    rank: u32,
    total_rows: u32,
}

#[repr(C)]
struct KvCodecFinish {
    q: Address,
    rel: Address,
    sinks_act: Address,
    gate: Address,
    profiles: Address,
    cache_k: Address,
    cache_v: Address,
    wv: Address,
    mu_v: Address,
    scores: Address,
    sums: Address,
    out: Address,
    first_tok: u32,
    position: u32,
    sinks: u32,
    recent: u32,
    rank: u32,
}

#[repr(C)]
struct KvCodec2Encode {
    enc_k: Address,
    bias_k: Address,
    enc_v: Address,
    bias_v: Address,
    cache_k: [Address; 3],
    cache_v: [Address; 3],
    code_k: Address,
    code_v: Address,
    scale_k: Address,
    scale_v: Address,
    rank_k: u32,
    rank_v: u32,
    n_runs: u32,
    start_pos: u32,
    sinks: u32,
    pos_stride: u32,
}

#[repr(C)]
struct KvCodec2FoldQ {
    q: Address,
    wk: Address,
    mu_k: Address,
    q_tilde: Address,
    b_mean: Address,
    first_tok: u32,
    rank_k: u32,
}

#[repr(C)]
struct KvCodec2Attend {
    rel: Address,
    profiles: Address,
    code_k: Address,
    code_v: Address,
    scale_k: Address,
    scale_v: Address,
    q_tilde: Address,
    b_mean: Address,
    scores: Address,
    sums: Address,
    first_tok: u32,
    tok_in_chunk: u32,
    position: u32,
    sinks: u32,
    recent: u32,
    rank_k: u32,
    rank_v: u32,
    pos_stride: u32,
}

struct CudaKvCodecGroup {
    enc: Address,
    bias: Address,
    enc_v: Address,
    bias_v: Address,
    rank: usize,
    rank_k: usize,
    rank_v: usize,
    runs: Vec<usize>,
}

struct CudaKvCodecRun {
    group: usize,
    rank: usize,
    rank_k: usize,
    rank_v: usize,
    wk: Address,
    wv: Address,
    mu_k: Address,
    mu_v: Address,
}

struct CudaKvCodec {
    version: u32,
    sinks: usize,
    recent: usize,
    max_rank: usize,
    hot_capacity: usize,
    _halves: Buffer,
    _floats: Buffer,
    groups: Vec<CudaKvCodecGroup>,
    runs: [CudaKvCodecRun; crate::kv_codec::FULL_RUNS_COUNT],
}

struct CudaKvCodecSession {
    codes: Vec<Buffer>,
    /// v2 byte offsets within each group's `codes` buffer: `(code_v_off, scale_k_off, scale_v_off)`.
    v2_offs: Vec<(u64, u64, u64)>,
    _scratch: Buffer,
    q_tilde: Address,
    b_mean: Address,
    scores: Address,
    sums: Address,
}

#[repr(C)]
struct ApplyEngram {
    hidden: Address,
    key: Address,
    value: Address,
    mask: Address,
    gate_temp: f32,
    gate_bias: f32,
}

/// The model with its weights on the GPU.
pub struct GpuModel<'a> {
    /// For new sessions.
    pub kv_format: KvFormat,
    /// For new sessions: how many tokens full layers keep in view at most, if they are to forget the rest.
    pub forget: Option<usize>,
    /// Tells saved sessions of different weights apart.
    fingerprint: u64,
    model: Source<'a>,
    majorana: Option<MajoranaGpu>,
    gpu: Gpu,
    multiplier: Multiplier<'a>,
    kernels: Kernels,
    layers: Vec<LayerAt>,
    /// The message gates' matrices, by message.
    gate_down: Address,
    gate_forget: Address,
    gate_gain: Address,
    message_input: Address,
    final_input: Address,
    final_norm: Address,
    head_rotation: RotationAt,
    head_scales: Vec<Address>,
    /// Output rows of special tokens.
    special: Address,
    row_of_token: Buffer,
    /// Only used through the addresses above, and for in-place LoRA updates.
    weights: Buffer,
    expert_table: Buffer,
    layout: Layout,
    draft: Option<Draft<'a>>,
    /// Lazily uploaded BF16 vision weights (`(host_ptr, byte_len, buffer)`), so text-only use pays zero VRAM.
    vision_weights: RefCell<Option<(usize, usize, Buffer)>>,
    vision_cpu_noted: Cell<bool>,
    engrams: Vec<(crate::engram::EngramSource<'a>, f32)>,
    kv_codec: Option<CudaKvCodec>,
}

/// Everything remembered about the tokens seen so far, in GPU memory.
pub struct GpuSession {
    position: usize,
    /// Batches so far, which says which copy of the convolution history is current.
    batches: usize,
    /// How many tokens of the last batch were undone, and how many more could be.
    undone: usize,
    undoable: usize,
    context: usize,
    /// Tokens seen by sliding layers.
    window: usize,
    kv_format: KvFormat,
    activations: Buffer,
    cache: Buffer,
    /// Start and capacity of each run's keys and values. Starts count f16 values.
    cache_at: Vec<(u32, u32)>,
    /// The experts picked in each run.
    experts: Buffer,
    /// Tasks for the expert kernels, then the picks they're for.
    tasks: Buffer,
    /// Which pieces of the text full layers still keep, and where. The same for all of them.
    pieces: Pieces,
    /// The same for the kernels, if anything can be forgotten.
    lists: Option<Buffer>,
    pictures: Pictures,
    draft: Option<DraftSession>,
    /// Staging buffer for attached CPU-`mmap` Engram lookups (allocated only when engrams are attached).
    engram_buf: Option<Buffer>,
    /// Trailing token IDs for bit-identical N-gram lookups across batches, `undo`, and checkpoints.
    recent_tokens: crate::engram::TokenTape,
    /// Packed int4 full-attention code bank + scratch buffer when `--kv-codec` is active.
    kv_codec: Option<CudaKvCodecSession>,
}

impl GpuSession {
    /// Get ready to read a picture whose first token will be at a position. `vectors` come from
    /// [`Vision::encode`](crate::vision::Vision::encode).
    pub fn show(&mut self, at: usize, ids: Vec<u32>, vectors: Vec<f32>) -> Result<()> {
        self.pictures.add(self.position, at, ids, vectors)
    }

    pub fn position(&self) -> usize {
        self.position
    }

    pub fn kv_format(&self) -> KvFormat {
        self.kv_format
    }

    pub(super) fn has_kv_codec(&self) -> bool {
        self.kv_codec.is_some()
    }

    pub(super) fn cache_run(&self, run: usize) -> (usize, usize, usize) {
        let (start, capacity) = self.cache_at[run];
        (0, start as usize, capacity as usize)
    }

    pub(super) fn cache_buffer(&self, _bank: usize) -> &Buffer {
        &self.cache
    }

    /// Whether the session as of an earlier position of the same text can be saved: full layers have dropped nothing
    /// that was in view there.
    pub fn can_save_at(&self, position: usize) -> bool {
        self.pieces.is_whole(position)
    }

    /// Whether the session could return to an earlier position of the same text: nothing that was in view then
    /// may have been overwritten since.
    pub fn can_go_back_to(&self, position: usize) -> bool {
        self.pieces.can_go_back_to(position)
    }

    /// Never forget the first tokens: the system messages and tools. Returns false, and changes nothing, if this comes
    /// too late, as something was dropped already.
    pub fn pin(&mut self, tokens: usize) -> bool {
        self.pieces.pin(tokens, self.position)
    }

    /// The position was changed other than by reading. With `earlier`, that's to somewhere before in the same text.
    fn jumped(&mut self, earlier: bool) {
        (self.undone, self.undoable) = (0, 0);
        if earlier {
            // Callers ask `can_go_back_to` first.
            self.pieces
                .back_to(self.position)
                .expect("what was dropped is still there");
        } else {
            // Another text, or a saved one, which has every piece in its place.
            self.pieces = self.pieces.emptied();
            for start in (0..self.position).step_by(PIECE) {
                self.pieces.start(start).expect("a text that fits");
            }
        }
        if let Some(draft) = &mut self.draft {
            draft.jump(self.position, earlier);
        }
    }

    fn at(&self, position: u32) -> Address {
        self.activations.address() + u64::from(position) * 4
    }
}

/// How many numbers a list of pieces takes at most: a count, then three for each piece.
fn list_len(context: usize) -> usize {
    1 + 3 * context.div_ceil(PIECE)
}

/// A checkpoint's copy. It stays on the GPU while there's room for such copies: 180 MB take half a second to the
/// CPU's memory over one PCIe lane, and as long to come back.
enum Kept {
    OnGpu(Copies),
    InMemory(saved::InMemory),
}

impl Kept {
    fn copy(parts: &[(&Buffer, Range<usize>)]) -> Self {
        match Copies::new(parts) {
            Ok(Some(copies)) => Self::OnGpu(copies),
            // If the GPU stopped working, the next line says so.
            _ => Self::InMemory(saved::InMemory::copy(parts)),
        }
    }

    /// Put the copies back. The parts must be as long as the copied ones.
    fn restore(&self, parts: &[(&Buffer, Range<usize>)]) {
        match self {
            Self::OnGpu(copies) => copies.restore(parts).expect("the GPU still works"),
            Self::InMemory(copies) => copies.restore(parts),
        }
    }

    fn bytes(&self) -> Cow<'_, [u8]> {
        match self {
            Self::OnGpu(copies) => Cow::Owned(copies.read().expect("the GPU still works")),
            Self::InMemory(copies) => copies.bytes(),
        }
    }
}

/// Copy out part of a buffer, after everything launched before.
fn read_bytes(buffer: &Buffer, range: Range<usize>) -> Vec<u8> {
    buffer.read(range).expect("the GPU still works")
}

/// Copy into a buffer, from a byte offset on.
fn write_bytes(buffer: &Buffer, start: usize, data: &[u8]) {
    buffer.write(start, data).expect("the GPU still works");
}

impl<'a> GpuModel<'a> {
    pub(super) fn neutrino_model(&self) -> &'a Model<'a> {
        match self.model {
            Source::Neutrino(m) => m,
            Source::Majorana(_) => unreachable!("draft model is only attached to Neutrino-2"),
        }
    }

    fn load_kernels(gpu: &Gpu) -> Result<Kernels> {
        let majorana_mm = gpu.kernels("majorana_trellis_mm", WIDTHS)?;
        let majorana_hash_mm = gpu.kernels("majorana_hash_mm", WIDTHS)?;
        let majorana_attn5_mm = gpu.kernels("majorana_attn5_mm", WIDTHS)?;
        for (i, &k) in majorana_mm.iter().enumerate() {
            // W=16 (18.5 KB SMEM) needs 75% carveout to fit 3 blocks/SM; W=8/4 (6-10 KB) fit 3-4 blocks/SM at 50%;
            // W<=2 use banked 32 KB LUT -> 75% carveout fits 2 blocks/SM.
            gpu.set_shared_carveout(k, if WIDTHS[i] == 8 || WIDTHS[i] == 4 { 50 } else { 75 });
        }
        for (i, &k) in majorana_hash_mm.iter().enumerate() {
            gpu.set_shared_carveout(k, if WIDTHS[i] == 16 { 75 } else { 50 });
        }
        for (i, &k) in majorana_attn5_mm.iter().enumerate() {
            gpu.set_shared_carveout(k, if WIDTHS[i] == 16 { 75 } else { 50 });
        }
        Ok(Kernels {
            mix_inputs: gpu.kernel("mix_inputs")?,
            prepare_messages: gpu.kernel("prepare_messages")?,
            blend_messages: gpu.kernels("blend_messages", BLEND_WIDTHS)?,
            project_gates: gpu.kernel("project_gates")?,
            prepare_heads: gpu.kernel("prepare_heads")?,
            attend: [
                gpu.kernels("attend", ATTEND_WIDTHS)?,
                gpu.kernels("attend_small", ATTEND_WIDTHS)?,
            ],
            finish_attend: gpu.kernel("finish_attend")?,
            rotate_attended: gpu.kernel("rotate_attended")?,
            finish_attention: gpu.kernel("finish_attention")?,
            route: gpu.kernel("route")?,
            expert_mul: gpu.kernels("expert_mul", WIDTHS)?,
            activate_experts: gpu.kernel("activate_experts")?,
            finish_mlp: gpu.kernel("finish_mlp")?,
            finish_logits: gpu.kernel("finish_logits")?,
            shortlist: gpu.kernel("shortlist")?,
            majorana_rotate_in: gpu.kernel("majorana_rotate_in")?,
            majorana_mm,
            majorana_hash_mm,
            majorana_rotate_out: gpu.kernel("majorana_rotate_out")?,
            majorana_moe_mid: gpu.kernel("majorana_moe_mid")?,
            majorana_attn5_rot_in: gpu.kernel("majorana_attn5_rot_in")?,
            majorana_attn5_mm,
            majorana_attn5_rot_out: gpu.kernel("majorana_attn5_rot_out")?,
            vision_gemm: gpu.kernel("vision_gemm_bf16")?,
            vision_layernorm: gpu.kernel("vision_layernorm")?,
            vision_rope: gpu.kernel("vision_rope")?,
            vision_attend: gpu.kernel("vision_attend")?,
            vision_add_scaled: gpu.kernel("vision_add_scaled")?,
            apply_engram: gpu.kernel("apply_engram")?,
            kv_codec_encode: gpu.kernel("kv_codec_encode")?,
            kv_codec_fold_q: gpu.kernel("kv_codec_fold_q")?,
            kv_codec_attend_2k: gpu.kernel("kv_codec_attend_2k")?,
            kv_codec_attend_4k: gpu.kernel("kv_codec_attend_4k")?,
            kv_codec_finish: gpu.kernel("kv_codec_finish")?,
            kv_codec2_encode: gpu.kernel("kv_codec2_encode")?,
            kv_codec2_fold_q: gpu.kernel("kv_codec2_fold_q")?,
            kv_codec2_attend_w16_r128: {
                let k = gpu.kernel("kv_codec2_attend_w16_r128")?;
                gpu.set_shared_carveout(k, 75);
                k
            },
            kv_codec2_attend_w8_r128: {
                let k = gpu.kernel("kv_codec2_attend_w8_r128")?;
                gpu.set_shared_carveout(k, 50);
                k
            },
            kv_codec2_attend_w4_r128: gpu.kernel("kv_codec2_attend_w4_r128")?,
            kv_codec2_attend_w2_r128: gpu.kernel("kv_codec2_attend_w2_r128")?,
            kv_codec2_attend_w1_r128: gpu.kernel("kv_codec2_attend_w1_r128")?,
            kv_codec2_attend_w8: {
                let k = gpu.kernel("kv_codec2_attend_w8")?;
                gpu.set_shared_carveout(k, 75);
                k
            },
            kv_codec2_attend_w4: {
                let k = gpu.kernel("kv_codec2_attend_w4")?;
                gpu.set_shared_carveout(k, 50);
                k
            },
            kv_codec2_attend_w2: gpu.kernel("kv_codec2_attend_w2")?,
            kv_codec2_attend_w1: gpu.kernel("kv_codec2_attend_w1")?,
        })
    }

    pub fn new(c: &'a Container, model: &'a Model<'a>) -> Result<Self> {
        Self::with_draft(c, model, None)
    }

    /// With a draft model, [`draft`](Self::draft) can guess tokens.
    pub fn with_draft(c: &'a Container, model: &'a Model<'a>, draft: Option<&'a Container>) -> Result<Self> {
        let gpu = Gpu::new()?;
        let mut multiplier = Multiplier::new(&gpu, c)?;
        let kernels = Self::load_kernels(&gpu)?;

        // Scales and other small tensors are at most f32, and take less room than the file has for them.
        // Also include any runtime-composed LoRA low-rank matrices that aren't in the base container.
        let small: usize = [Some(c), draft]
            .into_iter()
            .flatten()
            .flat_map(|c| &c.header.entries)
            .filter(|e| !is_payload(&e.name))
            .map(|e| e.nbytes)
            .sum();
        let low_rank_bytes: usize = model
            .layers
            .iter()
            .flat_map(|l| [&l.q_low_rank, &l.o_low_rank])
            .flatten()
            .map(|lr| (lr.a.len() + lr.b.len()) * 2 + 128)
            .sum();
        let weights = gpu.allocate(small * 2 + low_rank_bytes + (1 << 20))?;
        let mut w = Weights {
            base: weights.address(),
            words: Vec::new(),
        };
        let mut table: Vec<u32> = Vec::new();
        let mut layers = Vec::new();
        for (i, layer) in model.layers.iter().enumerate() {
            table.extend(c.u32s(&format!("L{i:02}.moe.meta"))?);
            ensure!(table.len() == (i + 1) * layer.experts.len() * 4, "bad expert table");
            let mut experts = [(0, 0); 2];
            for (part, key) in ["gu", "dn"].iter().enumerate() {
                let payload = multiplier.locate(c.tensor(&format!("L{i:02}.moe.{key}_pay"))?.1)?;
                experts[part] = (payload, w.add(&c.floats(&format!("L{i:02}.moe.{key}_al"))?));
            }
            layers.push(LayerAt {
                scales: layer.matrices().map(|m| w.add(m.scales())),
                q_low: w.low_rank(&layer.q_low_rank)?,
                o_low: w.low_rank(&layer.o_low_rank)?,
                attn_rotation: w.rotation(&layer.attn_rotation),
                o_rotation: w.rotation(&layer.o_rotation),
                q_scale: w.add(&layer.q_scale),
                rel_scale: w.add(&layer.rel_scale),
                profiles: w.add(&layer.rel_profiles),
                sink: w.add(&layer.sink),
                k_conv: w.conv(&layer.k_conv),
                v_conv: w.conv(&layer.v_conv),
                attn_conv: w.add(&layer.attn_conv),
                mlp_conv: w.add(&layer.mlp_conv),
                input_norms: layer.input_norms.iter().map(|n| w.add(n)).collect(),
                mlp_norm: w.add(&layer.mlp_norm),
                attn_input: layer.attn_input.chunks_exact(HIDDEN).map(|q| w.add(q)).collect(),
                mlp_input: w.add(&layer.mlp_input),
                router: w.add_half(&layer.router)?,
                router_bias: w.add(&layer.router_bias),
                gate_up_rotation: w.rotation(&layer.gate_up_rotation),
                down_rotation: w.rotation(&layer.down_rotation),
                experts,
            });
        }
        // Kept together, so that messages can be prepared as one grid.
        let gates: Vec<&MessageGate> = model.layers.iter().flat_map(|l| &l.gates).collect();
        ensure!(gates.len() == MESSAGES, "unexpected number of message gates");
        let gate_down = w.add_half(&gates.iter().flat_map(|g| &g.down).copied().collect::<Vec<_>>())?;
        let gate_forget = w.add_half(&gates.iter().flat_map(|g| &g.forget).copied().collect::<Vec<_>>())?;
        let gate_gain = w.add_half(&gates.iter().flat_map(|g| &g.message).copied().collect::<Vec<_>>())?;
        let message_input = w.add(&model.message_input);
        let final_input = w.add(&model.final_input);
        let final_norm = w.add(&model.final_norm);
        let head_rotation = w.rotation(&model.head.rotation);
        let head_scales = model.head.tiers.iter().map(|m| w.add(m.scales())).collect();
        let special = w.add(&model.head.special);
        ensure!(model.head.tiers.len() == 3, "unexpected output layer");
        let source = Source::Neutrino(model);
        let mut layout = Self::layout(&source);
        let draft = match draft {
            Some(c) => {
                multiplier.add_file(&gpu, c)?;
                Some(Draft::new(&gpu, c, &source, &mut w, &mut layout).context("loading the draft model")?)
            }
            None => None,
        };
        weights.write(0, &w.words)?;
        let engrams = model.engrams.clone();
        let engram_fp = engrams.iter().fold(0u64, |h, (e, _)| h ^ e.fingerprint());
        Ok(Self {
            draft,
            kv_format: KvFormat::default(),
            forget: None,
            fingerprint: saved::fingerprint(c) ^ model.adapter_fingerprint ^ engram_fp,
            model: source,
            majorana: None,
            weights,
            expert_table: gpu.upload(&table)?,
            row_of_token: gpu.upload(&model.head.row_of_token)?,
            gpu,
            multiplier,
            kernels,
            layers,
            gate_down,
            gate_forget,
            gate_gain,
            message_input,
            final_input,
            final_norm,
            head_rotation,
            head_scales,
            special,
            layout,
            vision_weights: RefCell::new(None),
            vision_cpu_noted: Cell::new(false),
            engrams,
            kv_codec: None,
        })
    }

    /// Loads a Majorana-1 GGUF model onto the NVIDIA GPU.
    pub fn new_majorana(g: &'a Gguf, model: &'a majorana::MajoranaModel<'a>) -> Result<Self> {
        Self::with_majorana_draft(g, model, None)
    }

    /// Loads a Majorana-1 GGUF model onto the NVIDIA GPU, optionally with a speculative draft model.
    pub fn with_majorana_draft(
        g: &'a Gguf,
        model: &'a majorana::MajoranaModel<'a>,
        draft: Option<&'a Container>,
    ) -> Result<Self> {
        let gpu = Gpu::new()?;
        let mut multiplier = Multiplier::dense_only(&gpu)?;
        let kernels = Self::load_kernels(&gpu)?;

        // First compute exact byte size of all trellis payloads.
        let (_, lut_raw) = crate::majorana::load_lut(g)?;
        let mut trellis_bytes = lut_raw.len().next_multiple_of(16);
        for layer in &model.layers {
            for w in [
                &layer.q,
                &layer.rel,
                &layer.out_gate,
                &layer.k,
                &layer.v,
                &layer.o,
                &layer.gate_up,
                &layer.down,
            ] {
                trellis_bytes += TrellisArena::size_weight(w, 0);
            }
        }
        ensure!(
            model.head.tiers.len() == 3,
            "unexpected Majorana output layer tier count"
        );
        for tier in &model.head.tiers {
            trellis_bytes += TrellisArena::size_weight(tier, tier.rows_total());
        }
        let mut arena = TrellisArena::new(&gpu, trellis_bytes)?;
        let lut = arena.put_bytes(lut_raw)?;

        // Small non-trellis weights (~180 MB total including f32 routers and decoded 32x2304 conv projections),
        // plus room for any optional draft model's scales and norms.
        let draft_small: usize = draft
            .into_iter()
            .flat_map(|c| &c.header.entries)
            .filter(|e| !is_payload(&e.name))
            .map(|e| e.nbytes)
            .sum();
        let small_bytes = (256 << 20) + draft_small * 2;
        let weights = gpu.allocate(small_bytes)?;
        let mut w = Weights {
            base: weights.address(),
            words: Vec::new(),
        };

        let is_all_hash = |t: &TrellisWeight| t.desc.iter().all(|d| d[0] == 0);
        let mut layers = Vec::with_capacity(LAYERS);
        let mut maj_layers = Vec::with_capacity(LAYERS);
        for layer in &model.layers {
            let attn5_hash = [&layer.q, &layer.rel, &layer.out_gate, &layer.k, &layer.v]
                .into_iter()
                .all(is_all_hash);
            let o_hash = is_all_hash(&layer.o);
            let attn = [
                arena.put_weight(&layer.q, None)?,
                arena.put_weight(&layer.rel, None)?,
                arena.put_weight(&layer.out_gate, None)?,
                arena.put_weight(&layer.k, None)?,
                arena.put_weight(&layer.v, None)?,
                arena.put_weight(&layer.o, None)?,
            ];
            let gate_up = arena.put_weight(&layer.gate_up, None)?;
            let down = arena.put_weight(&layer.down, None)?;
            maj_layers.push(MajoranaLayerAt {
                attn,
                attn5_hash,
                o_hash,
                gate_up,
                down,
            });

            let mut upload_conv = |conv: &majorana::MajoranaConv| -> Result<ConvAt> {
                Ok(match conv {
                    majorana::MajoranaConv::Fixed(weight) => ConvAt {
                        weight: w.add(weight),
                        project: 0,
                    },
                    majorana::MajoranaConv::Dynamic { fixed, project } => ConvAt {
                        weight: w.add(fixed),
                        project: w.add(&project.to_dense(&model.lut)?),
                    },
                })
            };
            let k_conv = upload_conv(&layer.k_conv)?;
            let v_conv = upload_conv(&layer.v_conv)?;
            layers.push(LayerAt {
                scales: [0; 6],
                q_low: None,
                o_low: None,
                attn_rotation: RotationAt::default(),
                o_rotation: RotationAt::default(),
                q_scale: w.add(&layer.q_scale),
                rel_scale: w.add(&layer.rel_scale),
                profiles: w.add(&layer.rel_profiles),
                sink: w.add(&layer.sink),
                k_conv,
                v_conv,
                attn_conv: w.add(&layer.attn_conv),
                mlp_conv: w.add(&layer.mlp_conv),
                input_norms: layer.input_norms.iter().map(|n| w.add(n)).collect(),
                mlp_norm: w.add(&layer.mlp_norm),
                attn_input: layer.attn_input.chunks_exact(HIDDEN).map(|q| w.add(q)).collect(),
                mlp_input: w.add(&layer.mlp_input),
                router: w.add(&layer.router),
                router_bias: w.add(&layer.router_bias),
                gate_up_rotation: RotationAt::default(),
                down_rotation: RotationAt::default(),
                experts: [(0, 0); 2],
            });
        }

        let mut rs_off = 0usize;
        let mut head_tiers = [MajoranaWeightAt::default(); 3];
        let mut head_hash = [false; 3];
        for (idx, tier) in model.head.tiers.iter().enumerate() {
            let n = tier.rows_total();
            head_hash[idx] = is_all_hash(tier);
            head_tiers[idx] = arena.put_weight(tier, Some(&model.head.rs[rs_off..rs_off + n]))?;
            rs_off += n;
        }
        // Append one trailing zero row so padded vocabulary indices gather 0.0 in finish_logits.
        let mut dense_with_zero = model.head.dense.clone();
        dense_with_zero.resize(dense_with_zero.len() + HIDDEN, 0.0);
        let head_dense_rows = dense_with_zero.len() / HIDDEN;
        let special = w.add(&dense_with_zero);

        let gates: Vec<&MessageGate> = model.layers.iter().flat_map(|l| &l.gates).collect();
        ensure!(gates.len() == MESSAGES, "unexpected number of message gates");
        let gate_down = w.add_half_rounded(&gates.iter().flat_map(|g| &g.down).copied().collect::<Vec<_>>())?;
        let gate_forget = w.add_half_rounded(&gates.iter().flat_map(|g| &g.forget).copied().collect::<Vec<_>>())?;
        let gate_gain = w.add_half_rounded(&gates.iter().flat_map(|g| &g.message).copied().collect::<Vec<_>>())?;
        let message_input = w.add(&model.message_input);
        let final_input = w.add(&model.final_input);
        let final_norm = w.add(&model.final_norm);
        let source = Source::Majorana(model);
        let mut layout = Self::layout(&source);
        let draft = match draft {
            Some(c) => {
                multiplier.add_file(&gpu, c)?;
                Some(Draft::new(&gpu, c, &source, &mut w, &mut layout).context("loading the draft model")?)
            }
            None => None,
        };
        ensure!(
            w.words.len() * 4 <= small_bytes,
            "Majorana small weights overflowed buffer"
        );
        weights.write(0, &w.words)?;

        Ok(Self {
            draft,
            kv_format: KvFormat::default(),
            forget: None,
            fingerprint: saved::fingerprint_bytes(g.bytes()),
            model: source,
            majorana: Some(MajoranaGpu {
                lut,
                layers: maj_layers,
                head_tiers,
                head_hash,
                head_dense_rows,
                _trellis: arena.buf,
            }),
            weights,
            expert_table: gpu.allocate(16)?,
            row_of_token: gpu.upload(&model.head.row_of_token)?,
            gpu,
            multiplier,
            kernels,
            layers,
            gate_down,
            gate_forget,
            gate_gain,
            message_input,
            final_input,
            final_norm,
            head_rotation: RotationAt::default(),
            head_scales: Vec::new(),
            special,
            layout,
            vision_weights: RefCell::new(None),
            vision_cpu_noted: Cell::new(false),
            engrams: Vec::new(),
            kv_codec: None,
        })
    }

    fn layout(model: &Source) -> Layout {
        let mut space = Space::default();
        let history = (0..RUNS)
            .map(|_| HISTORY.map(|n| [0; 2].map(|_| space.take((PAST + MAX_UNDO) * n))))
            .collect();
        let mut batch = |len: usize| space.take(MAX_BATCH * len);
        let head_rows = model.head_rows();
        let (majorana_xr, majorana_z) = if model.is_majorana() {
            (batch(TOP_K * 2 * HIDDEN), batch(TOP_K * HIDDEN))
        } else {
            (0, 0)
        };
        let (q_low_rank, o_low_rank) = match model {
            Source::Neutrino(m) => m.max_low_ranks(),
            Source::Majorana(_) => (0, 0),
        };
        Layout {
            history,
            embedding: batch(HIDDEN),
            hidden: (0..RUNS).map(|_| batch(HIDDEN)).collect(),
            residual: (0..RUNS).map(|_| batch(HIDDEN)).collect(),
            inputs: [0; 3].map(|_| batch(HIDDEN)),
            rotated_inputs: [0; 3].map(|_| batch(HIDDEN)),
            messages: batch(MESSAGES * HIDDEN),
            message_lows: batch(MESSAGES * GATE_RANK),
            gate_lows: [0; 4].map(|_| batch(GATE_RANK)),
            gate_scales: [0; 4].map(|_| batch(1)),
            q_low: batch(q_low_rank.max(32)),
            o_low: batch(o_low_rank.max(32)),
            router: batch(EXPERTS),
            raw: [Q_DIM, HEADS * REL_DIM, Q_DIM, KV_DIM, KV_DIM, HIDDEN].map(&mut batch),
            q: batch(Q_DIM),
            rel: batch(HEADS * REL_DIM),
            sinks: batch(HEADS),
            scores: batch(HEADS * FULL_SPLITS * 2),
            sums: batch(Q_DIM * FULL_SPLITS),
            attended: batch(Q_DIM),
            rotated_o: batch(Q_DIM),
            mlp: batch(HIDDEN),
            rotated_mlp: batch(HIDDEN),
            gate_up: batch(TOP_K * HIDDEN),
            rotated_down: batch(TOP_K * INTERMEDIATE),
            down: batch(TOP_K * HIDDEN),
            expert_weights: batch(RUNS * TOP_K),
            last: batch(HIDDEN),
            rows: head_rows.map(&mut batch),
            logits: batch(model.vocab_len()),
            nearest: batch(2 + 2 * NEAREST),
            majorana_xr,
            majorana_z,
            floats: space.0,
        }
    }

    /// Such as "NVIDIA GeForce RTX 3060".
    pub fn gpu_name(&self) -> String {
        self.gpu.name().to_owned()
    }

    /// Identifies the weights.
    pub fn fingerprint(&self) -> u64 {
        self.fingerprint
    }

    pub(super) fn has_engrams(&self) -> bool {
        !self.engrams.is_empty()
    }

    /// Attach a `CHRENGR1` CPU-`mmap` Engram memory cartridge (works on both Neutrino-2/Cherrin and Majorana-1).
    /// Must be called before creating sessions so each session allocates its staging slice.
    pub fn attach_engram(&mut self, c: &'a Container, scale: f32) -> Result<()> {
        let view = crate::engram::EngramView::from_container(c, scale)?;
        self.fingerprint ^= view.fingerprint;
        self.engrams.push((crate::engram::EngramSource::Mapped(view), scale));
        Ok(())
    }

    pub fn attach_live_engram(
        &mut self,
        live: std::sync::Arc<std::sync::RwLock<crate::engram::EngramBuilder>>,
        scale: f32,
    ) -> Result<()> {
        ensure!(scale.is_finite(), "engram scale must be finite");
        let src = crate::engram::EngramSource::Live(live);
        self.fingerprint ^= src.fingerprint();
        self.engrams.push((src, scale));
        Ok(())
    }

    /// Capture hidden states (`[tokens.len()][HIDDEN]`) at `at_run` (`0` = input embedding, `1..=48` = after run `r-1`).
    pub fn capture_hidden(&self, tokens: &[u32], at_run: usize) -> Result<Vec<Vec<f32>>> {
        ensure!(at_run <= RUNS, "at_run {at_run} out of range (0..={RUNS})");
        ensure!(!tokens.is_empty(), "no tokens to capture");
        let mut session = self.session_without_engrams(tokens.len() + 16)?;
        self.capture_hidden_in_session(&mut session, tokens, at_run)
    }

    /// Capture hidden states at `at_run` continuing from `session`'s current KV position
    /// (supports shared long-context prefix reuse via `checkpoint`/`rewind`).
    pub fn capture_hidden_in_session(
        &self,
        session: &mut GpuSession,
        tokens: &[u32],
        at_run: usize,
    ) -> Result<Vec<Vec<f32>>> {
        ensure!(at_run <= RUNS, "at_run {at_run} out of range (0..={RUNS})");
        ensure!(!tokens.is_empty(), "no tokens to capture");
        let buf_off = if at_run == 0 {
            self.layout.embedding
        } else {
            self.layout.hidden[at_run - 1]
        };
        let stop = (at_run > 0 && at_run < RUNS).then_some(at_run - 1);
        let mut out = Vec::with_capacity(tokens.len());
        for chunk in tokens.chunks(MAX_BATCH) {
            self.step_until(session, chunk, 0, None, stop)?;
            let raw = self.read(session, buf_off, chunk.len() * HIDDEN)?;
            out.extend(raw.chunks_exact(HIDDEN).map(<[f32]>::to_vec));
        }
        Ok(out)
    }

    /// Like [`session`](Self::session), but disables attached Engrams so pure frozen-base contrasts
    /// (`h_with - h_base`) can be captured while live Engram learning is active.
    pub fn session_without_engrams(&self, context: usize) -> Result<GpuSession> {
        let mut s = self.session(context)?;
        s.engram_buf = None;
        Ok(s)
    }

    /// Capture `(attended_o_inputs [tokens][Q_DIM], post_attn_residuals [tokens][HIDDEN])`
    /// right after layer run `at_run` (`0..RUNS`), skipping later runs and the output head.
    pub fn capture_o_probe(&self, tokens: &[u32], at_run: usize) -> Result<OProbe> {
        ensure!(at_run < RUNS, "at_run {at_run} out of range (0..{RUNS})");
        ensure!(!tokens.is_empty(), "no tokens to capture");
        let mut session = self.session(tokens.len() + 16)?;
        let mut xs = Vec::with_capacity(tokens.len());
        let mut ys = Vec::with_capacity(tokens.len());
        for chunk in tokens.chunks(MAX_BATCH) {
            self.step_until(&mut session, chunk, 0, None, Some(at_run))?;
            let raw_x = self.read(&session, self.layout.attended, chunk.len() * Q_DIM)?;
            let raw_y = self.read(&session, self.layout.residual[at_run], chunk.len() * HIDDEN)?;
            xs.extend(raw_x.chunks_exact(Q_DIM).map(<[f32]>::to_vec));
            ys.extend(raw_y.chunks_exact(HIDDEN).map(<[f32]>::to_vec));
        }
        Ok((xs, ys))
    }

    /// Overwrite an attached trainable LoRA slot in place on the GPU (no buffer reallocation).
    pub fn update_low_rank(
        &self,
        layer: usize,
        target: crate::adapter::Target,
        base_a: Option<&[u16]>,
        base_rank: usize,
        pair: &crate::adapter::LoRaPair,
        scale: f32,
    ) -> Result<()> {
        ensure!(
            self.majorana.is_none(),
            "in-place LoRA updates require Neutrino-2 / Cherrin"
        );
        let slot = match target {
            crate::adapter::Target::Q => self.layers[layer].q_low,
            crate::adapter::Target::O => self.layers[layer].o_low,
        }
        .with_context(|| format!("L{layer:02}.attn.{} has no attached low-rank slot", target.name()))?;
        let (a_addr, b_addr, total_rank) = slot;
        let r_pad = pair.rank.next_multiple_of(4);
        ensure!(
            total_rank as usize == base_rank + r_pad,
            "L{layer:02}.attn.{} rank mismatch: GPU has {total_rank}, update wants {}",
            target.name(),
            base_rank + r_pad
        );
        let (a_bytes, b_bytes) = pack_low_rank_update(target, base_a, base_rank, pair, scale)?;
        let base = self.weights.address();
        let a_off = usize::try_from(a_addr - base).context("a_addr out of weights buffer")?;
        let b_off =
            usize::try_from(b_addr - base).context("b_addr out of weights buffer")? + base_rank * target.cols() * 2;
        self.weights.write(a_off, &a_bytes)?;
        self.weights.write(b_off, &b_bytes)?;
        Ok(())
    }

    /// Start a session that can hold `context` tokens.
    pub fn session(&self, context: usize) -> Result<GpuSession> {
        self.session_with(context, EXTENT, SLIDING_RING, self.kv_format)
    }

    /// Attach a clean-room `CHRKVC1` cross-layer int4 KV codec for all full-attention runs.
    /// Must be called before creating sessions; works with both Neutrino-2 and Majorana-1.
    pub fn set_kv_codec(&mut self, codec: &crate::kv_codec::KvCodec) -> Result<()> {
        if codec.version == 1 {
            ensure!(
                codec.max_rank() <= 4096,
                "CHRKVC1 v1 rank {} exceeds GPU kernel maximum (4096)",
                codec.max_rank()
            );
        } else {
            ensure!(
                codec.max_rank() <= 256,
                "CHRKVC1 v2 per-head rank {} exceeds GPU kernel maximum (256)",
                codec.max_rank()
            );
        }
        let mut h_words: Vec<u16> = Vec::new();
        let mut f_words: Vec<f32> = Vec::new();
        let mut g_offs = Vec::with_capacity(codec.groups.len());
        for gc in &codec.groups {
            let enc_off = h_words.len();
            h_words.extend_from_slice(&gc.enc_f16);
            let bias_off = f_words.len();
            f_words.extend_from_slice(&gc.enc_bias);
            let enc_v_off = h_words.len();
            h_words.extend_from_slice(&gc.enc_v_f16);
            let bias_v_off = f_words.len();
            f_words.extend_from_slice(&gc.enc_v_bias);
            g_offs.push((
                enc_off,
                bias_off,
                enc_v_off,
                bias_v_off,
                gc.rank,
                gc.rank_k,
                gc.rank_v,
                gc.runs.clone(),
            ));
        }
        let mut r_offs = Vec::with_capacity(crate::kv_codec::FULL_RUNS_COUNT);
        for rd in &codec.runs {
            let wk_off = h_words.len();
            h_words.extend_from_slice(&rd.wk_f16);
            let wv_off = h_words.len();
            h_words.extend_from_slice(&rd.wv_f16);
            let mu_k_off = f_words.len();
            f_words.extend_from_slice(&rd.mu_k);
            let mu_v_off = f_words.len();
            f_words.extend_from_slice(&rd.mu_v);
            r_offs.push((
                rd.group, rd.rank, rd.rank_k, rd.rank_v, wk_off, wv_off, mu_k_off, mu_v_off,
            ));
        }
        let h_bytes: Vec<u8> = h_words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let halves = self.gpu.upload(&h_bytes)?;
        let floats = self.gpu.upload(&f_words)?;
        let h_base = halves.address();
        let f_base = floats.address();
        let groups = g_offs
            .into_iter()
            .map(
                |(enc_off, bias_off, enc_v_off, bias_v_off, rank, rank_k, rank_v, runs)| CudaKvCodecGroup {
                    enc: h_base + (enc_off * 2) as u64,
                    bias: f_base + (bias_off * 4) as u64,
                    enc_v: h_base + (enc_v_off * 2) as u64,
                    bias_v: f_base + (bias_v_off * 4) as u64,
                    rank,
                    rank_k,
                    rank_v,
                    runs,
                },
            )
            .collect();
        let mut runs_opt: [Option<CudaKvCodecRun>; crate::kv_codec::FULL_RUNS_COUNT] = std::array::from_fn(|_| None);
        for (fi, (group, rank, rank_k, rank_v, wk_off, wv_off, mu_k_off, mu_v_off)) in r_offs.into_iter().enumerate() {
            runs_opt[fi] = Some(CudaKvCodecRun {
                group,
                rank,
                rank_k,
                rank_v,
                wk: h_base + (wk_off * 2) as u64,
                wv: h_base + (wv_off * 2) as u64,
                mu_k: f_base + (mu_k_off * 4) as u64,
                mu_v: f_base + (mu_v_off * 4) as u64,
            });
        }
        self.fingerprint ^= codec.fingerprint();
        self.kv_codec = Some(CudaKvCodec {
            version: codec.version,
            sinks: codec.sinks,
            recent: codec.recent,
            max_rank: codec.max_rank(),
            hot_capacity: codec.hot_capacity(),
            _halves: halves,
            _floats: floats,
            groups,
            runs: runs_opt.map(|o| o.expect("all 8 full runs present")),
        });
        Ok(())
    }

    /// `window` is how many tokens sliding layers see, and `ring` how many they store.
    fn session_with(&self, context: usize, window: usize, ring: usize, kv_format: KvFormat) -> Result<GpuSession> {
        ensure!(context > 0 && window <= ring, "invalid session size");
        if self.kv_codec.is_some() {
            ensure!(
                self.forget.is_none(),
                "--kv-codec cannot be combined with --forget; --kv-codec already compresses full-attention KV"
            );
        }
        let mut space = Space::default();
        let mut cache_at = Vec::new();
        for i in run_order() {
            // Sliding layers only need their window, used as a ring.
            let (capacity, entry_bytes) = if is_full(i) {
                if let Some(kc) = &self.kv_codec {
                    (kc.hot_capacity, KvFormat::Bits16.entry_len())
                } else {
                    (context.next_multiple_of(CHUNK_KEYS), kv_format.of_layer(i).entry_len())
                }
            } else {
                (context.min(ring), kv_format.of_layer(i).entry_len())
            };
            let len = capacity * entry_bytes / 2;
            ensure!(
                space.0 + len < u32::MAX as usize,
                "a context of {context} tokens is too long"
            );
            cache_at.push((space.take(len), capacity as u32));
        }
        let pieces = Pieces::new(context, self.forget)?;
        let lists = pieces
            .forgets()
            .then(|| self.gpu.allocate(LISTS * list_len(context) * 4));
        let kv_codec = if let Some(kc) = &self.kv_codec {
            let mut codes = Vec::with_capacity(kc.groups.len());
            let mut v2_offs = vec![(0u64, 0u64, 0u64); kc.groups.len()];
            for (gi, g) in kc.groups.iter().enumerate() {
                let bytes = if kc.version == 1 {
                    context
                        .checked_mul(g.rank / 2)
                        .context("KV codec code bank size overflows")?
                } else {
                    let align64 = |x: usize| x.next_multiple_of(64);
                    let k_bytes = context
                        .checked_mul(KV_HEADS * (g.rank_k / 2))
                        .context("KV codec v2 code_k size overflows")?;
                    let code_v_off = align64(k_bytes);
                    let v_bytes = context
                        .checked_mul(KV_HEADS * (g.rank_v / 2))
                        .context("KV codec v2 code_v size overflows")?;
                    let scale_k_off = align64(code_v_off + v_bytes);
                    let s_bytes = context
                        .checked_mul(KV_HEADS * 2)
                        .context("KV codec v2 scales size overflows")?;
                    let scale_v_off = align64(scale_k_off + s_bytes);
                    v2_offs[gi] = (code_v_off as u64, scale_k_off as u64, scale_v_off as u64);
                    align64(scale_v_off + s_bytes)
                };
                codes.push(self.gpu.allocate(bytes.max(64))?);
            }
            let chunk_cap = if kc.version == 1 { KVC_CHUNK } else { KVC2_CHUNK };
            let q_tilde_len = chunk_cap * HEADS * kc.max_rank;
            let b_mean_len = chunk_cap * HEADS;
            let scores_len = chunk_cap * HEADS * KVC_SPLITS * 2;
            let sums_len = chunk_cap * HEADS * KVC_SPLITS * kc.max_rank;
            let total_floats = q_tilde_len + b_mean_len + scores_len + sums_len;
            let scratch = self.gpu.allocate(total_floats * 4)?;
            let base = scratch.address();
            let q_tilde = base;
            let b_mean = q_tilde + (q_tilde_len * 4) as u64;
            let scores = b_mean + (b_mean_len * 4) as u64;
            let sums = scores + (scores_len * 4) as u64;
            Some(CudaKvCodecSession {
                codes,
                v2_offs,
                _scratch: scratch,
                q_tilde,
                b_mean,
                scores,
                sums,
            })
        } else {
            None
        };
        Ok(GpuSession {
            pieces,
            lists: lists.transpose()?,
            pictures: Pictures::default(),
            position: 0,
            batches: 0,
            undone: 0,
            undoable: 0,
            context,
            window,
            kv_format,
            activations: self.gpu.allocate(self.layout.floats * 4)?,
            cache: self.gpu.allocate(space.0 * 2)?,
            cache_at,
            experts: self.gpu.allocate(RUNS * PICKS * 4)?,
            tasks: self.gpu.allocate(RUNS * TASKS_LEN * 4)?,
            draft: self.draft.as_ref().map(|d| d.session(&self.gpu)).transpose()?,
            engram_buf: (!self.engrams.is_empty())
                .then(|| self.gpu.allocate(self.engrams.len() * ENGRAM_SLOT_FLOATS * 4))
                .transpose()?,
            recent_tokens: crate::engram::TokenTape::default(),
            kv_codec,
        })
    }

    /// Process consecutive tokens. Returns logits for what follows the last one, if asked for.
    pub fn forward(&self, session: &mut GpuSession, tokens: &[u32], want_logits: bool) -> Result<Option<Vec<f32>>> {
        self.forward_in(session, tokens, MAX_BATCH, want_logits)
    }

    fn forward_in(
        &self,
        session: &mut GpuSession,
        tokens: &[u32],
        batch: usize,
        want_logits: bool,
    ) -> Result<Option<Vec<f32>>> {
        ensure!(!tokens.is_empty(), "no tokens to process");
        let mut left = tokens.len();
        for tokens in tokens.chunks(batch) {
            left -= tokens.len();
            self.step(session, tokens, usize::from(want_logits && left == 0), None)?;
        }
        want_logits.then(|| self.logits(session, 0)).transpose()
    }

    /// Like [`forward`](Self::forward), but returns the logits after every token.
    pub fn forward_all(&self, session: &mut GpuSession, tokens: &[u32]) -> Result<Vec<Vec<f32>>> {
        let mut out = Vec::new();
        for tokens in tokens.chunks(MAX_BATCH) {
            self.step(session, tokens, tokens.len(), None)?;
            let len = self.model.vocab_len();
            let all = self.read(session, self.layout.logits, tokens.len() * len)?;
            out.extend(all.chunks_exact(len).map(<[f32]>::to_vec));
        }
        Ok(out)
    }

    /// Advance an already-positioned `session` over `tokens`, returning both per-token logits and
    /// post-attention residuals at every run in `at_runs` in a single forward pass.
    pub fn forward_and_capture_residuals(
        &self,
        session: &mut GpuSession,
        tokens: &[u32],
        at_runs: &[usize],
    ) -> Result<ResidualCapture> {
        for &r in at_runs {
            ensure!(r < RUNS, "at_run {r} out of range (0..{RUNS})");
        }
        let mut logits = Vec::with_capacity(tokens.len());
        let mut residuals: Vec<Vec<Vec<f32>>> = vec![Vec::with_capacity(tokens.len()); at_runs.len()];
        let vocab = self.model.vocab_len();
        for chunk in tokens.chunks(MAX_BATCH) {
            self.step(session, chunk, chunk.len(), None)?;
            let all = self.read(session, self.layout.logits, chunk.len() * vocab)?;
            logits.extend(all.chunks_exact(vocab).map(<[f32]>::to_vec));
            for (slot, &r) in residuals.iter_mut().zip(at_runs) {
                let raw = self.read(session, self.layout.residual[r], chunk.len() * HIDDEN)?;
                slot.extend(raw.chunks_exact(HIDDEN).map(<[f32]>::to_vec));
            }
        }
        Ok((logits, residuals))
    }

    /// Like [`forward_all`](Self::forward_all), but only returns tokens that score at most `margin` less than the best
    /// one, with their logits, in the order of the vocabulary. With a margin of 0 that's the best one, and any others
    /// that score the same.
    ///
    /// Nearly always that's a small part, which is much less to copy.
    pub fn forward_near(&self, session: &mut GpuSession, tokens: &[u32], margin: f32) -> Result<Vec<Vec<Candidate>>> {
        ensure!(margin >= 0.0, "the margin can't be negative");
        let mut out = Vec::new();
        for tokens in tokens.chunks(MAX_BATCH) {
            self.step(session, tokens, tokens.len(), Some(margin))?;
            for i in 0..tokens.len() {
                out.push(self.nearest(session, i, margin)?);
            }
        }
        Ok(out)
    }

    /// The shortlist for output number `i` of the last batch.
    fn nearest(&self, session: &GpuSession, i: usize, margin: f32) -> Result<Vec<Candidate>> {
        let at = self.layout.nearest as usize + i * (2 + 2 * NEAREST);
        let mut words = vec![0u32; 2 + 2 * FIRST_NEAREST];
        session.activations.read_into(at * 4, &mut words)?;
        let count = words[0] as usize;
        ensure!(count > 0, "the scores aren't numbers");
        if count > NEAREST {
            // Too many for the list, so go by all scores. They're still there.
            return Ok(near(&self.logits(session, i)?, margin));
        }
        if count > FIRST_NEAREST {
            let mut rest = vec![0u32; 2 * (count - FIRST_NEAREST)];
            session.activations.read_into((at + words.len()) * 4, &mut rest)?;
            words.extend(rest);
        }
        let pairs = words[2..].chunks_exact(2).take(count);
        Ok(pairs.map(|pair| (pair[0], f32::from_bits(pair[1]))).collect())
    }

    /// Process one batch, and compute logits for its last `outputs` tokens. With a margin, also list those near the best.
    fn step(&self, session: &mut GpuSession, tokens: &[u32], outputs: usize, margin: Option<f32>) -> Result<()> {
        self.step_until(session, tokens, outputs, margin, None)
    }

    fn step_until(
        &self,
        session: &mut GpuSession,
        tokens: &[u32],
        outputs: usize,
        margin: Option<f32>,
        stop_after_run: Option<usize>,
    ) -> Result<()> {
        ensure!(
            (1..=MAX_BATCH).contains(&tokens.len()),
            "invalid batch of {} tokens",
            tokens.len()
        );
        ensure!(
            session.pieces.forgets() || session.position + tokens.len() <= session.context,
            "the context of {} tokens is full",
            session.context
        );
        let embeddings = match self.model {
            Source::Neutrino(model) => session.pictures.embed(model, session.position, tokens)?,
            Source::Majorana(model) => session.pictures.embed_with(session.position, tokens, |tok| {
                let embedding = model.embedding.get(tok)?;
                Ok(weighted_norm(&embedding, &model.embed_norm))
            })?,
        };
        session
            .activations
            .write(self.layout.embedding as usize * 4, &embeddings)?;
        if let Some(engram_buf) = &session.engram_buf {
            let mut keys = vec![0.0f32; tokens.len() * HIDDEN];
            let mut values = vec![0.0f32; tokens.len() * HIDDEN];
            let mut masks = vec![0.0f32; tokens.len()];
            for (idx, (src, scale)) in self.engrams.iter().enumerate() {
                src.prefetch_batch(
                    session.recent_tokens.recent(),
                    tokens,
                    *scale,
                    &mut keys,
                    &mut values,
                    &mut masks,
                );
                let base = idx * ENGRAM_SLOT_FLOATS;
                engram_buf.write((base + ENGRAM_KEY_OFF) * 4, &keys)?;
                engram_buf.write((base + ENGRAM_VAL_OFF) * 4, &values)?;
                engram_buf.write((base + ENGRAM_MASK_OFF) * 4, &masks)?;
            }
        }
        // With a limit, a new piece of the text may push out an old one, from its first token on.
        let end = session.position + tokens.len();
        for start in (session.position..end).filter(|p| p.is_multiple_of(PIECE)) {
            session.pieces.start(start)?;
        }
        if let Some(buffer) = &session.lists {
            let stride = list_len(session.context);
            let mut lists = vec![0u32; LISTS * stride];
            let pieces = session.pieces.lists(session.position, LISTS);
            for (to, list) in lists.chunks_exact_mut(stride).zip(&pieces) {
                to[0] = list.len() as u32;
                to[1..][..list.len() * 3].copy_from_slice(list.as_flattened());
            }
            buffer.write(0, &lists)?;
        }
        let last = self.launch_layers(session, tokens.len(), stop_after_run)?;
        if stop_after_run.is_none() {
            self.launch_kv_codec_pack(session, tokens.len())?;
            if outputs > 0 {
                self.launch_head(session, &last, tokens.len() - outputs, outputs)?;
                if let Some(margin) = margin {
                    let shortlist = Shortlist {
                        logits: session.at(self.layout.logits),
                        out: session.at(self.layout.nearest),
                        tokens: self.model.vocab_len() as u32,
                        margin,
                    };
                    self.launch(self.kernels.shortlist, &shortlist, (outputs, 1, 1), THREADS)?;
                }
            }
            self.launch_draft_read(session, &last, tokens.len())?;
        }
        self.gpu.wait()?;
        if let Some(draft) = &mut session.draft {
            self.draft_read(draft, session.position, tokens.len());
        }
        session.position += tokens.len();
        session.batches += 1;
        session.undone = 0;
        session.undoable = MAX_UNDO.min(tokens.len() - 1);
        if !self.engrams.is_empty() {
            session
                .recent_tokens
                .push_batch(tokens, crate::engram::TOKEN_HISTORY + MAX_UNDO);
        }
        Ok(())
    }

    /// Encode a picture on the CUDA GPU using the Inkling-2-Mini vision encoder.
    /// Uploads the 637 MB BF16 weights lazily on first picture; falls back to CPU if VRAM is full.
    pub fn encode_picture(&self, vision: &crate::vision::Vision, picture: &crate::vision::Picture) -> Result<Vec<f32>> {
        use crate::vision::{HEADS, HIDDEN as V_HIDDEN, MERGED, MLP as V_MLP, OUTPUT as V_OUTPUT, PATCH_INPUTS};

        let offsets = vision.offsets()?;
        let inputs = vision.prepare_inputs(picture)?;
        let rows = inputs.rows;
        let tokens = inputs.tokens;

        let bytes = vision.bytes();
        let key = (bytes.as_ptr() as usize, bytes.len());
        let weights_addr = {
            let mut slot = self.vision_weights.borrow_mut();
            let reuse = slot.as_ref().is_some_and(|&(p, l, _)| (p, l) == key);
            if !reuse {
                *slot = None;
                match self.gpu.upload(bytes) {
                    Ok(buf) => *slot = Some((key.0, key.1, buf)),
                    Err(_) => {
                        if !self.vision_cpu_noted.replace(true) {
                            eprintln!("[vision: not enough free GPU memory for weights, using CPU]");
                        }
                        return vision.encode(picture);
                    }
                }
            }
            slot.as_ref().expect("vision weights uploaded").2.address()
        };

        let scratch_floats = (rows * 3 * V_HIDDEN).max(rows * V_MLP).max(tokens * V_OUTPUT);
        let alloc = || -> Result<(Buffer, Buffer, Buffer, Buffer, Buffer, Buffer)> {
            Ok((
                self.gpu.upload(&inputs.pos_embed)?,
                self.gpu.upload(&inputs.pixels)?,
                self.gpu.upload(&inputs.angles)?,
                self.gpu.allocate(rows * V_HIDDEN * 4)?,
                self.gpu.allocate(scratch_floats * 4)?,
                self.gpu.allocate(tokens * V_OUTPUT * 4)?,
            ))
        };
        let (x_buf, pixels_buf, angles_buf, normed_buf, scratch_buf, out_buf) = match alloc() {
            Ok(bufs) => bufs,
            Err(_) => {
                if !self.vision_cpu_noted.replace(true) {
                    eprintln!("[vision: not enough free GPU memory for scratch buffers, using CPU]");
                }
                return vision.encode(picture);
            }
        };

        let w_at = |off: usize| weights_addr + (off as u64) * 2;
        let f_at = |buf: &Buffer, off: usize| buf.address() + (off as u64) * 4;
        let k = &self.kernels;

        let gemm = |x: Address,
                    out: Address,
                    w_off: usize,
                    b_off: Option<usize>,
                    m: usize,
                    n: usize,
                    k_dim: usize,
                    do_gelu: bool,
                    add_to_out: bool|
         -> Result<()> {
            let flags = u32::from(b_off.is_some()) | (u32::from(do_gelu) << 1) | (u32::from(add_to_out) << 2);
            let params = VisionGemm {
                w: w_at(w_off),
                b: b_off.map_or(0, w_at),
                x,
                out,
                m: m as u32,
                n: n as u32,
                k: k_dim as u32,
                flags,
            };
            self.launch(k.vision_gemm, &params, (n.div_ceil(128), m.div_ceil(128), 1), THREADS)
        };
        let layernorm = |x: Address, out: Address, w_off: usize, b_off: usize| -> Result<()> {
            let params = VisionNorm {
                w: w_at(w_off),
                b: w_at(b_off),
                x,
                out,
                rows: rows as u32,
                width: V_HIDDEN as u32,
            };
            self.launch(k.vision_layernorm, &params, (rows, 1, 1), THREADS)
        };
        let add_scaled = |more: Address, x: Address, gamma_off: usize| -> Result<()> {
            let count = rows * V_HIDDEN;
            let params = VisionAddScaled {
                gamma: w_at(gamma_off),
                more,
                x,
                count: count as u32,
                width: V_HIDDEN as u32,
            };
            self.launch(k.vision_add_scaled, &params, (count.div_ceil(THREADS), 1, 1), THREADS)
        };

        let x_addr = x_buf.address();
        let normed_addr = normed_buf.address();
        let scratch_addr = scratch_buf.address();
        let q_addr = scratch_addr;
        let k_addr = f_at(&scratch_buf, rows * V_HIDDEN);
        let v_addr = f_at(&scratch_buf, 2 * rows * V_HIDDEN);

        // Patch embedding added onto pre-loaded position embeddings (`x_buf[V_HIDDEN..]`), then `ln_pre`.
        gemm(
            pixels_buf.address(),
            f_at(&x_buf, V_HIDDEN),
            offsets.patch_embed_w,
            None,
            rows - 1,
            V_HIDDEN,
            PATCH_INPUTS,
            false,
            true,
        )?;
        layernorm(x_addr, x_addr, offsets.ln_pre_w, offsets.ln_pre_b)?;

        for layer in &offsets.layers {
            layernorm(x_addr, normed_addr, layer.ln_1_w, layer.ln_1_b)?;
            gemm(
                normed_addr,
                q_addr,
                layer.q_w,
                Some(layer.q_b),
                rows,
                V_HIDDEN,
                V_HIDDEN,
                false,
                false,
            )?;
            gemm(
                normed_addr,
                k_addr,
                layer.k_w,
                Some(layer.k_b),
                rows,
                V_HIDDEN,
                V_HIDDEN,
                false,
                false,
            )?;
            gemm(
                normed_addr,
                v_addr,
                layer.v_w,
                Some(layer.v_b),
                rows,
                V_HIDDEN,
                V_HIDDEN,
                false,
                false,
            )?;

            let rope = VisionRope {
                q: q_addr,
                k: k_addr,
                angles: angles_buf.address(),
                rows: rows as u32,
                unused: 0,
            };
            self.launch(k.vision_rope, &rope, (rows, HEADS, 1), LANES)?;

            let attend = VisionAttend {
                q: q_addr,
                k: k_addr,
                v: v_addr,
                out: normed_addr,
                rows: rows as u32,
                unused: 0,
            };
            self.launch(k.vision_attend, &attend, (rows.div_ceil(32), HEADS, 1), THREADS)?;

            gemm(
                normed_addr,
                scratch_addr,
                layer.out_w,
                Some(layer.out_b),
                rows,
                V_HIDDEN,
                V_HIDDEN,
                false,
                false,
            )?;
            add_scaled(scratch_addr, x_addr, layer.ls_1)?;

            layernorm(x_addr, normed_addr, layer.ln_2_w, layer.ln_2_b)?;
            gemm(
                normed_addr,
                scratch_addr,
                layer.fc_w,
                Some(layer.fc_b),
                rows,
                V_MLP,
                V_HIDDEN,
                true,
                false,
            )?;
            gemm(
                scratch_addr,
                normed_addr,
                layer.proj_w,
                Some(layer.proj_b),
                rows,
                V_HIDDEN,
                V_MLP,
                false,
                false,
            )?;
            add_scaled(normed_addr, x_addr, layer.ls_2)?;
        }

        // Merger: skip CLS row (`x_buf[V_HIDDEN..]`), `[tokens, 4096] -> [tokens, 4096] -> [tokens, 2304]`.
        gemm(
            f_at(&x_buf, V_HIDDEN),
            scratch_addr,
            offsets.proj_in_w,
            None,
            tokens,
            V_MLP,
            V_HIDDEN * MERGED,
            true,
            false,
        )?;
        gemm(
            scratch_addr,
            out_buf.address(),
            offsets.proj_out_w,
            None,
            tokens,
            V_OUTPUT,
            V_MLP,
            false,
            false,
        )?;

        let mut out = vec![0.0f32; tokens * V_OUTPUT];
        out_buf.read_into(0, &mut out)?;
        Ok(out)
    }

    /// Forget the last `count` tokens, as if they had never been read. They must be from the last batch,
    /// which keeps at least one, and at most [`MAX_UNDO`].
    pub fn undo(&self, session: &mut GpuSession, count: usize) {
        assert!(count <= session.undoable, "can't undo {count} tokens");
        // Their keys and values get overwritten. Rings have room for a whole batch, so nothing that is
        // still needed was displaced.
        session.position -= count;
        session.undone += count;
        session.undoable -= count;
        let back = session.pieces.back_to(session.position);
        back.expect("a few tokens back, nothing was overwritten");
        session.recent_tokens.undo(count);
        if let Some(draft) = &mut session.draft {
            draft.undo(count);
        }
    }

    fn launch_engrams_at(&self, session: &GpuSession, at_run: usize, hidden: u32, tokens: usize) -> Result<()> {
        let Some(engram_buf) = &session.engram_buf else {
            return Ok(());
        };
        let buf_base = engram_buf.address();
        for (idx, (src, _)) in self.engrams.iter().enumerate() {
            let cfg = src.config();
            if cfg.inject_run == at_run {
                let slot_base = buf_base + (idx * ENGRAM_SLOT_FLOATS * 4) as u64;
                let params = ApplyEngram {
                    hidden: session.at(hidden),
                    key: slot_base + (ENGRAM_KEY_OFF * 4) as u64,
                    value: slot_base + (ENGRAM_VAL_OFF * 4) as u64,
                    mask: slot_base + (ENGRAM_MASK_OFF * 4) as u64,
                    gate_temp: cfg.gate_temp,
                    gate_bias: cfg.gate_bias,
                };
                self.launch(self.kernels.apply_engram, &params, (tokens, 1, 1), THREADS)?;
            }
        }
        Ok(())
    }

    /// Returns the states that feed the output layer.
    fn launch_layers(&self, session: &GpuSession, tokens: usize, stop_after_run: Option<usize>) -> Result<Vec<u32>> {
        let mut hidden = self.layout.embedding;
        self.launch_engrams_at(session, 0, hidden, tokens)?;
        let mut blocks: Vec<u32> = Vec::new();
        let mut run = 0;
        let mut layer = |i: usize, hidden: u32, blocks: &mut Vec<u32>, gated: bool| {
            let done_run = run;
            self.launch_layer(session, tokens, run, i, hidden, blocks, gated)?;
            run += 1;
            let next_hidden = self.layout.hidden[done_run];
            self.launch_engrams_at(session, run, next_hidden, tokens)?;
            anyhow::Ok((next_hidden, stop_after_run == Some(done_run)))
        };
        for i in 0..LOOP.start {
            let (next, stop) = layer(i, hidden, &mut blocks, false)?;
            hidden = next;
            if stop {
                return Ok(blocks);
            }
        }
        let start = (hidden, blocks.clone());
        for pass in 0..PASSES {
            // Later passes restart from the same input, plus messages from the previous pass.
            if pass > 0 {
                let previous = &blocks[start.1.len() + 1..];
                ensure!(previous.len() == 1, "unexpected loop shape");
                let prepare = PrepareMessages {
                    states: [session.at(previous[0]), session.at(hidden)],
                    query: self.message_input,
                    down: self.gate_down,
                    messages: session.at(self.layout.messages),
                    lows: session.at(self.layout.message_lows),
                };
                self.launch(self.kernels.prepare_messages, &prepare, (MESSAGES, tokens, 1), THREADS)?;
                (hidden, blocks) = start.clone();
            }
            for i in LOOP {
                let (next, stop) = layer(i, hidden, &mut blocks, pass > 0)?;
                hidden = next;
                if stop {
                    return Ok(blocks);
                }
            }
        }
        for i in LOOP.end..LAYERS {
            let (next, stop) = layer(i, hidden, &mut blocks, false)?;
            hidden = next;
            if stop {
                return Ok(blocks);
            }
        }
        blocks.push(hidden);
        Ok(blocks)
    }

    fn launch<P>(&self, kernel: Kernel, params: &P, grid: (usize, usize, usize), threads: usize) -> Result<()> {
        // SAFETY: the structs above match the kernels', the layout reserves room for whole batches, and
        // sessions and weights outlive the wait at the end of each step.
        unsafe { self.gpu.launch(kernel, params, grid, threads) }
    }

    /// Build up to three inputs of a layer. Each comes with its message's number, if it gets one.
    #[allow(clippy::too_many_arguments)]
    fn launch_kv_codec_attend(
        &self,
        session: &GpuSession,
        run: usize,
        at: &LayerAt,
        cache_k: Address,
        cache_v: Address,
        tokens: usize,
    ) -> Result<()> {
        let (Some(kc), Some(kcs)) = (&self.kv_codec, &session.kv_codec) else {
            return Ok(());
        };
        let fi = crate::kv_codec::full_run_index(run).expect("full run index");
        let rd = &kc.runs[fi];
        let l = &self.layout;
        let k = &self.kernels;
        let on_gpu = |offset: u32| session.at(offset);
        let position = session.position as u32;
        if kc.version == 2 {
            let code_base = kcs.codes[rd.group].address();
            let (code_v_off, scale_k_off, scale_v_off) = kcs.v2_offs[rd.group];
            let code_k = code_base;
            let code_v = code_base + code_v_off;
            let scale_k = code_base + scale_k_off;
            let scale_v = code_base + scale_v_off;
            for first_tok in (0..tokens).step_by(KVC2_CHUNK) {
                let chunk = (tokens - first_tok).min(KVC2_CHUNK);
                let max_t = session.position + first_tok + chunk - 1;
                if max_t >= kc.sinks + kc.recent {
                    let fold = KvCodec2FoldQ {
                        q: on_gpu(l.q),
                        wk: rd.wk,
                        mu_k: rd.mu_k,
                        q_tilde: kcs.q_tilde,
                        b_mean: kcs.b_mean,
                        first_tok: first_tok as u32,
                        rank_k: rd.rank_k as u32,
                    };
                    self.launch(k.kv_codec2_fold_q, &fold, (KV_HEADS, chunk, 1), THREADS)?;
                    let mut tok_in_chunk = 0usize;
                    let r128 = rd.rank_k <= 128 && rd.rank_v <= 128;
                    let widths: &[(usize, Kernel)] = if r128 {
                        &[
                            (16usize, k.kv_codec2_attend_w16_r128),
                            (8usize, k.kv_codec2_attend_w8_r128),
                            (4usize, k.kv_codec2_attend_w4_r128),
                            (2usize, k.kv_codec2_attend_w2_r128),
                            (1usize, k.kv_codec2_attend_w1_r128),
                        ]
                    } else {
                        &[
                            (8usize, k.kv_codec2_attend_w8),
                            (4usize, k.kv_codec2_attend_w4),
                            (2usize, k.kv_codec2_attend_w2),
                            (1usize, k.kv_codec2_attend_w1),
                        ]
                    };
                    for &(w, kernel) in widths {
                        let count_w = (chunk - tok_in_chunk) / w;
                        if count_w > 0 {
                            let attend = KvCodec2Attend {
                                rel: on_gpu(l.rel),
                                profiles: at.profiles,
                                code_k,
                                code_v,
                                scale_k,
                                scale_v,
                                q_tilde: kcs.q_tilde,
                                b_mean: kcs.b_mean,
                                scores: kcs.scores,
                                sums: kcs.sums,
                                first_tok: first_tok as u32,
                                tok_in_chunk: tok_in_chunk as u32,
                                position,
                                sinks: kc.sinks as u32,
                                recent: kc.recent as u32,
                                rank_k: rd.rank_k as u32,
                                rank_v: rd.rank_v as u32,
                                pos_stride: session.context as u32,
                            };
                            self.launch(kernel, &attend, (KV_HEADS * KVC_SPLITS, count_w, 1), 128)?;
                            tok_in_chunk += count_w * w;
                        }
                    }
                }
                let finish = KvCodecFinish {
                    q: on_gpu(l.q),
                    rel: on_gpu(l.rel),
                    sinks_act: on_gpu(l.sinks),
                    gate: on_gpu(l.raw[2]),
                    profiles: at.profiles,
                    cache_k,
                    cache_v,
                    wv: rd.wv,
                    mu_v: rd.mu_v,
                    scores: kcs.scores,
                    sums: kcs.sums,
                    out: on_gpu(l.attended),
                    first_tok: first_tok as u32,
                    position,
                    sinks: kc.sinks as u32,
                    recent: kc.recent as u32,
                    rank: rd.rank_v as u32,
                };
                self.launch(k.kv_codec_finish, &finish, (KV_HEADS, chunk, 1), HEAD_DIM)?;
            }
            return Ok(());
        }
        for first_tok in (0..tokens).step_by(KVC_CHUNK) {
            let chunk = (tokens - first_tok).min(KVC_CHUNK);
            let max_t = session.position + first_tok + chunk - 1;
            if max_t >= kc.sinks + kc.recent {
                let fold = KvCodecFoldQ {
                    q: on_gpu(l.q),
                    wk: rd.wk,
                    mu_k: rd.mu_k,
                    q_tilde: kcs.q_tilde,
                    b_mean: kcs.b_mean,
                    first_tok: first_tok as u32,
                    rank: rd.rank as u32,
                    chunk: chunk as u32,
                    _pad: 0,
                };
                self.launch(k.kv_codec_fold_q, &fold, (KV_HEADS, rd.rank.div_ceil(128), 1), 128)?;
                let total_rows = chunk * HEADS;
                let attend = KvCodecAttend {
                    rel: on_gpu(l.rel),
                    profiles: at.profiles,
                    codes: kcs.codes[rd.group].address(),
                    q_tilde: kcs.q_tilde,
                    b_mean: kcs.b_mean,
                    scores: kcs.scores,
                    sums: kcs.sums,
                    first_tok: first_tok as u32,
                    position,
                    sinks: kc.sinks as u32,
                    recent: kc.recent as u32,
                    rank: rd.rank as u32,
                    total_rows: total_rows as u32,
                };
                let warps = rd.rank.div_ceil(128).max(1);
                let attend_k = if rd.rank <= 2048 {
                    k.kv_codec_attend_2k
                } else {
                    k.kv_codec_attend_4k
                };
                self.launch(attend_k, &attend, (KVC_SPLITS, total_rows.div_ceil(16), 1), warps * 32)?;
            }
            let finish = KvCodecFinish {
                q: on_gpu(l.q),
                rel: on_gpu(l.rel),
                sinks_act: on_gpu(l.sinks),
                gate: on_gpu(l.raw[2]),
                profiles: at.profiles,
                cache_k,
                cache_v,
                wv: rd.wv,
                mu_v: rd.mu_v,
                scores: kcs.scores,
                sums: kcs.sums,
                out: on_gpu(l.attended),
                first_tok: first_tok as u32,
                position,
                sinks: kc.sinks as u32,
                recent: kc.recent as u32,
                rank: rd.rank as u32,
            };
            self.launch(k.kv_codec_finish, &finish, (KV_HEADS, chunk, 1), HEAD_DIM)?;
        }
        Ok(())
    }

    fn launch_kv_codec_pack(&self, session: &GpuSession, tokens: usize) -> Result<()> {
        let (Some(kc), Some(kcs)) = (&self.kv_codec, &session.kv_codec) else {
            return Ok(());
        };
        let end_pos = session.position + tokens;
        if end_pos <= kc.sinks {
            return Ok(());
        }
        let start_pos = session.position.max(kc.sinks);
        let count = end_pos - start_pos;
        let base = session.cache.address();
        for (g, gc) in kc.groups.iter().enumerate() {
            let mut cache_k = [0u64; 3];
            let mut cache_v = [0u64; 3];
            for (m, &run) in gc.runs.iter().enumerate() {
                let (start, cap) = session.cache_at[run];
                let k_addr = base + u64::from(start) * 2;
                cache_k[m] = k_addr;
                cache_v[m] = k_addr + u64::from(cap) * (KV_DIM * 2) as u64;
            }
            if kc.version == 2 {
                let code_base = kcs.codes[g].address();
                let (code_v_off, scale_k_off, scale_v_off) = kcs.v2_offs[g];
                let params = KvCodec2Encode {
                    enc_k: gc.enc,
                    bias_k: gc.bias,
                    enc_v: gc.enc_v,
                    bias_v: gc.bias_v,
                    cache_k,
                    cache_v,
                    code_k: code_base,
                    code_v: code_base + code_v_off,
                    scale_k: code_base + scale_k_off,
                    scale_v: code_base + scale_v_off,
                    rank_k: gc.rank_k as u32,
                    rank_v: gc.rank_v as u32,
                    n_runs: gc.runs.len() as u32,
                    start_pos: start_pos as u32,
                    sinks: kc.sinks as u32,
                    pos_stride: session.context as u32,
                };
                self.launch(self.kernels.kv_codec2_encode, &params, (KV_HEADS, count, 1), THREADS)?;
            } else {
                let params = KvCodecEncode {
                    enc: gc.enc,
                    bias: gc.bias,
                    cache_k,
                    cache_v,
                    codes: kcs.codes[g].address(),
                    rank: gc.rank as u32,
                    n_runs: gc.runs.len() as u32,
                    start_pos: start_pos as u32,
                    sinks: kc.sinks as u32,
                    count: count as u32,
                    _pad: 0,
                };
                self.launch(
                    self.kernels.kv_codec_encode,
                    &params,
                    (gc.rank / 8, count.div_ceil(8), 1),
                    128,
                )?;
            }
        }
        Ok(())
    }

    fn launch_mixes(&self, session: &GpuSession, mixes: &[(Option<usize>, Mix)], tokens: usize) -> Result<()> {
        let grid = (tokens, mixes.len(), 1);
        let mut all = [Mix::default(); 3];
        for (to, (_, mix)) in all.iter_mut().zip(mixes) {
            *to = *mix;
        }
        if mixes.iter().all(|(message, _)| message.is_some()) {
            let mut first = all;
            let mut blends = Blends {
                blend: [Blend::default(); 3],
                first: 0,
                unused: 0,
            };
            for (n, (message, mix)) in mixes.iter().enumerate() {
                let message = message.unwrap_or_default();
                let message_at = |start: u32, len: usize| session.at(start + (message * len) as u32);
                let weight_at = |start: Address, len: usize| start + (message * len * 2) as u64;
                first[n].gated = 1;
                first[n].down = weight_at(self.gate_down, GATE_RANK * 2 * HIDDEN);
                first[n].message_low = message_at(self.layout.message_lows, GATE_RANK);
                blends.blend[n] = Blend {
                    x: mix.out,
                    message: message_at(self.layout.messages, HIDDEN),
                    low: mix.low,
                    forget: weight_at(self.gate_forget, HIDDEN * GATE_RANK),
                    gain: weight_at(self.gate_gain, HIDDEN * GATE_RANK),
                };
                // Only normalizing and rotating is left.
                (all[n].states[0], all[n].count) = (mix.out, 0);
            }
            self.launch(self.kernels.mix_inputs, &first, grid, THREADS)?;
            let rows = (GATE_RANK / WARPS, tokens, mixes.len());
            self.launch(self.kernels.project_gates, &first, rows, MUL_THREADS)?;
            for (&kernel, width) in self.kernels.blend_messages.iter().zip(BLEND_WIDTHS) {
                let groups = (tokens - blends.first as usize) / width;
                if groups > 0 {
                    let blocks = (HIDDEN / THREADS, groups, mixes.len());
                    self.launch(kernel, &blends, blocks, THREADS)?;
                    blends.first += (groups * width) as u32;
                }
            }
        }
        self.launch(self.kernels.mix_inputs, &all, grid, THREADS)
    }

    fn launch_products(&self, table: Table, jobs: &[Job], count: usize) -> Result<()> {
        // SAFETY: as in `launch`.
        unsafe { self.multiplier.launch(&self.gpu, table, jobs, count) }
    }

    fn launch_majorana_dense(
        &self,
        session: &GpuSession,
        w: &MajoranaWeightAt,
        all_hash: bool,
        x: Address,
        out: Address,
        count: usize,
    ) -> Result<()> {
        let maj = self.majorana.as_ref().expect("Majorana GPU state");
        let l = &self.layout;
        let xr = session.at(l.majorana_xr);
        let z = session.at(l.majorana_z);
        let blk_in = if w.rot_in > 1 { w.rot_in } else { w.n.min(128) };
        let rot_in = MajoranaRotIn {
            w: *w,
            x,
            xr,
            experts: 0,
            x_per_token: 0,
            blk: blk_in,
        };
        self.launch(
            self.kernels.majorana_rotate_in,
            &rot_in,
            ((w.n / blk_in) as usize, count, 1),
            THREADS,
        )?;
        let mb = (w.m / 16) as usize;
        let sm = self.gpu.sm_count();
        let (kernels, max_blocks) = if all_hash {
            (&self.kernels.majorana_hash_mm, sm * 6)
        } else {
            (&self.kernels.majorana_mm, sm * 4)
        };
        let mut first = 0usize;
        // Full groups of 16 first, then the remainder in a single padded pass so weights are read once.
        let full16 = count / 16;
        if full16 > 0 {
            let total_items = full16 * mb.div_ceil(4);
            let mm = MajoranaMm {
                w: *w,
                lut: maj.lut,
                xr,
                z,
                out,
                tasks: 0,
                users: 0,
                experts: 0,
                first: 0,
                count: (full16 * 16) as u32,
                is_moe: 0,
                total_items: total_items as u32,
            };
            self.launch(kernels[0], &mm, (total_items.min(sm * 8), 1, 1), THREADS)?;
            first = full16 * 16;
        }
        let rem = count - first;
        if rem > 0 {
            let w_idx = match rem {
                1 => 4,
                2 => 3,
                3..=4 => 2,
                5..=8 => 1,
                _ => 0,
            };
            let kern = kernels[w_idx];
            let total_items = mb.div_ceil(4);
            let mm = MajoranaMm {
                w: *w,
                lut: maj.lut,
                xr,
                z,
                out,
                tasks: 0,
                users: 0,
                experts: 0,
                first: first as u32,
                count: rem as u32,
                is_moe: 0,
                total_items: total_items as u32,
            };
            self.launch(kern, &mm, (total_items.min(max_blocks), 1, 1), THREADS)?;
        }
        if w.rot_out > 1 {
            let blk_out = w.rot_out;
            let rot_out = MajoranaRotOut {
                w: *w,
                z,
                out,
                experts: 0,
                blk: blk_out,
                unused1: 0,
            };
            self.launch(
                self.kernels.majorana_rotate_out,
                &rot_out,
                ((w.m / blk_out) as usize, count, 1),
                THREADS,
            )?;
        }
        Ok(())
    }

    fn launch_majorana_attn5(
        &self,
        session: &GpuSession,
        ml: &MajoranaLayerAt,
        inputs: usize,
        tokens: usize,
    ) -> Result<()> {
        let sm = self.gpu.sm_count();
        let maj = self.majorana.as_ref().expect("Majorana GPU state");
        let l = &self.layout;
        let on_gpu = |pos: u32| session.at(pos);
        let w = [ml.attn[0], ml.attn[1], ml.attn[2], ml.attn[3], ml.attn[4]];
        let in_idx = [0, 0, 0, 1, 2];
        let x = std::array::from_fn(|n| on_gpu(l.inputs[in_idx[n] % inputs]));
        let xr = std::array::from_fn(|n| on_gpu(l.majorana_xr + (n * tokens * HIDDEN) as u32));
        let mut z_off = l.majorana_z;
        let mut z = [0u64; 5];
        for n in 0..5 {
            z[n] = on_gpu(z_off);
            z_off += (tokens * w[n].m as usize) as u32;
        }
        let out = std::array::from_fn(|n| on_gpu(l.raw[n]));
        let max_in_blks = w
            .iter()
            .map(|wt| (wt.n / if wt.rot_in > 1 { wt.rot_in } else { 128 }) as usize)
            .max()
            .unwrap_or(1);
        let max_out_blks = w
            .iter()
            .map(|wt| {
                if wt.rot_out > 1 {
                    (wt.m / wt.rot_out) as usize
                } else {
                    0
                }
            })
            .max()
            .unwrap_or(0);
        let mut p = MajoranaAttn5 {
            w,
            x,
            xr,
            z,
            out,
            lut: maj.lut,
            first: 0,
            count: tokens as u32,
            total_items: 0,
            unused: 0,
        };
        self.launch(
            self.kernels.majorana_attn5_rot_in,
            &p,
            (max_in_blks, 5 * tokens, 1),
            THREADS,
        )?;
        let mut first = 0usize;
        let full16 = tokens / 16;
        if full16 > 0 {
            let per_group: usize = w.iter().map(|wt| ((wt.m / 16) as usize).div_ceil(4)).sum();
            let total_items = full16 * per_group;
            p.first = 0;
            p.count = (full16 * 16) as u32;
            p.total_items = total_items as u32;
            self.launch(
                self.kernels.majorana_attn5_mm[0],
                &p,
                (total_items.min(sm * 8), 1, 1),
                THREADS,
            )?;
            first = full16 * 16;
        }
        let rem = tokens - first;
        if rem > 0 {
            let w_idx = match rem {
                1 => 4,
                2 => 3,
                3..=4 => 2,
                5..=8 => 1,
                _ => 0,
            };
            let per_group: usize = w.iter().map(|wt| ((wt.m / 16) as usize).div_ceil(4)).sum();
            p.first = first as u32;
            p.count = rem as u32;
            p.total_items = per_group as u32;
            self.launch(
                self.kernels.majorana_attn5_mm[w_idx],
                &p,
                (per_group.min(sm * 6), 1, 1),
                THREADS,
            )?;
        }
        p.count = tokens as u32;
        if max_out_blks > 0 {
            self.launch(
                self.kernels.majorana_attn5_rot_out,
                &p,
                (max_out_blks, 5 * tokens, 1),
                THREADS,
            )?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_majorana_moe_pair(
        &self,
        session: &GpuSession,
        run: usize,
        gu: &MajoranaWeightAt,
        dn: &MajoranaWeightAt,
        x: Address,
        out: Address,
        tasks: &Tasks,
        tokens: usize,
    ) -> Result<()> {
        let max_moe_blocks = self.gpu.sm_count() * 4;
        let maj = self.majorana.as_ref().expect("Majorana GPU state");
        let l = &self.layout;
        let xr = session.at(l.majorana_xr);
        let z = session.at(l.majorana_z);
        let experts = session.experts.address() + (run * PICKS * 4) as u64;
        let n_slots = tokens * TOP_K;
        let start = session.tasks.address() + (run * TASKS_LEN * 4) as u64;

        // 1. gate_up input rotation + matmul (writes pre-FWHT z).
        let blk_in = if gu.rot_in > 1 { gu.rot_in } else { gu.n.min(128) };
        let rot_in = MajoranaRotIn {
            w: *gu,
            x,
            xr,
            experts,
            x_per_token: 1,
            blk: blk_in,
        };
        self.launch(
            self.kernels.majorana_rotate_in,
            &rot_in,
            ((gu.n / blk_in) as usize, n_slots * gu.n_part as usize, 1),
            THREADS,
        )?;
        let mut mm = MajoranaMm {
            w: *gu,
            lut: maj.lut,
            xr,
            z,
            out: 0,
            tasks: if tasks.grouped { start } else { 0 },
            users: start + PICKS as u64 * 4,
            experts,
            first: 0,
            count: 0,
            is_moe: 1,
            total_items: 0,
        };
        for ((&kernel, &width), &count) in self.kernels.majorana_mm.iter().zip(&WIDTHS).zip(&tasks.counts) {
            if count > 0 {
                let gu_blocks = gu.n_part as usize * ((gu.m / 16) as usize).div_ceil(4);
                let total_items = count * gu_blocks;
                mm.count = count as u32;
                mm.total_items = total_items as u32;
                let max_b = if width >= 4 {
                    self.gpu.sm_count() * 8
                } else {
                    max_moe_blocks
                };
                self.launch(kernel, &mm, (total_items.min(max_b), 1, 1), THREADS)?;
                mm.tasks += count as u64 * 4;
            }
        }

        // 2. Fused gate_up output FWHT + activation + down input FWHT (z -> xr).
        let mid = MajoranaMoeMid {
            gu: *gu,
            dn: *dn,
            z_gu: z,
            xr_dn: xr,
            experts,
        };
        self.launch(self.kernels.majorana_moe_mid, &mid, (n_slots, 1, 1), THREADS)?;

        // 3. down matmul (xr -> z) + output rotation (z -> out).
        mm.w = *dn;
        mm.tasks = if tasks.grouped { start } else { 0 };
        for ((&kernel, &width), &count) in self.kernels.majorana_mm.iter().zip(&WIDTHS).zip(&tasks.counts) {
            if count > 0 {
                let dn_blocks = dn.n_part as usize * ((dn.m / 16) as usize).div_ceil(4);
                let total_items = count * dn_blocks;
                mm.count = count as u32;
                mm.total_items = total_items as u32;
                let max_b = if width >= 4 {
                    self.gpu.sm_count() * 8
                } else {
                    max_moe_blocks
                };
                self.launch(kernel, &mm, (total_items.min(max_b), 1, 1), THREADS)?;
                mm.tasks += count as u64 * 4;
            }
        }
        let blk_out = if dn.rot_out > 1 { dn.rot_out } else { dn.m.min(128) };
        let rot_out = MajoranaRotOut {
            w: *dn,
            z,
            out,
            experts,
            blk: blk_out,
            unused1: 0,
        };
        self.launch(
            self.kernels.majorana_rotate_out,
            &rot_out,
            ((dn.m / blk_out) as usize, n_slots * dn.n_part as usize, 1),
            THREADS,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_layer(
        &self,
        session: &GpuSession,
        tokens: usize,
        run: usize,
        i: usize,
        hidden: u32,
        blocks: &mut Vec<u32>,
        gated: bool,
    ) -> Result<()> {
        let (at, l, k) = (&self.layers[i], &self.layout, &self.kernels);
        let full = self.model.layer_full(i);
        let on_gpu = |position: u32| session.at(position);
        let position = session.position as u32;
        let bank = session.batches % 2;
        let history: [History; 4] = std::array::from_fn(|n| History {
            last: on_gpu(l.history[run][n][bank] + (session.undone * HISTORY[n]) as u32),
            next: on_gpu(l.history[run][n][1 - bank]),
        });
        let saved = (PAST + MAX_UNDO.min(tokens - 1)) as u32;
        // `which` is 0 to 2 for query, key and value, or 3 for the MLP.
        let input = |states: &[u32], query: Option<Address>, which: usize, norm, rotation, out: u32, rotated: u32| {
            let mut mix = Mix {
                norm,
                rotation,
                out: on_gpu(out),
                rotated: on_gpu(rotated),
                low: on_gpu(l.gate_lows[which]),
                scale: on_gpu(l.gate_scales[which]),
                ..Mix::default()
            };
            match query {
                Some(query) => {
                    for (to, &state) in mix.states.iter_mut().zip(states) {
                        *to = on_gpu(state);
                    }
                    (mix.count, mix.query) = (states.len() as u32, query);
                }
                None => mix.states[0] = on_gpu(hidden),
            }
            (gated.then(|| (i - LOOP.start) * 4 + which), mix)
        };

        // Attention inputs: one, or separate ones for query, key and value.
        let states: Vec<u32> = blocks.iter().copied().chain([hidden]).collect();
        let inputs = if gated { 3 } else { at.input_norms.len() };
        let mixes: Vec<_> = (0..inputs)
            .map(|n| {
                let query = (!at.attn_input.is_empty()).then(|| at.attn_input[n % at.attn_input.len()]);
                let norm = at.input_norms[n % at.input_norms.len()];
                input(
                    &states,
                    query,
                    n,
                    norm,
                    at.attn_rotation,
                    l.inputs[n],
                    l.rotated_inputs[n],
                )
            })
            .collect();
        self.launch_mixes(session, &mixes, tokens)?;

        // Start a correction, and return what's needed to finish it.
        let low_rank = |jobs: &mut Vec<Job>, low: Option<(Address, Address, u32)>, x, cols, z| {
            low.map_or(LowRankAt::default(), |(a, b, rank)| {
                jobs.push(Job::dense_half(b, x, cols, z, rank as usize));
                LowRankAt { a, z, rank, unused: 0 }
            })
        };
        let q_low = if let Some(maj) = &self.majorana {
            let ml = &maj.layers[i];
            if ml.attn5_hash {
                self.launch_majorana_attn5(session, ml, inputs, tokens)?;
            } else {
                for (n, input_idx) in [0, 0, 0, 1, 2].into_iter().enumerate() {
                    self.launch_majorana_dense(
                        session,
                        &ml.attn[n],
                        false,
                        on_gpu(l.inputs[input_idx % inputs]),
                        on_gpu(l.raw[n]),
                        tokens,
                    )?;
                }
            }
            let sink = Job::dense(at.sink, on_gpu(l.inputs[0]), HIDDEN, on_gpu(l.sinks), HEADS);
            self.launch_products(Table::Expert, &[sink], tokens)?;
            LowRankAt::default()
        } else {
            let [q, rel, out_gate, key, value, _] = self.neutrino_model().layers[i].matrices();
            let mut jobs = Vec::new();
            for (n, (m, input_idx)) in [(q, 0), (rel, 0), (out_gate, 0), (key, 1), (value, 2)]
                .into_iter()
                .enumerate()
            {
                let x = on_gpu(l.rotated_inputs[input_idx % inputs]);
                jobs.push(self.multiplier.job(m, x, at.scales[n], on_gpu(l.raw[n]))?);
            }
            let q_low = low_rank(&mut jobs, at.q_low, on_gpu(l.inputs[0]), HIDDEN, on_gpu(l.q_low));
            jobs.push(Job::dense(at.sink, on_gpu(l.inputs[0]), HIDDEN, on_gpu(l.sinks), HEADS));
            self.launch_products(Table::Expert, &jobs, tokens)?;
            q_low
        };

        let prepare_q = PrepareQ {
            q: on_gpu(l.raw[0]),
            rel: on_gpu(l.raw[1]),
            q_scale: at.q_scale,
            rel_scale: at.rel_scale,
            low: q_low,
            q_out: on_gpu(l.q),
            rel_out: on_gpu(l.rel),
            log_scale_floor: self.model.log_scale_floor(i),
            position,
        };
        let (start, capacity) = session.cache_at[run];
        let use_codec = full && self.kv_codec.is_some() && session.kv_codec.is_some();
        let format = if use_codec {
            KvFormat::Bits16
        } else {
            session.kv_format.of_layer(i)
        };
        // Keys, then values, then any scales of each.
        let mut parts = [0; 4];
        let mut part_at = session.cache.address() + u64::from(start) * 2;
        for (part, len) in parts.iter_mut().zip(format.parts()) {
            *part = part_at;
            part_at += u64::from(capacity) * *len as u64;
        }
        let small = format == KvFormat::Bits8;
        // Where the batch goes on somewhere else, if it gets that far: in the next piece of the text, or at the start of
        // a sliding layer's ring (or hot ring wrap for `--kv-codec`).
        let (first_entry, boundary, next_entry) = if let Some(kc) = self.kv_codec.as_ref().filter(|_| use_codec) {
            let pos = session.position;
            if pos < kc.sinks {
                (pos, kc.sinks - pos, kc.sinks + (kc.sinks % crate::kv_codec::HOT_RING))
            } else {
                let r0 = pos % crate::kv_codec::HOT_RING;
                (kc.sinks + r0, crate::kv_codec::HOT_RING - r0, kc.sinks)
            }
        } else if full {
            let boundary = PIECE - session.position % PIECE;
            let next = if boundary < tokens {
                session.pieces.entry(session.position + boundary)
            } else {
                0
            };
            (session.pieces.entry(session.position), boundary, next)
        } else {
            let first = session.position % capacity as usize;
            (first, capacity as usize - first, 0)
        };
        let prepare_kv = [0, 1].map(|n| {
            let conv = [at.k_conv, at.v_conv][n];
            PrepareKv {
                raw: on_gpu(l.raw[3 + n]),
                input: on_gpu(l.inputs[(1 + n) % inputs]),
                conv,
                history: history[n],
                cache: parts[n],
                scales: parts[2 + n],
                dynamic: u32::from(conv.project != 0),
                is_key: u32::from(n == 0),
                tokens: tokens as u32,
                small: u32::from(small),
                saved,
                first_entry: first_entry as u32,
                boundary: boundary as u32,
                next_entry: next_entry as u32,
            }
        });
        let prepare = PrepareHeads {
            q: prepare_q,
            kv: prepare_kv,
        };
        let groups = (HEADS + 2 * KV_HEADS) / WARPS;
        self.launch(k.prepare_heads, &prepare, (groups, tokens, 1), MUL_THREADS)?;

        if use_codec {
            self.launch_kv_codec_attend(session, run, at, parts[0], parts[1], tokens)?;
        } else {
            let splits = if full { FULL_SPLITS } else { SLIDING_SPLITS };
            let mut attend = Attend {
                q: on_gpu(l.q),
                rel: on_gpu(l.rel),
                sinks: on_gpu(l.sinks),
                gate: on_gpu(l.raw[2]),
                profiles: at.profiles,
                keys: parts[0],
                values: parts[1],
                key_scales: parts[2],
                value_scales: parts[3],
                scores: on_gpu(l.scores),
                sums: on_gpu(l.sums),
                out: on_gpu(l.attended),
                capacity,
                position,
                window: if full { i32::MAX as u32 } else { session.window as u32 },
                splits: splits as u32,
                first: 0,
                list_len: list_len(session.context) as u32,
                lists: { session.lists.as_ref() }.filter(|_| full).map_or(0, Buffer::address),
            };
            for (&kernel, width) in k.attend[usize::from(small)].iter().zip(ATTEND_WIDTHS) {
                let groups = (tokens - attend.first as usize) / width;
                if groups > 0 {
                    self.launch(kernel, &attend, (KV_HEADS * splits / WARPS, groups, 1), MUL_THREADS)?;
                    attend.first += (groups * width) as u32;
                }
            }
            self.launch(k.finish_attend, &attend, (HEADS / WARPS, tokens, 1), MUL_THREADS)?;
        }

        let o_low = if let Some(maj) = &self.majorana {
            self.launch_majorana_dense(
                session,
                &maj.layers[i].attn[5],
                maj.layers[i].o_hash,
                on_gpu(l.attended),
                on_gpu(l.raw[5]),
                tokens,
            )?;
            LowRankAt::default()
        } else {
            let o = self.neutrino_model().layers[i].matrices()[5];
            let rotate = Rotate {
                input: on_gpu(l.attended),
                rotation: at.o_rotation,
                rotated: on_gpu(l.rotated_o),
            };
            self.launch(k.rotate_attended, &rotate, (tokens, 1, 1), THREADS)?;
            let mut jobs = vec![
                self.multiplier
                    .job(o, on_gpu(l.rotated_o), at.scales[5], on_gpu(l.raw[5]))?,
            ];
            let o_low = low_rank(&mut jobs, at.o_low, on_gpu(l.attended), Q_DIM, on_gpu(l.o_low));
            self.launch_products(Table::Expert, &jobs, tokens)?;
            o_low
        };

        let starts_block = i.is_multiple_of(BLOCK);
        let finish = FinishAttention {
            raw: on_gpu(l.raw[5]),
            low: o_low,
            conv: at.attn_conv,
            history: history[2],
            hidden: if starts_block { 0 } else { on_gpu(hidden) },
            out: on_gpu(l.residual[run]),
            tokens: tokens as u32,
            saved,
        };
        self.launch(k.finish_attention, &finish, (HIDDEN / THREADS, 1, 1), THREADS)?;
        if starts_block {
            blocks.push(hidden);
        }

        let states: Vec<u32> = blocks.iter().copied().chain([l.residual[run]]).collect();
        let mix = input(
            &states,
            Some(at.mlp_input),
            3,
            at.mlp_norm,
            at.gate_up_rotation,
            l.mlp,
            l.rotated_mlp,
        );
        self.launch_mixes(session, &[mix], tokens)?;
        let router = if self.majorana.is_some() {
            Job::dense(at.router, on_gpu(l.mlp), HIDDEN, on_gpu(l.router), EXPERTS)
        } else {
            Job::dense_half(at.router, on_gpu(l.mlp), HIDDEN, on_gpu(l.router), EXPERTS)
        };
        self.launch_products(Table::Expert, &[router], tokens)?;
        let expert_weights = on_gpu(l.expert_weights + (run * PICKS) as u32);
        let router = Router {
            logits: on_gpu(l.router),
            bias: at.router_bias,
            experts: session.experts.address() + (run * PICKS * 4) as u64,
            weights: expert_weights,
        };
        self.launch(k.route, &router, (tokens, 1, 1), EXPERTS)?;
        let tasks = self.group_picks(session, run, tokens)?;
        if let Some(maj) = &self.majorana {
            let ml = &maj.layers[i];
            self.launch_majorana_moe_pair(
                session,
                run,
                &ml.gate_up,
                &ml.down,
                on_gpu(l.mlp),
                on_gpu(l.down),
                &tasks,
                tokens,
            )?;
        } else {
            self.launch_experts(session, run, i, &tasks, 0)?;
            let activate = Rotate {
                input: on_gpu(l.gate_up),
                rotation: at.down_rotation,
                rotated: on_gpu(l.rotated_down),
            };
            self.launch(k.activate_experts, &activate, (TOP_K * tokens, 1, 1), THREADS)?;
            self.launch_experts(session, run, i, &tasks, 1)?;
        }
        let finish = FinishMlp {
            parts: on_gpu(l.down),
            weights: expert_weights,
            conv: at.mlp_conv,
            history: history[3],
            residual: on_gpu(l.residual[run]),
            out: on_gpu(l.hidden[run]),
            tokens: tokens as u32,
            saved,
        };
        self.launch(k.finish_mlp, &finish, (HIDDEN / THREADS, 1, 1), THREADS)
    }

    /// Collect the picks of each expert, and split them into tasks that decode it once. Returns the number
    /// of tasks of each of [`WIDTHS`]. With few tokens, every pick is a task of its own: few experts are picked
    /// twice, and reading back what was picked takes longer than decoding those again.
    fn group_picks(&self, session: &GpuSession, run: usize, tokens: usize) -> Result<Tasks> {
        let mut counts = [0; WIDTHS.len()];
        if tokens <= UNGROUPED {
            counts[WIDTHS.len() - 1] = tokens * TOP_K;
            return Ok(Tasks { counts, grouped: false });
        }
        let mut picked = vec![0u32; tokens * TOP_K];
        session.experts.read_into(run * PICKS * 4, &mut picked)?;
        // Users sorted by expert, and tasks as first position in `users` * 256 + expert.
        let mut sorted: Vec<u32> = (0..picked.len() as u32).collect();
        sorted.sort_by_key(|&pick| picked[pick as usize]);
        let experts: Vec<&[u32]> = sorted
            .chunk_by(|&a, &b| picked[a as usize] == picked[b as usize])
            .collect();
        // Tasks of 16 and of 8 are only made if there are enough of them for a kernel of their own.
        let mut widest = WIDTHS[0];
        for (width, least) in WIDTHS.into_iter().zip(WIDE_LEAST) {
            let tasks: usize = experts.iter().map(|same| tasks_of(same.len(), width, widest)).sum();
            if wide_blocks(tasks) >= least {
                break;
            }
            widest = width / 2;
        }
        let mut users: Vec<u32> = Vec::new();
        let mut tasks: [Vec<u32>; WIDTHS.len()] = Default::default();
        for same in experts {
            let expert = picked[same[0] as usize];
            ensure!(expert < EXPERTS as u32, "the router picked no valid expert");
            let mut left = same;
            while !left.is_empty() {
                let width = task_width(left.len(), widest);
                let (now, later) = left.split_at(width.min(left.len()));
                let index = WIDTHS.iter().position(|&w| w == width).expect("a known width");
                tasks[index].push(((users.len() as u32) << 8) | expert);
                users.extend(now);
                users.resize(users.len() + width - now.len(), now[0] | REPEATED);
                left = later;
            }
        }
        counts = std::array::from_fn(|n| tasks[n].len());
        let mut data = tasks.concat();
        data.resize(PICKS, 0);
        data.extend(users);
        session.tasks.write(run * TASKS_LEN * 4, &data)?;
        Ok(Tasks { counts, grouped: true })
    }

    /// Multiply the chosen experts' gate/up (part 0) or down (part 1) matrices.
    fn launch_experts(&self, session: &GpuSession, run: usize, layer: usize, tasks: &Tasks, part: usize) -> Result<()> {
        let l = &self.layout;
        let (payload, scales) = self.layers[layer].experts[part];
        let start = session.tasks.address() + (run * TASKS_LEN * 4) as u64;
        let mut params = ExpertMul {
            payload,
            lut: self.multiplier.table(Table::Expert),
            table: self.expert_table.address() + (layer * EXPERTS * 16) as u64,
            scales,
            x: session.at([l.rotated_mlp, l.rotated_down][part]),
            out: session.at([l.gate_up, l.down][part]),
            tasks: if tasks.grouped { start } else { 0 },
            users: start + PICKS as u64 * 4,
            experts: session.experts.address() + (run * PICKS * 4) as u64,
            count: 0,
            part: part as u32,
            chunks: [4, 2][part],
            x_stride: [HIDDEN, INTERMEDIATE][part] as u32,
        };
        for ((&kernel, &count), width) in self.kernels.expert_mul.iter().zip(&tasks.counts).zip(WIDTHS) {
            if count > 0 {
                params.count = count as u32;
                let blocks = if width <= NARROW {
                    count * HIDDEN / LANES
                } else {
                    wide_blocks(count)
                };
                self.launch(kernel, &params, (blocks, 1, 1), MUL_THREADS)?;
                params.tasks += count as u64 * 4;
            }
        }
        Ok(())
    }

    /// Final states for `count` tokens of the batch, starting at `first`.
    fn launch_final(
        &self,
        session: &GpuSession,
        states: &[u32],
        first: usize,
        count: usize,
        out: u32,
        rotated: u32,
    ) -> Result<()> {
        let mut mix = Mix {
            count: states.len() as u32,
            query: self.final_input,
            norm: self.final_norm,
            rotation: self.head_rotation,
            out: session.at(out),
            rotated: session.at(rotated),
            ..Mix::default()
        };
        for (to, state) in mix.states.iter_mut().zip(states) {
            *to = session.at(state + (first * HIDDEN) as u32);
        }
        self.launch_mixes(session, &[(None, mix)], count)
    }

    /// Output rows for `count` tokens of the batch, starting at `first`.
    fn launch_head(&self, session: &GpuSession, states: &[u32], first: usize, count: usize) -> Result<()> {
        let l = &self.layout;
        self.launch_final(session, states, first, count, l.last, l.rotated_mlp)?;
        let mut starts = [0; 5];
        if let Some(maj) = &self.majorana {
            for (t, tier) in maj.head_tiers.iter().enumerate() {
                self.launch_majorana_dense(
                    session,
                    tier,
                    maj.head_hash[t],
                    session.at(l.last),
                    session.at(l.rows[t]),
                    count,
                )?;
                starts[t + 1] = starts[t] + tier.m;
            }
            let special = Job::dense(
                self.special,
                session.at(l.last),
                HIDDEN,
                session.at(l.rows[3]),
                maj.head_dense_rows,
            );
            self.launch_products(Table::Vocab, &[special], count)?;
            starts[4] = starts[3] + maj.head_dense_rows as u32;
        } else {
            let head = &self.neutrino_model().head;
            let tiers = head.tiers.iter().zip(&self.head_scales).zip(&l.rows);
            let mut jobs: Vec<Job> = tiers
                .map(|((m, &scales), &rows)| {
                    self.multiplier
                        .job(m, session.at(l.rotated_mlp), scales, session.at(rows))
                })
                .collect::<Result<_>>()?;
            let special = head.special.len() / HIDDEN;
            jobs.push(Job::dense(
                self.special,
                session.at(l.last),
                HIDDEN,
                session.at(l.rows[3]),
                special,
            ));
            self.launch_products(Table::Vocab, &jobs, count)?;
            for (n, rows) in head.tiers.iter().map(Matrix::rows).chain([special]).enumerate() {
                starts[n + 1] = starts[n] + rows as u32;
            }
        }
        let tokens = self.model.vocab_len();
        let finish = FinishLogits {
            rows: l.rows.map(|rows| session.at(rows)),
            starts,
            tokens: tokens as u32,
            row_of_token: self.row_of_token.address(),
            out: session.at(l.logits),
        };
        let blocks = tokens.div_ceil(THREADS);
        self.launch(self.kernels.finish_logits, &finish, (blocks, count, 1), THREADS)
    }

    /// Read back activations.
    fn read(&self, session: &GpuSession, at: u32, len: usize) -> Result<Vec<f32>> {
        let mut out = vec![0.0; len];
        session.activations.read_into(at as usize * 4, &mut out)?;
        Ok(out)
    }

    /// Logits from output number `i` of the last batch.
    fn logits(&self, session: &GpuSession, i: usize) -> Result<Vec<f32>> {
        let len = self.model.vocab_len();
        self.read(session, self.layout.logits + (i * len) as u32, len)
    }

    /// Run tokens on both the GPU and CPU, and compare every layer run of every token.
    pub fn compare_with_cpu(&self, tokens: &[u32]) -> Result<Vec<Comparison>> {
        let mut session = self.session(tokens.len())?;
        let on_gpu = |token: u32| -> Result<OneToken> {
            let logits = self.forward(&mut session, &[token], true)?.context("no logits")?;
            let picks = |run: usize| {
                let mut picks = [0u32; TOP_K];
                session.experts.read_into(run * PICKS * 4, &mut picks)?;
                Ok(picks.map(|e| e as usize).to_vec())
            };
            Ok(OneToken {
                picks: (0..RUNS).map(picks).collect::<Result<_>>()?,
                hidden: self
                    .layout
                    .hidden
                    .iter()
                    .map(|&at| self.read(&session, at, HIDDEN))
                    .collect::<Result<_>>()?,
                logits,
            })
        };
        match self.model {
            Source::Neutrino(model) => compare_with_cpu(model, tokens, on_gpu),
            Source::Majorana(model) => compare_with_cpu_majorana(model, tokens, on_gpu),
        }
    }
}

/// Marks picks that only fill up a task, as in the kernels.
const REPEATED: u32 = 1 << 31;

/// The width of the next task for an expert with this many picks left, if none may be wider than `widest`. Decoding
/// costs about as much as multiplying six inputs, so it's often faster to fill up a wide task than to use several
/// narrow ones.
fn task_width(left: usize, widest: usize) -> usize {
    match left {
        11.. if widest >= 16 => 16,
        5.. if widest >= 8 => 8,
        3.. => 4,
        _ => left,
    }
}

/// How many of the tasks for an expert with this many picks have this width.
fn tasks_of(mut left: usize, width: usize, widest: usize) -> usize {
    let mut tasks = 0;
    while left > 0 {
        let next = task_width(left, widest);
        tasks += usize::from(next == width);
        left = left.saturating_sub(next);
    }
    tasks
}

/// Blocks of the kernels for 16 or 8 inputs for this many tasks.
fn wide_blocks(tasks: usize) -> usize {
    (tasks * HIDDEN / LANES).div_ceil(WIDE_BLOCK)
}

/// How many tasks there are of each of [`WIDTHS`].
struct Tasks {
    counts: [usize; WIDTHS.len()],
    /// Whether they're listed in the session's `tasks`. Otherwise every pick is one.
    grouped: bool,
}

/// Whether a tensor is only read from the copy of the whole file.
fn is_payload(name: &str) -> bool {
    name.ends_with("pay") || name.starts_with("embed.")
}

#[cfg(test)]
#[path = "gpu_tests.rs"]
mod tests;

#[cfg(test)]
#[test]
fn tasks_cover_every_pick() {
    for (picks, widest) in (1..=MAX_BATCH).flat_map(|picks| [16, 8, 4].map(|widest| (picks, widest))) {
        let (mut left, mut spare, mut tasks) = (picks, 0, 0);
        while left > 0 {
            let width = task_width(left, widest);
            assert!(WIDTHS.contains(&width) && width <= widest);
            spare += width.saturating_sub(left);
            left = left.saturating_sub(width);
            tasks += 1;
        }
        assert!(spare < 8, "{picks} picks waste {spare}");
        assert_eq!(
            tasks,
            WIDTHS.map(|width| tasks_of(picks, width, widest)).iter().sum::<usize>()
        );
    }
}

/// Checkpoints stay on the GPU up to a limit, and going back or saving is the same from either place.
#[cfg(test)]
#[test]
#[ignore = "needs the model file and a GPU"]
fn checkpoints_on_the_gpu_have_a_limit() {
    use crate::cuda::COPIES_MOST;

    let c = Container::open(&crate::models::find_neutrino()).unwrap();
    let model = Model::load(&c).unwrap();
    let gpu = GpuModel::new(&c, &model).unwrap();
    // Past the window, so that checkpoints are as large as they get.
    let tokens: Vec<u32> = (0..1200).map(|i| (i * i * 7919 + 13) % 200_000).collect();
    let (shared, rest) = tokens.split_at(1150);
    let mut session = gpu.session(tokens.len()).unwrap();
    gpu.forward(&mut session, shared, false).unwrap();
    let mut checkpoints = Vec::new();
    let mut sizes = Vec::new();
    while sizes.last() != Some(&0) {
        let before = gpu.gpu.copied();
        checkpoints.push(gpu.checkpoint(&session));
        sizes.push(gpu.gpu.copied() - before);
        assert!(gpu.gpu.copied() <= COPIES_MOST && sizes.len() < 100, "no limit");
    }
    println!("{} checkpoints of {} MB on the GPU", sizes.len() - 1, sizes[0] >> 20);
    assert_eq!(sizes.len() - 1, COPIES_MOST / sizes[0]);

    let want = gpu.forward(&mut session, rest, true).unwrap();
    let detour: Vec<u32> = rest.iter().map(|t| t + 1).collect();
    let (on_gpu, in_memory) = (&checkpoints[0], checkpoints.last().unwrap());
    let path = |name| std::env::temp_dir().join(format!("cherrin-test-{name}-{}.session", std::process::id()));
    for (name, checkpoint) in [("gpu", on_gpu), ("memory", in_memory)] {
        gpu.save_at(&session, checkpoint, &path(name)).unwrap();
        gpu.rewind(&mut session, checkpoint);
        assert!(gpu.forward(&mut session, &detour, true).unwrap() != want);
        gpu.rewind(&mut session, checkpoint);
        assert!(
            gpu.forward(&mut session, rest, true).unwrap() == want,
            "after going back to {name}"
        );
    }
    let saved = [path("gpu"), path("memory")].map(|path| {
        let bytes = std::fs::read(&path).unwrap();
        std::fs::remove_file(&path).unwrap();
        bytes
    });
    assert!(saved[0] == saved[1], "saved something else from the GPU");

    // What's dropped makes room for another.
    checkpoints.remove(0);
    let before = gpu.gpu.copied();
    checkpoints.push(gpu.checkpoint(&session));
    assert_eq!(gpu.gpu.copied() - before, sizes[0]);
    drop(checkpoints);
    assert_eq!(gpu.gpu.copied(), 0);
}

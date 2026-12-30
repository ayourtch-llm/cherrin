//! The forward pass on the GPU. Each batch of tokens is one command buffer; experts are picked
//! on the GPU.
//!
//! Mirrors the CPU version in the parent module, which is the reference for tests.

use std::{ops::Range, ptr::NonNull};

use objc2_metal::*;

use half::f16;

use super::{
    gpu_common::*,
    pieces::{PIECE, Pieces},
    *,
};
use crate::container::DRAFT_FORMAT;
use crate::gguf::Gguf;
use crate::gpu::{Buffer, Encoder, Gpu, Multiplier, Pipeline, Table, WIDTHS};
use crate::majorana::TrellisWeight;
use crate::pick::Candidate;
use crate::trellis::LANES;

/// Threads in the threadgroups of the larger kernels.
const THREADS: usize = 256;
/// Threads in the Majorana trellis matrix multiply kernel (4 SIMD-groups = ks=4 per 16-row strip).
const MAJORANA_MM_THREADS: usize = 128;
const RATES: std::ops::RangeInclusive<usize> = 4..=8;
#[path = "saved.rs"]
mod saved;
pub use super::gpu_common::{Comparison, KvFormat, MAX_BATCH, MAX_UNDO};
pub use saved::Checkpoint;
// Checkpoints are in memory, which the CPU and GPU share here.
use saved::InMemory as Kept;
#[path = "draft.rs"]
mod draft;
use draft::{Draft, DraftSession};

/// SIMD groups that share the attention over earlier tokens, for each key and value head.
const FULL_SPLITS: usize = 16;
const SLIDING_SPLITS: usize = 16;
const MAX_SPLITS: usize = FULL_SPLITS;
/// Most tokens that share one pass over the keys and values.
const SLIDING_WIDTH: usize = 2;
const CHUNK_WIDTH: usize = 8;
/// Full layers handle this many earlier tokens at once, as in the shader.
const CHUNK_KEYS: usize = 128;
/// Most tokens in a GPU shortlist, matching `cherrin.metal`.
const NEAREST: usize = 4096;
const PICKS: usize = MAX_BATCH * TOP_K;
/// About how many SIMD groups to spread matrix products over, when there are few tokens.
const SPREAD: usize = 2560;
/// Trellis rates, and matrix kernel widths.
const KINDS: usize = 5 * WIDTHS.len();
/// Positions in the shader's `Route`, in 4-byte words: tasks, users, experts and the end.
const ROUTE_TASKS: usize = 2 * KINDS * 3;
const ROUTE_EXPERTS: usize = ROUTE_TASKS + 2 * KINDS * EXPERTS + PICKS;
const ROUTE_LEN: usize = (ROUTE_EXPERTS + 2 * PICKS) * 4;
// Parameter blocks, matching the structs in cherrin.metal.

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Mix {
    states: [u32; MAX_STATES],
    count: u32,
    query: u32,
    gated: u32,
    down: u32,
    message_low: u32,
    low: u32,
    scale: u32,
    norm: u32,
    rotation: RotationAt,
    out: u32,
    rotated: u32,
    tokens: u32,
}

#[repr(C)]
struct PrepareMessages {
    states: [u32; 2],
    query: u32,
    down: u32,
    messages: u32,
    lows: u32,
}

#[repr(C)]
struct Blend {
    x: u32,
    message: u32,
    low: u32,
    forget: u32,
    gain: u32,
    tokens: u32,
}

#[repr(C)]
struct DenseMul {
    matrix: u32,
    x: u32,
    cols: u32,
    rows: u32,
    out: u32,
    tokens: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct RotationAt {
    signs: u32,
    q: u32,
    blocks: u32,
    size: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct LowRankAt {
    /// Combined rank (multiple of 4), or 0 if there is no correction.
    rank: u32,
    a: u32,
    /// Where `b * x` goes, in the activations.
    z: u32,
}

#[repr(C)]
struct PrepareQ {
    q: u32,
    rel: u32,
    q_scale: u32,
    rel_scale: u32,
    low: LowRankAt,
    log_scale_floor: f32,
    position: u32,
    q_out: u32,
    rel_out: u32,
}

#[repr(C)]
struct PrepareKv {
    raw: u32,
    input: u32,
    conv: ConvAt,
    is_key: u32,
    history: History,
    position: u32,
    tokens: u32,
    cache: u32,
    capacity: u32,
    small: u32,
    scales: u32,
    placed: u32,
    boundary: u32,
    first_entry: u32,
    next_entry: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ConvAt {
    weight: u32,
    project: u32,
    dynamic: u32,
}

/// The last three convolution inputs before this batch, and where to save the last ones for the next.
#[repr(C)]
#[derive(Clone, Copy)]
struct History {
    last: u32,
    next: u32,
    saved: u32,
}

#[repr(C)]
struct Attend {
    q: u32,
    rel: u32,
    sinks: u32,
    gate: u32,
    profiles: u32,
    cache: u32,
    capacity: u32,
    position: u32,
    window: u32,
    splits: u32,
    scores: u32,
    sums: u32,
    out: u32,
    first: u32,
    lists: u32,
}

#[repr(C)]
struct Rotate {
    input: u32,
    rotation: RotationAt,
    rotated: u32,
}

#[repr(C)]
struct FinishAttention {
    raw: u32,
    low: LowRankAt,
    conv: u32,
    history: History,
    tokens: u32,
    add_hidden: u32,
    hidden: u32,
    out: u32,
}

#[repr(C)]
struct Router {
    logits: u32,
    bias: u32,
    table: u32,
    tokens: u32,
}

#[repr(C)]
struct ExpertMul {
    part: u32,
    chunks: u32,
    table: u32,
    scales: u32,
    x: u32,
    x_stride: u32,
    out: u32,
}

#[repr(C)]
struct FinishMlp {
    parts: u32,
    conv: u32,
    history: History,
    tokens: u32,
    residual: u32,
    out: u32,
}

#[repr(C)]
struct FinishLogits {
    rows: [u32; 4],
    starts: [u32; 5],
    tokens: u32,
    out: u32,
}

#[repr(C)]
struct Shortlist {
    logits: u32,
    out: u32,
    tokens: u32,
    margin: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct MajoranaWeightAt {
    codes: u64,
    gamma: u64,
    signs: u64,
    desc: u32,
    scale: u32,
    rbs: u32,
    io_scale: u32,
    head_rs: u32,
    m: u32,
    n: u32,
    n_part: u32,
    rot_in: u32,
    rot_out: u32,
    rbs_groups: u32,
    _pad: u32,
}

#[repr(C)]
struct MajoranaRotIn {
    w: MajoranaWeightAt,
    x: u32,
    xr: u32,
    is_moe: u32,
    x_per_token: u32,
    blk: u32,
    unused: u32,
}

#[repr(C)]
struct MajoranaMm {
    w: MajoranaWeightAt,
    lut: u64,
    xr: u32,
    z: u32,
    out: u32,
    first: u32,
    count: u32,
    is_moe: u32,
}

#[repr(C)]
struct MajoranaRotOut {
    w: MajoranaWeightAt,
    z: u32,
    out: u32,
    is_moe: u32,
    blk: u32,
}

#[repr(C)]
struct MajoranaMoeMid {
    gu: MajoranaWeightAt,
    dn: MajoranaWeightAt,
    z_gu: u32,
    xr_dn: u32,
}

#[repr(C)]
struct VisionGemm {
    w_off: u64,
    b_off: u64,
    x_off: u32,
    out_off: u32,
    m: u32,
    n: u32,
    k: u32,
    flags: u32,
}

#[repr(C)]
struct VisionNorm {
    w_off: u64,
    b_off: u64,
    rows: u32,
    width: u32,
}

#[repr(C)]
struct VisionRope {
    rows: u32,
    q_off: u32,
    k_off: u32,
    unused: u32,
}

#[repr(C)]
struct VisionAttend {
    rows: u32,
    q_off: u32,
    k_off: u32,
    v_off: u32,
}

#[repr(C)]
struct VisionAddScaled {
    gamma_off: u64,
    count: u32,
    width: u32,
}

struct MajoranaLayerAt {
    attn: [MajoranaWeightAt; 6],
    attn_hash_bits: [Option<usize>; 6],
    gate_up: MajoranaWeightAt,
    down: MajoranaWeightAt,
}

struct MajoranaGpu {
    gguf: Buffer,
    lut_buf: Buffer,
    lut: u64,
    layers: Vec<MajoranaLayerAt>,
    head_tiers: [MajoranaWeightAt; 3],
    head_hash_bits: [Option<usize>; 3],
}

enum Source<'a> {
    Neutrino(&'a Model<'a>),
    Majorana(&'a majorana::MajoranaModel<'a>),
}

impl Source<'_> {
    fn is_majorana(&self) -> bool {
        matches!(self, Self::Majorana(_))
    }

    fn layer_full(&self, i: usize) -> bool {
        match self {
            Self::Neutrino(m) => m.layers[i].full,
            Self::Majorana(m) => m.layers[i].full,
        }
    }

    fn layer_log_scale_floor(&self, i: usize) -> f32 {
        match self {
            Self::Neutrino(m) => m.layers[i].log_scale_floor,
            Self::Majorana(m) => m.layers[i].log_scale_floor,
        }
    }

    fn head_tier_rows(&self) -> Vec<usize> {
        match self {
            Self::Neutrino(m) => m.head.tiers.iter().map(Matrix::rows).collect(),
            Self::Majorana(m) => m.head.tiers.iter().map(TrellisWeight::rows_total).collect(),
        }
    }

    fn head_dense_rows(&self) -> usize {
        match self {
            Self::Neutrino(m) => m.head.special.len() / HIDDEN,
            Self::Majorana(m) => m.head.dense.len() / HIDDEN,
        }
    }

    fn row_of_token(&self) -> &[u32] {
        match self {
            Self::Neutrino(m) => &m.head.row_of_token,
            Self::Majorana(m) => &m.head.row_of_token,
        }
    }
}

fn offset_in(base: &[u8], slice: &[u8]) -> Result<u64> {
    let start = base.as_ptr() as usize;
    let ptr = slice.as_ptr() as usize;
    ensure!(
        ptr >= start && ptr + slice.len() <= start + base.len(),
        "Majorana tensor slice outside mapped GGUF buffer"
    );
    Ok((ptr - start) as u64)
}

/// Small weights, gathered into one f32 and one f16 buffer.
#[derive(Default)]
struct Weights {
    floats: Vec<f32>,
    halves: Vec<f16>,
}

impl Weights {
    fn float(&mut self, x: &[f32]) -> u32 {
        let at = self.floats.len();
        self.floats.extend(x);
        self.floats.resize(self.floats.len().next_multiple_of(16), 0.0);
        at as u32
    }

    fn half(&mut self, x: &[f32]) -> u32 {
        let at = self.halves.len();
        self.halves.extend(x.iter().map(|&x| f16::from_f32(x)));
        self.halves.resize(self.halves.len().next_multiple_of(16), f16::ZERO);
        at as u32
    }

    fn rotation(&mut self, r: &Rotation) -> RotationAt {
        let size = (r.signs.len() / r.n) as u32;
        RotationAt {
            signs: self.float(&r.signs),
            q: self.float(&r.q),
            blocks: r.n as u32,
            size,
        }
    }

    /// Positions of `a`, `b`, and combined rank, if there is a correction.
    fn low_rank(&mut self, low: &Option<LowRank>) -> Option<(u32, u32, u32)> {
        low.as_ref()
            .map(|low| (self.half(&low.a), self.half(&low.b), low.rank as u32))
    }

    fn conv(&mut self, conv: &Conv) -> ConvAt {
        match conv {
            Conv::Fixed(weight) => ConvAt {
                weight: self.float(weight),
                project: 0,
                dynamic: 0,
            },
            Conv::Dynamic { fixed, project } => ConvAt {
                weight: self.float(fixed),
                project: self.half(project),
                dynamic: 1,
            },
        }
    }
}

/// Where a layer's weights are.
struct LayerAt {
    /// Scales of q, rel, out gate, k, v and o.
    scales: [u32; 6],
    q_low: Option<(u32, u32, u32)>,
    o_low: Option<(u32, u32, u32)>,
    attn_rotation: RotationAt,
    o_rotation: RotationAt,
    q_scale: u32,
    rel_scale: u32,
    profiles: u32,
    sink: u32,
    k_conv: ConvAt,
    v_conv: ConvAt,
    attn_conv: u32,
    mlp_conv: u32,
    input_norms: Vec<u32>,
    mlp_norm: u32,
    attn_input: Vec<u32>,
    mlp_input: u32,
    router: u32,
    router_bias: u32,
    gate_up_rotation: RotationAt,
    down_rotation: RotationAt,
    /// Payload position in the file, and first scale, for gate/up and down.
    experts: [(usize, u32); 2],
}

/// Positions in the activation buffers. Except for history, each has room for a whole batch.
struct Layout {
    embedding: u32,
    /// Hidden state and attention residual after each layer run.
    hidden: Vec<u32>,
    residual: Vec<u32>,
    /// Per run: keys, values, attention and MLP convolution inputs of the last tokens,
    /// newest first. There are two copies, used in turn.
    history: Vec<[[u32; 2]; 4]>,
    inputs: [u32; 3],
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
    mlp: u32,
    gate_up: u32,
    down: u32,
    last: u32,
    /// Scores of the output layer's three tiers and then special/dense rows.
    rows: [u32; 4],
    logits: u32,
    /// For each output token: count, unused word, then up to `NEAREST` `(token, score)` pairs.
    nearest: u32,
    /// Scratch buffers for Majorana-1 (zero for Neutrino-2).
    majorana_xr: u32,
    majorana_z: u32,
    floats: usize,
    rotated_inputs: [u32; 3],
    rotated_o: u32,
    rotated_mlp: u32,
    rotated_down: u32,
    halves: usize,
}

struct Pipelines {
    mix_input: Pipeline,
    prepare_messages: Pipeline,
    /// `[width=1, width=8]` pipelines for weight-sharing across batches.
    project_gate: [Pipeline; 2],
    blend_message: [Pipeline; 2],
    dense_mul: [Pipeline; 2],
    dense_mul_f32: [Pipeline; 2],
    prepare_q: Pipeline,
    prepare_kv: Pipeline,
    /// By per-layer precision (16-bit, 8-bit), then width.
    attend: [[Pipeline; WIDTHS.len()]; 2],
    /// By per-layer precision (16-bit, 8-bit), then width.
    attend_chunks: [[Pipeline; WIDTHS.len()]; 2],
    finish_attend: Pipeline,
    rotate_input: Pipeline,
    finish_attention: Pipeline,
    route: Pipeline,
    group_picks: Pipeline,
    /// By rate, then width.
    expert_mul: Vec<[Pipeline; WIDTHS.len()]>,
    activate_experts: Pipeline,
    finish_mlp: Pipeline,
    finish_logits: Pipeline,
    shortlist: Pipeline,
    majorana_rotate_in: Pipeline,
    majorana_group_picks: Pipeline,
    majorana_vhash_moe: [Pipeline; WIDTHS.len()],
    majorana_hash2_moe: [Pipeline; WIDTHS.len()],
    majorana_mm: [Pipeline; WIDTHS.len()],
    /// Specialized by HASH bit-width (1..=4), then width.
    majorana_hash_mm: [[Pipeline; WIDTHS.len()]; 4],
    majorana_rotate_out: Pipeline,
    majorana_moe_mid: Pipeline,
    vision_gemm: Pipeline,
    vision_layernorm: Pipeline,
    vision_rope: Pipeline,
    vision_attend: Pipeline,
    vision_add_scaled: Pipeline,
    apply_engram: Pipeline,
    kv_codec_encode: Pipeline,
    kv_codec_fold_q: Pipeline,
    kv_codec_attend_2k: Pipeline,
    kv_codec_attend_4k: Pipeline,
    kv_codec_finish: Pipeline,
    kv_codec2_encode: Pipeline,
    kv_codec2_fold_q: Pipeline,
    kv_codec2_attend_w16_r128: Pipeline,
    kv_codec2_attend_w8_r128: Pipeline,
    kv_codec2_attend_w4_r128: Pipeline,
    kv_codec2_attend_w2_r128: Pipeline,
    kv_codec2_attend_w1_r128: Pipeline,
    kv_codec2_attend_w8: Pipeline,
    kv_codec2_attend_w4: Pipeline,
    kv_codec2_attend_w2: Pipeline,
    kv_codec2_attend_w1: Pipeline,
}

const KVC_SPLITS: usize = 16;
const KVC_CHUNK: usize = 8;
const KVC2_CHUNK: usize = 32;

#[repr(C)]
struct KvCodecEncode {
    enc_off: u32,
    bias_off: u32,
    rank: u32,
    n_runs: u32,
    cache_k: [u32; 3],
    cache_v: [u32; 3],
    start_pos: u32,
    sinks: u32,
    count: u32,
}

#[repr(C)]
struct KvCodecFoldQ {
    q: u32,
    first_tok: u32,
    wk_off: u32,
    mu_k_off: u32,
    rank: u32,
    chunk: u32,
    q_tilde: u32,
    b_mean: u32,
}

#[repr(C)]
struct KvCodecAttend {
    rel: u32,
    profiles: u32,
    first_tok: u32,
    position: u32,
    sinks: u32,
    recent: u32,
    rank: u32,
    total_rows: u32,
    q_tilde: u32,
    b_mean: u32,
    scores: u32,
    sums: u32,
}

#[repr(C)]
struct KvCodecFinish {
    q: u32,
    rel: u32,
    sinks_act: u32,
    gate: u32,
    profiles: u32,
    cache_k: u32,
    cache_v: u32,
    wv_off: u32,
    mu_v_off: u32,
    first_tok: u32,
    position: u32,
    sinks: u32,
    recent: u32,
    rank: u32,
    scores: u32,
    sums: u32,
    out: u32,
}

#[repr(C)]
struct KvCodec2Encode {
    enc_k_off: u32,
    bias_k_off: u32,
    enc_v_off: u32,
    bias_v_off: u32,
    rank_k: u32,
    rank_v: u32,
    n_runs: u32,
    start_pos: u32,
    sinks: u32,
    pos_stride: u32,
    cache_k: [u32; 3],
    cache_v: [u32; 3],
    code_v_off: u64,
    scale_k_off: u64,
    scale_v_off: u64,
}

#[repr(C)]
struct KvCodec2FoldQ {
    q: u32,
    first_tok: u32,
    wk_off: u32,
    mu_k_off: u32,
    rank_k: u32,
    q_tilde: u32,
    b_mean: u32,
}

#[repr(C)]
struct KvCodec2Attend {
    rel: u32,
    profiles: u32,
    first_tok: u32,
    tok_in_chunk: u32,
    position: u32,
    sinks: u32,
    recent: u32,
    rank_k: u32,
    rank_v: u32,
    q_tilde: u32,
    b_mean: u32,
    scores: u32,
    sums: u32,
    pos_stride: u32,
    code_v_off: u64,
    scale_k_off: u64,
    scale_v_off: u64,
}

struct MetalKvCodecGroup {
    enc_off: u32,
    bias_off: u32,
    enc_v_off: u32,
    bias_v_off: u32,
    rank: usize,
    rank_k: usize,
    rank_v: usize,
    runs: Vec<usize>,
}

struct MetalKvCodecRun {
    group: usize,
    rank: usize,
    rank_k: usize,
    rank_v: usize,
    wk_off: u32,
    wv_off: u32,
    mu_k_off: u32,
    mu_v_off: u32,
}

struct MetalKvCodec {
    version: u32,
    sinks: usize,
    recent: usize,
    max_rank: usize,
    hot_capacity: usize,
    halves: Buffer,
    floats: Buffer,
    groups: Vec<MetalKvCodecGroup>,
    runs: [MetalKvCodecRun; crate::kv_codec::FULL_RUNS_COUNT],
}

struct MetalKvCodecSession {
    codes: Vec<Buffer>,
    v2_offs: Vec<(u64, u64, u64)>,
    scratch: Buffer,
    q_tilde_off: u32,
    b_mean_off: u32,
    scores_off: u32,
    sums_off: u32,
}

#[repr(C)]
struct ApplyEngram {
    hidden: u32,
    key: u32,
    value: u32,
    mask: u32,
    gate_temp: f32,
    gate_bias: f32,
}

/// The model with its weights available to the GPU.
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
    pipelines: Pipelines,
    layers: Vec<LayerAt>,
    /// The message gates' matrices, by message.
    gate_down: u32,
    gate_forget: u32,
    gate_gain: u32,
    message_input: u32,
    final_input: u32,
    final_norm: u32,
    head_rotation: RotationAt,
    head_scales: Vec<u32>,
    head_dense: u32,
    head_dense_rows: usize,
    head_starts: [u32; 5],
    row_of_token: Buffer,
    floats: Buffer,
    halves: Buffer,
    expert_table: Buffer,
    layout: Layout,
    draft: Option<Draft<'a>>,
    engrams: Vec<(crate::engram::EngramSource<'a>, f32)>,
    kv_codec: Option<MetalKvCodec>,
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
    rotated: Buffer,
    /// KV cache split into one or more Metal buffers so 256K+ sessions stay within `maxBufferLength` and `u32` offsets.
    cache: Vec<Buffer>,
    /// Bank index, start (in f16 values within that bank), and capacity of each run's keys and values.
    cache_at: Vec<(usize, u32, u32)>,
    /// One `Route` per layer run.
    route: Buffer,
    /// Which pieces of the text full layers still keep, and where. The same for all of them.
    pieces: Pieces,
    /// The same for the kernels: for each split a count, then the pieces it reads.
    lists: Buffer,
    /// Whether `lists` needs to be rebuilt before the next step.
    lists_dirty: bool,
    lists_piece: usize,
    draft: Option<DraftSession>,
    pictures: Pictures,
    /// Staging buffer for attached CPU-`mmap` Engram lookups (allocated only when engrams are attached).
    engram_buf: Option<Buffer>,
    /// Trailing token IDs for bit-identical N-gram lookups across batches, `undo`, and checkpoints.
    recent_tokens: crate::engram::TokenTape,
    /// Packed int4 full-attention code bank + scratch buffer when `--kv-codec` is active.
    kv_codec: Option<MetalKvCodecSession>,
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
        let (bank, start, capacity) = self.cache_at[run];
        (bank, start as usize, capacity as usize)
    }

    pub(super) fn cache_buffer(&self, bank: usize) -> &Buffer {
        &self.cache[bank]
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
        self.lists_dirty = true;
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
}

/// Copy out part of a buffer. The GPU must be idle, as it is between steps.
fn read_bytes(buffer: &Buffer, range: Range<usize>) -> Vec<u8> {
    assert!(range.end <= buffer.length());
    // SAFETY: in bounds, and nothing is writing.
    unsafe { std::slice::from_raw_parts(buffer.contents().cast::<u8>().add(range.start).as_ptr(), range.len()) }
        .to_vec()
}

/// Copy into a buffer, from a byte offset on. The GPU must be idle, as it is between steps.
fn write_bytes(buffer: &Buffer, start: usize, data: &[u8]) {
    assert!(start + data.len() <= buffer.length());
    // SAFETY: in bounds, and nothing else is using it.
    unsafe {
        let to = buffer.contents().cast::<u8>().add(start);
        to.copy_from_nonoverlapping(NonNull::from(data).cast(), data.len());
    }
}

/// How many SIMD groups should share each block of rows, when `blocks` are multiplied at the same time for this
/// many tokens. Each power of two in the number of tokens is a kernel of its own.
fn shares(blocks: usize, tokens: usize) -> usize {
    (SPREAD / (blocks * tokens.count_ones() as usize)).max(1)
}

/// How many numbers a split's list of pieces takes at most: a count, then three for each piece.
fn list_len(context: usize) -> usize {
    1 + 3 * context.div_ceil(PIECE)
}

fn barrier(encoder: &Encoder) {
    encoder.memoryBarrierWithScope(MTLBarrierScope::Buffers);
}

fn size(width: usize, height: usize) -> MTLSize {
    MTLSize {
        width,
        height,
        depth: 1,
    }
}

/// Encode a kernel with its parameters, over a grid of threadgroups.
fn dispatch<P>(encoder: &Encoder, pipeline: &Pipeline, params: &P, (width, height): (usize, usize), threads: usize) {
    set(encoder, pipeline, params);
    encoder.dispatchThreadgroups_threadsPerThreadgroup(size(width, height), size(threads, 1));
}

fn set<P>(encoder: &Encoder, pipeline: &Pipeline, params: &P) {
    encoder.setComputePipelineState(pipeline);
    // SAFETY: the bytes are copied, and `P` is a plain `repr(C)` block matching the shader's.
    unsafe { encoder.setBytes_length_atIndex(NonNull::from(params).cast(), size_of::<P>(), 15) };
}

impl<'a> GpuModel<'a> {
    pub(super) fn neutrino_model(&self) -> &'a Model<'a> {
        match self.model {
            Source::Neutrino(m) => m,
            Source::Majorana(_) => unreachable!("draft model is only attached to Neutrino-2"),
        }
    }

    fn build_pipelines(gpu: &Gpu) -> Result<Pipelines> {
        let build = |name: &str| -> Result<Pipeline> {
            let pipeline = gpu.pipeline(name, 0, 0, 1)?;
            ensure!(
                pipeline.maxTotalThreadsPerThreadgroup() >= THREADS,
                "{name} needs {THREADS} threads"
            );
            Ok(pipeline)
        };
        Ok(Pipelines {
            mix_input: build("mix_input")?,
            prepare_messages: build("prepare_messages")?,
            project_gate: [
                gpu.pipeline("project_gate", 0, 0, 1)?,
                gpu.pipeline("project_gate", 0, 0, 8)?,
            ],
            blend_message: [
                gpu.pipeline("blend_message", 0, 0, 1)?,
                gpu.pipeline("blend_message", 0, 0, 8)?,
            ],
            dense_mul: [gpu.pipeline("dense_mul", 0, 0, 1)?, gpu.pipeline("dense_mul", 0, 0, 8)?],
            dense_mul_f32: [
                gpu.pipeline("dense_mul_f32", 0, 0, 1)?,
                gpu.pipeline("dense_mul_f32", 0, 0, 8)?,
            ],
            prepare_q: build("prepare_q")?,
            prepare_kv: build("prepare_kv")?,
            attend: [
                gpu.pipelines("attend", 0, KvFormat::Bits16.bits())?,
                gpu.pipelines("attend", 0, KvFormat::Bits8.bits())?,
            ],
            attend_chunks: [
                gpu.pipelines("attend_chunks", 0, KvFormat::Bits16.bits())?,
                gpu.pipelines("attend_chunks", 0, KvFormat::Bits8.bits())?,
            ],
            finish_attend: build("finish_attend")?,
            rotate_input: build("rotate_input")?,
            finish_attention: build("finish_attention")?,
            route: build("route")?,
            group_picks: build("group_picks")?,
            expert_mul: RATES
                .map(|rate| gpu.pipelines("expert_mul", rate, 0))
                .collect::<Result<_>>()?,
            activate_experts: build("activate_experts")?,
            finish_mlp: build("finish_mlp")?,
            finish_logits: build("finish_logits")?,
            shortlist: build("shortlist")?,
            majorana_rotate_in: build("majorana_rotate_in")?,
            majorana_group_picks: build("majorana_group_picks")?,
            majorana_vhash_moe: gpu.pipelines("majorana_vhash_moe", 0, 0)?,
            majorana_hash2_moe: gpu.pipelines("majorana_hash2_moe", 0, 0)?,
            majorana_mm: gpu.pipelines("majorana_trellis_mm", 0, 0)?,
            majorana_hash_mm: [
                gpu.pipelines("majorana_hash_mm", 0, 1)?,
                gpu.pipelines("majorana_hash_mm", 0, 2)?,
                gpu.pipelines("majorana_hash_mm", 0, 3)?,
                gpu.pipelines("majorana_hash_mm", 0, 4)?,
            ],
            majorana_rotate_out: build("majorana_rotate_out")?,
            majorana_moe_mid: build("majorana_moe_mid")?,
            vision_gemm: gpu.pipeline("vision_gemm_bf16", 0, 0, 1)?,
            vision_layernorm: build("vision_layernorm")?,
            vision_rope: gpu.pipeline("vision_rope", 0, 0, 1)?,
            vision_attend: build("vision_attend")?,
            vision_add_scaled: build("vision_add_scaled")?,
            apply_engram: build("apply_engram")?,
            kv_codec_encode: build("kv_codec_encode")?,
            kv_codec_fold_q: build("kv_codec_fold_q")?,
            kv_codec_attend_2k: build("kv_codec_attend_2k")?,
            kv_codec_attend_4k: build("kv_codec_attend_4k")?,
            kv_codec_finish: build("kv_codec_finish")?,
            kv_codec2_encode: build("kv_codec2_encode")?,
            kv_codec2_fold_q: build("kv_codec2_fold_q")?,
            kv_codec2_attend_w16_r128: build("kv_codec2_attend_w16_r128")?,
            kv_codec2_attend_w8_r128: build("kv_codec2_attend_w8_r128")?,
            kv_codec2_attend_w4_r128: build("kv_codec2_attend_w4_r128")?,
            kv_codec2_attend_w2_r128: build("kv_codec2_attend_w2_r128")?,
            kv_codec2_attend_w1_r128: build("kv_codec2_attend_w1_r128")?,
            kv_codec2_attend_w8: build("kv_codec2_attend_w8")?,
            kv_codec2_attend_w4: build("kv_codec2_attend_w4")?,
            kv_codec2_attend_w2: build("kv_codec2_attend_w2")?,
            kv_codec2_attend_w1: build("kv_codec2_attend_w1")?,
        })
    }

    pub fn new(c: &'a Container, model: &'a Model<'a>) -> Result<Self> {
        Self::with_draft(c, model, None)
    }

    /// With a draft model, [`draft`](Self::draft) can guess tokens.
    pub fn with_draft(c: &'a Container, model: &'a Model<'a>, draft: Option<&'a Container>) -> Result<Self> {
        let gpu = Gpu::new()?;
        let mut multiplier = Multiplier::new(&gpu, c)?;
        let pipelines = Self::build_pipelines(&gpu)?;

        let mut w = Weights::default();
        let mut table: Vec<u32> = Vec::new();
        let mut layers = Vec::new();
        for (i, layer) in model.layers.iter().enumerate() {
            table.extend(c.u32s(&format!("L{i:02}.moe.meta"))?);
            ensure!(table.len() == (i + 1) * layer.experts.len() * 4, "bad expert table");
            let mut experts = [(0, 0); 2];
            for (part, key) in ["gu", "dn"].iter().enumerate() {
                let payload = multiplier.locate(c.tensor(&format!("L{i:02}.moe.{key}_pay"))?.1)?.1;
                experts[part] = (payload, w.float(&c.floats(&format!("L{i:02}.moe.{key}_al"))?));
            }
            layers.push(LayerAt {
                scales: layer.matrices().map(|m| w.float(m.scales())),
                q_low: w.low_rank(&layer.q_low_rank),
                o_low: w.low_rank(&layer.o_low_rank),
                attn_rotation: w.rotation(&layer.attn_rotation),
                o_rotation: w.rotation(&layer.o_rotation),
                q_scale: w.float(&layer.q_scale),
                rel_scale: w.float(&layer.rel_scale),
                profiles: w.float(&layer.rel_profiles),
                sink: w.half(&layer.sink),
                k_conv: w.conv(&layer.k_conv),
                v_conv: w.conv(&layer.v_conv),
                attn_conv: w.float(&layer.attn_conv),
                mlp_conv: w.float(&layer.mlp_conv),
                input_norms: layer.input_norms.iter().map(|n| w.float(n)).collect(),
                mlp_norm: w.float(&layer.mlp_norm),
                attn_input: layer.attn_input.chunks_exact(HIDDEN).map(|q| w.float(q)).collect(),
                mlp_input: w.float(&layer.mlp_input),
                router: w.half(&layer.router),
                router_bias: w.float(&layer.router_bias),
                gate_up_rotation: w.rotation(&layer.gate_up_rotation),
                down_rotation: w.rotation(&layer.down_rotation),
                experts,
            });
        }
        // Kept together, so that messages can be prepared as one grid.
        let gates: Vec<&MessageGate> = model.layers.iter().flat_map(|l| &l.gates).collect();
        ensure!(gates.len() == MESSAGES, "unexpected number of message gates");
        let gate_down = w.half(&gates.iter().flat_map(|g| &g.down).copied().collect::<Vec<_>>());
        let gate_forget = w.half(&gates.iter().flat_map(|g| &g.forget).copied().collect::<Vec<_>>());
        let gate_gain = w.half(&gates.iter().flat_map(|g| &g.message).copied().collect::<Vec<_>>());
        let message_input = w.float(&model.message_input);
        let final_input = w.float(&model.final_input);
        let final_norm = w.float(&model.final_norm);
        let head_rotation = w.rotation(&model.head.rotation);
        let head_scales = model.head.tiers.iter().map(|m| w.float(m.scales())).collect();
        let head_dense = w.float(&model.head.special);
        let head_dense_rows = model.head.special.len() / HIDDEN;
        let mut head_starts = [0u32; 5];
        for (n, rows) in model
            .head
            .tiers
            .iter()
            .map(Matrix::rows)
            .chain([head_dense_rows])
            .enumerate()
        {
            head_starts[n + 1] = head_starts[n] + rows as u32;
        }
        let row_of_token = gpu.upload(&model.head.row_of_token)?;
        let source = Source::Neutrino(model);
        let mut layout = Self::layout(&source);
        let draft = match draft {
            Some(c) => {
                multiplier.add_file(&gpu, c)?;
                Some(Draft::new(&gpu, c, &source, &mut w, &mut layout).context("loading the draft model")?)
            }
            None => None,
        };
        let engrams = model.engrams.clone();
        let engram_fp = engrams.iter().fold(0u64, |h, (e, _)| h ^ e.fingerprint());
        Ok(Self {
            draft,
            kv_format: KvFormat::default(),
            forget: None,
            fingerprint: saved::fingerprint(c) ^ model.adapter_fingerprint ^ engram_fp,
            model: source,
            majorana: None,
            floats: gpu.upload(&w.floats)?,
            halves: gpu.upload(&w.halves)?,
            expert_table: gpu.upload(&table)?,
            gpu,
            multiplier,
            pipelines,
            layers,
            gate_down,
            gate_forget,
            gate_gain,
            message_input,
            final_input,
            final_norm,
            head_rotation,
            head_scales,
            head_dense,
            head_dense_rows,
            head_starts,
            row_of_token,
            layout,
            engrams,
            kv_codec: None,
        })
    }

    /// Loads a Majorana-1 GGUF model onto the Metal GPU with zero-copy weight mapping.
    pub fn new_majorana(g: &'a Gguf, model: &'a majorana::MajoranaModel<'a>) -> Result<Self> {
        Self::with_majorana_draft(g, model, None)
    }

    /// Loads a Majorana-1 GGUF model onto the Metal GPU, optionally with a speculative draft model.
    pub fn with_majorana_draft(
        g: &'a Gguf,
        model: &'a majorana::MajoranaModel<'a>,
        draft: Option<&'a Container>,
    ) -> Result<Self> {
        let gpu = Gpu::new()?;
        let mut multiplier = Multiplier::for_majorana(&gpu, draft.is_some())?;
        let pipelines = Self::build_pipelines(&gpu)?;
        let gguf_buf = gpu.map_bytes(g.bytes())?;
        let (_, lut_raw) = crate::majorana::load_lut(g)?;
        let lut_buf = gpu.upload(lut_raw)?;
        let lut = offset_in(g.bytes(), lut_raw)?;

        let mut w = Weights::default();
        // Reserve element 0 so 0 can represent absent optional buffers (`rbs`, `io_scale`, `head_rs`).
        w.float(&[0.0]);
        let mut descs: Vec<i32> = Vec::new();
        let bytes = g.bytes();

        let pack_weight = |w: &mut Weights,
                           descs: &mut Vec<i32>,
                           tw: &TrellisWeight,
                           head_rs: Option<&[f32]>|
         -> Result<MajoranaWeightAt> {
            let desc = descs.len() as u32;
            for d in &tw.desc {
                descs.extend_from_slice(d);
            }
            let scale = w.float(&tw.scale);
            let (rbs, rbs_groups) = match &tw.rbs {
                Some((vals, groups)) => {
                    // Transpose [m][groups] -> [groups][m] so all 16 rows in a strip load coalesced.
                    let m = tw.rows_per_part;
                    let mut transposed = vec![0.0f32; m * groups];
                    for r in 0..m {
                        for g_idx in 0..*groups {
                            transposed[g_idx * m + r] = vals[r * groups + g_idx];
                        }
                    }
                    (w.float(&transposed), *groups as u32)
                }
                None => (0, 0),
            };
            let io_scale = match &tw.io_scale {
                Some(vals) => w.float(vals),
                None => 0,
            };
            let head_rs = match head_rs {
                Some(vals) => w.float(vals),
                None => 0,
            };
            Ok(MajoranaWeightAt {
                codes: offset_in(bytes, tw.codes)?,
                gamma: offset_in(bytes, tw.gamma_raw)?,
                signs: offset_in(bytes, tw.signs)?,
                desc,
                scale,
                rbs,
                io_scale,
                head_rs,
                m: tw.rows_per_part as u32,
                n: tw.cols as u32,
                n_part: tw.n_part as u32,
                rot_in: tw.rot_in as u32,
                rot_out: tw.rot_out as u32,
                rbs_groups,
                _pad: 0,
            })
        };

        let hash_bits = |t: &TrellisWeight| -> Option<usize> {
            let b = t.desc.first()?[1];
            ((1..=4).contains(&b) && t.desc.iter().all(|d| d[0] == 0 && d[1] == b)).then_some(b as usize)
        };
        let mut layers = Vec::with_capacity(LAYERS);
        let mut maj_layers = Vec::with_capacity(LAYERS);
        for layer in &model.layers {
            let attn_hash_bits = [
                hash_bits(&layer.q),
                hash_bits(&layer.rel),
                hash_bits(&layer.out_gate),
                hash_bits(&layer.k),
                hash_bits(&layer.v),
                hash_bits(&layer.o),
            ];
            let attn = [
                pack_weight(&mut w, &mut descs, &layer.q, None)?,
                pack_weight(&mut w, &mut descs, &layer.rel, None)?,
                pack_weight(&mut w, &mut descs, &layer.out_gate, None)?,
                pack_weight(&mut w, &mut descs, &layer.k, None)?,
                pack_weight(&mut w, &mut descs, &layer.v, None)?,
                pack_weight(&mut w, &mut descs, &layer.o, None)?,
            ];
            let gate_up = pack_weight(&mut w, &mut descs, &layer.gate_up, None)?;
            let down = pack_weight(&mut w, &mut descs, &layer.down, None)?;
            maj_layers.push(MajoranaLayerAt {
                attn,
                attn_hash_bits,
                gate_up,
                down,
            });

            let mut upload_conv = |conv: &majorana::MajoranaConv| -> Result<ConvAt> {
                Ok(match conv {
                    majorana::MajoranaConv::Fixed(weight) => ConvAt {
                        weight: w.float(weight),
                        project: 0,
                        dynamic: 0,
                    },
                    majorana::MajoranaConv::Dynamic { fixed, project } => ConvAt {
                        weight: w.float(fixed),
                        project: w.half(&project.to_dense(&model.lut)?),
                        dynamic: 1,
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
                q_scale: w.float(&layer.q_scale),
                rel_scale: w.float(&layer.rel_scale),
                profiles: w.float(&layer.rel_profiles),
                sink: w.float(&layer.sink),
                k_conv,
                v_conv,
                attn_conv: w.float(&layer.attn_conv),
                mlp_conv: w.float(&layer.mlp_conv),
                input_norms: layer.input_norms.iter().map(|n| w.float(n)).collect(),
                mlp_norm: w.float(&layer.mlp_norm),
                attn_input: layer.attn_input.chunks_exact(HIDDEN).map(|q| w.float(q)).collect(),
                mlp_input: w.float(&layer.mlp_input),
                router: w.float(&layer.router),
                router_bias: w.float(&layer.router_bias),
                gate_up_rotation: RotationAt::default(),
                down_rotation: RotationAt::default(),
                experts: [(0, 0); 2],
            });
        }

        ensure!(
            model.head.tiers.len() == 3,
            "unexpected Majorana output layer tier count"
        );
        let mut rs_off = 0usize;
        let mut head_tiers = [MajoranaWeightAt::default(); 3];
        let mut head_hash_bits = [None; 3];
        for (idx, tier) in model.head.tiers.iter().enumerate() {
            let n = tier.rows_total();
            head_hash_bits[idx] = hash_bits(tier);
            head_tiers[idx] = pack_weight(&mut w, &mut descs, tier, Some(&model.head.rs[rs_off..rs_off + n]))?;
            rs_off += n;
        }

        let gates: Vec<&MessageGate> = model.layers.iter().flat_map(|l| &l.gates).collect();
        ensure!(gates.len() == MESSAGES, "unexpected number of message gates");
        let gate_down = w.half(&gates.iter().flat_map(|g| &g.down).copied().collect::<Vec<_>>());
        let gate_forget = w.half(&gates.iter().flat_map(|g| &g.forget).copied().collect::<Vec<_>>());
        let gate_gain = w.half(&gates.iter().flat_map(|g| &g.message).copied().collect::<Vec<_>>());
        let message_input = w.float(&model.message_input);
        let final_input = w.float(&model.final_input);
        let final_norm = w.float(&model.final_norm);

        let head_dense = w.float(&model.head.dense);
        let head_dense_rows = model.head.dense.len() / HIDDEN;
        let mut head_starts = [0u32; 5];
        for (n, rows) in model
            .head
            .tiers
            .iter()
            .map(TrellisWeight::rows_total)
            .chain([head_dense_rows])
            .enumerate()
        {
            head_starts[n + 1] = head_starts[n] + rows as u32;
        }
        let row_of_token = gpu.upload(&model.head.row_of_token)?;

        let source = Source::Majorana(model);
        let mut layout = Self::layout(&source);
        let draft = match draft {
            Some(c) => {
                multiplier.add_file(&gpu, c)?;
                Some(Draft::new(&gpu, c, &source, &mut w, &mut layout).context("loading the draft model")?)
            }
            None => None,
        };
        Ok(Self {
            draft,
            kv_format: KvFormat::default(),
            forget: None,
            fingerprint: saved::fingerprint_bytes(g.bytes()),
            model: source,
            majorana: Some(MajoranaGpu {
                gguf: gguf_buf,
                lut_buf,
                lut,
                layers: maj_layers,
                head_tiers,
                head_hash_bits,
            }),
            floats: gpu.upload(&w.floats)?,
            halves: gpu.upload(&w.halves)?,
            expert_table: gpu.upload(&descs)?,
            gpu,
            multiplier,
            pipelines,
            layers,
            gate_down,
            gate_forget,
            gate_gain,
            message_input,
            final_input,
            final_norm,
            head_rotation: RotationAt::default(),
            head_scales: Vec::new(),
            head_dense,
            head_dense_rows,
            head_starts,
            row_of_token,
            layout,
            engrams: Vec::new(),
            kv_codec: None,
        })
    }

    fn layout(model: &Source) -> Layout {
        let (mut f, mut h) = (Space::default(), Space::default());
        let history = (0..RUNS)
            .map(|_| HISTORY.map(|n| [0; 2].map(|_| f.take((PAST + MAX_UNDO) * n))))
            .collect();
        let mut f_batch = |len: usize| f.take(MAX_BATCH * len);
        let mut h_batch = |len: usize| h.take(MAX_BATCH * len);
        let (majorana_xr, majorana_z) = if model.is_majorana() {
            (f_batch(TOP_K * 2 * HIDDEN), f_batch(TOP_K * HIDDEN))
        } else {
            (0, 0)
        };
        let (q_low_rank, o_low_rank) = match model {
            Source::Neutrino(m) => m.max_low_ranks(),
            Source::Majorana(_) => (0, 0),
        };
        Layout {
            history,
            embedding: f_batch(HIDDEN),
            hidden: (0..RUNS).map(|_| f_batch(HIDDEN)).collect(),
            residual: (0..RUNS).map(|_| f_batch(HIDDEN)).collect(),
            inputs: [0; 3].map(|_| f_batch(HIDDEN)),
            messages: f_batch(MESSAGES * HIDDEN),
            message_lows: f_batch(MESSAGES * GATE_RANK),
            gate_lows: [0; 4].map(|_| f_batch(GATE_RANK)),
            gate_scales: [0; 4].map(|_| f_batch(1)),
            q_low: f_batch(q_low_rank.max(1)),
            o_low: f_batch(o_low_rank.max(1)),
            router: f_batch(EXPERTS),
            raw: [Q_DIM, HEADS * REL_DIM, Q_DIM, KV_DIM, KV_DIM, HIDDEN].map(&mut f_batch),
            q: f_batch(Q_DIM),
            rel: f_batch(HEADS * REL_DIM),
            sinks: f_batch(HEADS),
            scores: f_batch(HEADS * MAX_SPLITS * 2),
            sums: f_batch(Q_DIM * MAX_SPLITS),
            attended: f_batch(Q_DIM),
            mlp: f_batch(HIDDEN),
            gate_up: f_batch(TOP_K * HIDDEN),
            down: f_batch(TOP_K * HIDDEN),
            last: f_batch(HIDDEN),
            rows: {
                let tiers = model.head_tier_rows();
                assert_eq!(tiers.len(), 3, "expected 3 output tiers");
                [
                    f_batch(tiers[0]),
                    f_batch(tiers[1]),
                    f_batch(tiers[2]),
                    f_batch(model.head_dense_rows().max(1)),
                ]
            },
            logits: f_batch(model.row_of_token().len()),
            nearest: f_batch(2 + 2 * NEAREST),
            majorana_xr,
            majorana_z,
            rotated_inputs: [0; 3].map(|_| h_batch(HIDDEN)),
            rotated_o: h_batch(Q_DIM),
            rotated_mlp: h_batch(HIDDEN),
            rotated_down: h_batch(TOP_K * INTERMEDIATE),
            floats: f.0,
            halves: h.0,
        }
    }

    /// Such as "Apple M1 Pro".
    pub fn gpu_name(&self) -> String {
        self.gpu.device.name().to_string()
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
            let raw = self.read(session, buf_off, chunk.len() * HIDDEN);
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
            let raw_x = self.read(&session, self.layout.attended, chunk.len() * Q_DIM);
            let raw_y = self.read(&session, self.layout.residual[at_run], chunk.len() * HIDDEN);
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
        let (a_off, b_off, total_rank) = slot;
        let r_pad = pair.rank.next_multiple_of(4);
        ensure!(
            total_rank as usize == base_rank + r_pad,
            "L{layer:02}.attn.{} rank mismatch: GPU has {total_rank}, update wants {}",
            target.name(),
            base_rank + r_pad
        );
        let (a_bytes, b_bytes) = pack_low_rank_update(target, base_a, base_rank, pair, scale)?;
        write_bytes(&self.halves, a_off as usize * 2, &a_bytes);
        write_bytes(&self.halves, (b_off as usize + base_rank * target.cols()) * 2, &b_bytes);
        Ok(())
    }

    /// Start a session that can hold `context` tokens.
    pub fn session(&self, context: usize) -> Result<GpuSession> {
        self.session_with(context, EXTENT, SLIDING_RING, self.kv_format)
    }

    /// Attach a clean-room `CHRKVC1` cross-layer int4 KV codec for all full-attention runs.
    /// Must be called before creating sessions; combines cleanly with both Neutrino-2 and Majorana-1.
    pub fn set_kv_codec(&mut self, codec: &crate::kv_codec::KvCodec) -> Result<()> {
        ensure!(
            codec.max_rank() <= 4096,
            "CHRKVC1 rank {} exceeds GPU kernel maximum (4096)",
            codec.max_rank()
        );
        let mut h_words: Vec<u16> = Vec::new();
        let mut f_words: Vec<f32> = Vec::new();
        let mut groups = Vec::with_capacity(codec.groups.len());
        for gc in &codec.groups {
            let enc_off = u32::try_from(h_words.len()).context("KV codec halves buffer overflow")?;
            h_words.extend_from_slice(&gc.enc_f16);
            let bias_off = u32::try_from(f_words.len()).context("KV codec floats buffer overflow")?;
            f_words.extend_from_slice(&gc.enc_bias);
            let enc_v_off = u32::try_from(h_words.len()).context("KV codec halves buffer overflow")?;
            h_words.extend_from_slice(&gc.enc_v_f16);
            let bias_v_off = u32::try_from(f_words.len()).context("KV codec floats buffer overflow")?;
            f_words.extend_from_slice(&gc.enc_v_bias);
            groups.push(MetalKvCodecGroup {
                enc_off,
                bias_off,
                enc_v_off,
                bias_v_off,
                rank: gc.rank,
                rank_k: gc.rank_k,
                rank_v: gc.rank_v,
                runs: gc.runs.clone(),
            });
        }
        let mut runs_opt: [Option<MetalKvCodecRun>; crate::kv_codec::FULL_RUNS_COUNT] = std::array::from_fn(|_| None);
        for (fi, rd) in codec.runs.iter().enumerate() {
            let wk_off = u32::try_from(h_words.len()).context("KV codec halves buffer overflow")?;
            h_words.extend_from_slice(&rd.wk_f16);
            let wv_off = u32::try_from(h_words.len()).context("KV codec halves buffer overflow")?;
            h_words.extend_from_slice(&rd.wv_f16);
            let mu_k_off = u32::try_from(f_words.len()).context("KV codec floats buffer overflow")?;
            f_words.extend_from_slice(&rd.mu_k);
            let mu_v_off = u32::try_from(f_words.len()).context("KV codec floats buffer overflow")?;
            f_words.extend_from_slice(&rd.mu_v);
            runs_opt[fi] = Some(MetalKvCodecRun {
                group: rd.group,
                rank: rd.rank,
                rank_k: rd.rank_k,
                rank_v: rd.rank_v,
                wk_off,
                wv_off,
                mu_k_off,
                mu_v_off,
            });
        }
        let halves = self.gpu.upload(&h_words)?;
        let floats = self.gpu.upload(&f_words)?;
        self.fingerprint ^= codec.fingerprint();
        self.kv_codec = Some(MetalKvCodec {
            version: codec.version,
            sinks: codec.sinks,
            recent: codec.recent,
            max_rank: codec.max_rank(),
            hot_capacity: codec.hot_capacity(),
            halves,
            floats,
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
        let mut capacities = Vec::with_capacity(RUNS);
        let mut run_lens = Vec::with_capacity(RUNS);
        for i in run_order() {
            // Sliding layers only need their window, used as a ring.
            // Full ones read whole chunks, or use the tiny exact hot ring when `--kv-codec` is active.
            let (capacity, entry_bytes) = if is_full(i) {
                if let Some(kc) = &self.kv_codec {
                    (kc.hot_capacity, KvFormat::Bits16.entry_len())
                } else {
                    (context.next_multiple_of(CHUNK_KEYS), kv_format.of_layer(i).entry_len())
                }
            } else {
                (context.min(ring), kv_format.of_layer(i).entry_len())
            };
            let len = capacity
                .checked_mul(entry_bytes / 2)
                .context("KV cache size overflows")?;
            capacities.push(u32::try_from(capacity).context("a context of this size is too long")?);
            run_lens.push(len);
        }
        let max_halves = (self.gpu.device.maxBufferLength() / 2).min(u32::MAX as usize);
        let plan = plan_cache_banks(&run_lens, max_halves)?;
        let cache_at: Vec<(usize, u32, u32)> = plan
            .places
            .into_iter()
            .zip(capacities)
            .map(|((bank, offset), capacity)| (bank, offset, capacity))
            .collect();
        let allocate = |bytes: usize| {
            let buffer = self
                .gpu
                .device
                .newBufferWithLength_options(bytes, MTLResourceOptions::StorageModeShared);
            buffer.context("GPU allocation failed")
        };
        let cache = plan
            .banks
            .into_iter()
            .map(|halves| allocate(halves * 2))
            .collect::<Result<Vec<_>>>()?;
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
                codes.push(allocate(bytes.max(64))?);
            }
            let chunk_cap = if kc.version == 1 { KVC_CHUNK } else { KVC2_CHUNK };
            let q_tilde_len = chunk_cap * HEADS * kc.max_rank;
            let b_mean_len = chunk_cap * HEADS;
            let scores_len = chunk_cap * HEADS * KVC_SPLITS * 2;
            let sums_len = chunk_cap * HEADS * KVC_SPLITS * kc.max_rank;
            let q_tilde_off = 0u32;
            let b_mean_off = q_tilde_len as u32;
            let scores_off = b_mean_off + b_mean_len as u32;
            let sums_off = scores_off + scores_len as u32;
            let total_floats = sums_off as usize + sums_len;
            Some(MetalKvCodecSession {
                codes,
                v2_offs,
                scratch: allocate(total_floats * 4)?,
                q_tilde_off,
                b_mean_off,
                scores_off,
                sums_off,
            })
        } else {
            None
        };
        Ok(GpuSession {
            pictures: Pictures::default(),
            position: 0,
            batches: 0,
            undone: 0,
            undoable: 0,
            context,
            window,
            kv_format,
            activations: allocate(self.layout.floats * 4)?,
            rotated: allocate(self.layout.halves * 2)?,
            cache,
            cache_at,
            route: allocate(ROUTE_LEN * RUNS)?,
            pieces: Pieces::new(context, self.forget)?,
            lists: allocate(FULL_SPLITS * list_len(context) * 4)?,
            lists_dirty: true,
            lists_piece: usize::MAX,
            draft: self.draft.as_ref().map(|d| d.session(&self.gpu)).transpose()?,
            engram_buf: (!self.engrams.is_empty())
                .then(|| allocate(self.engrams.len() * ENGRAM_SLOT_FLOATS * 4))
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
        Ok(want_logits.then(|| self.logits(session, 0)))
    }

    /// Like [`forward`](Self::forward), but returns the logits after every token.
    pub fn forward_all(&self, session: &mut GpuSession, tokens: &[u32]) -> Result<Vec<Vec<f32>>> {
        let mut out = Vec::new();
        for tokens in tokens.chunks(MAX_BATCH) {
            self.step(session, tokens, tokens.len(), None)?;
            out.extend((0..tokens.len()).map(|i| self.logits(session, i)));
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
        for chunk in tokens.chunks(MAX_BATCH) {
            self.step(session, chunk, chunk.len(), None)?;
            logits.extend((0..chunk.len()).map(|i| self.logits(session, i)));
            for (slot, &r) in residuals.iter_mut().zip(at_runs) {
                let raw = self.read(session, self.layout.residual[r], chunk.len() * HIDDEN);
                slot.extend(raw.chunks_exact(HIDDEN).map(<[f32]>::to_vec));
            }
        }
        Ok((logits, residuals))
    }

    /// Read up to [`MAX_BATCH`] tokens, and return what may follow each: tokens that score at most `margin` below the best.
    pub fn forward_near(&self, session: &mut GpuSession, tokens: &[u32], margin: f32) -> Result<Vec<Vec<Candidate>>> {
        self.step(session, tokens, tokens.len(), Some(margin))?;
        let stride = 2 + 2 * NEAREST;
        // SAFETY: the GPU is idle after `step`, and `layout.nearest` holds `MAX_BATCH * stride` u32 words.
        let raw = unsafe {
            std::slice::from_raw_parts(
                session
                    .activations
                    .contents()
                    .cast::<u32>()
                    .add(self.layout.nearest as usize)
                    .as_ptr(),
                tokens.len() * stride,
            )
        };
        let vocab = self.model.row_of_token().len();
        // SAFETY: the GPU is idle after `step`, and `layout.logits` holds `MAX_BATCH * vocab` floats.
        let all_logits = unsafe {
            std::slice::from_raw_parts(
                session
                    .activations
                    .contents()
                    .cast::<f32>()
                    .add(self.layout.logits as usize)
                    .as_ptr(),
                tokens.len() * vocab,
            )
        };
        let mut out = Vec::with_capacity(tokens.len());
        for (i, slot) in raw.chunks_exact(stride).enumerate() {
            let total = slot[0] as usize;
            if total <= NEAREST {
                out.push(
                    slot[2..2 + total * 2]
                        .chunks_exact(2)
                        .map(|p| (p[0], f32::from_bits(p[1])))
                        .collect(),
                );
            } else {
                out.push(crate::pick::near(&all_logits[i * vocab..(i + 1) * vocab], margin));
            }
        }
        Ok(out)
    }

    /// Process one batch, and compute output rows (and optional shortlist) for its last `outputs` tokens.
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
        // With a limit, a new piece of the text may push out an old one, from its first token on.
        let end = session.position + tokens.len();
        let mut started_any = false;
        for start in (session.position..end).filter(|p| p.is_multiple_of(PIECE)) {
            session.pieces.start(start)?;
            started_any = true;
        }
        let cur_piece = session.position / PIECE;
        if session.lists_dirty || started_any || (session.pieces.forgets() && cur_piece != session.lists_piece) {
            let stride = list_len(session.context);
            let mut lists = vec![0u32; FULL_SPLITS * stride];
            for (split, list) in session.pieces.lists(session.position, FULL_SPLITS).iter().enumerate() {
                lists[split * stride] = list.len() as u32;
                lists[split * stride + 1..][..list.len() * 3].copy_from_slice(list.as_flattened());
            }
            // SAFETY: plain numbers.
            let bytes = unsafe { std::slice::from_raw_parts(lists.as_ptr().cast::<u8>(), lists.len() * 4) };
            write_bytes(&session.lists, 0, bytes);
            session.lists_dirty = false;
            session.lists_piece = cur_piece;
        }
        // SAFETY: the GPU is idle between steps, and the layout reserves room for a whole batch.
        unsafe {
            let to = session
                .activations
                .contents()
                .cast::<f32>()
                .add(self.layout.embedding as usize);
            to.copy_from_nonoverlapping(NonNull::from(&embeddings[..]).cast(), embeddings.len());
        }
        if let Some(engram_buf) = &session.engram_buf {
            ensure!(
                engram_buf.length() >= self.engrams.len() * ENGRAM_SLOT_FLOATS * 4,
                "session was created before attach_engram"
            );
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
                // SAFETY: `engram_buf` is idle shared GPU memory sized for `engrams.len() * ENGRAM_SLOT_FLOATS` floats.
                unsafe {
                    let dst = engram_buf.contents().cast::<f32>();
                    dst.add(base + ENGRAM_KEY_OFF)
                        .copy_from_nonoverlapping(NonNull::from(&keys[..]).cast(), keys.len());
                    dst.add(base + ENGRAM_VAL_OFF)
                        .copy_from_nonoverlapping(NonNull::from(&values[..]).cast(), values.len());
                    dst.add(base + ENGRAM_MASK_OFF)
                        .copy_from_nonoverlapping(NonNull::from(&masks[..]).cast(), masks.len());
                }
            }
        }

        self.run(session, |encoder| {
            let last = self.encode_layers(encoder, session, tokens.len(), stop_after_run)?;
            if stop_after_run.is_some() {
                return Ok(());
            }
            self.encode_kv_codec_pack(encoder, session, tokens.len());
            if outputs > 0 {
                self.encode_head(encoder, session, &last, tokens.len() - outputs, outputs)?;
                if let Some(margin) = margin {
                    let shortlist = Shortlist {
                        logits: self.layout.logits,
                        out: self.layout.nearest,
                        tokens: self.model.row_of_token().len() as u32,
                        margin,
                    };
                    dispatch(encoder, &self.pipelines.shortlist, &shortlist, (outputs, 1), THREADS);
                }
            }
            self.encode_draft_read(encoder, session, &last, tokens.len())
        })?;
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

    /// Encode a picture on the Metal GPU using the Inkling-2-Mini vision encoder (zero-copy mapped BF16 weights).
    pub fn encode_picture(&self, vision: &crate::vision::Vision, picture: &crate::vision::Picture) -> Result<Vec<f32>> {
        use crate::vision::{HEADS, HIDDEN as V_HIDDEN, MERGED, MLP as V_MLP, OUTPUT as V_OUTPUT, PATCH_INPUTS};

        let offsets = vision.offsets()?;
        let inputs = vision.prepare_inputs(picture)?;
        let rows = inputs.rows;
        let tokens = inputs.tokens;

        let weights = self.gpu.map_bytes(vision.bytes())?;
        let x_buf = self.gpu.upload(&inputs.pos_embed)?;
        let pixels_buf = self.gpu.upload(&inputs.pixels)?;
        let angles_buf = self.gpu.upload(&inputs.angles)?;
        let normed_buf = self.gpu.allocate(rows * V_HIDDEN * 4)?;
        let scratch_floats = (rows * 3 * V_HIDDEN).max(rows * V_MLP).max(tokens * V_OUTPUT);
        let scratch_buf = self.gpu.allocate(scratch_floats * 4)?;
        let out_buf = self.gpu.allocate(tokens * V_OUTPUT * 4)?;

        let commands = self.gpu.queue.commandBuffer().context("no command buffer")?;
        let encoder = commands
            .computeCommandEncoderWithDispatchType(MTLDispatchType::Concurrent)
            .context("no encoder")?;
        let p = &self.pipelines;

        // SAFETY: all buffers live until `commands.waitUntilCompleted()` below.
        unsafe {
            encoder.setBuffer_offset_atIndex(Some(&weights), 0, 0);
            encoder.setBuffer_offset_atIndex(Some(&angles_buf), 0, 3);
        }

        let bind_io = |in_buf: &Buffer, out_b: &Buffer| {
            // SAFETY: buffers live until command buffer completion.
            unsafe {
                encoder.setBuffer_offset_atIndex(Some(in_buf), 0, 1);
                encoder.setBuffer_offset_atIndex(Some(out_b), 0, 2);
            }
        };
        let gemm = |in_buf: &Buffer,
                    out_b: &Buffer,
                    w_off: usize,
                    b_off: Option<usize>,
                    x_off: usize,
                    out_off: usize,
                    m: usize,
                    n: usize,
                    k: usize,
                    do_gelu: bool,
                    add_to_out: bool| {
            bind_io(in_buf, out_b);
            let flags = u32::from(b_off.is_some()) | (u32::from(do_gelu) << 1) | (u32::from(add_to_out) << 2);
            let params = VisionGemm {
                w_off: w_off as u64,
                b_off: b_off.unwrap_or(0) as u64,
                x_off: x_off as u32,
                out_off: out_off as u32,
                m: m as u32,
                n: n as u32,
                k: k as u32,
                flags,
            };
            dispatch(&encoder, &p.vision_gemm, &params, (n.div_ceil(32), m.div_ceil(64)), 128);
        };
        let layernorm = |in_buf: &Buffer, out_b: &Buffer, w_off: usize, b_off: usize| {
            bind_io(in_buf, out_b);
            let params = VisionNorm {
                w_off: w_off as u64,
                b_off: b_off as u64,
                rows: rows as u32,
                width: V_HIDDEN as u32,
            };
            dispatch(&encoder, &p.vision_layernorm, &params, (rows, 1), THREADS);
        };
        let add_scaled = |more_buf: &Buffer, dst_buf: &Buffer, gamma_off: usize| {
            bind_io(more_buf, dst_buf);
            let count = rows * V_HIDDEN;
            let params = VisionAddScaled {
                gamma_off: gamma_off as u64,
                count: count as u32,
                width: V_HIDDEN as u32,
            };
            dispatch(
                &encoder,
                &p.vision_add_scaled,
                &params,
                (count.div_ceil(THREADS), 1),
                THREADS,
            );
        };

        // Patch embedding added onto pre-loaded position embeddings (`x_buf[V_HIDDEN..]`), then `ln_pre`.
        gemm(
            &pixels_buf,
            &x_buf,
            offsets.patch_embed_w,
            None,
            0,
            V_HIDDEN,
            rows - 1,
            V_HIDDEN,
            PATCH_INPUTS,
            false,
            true,
        );
        barrier(&encoder);
        layernorm(&x_buf, &x_buf, offsets.ln_pre_w, offsets.ln_pre_b);
        barrier(&encoder);

        let q_off = 0usize;
        let k_off = rows * V_HIDDEN;
        let v_off = 2 * rows * V_HIDDEN;
        for layer in &offsets.layers {
            layernorm(&x_buf, &normed_buf, layer.ln_1_w, layer.ln_1_b);
            barrier(&encoder);

            // Q, K, V projections write non-overlapping slices of `scratch_buf`, so they can run concurrently.
            gemm(
                &normed_buf,
                &scratch_buf,
                layer.q_w,
                Some(layer.q_b),
                0,
                q_off,
                rows,
                V_HIDDEN,
                V_HIDDEN,
                false,
                false,
            );
            gemm(
                &normed_buf,
                &scratch_buf,
                layer.k_w,
                Some(layer.k_b),
                0,
                k_off,
                rows,
                V_HIDDEN,
                V_HIDDEN,
                false,
                false,
            );
            gemm(
                &normed_buf,
                &scratch_buf,
                layer.v_w,
                Some(layer.v_b),
                0,
                v_off,
                rows,
                V_HIDDEN,
                V_HIDDEN,
                false,
                false,
            );
            barrier(&encoder);

            bind_io(&scratch_buf, &normed_buf);
            let rope = VisionRope {
                rows: rows as u32,
                q_off: q_off as u32,
                k_off: k_off as u32,
                unused: 0,
            };
            dispatch(&encoder, &p.vision_rope, &rope, (rows, HEADS), LANES);
            barrier(&encoder);

            let attend = VisionAttend {
                rows: rows as u32,
                q_off: q_off as u32,
                k_off: k_off as u32,
                v_off: v_off as u32,
            };
            dispatch(&encoder, &p.vision_attend, &attend, (rows.div_ceil(32), HEADS), 128);
            barrier(&encoder);

            gemm(
                &normed_buf,
                &scratch_buf,
                layer.out_w,
                Some(layer.out_b),
                0,
                0,
                rows,
                V_HIDDEN,
                V_HIDDEN,
                false,
                false,
            );
            barrier(&encoder);
            add_scaled(&scratch_buf, &x_buf, layer.ls_1);
            barrier(&encoder);

            layernorm(&x_buf, &normed_buf, layer.ln_2_w, layer.ln_2_b);
            barrier(&encoder);
            gemm(
                &normed_buf,
                &scratch_buf,
                layer.fc_w,
                Some(layer.fc_b),
                0,
                0,
                rows,
                V_MLP,
                V_HIDDEN,
                true,
                false,
            );
            barrier(&encoder);
            gemm(
                &scratch_buf,
                &normed_buf,
                layer.proj_w,
                Some(layer.proj_b),
                0,
                0,
                rows,
                V_HIDDEN,
                V_MLP,
                false,
                false,
            );
            barrier(&encoder);
            add_scaled(&normed_buf, &x_buf, layer.ls_2);
            barrier(&encoder);
        }

        // Merger: skip CLS row (`x_off = V_HIDDEN`), reshape `[tokens, 4096] -> [tokens, 4096] -> [tokens, 2304]`.
        gemm(
            &x_buf,
            &scratch_buf,
            offsets.proj_in_w,
            None,
            V_HIDDEN,
            0,
            tokens,
            V_MLP,
            V_HIDDEN * MERGED,
            true,
            false,
        );
        barrier(&encoder);
        gemm(
            &scratch_buf,
            &out_buf,
            offsets.proj_out_w,
            None,
            0,
            0,
            tokens,
            V_OUTPUT,
            V_MLP,
            false,
            false,
        );

        encoder.endEncoding();
        commands.commit();
        commands.waitUntilCompleted();
        if let Some(error) = commands.error() {
            anyhow::bail!("GPU vision error: {}", error.localizedDescription());
        }
        let len = tokens * V_OUTPUT;
        // SAFETY: `out_buf` holds `tokens * V_OUTPUT` floats and the GPU is idle after `waitUntilCompleted`.
        Ok(unsafe { std::slice::from_raw_parts(out_buf.contents().cast::<f32>().as_ptr(), len) }.to_vec())
    }

    /// Run commands on a session, and wait for them.
    fn run(&self, session: &GpuSession, encode: impl FnOnce(&Encoder) -> Result<()>) -> Result<()> {
        let commands = self.gpu.queue.commandBuffer().context("no command buffer")?;
        let encoder = commands
            .computeCommandEncoderWithDispatchType(MTLDispatchType::Concurrent)
            .context("no encoder")?;
        let buffers = [
            &session.activations,
            &session.rotated,
            &self.floats,
            &self.halves,
            &session.cache[0],
            &session.route,
            &self.expert_table,
        ];
        for (i, buffer) in buffers.into_iter().enumerate() {
            // SAFETY: these outlive the wait below.
            unsafe { encoder.setBuffer_offset_atIndex(Some(buffer), 0, 8 + i) };
        }
        // SAFETY: as above.
        unsafe { encoder.setBuffer_offset_atIndex(Some(&session.lists), 0, 6) };
        if let Some(engram_buf) = &session.engram_buf {
            // SAFETY: `engram_buf` outlives the command buffer wait below.
            unsafe { encoder.setBuffer_offset_atIndex(Some(engram_buf), 0, 7) };
        }
        if let (Some(kc), Some(kcs)) = (&self.kv_codec, &session.kv_codec) {
            // SAFETY: `kc` and `kcs` buffers outlive the command buffer wait below.
            unsafe {
                encoder.setBuffer_offset_atIndex(Some(&kc.halves), 0, 16);
                encoder.setBuffer_offset_atIndex(Some(&kc.floats), 0, 17);
                encoder.setBuffer_offset_atIndex(Some(&kcs.scratch), 0, 19);
            }
        }
        if let Some(maj) = &self.majorana {
            // SAFETY: `maj.gguf` and `maj.lut_buf` outlive the command buffer wait below.
            unsafe {
                encoder.setBuffer_offset_atIndex(Some(&maj.gguf), 0, 0);
                encoder.setBuffer_offset_atIndex(Some(&maj.lut_buf), 0, 4);
            }
        }
        let encoded = encode(&encoder);
        // Encoders must be ended, even after errors.
        encoder.endEncoding();
        encoded?;
        commands.commit();
        commands.waitUntilCompleted();
        if let Some(error) = commands.error() {
            anyhow::bail!("GPU error: {}", error.localizedDescription());
        }
        Ok(())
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
        session.lists_dirty = true;
        let back = session.pieces.back_to(session.position);
        back.expect("a few tokens back, nothing was overwritten");
        session.recent_tokens.undo(count);
        if let Some(draft) = &mut session.draft {
            draft.undo(count);
        }
    }

    fn encode_engrams_at(&self, encoder: &Encoder, session: &GpuSession, at_run: usize, hidden: u32, tokens: usize) {
        if session.engram_buf.is_none() {
            return;
        }
        for (idx, (src, _)) in self.engrams.iter().enumerate() {
            let cfg = src.config();
            if cfg.inject_run == at_run {
                let base = (idx * ENGRAM_SLOT_FLOATS) as u32;
                let params = ApplyEngram {
                    hidden,
                    key: base + ENGRAM_KEY_OFF as u32,
                    value: base + ENGRAM_VAL_OFF as u32,
                    mask: base + ENGRAM_MASK_OFF as u32,
                    gate_temp: cfg.gate_temp,
                    gate_bias: cfg.gate_bias,
                };
                dispatch(encoder, &self.pipelines.apply_engram, &params, (tokens, 1), THREADS);
                barrier(encoder);
            }
        }
    }

    /// Returns the states that feed the output layer.
    fn encode_layers(
        &self,
        encoder: &Encoder,
        session: &GpuSession,
        tokens: usize,
        stop_after_run: Option<usize>,
    ) -> Result<Vec<u32>> {
        let mut hidden = self.layout.embedding;
        self.encode_engrams_at(encoder, session, 0, hidden, tokens);
        let mut blocks: Vec<u32> = Vec::new();
        let mut run = 0;
        let mut layer = |i: usize, hidden: u32, blocks: &mut Vec<u32>, gated: bool| {
            let done_run = run;
            self.encode_layer(encoder, session, tokens, run, i, hidden, blocks, gated)?;
            run += 1;
            let next_hidden = self.layout.hidden[done_run];
            self.encode_engrams_at(encoder, session, run, next_hidden, tokens);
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
                    states: [previous[0], hidden],
                    query: self.message_input,
                    down: self.gate_down,
                    messages: self.layout.messages,
                    lows: self.layout.message_lows,
                };
                // SAFETY: threadgroup memory for one message.
                unsafe { encoder.setThreadgroupMemoryLength_atIndex(HIDDEN * 4, 0) };
                dispatch(
                    encoder,
                    &self.pipelines.prepare_messages,
                    &prepare,
                    (MESSAGES, tokens),
                    THREADS,
                );
                barrier(encoder);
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

    #[allow(clippy::too_many_arguments)]
    fn encode_layer(
        &self,
        encoder: &Encoder,
        session: &GpuSession,
        tokens: usize,
        run: usize,
        i: usize,
        hidden: u32,
        blocks: &mut Vec<u32>,
        gated: bool,
    ) -> Result<()> {
        let (at, l, p) = (&self.layers[i], &self.layout, &self.pipelines);
        let full = self.model.layer_full(i);
        let log_scale_floor = self.model.layer_log_scale_floor(i);
        let position = session.position as u32;
        let bank = session.batches % 2;
        let copies = l.history[run].iter().zip(HISTORY);
        let history: Vec<History> = copies
            .map(|(copies, len)| History {
                last: copies[bank] + (session.undone * len) as u32,
                next: copies[1 - bank],
                saved: (PAST + MAX_UNDO.min(tokens - 1)) as u32,
            })
            .collect();
        let route = run * ROUTE_LEN;
        // SAFETY: the buffer holds a record for every run, and outlives the command buffer.
        unsafe { encoder.setBuffer_offset_atIndex(Some(&session.route), route, 13) };

        // `which` is 0 to 2 for query, key and value, or 3 for the MLP.
        let input = |states: &[u32], query: Option<u32>, which: usize, norm, rotation, out, rotated| {
            let mut mix = Mix {
                norm,
                rotation,
                out,
                rotated,
                low: l.gate_lows[which],
                scale: l.gate_scales[which],
                ..Mix::default()
            };
            mix.states[..states.len()].copy_from_slice(states);
            match query {
                Some(query) => (mix.count, mix.query) = (states.len() as u32, query),
                None => mix.states[0] = hidden,
            }
            mix
        };
        let build = |mixes: &[(usize, Mix)]| {
            if gated {
                let message = |which: usize| ((i - LOOP.start) * 4 + which) as u32;
                let gated = mixes.iter().map(|&(which, mix)| Mix {
                    gated: 1,
                    down: self.gate_down + message(which) * (GATE_RANK * 2 * HIDDEN) as u32,
                    message_low: l.message_lows + message(which) * GATE_RANK as u32,
                    tokens: tokens as u32,
                    ..mix
                });
                let gated: Vec<Mix> = gated.collect();
                for mix in &gated {
                    self.encode_mix(encoder, mix, tokens);
                }
                barrier(encoder);
                let (pg_pipe, pg_y) = if tokens >= 16 {
                    (&p.project_gate[1], tokens.div_ceil(8))
                } else {
                    (&p.project_gate[0], tokens)
                };
                for mix in &gated {
                    dispatch(encoder, pg_pipe, mix, (GATE_RANK, pg_y), LANES);
                }
                barrier(encoder);
                let (bm_pipe, bm_y) = if tokens >= 16 {
                    (&p.blend_message[1], tokens.div_ceil(8))
                } else {
                    (&p.blend_message[0], tokens)
                };
                for &(which, mix) in mixes {
                    let n = message(which);
                    let blend = Blend {
                        x: mix.out,
                        message: l.messages + n * HIDDEN as u32,
                        low: mix.low,
                        forget: self.gate_forget + n * (HIDDEN * GATE_RANK) as u32,
                        gain: self.gate_gain + n * (HIDDEN * GATE_RANK) as u32,
                        tokens: tokens as u32,
                    };
                    dispatch(encoder, bm_pipe, &blend, (HIDDEN / LANES, bm_y), LANES);
                }
                barrier(encoder);
            }
            for &(_, mut mix) in mixes {
                if gated {
                    // Only normalizing and rotating is left.
                    (mix.states[0], mix.count) = (mix.out, 0);
                }
                self.encode_mix(encoder, &mix, tokens);
            }
            barrier(encoder);
        };

        // Attention inputs: one, or separate ones for query, key and value.
        let states: Vec<u32> = blocks.iter().copied().chain([hidden]).collect();
        let inputs = if gated { 3 } else { at.input_norms.len() };
        let mixes = (0..inputs).map(|n| {
            let query = (!at.attn_input.is_empty()).then(|| at.attn_input[n % at.attn_input.len()]);
            let norm = at.input_norms[n % at.input_norms.len()];
            (
                n,
                input(
                    &states,
                    query,
                    n,
                    norm,
                    at.attn_rotation,
                    l.inputs[n],
                    l.rotated_inputs[n],
                ),
            )
        });
        build(&mixes.collect::<Vec<_>>());

        let dense_with = |pipelines: &[Pipeline; 2], matrix, x, cols: usize, out, rows| {
            let (pipe, y) = if tokens >= 16 {
                (&pipelines[1], tokens.div_ceil(8))
            } else {
                (&pipelines[0], tokens)
            };
            dispatch(
                encoder,
                pipe,
                &DenseMul {
                    matrix,
                    x,
                    cols: cols as u32,
                    rows: rows as u32,
                    out,
                    tokens: tokens as u32,
                },
                (rows, y),
                LANES,
            );
        };
        let dense = |matrix, x, cols: usize, out, rows| dense_with(&p.dense_mul, matrix, x, cols, out, rows);
        // Start a correction, and return what's needed to finish it.
        let low_rank = |low: Option<(u32, u32, u32)>, x, cols, z| {
            low.map_or(LowRankAt::default(), |(a, b, rank)| {
                dense(b, x, cols, z, rank as usize);
                LowRankAt { rank, a, z }
            })
        };
        let q_low = if let Some(maj) = &self.majorana {
            self.encode_majorana_attn5(encoder, &maj.layers[i], inputs, tokens, at.sink);
            LowRankAt::default()
        } else {
            let [q, rel, out_gate, k, v, _] = self.neutrino_model().layers[i].matrices();
            let first = [(q, 0), (rel, 0), (out_gate, 0), (k, 1), (v, 2)];
            let together: usize = first.iter().map(|(m, _)| m.rows() / LANES).sum();
            for (n, (m, input)) in first.into_iter().enumerate() {
                let x = l.rotated_inputs[input % inputs];
                let shares = shares(together, tokens);
                self.encode_mul(
                    encoder,
                    session,
                    m,
                    Table::Expert,
                    x,
                    tokens,
                    at.scales[n],
                    l.raw[n],
                    shares,
                )?;
            }
            let q_low = low_rank(at.q_low, l.inputs[0], HIDDEN, l.q_low);
            dense(at.sink, l.inputs[0], HIDDEN, l.sinks, HEADS);
            q_low
        };
        barrier(encoder);

        let prepare = PrepareQ {
            q: l.raw[0],
            rel: l.raw[1],
            q_scale: at.q_scale,
            rel_scale: at.rel_scale,
            low: q_low,
            log_scale_floor,
            position,
            q_out: l.q,
            rel_out: l.rel,
        };
        dispatch(encoder, &p.prepare_q, &prepare, (HEADS, tokens), LANES);
        let (bank, cache, capacity) = session.cache_at[run];
        // SAFETY: `session.cache` outlives the command buffer wait in `run`.
        unsafe { encoder.setBuffer_offset_atIndex(Some(&session.cache[bank]), 0, 12) };
        let use_codec = full && self.kv_codec.is_some() && session.kv_codec.is_some();
        let small = if use_codec {
            false
        } else {
            session.kv_format.of_layer(i) == KvFormat::Bits8
        };
        let (placed, boundary, first_entry, next_entry) = if let Some(kc) = self.kv_codec.as_ref().filter(|_| use_codec)
        {
            let pos = session.position;
            let (first_e, bnd, next_e) = if pos < kc.sinks {
                (pos, kc.sinks, kc.sinks + (kc.sinks % crate::kv_codec::HOT_RING))
            } else {
                let r0 = pos % crate::kv_codec::HOT_RING;
                (kc.sinks + r0, pos + (crate::kv_codec::HOT_RING - r0), kc.sinks)
            };
            (1u32, bnd as u32, first_e as u32, next_e as u32)
        } else if full {
            let boundary = (session.position + 1).next_multiple_of(PIECE);
            let next_entry = if boundary < session.position + tokens {
                session.pieces.entry(boundary)
            } else {
                0
            };
            (
                1u32,
                boundary as u32,
                session.pieces.entry(session.position) as u32,
                next_entry as u32,
            )
        } else {
            (0u32, 0u32, 0u32, 0u32)
        };
        // Keys, then values, then the scales of each.
        let part_len = capacity * KV_DIM as u32 / if small { 2 } else { 1 };
        for (n, conv) in [at.k_conv, at.v_conv].into_iter().enumerate() {
            let prepare = PrepareKv {
                raw: l.raw[3 + n],
                input: l.inputs[(1 + n) % inputs],
                conv,
                is_key: u32::from(n == 0),
                history: history[n],
                position,
                tokens: tokens as u32,
                cache: cache + n as u32 * part_len,
                capacity,
                small: u32::from(small),
                scales: cache + 2 * part_len + (n * KV_HEADS) as u32 * capacity,
                placed,
                boundary,
                first_entry,
                next_entry,
            };
            dispatch(encoder, &p.prepare_kv, &prepare, (tokens, 1), THREADS);
        }
        barrier(encoder);

        if use_codec {
            self.encode_kv_codec_attend(encoder, session, run, at, cache, part_len, tokens);
        } else {
            let splits = if full { FULL_SPLITS } else { SLIDING_SPLITS };
            let mut attend = Attend {
                q: l.q,
                rel: l.rel,
                sinks: l.sinks,
                gate: l.raw[2],
                profiles: at.profiles,
                cache,
                capacity,
                position,
                window: if full { i32::MAX as u32 } else { session.window as u32 },
                splits: splits as u32,
                scores: l.scores,
                sums: l.sums,
                out: l.attended,
                first: 0,
                lists: list_len(session.context) as u32,
            };
            let (pipelines, widest, threads) = if full {
                (&p.attend_chunks[usize::from(small)], CHUNK_WIDTH, THREADS)
            } else {
                (&p.attend[usize::from(small)], SLIDING_WIDTH, LANES)
            };
            for (pipeline, width) in pipelines.iter().zip(WIDTHS) {
                let groups = (tokens - attend.first as usize) / width;
                if groups > 0 && width <= widest {
                    dispatch(encoder, pipeline, &attend, (KV_HEADS * splits, groups), threads);
                    attend.first += (groups * width) as u32;
                }
            }
            barrier(encoder);
            dispatch(encoder, &p.finish_attend, &attend, (HEADS, tokens), LANES);
            barrier(encoder);
        }

        let o_low = if let Some(maj) = &self.majorana {
            self.encode_majorana_dense(
                encoder,
                &maj.layers[i].attn[5],
                maj.layers[i].attn_hash_bits[5],
                l.attended,
                l.raw[5],
                tokens,
            );
            LowRankAt::default()
        } else {
            let o = self.neutrino_model().layers[i].matrices()[5];
            let rotate = Rotate {
                input: l.attended,
                rotation: at.o_rotation,
                rotated: l.rotated_o,
            };
            encoder.setComputePipelineState(&p.rotate_input);
            // SAFETY: threadgroup memory for one input.
            unsafe { encoder.setThreadgroupMemoryLength_atIndex(Q_DIM * 4, 0) };
            dispatch(encoder, &p.rotate_input, &rotate, (tokens, 1), THREADS);
            barrier(encoder);
            let (x, shares) = (l.rotated_o, shares(o.rows() / LANES, tokens));
            self.encode_mul(
                encoder,
                session,
                o,
                Table::Expert,
                x,
                tokens,
                at.scales[5],
                l.raw[5],
                shares,
            )?;
            low_rank(at.o_low, l.attended, Q_DIM, l.o_low)
        };
        barrier(encoder);

        let starts_block = i.is_multiple_of(BLOCK);
        let finish = FinishAttention {
            raw: l.raw[5],
            low: o_low,
            conv: at.attn_conv,
            history: history[2],
            tokens: tokens as u32,
            add_hidden: u32::from(!starts_block),
            hidden,
            out: l.residual[run],
        };
        dispatch(encoder, &p.finish_attention, &finish, (HIDDEN / LANES, 1), LANES);
        barrier(encoder);
        if starts_block {
            blocks.push(hidden);
        }

        let states: Vec<u32> = blocks.iter().copied().chain([l.residual[run]]).collect();
        build(&[(
            3,
            input(
                &states,
                Some(at.mlp_input),
                3,
                at.mlp_norm,
                at.gate_up_rotation,
                l.mlp,
                l.rotated_mlp,
            ),
        )]);
        if let Some(maj) = &self.majorana {
            dense_with(&p.dense_mul_f32, at.router, l.mlp, HIDDEN, l.router, EXPERTS);
            barrier(encoder);
            let ml = &maj.layers[i];
            let router = Router {
                logits: l.router,
                bias: at.router_bias,
                table: 0,
                tokens: tokens as u32,
            };
            dispatch(encoder, &p.route, &router, (tokens, 1), THREADS);
            barrier(encoder);
            let group_params = Router {
                logits: ml.gate_up.desc,
                bias: ml.down.desc,
                table: 0,
                tokens: tokens as u32,
            };
            dispatch(encoder, &p.majorana_group_picks, &group_params, (1, 1), THREADS);
            barrier(encoder);
            self.encode_majorana_moe_pair(encoder, session, &ml.gate_up, &ml.down, l.mlp, l.down, route, tokens);
        } else {
            dense(at.router, l.mlp, HIDDEN, l.router, EXPERTS);
            barrier(encoder);
            let table = (i * EXPERTS) as u32;
            let router = Router {
                logits: l.router,
                bias: at.router_bias,
                table,
                tokens: tokens as u32,
            };
            dispatch(encoder, &p.route, &router, (tokens, 1), THREADS);
            barrier(encoder);
            dispatch(encoder, &p.group_picks, &router, (1, 1), THREADS);
            barrier(encoder);
            self.encode_experts(encoder, session, at, table, route, tokens, 0);
            barrier(encoder);
            let activate = Rotate {
                input: l.gate_up,
                rotation: at.down_rotation,
                rotated: l.rotated_down,
            };
            // SAFETY: threadgroup memory for one expert's inner activation.
            unsafe { encoder.setThreadgroupMemoryLength_atIndex(INTERMEDIATE * 4, 0) };
            dispatch(encoder, &p.activate_experts, &activate, (TOP_K * tokens, 1), THREADS);
            barrier(encoder);
            self.encode_experts(encoder, session, at, table, route, tokens, 1);
            barrier(encoder);
        }
        let finish = FinishMlp {
            parts: l.down,
            conv: at.mlp_conv,
            history: history[3],
            tokens: tokens as u32,
            residual: l.residual[run],
            out: l.hidden[run],
        };
        dispatch(encoder, &p.finish_mlp, &finish, (HIDDEN / LANES, 1), LANES);
        barrier(encoder);
        Ok(())
    }

    fn encode_mix(&self, encoder: &Encoder, mix: &Mix, tokens: usize) {
        // SAFETY: threadgroup memory for one input.
        unsafe { encoder.setThreadgroupMemoryLength_atIndex(HIDDEN * 4, 0) };
        dispatch(encoder, &self.pipelines.mix_input, mix, (tokens, 1), THREADS);
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_kv_codec_attend(
        &self,
        encoder: &Encoder,
        session: &GpuSession,
        run: usize,
        at: &LayerAt,
        cache_k: u32,
        part_len: u32,
        tokens: usize,
    ) {
        let (Some(kc), Some(kcs)) = (&self.kv_codec, &session.kv_codec) else {
            return;
        };
        let fi = crate::kv_codec::full_run_index(run).expect("full run index");
        let rd = &kc.runs[fi];
        let l = &self.layout;
        let p = &self.pipelines;
        // SAFETY: `kcs.codes` outlives the command buffer wait in `run`.
        unsafe { encoder.setBuffer_offset_atIndex(Some(&kcs.codes[rd.group]), 0, 18) };
        let position = session.position as u32;
        let cache_v = cache_k + part_len;
        if kc.version == 2 {
            let (code_v_off, scale_k_off, scale_v_off) = kcs.v2_offs[rd.group];
            for first_tok in (0..tokens).step_by(KVC2_CHUNK) {
                let chunk = (tokens - first_tok).min(KVC2_CHUNK);
                let max_t = session.position + first_tok + chunk - 1;
                if max_t >= kc.sinks + kc.recent {
                    let fold = KvCodec2FoldQ {
                        q: l.q,
                        first_tok: first_tok as u32,
                        wk_off: rd.wk_off,
                        mu_k_off: rd.mu_k_off,
                        rank_k: rd.rank_k as u32,
                        q_tilde: kcs.q_tilde_off,
                        b_mean: kcs.b_mean_off,
                    };
                    dispatch(encoder, &p.kv_codec2_fold_q, &fold, (KV_HEADS, chunk), THREADS);
                    barrier(encoder);
                    let mut tok_in_chunk = 0usize;
                    let r128 = rd.rank_k <= 128 && rd.rank_v <= 128;
                    let widths: &[(usize, &Pipeline)] = if r128 {
                        &[
                            (16usize, &p.kv_codec2_attend_w16_r128),
                            (8usize, &p.kv_codec2_attend_w8_r128),
                            (4usize, &p.kv_codec2_attend_w4_r128),
                            (2usize, &p.kv_codec2_attend_w2_r128),
                            (1usize, &p.kv_codec2_attend_w1_r128),
                        ]
                    } else {
                        &[
                            (8usize, &p.kv_codec2_attend_w8),
                            (4usize, &p.kv_codec2_attend_w4),
                            (2usize, &p.kv_codec2_attend_w2),
                            (1usize, &p.kv_codec2_attend_w1),
                        ]
                    };
                    for &(w, pipe) in widths {
                        let count_w = (chunk - tok_in_chunk) / w;
                        if count_w > 0 {
                            let attend = KvCodec2Attend {
                                rel: l.rel,
                                profiles: at.profiles,
                                first_tok: first_tok as u32,
                                tok_in_chunk: tok_in_chunk as u32,
                                position,
                                sinks: kc.sinks as u32,
                                recent: kc.recent as u32,
                                rank_k: rd.rank_k as u32,
                                rank_v: rd.rank_v as u32,
                                q_tilde: kcs.q_tilde_off,
                                b_mean: kcs.b_mean_off,
                                scores: kcs.scores_off,
                                sums: kcs.sums_off,
                                pos_stride: session.context as u32,
                                code_v_off,
                                scale_k_off,
                                scale_v_off,
                            };
                            dispatch(encoder, pipe, &attend, (KV_HEADS * KVC_SPLITS, count_w), THREADS);
                            tok_in_chunk += count_w * w;
                        }
                    }
                    barrier(encoder);
                }
                let finish = KvCodecFinish {
                    q: l.q,
                    rel: l.rel,
                    sinks_act: l.sinks,
                    gate: l.raw[2],
                    profiles: at.profiles,
                    cache_k,
                    cache_v,
                    wv_off: rd.wv_off,
                    mu_v_off: rd.mu_v_off,
                    first_tok: first_tok as u32,
                    position,
                    sinks: kc.sinks as u32,
                    recent: kc.recent as u32,
                    rank: rd.rank_v as u32,
                    scores: kcs.scores_off,
                    sums: kcs.sums_off,
                    out: l.attended,
                };
                dispatch(encoder, &p.kv_codec_finish, &finish, (KV_HEADS, chunk), HEAD_DIM);
                barrier(encoder);
            }
            return;
        }
        for first_tok in (0..tokens).step_by(KVC_CHUNK) {
            let chunk = (tokens - first_tok).min(KVC_CHUNK);
            let max_t = session.position + first_tok + chunk - 1;
            if max_t >= kc.sinks + kc.recent {
                let fold = KvCodecFoldQ {
                    q: l.q,
                    first_tok: first_tok as u32,
                    wk_off: rd.wk_off,
                    mu_k_off: rd.mu_k_off,
                    rank: rd.rank as u32,
                    chunk: chunk as u32,
                    q_tilde: kcs.q_tilde_off,
                    b_mean: kcs.b_mean_off,
                };
                dispatch(
                    encoder,
                    &p.kv_codec_fold_q,
                    &fold,
                    (KV_HEADS, rd.rank.div_ceil(128)),
                    128,
                );
                barrier(encoder);
                let total_rows = chunk * HEADS;
                let attend = KvCodecAttend {
                    rel: l.rel,
                    profiles: at.profiles,
                    first_tok: first_tok as u32,
                    position,
                    sinks: kc.sinks as u32,
                    recent: kc.recent as u32,
                    rank: rd.rank as u32,
                    total_rows: total_rows as u32,
                    q_tilde: kcs.q_tilde_off,
                    b_mean: kcs.b_mean_off,
                    scores: kcs.scores_off,
                    sums: kcs.sums_off,
                };
                let warps = rd.rank.div_ceil(128).max(1);
                let attend_p = if rd.rank <= 2048 {
                    &p.kv_codec_attend_2k
                } else {
                    &p.kv_codec_attend_4k
                };
                dispatch(encoder, attend_p, &attend, (KVC_SPLITS, total_rows / 8), warps * 32);
                barrier(encoder);
            }
            let finish = KvCodecFinish {
                q: l.q,
                rel: l.rel,
                sinks_act: l.sinks,
                gate: l.raw[2],
                profiles: at.profiles,
                cache_k,
                cache_v,
                wv_off: rd.wv_off,
                mu_v_off: rd.mu_v_off,
                first_tok: first_tok as u32,
                position,
                sinks: kc.sinks as u32,
                recent: kc.recent as u32,
                rank: rd.rank as u32,
                scores: kcs.scores_off,
                sums: kcs.sums_off,
                out: l.attended,
            };
            dispatch(encoder, &p.kv_codec_finish, &finish, (KV_HEADS, chunk), HEAD_DIM);
            barrier(encoder);
        }
    }

    fn encode_kv_codec_pack(&self, encoder: &Encoder, session: &GpuSession, tokens: usize) {
        let (Some(kc), Some(kcs)) = (&self.kv_codec, &session.kv_codec) else {
            return;
        };
        let end_pos = session.position + tokens;
        if end_pos <= kc.sinks {
            return;
        }
        let start_pos = session.position.max(kc.sinks);
        let count = end_pos - start_pos;
        // All hot full-run buffers fit inside bank 0 (~41 MB total with sliding rings).
        // SAFETY: `session.cache[0]` outlives the command buffer wait in `run`.
        unsafe { encoder.setBuffer_offset_atIndex(Some(&session.cache[0]), 0, 12) };
        for (g, gc) in kc.groups.iter().enumerate() {
            let mut cache_k = [0u32; 3];
            let mut cache_v = [0u32; 3];
            for (m, &run) in gc.runs.iter().enumerate() {
                let (bank, start, cap) = session.cache_at[run];
                debug_assert_eq!(bank, 0, "KV codec hot buffers must reside in cache bank 0");
                cache_k[m] = start;
                cache_v[m] = start + cap * KV_DIM as u32;
            }
            // SAFETY: `kcs.codes[g]` outlives the command buffer wait in `run`.
            unsafe { encoder.setBuffer_offset_atIndex(Some(&kcs.codes[g]), 0, 18) };
            if kc.version == 2 {
                let (code_v_off, scale_k_off, scale_v_off) = kcs.v2_offs[g];
                let params = KvCodec2Encode {
                    enc_k_off: gc.enc_off,
                    bias_k_off: gc.bias_off,
                    enc_v_off: gc.enc_v_off,
                    bias_v_off: gc.bias_v_off,
                    rank_k: gc.rank_k as u32,
                    rank_v: gc.rank_v as u32,
                    n_runs: gc.runs.len() as u32,
                    start_pos: start_pos as u32,
                    sinks: kc.sinks as u32,
                    pos_stride: session.context as u32,
                    cache_k,
                    cache_v,
                    code_v_off,
                    scale_k_off,
                    scale_v_off,
                };
                dispatch(
                    encoder,
                    &self.pipelines.kv_codec2_encode,
                    &params,
                    (KV_HEADS, count),
                    THREADS,
                );
            } else {
                let params = KvCodecEncode {
                    enc_off: gc.enc_off,
                    bias_off: gc.bias_off,
                    rank: gc.rank as u32,
                    n_runs: gc.runs.len() as u32,
                    cache_k,
                    cache_v,
                    start_pos: start_pos as u32,
                    sinks: kc.sinks as u32,
                    count: count as u32,
                };
                dispatch(
                    encoder,
                    &self.pipelines.kv_codec_encode,
                    &params,
                    (gc.rank / 8, count.div_ceil(8)),
                    128,
                );
            }
        }
        barrier(encoder);
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_mul(
        &self,
        encoder: &Encoder,
        session: &GpuSession,
        m: &Matrix,
        table: Table,
        x: u32,
        tokens: usize,
        scales: u32,
        out: u32,
        shares: usize,
    ) -> Result<()> {
        let (x, scales, out) = (x as usize * 2, scales as usize * 4, out as usize * 4);
        // SAFETY: the layout reserves room for every matrix's input and output.
        unsafe {
            self.multiplier.encode(
                encoder,
                m,
                table,
                (&session.rotated, x),
                m.cols(),
                tokens,
                (&self.floats, scales),
                (&session.activations, out),
                shares,
            )
        }
    }

    /// Multiply the chosen experts' gate/up (part 0) or down (part 1) matrices.
    #[allow(clippy::too_many_arguments)]
    fn encode_experts(
        &self,
        encoder: &Encoder,
        session: &GpuSession,
        at: &LayerAt,
        table: u32,
        route: usize,
        tokens: usize,
        part: usize,
    ) {
        let l = &self.layout;
        let (payload, scales) = at.experts[part];
        let params = ExpertMul {
            part: part as u32,
            chunks: if part == 0 { 4 } else { 2 },
            table,
            scales,
            x: [l.rotated_mlp, l.rotated_down][part],
            x_stride: [HIDDEN, INTERMEDIATE][part] as u32,
            out: [l.gate_up, l.down][part],
        };
        // SAFETY: the buffers outlive the command buffer.
        unsafe {
            encoder.setBuffer_offset_atIndex(Some(self.multiplier.weights()), payload, 0);
            encoder.setBuffer_offset_atIndex(Some(&self.multiplier.tables[Table::Expert as usize]), 0, 4);
        }
        for (rate, pipelines) in self.pipelines.expert_mul.iter().enumerate() {
            for (n, pipeline) in pipelines.iter().enumerate() {
                if WIDTHS[n] >= 2 * tokens && WIDTHS[n] > 1 {
                    // A token never picks the same expert twice, and a kernel is at least half used.
                    continue;
                }
                set(encoder, pipeline, &params);
                let kind = (part * 5 + rate) * WIDTHS.len() + n;
                // SAFETY: `group_picks` writes these counts, at most 128 tasks of 72 groups each.
                unsafe {
                    encoder.dispatchThreadgroupsWithIndirectBuffer_indirectBufferOffset_threadsPerThreadgroup(
                        &session.route,
                        route + kind * 3 * 4,
                        size(LANES, 1),
                    );
                }
            }
        }
    }

    /// Final states for `count` tokens of the batch, starting at `first`.
    fn encode_final(&self, encoder: &Encoder, states: &[u32], first: usize, count: usize, out: u32, rotated: u32) {
        let mut mix = Mix {
            count: states.len() as u32,
            query: self.final_input,
            norm: self.final_norm,
            rotation: self.head_rotation,
            out,
            rotated,
            ..Mix::default()
        };
        for (to, state) in mix.states.iter_mut().zip(states) {
            *to = state + (first * HIDDEN) as u32;
        }
        self.encode_mix(encoder, &mix, count);
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_majorana_mm_dense(
        &self,
        encoder: &Encoder,
        w: &MajoranaWeightAt,
        hash_bits: Option<usize>,
        xr: u32,
        z: u32,
        out: u32,
        count: usize,
    ) {
        let maj = self.majorana.as_ref().expect("Majorana GPU state");
        let pipelines = match hash_bits {
            Some(bits) => &self.pipelines.majorana_hash_mm[bits - 1],
            None => &self.pipelines.majorana_mm,
        };
        let mb = (w.m / 16) as usize;
        let full16 = count / 16;
        let mut first = 0usize;
        if full16 > 0 {
            let mm = MajoranaMm {
                w: *w,
                lut: maj.lut,
                xr,
                z,
                out,
                first: 0,
                count: (full16 * 16) as u32,
                is_moe: 0,
            };
            // SAFETY: threadgroup buffer for 8-tile sx at W=16 (8 * 4 * 16 * 16 = 8192 B), reused as partial (4096 B).
            unsafe { encoder.setThreadgroupMemoryLength_atIndex(8 * 16 * 16 * 4, 0) };
            dispatch(encoder, &pipelines[0], &mm, (full16 * mb, 1), MAJORANA_MM_THREADS);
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
            let mm = MajoranaMm {
                w: *w,
                lut: maj.lut,
                xr,
                z,
                out,
                first: first as u32,
                count: rem as u32,
                is_moe: 0,
            };
            let smem = if w_idx == 0 { 8 } else { 4 } * 16 * WIDTHS[w_idx] * 4;
            // SAFETY: threadgroup buffer for sx (8-tile at W=16 = 8192 B) and partial (4 * 16 * WIDTH * 4 B).
            unsafe { encoder.setThreadgroupMemoryLength_atIndex(smem, 0) };
            dispatch(encoder, &pipelines[w_idx], &mm, (mb, 1), MAJORANA_MM_THREADS);
        }
    }

    fn encode_majorana_dense(
        &self,
        encoder: &Encoder,
        w: &MajoranaWeightAt,
        hash_bits: Option<usize>,
        x: u32,
        out: u32,
        count: usize,
    ) {
        let (l, p) = (&self.layout, &self.pipelines);
        let blk_in = if w.rot_in > 1 { w.rot_in } else { w.n.min(128) };
        let rot_in = MajoranaRotIn {
            w: *w,
            x,
            xr: l.majorana_xr,
            is_moe: 0,
            x_per_token: 0,
            blk: blk_in,
            unused: 0,
        };
        // SAFETY: threadgroup memory for one FWHT block.
        unsafe { encoder.setThreadgroupMemoryLength_atIndex((blk_in as usize * 4).max(16), 0) };
        dispatch(
            encoder,
            &p.majorana_rotate_in,
            &rot_in,
            ((w.n / blk_in) as usize, count),
            THREADS,
        );
        barrier(encoder);

        self.encode_majorana_mm_dense(encoder, w, hash_bits, l.majorana_xr, l.majorana_z, out, count);
        barrier(encoder);

        if w.rot_out > 1 {
            let blk_out = w.rot_out;
            let rot_out = MajoranaRotOut {
                w: *w,
                z: l.majorana_z,
                out,
                is_moe: 0,
                blk: blk_out,
            };
            // SAFETY: threadgroup memory for one FWHT block.
            unsafe { encoder.setThreadgroupMemoryLength_atIndex(blk_out as usize * 4, 0) };
            dispatch(
                encoder,
                &p.majorana_rotate_out,
                &rot_out,
                ((w.m / blk_out) as usize, count),
                THREADS,
            );
            barrier(encoder);
        }
    }

    /// Runs q, rel, out_gate, k, v concurrently across non-overlapping scratch slices (3 barriers instead of 15).
    fn encode_majorana_attn5(&self, encoder: &Encoder, ml: &MajoranaLayerAt, inputs: usize, tokens: usize, sink: u32) {
        let (l, p) = (&self.layout, &self.pipelines);
        let in_idx = [0, 0, 0, 1, 2];
        let xr: [u32; 5] = std::array::from_fn(|n| l.majorana_xr + (n * tokens * HIDDEN) as u32);
        let mut z_off = l.majorana_z;
        let mut z = [0u32; 5];
        for n in 0..5 {
            z[n] = z_off;
            z_off += (tokens * ml.attn[n].m as usize) as u32;
        }

        for n in 0..5 {
            let w = &ml.attn[n];
            let blk_in = if w.rot_in > 1 { w.rot_in } else { w.n.min(128) };
            let rot_in = MajoranaRotIn {
                w: *w,
                x: l.inputs[in_idx[n] % inputs],
                xr: xr[n],
                is_moe: 0,
                x_per_token: 0,
                blk: blk_in,
                unused: 0,
            };
            // SAFETY: threadgroup memory for one FWHT block.
            unsafe { encoder.setThreadgroupMemoryLength_atIndex((blk_in as usize * 4).max(16), 0) };
            dispatch(
                encoder,
                &p.majorana_rotate_in,
                &rot_in,
                ((w.n / blk_in) as usize, tokens),
                THREADS,
            );
        }
        barrier(encoder);

        for n in 0..5 {
            self.encode_majorana_mm_dense(
                encoder,
                &ml.attn[n],
                ml.attn_hash_bits[n],
                xr[n],
                z[n],
                l.raw[n],
                tokens,
            );
        }
        let (sink_pipe, sink_y) = if tokens >= 16 {
            (&p.dense_mul_f32[1], tokens.div_ceil(8))
        } else {
            (&p.dense_mul_f32[0], tokens)
        };
        dispatch(
            encoder,
            sink_pipe,
            &DenseMul {
                matrix: sink,
                x: l.inputs[0],
                cols: HIDDEN as u32,
                rows: HEADS as u32,
                out: l.sinks,
                tokens: tokens as u32,
            },
            (HEADS, sink_y),
            LANES,
        );
        barrier(encoder);

        let mut any_rot_out = false;
        for n in 0..5 {
            let w = &ml.attn[n];
            if w.rot_out > 1 {
                any_rot_out = true;
                let blk_out = w.rot_out;
                let rot_out = MajoranaRotOut {
                    w: *w,
                    z: z[n],
                    out: l.raw[n],
                    is_moe: 0,
                    blk: blk_out,
                };
                // SAFETY: threadgroup memory for one FWHT block.
                unsafe { encoder.setThreadgroupMemoryLength_atIndex(blk_out as usize * 4, 0) };
                dispatch(
                    encoder,
                    &p.majorana_rotate_out,
                    &rot_out,
                    ((w.m / blk_out) as usize, tokens),
                    THREADS,
                );
            }
        }
        if any_rot_out {
            barrier(encoder);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_majorana_moe_pair(
        &self,
        encoder: &Encoder,
        session: &GpuSession,
        gu: &MajoranaWeightAt,
        dn: &MajoranaWeightAt,
        x: u32,
        out: u32,
        route: usize,
        tokens: usize,
    ) {
        let maj = self.majorana.as_ref().expect("Majorana GPU state");
        let (l, p) = (&self.layout, &self.pipelines);
        let n_slots = tokens * TOP_K;

        // 1. gate_up input rotation + matmul (writes pre-FWHT z).
        let blk_in = if gu.rot_in > 1 { gu.rot_in } else { gu.n.min(128) };
        let rot_in = MajoranaRotIn {
            w: *gu,
            x,
            xr: l.majorana_xr,
            is_moe: 1,
            x_per_token: 1,
            blk: blk_in,
            unused: 0,
        };
        // SAFETY: threadgroup memory for one FWHT block.
        unsafe { encoder.setThreadgroupMemoryLength_atIndex((blk_in as usize * 4).max(16), 0) };
        dispatch(
            encoder,
            &p.majorana_rotate_in,
            &rot_in,
            ((gu.n / blk_in) as usize, n_slots * gu.n_part as usize),
            THREADS,
        );
        barrier(encoder);

        let dispatch_moe = |w: &MajoranaWeightAt, bucket_base: usize, part: u32| {
            let buckets: [(usize, &[Pipeline; WIDTHS.len()]); 3] = [
                (bucket_base, &p.majorana_vhash_moe),
                (bucket_base + 1, &p.majorana_hash2_moe),
                (bucket_base + 2, &p.majorana_mm),
            ];
            for (bk, pipelines) in buckets {
                let mm = MajoranaMm {
                    w: *w,
                    lut: maj.lut,
                    xr: l.majorana_xr,
                    z: l.majorana_z,
                    out: 0,
                    first: bk as u32,
                    count: part,
                    is_moe: 1,
                };
                for (n, pipeline) in pipelines.iter().enumerate() {
                    if WIDTHS[n] >= 2 * tokens && WIDTHS[n] > 1 {
                        continue;
                    }
                    set(encoder, pipeline, &mm);
                    let smem = if n == 0 { 8 } else { 4 } * 16 * WIDTHS[n] * 4;
                    // SAFETY: threadgroup buffer for sx (8-tile at W=16 = 8192 B) and partial (4 * 16 * WIDTH * 4 B),
                    // and `majorana_group_picks` writes `groups[bk][n]`, at most 128 tasks of 72/144 blocks each.
                    unsafe {
                        encoder.setThreadgroupMemoryLength_atIndex(smem, 0);
                        encoder.dispatchThreadgroupsWithIndirectBuffer_indirectBufferOffset_threadsPerThreadgroup(
                            &session.route,
                            route + (bk * WIDTHS.len() + n) * 3 * 4,
                            size(MAJORANA_MM_THREADS, 1),
                        );
                    }
                }
            }
        };
        dispatch_moe(gu, 0, 0);
        dispatch_moe(gu, 3, 1);
        barrier(encoder);

        // 2. Fused gate_up output FWHT + activation + down input FWHT (z -> xr).
        let mid = MajoranaMoeMid {
            gu: *gu,
            dn: *dn,
            z_gu: l.majorana_z,
            xr_dn: l.majorana_xr,
        };
        // SAFETY: threadgroup memory for gate and up INNER vectors (2 * 1152 * 4 = 9216 bytes).
        unsafe { encoder.setThreadgroupMemoryLength_atIndex(2 * INTERMEDIATE * 4, 0) };
        dispatch(encoder, &p.majorana_moe_mid, &mid, (n_slots, 1), THREADS);
        barrier(encoder);

        // 3. down matmul (xr -> z) + output rotation (z -> out).
        dispatch_moe(dn, 6, 0);
        barrier(encoder);

        let blk_out = if dn.rot_out > 1 { dn.rot_out } else { dn.m.min(128) };
        let rot_out = MajoranaRotOut {
            w: *dn,
            z: l.majorana_z,
            out,
            is_moe: 1,
            blk: blk_out,
        };
        // SAFETY: threadgroup memory for one FWHT block.
        unsafe { encoder.setThreadgroupMemoryLength_atIndex((blk_out as usize * 4).max(16), 0) };
        dispatch(
            encoder,
            &p.majorana_rotate_out,
            &rot_out,
            ((dn.m / blk_out) as usize, n_slots * dn.n_part as usize),
            THREADS,
        );
        barrier(encoder);
    }

    /// Output logits for `count` tokens of the batch, starting at `first`.
    fn encode_head(
        &self,
        encoder: &Encoder,
        session: &GpuSession,
        states: &[u32],
        first: usize,
        count: usize,
    ) -> Result<()> {
        let l = &self.layout;
        self.encode_final(encoder, states, first, count, l.last, l.rotated_mlp);
        barrier(encoder);
        if let Some(maj) = &self.majorana {
            if maj.head_tiers.iter().all(|t| t.rot_out <= 1) {
                // All 3 tiers share `l.last` and skip output FWHT: run all 3 rot_in concurrently, then all 3 mm + dense.
                for (t, tier) in maj.head_tiers.iter().enumerate() {
                    let blk_in = if tier.rot_in > 1 { tier.rot_in } else { tier.n.min(128) };
                    let rot_in = MajoranaRotIn {
                        w: *tier,
                        x: l.last,
                        xr: l.majorana_xr + (t * count * HIDDEN) as u32,
                        is_moe: 0,
                        x_per_token: 0,
                        blk: blk_in,
                        unused: 0,
                    };
                    // SAFETY: threadgroup memory for one FWHT block.
                    unsafe { encoder.setThreadgroupMemoryLength_atIndex((blk_in as usize * 4).max(16), 0) };
                    dispatch(
                        encoder,
                        &self.pipelines.majorana_rotate_in,
                        &rot_in,
                        ((tier.n / blk_in) as usize, count),
                        THREADS,
                    );
                }
                barrier(encoder);
                for (t, (tier, &rows)) in maj.head_tiers.iter().zip(&l.rows[..3]).enumerate() {
                    self.encode_majorana_mm_dense(
                        encoder,
                        tier,
                        maj.head_hash_bits[t],
                        l.majorana_xr + (t * count * HIDDEN) as u32,
                        l.majorana_z,
                        rows,
                        count,
                    );
                }
            } else {
                for (t, (tier, &rows)) in maj.head_tiers.iter().zip(&l.rows[..3]).enumerate() {
                    self.encode_majorana_dense(encoder, tier, maj.head_hash_bits[t], l.last, rows, count);
                }
            }
        } else {
            for ((m, &scales), &rows) in self
                .neutrino_model()
                .head
                .tiers
                .iter()
                .zip(&self.head_scales)
                .zip(&l.rows[..3])
            {
                self.encode_mul(encoder, session, m, Table::Vocab, l.rotated_mlp, count, scales, rows, 1)?;
            }
        }
        if self.head_dense_rows > 0 {
            let (hd_pipe, hd_y) = if count >= 16 {
                (&self.pipelines.dense_mul_f32[1], count.div_ceil(8))
            } else {
                (&self.pipelines.dense_mul_f32[0], count)
            };
            dispatch(
                encoder,
                hd_pipe,
                &DenseMul {
                    matrix: self.head_dense,
                    x: l.last,
                    cols: HIDDEN as u32,
                    rows: self.head_dense_rows as u32,
                    out: l.rows[3],
                    tokens: count as u32,
                },
                (self.head_dense_rows, hd_y),
                LANES,
            );
        }
        barrier(encoder);
        // SAFETY: `self.row_of_token` outlives the command buffer, and `encode_layers` is done with buffer 6.
        unsafe { encoder.setBuffer_offset_atIndex(Some(&self.row_of_token), 0, 6) };
        let tokens = self.model.row_of_token().len();
        let finish = FinishLogits {
            rows: l.rows,
            starts: self.head_starts,
            tokens: tokens as u32,
            out: l.logits,
        };
        dispatch(
            encoder,
            &self.pipelines.finish_logits,
            &finish,
            (tokens.div_ceil(THREADS), count),
            THREADS,
        );
        barrier(encoder);
        Ok(())
    }

    /// Read back activations. The GPU must be idle.
    fn read(&self, session: &GpuSession, at: u32, len: usize) -> Vec<f32> {
        assert!(at as usize + len <= self.layout.floats);
        // SAFETY: in bounds, and nothing is writing.
        unsafe {
            std::slice::from_raw_parts(
                session.activations.contents().cast::<f32>().add(at as usize).as_ptr(),
                len,
            )
        }
        .to_vec()
    }

    /// Logits from output number `i` of the last batch.
    fn logits(&self, session: &GpuSession, i: usize) -> Vec<f32> {
        let len = self.model.row_of_token().len();
        self.read(session, self.layout.logits + (i * len) as u32, len)
    }

    /// The experts the first token of the last batch picked in a layer run. The GPU must be idle.
    fn picks(&self, session: &GpuSession, run: usize) -> Vec<usize> {
        assert!(run < RUNS);
        // SAFETY: in bounds, and nothing is writing.
        let picks = unsafe {
            let start = session
                .route
                .contents()
                .cast::<u32>()
                .add(run * ROUTE_LEN / 4 + ROUTE_EXPERTS);
            std::slice::from_raw_parts(start.as_ptr(), TOP_K)
        };
        picks.iter().map(|&e| e as usize).collect()
    }

    /// Run tokens on both the GPU and CPU, and compare every layer run of every token.
    pub fn compare_with_cpu(&self, tokens: &[u32]) -> Result<Vec<Comparison>> {
        let mut session = self.session(tokens.len())?;
        let step = |token: u32| -> Result<OneToken> {
            let logits = self.forward(&mut session, &[token], true)?.context("no logits")?;
            Ok(OneToken {
                picks: (0..RUNS).map(|run| self.picks(&session, run)).collect(),
                hidden: self
                    .layout
                    .hidden
                    .iter()
                    .map(|&at| self.read(&session, at, HIDDEN))
                    .collect(),
                logits,
            })
        };
        match self.model {
            Source::Neutrino(model) => compare_with_cpu(model, tokens, step),
            Source::Majorana(model) => compare_with_cpu_majorana(model, tokens, step),
        }
    }
}

struct CacheBanks {
    banks: Vec<usize>,
    places: Vec<(usize, u32)>,
}

/// Pack per-run KV cache lengths (in f16 values) into one or more buffers, never exceeding `max_halves` or `u32::MAX`.
fn plan_cache_banks(run_lens: &[usize], max_halves: usize) -> Result<CacheBanks> {
    let cap = max_halves.min(u32::MAX as usize);
    ensure!(cap > 0, "GPU buffer limit is zero");
    let mut banks = Vec::new();
    let mut places = Vec::with_capacity(run_lens.len());
    let mut used = 0usize;
    for &len in run_lens {
        ensure!(
            len <= cap,
            "a single layer's KV cache ({} MiB) exceeds the GPU's single-buffer limit ({} MiB); try a smaller --context or --kv-bits 8",
            len.saturating_mul(2).div_ceil(1 << 20),
            cap.saturating_mul(2) / (1 << 20)
        );
        if used > 0 && used.checked_add(len).is_none_or(|sum| sum > cap) {
            banks.push(used);
            used = 0;
        }
        places.push((banks.len(), u32::try_from(used).expect("offset fits in u32")));
        used += len;
    }
    banks.push(used.max(1));
    Ok(CacheBanks { banks, places })
}

#[cfg(test)]
mod cache_bank_tests {
    use super::*;

    fn run_lens(context: usize, kv_format: KvFormat) -> Vec<usize> {
        run_order()
            .into_iter()
            .map(|i| {
                let capacity = if is_full(i) {
                    context.next_multiple_of(CHUNK_KEYS)
                } else {
                    context.min(SLIDING_RING)
                };
                capacity * kv_format.of_layer(i).entry_len() / 2
            })
            .collect()
    }

    #[test]
    fn splits_metal_cache_banks_at_exact_boundaries_and_256k() {
        // Exact boundary fit stays in one bank; +1 spills cleanly to the next bank.
        let plan = plan_cache_banks(&[60, 40, 1], 100).unwrap();
        assert_eq!(plan.banks, [100, 1]);
        assert_eq!(plan.places, [(0, 0), (0, 60), (1, 0)]);

        // Impossible single run is rejected explicitly.
        assert!(plan_cache_banks(&[10, 101, 10], 100).is_err());

        // Real 256K and 256K+2K layouts pack cleanly under 4 GiB and 1 GiB buffer caps with exact total bytes.
        for (context, kv_format) in [
            (262_144, KvFormat::Bits8),
            (264_192, KvFormat::Bits8),
            (262_144, KvFormat::Bits16),
        ] {
            let lens = run_lens(context, kv_format);
            let want_total: usize = lens.iter().sum();
            for cap_bytes in [4usize << 30, 1usize << 30] {
                if lens.iter().any(|&l| l * 2 > cap_bytes) {
                    assert!(plan_cache_banks(&lens, cap_bytes / 2).is_err());
                    continue;
                }
                let plan = plan_cache_banks(&lens, cap_bytes / 2).unwrap();
                assert!(
                    plan.banks.len() >= 2,
                    "expected multi-bank split for ctx={context} {kv_format:?}"
                );
                assert_eq!(plan.banks.iter().sum::<usize>(), want_total);
                for (run, &(bank, off)) in plan.places.iter().enumerate() {
                    let end = off as usize + lens[run];
                    assert!(end <= plan.banks[bank] && end <= u32::MAX as usize);
                }
            }
        }
    }
}

#[cfg(test)]
#[path = "gpu_tests.rs"]
mod tests;

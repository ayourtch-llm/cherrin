//! The looped transformer.
//!
//! Follows `inkling2_loop` in Hugging Face transformers. Layers 6..18 run three times;
//! each run has its own cached state.

mod cpu_draft;
#[cfg(target_os = "linux")]
pub mod cuda;
#[cfg(any(target_os = "macos", target_os = "linux"))]
mod gpu_common;
pub mod majorana;
#[cfg(target_os = "macos")]
pub mod metal;
#[cfg(any(target_os = "macos", target_os = "linux"))]
pub mod pieces;

/// The GPU version for this system.
#[cfg(target_os = "linux")]
pub use cuda as gpu;
#[cfg(target_os = "macos")]
pub use metal as gpu;

use std::{
    collections::{BTreeMap, VecDeque},
    path::Path,
};

use anyhow::{Context, Result, ensure};
use half::f16;

use crate::{
    container::Container,
    expert::{self, Expert, HIDDEN, INTERMEDIATE},
    gguf::{self, Gguf},
    grouped::Format,
    matrix::{Input, Matrix, dot, mul_all},
    pool,
    rotation::Rotation,
    trellis::Codebook,
    vocab::{Embedding, Head},
};

/// Which model family a weight file holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelKind {
    Neutrino,
    Majorana,
}

/// An opened weight file: either Fermion's Neutrino-2 container or a Majorana-1 GGUF.
pub enum Weights {
    Neutrino(Container),
    Majorana(Gguf),
}

impl Weights {
    pub fn open(path: &Path) -> Result<Self> {
        if gguf::is_gguf(path)? {
            Ok(Self::Majorana(Gguf::open(path)?))
        } else {
            Ok(Self::Neutrino(Container::open(path)?))
        }
    }

    pub fn kind(&self) -> ModelKind {
        match self {
            Self::Neutrino(_) => ModelKind::Neutrino,
            Self::Majorana(_) => ModelKind::Majorana,
        }
    }
}

pub(crate) const LAYERS: usize = 24;
pub(crate) const LOOP: std::ops::Range<usize> = 6..18;
pub(crate) const PASSES: usize = 3;
/// Every this many layers, the hidden state is saved and restarted.
pub(crate) const BLOCK: usize = 6;
pub(crate) const HEADS: usize = 24;
pub(crate) const KV_HEADS: usize = 8;
pub(crate) const HEAD_DIM: usize = 128;
pub(crate) const Q_DIM: usize = HEADS * HEAD_DIM;
pub(crate) const KV_DIM: usize = KV_HEADS * HEAD_DIM;
pub(crate) const REL_DIM: usize = 16;
/// Reach of the relative position bias, and the window of sliding layers.
pub(crate) const EXTENT: usize = 1024;
pub(crate) const KERNEL: usize = 4;
pub(crate) const GATE_RANK: usize = 64;
pub(crate) const TOP_K: usize = 8;
pub(crate) const ROUTE_SCALE: f32 = 8.0;
pub(crate) const QK_CLIP: f32 = 22.627_417;
pub(crate) const REL_CLIP: f32 = 8.0;
pub(crate) const GATE_SOFTCAP: f32 = 4.0;
pub(crate) const UP_SOFTCAP: f32 = 25.0;
pub(crate) const LOGIT_SOFTCAP: f32 = 30.0;
pub(crate) const LOG_SCALE_FLOOR: f32 = 8192.0;
pub(crate) const LOG_SCALE_ALPHA: f32 = 0.1;
const EPS: f32 = 1e-6;
/// Tokens of the latest batch that can be undone: as many as are guessed at once.
pub(crate) const MOST_UNDONE: usize = crate::guess::MOST;
/// Maximum batch width for GPU/codec compatibility checks.
pub(crate) const MAX_BATCH_COMPAT: usize = 128;

pub(crate) fn is_full(layer: usize) -> bool {
    layer % BLOCK == BLOCK - 1
}

pub(crate) fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

pub(crate) fn softcap(x: f32, cap: f32) -> f32 {
    (x / cap).tanh() * cap
}

pub(crate) fn add(a: &[f32], b: &[f32]) -> Vec<f32> {
    a.iter().zip(b).map(|(a, b)| a + b).collect()
}

/// `m * x` for a small dense row-major matrix.
pub(crate) fn dense(m: &[f32], x: &[f32]) -> Vec<f32> {
    m.chunks_exact(x.len()).map(|row| dot(row, x)).collect()
}

/// [`dense`], with the rows split over the pool in chunks. Each row's sum is unchanged, so the
/// bits match `dense`. Worth it for the serial parts of reading a single token; inside a parallel
/// step it falls back to running serially.
pub(crate) fn dense_par(m: &[f32], x: &[f32], chunk: usize) -> Vec<f32> {
    let mut out = vec![0.0; m.len() / x.len()];
    pool::for_each_chunk_mut(&mut out, chunk, |start, out| {
        let rows = m[start * x.len()..].chunks_exact(x.len());
        out.iter_mut().zip(rows).for_each(|(o, row)| *o = dot(row, x));
    });
    out
}

pub(crate) fn softmax(x: &mut [f32]) {
    let max = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    x.iter_mut().for_each(|x| *x = (*x - max).exp());
    let sum: f32 = x.iter().sum();
    x.iter_mut().for_each(|x| *x /= sum);
}

pub(crate) fn rms_norm(x: &[f32]) -> Vec<f32> {
    let scale = (dot(x, x) / x.len() as f32 + EPS).sqrt().recip();
    x.iter().map(|x| x * scale).collect()
}

pub(crate) fn weighted_norm(x: &[f32], weight: &[f32]) -> Vec<f32> {
    let mut out = rms_norm(x);
    out.iter_mut().zip(weight).for_each(|(x, w)| *x *= w);
    out
}

/// Shrink a vector to at most `limit` in length.
pub(crate) fn clip(x: &mut [f32], limit: f32) {
    let scale = limit / (dot(x, x).sqrt() + 1e-6);
    if scale < 1.0 {
        x.iter_mut().for_each(|x| *x *= scale);
    }
}

/// Mix normalized states, weighted by their similarity to a learned query.
pub(crate) fn attend_states(states: &[Vec<f32>], query: &[f32]) -> Vec<f32> {
    let states: Vec<Vec<f32>> = states.iter().map(|s| rms_norm(s)).collect();
    let mut weights: Vec<f32> = states.iter().map(|s| dot(s, query) / (HIDDEN as f32).sqrt()).collect();
    softmax(&mut weights);
    let mut out = vec![0.0; HIDDEN];
    for (s, w) in states.iter().zip(weights) {
        out.iter_mut().zip(s).for_each(|(o, s)| *o += w * s);
    }
    out
}

/// The last inputs of a short causal convolution, oldest first. It needs three of them, and keeps as many more as
/// tokens can be undone.
#[derive(Clone)]
pub(crate) struct ConvState(VecDeque<Vec<f32>>);

impl ConvState {
    pub(crate) fn new(channels: usize) -> Self {
        Self(VecDeque::from(vec![vec![0.0; channels]; KERNEL - 1]))
    }

    pub(crate) fn push(&mut self, x: &[f32]) {
        // The oldest input's memory is used again once there are enough.
        let full = self.0.len() == KERNEL - 1 + MOST_UNDONE;
        let mut slot = if full {
            self.0.pop_front().unwrap_or_default()
        } else {
            Vec::new()
        };
        slot.clear();
        slot.extend_from_slice(x);
        self.0.push_back(slot);
    }

    /// Forget the last inputs.
    pub(crate) fn undo(&mut self, count: usize) {
        assert!(
            count + KERNEL - 1 <= self.0.len(),
            "only the last {MOST_UNDONE} tokens can be undone"
        );
        self.0.truncate(self.0.len() - count);
    }

    /// The input from `back` tokens ago, of which 1 is the latest.
    fn past(&self, back: usize) -> &[f32] {
        &self.0[self.0.len() - back]
    }

    /// Fixed per-channel taps; `weight` is `[channels, KERNEL]`, oldest input first.
    pub(crate) fn fixed(&mut self, x: &[f32], weight: &[f32]) -> Vec<f32> {
        let norm = ((KERNEL + 1) as f32).sqrt().recip();
        let taps = weight.chunks_exact(KERNEL).enumerate();
        let (a, b, c) = (self.past(3), self.past(2), self.past(1));
        let out = taps
            .map(|(i, w)| (a[i] * w[0] + b[i] * w[1] + c[i] * w[2] + x[i] * w[3] + x[i]) * norm)
            .collect();
        self.push(x);
        out
    }

    /// Fixed taps `[KERNEL, channels]`, newest input first, plus per-head taps `[KV_HEADS, KERNEL]`.
    pub(crate) fn dynamic(&mut self, x: &[f32], fixed: &[f32], per_head: &[f32]) -> Vec<f32> {
        let norm = ((2 * KERNEL + 1) as f32).sqrt().recip();
        let out = (0..x.len())
            .map(|c| {
                let head = &per_head[c / HEAD_DIM * KERNEL..][..KERNEL];
                let input = |t: usize| if t == 0 { x[c] } else { self.past(t)[c] };
                let sum: f32 = (0..KERNEL).map(|t| input(t) * (fixed[t * x.len() + c] + head[t])).sum();
                (sum + x[c]) * norm
            })
            .collect();
        self.push(x);
        out
    }
}

enum Conv {
    Fixed(Vec<f32>),
    Dynamic { fixed: Vec<f32>, project: Vec<f32> },
}

impl Conv {
    fn load(c: &Container, prefix: &str, full: bool) -> Result<Self> {
        Ok(if full {
            Self::Dynamic {
                fixed: c.floats(&format!("{prefix}.sconv.static_weight"))?,
                project: c.floats(&format!("{prefix}.sconv.weight_proj.weight"))?,
            }
        } else {
            Self::Fixed(c.floats(&format!("{prefix}.sconv.conv1d.weight"))?)
        })
    }

    fn apply(&self, state: &mut ConvState, x: &[f32], input: &[f32]) -> Vec<f32> {
        match self {
            Self::Fixed(weight) => state.fixed(x, weight),
            Self::Dynamic { fixed, project } => state.dynamic(x, fixed, &dense(project, input)),
        }
    }
}

/// Low-rank correction in the unrotated basis: `a * (b * x)`.
///
/// `rank` is always a multiple of 4 (padded with zeros if needed) so GPU kernels can read 4 lanes at a time.
/// Multiple LoRA cartridges compose additively by concatenating columns of `a` and rows of `b`.
struct LowRank {
    a: Vec<f32>,
    b: Vec<f32>,
    rank: usize,
}

impl LowRank {
    fn from_scaled(a: &[f32], b: &[f32], rows: usize, cols: usize, rank: usize, scale: f32) -> Result<Self> {
        ensure!(rank > 0, "low-rank correction has zero rank");
        ensure!(
            a.len() == rows * rank && b.len() == rank * cols,
            "low-rank shape mismatch: expected ({rows}x{rank}, {rank}x{cols}), got ({}, {})",
            a.len(),
            b.len()
        );
        let padded = rank.next_multiple_of(4);
        let mut out_a = vec![0.0; rows * padded];
        for r in 0..rows {
            let src = &a[r * rank..(r + 1) * rank];
            let dst = &mut out_a[r * padded..r * padded + rank];
            for (d, &s) in dst.iter_mut().zip(src) {
                // Match GPU f16 storage so CPU, Metal, and CUDA evaluate identical weights.
                *d = f16::from_f32(s * scale).to_f32();
            }
        }
        let mut out_b = Vec::with_capacity(padded * cols);
        out_b.extend(b.iter().map(|&v| f16::from_f32(v).to_f32()));
        out_b.resize(padded * cols, 0.0);
        Ok(Self {
            a: out_a,
            b: out_b,
            rank: padded,
        })
    }

    fn load(c: &Container, prefix: &str, rows: usize, cols: usize) -> Result<Option<Self>> {
        let a_name = format!("{prefix}.eora_A");
        if !c.contains(&a_name) {
            return Ok(None);
        }
        let a = c.floats(&a_name)?;
        let b = c.floats(&format!("{prefix}.eora_B"))?;
        ensure!(
            !a.is_empty() && a.len().is_multiple_of(rows),
            "{a_name}: unexpected size {}",
            a.len()
        );
        let rank = a.len() / rows;
        Ok(Some(Self::from_scaled(&a, &b, rows, cols, rank, 1.0)?))
    }

    fn merge(&mut self, a: &[f32], b: &[f32], rows: usize, cols: usize, add_rank: usize, scale: f32) -> Result<()> {
        let extra = Self::from_scaled(a, b, rows, cols, add_rank, scale)?;
        let old = self.rank;
        let new = old + extra.rank;
        let mut merged_a = Vec::with_capacity(rows * new);
        for r in 0..rows {
            merged_a.extend_from_slice(&self.a[r * old..(r + 1) * old]);
            merged_a.extend_from_slice(&extra.a[r * extra.rank..(r + 1) * extra.rank]);
        }
        self.a = merged_a;
        self.b.extend_from_slice(&extra.b);
        self.rank = new;
        Ok(())
    }

    fn add_to(&self, x: &[f32], out: &mut [f32]) {
        let low = dense_par(&self.b, x, 8);
        let y = dense_par(&self.a, &low, 128);
        out.iter_mut().zip(y).for_each(|(o, y)| *o += y);
    }
}

/// Blends a message from the previous pass into the hidden state.
pub(crate) struct MessageGate {
    pub(crate) down: Vec<f32>,
    pub(crate) forget: Vec<f32>,
    pub(crate) message: Vec<f32>,
}

impl MessageGate {
    fn load(c: &Container, prefix: &str) -> Result<Self> {
        let get = |name: &str| c.floats(&format!("{prefix}.{name}.weight"));
        let gate = Self {
            down: get("down_proj")?,
            forget: get("forget_gate_proj")?,
            message: get("message_gate_proj")?,
        };
        ensure!(
            gate.down.len() == GATE_RANK * 2 * HIDDEN,
            "{prefix}: unexpected gate size"
        );
        Ok(gate)
    }

    pub(crate) fn from_weights(down: Vec<f32>, forget: Vec<f32>, message: Vec<f32>, name: &str) -> Result<Self> {
        ensure!(
            down.len() == GATE_RANK * 2 * HIDDEN,
            "{name}: unexpected down gate size"
        );
        ensure!(
            forget.len() == HIDDEN * GATE_RANK,
            "{name}: unexpected forget gate size"
        );
        ensure!(
            message.len() == HIDDEN * GATE_RANK,
            "{name}: unexpected message gate size"
        );
        Ok(Self { down, forget, message })
    }

    pub(crate) fn apply(&self, hidden: &[f32], message: &[f32]) -> Vec<f32> {
        let input = [rms_norm(hidden), rms_norm(message)].concat();
        let low = dense_par(&self.down, &input, 8);
        // One parallel step for both small products, their tanh and the blend.
        let mut out = vec![0.0; HIDDEN];
        pool::for_each_chunk_mut(&mut out, 96, |start, out| {
            for (j, o) in out.iter_mut().enumerate() {
                let i = start + j;
                let forget = dot(&self.forget[i * GATE_RANK..][..GATE_RANK], &low);
                let gain = dot(&self.message[i * GATE_RANK..][..GATE_RANK], &low);
                *o = (1.0 - forget.tanh()) * hidden[i] + gain.tanh() * message[i];
            }
        });
        out
    }
}

pub(crate) struct Layer<'a> {
    full: bool,
    /// Queries are stretched after this many tokens. Infinite for sliding layers.
    log_scale_floor: f32,
    pub(crate) q: Matrix<'a>,
    pub(crate) k: Matrix<'a>,
    pub(crate) v: Matrix<'a>,
    pub(crate) o: Matrix<'a>,
    pub(crate) out_gate: Matrix<'a>,
    pub(crate) rel: Matrix<'a>,
    q_low_rank: Option<LowRank>,
    o_low_rank: Option<LowRank>,
    attn_rotation: Rotation,
    o_rotation: Rotation,
    q_scale: Vec<f32>,
    rel_scale: Vec<f32>,
    /// `[EXTENT][REL_DIM]`, transposed from the file so each distance is contiguous.
    rel_profiles: Vec<f32>,
    sink: Vec<f32>,
    k_conv: Conv,
    v_conv: Conv,
    attn_conv: Vec<f32>,
    mlp_conv: Vec<f32>,
    /// One shared norm, or separate query, key and value norms.
    input_norms: Vec<Vec<f32>>,
    mlp_norm: Vec<f32>,
    /// Empty for layer 0, otherwise one query, or one each for query, key and value.
    attn_input: Vec<f32>,
    mlp_input: Vec<f32>,
    /// Query, key, value and MLP gates of looped layers.
    gates: Vec<MessageGate>,
    router: Vec<f32>,
    router_bias: Vec<f32>,
    pub(crate) experts: Vec<Expert<'a>>,
    gate_up_rotation: Rotation,
    down_rotation: Rotation,
}

impl<'a> Layer<'a> {
    /// The attention matrices: q, rel, out gate, k, v and o.
    #[cfg(any(target_os = "macos", target_os = "linux"))]
    fn matrices(&self) -> [&Matrix<'a>; 6] {
        [&self.q, &self.rel, &self.out_gate, &self.k, &self.v, &self.o]
    }

    fn load(c: &'a Container, i: usize) -> Result<Self> {
        let full = is_full(i);
        let side = |name: &str| c.floats(&format!("side.layers.{i}.{name}"));
        let attn = |name: &str, rows: usize, cols: usize| -> Result<Matrix<'a>> {
            let bits = *c
                .header
                .attn_bits
                .get(&format!("L{i:02}.{name}"))
                .context("missing attention bit width")?;
            let (_, payload) = c.tensor(&format!("L{i:02}.attn.{name}.pay"))?;
            let scales = c.floats(&format!("L{i:02}.attn.{name}.sc"))?;
            Matrix::grouped(payload, scales, rows, cols, Format::from_bits(bits)?)
        };
        let rotation = |name: &str| Rotation::load(c, &format!("L{i:02}.sg.{name}"), &format!("L{i:02}.Q.{name}"));
        let norms: &[&str] = if full {
            &[
                "q_input_layernorm.weight",
                "k_input_layernorm.weight",
                "v_input_layernorm.weight",
            ]
        } else {
            &["input_layernorm.weight"]
        };
        let profiles = side("self_attn.relative_position_bias.proj")?;
        ensure!(profiles.len() == REL_DIM * EXTENT, "unexpected position bias size");
        let bias = c.floats("router_bias")?;
        let q_dim = HEADS * HEAD_DIM;
        Ok(Self {
            full,
            log_scale_floor: if full { LOG_SCALE_FLOOR } else { f32::INFINITY },
            q: attn("q", q_dim, HIDDEN)?,
            k: attn("k", KV_DIM, HIDDEN)?,
            v: attn("v", KV_DIM, HIDDEN)?,
            o: attn("o", HIDDEN, q_dim)?,
            out_gate: attn("og", q_dim, HIDDEN)?,
            rel: attn("rel", HEADS * REL_DIM, HIDDEN)?,
            q_low_rank: LowRank::load(c, &format!("L{i:02}.attn.q"), Q_DIM, HIDDEN)?,
            o_low_rank: LowRank::load(c, &format!("L{i:02}.attn.o"), HIDDEN, Q_DIM)?,
            attn_rotation: rotation("attn_in")?,
            o_rotation: rotation("o_in")?,
            q_scale: side("self_attn.q_proj.norm.scale")?,
            rel_scale: side("self_attn.relative_position_bias.norm.scale")?,
            rel_profiles: (0..EXTENT * REL_DIM)
                .map(|n| profiles[n % REL_DIM * EXTENT + n / REL_DIM])
                .collect(),
            sink: side("self_attn.sink_proj.weight")?,
            k_conv: Conv::load(c, &format!("side.layers.{i}.self_attn.k_proj"), full)?,
            v_conv: Conv::load(c, &format!("side.layers.{i}.self_attn.v_proj"), full)?,
            attn_conv: side("post_attention_convolution.conv1d.weight")?,
            mlp_conv: side("post_mlp_convolution.conv1d.weight")?,
            input_norms: norms.iter().map(|n| side(n)).collect::<Result<_>>()?,
            mlp_norm: side("post_attention_layernorm.weight")?,
            attn_input: if i == 0 {
                Vec::new()
            } else {
                side("attention_input.query")?
            },
            mlp_input: side("mlp_input.query")?,
            gates: if LOOP.contains(&i) {
                let gate = |n: &&str| MessageGate::load(c, &format!("side.layers.{i}.{n}_message_gate"));
                ["q", "k", "v", "mlp"].iter().map(gate).collect::<Result<_>>()?
            } else {
                Vec::new()
            },
            router: side("mlp.gate.weight")?,
            router_bias: bias
                .chunks_exact(bias.len() / LAYERS)
                .nth(i)
                .context("missing router bias")?
                .to_vec(),
            experts: expert::load(c, i)?,
            gate_up_rotation: rotation("gu")?,
            down_rotation: rotation("dn")?,
        })
    }

    /// Inputs to the query, key and value projections; one entry when all three are the same.
    fn attention_inputs(&self, blocks: &[Vec<f32>], hidden: &[f32], messages: Option<&[Vec<f32>]>) -> Vec<Vec<f32>> {
        let mut inputs: Vec<Vec<f32>> = if self.attn_input.is_empty() {
            vec![hidden.to_vec()]
        } else {
            let states: Vec<Vec<f32>> = blocks.iter().cloned().chain([hidden.to_vec()]).collect();
            self.attn_input
                .chunks_exact(HIDDEN)
                .map(|q| attend_states(&states, q))
                .collect()
        };
        if let Some(messages) = messages {
            let gated = (0..3).map(|i| self.gates[i].apply(&inputs[i % inputs.len()], &messages[i]));
            inputs = gated.collect();
        }
        let norms = self.input_norms.iter().cycle();
        inputs.iter().zip(norms).map(|(x, w)| weighted_norm(x, w)).collect()
    }

    /// `inputs` is `[token][query, key, value]`, or one entry per token when all three are the same.
    fn attention(
        &self,
        state: &mut LayerState,
        inputs: &[Vec<Vec<f32>>],
        position: usize,
        codebook: &Codebook,
    ) -> Vec<Vec<f32>> {
        let tokens = inputs.len();
        let input = |t: usize, i: usize| &inputs[t][i % inputs[t].len()];
        let rotated: Vec<Vec<Input>> = pool::map(tokens, |t| {
            inputs[t]
                .iter()
                .map(|x| Input::new(&self.attn_rotation.rotated(x)))
                .collect()
        });
        let jobs = [
            (&self.q, 0),
            (&self.rel, 0),
            (&self.out_gate, 0),
            (&self.k, 1),
            (&self.v, 2),
        ];
        let jobs = jobs.map(|(m, i)| (m, rotated.iter().map(|x| &x[i % x.len()]).collect()));
        let [q, rel, out_gate, k, v]: [Vec<Vec<f32>>; 5] =
            mul_all(&jobs, codebook).try_into().expect("one output per matrix");

        // Query, position query and sink scores for each token.
        let queries = pool::map_nested(tokens, |t| {
            let log_scale = 1.0 + LOG_SCALE_ALPHA * ((position + t + 1) as f32 / self.log_scale_floor).max(1.0).ln();
            // Scale, clip and stretch each head's vector.
            let prepare = |mut x: Vec<f32>, scale: &[f32], dim: usize, limit: f32| {
                x.iter_mut().zip(scale).for_each(|(x, s)| *x *= s);
                for head in x.chunks_exact_mut(dim) {
                    clip(head, limit);
                    head.iter_mut().for_each(|x| *x *= log_scale);
                }
                x
            };
            let mut q = q[t].clone();
            if let Some(low_rank) = &self.q_low_rank {
                low_rank.add_to(input(t, 0), &mut q);
            }
            let q = prepare(q, &self.q_scale, HEAD_DIM, QK_CLIP);
            let rel = prepare(rel[t].clone(), &self.rel_scale, REL_DIM, REL_CLIP);
            (q, rel, dense(&self.sink, input(t, 0)))
        });

        let before = state.keys.len() / KV_DIM;
        for t in 0..tokens {
            let mut k = self.k_conv.apply(&mut state.k_conv, &k[t], input(t, 1));
            k.chunks_exact_mut(HEAD_DIM).for_each(|head| clip(head, QK_CLIP));
            let v = self.v_conv.apply(&mut state.v_conv, &v[t], input(t, 2));
            state.keys.extend(k);
            state.values.extend(v.chunks_exact(HEAD_DIM).flat_map(rms_norm));
        }

        let mut out = vec![0.0; tokens * HEADS * HEAD_DIM];
        let mut heads: Vec<&mut [f32]> = out.chunks_exact_mut(HEAD_DIM).collect();
        pool::for_each_mut(&mut heads, |i, out| {
            let (token, h) = (i / HEADS, i % HEADS);
            // Each token sees itself and earlier ones only.
            let count = before + token + 1;
            let first = if self.full { 0 } else { count.saturating_sub(EXTENT) };
            let (q, rel, sinks) = &queries[token];
            let q = &q[h * HEAD_DIM..][..HEAD_DIM];
            let rel = &rel[h * REL_DIM..][..REL_DIM];
            let at = |t: usize| t * KV_DIM + h / (HEADS / KV_HEADS) * HEAD_DIM;
            let score = |t: usize| {
                let distance = count - 1 - t;
                let bias = if distance < EXTENT {
                    dot(rel, &self.rel_profiles[distance * REL_DIM..][..REL_DIM])
                } else {
                    0.0
                };
                dot(q, &state.keys[at(t)..][..HEAD_DIM]) / (HEAD_DIM as f32).sqrt() + bias
            };
            // The sink takes attention weight but contributes nothing.
            let mut weights: Vec<f32> = (first..count).map(score).chain([sinks[h]]).collect();
            softmax(&mut weights);
            for (t, w) in (first..count).zip(weights) {
                out.iter_mut()
                    .zip(&state.values[at(t)..][..HEAD_DIM])
                    .for_each(|(o, v)| *o += w * v);
            }
        });

        let mut out: Vec<&mut [f32]> = out.chunks_exact_mut(HEADS * HEAD_DIM).collect();
        pool::for_each_mut_nested(&mut out, |t, out| {
            pool::for_each_chunk_mut(out, 256, |start, out| {
                let gate = &out_gate[t][start..];
                out.iter_mut().zip(gate).for_each(|(o, g)| *o *= sigmoid(*g));
            })
        });
        let rotated = pool::map(tokens, |t| Input::new(&self.o_rotation.rotated(&*out[t])));
        let mut projected = mul_all(&[(&self.o, rotated.iter().collect())], codebook).remove(0);
        if let Some(low_rank) = &self.o_low_rank {
            pool::for_each_mut_nested(&mut projected, |t, projected| low_rank.add_to(&*out[t], projected));
        }
        projected
    }

    /// Mixture of experts. Tokens that pick the same expert share its decoding.
    ///
    /// Also returns how far the worst pick scored below the best expert left out. That's only
    /// positive with `forced` picks, which replace the choice for every token.
    fn experts(&self, xs: &[Vec<f32>], forced: Option<&[usize]>, codebook: &Codebook) -> (Vec<Vec<f32>>, f32) {
        // Chosen experts with their weights, and the rotated input, for each token.
        let routes: Vec<Choice> = pool::map_nested(xs.len(), |t| {
            let mut scores = dense_par(&self.router, &xs[t], 16);
            scores.iter_mut().for_each(|s| *s = sigmoid(*s));
            let mut order: Vec<usize> = (0..scores.len()).collect();
            order.sort_by(|&a, &b| (scores[b] + self.router_bias[b]).total_cmp(&(scores[a] + self.router_bias[a])));
            if let Some(forced) = forced {
                order.sort_by_key(|e| forced.iter().position(|f| f == e).unwrap_or(TOP_K));
            }
            let ranked = |e: &usize| scores[*e] + self.router_bias[*e];
            let worst = order[..TOP_K].iter().map(ranked).fold(f32::INFINITY, f32::min);
            let regret = order[TOP_K..].iter().map(ranked).fold(f32::NEG_INFINITY, f32::max) - worst;
            order.truncate(TOP_K);
            let total: f32 = order.iter().map(|&e| scores[e]).sum::<f32>() + 1e-20;
            let picks = order.iter().map(|&e| (e, scores[e] / total * ROUTE_SCALE)).collect();
            Choice {
                picks,
                input: Input::new(&self.gate_up_rotation.rotated(&xs[t])),
                regret,
            }
        });
        // For each expert in use, the (token, rank) pairs that picked it.
        let mut users: BTreeMap<usize, Vec<(usize, usize)>> = BTreeMap::new();
        for (t, Choice { picks, .. }) in routes.iter().enumerate() {
            for (rank, &(e, _)) in picks.iter().enumerate() {
                users.entry(e).or_default().push((t, rank));
            }
        }

        let jobs: Vec<_> = users
            .iter()
            .map(|(&e, users)| {
                (
                    &self.experts[e].gate_up,
                    users.iter().map(|&(t, _)| &routes[t].input).collect(),
                )
            })
            .collect();
        let gate_up = mul_all(&jobs, codebook).concat();
        let inner = pool::map(gate_up.len(), |i| {
            let (gate, up) = gate_up[i].split_at(INTERMEDIATE);
            let activate = |(&g, &u): (&f32, &f32)| softcap(g, GATE_SOFTCAP) * sigmoid(g) * softcap(u, UP_SOFTCAP);
            let mut inner: Vec<f32> = gate.iter().zip(up).map(activate).collect();
            self.down_rotation.apply(&mut inner);
            Input::new(&inner)
        });
        let mut rest = inner.iter();
        let jobs: Vec<_> = users
            .iter()
            .map(|(&e, users)| (&self.experts[e].down, rest.by_ref().take(users.len()).collect()))
            .collect();
        let parts = mul_all(&jobs, codebook).concat();

        // Where each token's picks ended up, by rank, so sums don't depend on batching.
        let mut places = vec![[0; TOP_K]; xs.len()];
        for (i, &(t, rank)) in users.values().flatten().enumerate() {
            places[t][rank] = i;
        }
        let out = pool::map(xs.len(), |t| {
            let mut out = vec![0.0; HIDDEN];
            for (&(_, weight), &i) in routes[t].picks.iter().zip(&places[t]) {
                out.iter_mut().zip(&parts[i]).for_each(|(o, x)| *o += weight * x);
            }
            out
        });
        let regret = routes.iter().map(|r| r.regret).fold(f32::NEG_INFINITY, f32::max);
        (out, regret)
    }
}

/// One token's experts.
struct Choice {
    /// Experts and their weights, best first.
    picks: Vec<(usize, f32)>,
    /// The rotated input they share.
    input: Input,
    /// How far the worst pick scored below the best expert left out.
    regret: f32,
}

/// Cached state for one run of one layer.
#[derive(Clone)]
pub(crate) struct LayerState {
    pub(crate) keys: Vec<f32>,
    pub(crate) values: Vec<f32>,
    pub(crate) k_conv: ConvState,
    pub(crate) v_conv: ConvState,
    pub(crate) attn_conv: ConvState,
    pub(crate) mlp_conv: ConvState,
    /// Experts to use instead of the router's choice, for comparing with the GPU.
    pub(crate) forced_experts: Option<Vec<usize>>,
    /// How far the last batch's worst pick scored below the best expert left out.
    pub(crate) expert_regret: f32,
}

impl LayerState {
    /// Forget the last tokens.
    pub(crate) fn undo(&mut self, count: usize) {
        for kept in [&mut self.keys, &mut self.values] {
            kept.truncate(kept.len() - count * KV_DIM);
        }
        for conv in [
            &mut self.k_conv,
            &mut self.v_conv,
            &mut self.attn_conv,
            &mut self.mlp_conv,
        ] {
            conv.undo(count);
        }
    }

    pub(crate) fn new() -> Self {
        Self {
            keys: Vec::new(),
            values: Vec::new(),
            k_conv: ConvState::new(KV_DIM),
            v_conv: ConvState::new(KV_DIM),
            attn_conv: ConvState::new(HIDDEN),
            mlp_conv: ConvState::new(HIDDEN),
            forced_experts: None,
            expert_regret: f32::NEG_INFINITY,
        }
    }
}

/// Everything remembered about the tokens seen so far.
#[derive(Clone)]
pub struct Session {
    pub(crate) position: usize,
    pub(crate) layers: Vec<LayerState>,
    /// What the draft model remembers, if there is one.
    draft: Option<cpu_draft::DraftSession>,
    /// Trailing token IDs for N-gram Engram lookups across batches and `undo`.
    recent_tokens: crate::engram::TokenTape,
}

impl Session {
    pub(crate) fn new_plain() -> Self {
        let runs = LAYERS + (PASSES - 1) * LOOP.len();
        Self {
            position: 0,
            layers: (0..runs).map(|_| LayerState::new()).collect(),
            draft: None,
            recent_tokens: crate::engram::TokenTape::default(),
        }
    }

    pub fn position(&self) -> usize {
        self.position
    }
}

pub struct Model<'a> {
    embedding: Embedding<'a>,
    embed_norm: Vec<f32>,
    pub(crate) layers: Vec<Layer<'a>>,
    /// `[looped layers, 4, HIDDEN]`
    message_input: Vec<f32>,
    final_input: Vec<f32>,
    final_norm: Vec<f32>,
    pub(crate) head: Head<'a>,
    pub(crate) codebook: Codebook,
    pub(crate) vocab_codebook: Codebook,
    /// Guesses what comes next, for the CPU. The GPU versions have their own.
    draft: Option<cpu_draft::Draft<'a>>,
    /// Combined digest of any applied LoRA adapters and their scales, mixed into session fingerprints.
    pub(crate) adapter_fingerprint: u64,
    /// Attached CPU-`mmap` Engram memory cartridges (`CHRENGR1`) and their scales.
    pub(crate) engrams: Vec<(crate::engram::EngramSource<'a>, f32)>,
}

impl<'a> Model<'a> {
    pub fn load(c: &'a Container) -> Result<Self> {
        let model_type = &c.header.config["model_type"];
        ensure!(model_type == "inkling2_loop", "unsupported model type {model_type}");
        Ok(Self {
            embedding: Embedding::load(c)?,
            embed_norm: c.floats("side.embed_tokens.embed_norm.weight")?,
            layers: pool::map(LAYERS, |i| Layer::load(c, i))
                .into_iter()
                .collect::<Result<_>>()?,
            message_input: c.floats("side.message_input.query")?,
            final_input: c.floats("side.final_input.query")?,
            final_norm: c.floats("side.norm.weight")?,
            head: Head::load(c)?,
            codebook: expert::codebook(c)?,
            vocab_codebook: Codebook::new(c.tensor("vocab_lut_i8")?.1)?,
            draft: None,
            adapter_fingerprint: 0,
            engrams: Vec::new(),
        })
    }

    /// Attach a `CHRENGR1` CPU-`mmap` Engram memory cartridge at the given scale.
    pub fn attach_engram(&mut self, c: &'a Container, scale: f32) -> Result<()> {
        let view = crate::engram::EngramView::from_container(c, scale)?;
        self.engrams.push((crate::engram::EngramSource::Mapped(view), scale));
        Ok(())
    }

    pub fn attach_live_engram(
        &mut self,
        live: std::sync::Arc<std::sync::RwLock<crate::engram::EngramBuilder>>,
        scale: f32,
    ) -> Result<()> {
        ensure!(scale.is_finite(), "engram scale must be finite");
        self.engrams.push((crate::engram::EngramSource::Live(live), scale));
        Ok(())
    }

    /// Composes a `CHRLORA1` LoRA cartridge additively onto this model's `q`/`o` low-rank paths.
    ///
    /// Multiple adapters can be stacked by calling this repeatedly. Each applied adapter (and its scale)
    /// updates `adapter_fingerprint` so disk prefix caches and saved sessions stay isolated per adapter stack.
    pub fn apply_adapter(&mut self, c: &Container, scale: f32) -> Result<()> {
        ensure!(
            c.header.format == crate::container::LORA_FORMAT,
            "this isn't a LoRA adapter ({}), but {:?}",
            crate::container::LORA_FORMAT,
            c.header.format
        );
        ensure!(scale.is_finite(), "adapter scale must be finite");
        let base_scale = match (
            c.header.config.get("alpha").and_then(|v| v.as_f64()),
            c.header.config.get("rank").and_then(|v| v.as_f64()),
        ) {
            (Some(alpha), Some(rank)) => {
                ensure!(alpha.is_finite() && rank > 0.0, "invalid adapter alpha/rank in header");
                (alpha / rank) as f32
            }
            _ => 1.0,
        };
        let eff_scale = if scale * base_scale == 0.0 {
            0.0
        } else {
            scale * base_scale
        };

        // Validate every tensor name upfront so typos or unsupported target modules fail loudly.
        let mut pairs: std::collections::BTreeSet<(usize, &'static str)> = std::collections::BTreeSet::new();
        for e in &c.header.entries {
            let Some(rest) = e.name.strip_prefix('L') else {
                anyhow::bail!("unsupported adapter tensor {:?}", e.name);
            };
            let Some((layer_str, suffix)) = rest.split_once(".attn.") else {
                anyhow::bail!("unsupported adapter tensor {:?}", e.name);
            };
            let layer: usize = layer_str
                .parse()
                .map_err(|_| anyhow::anyhow!("invalid layer index in adapter tensor {:?}", e.name))?;
            ensure!(layer < LAYERS, "layer {layer} out of range in {:?}", e.name);
            let target = match suffix {
                "q.lora_A" | "q.lora_B" => "q",
                "o.lora_A" | "o.lora_B" => "o",
                _ => anyhow::bail!("unsupported adapter target {:?} (supported: q, o)", e.name),
            };
            pairs.insert((layer, target));
        }
        ensure!(!pairs.is_empty(), "adapter contains no tensors");

        for (i, target) in pairs {
            let (rows, cols) = if target == "q" {
                (Q_DIM, HIDDEN)
            } else {
                (HIDDEN, Q_DIM)
            };
            let a_name = format!("L{i:02}.attn.{target}.lora_A");
            let b_name = format!("L{i:02}.attn.{target}.lora_B");
            let (a_entry, _) = c.tensor(&a_name)?;
            let (b_entry, _) = c.tensor(&b_name)?;
            ensure!(
                a_entry.shape.len() == 2 && b_entry.shape.len() == 2,
                "{a_name}/{b_name} must be 2D"
            );
            let (a_rows, rank) = (a_entry.shape[0], a_entry.shape[1]);
            let (b_rank, b_cols) = (b_entry.shape[0], b_entry.shape[1]);
            ensure!(
                a_rows == rows && b_cols == cols && rank == b_rank && rank > 0,
                "{a_name}/{b_name} shape mismatch: got {:?} and {:?}, expected [{rows}, r] and [r, {cols}]",
                a_entry.shape,
                b_entry.shape
            );
            let a = c.floats(&a_name)?;
            let b = c.floats(&b_name)?;
            let slot = if target == "q" {
                &mut self.layers[i].q_low_rank
            } else {
                &mut self.layers[i].o_low_rank
            };
            match slot {
                Some(existing) => existing.merge(&a, &b, rows, cols, rank, eff_scale)?,
                None => *slot = Some(LowRank::from_scaled(&a, &b, rows, cols, rank, eff_scale)?),
            }
        }

        // Mix adapter content + effective scale into the model's fingerprint (FNV-1a).
        let mut h = if self.adapter_fingerprint == 0 {
            0xcbf2_9ce4_8422_2325u64
        } else {
            self.adapter_fingerprint
        };
        let bytes = c.bytes();
        let sample = &bytes[..bytes.len().min(1 << 20)];
        for b in sample
            .iter()
            .copied()
            .chain((bytes.len() as u64).to_le_bytes())
            .chain(eff_scale.to_bits().to_le_bytes())
        {
            h = (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3);
        }
        self.adapter_fingerprint = h;
        Ok(())
    }

    /// Composes an in-memory [`Cartridge`](crate::adapter::Cartridge) onto this model's `q`/`o` low-rank paths.
    pub fn apply_cartridge(&mut self, cart: &crate::adapter::Cartridge, scale: f32) -> Result<()> {
        ensure!(scale.is_finite(), "adapter scale must be finite");
        let eff_scale = if scale * cart.header_scale() == 0.0 {
            0.0
        } else {
            scale * cart.header_scale()
        };
        for (&(i, target), pair) in &cart.targets {
            ensure!(i < LAYERS, "layer {i} out of range");
            let (rows, cols) = (target.rows(), target.cols());
            let slot = match target {
                crate::adapter::Target::Q => &mut self.layers[i].q_low_rank,
                crate::adapter::Target::O => &mut self.layers[i].o_low_rank,
            };
            match slot {
                Some(existing) => existing.merge(&pair.a, &pair.b, rows, cols, pair.rank, eff_scale)?,
                None => {
                    *slot = Some(LowRank::from_scaled(
                        &pair.a, &pair.b, rows, cols, pair.rank, eff_scale,
                    )?)
                }
            }
        }
        Ok(())
    }

    /// Snapshot the current low-rank `A` matrix (as `f16` bits) and padded rank for one `(layer, target)`
    /// before attaching a trainable LoRA cartridge on top of it.
    pub fn low_rank_base_a(&self, layer: usize, target: crate::adapter::Target) -> Option<(Vec<u16>, usize)> {
        let slot = match target {
            crate::adapter::Target::Q => self.layers.get(layer)?.q_low_rank.as_ref()?,
            crate::adapter::Target::O => self.layers.get(layer)?.o_low_rank.as_ref()?,
        };
        Some((slot.a.iter().map(|&v| f16::from_f32(v).to_bits()).collect(), slot.rank))
    }

    /// Four-tap per-channel attention output convolution weights (`[HIDDEN * 4]`) for `layer`.
    pub fn attn_conv(&self, layer: usize) -> &[f32] {
        &self.layers[layer].attn_conv
    }

    /// Maximum combined low-rank dimension across all layers for `q` and `o`.
    pub(crate) fn max_low_ranks(&self) -> (usize, usize) {
        let q = self
            .layers
            .iter()
            .filter_map(|l| l.q_low_rank.as_ref().map(|r| r.rank))
            .max()
            .unwrap_or(0);
        let o = self
            .layers
            .iter()
            .filter_map(|l| l.o_low_rank.as_ref().map(|r| r.rank))
            .max()
            .unwrap_or(0);
        (q, o)
    }

    /// Like [`load`](Self::load), with a draft model for [`draft`](Self::draft) to guess with.
    pub fn with_draft(c: &'a Container, draft: Option<&'a Container>) -> Result<Self> {
        let mut model = Self::load(c)?;
        if let Some(draft) = draft {
            model.draft = Some(cpu_draft::Draft::load(draft, &model).context("loading the draft model")?);
        }
        Ok(model)
    }

    pub fn session(&self) -> Session {
        let runs = LAYERS + (PASSES - 1) * LOOP.len();
        Session {
            position: 0,
            layers: (0..runs).map(|_| LayerState::new()).collect(),
            draft: self.draft.as_ref().map(|draft| draft.session()),
            recent_tokens: crate::engram::TokenTape::default(),
        }
    }

    /// Forget the last `count` tokens, as if they had never been read. They must be of the latest batch, but not its
    /// first, and at most as many as are guessed at once.
    pub fn undo(&self, session: &mut Session, count: usize) {
        assert!(count <= session.position.min(MOST_UNDONE), "can't undo {count} tokens");
        session.position -= count;
        session.layers.iter_mut().for_each(|layer| layer.undo(count));
        session.recent_tokens.undo(count);
        if let Some(draft) = &mut session.draft {
            draft.undo(count);
        }
    }

    /// Guess up to `most` tokens after `token`, which comes next but hasn't been read yet. Stops when the guesses
    /// are together less likely than `sure`. Returns nothing if there's no draft model, or it lacks the latest state.
    pub fn draft(&self, session: &mut Session, token: u32, most: usize, sure: f32) -> Result<Option<Vec<u32>>> {
        let (Some(draft), Some(own)) = (&self.draft, &mut session.draft) else {
            return Ok(None);
        };
        draft.guess(self, own, session.position, token, most, sure)
    }

    /// Run one layer over consecutive tokens. `messages` is `[token][query, key, value, mlp]`.
    fn run_layer(
        &self,
        i: usize,
        state: &mut LayerState,
        position: usize,
        tokens: &mut [Track],
        messages: Option<&[Vec<Vec<f32>>]>,
    ) {
        let layer = &self.layers[i];
        let message = |t: usize| messages.map(|m| &m[t][..]);
        let inputs = pool::map_nested(tokens.len(), |t| {
            layer.attention_inputs(&tokens[t].blocks, &tokens[t].hidden, message(t))
        });
        let attended = layer.attention(state, &inputs, position, &self.codebook);
        for (token, attended) in tokens.iter_mut().zip(attended) {
            let residual = state.attn_conv.fixed(&attended, &layer.attn_conv);
            if i.is_multiple_of(BLOCK) {
                token.blocks.push(std::mem::replace(&mut token.hidden, residual));
            } else {
                token.hidden = add(&token.hidden, &residual);
            }
        }
        let inputs = pool::map_nested(tokens.len(), |t| {
            let mut x = attend_states(&tokens[t].states(0), &layer.mlp_input);
            if let Some(message) = message(t) {
                x = layer.gates[3].apply(&x, &message[3]);
            }
            weighted_norm(&x, &layer.mlp_norm)
        });
        let (mixed, regret) = layer.experts(&inputs, state.forced_experts.as_deref(), &self.codebook);
        state.expert_regret = regret;
        for (token, mixed) in tokens.iter_mut().zip(mixed) {
            token.hidden = add(&token.hidden, &state.mlp_conv.fixed(&mixed, &layer.mlp_conv));
        }
    }

    /// Process consecutive tokens. Returns logits for what follows the last one, if asked for.
    ///
    /// The result doesn't depend on how tokens are split between calls, but larger batches are
    /// faster per token.
    pub fn forward(&self, session: &mut Session, tokens: &[u32], want_logits: bool) -> Result<Option<Vec<f32>>> {
        let tracks = self.read(session, tokens)?;
        Ok(if want_logits {
            self.logits(&tracks[tracks.len() - 1..]).pop()
        } else {
            None
        })
    }

    /// Like [`forward`](Self::forward), but returns the logits after every token.
    pub fn forward_all(&self, session: &mut Session, tokens: &[u32]) -> Result<Vec<Vec<f32>>> {
        Ok(self.logits(&self.read(session, tokens)?))
    }

    /// Run the layers, and let the draft model see what it guesses from.
    fn read(&self, session: &mut Session, tokens: &[u32]) -> Result<Vec<Track>> {
        let (position, mut run, mut states) = (session.position, 0, Vec::new());
        let tracks = self.run_layers(session, tokens, |tracks| {
            if self.draft.is_some() && cpu_draft::TAPS.contains(&run) {
                states.push(tracks.iter().map(|t| t.hidden.clone()).collect());
            }
            run += 1;
        })?;
        if let (Some(draft), Some(own)) = (&self.draft, &mut session.draft) {
            states.push(self.finals(&tracks));
            draft.read(own, position, &states, &self.codebook);
        }
        Ok(tracks)
    }

    /// The states that the output layer and the draft model read.
    fn finals(&self, tracks: &[Track]) -> Vec<Vec<f32>> {
        pool::map(tracks.len(), |t| {
            weighted_norm(
                &attend_states(&tracks[t].states(0), &self.final_input),
                &self.final_norm,
            )
        })
    }

    fn logits(&self, tracks: &[Track]) -> Vec<Vec<f32>> {
        let finals = self.finals(tracks);
        let mut logits = self.head.logits(&finals, &self.vocab_codebook);
        pool::for_each_mut_nested(&mut logits, |_, l| {
            pool::for_each_chunk_mut(l, 8192, |_, l| {
                l.iter_mut().for_each(|x| *x = softcap(*x, LOGIT_SOFTCAP))
            })
        });
        logits
    }

    /// Calls `after_layer` with the tokens' state after every layer run.
    fn run_layers(
        &self,
        session: &mut Session,
        tokens: &[u32],
        mut after_layer: impl FnMut(&[Track]),
    ) -> Result<Vec<Track>> {
        ensure!(!tokens.is_empty(), "no tokens to process");
        let position = session.position;
        let embed = |t: usize| -> Result<Track> {
            let embedding = self.embedding.get(tokens[t], &self.vocab_codebook)?;
            Ok(Track {
                hidden: weighted_norm(&embedding, &self.embed_norm),
                blocks: Vec::new(),
            })
        };
        let mut tracks: Vec<Track> = pool::map(tokens.len(), embed).into_iter().collect::<Result<_>>()?;
        // Prefetch any attached CPU-mmap Engram tables for this batch in deterministic order.
        let prefetched: Vec<_> = self
            .engrams
            .iter()
            .map(|(src, scale)| {
                let mut keys = vec![0.0f32; tokens.len() * HIDDEN];
                let mut values = vec![0.0f32; tokens.len() * HIDDEN];
                let mut masks = vec![0.0f32; tokens.len()];
                src.prefetch_batch(
                    session.recent_tokens.recent(),
                    tokens,
                    *scale,
                    &mut keys,
                    &mut values,
                    &mut masks,
                );
                let cfg = src.config();
                (cfg.inject_run, cfg.gate_temp, cfg.gate_bias, keys, values, masks)
            })
            .collect();
        let apply_engrams = |at_run: usize, tracks: &mut [Track]| {
            for (inject_run, temp, bias, keys, values, masks) in &prefetched {
                if *inject_run == at_run {
                    for (t, track) in tracks.iter_mut().enumerate() {
                        crate::engram::apply_engram_cpu(
                            &mut track.hidden,
                            &keys[t * HIDDEN..(t + 1) * HIDDEN],
                            &values[t * HIDDEN..(t + 1) * HIDDEN],
                            masks[t],
                            *temp,
                            *bias,
                        );
                    }
                }
            }
        };
        apply_engrams(0, &mut tracks);
        let mut states = session.layers.iter_mut();
        let mut next = || states.next().expect("one state per layer run");
        let mut run = 0usize;

        for i in 0..LOOP.start {
            self.run_layer(i, next(), position, &mut tracks, None);
            run += 1;
            apply_engrams(run, &mut tracks);
            after_layer(&tracks);
        }
        let start = tracks.clone();
        for pass in 0..PASSES {
            // Later passes restart from the same input, plus messages from the previous pass.
            let previous: Option<Vec<Vec<Vec<f32>>>> = (pass > 0).then(|| {
                let skip = start[0].blocks.len() + 1;
                std::mem::replace(&mut tracks, start.clone())
                    .iter()
                    .map(|t| t.states(skip))
                    .collect()
            });
            for (n, i) in LOOP.enumerate() {
                let messages = previous.as_ref().map(|previous| {
                    let queries = &self.message_input[n * 4 * HIDDEN..][..4 * HIDDEN];
                    pool::map(tokens.len(), |t| {
                        queries
                            .chunks_exact(HIDDEN)
                            .map(|q| attend_states(&previous[t], q))
                            .collect()
                    })
                });
                self.run_layer(i, next(), position, &mut tracks, messages.as_deref());
                run += 1;
                apply_engrams(run, &mut tracks);
                after_layer(&tracks);
            }
        }
        for i in LOOP.end..LAYERS {
            self.run_layer(i, next(), position, &mut tracks, None);
            run += 1;
            apply_engrams(run, &mut tracks);
            after_layer(&tracks);
        }
        session.position += tokens.len();
        session
            .recent_tokens
            .push_batch(tokens, crate::engram::TOKEN_HISTORY + MOST_UNDONE);
        Ok(tracks)
    }
}

/// One token on its way through the layers.
#[derive(Clone)]
pub(crate) struct Track {
    pub(crate) hidden: Vec<f32>,
    /// Hidden states saved at block boundaries.
    pub(crate) blocks: Vec<Vec<f32>>,
}

impl Track {
    /// Saved states from `skip` onwards, then the current one.
    pub(crate) fn states(&self, skip: usize) -> Vec<Vec<f32>> {
        self.blocks[skip..].iter().chain([&self.hidden]).cloned().collect()
    }
}

/// Whether a draft model's `vocab_ids` matches this output layer's first tier plus special tokens.
/// The draft transformer runs purely in hidden space and scores directly against `head.tiers[0]`
/// and `head.special`, so custom frequency-tiered quantizations with a different tier-0 subset are
/// compatible as long as the count matches and every draft token ID is within the vocabulary.
pub(crate) fn compatible_draft_vocab(tier_and_special_len: usize, draft_vocab_ids: &[u32], vocab_size: usize) -> bool {
    draft_vocab_ids.len() == tier_and_special_len && draft_vocab_ids.iter().all(|&t| (t as usize) < vocab_size)
}

#[cfg(test)]
mod draft_vocab_tests {
    use super::{LowRank, compatible_draft_vocab};
    use crate::container::{Container, LORA_FORMAT};
    use half::f16;

    #[test]
    fn accepts_custom_tier0_subset_and_rejects_mismatch() {
        // Custom frequency-sorted tier-0 subset of equal length is compatible.
        assert!(compatible_draft_vocab(4, &[10, 42, 99, 200_000], 200_058));
        // Wrong length or out-of-range token ID is rejected.
        assert!(!compatible_draft_vocab(4, &[10, 42, 99], 200_058));
        assert!(!compatible_draft_vocab(4, &[10, 42, 99, 200_058], 200_058));
    }

    #[test]
    fn low_rank_pads_odd_rank_and_composes_additively() {
        let (rows, cols) = (6, 8);
        let x: Vec<f32> = (0..cols).map(|i| (i as f32 - 3.5) * 0.25).collect();

        // First adapter: odd rank 3 (padded to 4) with scale 0.5.
        let r1 = 3;
        let a1: Vec<f32> = (0..rows * r1).map(|i| ((i % 7) as f32 - 3.0) * 0.125).collect();
        let b1: Vec<f32> = (0..r1 * cols).map(|i| ((i % 5) as f32 - 2.0) * 0.25).collect();
        let s1 = 0.5f32;
        let mut lr = LowRank::from_scaled(&a1, &b1, rows, cols, r1, s1).unwrap();
        assert_eq!(lr.rank, 4);

        let eval = |a: &[f32], b: &[f32], r: usize, scale: f32| -> Vec<f32> {
            let mut z = vec![0.0f32; r];
            for k in 0..r {
                for c in 0..cols {
                    z[k] += f16::from_f32(b[k * cols + c]).to_f32() * x[c];
                }
            }
            let mut y = vec![0.0f32; rows];
            for row in 0..rows {
                for k in 0..r {
                    y[row] += f16::from_f32(a[row * r + k] * scale).to_f32() * z[k];
                }
            }
            y
        };

        let mut got1 = vec![1.0f32; rows];
        lr.add_to(&x, &mut got1);
        let want1 = eval(&a1, &b1, r1, s1);
        for (g, w) in got1.iter().zip(&want1) {
            assert!((*g - (1.0 + *w)).abs() < 1e-5, "got {g}, want {}", 1.0 + w);
        }

        // Compose a second adapter: rank 5 (padded to 8) with negative scale -0.25 -> combined rank 12.
        let r2 = 5;
        let a2: Vec<f32> = (0..rows * r2).map(|i| ((i % 9) as f32 - 4.0) * 0.1).collect();
        let b2: Vec<f32> = (0..r2 * cols).map(|i| ((i % 6) as f32 - 2.5) * 0.2).collect();
        let s2 = -0.25f32;
        lr.merge(&a2, &b2, rows, cols, r2, s2).unwrap();
        assert_eq!(lr.rank, 12);

        let mut got12 = vec![0.0f32; rows];
        lr.add_to(&x, &mut got12);
        let want2 = eval(&a2, &b2, r2, s2);
        for (g, (w1, w2)) in got12.iter().zip(want1.iter().zip(&want2)) {
            assert!((*g - (*w1 + *w2)).abs() < 1e-5, "got {g}, want {}", w1 + w2);
        }

        // Shape mismatch is rejected loudly.
        assert!(LowRank::from_scaled(&a1[..rows * r1 - 1], &b1, rows, cols, r1, 1.0).is_err());
        assert!(LowRank::from_scaled(&[], &[], rows, cols, 0, 1.0).is_err());
    }

    #[test]
    fn chrlora1_container_round_trips() {
        let path = std::env::temp_dir().join(format!("cherrin-lora-unit-{}.weights", std::process::id()));
        let vals: Vec<f16> = [0.25f32, -0.5, 1.0, 0.125].into_iter().map(f16::from_f32).collect();
        let payload: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        let header_json = serde_json::json!({
            "format": LORA_FORMAT,
            "config": { "rank": 2, "alpha": 4.0 },
            "entries": [{
                "name": "L00.attn.q.lora_A",
                "offset": 0usize,
                "nbytes": payload.len(),
                "dtype": "<f2",
                "shape": [2, 2],
            }]
        });
        // Fix offset once header size is known.
        let mut raw_header = serde_json::to_vec(&header_json).unwrap();
        let mut data_off = (16 + raw_header.len()).next_multiple_of(16);
        let mut header_json = header_json;
        loop {
            header_json["entries"][0]["offset"] = serde_json::json!(data_off);
            raw_header = serde_json::to_vec(&header_json).unwrap();
            let next_off = (16 + raw_header.len()).next_multiple_of(16);
            if next_off == data_off {
                break;
            }
            data_off = next_off;
        }
        let mut file = Vec::with_capacity(data_off + payload.len());
        file.extend_from_slice(b"CHRLORA1");
        file.extend_from_slice(&(raw_header.len() as u64).to_le_bytes());
        file.extend_from_slice(&raw_header);
        file.resize(data_off, 0);
        file.extend_from_slice(&payload);
        std::fs::write(&path, &file).unwrap();

        let c = Container::open(&path).unwrap();
        std::fs::remove_file(&path).unwrap();
        assert_eq!(c.header.format, LORA_FORMAT);
        assert_eq!(c.floats("L00.attn.q.lora_A").unwrap(), vec![0.25, -0.5, 1.0, 0.125]);
    }
}

//! What the Metal and CUDA versions share.

use super::*;
use crate::vision::FIRST_PICTURE_TOKEN;

pub(super) const RUNS: usize = LAYERS + (PASSES - 1) * LOOP.end - (PASSES - 1) * LOOP.start;
pub(super) const EXPERTS: usize = 128;
/// Most states that an input is mixed from.
pub(super) const MAX_STATES: usize = 6;
/// Most tokens processed at once, as in the shaders.
pub const MAX_BATCH: usize = 128;
/// Inputs that each convolution needs from before a batch.
pub(super) const PAST: usize = KERNEL - 1;
/// Values per token in each convolution's history: inputs for keys, values, attention and MLP.
pub(super) const HISTORY: [usize; 4] = [KV_DIM, KV_DIM, HIDDEN, HIDDEN];
/// Most tokens of a batch that can be undone. The history has their inputs too.
pub const MAX_UNDO: usize = crate::guess::MOST;
/// Entries that sliding layers store. A batch is stored before any of it is used, so it mustn't
/// displace what its first token sees.
pub(super) const SLIDING_RING: usize = EXTENT + MAX_BATCH - 1;
/// Messages per pass: query, key, value and MLP for each looped layer.
pub(super) const MESSAGES: usize = (LOOP.end - LOOP.start) * 4;
/// Staging floats per attached Engram cartridge: `[MAX_BATCH, HIDDEN]` keys + values + `[MAX_BATCH]` masks.
pub(super) const ENGRAM_KEY_OFF: usize = 0;
pub(super) const ENGRAM_VAL_OFF: usize = MAX_BATCH * HIDDEN;
pub(super) const ENGRAM_MASK_OFF: usize = 2 * MAX_BATCH * HIDDEN;
pub(super) const ENGRAM_SLOT_FLOATS: usize = 2 * MAX_BATCH * HIDDEN + MAX_BATCH;

/// `(attended_o_inputs [tokens][Q_DIM], post_attn_residuals [tokens][HIDDEN])` returned by `capture_o_probe`.
pub type OProbe = (Vec<Vec<f32>>, Vec<Vec<f32>>);

/// `(logits [tokens][V], residuals [at_runs.len()][tokens][HIDDEN])` returned by `forward_and_capture_residuals`.
pub type ResidualCapture = (Vec<Vec<f32>>, Vec<Vec<Vec<f32>>>);

/// How layers store their keys and values.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum KvFormat {
    #[default]
    Bits16,
    /// About half the size in full-attention layers: bytes, with an f16 scale for every head's key and value.
    /// Sliding layers stay in 16 bits.
    Bits8,
    /// 8-bit keys and values in all 48 layer runs (both full-attention and sliding layers).
    Bits8All,
}

impl KvFormat {
    pub const ALL: [Self; 3] = [Self::Bits16, Self::Bits8, Self::Bits8All];

    pub fn bits(self) -> usize {
        match self {
            Self::Bits16 => 16,
            Self::Bits8 | Self::Bits8All => 8,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Bits16 => "16",
            Self::Bits8 => "8",
            Self::Bits8All => "8-all",
        }
    }

    pub fn from_bits(bits: usize) -> Result<Self> {
        match bits {
            16 => Ok(Self::Bits16),
            8 => Ok(Self::Bits8),
            _ => anyhow::bail!("keys and values can have 8 or 16 bits"),
        }
    }

    pub fn parse(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "16" => Ok(Self::Bits16),
            "8" => Ok(Self::Bits8),
            "8-all" | "8all" | "all8" => Ok(Self::Bits8All),
            _ => anyhow::bail!("keys and values can be 16, 8, or 8-all"),
        }
    }

    /// The per-layer format (`Bits16` or `Bits8`).
    pub(super) fn of_layer(self, layer: usize) -> Self {
        match self {
            Self::Bits16 => Self::Bits16,
            Self::Bits8 => {
                if is_full(layer) {
                    Self::Bits8
                } else {
                    Self::Bits16
                }
            }
            Self::Bits8All => Self::Bits8,
        }
    }

    /// Bytes per token in each part of a layer's cache: keys and values, then any scales of each.
    pub(super) fn parts(self) -> &'static [usize] {
        match self {
            Self::Bits16 => &[KV_DIM * 2; 2],
            Self::Bits8 | Self::Bits8All => &[KV_DIM, KV_DIM, KV_HEADS * 2, KV_HEADS * 2],
        }
    }

    pub(super) fn entry_len(self) -> usize {
        self.parts().iter().sum()
    }
}

/// Pictures that a session is about to read.
#[derive(Default)]
pub(super) struct Pictures(Vec<Shown>);

struct Shown {
    /// Position of the first token.
    at: usize,
    ids: Vec<u32>,
    /// `[token][HIDDEN]`
    vectors: Vec<f32>,
}

impl Pictures {
    /// Add one, and drop those before `position`, which have been read.
    pub(super) fn add(&mut self, position: usize, at: usize, ids: Vec<u32>, vectors: Vec<f32>) -> Result<()> {
        ensure!(
            vectors.len() == ids.len() * HIDDEN,
            "a picture's vectors have the wrong size"
        );
        self.0.retain(|p| p.at + p.ids.len() > position);
        self.0.push(Shown { at, ids, vectors });
        Ok(())
    }

    fn vector(&self, position: usize, token: u32) -> Option<&[f32]> {
        self.0.iter().find_map(|p| {
            let i = position.checked_sub(p.at)?;
            (*p.ids.get(i)? == token).then(|| &p.vectors[i * HIDDEN..][..HIDDEN])
        })
    }

    /// What the first layer gets for each of a batch's tokens.
    pub(super) fn embed(&self, model: &Model, position: usize, tokens: &[u32]) -> Result<Vec<f32>> {
        self.embed_with(position, tokens, |tok| {
            let embedding = model.embedding.get(tok, &model.vocab_codebook)?;
            Ok(weighted_norm(&embedding, &model.embed_norm))
        })
    }

    pub(super) fn embed_with(
        &self,
        position: usize,
        tokens: &[u32],
        embed_token: impl Fn(u32) -> Result<Vec<f32>> + Sync,
    ) -> Result<Vec<f32>> {
        let vectors = pool::map(tokens.len(), |i| -> Result<Vec<f32>> {
            if tokens[i] >= FIRST_PICTURE_TOKEN {
                let vector = self.vector(position + i, tokens[i]);
                return Ok(vector.context("a picture is missing")?.to_vec());
            }
            embed_token(tokens[i])
        });
        Ok(vectors.into_iter().collect::<Result<Vec<_>>>()?.concat())
    }
}

/// Hands out aligned positions in a buffer.
#[derive(Default)]
pub(super) struct Space(pub(super) usize);

impl Space {
    pub(super) fn take(&mut self, len: usize) -> u32 {
        let at = self.0;
        self.0 += len.next_multiple_of(16);
        u32::try_from(at).expect("GPU buffers stay below 2^32 elements")
    }
}

/// The layer index of every run, in order.
pub(super) fn run_order() -> Vec<usize> {
    let mut runs: Vec<usize> = (0..LOOP.start).collect();
    (0..PASSES).for_each(|_| runs.extend(LOOP));
    runs.extend(LOOP.end..LAYERS);
    runs
}

/// How far the GPU is from the CPU for one token. Differences are the largest in any element,
/// relative to the typical element.
pub struct Comparison {
    /// Hidden state after each layer run.
    pub layers: Vec<f32>,
    pub logits: f32,
    /// How far the worst expert picked scored below the best one left out, by the CPU's scores, for
    /// each layer run. Negative if the CPU would pick the same.
    pub expert_regrets: Vec<f32>,
}

/// What the GPU got for one token.
pub(super) struct OneToken {
    /// Experts picked in each layer run.
    pub picks: Vec<Vec<usize>>,
    /// Hidden state after each layer run.
    pub hidden: Vec<Vec<f32>>,
    pub logits: Vec<f32>,
}

/// Compare every layer run of every token with the CPU.
///
/// Rounding can flip a near-tie between experts, which changes everything after it. So the CPU
/// uses the GPU's picks, and reports how good they were.
pub(super) fn compare_with_cpu(
    model: &Model,
    tokens: &[u32],
    on_gpu: impl FnMut(u32) -> Result<OneToken>,
) -> Result<Vec<Comparison>> {
    compare_runs(model.session(), tokens, on_gpu, |cpu, token, after_layer| {
        let tracks = model.run_layers(cpu, &[token], after_layer)?;
        Ok(model.logits(&tracks).remove(0))
    })
}

pub(super) fn compare_with_cpu_majorana(
    model: &majorana::MajoranaModel,
    tokens: &[u32],
    on_gpu: impl FnMut(u32) -> Result<OneToken>,
) -> Result<Vec<Comparison>> {
    compare_runs(model.session(), tokens, on_gpu, |cpu, token, after_layer| {
        let tracks = model.run_layers(cpu, &[token], after_layer)?;
        Ok(model.logits(&tracks).remove(0))
    })
}

fn compare_runs(
    mut cpu: Session,
    tokens: &[u32],
    mut on_gpu: impl FnMut(u32) -> Result<OneToken>,
    mut run_cpu: impl FnMut(&mut Session, u32, &mut dyn FnMut(&[Track])) -> Result<Vec<f32>>,
) -> Result<Vec<Comparison>> {
    let difference = |a: &[f32], b: &[f32]| {
        let size = (dot(b, b) / b.len() as f32).sqrt();
        let worst = a.iter().zip(b).map(|(a, b)| (a - b).abs() / size);
        // `max` ignores NaN, so check for it separately.
        if a.iter().all(|a| a.is_finite()) {
            worst.fold(0.0, f32::max)
        } else {
            f32::NAN
        }
    };
    tokens
        .iter()
        .map(|&token| {
            let got = on_gpu(token)?;
            for (state, picks) in cpu.layers.iter_mut().zip(got.picks) {
                state.forced_experts = Some(picks);
            }
            let mut want = Vec::new();
            let mut after_layer = |tracks: &[Track]| want.push(tracks[0].hidden.clone());
            let want_logits = run_cpu(&mut cpu, token, &mut after_layer)?;
            Ok(Comparison {
                layers: got.hidden.iter().zip(&want).map(|(a, b)| difference(a, b)).collect(),
                logits: difference(&got.logits, &want_logits),
                expert_regrets: cpu.layers.iter().map(|l| l.expert_regret).collect(),
            })
        })
        .collect()
}

/// Pack updated `f16` bytes for an in-place GPU low-rank slot update (`A` rows with any frozen base
/// EoRA columns preserved, plus the trainable `B` rows padded to a multiple of 4).
pub(super) fn pack_low_rank_update(
    target: crate::adapter::Target,
    base_a: Option<&[u16]>,
    base_rank: usize,
    pair: &crate::adapter::LoRaPair,
    scale: f32,
) -> Result<(Vec<u8>, Vec<u8>)> {
    use half::f16;

    let (rows, cols) = (target.rows(), target.cols());
    let r = pair.rank;
    let r_pad = r.next_multiple_of(4);
    let total_rank = base_rank + r_pad;
    ensure!(
        pair.a.len() == rows * r && pair.b.len() == r * cols,
        "low-rank update shape mismatch for {}",
        target.name()
    );
    if base_rank > 0 {
        ensure!(
            base_a.is_some_and(|a| a.len() == rows * base_rank),
            "missing base_a snapshot for base_rank={base_rank}"
        );
    }

    let mut a_bytes = Vec::with_capacity(rows * total_rank * 2);
    for row in 0..rows {
        if let Some(base) = base_a
            && base_rank > 0
        {
            for &bits in &base[row * base_rank..(row + 1) * base_rank] {
                a_bytes.extend_from_slice(&bits.to_le_bytes());
            }
        }
        for &v in &pair.a[row * r..(row + 1) * r] {
            a_bytes.extend_from_slice(&f16::from_f32(v * scale).to_le_bytes());
        }
        for _ in r..r_pad {
            a_bytes.extend_from_slice(&0u16.to_le_bytes());
        }
    }

    let mut b_bytes = Vec::with_capacity(r_pad * cols * 2);
    for &v in &pair.b {
        b_bytes.extend_from_slice(&f16::from_f32(v).to_le_bytes());
    }
    b_bytes.resize(r_pad * cols * 2, 0);
    Ok((a_bytes, b_bytes))
}

//! Token embedding and output head. Both store tokens in tiers of decreasing precision.

use anyhow::{Context, Result, ensure};

use crate::{
    container::Container,
    expert::HIDDEN,
    grouped::{Format, decode_packed_row},
    matrix::{Input, Matrix, dot, mul_all},
    pool,
    rotation::Rotation,
    trellis::{self, CHUNK, Codebook},
};

const TAIL_RATE: usize = 7;
const HEAD_TAIL_RATE: usize = 8;
const GROUPS: usize = HIDDEN / 128;

pub struct Embedding<'a> {
    c: &'a Container,
    tier: &'a [u8],
    row: Vec<u32>,
    rotation: Rotation,
}

impl<'a> Embedding<'a> {
    pub fn load(c: &'a Container) -> Result<Self> {
        Ok(Self {
            c,
            tier: c.tensor("embed.tier_of_tok")?.1,
            row: c.u32s("embed.row_of_tok")?,
            rotation: Rotation::load(c, "embed.sg", "embed.Q")?,
        })
    }

    /// The token's raw embedding, before normalization.
    pub fn get(&self, token: u32, codebook: &Codebook) -> Result<Vec<f32>> {
        let token = token as usize;
        let tier = *self
            .tier
            .get(token)
            .with_context(|| format!("token {token} is out of range"))?;
        let row = self.row[token] as usize;
        let slice = |name: &str, len: usize| -> Result<&[u8]> {
            self.c
                .tensor(name)?
                .1
                .get(row * len..(row + 1) * len)
                .with_context(|| format!("{name} has no row {row}"))
        };
        let halves = |name: &str, n: usize| -> Result<Vec<f32>> {
            let bytes = slice(name, n * 2)?;
            Ok(bytes
                .chunks_exact(2)
                .map(|b| half::f16::from_le_bytes([b[0], b[1]]).to_f32())
                .collect())
        };
        let mut out = match tier {
            0 => decode_packed_row(
                slice("embed.q4_q", HIDDEN / 2)?,
                &halves("embed.q4_sc", GROUPS)?,
                Format::Nf4,
            )?,
            1 => decode_packed_row(
                slice("embed.q3_q", HIDDEN * 3 / 8)?,
                &halves("embed.q3_sc", GROUPS)?,
                Format::Nf3,
            )?,
            2 => {
                let bytes = slice("embed.tail_p", HIDDEN * TAIL_RATE / 32)?;
                let scale = halves("embed.tail_al", 1)?[0] * trellis::SCALE;
                let mut out = vec![0.0; HIDDEN];
                for (b, o) in bytes
                    .chunks_exact(CHUNK * TAIL_RATE / 32)
                    .zip(out.chunks_exact_mut(CHUNK))
                {
                    trellis::decode_stream(b, TAIL_RATE, codebook, o);
                }
                out.iter_mut().for_each(|w| *w *= scale);
                out
            }
            3 => {
                // Special tokens are stored exactly and unrotated.
                let bytes = slice("embed.t0_w", HIDDEN * 4)?;
                return Ok(bytes
                    .chunks_exact(4)
                    .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                    .collect());
            }
            _ => anyhow::bail!("unknown embedding tier {tier}"),
        };
        self.rotation.invert(&mut out);
        Ok(out)
    }
}

pub struct Head<'a> {
    /// Rotated tiers, in row order.
    pub(crate) tiers: Vec<Matrix<'a>>,
    /// Special tokens: exact and unrotated.
    pub(crate) special: Vec<f32>,
    pub(crate) row_of_token: Vec<u32>,
    pub(crate) rotation: Rotation,
}

impl<'a> Head<'a> {
    pub fn load(c: &'a Container) -> Result<Self> {
        let grouped = |n: u8, format: Format| -> Result<Matrix<'a>> {
            let scales = c.floats(&format!("head.t{n}_sc"))?;
            let rows = scales.len() / GROUPS;
            Matrix::grouped(c.tensor(&format!("head.t{n}_pay"))?.1, scales, rows, HIDDEN, format)
        };
        let tail = Matrix::trellis(
            c.tensor("head.t3_pay")?.1,
            c.floats("head.t3_al")?,
            HIDDEN,
            HEAD_TAIL_RATE,
        )?;
        let tiers = vec![grouped(1, Format::Nf4)?, grouped(2, Format::Nf3)?, tail];
        let special = c.floats("head.t0_w")?;
        let row_of_token = c.u32s("head.inv_perm")?;
        let rows = tiers.iter().map(Matrix::rows).sum::<usize>() + special.len() / HIDDEN;
        ensure!(
            row_of_token.iter().all(|&r| (r as usize) < rows),
            "head permutation is out of range"
        );
        Ok(Self {
            tiers,
            special,
            row_of_token,
            rotation: Rotation::load(c, "head.sg", "head.Q")?,
        })
    }

    /// Unscaled score for every token, for each input.
    pub fn logits(&self, xs: &[Vec<f32>], codebook: &Codebook) -> Vec<Vec<f32>> {
        let inputs = pool::map(xs.len(), |i| Input::new(&self.rotation.rotated(&xs[i])));
        let jobs: Vec<_> = self.tiers.iter().map(|tier| (tier, inputs.iter().collect())).collect();
        let tiers = mul_all(&jobs, codebook);
        pool::map_nested(xs.len(), |i| {
            let mut rows: Vec<f32> = tiers.iter().flat_map(|tier| &tier[i]).copied().collect();
            rows.extend(self.special.chunks_exact(HIDDEN).map(|w| dot(w, &xs[i])));
            // The gather over the whole vocabulary is worth splitting when reading a single token.
            let mut out = vec![0.0; self.row_of_token.len()];
            pool::for_each_chunk_mut(&mut out, 16384, |start, out| {
                let picks = self.row_of_token[start..].iter();
                out.iter_mut().zip(picks).for_each(|(o, &r)| *o = rows[r as usize]);
            });
            out
        })
    }
}

//! Mixture-of-experts weights.

use anyhow::{Context, Result, ensure};

use crate::{container::Container, matrix::Matrix, trellis};

pub const HIDDEN: usize = 2304;
pub const INTERMEDIATE: usize = 1152;

pub struct Expert<'a> {
    /// 2304x2304: gate rows followed by up rows.
    pub gate_up: Matrix<'a>,
    /// 2304x1152.
    pub down: Matrix<'a>,
}

pub fn codebook(c: &Container) -> Result<trellis::Codebook> {
    trellis::Codebook::new(c.tensor("exp_lut_i8")?.1)
}

/// All experts of a layer, in the rotated input basis.
pub fn load(c: &Container, layer: usize) -> Result<Vec<Expert<'_>>> {
    let meta = c.u32s(&format!("L{layer:02}.moe.meta"))?;
    ensure!(meta.len().is_multiple_of(4), "bad expert table");
    let part = |key: &str, cols: usize, column: usize| -> Result<Vec<Matrix<'_>>> {
        let scales = c.floats(&format!("L{layer:02}.moe.{key}_al"))?;
        ensure!(scales.len() == meta.len() / 4 * HIDDEN, "wrong number of row scales");
        let (_, payload) = c.tensor(&format!("L{layer:02}.moe.{key}_pay"))?;
        let experts = meta.chunks_exact(4).zip(scales.chunks_exact(HIDDEN));
        experts
            .map(|(m, scales)| {
                let (rate, start) = (m[column] as usize, m[column + 2] as usize);
                let end = start + trellis::payload_len(HIDDEN, cols, rate);
                let payload = payload.get(start..end).context("expert payload out of range")?;
                Matrix::trellis(payload, scales.to_vec(), cols, rate)
            })
            .collect()
    };
    let gate_up = part("gu", HIDDEN, 0)?;
    let down = part("dn", INTERMEDIATE, 1)?;
    Ok(gate_up
        .into_iter()
        .zip(down)
        .map(|(gate_up, down)| Expert { gate_up, down })
        .collect())
}

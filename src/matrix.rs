//! Compressed matrices that are decoded a few rows at a time.

#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
use crate::simd;
use anyhow::{Result, ensure};

use crate::{
    grouped::{self, Format},
    pool,
    trellis::{self, CHUNK, Codebook, LANES},
};

enum Kind {
    Trellis {
        rate: usize,
    },
    Grouped {
        format: Format,
        levels: Vec<f32>,
        #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
        packed_levels: simd::Levels,
    },
}

/// A matrix stored in blocks of 32 interleaved rows.
pub struct Matrix<'a> {
    payload: &'a [u8],
    scales: Vec<f32>,
    rows: usize,
    cols: usize,
    kind: Kind,
}

impl<'a> Matrix<'a> {
    /// Trellis-coded matrix with one scale per row.
    pub fn trellis(payload: &'a [u8], scales: Vec<f32>, cols: usize, rate: usize) -> Result<Self> {
        trellis::check_rate(rate)?;
        let rows = scales.len();
        ensure!(
            rows.is_multiple_of(LANES) && cols.is_multiple_of(CHUNK) && cols > 0,
            "unsupported shape {rows}x{cols}"
        );
        ensure!(
            payload.len() == trellis::payload_len(rows, cols, rate),
            "wrong payload size {}",
            payload.len()
        );
        Ok(Self {
            payload,
            scales,
            rows,
            cols,
            kind: Kind::Trellis { rate },
        })
    }

    /// Grouped matrix; scales are ordered by block, then group, then row within the block.
    pub fn grouped(payload: &'a [u8], scales: Vec<f32>, rows: usize, cols: usize, format: Format) -> Result<Self> {
        let group = format.group();
        ensure!(
            rows.is_multiple_of(LANES) && cols.is_multiple_of(group) && cols > 0,
            "unsupported shape {rows}x{cols}"
        );
        ensure!(
            payload.len() == rows * cols * format.bits() / 8,
            "wrong payload size {}",
            payload.len()
        );
        ensure!(
            scales.len() == rows * cols / group,
            "wrong scale count {}",
            scales.len()
        );
        Ok(Self {
            payload,
            scales,
            rows,
            cols,
            kind: Kind::Grouped {
                format,
                levels: format.levels(),
                #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
                packed_levels: simd::Levels::new(&format.level_bits()),
            },
        })
    }

    pub fn rows(&self) -> usize {
        self.rows
    }

    pub fn cols(&self) -> usize {
        self.cols
    }

    pub fn payload(&self) -> &'a [u8] {
        self.payload
    }

    pub fn scales(&self) -> &[f32] {
        &self.scales
    }

    /// Format, if this is a grouped matrix.
    pub fn format(&self) -> Option<Format> {
        match self.kind {
            Kind::Trellis { .. } => None,
            Kind::Grouped { format, .. } => Some(format),
        }
    }

    /// Trellis rate, if this is a trellis-coded matrix.
    pub fn rate(&self) -> Option<usize> {
        match self.kind {
            Kind::Trellis { rate } => Some(rate),
            Kind::Grouped { .. } => None,
        }
    }

    /// Decode a row in the given 32-row block, including its scales.
    fn decode_row(&self, row_block: usize, lane: usize, codebook: &Codebook, out: &mut [f32]) {
        match &self.kind {
            Kind::Trellis { rate } => {
                let (chunks, len) = (self.cols / CHUNK, trellis::block_len(*rate));
                for (c, out) in out.chunks_exact_mut(CHUNK).enumerate() {
                    let block = &self.payload[(row_block * chunks + c) * len..][..len];
                    trellis::decode_lane(block, lane, *rate, codebook, out);
                }
                let scale = self.scales[row_block * LANES + lane] * trellis::SCALE;
                out.iter_mut().for_each(|w| *w *= scale);
            }
            Kind::Grouped { format, levels, .. } => {
                let group = format.group();
                let (groups, len) = (self.cols / group, LANES * group * format.bits() / 8);
                for (g, out) in out.chunks_exact_mut(group).enumerate() {
                    let b = row_block * groups + g;
                    let block = &self.payload[b * len..][..len];
                    grouped::decode_lane(block, lane, *format, levels, self.scales[b * LANES + lane], out);
                }
            }
        }
    }

    /// `self * x`
    pub fn mul(&self, x: &[f32], codebook: &Codebook) -> Vec<f32> {
        mul_all(&[(self, vec![&Input::new(x)])], codebook).remove(0).remove(0)
    }

    /// One block of 32 rows times each input, without SIMD. `out` is `[input][lane]`.
    fn mul_block_scalar(&self, b: usize, xs: &[&[f32]], codebook: &Codebook, out: &mut [f32]) {
        let mut row = vec![0.0; self.cols];
        for lane in 0..LANES {
            self.decode_row(b, lane, codebook, &mut row);
            for (x, out) in xs.iter().zip(out.chunks_exact_mut(LANES)) {
                out[lane] = dot(&row, x);
            }
        }
    }

    /// One block of 32 rows times each input, with NEON or AVX2. `out` is `[input][lane]`.
    ///
    /// # Safety
    /// The CPU must pass [`simd::available`].
    #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
    #[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon,fp16,fhm"))]
    #[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2,fma,f16c"))]
    unsafe fn mul_block(&self, b: usize, xs: &[&[simd::Value]], codebook: &Codebook, out: &mut [f32]) {
        out.fill(0.0);
        let mut parts: Vec<&[simd::Value]> = Vec::with_capacity(xs.len());
        match &self.kind {
            Kind::Trellis { rate } => {
                let (chunks, len) = (self.cols / CHUNK, trellis::block_len(*rate));
                let kernel = match rate {
                    4 => simd::trellis_block::<4>,
                    5 => simd::trellis_block::<5>,
                    6 => simd::trellis_block::<6>,
                    7 => simd::trellis_block::<7>,
                    _ => simd::trellis_block::<8>,
                };
                for c in 0..chunks {
                    parts.clear();
                    parts.extend(xs.iter().map(|x| &x[c * CHUNK..][..CHUNK]));
                    let block = &self.payload[(b * chunks + c) * len..][..len];
                    unsafe { kernel(block, simd::table(codebook), &parts, out) };
                }
                for out in out.chunks_exact_mut(LANES) {
                    for (o, s) in out.iter_mut().zip(&self.scales[b * LANES..]) {
                        *o *= s * trellis::SCALE;
                    }
                }
            }
            Kind::Grouped {
                format, packed_levels, ..
            } => {
                let group = format.group();
                let (groups, len) = (self.cols / group, LANES * group * format.bits() / 8);
                let kernel = match format {
                    Format::Nf3 => simd::grouped_group::<3>,
                    Format::Nf4 => simd::grouped_group::<4>,
                    Format::Nf5 => simd::grouped_group::<5>,
                };
                for g in 0..groups {
                    parts.clear();
                    parts.extend(xs.iter().map(|x| &x[g * group..][..group]));
                    let i = b * groups + g;
                    let block = &self.payload[i * len..][..len];
                    for lane in 0..LANES {
                        let segments = grouped::lane_segments(block, lane, *format);
                        let scale = self.scales[i * LANES + lane];
                        unsafe { kernel(&segments, packed_levels, scale, &parts, lane, out) };
                    }
                }
            }
        }
    }

    /// Fully decoded row-major weights.
    pub fn to_dense(&self, codebook: &Codebook) -> Vec<f32> {
        let mut out = vec![0.0; self.rows * self.cols];
        let mut rows: Vec<&mut [f32]> = out.chunks_exact_mut(self.cols).collect();
        pool::for_each_mut(&mut rows, |r, out| self.decode_row(r / LANES, r % LANES, codebook, out));
        out
    }
}

/// A vector prepared for multiplication.
pub struct Input {
    #[cfg_attr(any(target_arch = "aarch64", target_arch = "x86_64"), allow(dead_code))]
    full: Vec<f32>,
    #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
    half: Option<Vec<simd::Value>>,
}

impl Input {
    pub fn new(x: &[f32]) -> Self {
        Self {
            full: x.to_vec(),
            #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
            // SAFETY: the CPU has the required features.
            half: simd::available().then(|| unsafe { simd::values(x) }),
        }
    }
}

/// Multiply several matrices, each with its own inputs, as one parallel step.
///
/// Returns `[job][input][row]`. Weights are decoded once per job, however many inputs it has.
pub fn mul_all(jobs: &[(&Matrix, Vec<&Input>)], codebook: &Codebook) -> Vec<Vec<Vec<f32>>> {
    // Laid out as [block][input][lane] while computing.
    let mut outputs: Vec<Vec<f32>> = jobs.iter().map(|(m, xs)| vec![0.0; m.rows * xs.len()]).collect();
    let mut tasks = Vec::new();
    for ((m, xs), out) in jobs.iter().zip(&mut outputs) {
        assert!(!xs.is_empty() && xs.iter().all(|x| x.full.len() == m.cols));
        tasks.extend(
            out.chunks_exact_mut(LANES * xs.len())
                .enumerate()
                .map(|(b, out)| (*m, xs, b, out)),
        );
    }
    pool::for_each_mut(&mut tasks, |_, (m, xs, b, out)| {
        #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
        if let Some(half) = xs.iter().map(|x| x.half.as_deref()).collect::<Option<Vec<_>>>() {
            // SAFETY: `half` is only set when the CPU has the required features.
            unsafe { m.mul_block(*b, &half, codebook, out) };
            return;
        }
        let full: Vec<&[f32]> = xs.iter().map(|x| &x.full[..]).collect();
        m.mul_block_scalar(*b, &full, codebook, out);
    });
    if jobs.iter().all(|(_, xs)| xs.len() == 1) {
        return outputs.into_iter().map(|out| vec![out]).collect();
    }
    // To [input][row]. Whole blocks are copied, as going through the elements one by one took a tenth of a prompt's time.
    pool::map(jobs.len(), |job| {
        let (inputs, out) = (jobs[job].1.len(), &outputs[job]);
        let rows = |i: usize| {
            let mut rows = Vec::with_capacity(out.len() / inputs);
            let blocks = out.chunks_exact(LANES * inputs);
            blocks.for_each(|block| rows.extend_from_slice(&block[i * LANES..][..LANES]));
            rows
        };
        (0..inputs).map(rows).collect()
    })
}

pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = [0.0f32; 16];
    let (ac, bc) = (a.chunks_exact(16), b.chunks_exact(16));
    let tail: f32 = ac.remainder().iter().zip(bc.remainder()).map(|(a, b)| a * b).sum();
    for (a, b) in ac.zip(bc) {
        for i in 0..16 {
            acc[i] += a[i] * b[i];
        }
    }
    acc.iter().sum::<f32>() + tail
}

#[cfg(test)]
mod tests {
    use super::*;

    /// NEON and AVX2 give the same bits, also in batches.
    #[test]
    #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
    fn processors_agree() {
        if !simd::available() {
            return;
        }
        // Everything here is computed exactly, so it's the same everywhere.
        let random = |i: u32| i.wrapping_mul(2_654_435_761).rotate_left(13).wrapping_mul(0x9E37_79B9) >> 16;
        let codebook = Codebook::new(&(0..4096).map(|i| random(i) as u8).collect::<Vec<_>>()).unwrap();
        let bytes: Vec<u8> = (0..64 * 1152).map(|i| random(i + 5000) as u8).collect();
        let floats = |n: usize, seed| (0..n as u32).map(move |i| random(i + seed) as f32 / 8192.0 - 4.0);
        let xs: Vec<Input> = (0..3)
            .map(|n| Input::new(&floats(1152, 7000 * n).collect::<Vec<_>>()))
            .collect();
        let mut matrices = Vec::new();
        for rate in 4..=8 {
            let scales = floats(64, 100).collect();
            matrices.push(Matrix::trellis(&bytes[..64 * 1152 * rate / 32], scales, 1152, rate).unwrap());
        }
        for format in [Format::Nf3, Format::Nf4, Format::Nf5] {
            let scales = floats(64 * 1152 / format.group(), 200).collect();
            matrices.push(Matrix::grouped(&bytes[..64 * 1152 * format.bits() / 8], scales, 64, 1152, format).unwrap());
        }
        let hashes = matrices.iter().map(|m| {
            let out = mul_all(&[(m, xs.iter().collect())], &codebook).remove(0);
            for (x, out) in xs.iter().zip(&out) {
                assert_eq!(&mul_all(&[(m, vec![x])], &codebook)[0][0], out);
            }
            let bits = out.iter().flatten().map(|x| x.to_bits());
            bits.fold(0u32, |h, x| (h ^ x).wrapping_mul(16_777_619).rotate_left(5))
        });
        let want = [
            3_233_415_844,
            1_610_346_493,
            2_919_956_573,
            1_703_549_964,
            1_248_792_756,
            3_218_521_426,
            2_371_886_209,
            3_288_512_807,
        ];
        assert_eq!(hashes.collect::<Vec<_>>(), want);
    }

    #[test]
    fn mul_matches_dense() {
        let lut: Vec<u8> = (0..4096u32).map(|i| (i * 37 % 251) as u8).collect();
        let codebook = Codebook::new(&lut).unwrap();
        let bytes: Vec<u8> = (0..64 * 1152u32)
            .map(|i| (i.wrapping_mul(2_654_435_761) >> 24) as u8)
            .collect();
        let scales = |n| (0..n).map(|i| 0.5 + i as f32 / 100.0).collect::<Vec<_>>();
        let mut matrices = Vec::new();
        for rate in 4..=8 {
            matrices.push(Matrix::trellis(&bytes[..64 * 1152 * rate / 32], scales(64), 1152, rate).unwrap());
        }
        for format in [Format::Nf3, Format::Nf4, Format::Nf5] {
            let payload = &bytes[..64 * 1152 * format.bits() / 8];
            matrices.push(Matrix::grouped(payload, scales(64 * 1152 / format.group()), 64, 1152, format).unwrap());
        }
        let x: Vec<f32> = (0..1152).map(|i| (i as f32 * 0.37).sin()).collect();
        for m in matrices {
            let dense = m.to_dense(&codebook);
            // Batches give exactly the same results as single inputs.
            let xs: Vec<Vec<f32>> = (1..4)
                .map(|n| x.iter().map(|x| (x * n as f32).cos()).collect())
                .collect();
            let inputs: Vec<Input> = xs.iter().map(|x| Input::new(x)).collect();
            let batch = mul_all(&[(&m, inputs.iter().collect())], &codebook).remove(0);
            assert_eq!(batch, xs.iter().map(|x| m.mul(x, &codebook)).collect::<Vec<_>>());
            for simd in [false, true] {
                let mut out = vec![0.0; 64];
                if simd {
                    out = m.mul(&x, &codebook);
                } else {
                    out.chunks_mut(32)
                        .enumerate()
                        .for_each(|(b, out)| m.mul_block_scalar(b, &[&x], &codebook, out));
                }
                for (r, o) in out.iter().enumerate() {
                    let products = dense[r * 1152..][..1152]
                        .iter()
                        .zip(&x)
                        .map(|(a, b)| f64::from(*a) * f64::from(*b));
                    let (want, size) = products.fold((0.0, 0.0), |(s, n), p| (s + p, n + p.abs()));
                    // f16 inputs are accurate to about 1 part in 2,000.
                    assert!(
                        (f64::from(*o) - want).abs() < size * 5e-4,
                        "simd {simd} row {r}: {o} vs {want}"
                    );
                }
            }
        }
    }
}

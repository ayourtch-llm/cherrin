//! Syzygy Majorana-1 trellis decoder, mixed-radix Walsh-Hadamard rotation, embedding, and output head.
//!
//! Matches the CPU reference in `SyzygyResearch/llama.cpp-mach` (`ggml-cpu/ops.cpp`), supporting
//! all three tile/row encodings (`HASH`, `VHASH`, `NVFP4`), mixed-radix FWHT (`2^k`, `12*2^k`,
//! `20*2^k`), DCT-II token embeddings, and tiered output heads.

use anyhow::{Context, Result, ensure};
use half::f16;

use crate::{
    gguf::{GgmlType, Gguf},
    matrix::dot,
    pool,
};

pub const KIND_HASH: i32 = 0;
pub const KIND_NVFP4: i32 = 2;
pub const KIND_VHASH: i32 = 3;
pub const DESC_LEN: usize = 8;
pub const TILE: usize = 16;
pub const EMBD_CHUNK: usize = 256;

/// Rows of the radix-12 and radix-20 orthonormal Hadamard factors (bit `c` set = +1).
pub const H12: [u32; 12] = [
    0x00ffd, 0x00554, 0x00c37, 0x00691, 0x000df, 0x00a45, 0x00373, 0x00919, 0x00dc3, 0x00469, 0x0070f, 0x001a5,
];
pub const H20: [u32; 20] = [
    0xffffd, 0x55554, 0x0c3f7, 0xa6951, 0x30cdf, 0x9a645, 0xc307f, 0x69a15, 0x0fd0f, 0xa54a5, 0x33733, 0x99199,
    0xc1fc3, 0x68569, 0xf430f, 0x529a5, 0xdcc33, 0x46699, 0x7f0c3, 0x15a69,
];

const E2M1: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];

/// Checks whether `block` is a valid mixed-radix Hadamard block (`1`, `2^k`, `12*2^k`, or `20*2^k`)
/// that evenly divides `dim`.
pub fn rot_ok(block: usize, dim: usize) -> bool {
    if block == 0 || !dim.is_multiple_of(block) {
        return false;
    }
    if block == 1 {
        return true;
    }
    let radix = if block.is_multiple_of(12) {
        12
    } else if block.is_multiple_of(20) {
        20
    } else {
        1
    };
    (block / radix).is_power_of_two()
}

/// In-place orthonormal mixed-radix Walsh-Hadamard transform over each `block`-element chunk of `x`.
pub fn rot(x: &mut [f32], block: usize) {
    if block <= 1 {
        return;
    }
    debug_assert!(rot_ok(block, x.len()));
    let radix = if block.is_multiple_of(12) {
        12
    } else if block.is_multiple_of(20) {
        20
    } else {
        1
    };
    let p2 = block / radix;
    let scale = (block as f32).sqrt().recip();
    let mut tmp = [0.0f32; 20];
    for chunk in x.chunks_exact_mut(block) {
        for r in 0..radix {
            let y = &mut chunk[r * p2..(r + 1) * p2];
            let mut h = 1;
            while h < p2 {
                for pair in y.chunks_exact_mut(2 * h) {
                    let (a, b) = pair.split_at_mut(h);
                    for (a, b) in a.iter_mut().zip(b) {
                        (*a, *b) = (*a + *b, *a - *b);
                    }
                }
                h *= 2;
            }
        }
        if radix > 1 {
            let mat: &[u32] = if radix == 12 { &H12 } else { &H20 };
            for k in 0..p2 {
                for (a, &row) in mat.iter().enumerate() {
                    let mut acc = 0.0f32;
                    for c in 0..radix {
                        let v = chunk[c * p2 + k];
                        acc += if (row >> c) & 1 != 0 { v } else { -v };
                    }
                    tmp[a] = acc;
                }
                for a in 0..radix {
                    chunk[a * p2 + k] = tmp[a];
                }
            }
        }
        for v in chunk {
            *v *= scale;
        }
    }
}

/// Transpose of [`rot`], for turning stored weight rows back into the unrotated input basis.
pub fn rot_transpose(x: &mut [f32], block: usize) {
    if block <= 1 {
        return;
    }
    debug_assert!(rot_ok(block, x.len()));
    let radix = if block.is_multiple_of(12) {
        12
    } else if block.is_multiple_of(20) {
        20
    } else {
        1
    };
    let p2 = block / radix;
    let scale = (block as f32).sqrt().recip();
    let mut tmp = [0.0f32; 20];
    for chunk in x.chunks_exact_mut(block) {
        if radix > 1 {
            let mat: &[u32] = if radix == 12 { &H12 } else { &H20 };
            for k in 0..p2 {
                for (c, slot) in tmp.iter_mut().enumerate().take(radix) {
                    let mut acc = 0.0f32;
                    for (a, &row) in mat.iter().enumerate() {
                        let v = chunk[a * p2 + k];
                        acc += if (row >> c) & 1 != 0 { v } else { -v };
                    }
                    *slot = acc;
                }
                for (c, &val) in tmp.iter().enumerate().take(radix) {
                    chunk[c * p2 + k] = val;
                }
            }
        }
        for r in 0..radix {
            let y = &mut chunk[r * p2..(r + 1) * p2];
            let mut h = 1;
            while h < p2 {
                for pair in y.chunks_exact_mut(2 * h) {
                    let (a, b) = pair.split_at_mut(h);
                    for (a, b) in a.iter_mut().zip(b) {
                        (*a, *b) = (*a + *b, *a - *b);
                    }
                }
                h *= 2;
            }
        }
        for v in chunk {
            *v *= scale;
        }
    }
}

#[inline]
pub fn sign_bit(bits: &[u8], i: usize) -> f32 {
    if (bits[i >> 3] >> (7 - (i & 7))) & 1 != 0 {
        1.0
    } else {
        -1.0
    }
}

/// OCP FP8 E4M3FN byte to f32.
#[inline]
pub fn e4m3_to_f32(x: u8) -> f32 {
    let ax = x & 0x7F;
    if ax == 0x7F {
        return f32::NAN;
    }
    let e = (ax >> 3) as u32;
    let mt = (ax & 7) as u32;
    let v = if e == 0 {
        mt as f32 * (1.0 / 512.0)
    } else {
        f32::from_bits(((e + 120) << 23) | (mt << 20))
    };
    if x & 0x80 != 0 { -v } else { v }
}

/// Reads a little-endian `u16` at word index `i` from raw `I16` bytes.
#[inline]
fn word(codes: &[u8], i: usize) -> u16 {
    let b = &codes[i * 2..i * 2 + 2];
    u16::from_le_bytes([b[0], b[1]])
}

/// The 16-bit tail-biting trellis state starting at bit `p` of a stream of `n_bits` bits.
#[inline]
fn state_wrap(codes: &[u8], base_word: usize, p: usize, n_bits: usize) -> u32 {
    let mut s = 0u32;
    for k in 0..16 {
        let mut q = p + k;
        if q >= n_bits {
            q -= n_bits;
        }
        let bit = (word(codes, base_word + (q >> 4)) >> (15 - (q & 15))) & 1;
        s = (s << 1) | u32::from(bit);
    }
    s
}

/// Fast 16-bit state read; falls back to `state_wrap` when the 16-bit window wraps around `n_bits`.
#[inline]
fn state_at(codes: &[u8], base_word: usize, p: usize, n_bits: usize) -> u32 {
    if p + 16 > n_bits {
        return state_wrap(codes, base_word, p, n_bits);
    }
    let q = p >> 4;
    let off = (p & 15) as u32;
    if off == 0 {
        return u32::from(word(codes, base_word + q));
    }
    let win = (u32::from(word(codes, base_word + q)) << 16) | u32::from(word(codes, base_word + q + 1));
    (win >> (16 - off)) & 0xFFFF
}

/// Decodes one 16x16 tile (`HASH` or `VHASH`) into `out[256]`, multiplying by `gamma`.
fn decode_tile(desc: &[i32; DESC_LEN], codes: &[u8], lut: &[f32], gamma: f32, tile: usize, out: &mut [f32; 256]) {
    let kind = desc[0];
    let bits = desc[1] as usize;
    let word_off = desc[2] as u32 as usize;
    let lut_off = desc[3] as u32 as usize;
    let a0 = desc[4] as u32;
    let a1 = desc[5] as u32;
    if kind == KIND_VHASH {
        let steps = 64usize;
        let n_bits = steps * bits;
        let base_word = word_off + tile * (n_bits / 16);
        let tab = &lut[lut_off..lut_off + 256];
        for i in 0..steps {
            let s = state_at(codes, base_word, i * bits, n_bits);
            let h = (s.wrapping_mul(a0) >> 16) | (s.wrapping_mul(a1) & 0xFFFF_0000);
            out[4 * i] = tab[(h & 255) as usize] * gamma;
            out[4 * i + 1] = tab[((h >> 8) & 255) as usize] * gamma;
            out[4 * i + 2] = tab[((h >> 16) & 255) as usize] * gamma;
            out[4 * i + 3] = tab[(h >> 24) as usize] * gamma;
        }
    } else {
        let steps = 256usize;
        let n_bits = steps * bits;
        let base_word = word_off + tile * (n_bits / 16);
        let tab = &lut[lut_off..lut_off + 127];
        for (i, slot) in out.iter_mut().enumerate().take(steps) {
            let s = state_at(codes, base_word, i * bits, n_bits);
            let i0 = (s.wrapping_mul(a0) & 0xFFFF) >> 10;
            let i1 = (s.wrapping_mul(a1) & 0xFFFF) >> 10;
            *slot = tab[(i0 + i1) as usize] * gamma;
        }
    }
}

/// Decodes one row `r` of an `NVFP4` matrix (`m x n`) into `out[n]`.
fn decode_nvfp4_row(desc: &[i32; DESC_LEN], codes: &[u8], m: usize, n: usize, r: usize, out: &mut [f32]) {
    let byte_off = (desc[2] as u32 as usize) * 2;
    let q = &codes[byte_off..byte_off + m * n / 2];
    let s = &codes[byte_off + m * n / 2..byte_off + m * n / 2 + m * n / 16];
    let row_base = r * n;
    for (c, o) in out.iter_mut().enumerate() {
        let idx = row_base + c;
        let b = q[idx / 2];
        let nib = if c & 1 != 0 { b >> 4 } else { b & 15 };
        let mag = E2M1[(nib & 7) as usize];
        let v = if nib & 8 != 0 { -mag } else { mag };
        *o = v * e4m3_to_f32(s[idx / 16]);
    }
}

/// One Syzygy trellis weight tensor (a single matrix, or a stack of `n_exp * n_part` matrices).
pub struct TrellisWeight<'a> {
    pub codes: &'a [u8],
    pub desc: Vec<[i32; DESC_LEN]>,
    /// Widened f16 gamma values: `[n_mat][m/16 + n/16]`.
    pub gamma: Vec<f32>,
    /// Raw f16 gamma bytes (for direct GPU upload).
    pub gamma_raw: &'a [u8],
    /// Packed sign bits: `[n_mat][(n + m) / 8]` (`su` of `n/8` bytes, then `sv` of `m/8` bytes).
    pub signs: &'a [u8],
    /// Per-matrix scalar scale: `[n_mat]`.
    pub scale: Vec<f32>,
    /// Optional row-block scales `[m][rbs_groups]` (only on output tiers).
    pub rbs: Option<(Vec<f32>, usize)>,
    /// Optional per-expert input+output channel scales `[n_exp][n + n_part * m]`.
    pub io_scale: Option<Vec<f32>>,
    pub rows_per_part: usize,
    pub cols: usize,
    pub n_part: usize,
    pub n_exp: usize,
    pub rot_in: usize,
    pub rot_out: usize,
}

impl<'a> TrellisWeight<'a> {
    pub fn load(
        g: &'a Gguf,
        base: &str,
        sfx: &str,
        rows_all: usize,
        cols: usize,
        n_exp: usize,
        (rot_in, rot_out): (usize, usize),
    ) -> Result<Self> {
        let get = |kind: &str| g.tensor(&format!("{base}.{kind}{sfx}"));
        let (codes_info, codes) = get("trellis_codes")?;
        ensure!(
            codes_info.dtype == GgmlType::I16,
            "{base}.trellis_codes{sfx}: expected I16"
        );
        let desc_raw = g.i32s(&format!("{base}.trellis_desc{sfx}"))?;
        ensure!(
            desc_raw.len().is_multiple_of(DESC_LEN) && !desc_raw.is_empty(),
            "{base}.trellis_desc{sfx}: bad length"
        );
        let n_mat = desc_raw.len() / DESC_LEN;
        ensure!(
            n_mat.is_multiple_of(n_exp),
            "{base}: {n_mat} matrices for {n_exp} experts"
        );
        let n_part = n_mat / n_exp;
        ensure!(
            rows_all.is_multiple_of(n_part) && cols.is_multiple_of(TILE),
            "{base}: bad shape {rows_all}x{cols} with {n_part} parts"
        );
        let rows_per_part = rows_all / n_part;
        ensure!(
            rows_per_part.is_multiple_of(TILE) && rows_per_part > 0,
            "{base}: rows_per_part {rows_per_part} must be a multiple of {TILE}"
        );
        ensure!(
            rot_ok(rot_in, cols) && rot_ok(rot_out, rows_per_part),
            "{base}: invalid rotations ({rot_in}, {rot_out}) for {rows_per_part}x{cols}"
        );
        let desc: Vec<[i32; DESC_LEN]> = desc_raw
            .chunks_exact(DESC_LEN)
            .map(|c| c.try_into().expect("DESC_LEN"))
            .collect();
        for d in &desc {
            ensure!(
                matches!(d[0], KIND_HASH | KIND_NVFP4 | KIND_VHASH),
                "{base}: unsupported trellis kind {}",
                d[0]
            );
        }
        let (gamma_info, gamma_raw) = get("trellis_gamma")?;
        ensure!(
            gamma_info.dtype == GgmlType::F16,
            "{base}.trellis_gamma{sfx}: expected F16"
        );
        let gamma = g.floats(&format!("{base}.trellis_gamma{sfx}"))?;
        ensure!(
            gamma.len() == n_mat * (rows_per_part / TILE + cols / TILE),
            "{base}: gamma length mismatch"
        );
        let (signs_info, signs) = get("trellis_signs")?;
        ensure!(
            signs_info.dtype == GgmlType::I8,
            "{base}.trellis_signs{sfx}: expected I8"
        );
        ensure!(
            signs.len() == n_mat * ((cols + rows_per_part) / 8),
            "{base}: signs length mismatch"
        );
        let scale = g.floats(&format!("{base}.trellis_scale{sfx}"))?;
        ensure!(scale.len() == n_mat, "{base}: scale length mismatch");

        let rbs_name = format!("{base}.trellis_rbs{sfx}");
        let rbs = if g.contains(&rbs_name) {
            let (info, _) = g.tensor(&rbs_name)?;
            ensure!(
                info.dims.len() == 2 && info.dims[1] == rows_per_part && cols.is_multiple_of(info.dims[0]),
                "{rbs_name}: unexpected shape {:?}",
                info.dims
            );
            let groups = info.dims[0];
            ensure!(
                (cols / groups).is_multiple_of(TILE),
                "{rbs_name}: group width must be a multiple of {TILE}"
            );
            Some((g.floats(&rbs_name)?, groups))
        } else {
            None
        };

        let io_name = format!("{base}.trellis_io_scale{sfx}");
        let io_scale = if g.contains(&io_name) {
            let vals = g.floats(&io_name)?;
            ensure!(
                vals.len() == n_exp * (cols + rows_all),
                "{io_name}: unexpected length {}",
                vals.len()
            );
            Some(vals)
        } else {
            None
        };

        Ok(Self {
            codes,
            desc,
            gamma,
            gamma_raw,
            signs,
            scale,
            rbs,
            io_scale,
            rows_per_part,
            cols,
            n_part,
            n_exp,
            rot_in,
            rot_out,
        })
    }

    /// Decodes a single row `r` of a dense (`n_part == 1`, `n_exp == 1`, `rot_out == 1`) trellis weight.
    pub fn decode_row(&self, r: usize, lut: &[f32], out: &mut [f32]) -> Result<()> {
        ensure!(
            self.n_part == 1 && self.n_exp == 1 && self.rot_out <= 1 && self.io_scale.is_none(),
            "decode_row expects a single unrotated-output trellis matrix"
        );
        let (m, n) = (self.rows_per_part, self.cols);
        let (mb, nb) = (m / TILE, n / TILE);
        let d = &self.desc[0];
        let sc = self.scale[0];
        if d[0] == KIND_NVFP4 {
            decode_nvfp4_row(d, self.codes, m, n, r, out);
            for v in out.iter_mut() {
                *v *= sc;
            }
            return Ok(());
        }
        let a = r / TILE;
        let i = r % TILE;
        let su = &self.signs[..n / 8];
        let sv = &self.signs[n / 8..(n + m) / 8];
        let row_sc = sc * sign_bit(sv, r);
        let mut tile = [0.0f32; 256];
        for b in 0..nb {
            let s = a + b;
            let wv = if d[6] == 1 {
                b
            } else if s < nb {
                mb + nb - 1 - s
            } else {
                mb + nb - 2 - s
            };
            decode_tile(d, self.codes, lut, self.gamma[wv], a * nb + b, &mut tile);
            let mut f = row_sc;
            if let Some((rbs, groups)) = &self.rbs {
                let gw = n / *groups;
                f *= rbs[r * *groups + (b * TILE) / gw];
            }
            for j in 0..TILE {
                out[b * TILE + j] = tile[i * TILE + j] * f;
            }
        }
        rot_transpose(out, self.rot_in);
        for (c, v) in out.iter_mut().enumerate() {
            *v *= sign_bit(su, c);
        }
        Ok(())
    }

    pub fn rows_total(&self) -> usize {
        self.rows_per_part * self.n_part
    }

    /// Multiplies expert `expert` (0 for non-MoE weights) by each input vector in `xs`.
    /// Returns `[input][rows_total]` with parts concatenated.
    pub fn mul_expert(&self, expert: usize, xs: &[&[f32]], lut: &[f32]) -> Vec<Vec<f32>> {
        let m = self.rows_per_part;
        let n = self.cols;
        let mb = m / TILE;
        let nb = n / TILE;
        let sign_stride = (n + m) / 8;
        let gamma_stride = mb + nb;
        let io = self
            .io_scale
            .as_deref()
            .map(|all| &all[expert * (n + m * self.n_part)..][..n + m * self.n_part]);
        let mut out = vec![vec![0.0f32; m * self.n_part]; xs.len()];

        for p in 0..self.n_part {
            let im = expert * self.n_part + p;
            let d = &self.desc[im];
            let su = &self.signs[im * sign_stride..im * sign_stride + n / 8];
            let sv = &self.signs[im * sign_stride + n / 8..im * sign_stride + sign_stride];
            let g = &self.gamma[im * gamma_stride..im * gamma_stride + gamma_stride];
            let sc = self.scale[im];

            // Phase 1: input scales, signs, and input FWHT.
            let xrs: Vec<Vec<f32>> = xs
                .iter()
                .map(|x| {
                    let mut xr: Vec<f32> = match io {
                        Some(si) => x.iter().zip(si).map(|(v, s)| v * s).collect(),
                        None => x.to_vec(),
                    };
                    if d[0] != KIND_NVFP4 {
                        for (c, v) in xr.iter_mut().enumerate() {
                            *v *= sign_bit(su, c);
                        }
                        rot(&mut xr, self.rot_in);
                    }
                    xr
                })
                .collect();

            // Phase 2: tiled matrix product in parallel over 16-row strips.
            let mut strips: Vec<Vec<f32>> = vec![vec![0.0f32; TILE * xs.len()]; mb];
            pool::for_each_mut(&mut strips, |a, strip| {
                if d[0] == KIND_NVFP4 {
                    let mut row = vec![0.0f32; n];
                    for i in 0..TILE {
                        decode_nvfp4_row(d, self.codes, m, n, a * TILE + i, &mut row);
                        for (k, xr) in xrs.iter().enumerate() {
                            strip[k * TILE + i] = dot(&row, xr);
                        }
                    }
                    return;
                }
                let mut tile = [0.0f32; 256];
                for b in 0..nb {
                    let s = a + b;
                    let wv = if d[6] == 1 {
                        b
                    } else if s < nb {
                        mb + nb - 1 - s
                    } else {
                        mb + nb - 2 - s
                    };
                    decode_tile(d, self.codes, lut, g[wv], a * nb + b, &mut tile);
                    if let Some((rbs, groups)) = &self.rbs {
                        let gw = n / *groups;
                        let col_group = (b * TILE) / gw;
                        for i in 0..TILE {
                            let f = rbs[(a * TILE + i) * *groups + col_group];
                            for j in 0..TILE {
                                tile[i * TILE + j] *= f;
                            }
                        }
                    }
                    for (k, xr) in xrs.iter().enumerate() {
                        let x_blk = &xr[b * TILE..b * TILE + TILE];
                        let z_blk = &mut strip[k * TILE..k * TILE + TILE];
                        for i in 0..TILE {
                            let mut acc = 0.0f32;
                            for j in 0..TILE {
                                acc += tile[i * TILE + j] * x_blk[j];
                            }
                            z_blk[i] += acc;
                        }
                    }
                }
            });

            // Phase 3: assemble z per input, apply output FWHT, sv, scale, and io output scales.
            for (k, out_k) in out.iter_mut().enumerate() {
                let dst = &mut out_k[p * m..(p + 1) * m];
                for a in 0..mb {
                    dst[a * TILE..(a + 1) * TILE].copy_from_slice(&strips[a][k * TILE..(k + 1) * TILE]);
                }
                if d[0] == KIND_NVFP4 {
                    for v in dst.iter_mut() {
                        *v *= sc;
                    }
                } else {
                    rot(dst, self.rot_out);
                    for (r, v) in dst.iter_mut().enumerate() {
                        *v = sc * *v * sign_bit(sv, r);
                    }
                }
                if let Some(so) = io {
                    let out_sc = &so[n + p * m..n + (p + 1) * m];
                    for (v, &s) in dst.iter_mut().zip(out_sc) {
                        *v *= s;
                    }
                }
            }
        }
        out
    }

    pub fn mul(&self, xs: &[&[f32]], lut: &[f32]) -> Vec<Vec<f32>> {
        self.mul_expert(0, xs, lut)
    }

    /// Decodes a single-expert, single-part weight into an unrotated row-major `[rows, cols]` f32 matrix.
    /// Used for tiny projections (such as the 32x2304 dynamic convolution tap projections) on the GPU.
    pub fn to_dense(&self, lut: &[f32]) -> Result<Vec<f32>> {
        ensure!(self.n_exp == 1 && self.n_part == 1, "to_dense expects a single matrix");
        let (m, n) = (self.rows_per_part, self.cols);
        let (mb, nb) = (m / TILE, n / TILE);
        let d = &self.desc[0];
        let sc = self.scale[0];
        let mut dense = vec![0.0f32; m * n];
        if d[0] == KIND_NVFP4 {
            for r in 0..m {
                decode_nvfp4_row(d, self.codes, m, n, r, &mut dense[r * n..(r + 1) * n]);
                for v in &mut dense[r * n..(r + 1) * n] {
                    *v *= sc;
                }
            }
        } else {
            let su = &self.signs[..n / 8];
            let sv = &self.signs[n / 8..(n + m) / 8];
            let mut tile = [0.0f32; 256];
            for a in 0..mb {
                for b in 0..nb {
                    let s = a + b;
                    let wv = if d[6] == 1 {
                        b
                    } else if s < nb {
                        mb + nb - 1 - s
                    } else {
                        mb + nb - 2 - s
                    };
                    decode_tile(d, self.codes, lut, self.gamma[wv], a * nb + b, &mut tile);
                    if let Some((rbs, groups)) = &self.rbs {
                        let gw = n / *groups;
                        let col_group = (b * TILE) / gw;
                        for i in 0..TILE {
                            let f = rbs[(a * TILE + i) * *groups + col_group];
                            for j in 0..TILE {
                                tile[i * TILE + j] *= f;
                            }
                        }
                    }
                    for i in 0..TILE {
                        let row = a * TILE + i;
                        dense[row * n + b * TILE..row * n + (b + 1) * TILE]
                            .copy_from_slice(&tile[i * TILE..(i + 1) * TILE]);
                    }
                }
            }
            let mut col = vec![0.0f32; m];
            for c in 0..n {
                for r in 0..m {
                    col[r] = dense[r * n + c];
                }
                rot(&mut col, self.rot_out);
                for r in 0..m {
                    dense[r * n + c] = sc * col[r] * sign_bit(sv, r);
                }
            }
            for r in 0..m {
                let row = &mut dense[r * n..(r + 1) * n];
                rot_transpose(row, self.rot_in);
                for (c, v) in row.iter_mut().enumerate() {
                    *v *= sign_bit(su, c);
                }
            }
        }
        if let Some(io) = &self.io_scale {
            for r in 0..m {
                let so = io[n + r];
                for c in 0..n {
                    dense[r * n + c] *= io[c] * so;
                }
            }
        }
        Ok(dense)
    }
}

/// Majorana-1 trellis + DCT-II token embedding table.
pub struct MajoranaEmbedding<'a> {
    pub codes: &'a [u8],
    /// `[n_rows * 2]`: `(word_offset, desc_index)` per token.
    pub rows: Vec<i32>,
    pub desc: Vec<[i32; DESC_LEN]>,
    pub scale: Vec<f32>,
    pub scale_raw: &'a [u8],
    pub signs: &'a [u8],
    pub lut: Vec<f32>,
    pub lut_raw: &'a [u8],
    pub dim: usize,
    pub n_rows: usize,
    /// Precomputed `[n_chunk][n_chunk]` orthonormal DCT-II matrix.
    dct: Vec<f32>,
}

impl<'a> MajoranaEmbedding<'a> {
    pub fn load(g: &'a Gguf, dim: usize) -> Result<Self> {
        let (codes_info, codes) = g.tensor("token_embd.trellis_codes")?;
        ensure!(
            codes_info.dtype == GgmlType::I16,
            "token_embd.trellis_codes: expected I16"
        );
        let rows = g.i32s("token_embd.trellis_rows")?;
        ensure!(rows.len().is_multiple_of(2), "token_embd.trellis_rows: bad length");
        let n_rows = rows.len() / 2;
        let desc_raw = g.i32s("token_embd.trellis_desc")?;
        ensure!(
            desc_raw.len().is_multiple_of(DESC_LEN),
            "token_embd.trellis_desc: bad length"
        );
        let desc: Vec<[i32; DESC_LEN]> = desc_raw
            .chunks_exact(DESC_LEN)
            .map(|c| c.try_into().expect("DESC_LEN"))
            .collect();
        for d in &desc {
            ensure!(d[0] == KIND_HASH, "token_embd: expected KIND_HASH, got {}", d[0]);
            ensure!(
                (EMBD_CHUNK * d[1] as usize).is_multiple_of(16),
                "token_embd: chunk * bits must be a multiple of 16"
            );
        }
        let (scale_info, scale_raw) = g.tensor("token_embd.trellis_scale")?;
        ensure!(
            scale_info.dtype == GgmlType::F16,
            "token_embd.trellis_scale: expected F16"
        );
        let scale = g.floats("token_embd.trellis_scale")?;
        ensure!(scale.len() == n_rows, "token_embd.trellis_scale: length mismatch");
        let (signs_info, signs) = g.tensor("token_embd.trellis_signs")?;
        ensure!(
            signs_info.dtype == GgmlType::I8 && signs.len() * 8 == dim,
            "token_embd.trellis_signs: bad shape"
        );
        let (lut_info, lut_raw) = g.tensor("token_embd.trellis_lut")?;
        ensure!(lut_info.dtype == GgmlType::F16, "token_embd.trellis_lut: expected F16");
        let lut = g.floats("token_embd.trellis_lut")?;
        ensure!(
            dim.is_multiple_of(EMBD_CHUNK),
            "embedding dim {dim} not divisible by {EMBD_CHUNK}"
        );
        let n_chunk = dim / EMBD_CHUNK;
        let mut dct = vec![0.0f32; n_chunk * n_chunk];
        for k in 0..n_chunk {
            let ck = if k == 0 {
                (1.0f64 / n_chunk as f64).sqrt()
            } else {
                (2.0f64 / n_chunk as f64).sqrt()
            };
            for i in 0..n_chunk {
                dct[k * n_chunk + i] =
                    (ck * (std::f64::consts::PI * k as f64 * (i as f64 + 0.5) / n_chunk as f64).cos()) as f32;
            }
        }
        Ok(Self {
            codes,
            rows,
            desc,
            scale,
            scale_raw,
            signs,
            lut,
            lut_raw,
            dim,
            n_rows,
            dct,
        })
    }

    pub fn get(&self, token: u32) -> Result<Vec<f32>> {
        let v = token as usize;
        ensure!(v < self.n_rows, "token {v} out of range (vocab {})", self.n_rows);
        let word_off = self.rows[2 * v] as u32 as usize;
        let di = self.rows[2 * v + 1] as usize;
        let d = &self.desc[di];
        let bits = d[1] as usize;
        let n_bits = EMBD_CHUNK * bits;
        let chunk_words = n_bits / 16;
        let tab = &self.lut[d[3] as u32 as usize..];
        let a0 = d[4] as u32;
        let a1 = d[5] as u32;
        let rs = self.scale[v];
        let n_chunk = self.dim / EMBD_CHUNK;

        let mut hat = vec![0.0f32; self.dim];
        for c in 0..n_chunk {
            let base_word = word_off + c * chunk_words;
            for i in 0..EMBD_CHUNK {
                let st = state_at(self.codes, base_word, i * bits, n_bits);
                let i0 = (st.wrapping_mul(a0) & 0xFFFF) >> 10;
                let i1 = (st.wrapping_mul(a1) & 0xFFFF) >> 10;
                hat[c * EMBD_CHUNK + i] = tab[(i0 + i1) as usize] * rs;
            }
        }

        let mut y = vec![0.0f32; self.dim];
        for j in 0..n_chunk {
            for i in 0..EMBD_CHUNK {
                let mut acc = 0.0f32;
                for k in 0..n_chunk {
                    acc += self.dct[k * n_chunk + j] * hat[k * EMBD_CHUNK + i];
                }
                y[j * EMBD_CHUNK + i] = acc;
            }
        }
        rot(&mut y, EMBD_CHUNK);
        for (c, val) in y.iter_mut().enumerate() {
            *val *= sign_bit(self.signs, c);
        }
        Ok(y)
    }
}

/// Majorana-1 tiered trellis output head (`_0`, `_1`, `_2`, `rs`, `dense`, `idx`).
pub struct MajoranaHead<'a> {
    pub tiers: Vec<TrellisWeight<'a>>,
    pub rs: Vec<f32>,
    /// Unquantized dense rows for special tokens `[n_dense][dim]`.
    pub dense: Vec<f32>,
    /// Gather index per vocabulary token (length `vocab_unpadded`).
    pub row_of_token: Vec<u32>,
    pub dim: usize,
}

impl<'a> MajoranaHead<'a> {
    pub fn load(g: &'a Gguf, dim: usize, vocab_unpadded: usize, rot_in: usize, rot_out: usize) -> Result<Self> {
        let mut tiers = Vec::new();
        for tier in 0.. {
            let sfx = format!("_{tier}");
            if !g.contains(&format!("output.trellis_desc{sfx}")) {
                break;
            }
            let (gamma_info, _) = g.tensor(&format!("output.trellis_gamma{sfx}"))?;
            let rows = (gamma_info.dims[0] - dim / TILE) * TILE;
            tiers.push(TrellisWeight::load(g, "output", &sfx, rows, dim, 1, (rot_in, rot_out))?);
        }
        ensure!(!tiers.is_empty(), "output: no trellis tiers found");
        let n_trellis: usize = tiers.iter().map(TrellisWeight::rows_total).sum();
        let rs = g.floats("output.trellis_rs")?;
        ensure!(rs.len() == n_trellis, "output.trellis_rs length mismatch");
        let dense = if g.contains("output.trellis_dense") {
            g.floats("output.trellis_dense")?
        } else {
            Vec::new()
        };
        let n_head = n_trellis + dense.len() / dim;
        let idx_raw = g.i32s("output.trellis_idx")?;
        ensure!(
            idx_raw.len() >= vocab_unpadded,
            "output.trellis_idx shorter than unpadded vocab {vocab_unpadded}"
        );
        let mut row_of_token = Vec::with_capacity(vocab_unpadded);
        for &v in &idx_raw[..vocab_unpadded] {
            ensure!(
                v >= 0 && (v as usize) <= n_head,
                "output.trellis_idx value {v} out of range"
            );
            row_of_token.push(v as u32);
        }
        Ok(Self {
            tiers,
            rs,
            dense,
            row_of_token,
            dim,
        })
    }

    pub fn logits(&self, xs: &[Vec<f32>], lut: &[f32]) -> Vec<Vec<f32>> {
        let refs: Vec<&[f32]> = xs.iter().map(Vec::as_slice).collect();
        let tier_outs: Vec<Vec<Vec<f32>>> = self.tiers.iter().map(|t| t.mul(&refs, lut)).collect();
        let n_dense = self.dense.len() / self.dim;
        pool::map_nested(xs.len(), |t| {
            let mut rows = Vec::with_capacity(self.rs.len() + n_dense + 1);
            for tier in &tier_outs {
                rows.extend_from_slice(&tier[t]);
            }
            for (v, &s) in rows.iter_mut().zip(&self.rs) {
                *v *= s;
            }
            rows.extend(self.dense.chunks_exact(self.dim).map(|w| dot(w, &xs[t])));
            // Trailing zero row for padded/unused indices.
            rows.push(0.0);
            let mut out = vec![0.0f32; self.row_of_token.len()];
            pool::for_each_chunk_mut(&mut out, 16384, |start, out| {
                for (o, &r) in out.iter_mut().zip(&self.row_of_token[start..]) {
                    *o = rows[r as usize];
                }
            });
            out
        })
    }

    /// Packs the subset of head rows for `token_ids` into `Format::Nf4` (32-row interleaved blocks) for fast
    /// speculative draft scoring. Returns `(payload, scales, padded_rows)`.
    pub fn pack_draft_nf4(&self, token_ids: &[u32], lut: &[f32]) -> Result<(Vec<u8>, Vec<f32>, usize)> {
        use crate::{grouped::Format, trellis::LANES};
        let dim = self.dim;
        let group = Format::Nf4.group();
        ensure!(dim.is_multiple_of(group), "head dim {dim} not divisible by {group}");
        let n_trellis: usize = self.tiers.iter().map(TrellisWeight::rows_total).sum();
        let n_dense = self.dense.len() / dim;
        let total_head = n_trellis + n_dense;
        let mut tier_starts = Vec::with_capacity(self.tiers.len());
        let mut off = 0usize;
        for t in &self.tiers {
            tier_starts.push(off);
            off += t.rows_total();
        }

        let padded_rows = token_ids.len().next_multiple_of(LANES);
        let row_blocks = padded_rows / LANES;
        let groups = dim / group;
        let block_bytes = LANES * group / 2;
        let mut payload = vec![0u8; row_blocks * groups * block_bytes];
        let mut scales = vec![0.0f32; row_blocks * groups * LANES];

        let levels = Format::Nf4.levels();
        let max_level = levels[15];
        let mut midpoints = [0.0f32; 15];
        for k in 0..15 {
            midpoints[k] = 0.5 * (levels[k] + levels[k + 1]);
        }

        let pay_stride = groups * block_bytes;
        let sc_stride = groups * LANES;
        let pay_chunks: Vec<&mut [u8]> = payload.chunks_exact_mut(pay_stride).collect();
        let sc_chunks: Vec<&mut [f32]> = scales.chunks_exact_mut(sc_stride).collect();
        let mut pairs: Vec<(&mut [u8], &mut [f32])> = pay_chunks.into_iter().zip(sc_chunks).collect();
        let err = std::sync::atomic::AtomicBool::new(false);

        pool::for_each_mut(&mut pairs, |rb, (pay_rb, sc_rb)| {
            let mut row = vec![0.0f32; dim];
            let mut packed = [0u8; 64];
            for lane in 0..LANES {
                let idx = rb * LANES + lane;
                if idx >= token_ids.len() {
                    continue;
                }
                let tok = token_ids[idx] as usize;
                let Some(&head_row) = self.row_of_token.get(tok) else {
                    err.store(true, std::sync::atomic::Ordering::Relaxed);
                    return;
                };
                let hr = head_row as usize;
                if hr >= total_head {
                    err.store(true, std::sync::atomic::Ordering::Relaxed);
                    return;
                }
                if hr < n_trellis {
                    let t_idx = tier_starts.partition_point(|&s| s <= hr) - 1;
                    let local_r = hr - tier_starts[t_idx];
                    if self.tiers[t_idx].decode_row(local_r, lut, &mut row).is_err() {
                        err.store(true, std::sync::atomic::Ordering::Relaxed);
                        return;
                    }
                    let rs = self.rs[hr];
                    for v in &mut row {
                        *v *= rs;
                    }
                } else {
                    row.copy_from_slice(&self.dense[(hr - n_trellis) * dim..(hr - n_trellis + 1) * dim]);
                }

                for g in 0..groups {
                    let grp = &row[g * group..(g + 1) * group];
                    let max_abs = grp.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
                    let scale = if max_abs > 0.0 { max_abs / max_level } else { 0.0 };
                    sc_rb[g * LANES + lane] = scale;
                    let inv = if scale > 0.0 { 1.0 / scale } else { 0.0 };
                    packed.fill(0);
                    for (n, &v) in grp.iter().enumerate() {
                        let q = v * inv;
                        let mut lo = 0usize;
                        let mut hi = 15usize;
                        while lo < hi {
                            let mid = (lo + hi) >> 1;
                            if q > midpoints[mid] {
                                lo = mid + 1;
                            } else {
                                hi = mid;
                            }
                        }
                        packed[n >> 1] |= (lo as u8) << ((n & 1) * 4);
                    }
                    let blk = &mut pay_rb[g * block_bytes..(g + 1) * block_bytes];
                    for seg in 0..4 {
                        blk[seg * LANES * 16 + lane * 16..][..16].copy_from_slice(&packed[seg * 16..(seg + 1) * 16]);
                    }
                }
            }
        });
        ensure!(
            !err.load(std::sync::atomic::Ordering::Relaxed),
            "draft token maps outside Majorana head"
        );
        Ok((payload, scales, padded_rows))
    }
}

/// Shared lookup table for all Majorana-1 trellis weights (`output.trellis_lut`).
pub fn load_lut(g: &Gguf) -> Result<(Vec<f32>, &[u8])> {
    let (info, raw) = g.tensor("output.trellis_lut")?;
    ensure!(info.dtype == GgmlType::F16, "output.trellis_lut: expected F16");
    let lut: Vec<f32> = raw
        .chunks_exact(2)
        .map(|b| f16::from_le_bytes([b[0], b[1]]).to_f32())
        .collect();
    Ok((lut, raw))
}

/// Validates and fetches `(rot_in, rot_out)` for a named Majorana weight tensor.
pub fn rot_for(rots: &std::collections::HashMap<String, (usize, usize)>, name: &str) -> Result<(usize, usize)> {
    rots.get(name)
        .copied()
        .with_context(|| format!("missing trellis rotation metadata for {name}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mixed_radix_fwht_is_orthonormal() {
        for block in [1, 16, 32, 256, 384, 640, 768, 1024, 3072] {
            assert!(rot_ok(block, block * 2));
            let a: Vec<f32> = (0..block * 2).map(|i| (i as f32 * 0.37).sin()).collect();
            let b: Vec<f32> = (0..block * 2).map(|i| (i as f32 * 0.71).cos()).collect();
            let orig_dot: f32 = a.iter().zip(&b).map(|(x, y)| x * y).sum();
            let (mut ra, mut rb) = (a.clone(), b.clone());
            rot(&mut ra, block);
            rot(&mut rb, block);
            let rot_dot: f32 = ra.iter().zip(&rb).map(|(x, y)| x * y).sum();
            assert!(
                (orig_dot - rot_dot).abs() < 1e-3,
                "block {block}: {orig_dot} vs {rot_dot}"
            );
            let mut back = ra.clone();
            rot_transpose(&mut back, block);
            for (x, y) in a.iter().zip(&back) {
                assert!((x - y).abs() < 1e-4, "block {block} inverse mismatch: {x} vs {y}");
            }
        }
        assert!(!rot_ok(0, 256));
        assert!(rot_ok(24, 48));
        assert!(!rot_ok(28, 56));
    }

    #[test]
    fn e4m3_values_match_spec() {
        assert_eq!(e4m3_to_f32(0x00), 0.0);
        assert_eq!(e4m3_to_f32(0x38), 1.0); // exp=7 (bias 7), mt=0 -> 1.0
        assert_eq!(e4m3_to_f32(0xB8), -1.0);
        assert_eq!(e4m3_to_f32(0x40), 2.0); // exp=8, mt=0 -> 2.0
        assert_eq!(e4m3_to_f32(0x01), 1.0 / 512.0); // smallest subnormal
        assert_eq!(e4m3_to_f32(0x7E), 448.0); // largest finite E4M3FN
        assert!(e4m3_to_f32(0x7F).is_nan());
    }

    #[test]
    fn trellis_state_wraps_tail_biting() {
        // 32 bits = 2 u16 words: 0xABCD, 0x1234
        let codes = [0xCD, 0xAB, 0x34, 0x12];
        assert_eq!(state_at(&codes, 0, 0, 32), 0xABCD);
        assert_eq!(state_at(&codes, 0, 16, 32), 0x1234);
        assert_eq!(state_at(&codes, 0, 8, 32), 0xCD12);
        // Wrapping around 32 bits: starts at bit 24 (0x34), wraps to bit 0 (0xAB).
        assert_eq!(state_at(&codes, 0, 24, 32), 0x34AB);
    }

    #[test]
    fn decode_tile_hash_and_vhash() {
        let mut lut = vec![0.0f32; 256];
        for (i, v) in lut.iter_mut().enumerate() {
            *v = (i as f32 - 63.0) * 0.1;
        }
        // 2-bit HASH tile: 256*2 = 512 bits = 32 u16 words = 64 bytes.
        let codes: Vec<u8> = (0..64u8).map(|i| i.wrapping_mul(37)).collect();
        let desc = [KIND_HASH, 2, 0, 0, 40503, 26543, 0, 0];
        let mut out = [0.0f32; 256];
        decode_tile(&desc, &codes, &lut, 1.5, 0, &mut out);
        // Spot-check element 0 against direct formula.
        let s0 = u32::from(u16::from_le_bytes([codes[0], codes[1]]));
        let i0 = (s0.wrapping_mul(40503) & 0xFFFF) >> 10;
        let i1 = (s0.wrapping_mul(26543) & 0xFFFF) >> 10;
        assert_eq!(out[0], lut[(i0 + i1) as usize] * 1.5);

        // 4-bit VHASH tile: 64*4 = 256 bits = 16 u16 words = 32 bytes.
        let vdesc = [KIND_VHASH, 4, 0, 0, 0x9E37_79B1u32 as i32, 0x85EB_CA77u32 as i32, 0, 0];
        decode_tile(&vdesc, &codes[..32], &lut, 0.5, 0, &mut out);
        let h0 = (s0.wrapping_mul(0x9E37_79B1) >> 16) | (s0.wrapping_mul(0x85EB_CA77) & 0xFFFF_0000);
        assert_eq!(out[0], lut[(h0 & 255) as usize] * 0.5);
        assert_eq!(out[3], lut[(h0 >> 24) as usize] * 0.5);
    }

    #[test]
    fn decode_row_and_pack_draft_nf4_match_dense() {
        use crate::{
            grouped::{Format, decode_lane},
            trellis::LANES,
        };
        let (m, n) = (32usize, 128usize);
        let (mb, nb) = (m / TILE, n / TILE);
        let mut lut = vec![0.0f32; 127];
        for (i, v) in lut.iter_mut().enumerate() {
            *v = (i as f32 - 63.0) * 0.05;
        }
        // 2-bit HASH: 256*2/8 = 64 bytes per tile.
        let codes: Vec<u8> = (0..mb * nb * 64)
            .map(|i| (i.wrapping_mul(53) ^ (i >> 3)) as u8)
            .collect();
        let gamma = vec![1.25f32; mb + nb];
        let signs: Vec<u8> = (0..(n + m) / 8).map(|i| (i * 19 + 7) as u8).collect();
        let tw = TrellisWeight {
            codes: &codes,
            desc: vec![[KIND_HASH, 2, 0, 0, 40503, 26543, 1, 0]],
            gamma,
            gamma_raw: &[],
            signs: &signs,
            scale: vec![0.75],
            rbs: None,
            io_scale: None,
            rows_per_part: m,
            cols: n,
            n_part: 1,
            n_exp: 1,
            rot_in: 128,
            rot_out: 1,
        };
        let dense = tw.to_dense(&lut).unwrap();
        let mut row = vec![0.0f32; n];
        for r in 0..m {
            tw.decode_row(r, &lut, &mut row).unwrap();
            for (c, (&got, &want)) in row.iter().zip(&dense[r * n..(r + 1) * n]).enumerate() {
                assert!((got - want).abs() < 1e-5, "row {r} col {c}: {got} vs {want}");
            }
        }
        // Build a synthetic head with 32 trellis rows + 2 dense rows, and pack 34 tokens into NF4.
        let rs: Vec<f32> = (0..m).map(|r| 0.5 + r as f32 * 0.02).collect();
        let dense_special: Vec<f32> = (0..2 * n).map(|i| ((i as f32) * 0.13).sin()).collect();
        let row_of_token: Vec<u32> = (0..(m + 2) as u32).rev().collect();
        let head = MajoranaHead {
            tiers: vec![tw],
            rs: rs.clone(),
            dense: dense_special.clone(),
            row_of_token: row_of_token.clone(),
            dim: n,
        };
        let token_ids: Vec<u32> = (0..(m + 2) as u32).collect();
        let (payload, scales, padded_rows) = head.pack_draft_nf4(&token_ids, &lut).unwrap();
        assert_eq!(padded_rows, 64);
        let levels = Format::Nf4.levels();
        let block_bytes = LANES * Format::Nf4.group() / 2;
        let mut decoded = vec![0.0f32; n];
        for (idx, &tok) in token_ids.iter().enumerate() {
            let rb = idx / LANES;
            let lane = idx % LANES;
            decode_lane(
                &payload[rb * block_bytes..(rb + 1) * block_bytes],
                lane,
                Format::Nf4,
                &levels,
                scales[rb * LANES + lane],
                &mut decoded,
            );
            let hr = row_of_token[tok as usize] as usize;
            let expected: Vec<f32> = if hr < m {
                dense[hr * n..(hr + 1) * n].iter().map(|&v| v * rs[hr]).collect()
            } else {
                dense_special[(hr - m) * n..(hr - m + 1) * n].to_vec()
            };
            let dot_e: f32 = expected.iter().map(|v| v * v).sum();
            let dot_d: f32 = decoded.iter().map(|v| v * v).sum();
            let dot_ed: f32 = expected.iter().zip(&decoded).map(|(a, b)| a * b).sum();
            let cos = dot_ed / (dot_e * dot_d).sqrt();
            assert!(cos > 0.99, "token {tok} (hr {hr}): NF4 cosine {cos}");
        }
    }
}

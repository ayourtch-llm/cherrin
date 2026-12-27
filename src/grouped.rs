//! Decoder for the 3, 4 and 5-bit grouped formats. See docs/FORMAT.md for the layout.

use anyhow::{Result, ensure};
use half::f16;

use crate::trellis::LANES;

/// Positive levels as f16 bits; each table is symmetric around zero.
const LEVELS_3: [u16; 4] = [0x33D8, 0x3A0C, 0x3D60, 0x404E];
const LEVELS_4: [u16; 8] = [0x301C, 0x3635, 0x3941, 0x3B8A, 0x3D06, 0x3E79, 0x4023, 0x4177];
const LEVELS_5: [u16; 16] = [
    0x2C39, 0x3259, 0x354F, 0x377A, 0x38D8, 0x39FC, 0x3B2A, 0x3C33, 0x3CDA, 0x3D8D, 0x3E4F, 0x3F27, 0x400F, 0x40A3,
    0x4162, 0x4286,
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Format {
    Nf3,
    Nf4,
    Nf5,
}

impl Format {
    pub fn from_bits(bits: u8) -> Result<Self> {
        Ok(match bits {
            3 => Self::Nf3,
            4 => Self::Nf4,
            5 => Self::Nf5,
            _ => anyhow::bail!("no {bits}-bit grouped format"),
        })
    }

    pub fn bits(self) -> usize {
        match self {
            Self::Nf3 => 3,
            Self::Nf4 => 4,
            Self::Nf5 => 5,
        }
    }

    /// Weights sharing one scale.
    pub fn group(self) -> usize {
        if self == Self::Nf5 { 64 } else { 128 }
    }

    /// Bits of each code stored in the packed low plane; any remaining top bit has its own plane.
    fn low_bits(self) -> usize {
        if self == Self::Nf3 { 2 } else { 4 }
    }

    /// Bytes per lane in each interleaved segment.
    fn segments(self) -> &'static [usize] {
        match self {
            Self::Nf3 => &[16; 3],
            Self::Nf4 => &[16; 4],
            Self::Nf5 => &[16, 16, 8],
        }
    }

    /// Every level as f16 bits, in code order.
    pub fn level_bits(self) -> Vec<u16> {
        let positive: &[u16] = match self {
            Self::Nf3 => &LEVELS_3,
            Self::Nf4 => &LEVELS_4,
            Self::Nf5 => &LEVELS_5,
        };
        positive
            .iter()
            .rev()
            .map(|b| b | 0x8000)
            .chain(positive.iter().copied())
            .collect()
    }

    pub fn levels(self) -> Vec<f32> {
        self.level_bits()
            .into_iter()
            .map(|b| f16::from_bits(b).to_f32())
            .collect()
    }
}

/// Decode one group's codes from its de-interleaved bytes.
fn decode_group(bytes: &[u8], format: Format, levels: &[f32], scale: f32, out: &mut [f32]) {
    let low = format.low_bits();
    let high_plane = format.group() * low / 8;
    for (n, w) in out.iter_mut().enumerate() {
        let mut code = bytes[n * low / 8] >> (n * low % 8) & ((1 << low) - 1);
        if format.bits() > low {
            code |= (bytes[high_plane + n / 8] >> (n % 8) & 1) << low;
        }
        *w = levels[usize::from(code)] * scale;
    }
}

/// One row's segments within a block; unused ones are empty.
#[inline]
pub fn lane_segments(block: &[u8], lane: usize, format: Format) -> [&[u8]; 4] {
    let lengths = format.segments();
    let mut base = 0;
    std::array::from_fn(|i| {
        let len = lengths.get(i).copied().unwrap_or(0);
        let segment = &block[base + lane * len..][..len];
        base += LANES * len;
        segment
    })
}

/// Decode one row's group from a block of 32 interleaved rows.
pub fn decode_lane(block: &[u8], lane: usize, format: Format, levels: &[f32], scale: f32, out: &mut [f32]) {
    let mut bytes = [0u8; 64];
    let mut n = 0;
    for segment in lane_segments(block, lane, format) {
        bytes[n..n + segment.len()].copy_from_slice(segment);
        n += segment.len();
    }
    decode_group(&bytes[..n], format, levels, scale, out);
}

/// Decode a contiguous row of codes packed from the least significant bit, with one scale per group.
///
/// Unlike the block format, 3-bit codes here aren't split into planes.
pub fn decode_packed_row(bytes: &[u8], scales: &[f32], format: Format) -> Result<Vec<f32>> {
    let (group, bits) = (format.group(), format.bits());
    ensure!(
        bytes.len() == scales.len() * group * bits / 8,
        "wrong row size {}",
        bytes.len()
    );
    let levels = format.levels();
    let code = |n: usize| {
        let at = n * bits;
        let next = bytes.get(at / 8 + 1).copied().unwrap_or(0);
        usize::from(u16::from_le_bytes([bytes[at / 8], next]) >> (at % 8)) & ((1 << bits) - 1)
    };
    Ok((0..scales.len() * group)
        .map(|n| levels[code(n)] * scales[n / group])
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{matrix::Matrix, trellis::Codebook};

    #[test]
    fn decodes_every_format() {
        for (bits, format) in [(3, Format::Nf3), (4, Format::Nf4), (5, Format::Nf5)] {
            assert_eq!(Format::from_bits(bits).unwrap(), format);
            let (rows, cols, group) = (64, 256, format.group());
            let bits = usize::from(bits);
            let low = if bits == 3 { 2 } else { 4 };
            let code = |r: usize, c: usize| (r * 131 + c * 17 + r * c / 5) % (1 << bits);
            let scale = |r: usize, g: usize| 1.0 + r as f32 + g as f32 / 8.0;
            let group_bytes = group * bits / 8;
            let mut payload = vec![0u8; rows * cols * bits / 8];
            let mut scales = vec![0.0; rows * cols / group];
            for r in 0..rows {
                for c in 0..cols {
                    let (g, n) = (c / group, c % group);
                    let b = r / 32 * (cols / group) + g;
                    scales[b * 32 + r % 32] = scale(r, g);
                    for bit in 0..bits {
                        let at = if bit < low { n * low + bit } else { group * low + n };
                        // 16-byte segments, except the last 8 bytes of the 5-bit format.
                        let segment = at / 128;
                        let len = if bits == 5 && segment == 2 { 8 } else { 16 };
                        let byte = b * 32 * group_bytes + segment * 512 + r % 32 * len + at % 128 / 8;
                        payload[byte] |= ((code(r, c) >> bit & 1) as u8) << (at % 8);
                    }
                }
            }
            let levels = format.levels();
            assert!(levels.is_sorted() && levels.len() == 1 << bits);
            let out = Matrix::grouped(&payload, scales, rows, cols, format)
                .unwrap()
                .to_dense(&Codebook::new(&[0; 4096]).unwrap());
            for r in 0..rows {
                for c in 0..cols {
                    assert_eq!(out[r * cols + c], levels[code(r, c)] * scale(r, c / group));
                }
            }
        }
    }

    #[test]
    fn rejects_bad_sizes() {
        assert!(Matrix::grouped(&[0; 10], vec![1.0; 32], 32, 128, Format::Nf4).is_err());
        assert!(Matrix::grouped(&[], vec![], 31, 128, Format::Nf4).is_err());
        assert!(decode_packed_row(&[0; 63], &[1.0], Format::Nf4).is_err());
    }

    #[test]
    fn decodes_packed_rows() {
        let codes: Vec<usize> = (0..128).map(|i| i * 5 % 8).collect();
        let mut bytes = [0u8; 48];
        for (i, code) in codes.iter().enumerate() {
            for b in 0..3 {
                bytes[(i * 3 + b) / 8] |= ((code >> b & 1) as u8) << ((i * 3 + b) % 8);
            }
        }
        let levels = Format::Nf3.levels();
        let want: Vec<f32> = codes.iter().map(|&c| levels[c] * 2.0).collect();
        assert_eq!(decode_packed_row(&bytes, &[2.0], Format::Nf3).unwrap(), want);
    }
}

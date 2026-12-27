//! Decoder for the trellis-coded expert weights. See FORMAT.md for the layout.

use anyhow::{Result, ensure};
use half::f16;

/// Weights in one independently coded, tail-biting stream.
pub const CHUNK: usize = 576;
/// Rows whose streams are interleaved together.
pub const LANES: usize = 32;
const ITERATIONS: usize = 9;
/// Constant factor applied on top of the row scales.
pub const SCALE: f32 = 8.0 / 9.0;

/// Maps every 16-bit trellis state to four weights.
pub struct Codebook {
    weights: Vec<[f32; 4]>,
    /// The same weights as four packed f16 values per state.
    pub packed: Box<[u64; 65536]>,
    /// The table's 1,024 rows in each of their four rotations, before a state's hash negates some of the weights.
    /// For kernels that compute the hash themselves: unlike the weights of every state, these fit a small cache.
    pub rows: Box<[[f32; 4]; 4096]>,
}

impl Codebook {
    /// `lut` is the 1024x4 `exp_lut_i8` tensor.
    pub fn new(lut: &[u8]) -> Result<Self> {
        ensure!(
            lut.len() == 4096,
            "codebook table has {} bytes, expected 4096",
            lut.len()
        );
        let decode = |state: u16| {
            let h = hash(state);
            let row = usize::from(h & 1023) * 4;
            let rotation = usize::from(h >> 14);
            std::array::from_fn(|i| {
                let v = f32::from(lut[row + (i + rotation) % 4] as i8) / 32.0;
                if h >> (10 + i) & 1 == 1 { -v } else { v }
            })
        };
        let weights: Vec<[f32; 4]> = (0..=u16::MAX).map(decode).collect();
        let pack = |w: &[f32; 4]| (0..4).fold(0, |p, i| p | u64::from(f16::from_f32(w[i]).to_bits()) << (16 * i));
        let packed: Box<[u64]> = weights.iter().map(pack).collect();
        let row = |n: usize| std::array::from_fn(|i| f32::from(lut[n % 1024 * 4 + (i + n / 1024) % 4] as i8) / 32.0);
        let rows: Box<[[f32; 4]]> = (0..4096).map(row).collect();
        Ok(Self {
            weights,
            packed: packed.try_into().expect("one entry per state"),
            rows: rows.try_into().expect("four times 1,024 rows"),
        })
    }
}

fn hash(mut x: u16) -> u16 {
    x ^= x >> 8;
    x = x.wrapping_mul(0x88B5);
    x ^= x >> 7;
    x = x.wrapping_mul(0xDB2D);
    x ^ (x >> 9)
}

/// Bytes used by a matrix; `rate` is in bits per four weights.
pub fn payload_len(rows: usize, cols: usize, rate: usize) -> usize {
    rows * cols * rate / 32
}

/// Bytes in one block: 32 interleaved rows of one chunk.
pub fn block_len(rate: usize) -> usize {
    LANES * 2 * rate * ITERATIONS
}

pub fn check_rate(rate: usize) -> Result<()> {
    ensure!((4..=8).contains(&rate), "unsupported trellis rate {rate}");
    Ok(())
}

/// One row's stream, laid out as [last two bytes, stream, zero padding].
pub type Stream = [u8; 2 + ITERATIONS * 16 + 8];

/// Collect one row's stream from a block. Bits run from the most significant end of each byte.
/// Panics on an invalid rate or size.
#[inline(always)]
pub fn gather(block: &[u8], lane: usize, rate: usize) -> Stream {
    // Pairs of u32 words can be moved together.
    let pair = |b: &[u8]| {
        u64::from_le_bytes(b[..8].try_into().unwrap())
            .rotate_left(32)
            .to_be_bytes()
    };
    let word = |b: &[u8]| u32::from_le_bytes(b[..4].try_into().unwrap()).to_be_bytes();
    let half = |b: &[u8]| u16::from_le_bytes(b[..2].try_into().unwrap()).to_be_bytes();
    let mut stream = [0u8; 2 + ITERATIONS * 16 + 8];
    let iterations = block
        .chunks_exact(LANES * 2 * rate)
        .zip(stream[2..].chunks_exact_mut(2 * rate));
    for (from, to) in iterations {
        if rate == 8 {
            to[..8].copy_from_slice(&pair(&from[lane * 16..]));
            to[8..16].copy_from_slice(&pair(&from[lane * 16 + 8..]));
            continue;
        }
        to[..8].copy_from_slice(&pair(&from[lane * 8..]));
        match rate {
            4 => {}
            5 => to[8..10].copy_from_slice(&half(&from[LANES * 8 + lane * 2..])),
            6 => to[8..12].copy_from_slice(&word(&from[LANES * 8 + lane * 4..])),
            7 => {
                to[8..12].copy_from_slice(&word(&from[LANES * 8 + lane * 4..]));
                to[12..14].copy_from_slice(&half(&from[LANES * 12 + lane * 2..]));
            }
            _ => panic!("unsupported trellis rate {rate}"),
        }
    }
    let n = ITERATIONS * 2 * rate;
    stream.copy_within(n..n + 2, 0);
    stream
}

/// Decode one row's chunk from a block, without the row scale. Panics on an invalid rate or size.
pub fn decode_lane(block: &[u8], lane: usize, rate: usize, codebook: &Codebook, out: &mut [f32]) {
    decode_stream(
        &gather(block, lane, rate)[2..][..ITERATIONS * 2 * rate],
        rate,
        codebook,
        out,
    );
}

/// Decode a contiguous tail-biting stream, most significant bit first.
pub fn decode_stream(stream: &[u8], rate: usize, codebook: &Codebook, out: &mut [f32]) {
    // The state starts as the last 16 bits of the stream.
    let n = stream.len();
    let mut bits = u32::from(stream[n - 2]) << 8 | u32::from(stream[n - 1]);
    let (mut pending, mut next) = (0, 0);
    for group in out.chunks_exact_mut(4) {
        while pending < rate {
            bits = bits << 8 | u32::from(stream[next]);
            next += 1;
            pending += 8;
        }
        pending -= rate;
        group.copy_from_slice(&codebook.weights[usize::from((bits >> pending) as u16)]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::matrix::Matrix;

    fn codebook() -> Codebook {
        let lut: Vec<u8> = (0..4096u32).map(|i| (i * 37 % 251) as u8).collect();
        Codebook::new(&lut).unwrap()
    }

    #[test]
    fn hash_is_a_bijection() {
        let mut seen: Vec<u16> = (0..=u16::MAX).map(hash).collect();
        seen.sort_unstable();
        assert!(seen.iter().enumerate().all(|(i, &h)| i == usize::from(h)));
    }

    /// Word groups stored per lane in each iteration, as (bytes per lane, word size).
    fn segments(rate: usize) -> &'static [(usize, usize)] {
        match rate {
            4 => &[(8, 4)],
            5 => &[(8, 4), (2, 2)],
            6 => &[(8, 4), (4, 4)],
            7 => &[(8, 4), (4, 4), (2, 2)],
            _ => &[(16, 4)],
        }
    }

    /// Lay out known bit streams independently and check the decoded states.
    #[test]
    fn decodes_every_rate() {
        let cb = codebook();
        let (rows, cols) = (64, 1152);
        for rate in 4..=8usize {
            let bit = |row: usize, chunk: usize, i: usize| (row * 7919 + chunk * 104_729 + i * i * 31 + i / 3) >> 2 & 1;
            let mut payload = vec![0u8; payload_len(rows, cols, rate)];
            let iter_bits = 16 * rate;
            let segs = segments(rate);
            for row in 0..rows {
                for chunk in 0..2 {
                    let block = (row / 32 * 2 + chunk) * 32 * 18 * rate;
                    for i in 0..144 * rate {
                        let (it, mut pos) = (i / iter_bits, i % iter_bits);
                        let mut base = block + it * 64 * rate;
                        for &(len, word) in segs {
                            if pos < len * 8 {
                                let bit_in_word = word * 8 - 1 - pos % (word * 8);
                                let at = base + row % 32 * len + pos / (word * 8) * word + bit_in_word / 8;
                                payload[at] |= (bit(row, chunk, i) as u8) << (bit_in_word % 8);
                                break;
                            }
                            pos -= len * 8;
                            base += 32 * len;
                        }
                    }
                }
            }
            let out = Matrix::trellis(&payload, vec![9.0 / 8.0; rows], cols, rate)
                .unwrap()
                .to_dense(&cb);
            for (row, chunk, step) in [(0, 0, 0), (1, 1, 1), (31, 0, 143), (32, 1, 2), (63, 1, 77)] {
                let n = 144 * rate;
                let state = (0..16).fold(0usize, |s, k| {
                    s << 1 | bit(row, chunk, (n + (step + 1) * rate - 16 + k) % n)
                });
                let got = &out[row * cols + chunk * CHUNK + step * 4..][..4];
                for (g, w) in got.iter().zip(cb.weights[state]) {
                    assert!((g - w).abs() < 1e-5, "rate {rate} row {row} chunk {chunk} step {step}");
                }
            }
        }
    }

    #[test]
    fn rejects_bad_input() {
        assert!(Matrix::trellis(&[0; 10], vec![1.0; 32], 576, 4).is_err());
        assert!(Matrix::trellis(&[], vec![1.0; 32], 576, 3).is_err());
        assert!(Matrix::trellis(&[], vec![1.0; 31], 576, 4).is_err());
    }
}

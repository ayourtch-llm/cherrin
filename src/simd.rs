//! NEON kernels that decode weights and take their dot product with an input in one pass.
//!
//! Inputs and weights are f16, accumulated in f32 with `fmlal`. The scalar decoders in
//! `trellis` and `grouped` are the reference; tests compare the two. `simd_x86.rs` does the same with AVX2.

use std::arch::{aarch64::*, asm};

use half::f16;

/// An element of an input.
pub type Value = u16;

pub fn value(x: f32) -> Value {
    f16::from_f32(x).to_bits()
}

/// [`value`] of every element.
///
/// # Safety
/// The CPU must pass [`available`].
pub unsafe fn values(x: &[f32]) -> Vec<Value> {
    x.iter().map(|&x| value(x)).collect()
}

pub fn available() -> bool {
    use std::arch::is_aarch64_feature_detected as has;
    has!("neon") && has!("fp16") && has!("fhm")
}

/// `acc.0 += a.low * b.low; acc.1 += a.high * b.high`, widening f16 to f32.
#[inline(always)]
unsafe fn fmlal(acc: &mut (float32x4_t, float32x4_t), a: uint16x8_t, b: uint16x8_t) {
    unsafe {
        asm!(
            ".arch_extension fp16fml",
            "fmlal {x:v}.4s, {a:v}.4h, {b:v}.4h",
            "fmlal2 {y:v}.4s, {a:v}.4h, {b:v}.4h",
            x = inout(vreg) acc.0, y = inout(vreg) acc.1, a = in(vreg) a, b = in(vreg) b,
            options(pure, nomem, nostack, preserves_flags)
        );
    }
}

type Acc = (float32x4_t, float32x4_t);

#[inline(always)]
unsafe fn zero() -> Acc {
    unsafe { (vdupq_n_f32(0.0), vdupq_n_f32(0.0)) }
}

#[inline(always)]
unsafe fn sum(a: Acc, b: Acc) -> f32 {
    unsafe { vaddvq_f32(vaddq_f32(vaddq_f32(a.0, a.1), vaddq_f32(b.0, b.1))) }
}

/// Visit a trellis stream's 576 weights in order, 16 at a time, as f16 bits.
///
/// `stream` is the stream's last two bytes followed by the whole stream, then at least 8 bytes of
/// padding. `table` holds four f16 weights per state.
#[inline(always)]
unsafe fn trellis_weights<const RATE: usize>(
    stream: &[u8],
    table: &[u64; 65536],
    mut visit: impl FnMut(usize, uint16x8_t, uint16x8_t),
) {
    assert!(stream.len() >= 2 + 18 * RATE + 8);
    unsafe {
        for i in 0..36 {
            // Four steps fit in one 64-bit load.
            let bit = 4 * RATE * i;
            let word = u64::from_be(stream.as_ptr().add(bit / 8).cast::<u64>().read_unaligned());
            let word = word << (bit % 8);
            let at = |step: usize| table.as_ptr().add((word >> (48 - RATE * step)) as usize & 0xffff);
            let w0 = vld1q_lane_u64::<1>(at(2), vld1q_dup_u64(at(1)));
            let w1 = vld1q_lane_u64::<1>(at(4), vld1q_dup_u64(at(3)));
            visit(i * 16, vreinterpretq_u16_u64(w0), vreinterpretq_u16_u64(w1));
        }
    }
}

/// Dot product of decoded weights with `x`, accumulated in the same order as the direct kernels.
///
/// # Safety
/// The CPU must pass [`available`].
#[target_feature(enable = "neon,fp16,fhm")]
unsafe fn dot(weights: &[u16], x: &[u16]) -> f32 {
    assert!(weights.len() == x.len() && x.len().is_multiple_of(16));
    unsafe {
        let (mut a, mut b) = (zero(), zero());
        for i in (0..x.len()).step_by(16) {
            let (w, x) = (weights.as_ptr().add(i), x.as_ptr().add(i));
            fmlal(&mut a, vld1q_u16(w), vld1q_u16(x));
            fmlal(&mut b, vld1q_u16(w.add(8)), vld1q_u16(x.add(8)));
        }
        sum(a, b)
    }
}

/// The part of a codebook that [`trellis_block`] reads.
pub fn table(codebook: &crate::trellis::Codebook) -> &[u64; 65536] {
    &codebook.packed
}

/// Dot products of a trellis block's 32 rows with each input, added to `out[input][row]`.
///
/// # Safety
/// The CPU must pass [`available`].
#[target_feature(enable = "neon,fp16,fhm")]
pub unsafe fn trellis_block<const RATE: usize>(block: &[u8], table: &[u64; 65536], xs: &[&[u16]], out: &mut [f32]) {
    assert!(xs.iter().all(|x| x.len() == 576) && out.len() == xs.len() * 32);
    for lane in 0..32 {
        let stream = crate::trellis::gather(block, lane, RATE);
        unsafe {
            if let [x] = xs {
                let (mut a, mut b) = (zero(), zero());
                trellis_weights::<RATE>(&stream, table, |i, w0, w1| {
                    fmlal(&mut a, w0, vld1q_u16(x.as_ptr().add(i)));
                    fmlal(&mut b, w1, vld1q_u16(x.as_ptr().add(i + 8)));
                });
                out[lane] += sum(a, b);
            } else {
                // Decode once, then use the weights for every input.
                let mut weights = [0u16; 576];
                let w = weights.as_mut_ptr();
                trellis_weights::<RATE>(&stream, table, |i, w0, w1| {
                    vst1q_u16(w.add(i), w0);
                    vst1q_u16(w.add(i + 8), w1);
                });
                for (x, out) in xs.iter().zip(out.chunks_exact_mut(32)) {
                    out[lane] += dot(&weights, x);
                }
            }
        }
    }
}

/// Level table split into low and high bytes for table lookups.
pub struct Levels {
    low: [u8; 32],
    high: [u8; 32],
}

impl Levels {
    pub fn new(levels: &[u16]) -> Self {
        let mut out = Self {
            low: [0; 32],
            high: [0; 32],
        };
        for (i, level) in levels.iter().enumerate() {
            [out.low[i], out.high[i]] = level.to_le_bytes();
        }
        out
    }
}

/// Look up 16 weights given their codes.
#[inline(always)]
unsafe fn look_up(codes: uint8x16_t, low: uint8x16x2_t, high: uint8x16x2_t) -> (uint16x8_t, uint16x8_t) {
    unsafe {
        let (l, h) = (vqtbl2q_u8(low, codes), vqtbl2q_u8(high, codes));
        (
            vreinterpretq_u16_u8(vzip1q_u8(l, h)),
            vreinterpretq_u16_u8(vzip2q_u8(l, h)),
        )
    }
}

/// Expand 16 bits into bytes that are 0 or `value`.
#[inline(always)]
unsafe fn expand(bits: *const u8, value: u8) -> uint8x16_t {
    unsafe {
        let both = vcombine_u8(vld1_dup_u8(bits), vld1_dup_u8(bits.add(1)));
        let mask = vreinterpretq_u8_u64(vdupq_n_u64(0x8040_2010_0804_0201));
        vandq_u8(vtstq_u8(both, mask), vdupq_n_u8(value))
    }
}

/// Visit one row's group in order, 16 weights at a time, as f16 bits before scaling.
/// `segments` are the row's pieces of the block.
#[inline(always)]
unsafe fn grouped_weights<const BITS: usize>(
    segments: [&[u8]; 4],
    levels: &Levels,
    mut visit: impl FnMut(usize, uint16x8_t, uint16x8_t),
) {
    let lengths: [usize; 4] = match BITS {
        3 => [16, 16, 16, 0],
        4 => [16, 16, 16, 16],
        _ => [16, 16, 8, 0],
    };
    assert!(segments.iter().zip(lengths).all(|(s, n)| s.len() >= n));
    unsafe {
        let (low, high) = (vld1q_u8_x2(levels.low.as_ptr()), vld1q_u8_x2(levels.high.as_ptr()));
        let mut emit = |n: usize, codes: uint8x16_t| {
            let (w0, w1) = look_up(codes, low, high);
            visit(n * 16, w0, w1);
        };
        let packed = if BITS == 4 { 4 } else { 2 };
        for (s, segment) in segments[..packed].iter().enumerate() {
            let v = vld1q_u8(segment.as_ptr());
            if BITS == 3 {
                let three = vdupq_n_u8(3);
                let (c0, c1) = (vandq_u8(v, three), vandq_u8(vshrq_n_u8::<2>(v), three));
                let (c2, c3) = (vandq_u8(vshrq_n_u8::<4>(v), three), vshrq_n_u8::<6>(v));
                let pairs = [
                    (vzip1q_u8(c0, c1), vzip1q_u8(c2, c3)),
                    (vzip2q_u8(c0, c1), vzip2q_u8(c2, c3)),
                ];
                for (half, (p, q)) in pairs.into_iter().enumerate() {
                    let (p, q) = (vreinterpretq_u16_u8(p), vreinterpretq_u16_u8(q));
                    for (quarter, codes) in [vzip1q_u16(p, q), vzip2q_u16(p, q)].into_iter().enumerate() {
                        let n = s * 4 + half * 2 + quarter;
                        let top = expand(segments[2].as_ptr().add(n * 2), 4);
                        let codes = vorrq_u8(vreinterpretq_u8_u16(codes), top);
                        emit(n, codes);
                    }
                }
            } else {
                let (even, odd) = (vandq_u8(v, vdupq_n_u8(15)), vshrq_n_u8::<4>(v));
                for (half, mut codes) in [vzip1q_u8(even, odd), vzip2q_u8(even, odd)].into_iter().enumerate() {
                    let n = s * 2 + half;
                    if BITS == 5 {
                        codes = vorrq_u8(codes, expand(segments[2].as_ptr().add(n * 2), 16));
                    }
                    emit(n, codes);
                }
            }
        }
    }
}

/// Dot products of one row's group with each input, times `scale`, added to `out[input][lane]`.
///
/// # Safety
/// The CPU must pass [`available`].
#[target_feature(enable = "neon,fp16,fhm")]
pub unsafe fn grouped_group<const BITS: usize>(
    segments: &[&[u8]; 4],
    levels: &Levels,
    scale: f32,
    xs: &[&[u16]],
    lane: usize,
    out: &mut [f32],
) {
    let group = if BITS == 5 { 64 } else { 128 };
    assert!(xs.iter().all(|x| x.len() == group));
    unsafe {
        if let [x] = xs {
            let (mut a, mut b) = (zero(), zero());
            grouped_weights::<BITS>(*segments, levels, |i, w0, w1| {
                fmlal(&mut a, w0, vld1q_u16(x.as_ptr().add(i)));
                fmlal(&mut b, w1, vld1q_u16(x.as_ptr().add(i + 8)));
            });
            out[lane] += scale * sum(a, b);
        } else {
            let mut weights = [0u16; 128];
            let w = weights.as_mut_ptr();
            grouped_weights::<BITS>(*segments, levels, |i, w0, w1| {
                vst1q_u16(w.add(i), w0);
                vst1q_u16(w.add(i + 8), w1);
            });
            for (x, out) in xs.iter().zip(out.chunks_exact_mut(32)) {
                out[lane] += scale * dot(&weights[..group], x);
            }
        }
    }
}

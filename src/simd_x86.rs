//! The kernels of `simd.rs` for x86 processors with AVX2.
//!
//! They add in the same order as with NEON, so both give the same bits. Products of two f16 values are exact in f32.
//! Inputs are rounded to f16 too, but kept as f32, which saves converting them again for every row.

use std::arch::x86_64::*;

use half::f16;

/// An element of an input.
pub type Value = f32;

pub fn available() -> bool {
    is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") && is_x86_feature_detected!("f16c")
}

pub fn value(x: f32) -> Value {
    f16::from_f32(x).to_f32()
}

/// [`value`] of every element, eight at a time.
///
/// # Safety
/// The CPU must pass [`available`].
#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn values(x: &[f32]) -> Vec<Value> {
    let mut out = vec![0.0; x.len()];
    let (eights, rest) = x.as_chunks::<8>();
    for (from, to) in eights.iter().zip(out.chunks_exact_mut(8)) {
        // SAFETY: both have eight elements.
        unsafe {
            let half = _mm256_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(_mm256_loadu_ps(from.as_ptr()));
            _mm256_storeu_ps(to.as_mut_ptr(), _mm256_cvtph_ps(half));
        }
    }
    let tail = out.len() - rest.len();
    out[tail..]
        .iter_mut()
        .zip(rest)
        .for_each(|(to, from)| *to = value(*from));
    out
}

/// Eight running sums for each half of 16 elements.
type Acc = (__m256, __m256);

#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
fn zero() -> Acc {
    (_mm256_setzero_ps(), _mm256_setzero_ps())
}

/// Add the products of 16 weights and the elements at `x`.
///
/// # Safety
/// There must be 16 elements.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn add(acc: &mut Acc, w0: __m256, w1: __m256, x: *const f32) {
    unsafe {
        acc.0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x), acc.0);
        acc.1 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(x.add(8)), acc.1);
    }
}

#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
fn sum(acc: Acc) -> f32 {
    let halves = |x| _mm_add_ps(_mm256_castps256_ps128(x), _mm256_extractf128_ps::<1>(x));
    let x = _mm_add_ps(halves(acc.0), halves(acc.1));
    let pairs = _mm_hadd_ps(x, x);
    _mm_cvtss_f32(_mm_hadd_ps(pairs, pairs))
}

/// Dot products of decoded weights with each of `xs`, accumulated in the same order as the direct kernels.
///
/// One sum is a chain in which every step waits for the last. The sums for several inputs don't depend on each other,
/// so the processor works on them at once, as long as they are in the same loop.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
fn dots<const N: usize>(weights: &[f32], xs: [&[f32]; N]) -> [f32; N] {
    assert!(weights.len().is_multiple_of(16) && xs.iter().all(|x| x.len() == weights.len()));
    let mut acc = [zero(); N];
    for i in (0..weights.len()).step_by(16) {
        // SAFETY: all have 16 elements from here.
        unsafe {
            let w = weights.as_ptr().add(i);
            let (w0, w1) = (_mm256_loadu_ps(w), _mm256_loadu_ps(w.add(8)));
            for (acc, x) in acc.iter_mut().zip(xs) {
                add(acc, w0, w1, x.as_ptr().add(i));
            }
        }
    }
    acc.map(|acc| sum(acc))
}

/// Call `each` with the number of every input and its dot product with the weights.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
fn each_dot(weights: &[f32], xs: &[&[f32]], mut each: impl FnMut(usize, f32)) {
    // Four at a time is what the registers hold.
    let (fours, rest) = xs.as_chunks::<4>();
    for (n, four) in fours.iter().enumerate() {
        let products = dots(weights, *four);
        products.into_iter().enumerate().for_each(|(i, d)| each(n * 4 + i, d));
    }
    let first = fours.len() * 4;
    match *rest {
        [a] => each(first, dots(weights, [a])[0]),
        [a, b] => dots(weights, [a, b])
            .into_iter()
            .enumerate()
            .for_each(|(i, d)| each(first + i, d)),
        [a, b, c] => dots(weights, [a, b, c])
            .into_iter()
            .enumerate()
            .for_each(|(i, d)| each(first + i, d)),
        _ => {}
    }
}

/// The part of a codebook that [`trellis_block`] reads: its rows in every rotation, before a state's hash negates
/// some of the weights.
///
/// The table of every state's weights has 512 KB, and the cache of a core may have half of that. So states are hashed
/// here, eight at a time, and only the rows are looked up.
pub type Table = [[f32; 4]; 4096];

pub fn table(codebook: &crate::trellis::Codebook) -> &Table {
    &codebook.rows
}

/// Where eight states in a row are, in the 16 bytes from the first one's: the shuffle that gives each its three
/// bytes, and how far to shift those right. The lower four lanes get the even states and the upper four the odd
/// ones, so that two states in a row are at the same place in both halves.
const fn windows(rate: usize) -> ([u8; 32], [u32; 8]) {
    let (mut shuffle, mut shifts) = ([0x80; 32], [0; 8]);
    let mut lane = 0;
    while lane < 8 {
        let state = lane % 4 * 2 + lane / 4;
        // A state is the 16 bits that end where its step's bits do.
        let bit = (state + 1) * rate;
        let byte = (bit / 8) as u8;
        // A lane holds the bytes as one number, so the first is the most significant.
        shuffle[lane * 4] = byte + 2;
        shuffle[lane * 4 + 1] = byte + 1;
        shuffle[lane * 4 + 2] = byte;
        shifts[lane] = (8 - bit % 8) as u32;
        lane += 1;
    }
    (shuffle, shifts)
}

/// Visit a trellis stream's 576 weights in order, 16 at a time.
///
/// `stream` is the stream's last two bytes followed by the whole stream, then padding up to 154 bytes.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
fn trellis_weights<const RATE: usize>(stream: &[u8], table: &Table, mut visit: impl FnMut(usize, __m256, __m256)) {
    assert!(stream.len() >= 17 * RATE + 16);
    let (shuffle, shifts) = const { windows(RATE) };
    // SAFETY: the arrays have 32 bytes each.
    let (shuffle, shifts) = unsafe {
        (
            _mm256_loadu_si256(shuffle.as_ptr().cast()),
            _mm256_loadu_si256(shifts.as_ptr().cast()),
        )
    };
    // All hashes come first. A hash is a long chain of steps, and with the rest of the work in the same loop, there
    // are more instructions per round than the processor looks ahead, so it can't start the next chain in time.
    let mut hashes = [_mm256_setzero_si256(); 18];
    let mut offsets = [[0u32; 8]; 18];
    for group in 0..18 {
        // SAFETY: the stream has 16 bytes from here, as checked above.
        let bytes = unsafe { _mm_loadu_si128(stream.as_ptr().add(group * RATE).cast()) };
        let bytes = _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(bytes), shuffle);
        // The lower half of each lane is a state. What's above it is never looked at.
        let states = _mm256_srlv_epi32(bytes, shifts);
        // `trellis::hash`.
        let h = _mm256_xor_si256(states, _mm256_srli_epi16::<8>(states));
        let h = _mm256_mullo_epi16(h, _mm256_set1_epi32(0x88B5));
        let h = _mm256_xor_si256(h, _mm256_srli_epi16::<7>(h));
        let h = _mm256_mullo_epi16(h, _mm256_set1_epi32(0xDB2D));
        let h = _mm256_xor_si256(h, _mm256_srli_epi16::<9>(h));
        // The row is in the lowest ten bits and its rotation in the highest two. Rows have 16 bytes.
        let row = _mm256_and_si256(_mm256_slli_epi32::<4>(h), _mm256_set1_epi32(0x3ff0));
        let at = _mm256_or_si256(row, _mm256_and_si256(h, _mm256_set1_epi32(0xc000)));
        // SAFETY: the array has 32 bytes.
        unsafe { _mm256_storeu_si256(offsets[group].as_mut_ptr().cast(), at) };
        // In the upper half of its lane, where a multiplication can move any bit to the top.
        hashes[group] = _mm256_slli_epi32::<16>(h);
    }
    // Weight `i` of a state is negative if bit `10 + i` of its hash is set.
    let to_top = _mm256_setr_epi32(
        32 << 16,
        16 << 16,
        8 << 16,
        4 << 16,
        32 << 16,
        16 << 16,
        8 << 16,
        4 << 16,
    );
    for group in 0..18 {
        let (h, at) = (hashes[group], &offsets[group]);
        // Reading offsets back one by one is faster than a gather, or than moving them out of a register.
        // SAFETY: an offset is below 0x10000 and a multiple of 16, so it's where one of the 4,096 rows starts.
        let row = |lane: usize| unsafe { _mm_loadu_ps(table.as_ptr().cast::<u8>().add(at[lane] as usize).cast()) };
        // Two states' weights: `spread` is their hash in all four lanes of each half.
        let two = |pair: usize, spread: __m256i| {
            let rows = _mm256_insertf128_ps::<1>(_mm256_castps128_ps256(row(pair)), row(pair + 4));
            let negative = _mm256_and_si256(_mm256_mullo_epi16(spread, to_top), _mm256_set1_epi32(i32::MIN));
            _mm256_castsi256_ps(_mm256_xor_si256(_mm256_castps_si256(rows), negative))
        };
        let (w0, w1) = (
            two(0, _mm256_shuffle_epi32::<0x00>(h)),
            two(1, _mm256_shuffle_epi32::<0x55>(h)),
        );
        visit(group * 32, w0, w1);
        let (w0, w1) = (
            two(2, _mm256_shuffle_epi32::<0xaa>(h)),
            two(3, _mm256_shuffle_epi32::<0xff>(h)),
        );
        visit(group * 32 + 16, w0, w1);
    }
}

/// Dot products of a trellis block's 32 rows with each input, added to `out[input][row]`.
///
/// # Safety
/// The CPU must pass [`available`].
#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn trellis_block<const RATE: usize>(block: &[u8], table: &Table, xs: &[&[Value]], out: &mut [f32]) {
    assert!(xs.iter().all(|x| x.len() == 576) && out.len() == xs.len() * 32);
    for lane in 0..32 {
        let stream = crate::trellis::gather(block, lane, RATE);
        if let [x] = xs {
            let mut acc = zero();
            trellis_weights::<RATE>(&stream, table, |i, w0, w1| {
                // SAFETY: `i` is at most 560, and `x` has 576 elements.
                unsafe { add(&mut acc, w0, w1, x.as_ptr().add(i)) }
            });
            out[lane] += sum(acc);
        } else {
            // Decode once, then use the weights for every input.
            let mut weights = [0.0; 576];
            let w = weights.as_mut_ptr();
            // SAFETY: `i` is at most 560.
            trellis_weights::<RATE>(&stream, table, |i, w0, w1| unsafe {
                _mm256_storeu_ps(w.add(i), w0);
                _mm256_storeu_ps(w.add(i + 8), w1);
            });
            each_dot(&weights, xs, |n, product| out[n * 32 + lane] += product);
        }
    }
}

/// Level table split into low and high bytes for table lookups, in halves of 16 levels.
pub struct Levels {
    low: [[u8; 16]; 2],
    high: [[u8; 16]; 2],
}

impl Levels {
    pub fn new(levels: &[u16]) -> Self {
        let mut out = Self {
            low: [[0; 16]; 2],
            high: [[0; 16]; 2],
        };
        for (i, level) in levels.iter().enumerate() {
            [out.low[i / 16][i % 16], out.high[i / 16][i % 16]] = level.to_le_bytes();
        }
        out
    }
}

/// Expand 16 bits into bytes that are 0 or `value`.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
fn expand(bits: [u8; 2], value: i8) -> __m128i {
    let both = _mm_unpacklo_epi64(_mm_set1_epi8(bits[0] as i8), _mm_set1_epi8(bits[1] as i8));
    let mask = _mm_set1_epi64x(0x8040_2010_0804_0201_u64 as i64);
    _mm_and_si128(_mm_cmpeq_epi8(_mm_and_si128(both, mask), mask), _mm_set1_epi8(value))
}

/// Visit one row's group in order, 16 weights at a time, before scaling.
/// `segments` are the row's pieces of the block.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
fn grouped_weights<const BITS: usize>(
    segments: [&[u8]; 4],
    levels: &Levels,
    mut visit: impl FnMut(usize, __m256, __m256),
) {
    // SAFETY: the array has 16 bytes.
    let load = |x: &[u8; 16]| unsafe { _mm_loadu_si128(x.as_ptr().cast()) };
    let (low, high) = (levels.low.each_ref().map(load), levels.high.each_ref().map(load));
    let look_up = |table: [__m128i; 2], codes: __m128i| {
        let first = _mm_shuffle_epi8(table[0], codes);
        if BITS < 5 {
            return first;
        }
        // Bit 4 of a code chooses the half, and has to be the top bit of its byte here. The lookups ignore it.
        _mm_blendv_epi8(first, _mm_shuffle_epi8(table[1], codes), _mm_slli_epi16::<3>(codes))
    };
    let mut emit = |n: usize, codes: __m128i| {
        let (l, h) = (look_up(low, codes), look_up(high, codes));
        let (w0, w1) = (_mm_unpacklo_epi8(l, h), _mm_unpackhi_epi8(l, h));
        visit(n * 16, _mm256_cvtph_ps(w0), _mm256_cvtph_ps(w1));
    };
    let packed = if BITS == 4 { 4 } else { 2 };
    for (s, segment) in segments[..packed].iter().enumerate() {
        let v = load(segment[..16].try_into().expect("16 bytes"));
        let top = |n: usize, value| expand([segments[2][n * 2], segments[2][n * 2 + 1]], value);
        if BITS == 3 {
            let three = _mm_set1_epi8(3);
            let (c0, c1) = (_mm_and_si128(v, three), _mm_and_si128(_mm_srli_epi16::<2>(v), three));
            let (c2, c3) = (
                _mm_and_si128(_mm_srli_epi16::<4>(v), three),
                _mm_and_si128(_mm_srli_epi16::<6>(v), three),
            );
            let pairs = [
                (_mm_unpacklo_epi8(c0, c1), _mm_unpacklo_epi8(c2, c3)),
                (_mm_unpackhi_epi8(c0, c1), _mm_unpackhi_epi8(c2, c3)),
            ];
            for (half, (p, q)) in pairs.into_iter().enumerate() {
                for (quarter, codes) in [_mm_unpacklo_epi16(p, q), _mm_unpackhi_epi16(p, q)]
                    .into_iter()
                    .enumerate()
                {
                    let n = s * 4 + half * 2 + quarter;
                    emit(n, _mm_or_si128(codes, top(n, 4)));
                }
            }
        } else {
            let fifteen = _mm_set1_epi8(15);
            let (even, odd) = (
                _mm_and_si128(v, fifteen),
                _mm_and_si128(_mm_srli_epi16::<4>(v), fifteen),
            );
            for (half, mut codes) in [_mm_unpacklo_epi8(even, odd), _mm_unpackhi_epi8(even, odd)]
                .into_iter()
                .enumerate()
            {
                let n = s * 2 + half;
                if BITS == 5 {
                    codes = _mm_or_si128(codes, top(n, 16));
                }
                emit(n, codes);
            }
        }
    }
}

/// Dot products of one row's group with each input, times `scale`, added to `out[input][lane]`.
///
/// # Safety
/// The CPU must pass [`available`].
#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn grouped_group<const BITS: usize>(
    segments: &[&[u8]; 4],
    levels: &Levels,
    scale: f32,
    xs: &[&[Value]],
    lane: usize,
    out: &mut [f32],
) {
    let group = if BITS == 5 { 64 } else { 128 };
    assert!(xs.iter().all(|x| x.len() == group));
    if let [x] = xs {
        let mut acc = zero();
        grouped_weights::<BITS>(*segments, levels, |i, w0, w1| {
            // SAFETY: `i` is at most `group - 16`.
            unsafe { add(&mut acc, w0, w1, x.as_ptr().add(i)) }
        });
        out[lane] += scale * sum(acc);
    } else {
        let mut weights = [0.0; 128];
        let w = weights.as_mut_ptr();
        // SAFETY: `i` is at most `group - 16`.
        grouped_weights::<BITS>(*segments, levels, |i, w0, w1| unsafe {
            _mm256_storeu_ps(w.add(i), w0);
            _mm256_storeu_ps(w.add(i + 8), w1);
        });
        each_dot(&weights[..group], xs, |n, product| {
            out[n * 32 + lane] += scale * product
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Rounding eight at a time gives the same bits as `half` does one by one.
    #[test]
    fn values_agree_with_one_by_one() {
        if !available() {
            return;
        }
        let random = |i: u32| f32::from_bits(i.wrapping_mul(2_654_435_761).rotate_left(13).wrapping_mul(0x9E37_79B9));
        let mut x: Vec<f32> = (0..100_003).map(random).filter(|x| !x.is_nan()).collect();
        // Ties, the largest and smallest f16 values, what overflows, and what vanishes.
        x.extend([
            0.0,
            -0.0,
            1.0,
            1.000_488_3,
            1.000_976_6,
            65504.0,
            65519.99,
            65520.0,
            1e9,
            -1e9,
        ]);
        x.extend([
            5.96e-8,
            2.98e-8,
            2.980_232_4e-8,
            1e-10,
            -6.1e-5,
            6.097_555e-5,
            f32::INFINITY,
        ]);
        // SAFETY: the processor has what the kernels need.
        let got = unsafe { values(&x) };
        let bits = |x: &[f32]| x.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&got), bits(&x.iter().map(|&x| value(x)).collect::<Vec<_>>()));
    }

    /// Several inputs at once give the same bits as one at a time.
    #[test]
    fn dots_agree_however_many_inputs() {
        if !available() {
            return;
        }
        let random = |i: u32| (i.wrapping_mul(2_654_435_761).rotate_left(13) >> 12) as f32 / 4096.0 - 128.0;
        let weights: Vec<f32> = (0..576).map(random).collect();
        let xs: Vec<Vec<f32>> = (1..=9)
            .map(|n| (0..576).map(|i| random(i + n * 1000)).collect())
            .collect();
        // SAFETY: the processor has what the kernels need.
        unsafe {
            let alone: Vec<f32> = xs.iter().map(|x| dots(&weights, [&x[..]])[0]).collect();
            for count in 1..=9 {
                let together: Vec<&[f32]> = xs[..count].iter().map(|x| &x[..]).collect();
                let mut products = vec![0.0; count];
                each_dot(&weights, &together, |n, product| products[n] = product);
                let bits = |x: &[f32]| x.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
                assert_eq!(bits(&products), bits(&alone[..count]));
            }
        }
    }
}

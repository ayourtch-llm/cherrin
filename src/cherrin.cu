// The CUDA version of cherrin.metal, compiled at run time by NVRTC. See docs/FORMAT.md for the weights.
//
// Compiled with -fmad=false: the compiler may not choose where to fuse, or variants of a kernel would
// round differently. Hot loops say `fma` themselves.
//
// Parameter structs must match those in src/model/cuda.rs and src/cuda.rs, field by field.

typedef unsigned char u8;
typedef unsigned short u16;
typedef unsigned int u32;

#define FN __device__ __forceinline__
#define KERNEL extern "C" __global__ void
// Threads wait for each value they load before they get to the next instruction that needs it, and memory takes
// hundreds of cycles. In unrolled loops the compiler moves loads to the front, so there's one wait for all of them.
#define UNROLL _Pragma("unroll")

constexpr u32 LANES = 32;
#define INF __uint_as_float(0x7F800000u) // NVRTC has no INFINITY.

/// Sum over a warp, the same in every lane.
FN float warp_sum(float x) {
    for (u32 n = 16; n > 0; n /= 2) x += __shfl_xor_sync(~0u, x, n);
    return x;
}

/// Add up 32 values over a warp at once. Lane `i` gets the sum of `x[i]`, the same as from `warp_sum`, but this
/// takes 31 shuffles for all of them instead of 5 for each.
template <int HALF = 16> FN float warp_sums(float *x, u32 lane) {
    // Lanes with this bit set go on with the upper half of the values, and the others with the lower.
    const bool upper = lane & HALF;
    UNROLL for (int i = 0; i < HALF; i++) {
        const float keep = upper ? x[i + HALF] : x[i], give = upper ? x[i] : x[i + HALF];
        x[i] = keep + __shfl_xor_sync(~0u, give, HALF);
    }
    if constexpr (HALF > 1) return warp_sums<HALF / 2>(x, lane);
    return x[0];
}

FN float warp_max(float x) {
    for (u32 n = 16; n > 0; n /= 2) x = fmaxf(x, __shfl_xor_sync(~0u, x, n));
    return x;
}

FN float from_half(u16 x) {
    float out;
    asm("cvt.f32.f16 %0, %1;" : "=f"(out) : "h"(x));
    return out;
}

FN u16 to_half(float x) {
    u16 out;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(out) : "f"(x));
    return out;
}

FN float flip(float x, u32 sign_bit) { return __uint_as_float(__float_as_uint(x) ^ (sign_bit & 0x80000000u)); }

FN void add_products(const float *w, float4 v, float &sum) {
    sum = fmaf(w[0], v.x, sum);
    sum = fmaf(w[1], v.y, sum);
    sum = fmaf(w[2], v.z, sum);
    sum = fmaf(w[3], v.w, sum);
}

// Matrix products for `W` inputs. Decoded weights are shared by all inputs.
//
// Every row is cut into the same four parts, which are summed on their own and then added in order. With few
// inputs, the four warps of a block take a part each, as there are too few rows to fill the GPU, and read the
// inputs where they are.
//
// With many, each warp takes all parts of `WIDE_ROWS` rows per lane, and a block's warps share a copy of the inputs.
// A warp can't issue an instruction every cycle, so a scheduler needs four or more warps to stay busy, and those
// only fit with under 128 registers each. That's why these kernels have small loops.

constexpr u32 PARTS = 4;

template <int W> constexpr bool NARROW = W <= 4;
/// Rows per lane with many inputs. More would need too many registers.
constexpr int WIDE_ROWS = 2;

/// Where few inputs are.
template <int W> struct Inputs {
    const float4 *at[W];

    FN void apply(const float *w, u32 i, float *sums) const {
        UNROLL for (int n = 0; n < W; n++) add_products(w, at[n][i], sums[n]);
    }
};

// ---- Trellis weights. Each lane decodes one row.

/// Threads per block of the matrix kernels: one warp per part.
constexpr u32 MUL_THREADS = 128;
constexpr u32 CHUNK = 576;

/// One iteration's bits as 32-bit words, first bit on top. A last half word is in the top half.
template <int RATE> FN void load_words(const u8 *at, u32 lane, u32 *w) {
    if (RATE == 8) {
        const uint4 a = ((const uint4 *)at)[lane];
        w[0] = a.x, w[1] = a.y, w[2] = a.z, w[3] = a.w;
        return;
    }
    const uint2 a = ((const uint2 *)at)[lane];
    w[0] = a.x, w[1] = a.y;
    if (RATE == 5) w[2] = u32(((const u16 *)(at + LANES * 8))[lane]) << 16;
    if (RATE == 6 || RATE == 7) w[2] = ((const u32 *)(at + LANES * 8))[lane];
    if (RATE == 7) w[3] = u32(((const u16 *)(at + LANES * 12))[lane]) << 16;
}

/// A word that ends with the last 16 bits.
template <int RATE> FN u32 last_bits(const u32 *w) {
    return RATE == 4 ? w[1] : RATE == 5 ? w[2] >> 16 : RATE == 6 ? w[2] : RATE == 7 ? w[3] >> 16 : w[3];
}

/// Four weights, times 32.
FN void decode(u32 x, const u32 *lut, float *w) {
    x ^= x >> 8;
    x = (x * 0x88B5) & 0xFFFF;
    x ^= x >> 7;
    x = (x * 0xDB2D) & 0xFFFF;
    x ^= x >> 9;
    const u32 entry = lut[x & 1023];
    const u32 packed = __funnelshift_r(entry, entry, (x >> 14) * 8);
    w[0] = flip(float((signed char)(packed)), x << 21);
    w[1] = flip(float((signed char)(packed >> 8)), x << 20);
    w[2] = flip(float((signed char)(packed >> 16)), x << 19);
    w[3] = flip(float((signed char)(packed >> 24)), x << 18);
}

/// Add iterations `from..to` of a row. A chunk has nine.
template <int RATE, int W>
FN void trellis_part(const u8 *row, const Inputs<W> &x, const u32 *lut, u32 from, u32 to, u32 lane, float *sums) {
    constexpr int ITERATIONS = 9, LEN = 64 * RATE;
    u32 w[4], before;
    for (u32 iteration = from; iteration < to; iteration++) {
        const u32 in_chunk = iteration % ITERATIONS;
        if (in_chunk == 0 || iteration == from) {
            // The state continues from the iteration before, or from the end of the stream.
            const int previous = int(iteration) + (in_chunk == 0 ? ITERATIONS - 1 : -1);
            load_words<RATE>(row + previous * LEN, lane, w);
            before = last_bits<RATE>(w);
        }
        load_words<RATE>(row + iteration * LEN, lane, w);
        UNROLL for (int step = 0; step < 16; step++) {
            const int end = RATE * (step + 1), word = (end - 1) / 32;
            const u32 high = word > 0 ? w[word - 1] : before;
            float weights[4];
            decode(__funnelshift_r(w[word], high, 32 * (word + 1) - end) & 0xFFFF, lut, weights);
            x.apply(weights, iteration * 16 + step, sums);
        }
        before = last_bits<RATE>(w);
    }
}

template <int W>
FN void trellis_part(u32 rate, const u8 *row, const Inputs<W> &x, const u32 *lut, u32 from, u32 to, u32 lane, float *sums) {
    switch (rate) {
    case 4: trellis_part<4, W>(row, x, lut, from, to, lane, sums); break;
    case 5: trellis_part<5, W>(row, x, lut, from, to, lane, sums); break;
    case 6: trellis_part<6, W>(row, x, lut, from, to, lane, sums); break;
    case 7: trellis_part<7, W>(row, x, lut, from, to, lane, sums); break;
    case 8: trellis_part<8, W>(row, x, lut, from, to, lane, sums); break;
    }
}

/// Steps of inputs that a block of a wide kernel keeps in shared memory.
constexpr u32 TILE_STEPS = 48;

/// Words that hold an iteration's bits.
template <int RATE> constexpr int WORDS = (RATE * 16 + 31) / 32;

/// Like `trellis_part`, for `WIDE_ROWS` rows that are `row_len` bytes apart, and inputs that were copied to
/// shared memory as [step][input], from iteration `first` on.
///
/// The steps are a real loop, and the words are shifted instead of indexed. Fully unrolled, the compiler loads
/// inputs far ahead and needs 254 registers for 16 of them, against 96 here, and ten times the code.
template <int RATE, int W>
FN void trellis_tile(const u8 *rows, size_t row_len, const float4 *x, const u32 *lut, u32 first, u32 from, u32 to, u32 lane, float (*sums)[W]) {
    constexpr int ITERATIONS = 9, LEN = 64 * RATE, N = WORDS<RATE>, R = WIDE_ROWS;
    u32 w[R][4], state[R];
    x += size_t(from - first) * 16 * W;
    for (u32 iteration = from; iteration < to; iteration++) {
        const u32 in_chunk = iteration % ITERATIONS;
        if (in_chunk == 0 || iteration == from) {
            // The state continues from the iteration before, or from the end of the stream.
            const int previous = int(iteration) + (in_chunk == 0 ? ITERATIONS - 1 : -1);
            UNROLL for (int r = 0; r < R; r++) {
                load_words<RATE>(rows + r * row_len + previous * LEN, lane, w[r]);
                state[r] = last_bits<RATE>(w[r]) & 0xFFFF;
            }
        }
        UNROLL for (int r = 0; r < R; r++) load_words<RATE>(rows + r * row_len + iteration * LEN, lane, w[r]);
        _Pragma("unroll 4") for (u32 step = 0; step < 16; step++) {
            float weights[R][4];
            UNROLL for (int r = 0; r < R; r++) {
                // The next bits come out at the top, and the words move up.
                state[r] = __funnelshift_l(w[r][0], state[r], RATE) & 0xFFFF;
                UNROLL for (int k = 0; k + 1 < N; k++) w[r][k] = __funnelshift_l(w[r][k + 1], w[r][k], RATE);
                w[r][N - 1] <<= RATE;
                decode(state[r], lut, weights[r]);
            }
            UNROLL for (int n = 0; n < W; n++) {
                const float4 v = x[n];
                UNROLL for (int r = 0; r < R; r++) add_products(weights[r], v, sums[r][n]);
            }
            x += W;
        }
    }
}

template <int W>
FN void trellis_tile(u32 rate, const u8 *rows, size_t row_len, const float4 *x, const u32 *lut, u32 first, u32 from, u32 to, u32 lane, float (*sums)[W]) {
    switch (rate) {
    case 4: trellis_tile<4, W>(rows, row_len, x, lut, first, from, to, lane, sums); break;
    case 5: trellis_tile<5, W>(rows, row_len, x, lut, first, from, to, lane, sums); break;
    case 6: trellis_tile<6, W>(rows, row_len, x, lut, first, from, to, lane, sums); break;
    case 7: trellis_tile<7, W>(rows, row_len, x, lut, first, from, to, lane, sums); break;
    case 8: trellis_tile<8, W>(rows, row_len, x, lut, first, from, to, lane, sums); break;
    }
}

/// Constant factor of trellis weights.
constexpr float TRELLIS_SCALE = 8.0f / 9.0f / 32.0f;

// ---- Grouped weights: 3, 4 or 5 bits, with one scale per group.

/// Levels of the 3-bit format, then 4, then 5.
constexpr u32 LEVELS = 8 + 16 + 32;

/// Add groups `from..to` of a row.
template <int BITS, int W>
FN void grouped_part(const u8 *row, const float *scales, const Inputs<W> &x, const float *all_levels, u32 from, u32 to, u32 lane, float *sums) {
    constexpr u32 GROUP = BITS == 5 ? 64 : 128, SEGMENT = LANES * 16, LEN = LANES * GROUP * BITS / 8;
    constexpr int LOW = BITS == 3 ? 2 : 4, SEGMENTS = BITS == 4 ? 4 : 2, PER_WORD = 32 / LOW;
    const float *levels = all_levels + (BITS == 3 ? 0 : BITS == 4 ? 8 : 24);
    u32 i = from * (GROUP / 4);
    for (u32 g = from; g < to; g++) {
        const float scale = scales[g * LANES + lane];
        const u8 *at = row + g * LEN;
        UNROLL for (int s = 0; s < SEGMENTS; s++) {
            // Low bits, and high bits in the order of the weights.
            u32 lows[4], high[2] = {0, 0};
            const uint4 low = ((const uint4 *)(at + s * SEGMENT))[lane];
            lows[0] = low.x, lows[1] = low.y, lows[2] = low.z, lows[3] = low.w;
            if (BITS == 3) {
                const uint2 h = *(const uint2 *)(at + 2 * SEGMENT + lane * 16 + s * 8);
                high[0] = h.x, high[1] = h.y;
            }
            if (BITS == 5) high[0] = *(const u32 *)(at + 2 * SEGMENT + lane * 8 + s * 4);
            UNROLL for (int j = 0; j < 4; j++) {
                UNROLL for (int k = 0; k < PER_WORD; k += 4) {
                    float w[4];
                    UNROLL for (int m = 0; m < 4; m++) {
                        const int bit = j * PER_WORD + k + m;
                        u32 code = (lows[j] >> ((k + m) * LOW)) & ((1 << LOW) - 1);
                        if (BITS != 4) code |= ((high[bit / 32] >> (bit % 32)) & 1) << LOW;
                        w[m] = levels[code] * scale;
                    }
                    x.apply(w, i++, sums);
                }
            }
        }
    }
}

/// Like `grouped_part`, for `WIDE_ROWS` rows that are `row_len` bytes and `row_scales` scales apart, and inputs
/// that were copied to shared memory as [step][input], from group `first` on. A small loop, with words that are
/// shifted instead of indexed, for the same reasons as `trellis_tile`.
template <int BITS, int W>
FN void grouped_tile(const u8 *rows, size_t row_len, const float *scales, u32 row_scales, const float4 *x, const float *all_levels,
                     u32 first, u32 from, u32 to, u32 lane, float (*sums)[W]) {
    constexpr u32 GROUP = BITS == 5 ? 64 : 128, SEGMENT = LANES * 16, LEN = LANES * GROUP * BITS / 8;
    constexpr int LOW = BITS == 3 ? 2 : 4, SEGMENTS = BITS == 4 ? 4 : 2, PER_WORD = 32 / LOW, R = WIDE_ROWS;
    const float *levels = all_levels + (BITS == 3 ? 0 : BITS == 4 ? 8 : 24);
    x += size_t(from - first) * (GROUP / 4) * W;
    for (u32 g = from; g < to; g++) {
        float scale[R];
        UNROLL for (int r = 0; r < R; r++) scale[r] = scales[r * row_scales + g * LANES + lane];
        for (int s = 0; s < SEGMENTS; s++) {
            // Low bits, and high bits in the order of the weights.
            u32 lows[R][4], high[R][2];
            UNROLL for (int r = 0; r < R; r++) {
                const u8 *at = rows + r * row_len + g * LEN;
                const uint4 low = ((const uint4 *)(at + s * SEGMENT))[lane];
                lows[r][0] = low.x, lows[r][1] = low.y, lows[r][2] = low.z, lows[r][3] = low.w;
                high[r][0] = high[r][1] = 0;
                if (BITS == 3) {
                    const uint2 h = *(const uint2 *)(at + 2 * SEGMENT + lane * 16 + s * 8);
                    high[r][0] = h.x, high[r][1] = h.y;
                }
                if (BITS == 5) high[r][0] = *(const u32 *)(at + 2 * SEGMENT + lane * 8 + s * 4);
            }
            // Four codes at a time come out at the bottom of the first words, which then move down.
            for (int step = 0; step < PER_WORD; step++) {
                float w[R][4];
                UNROLL for (int r = 0; r < R; r++) {
                    UNROLL for (int m = 0; m < 4; m++) {
                        u32 code = (lows[r][0] >> (m * LOW)) & ((1 << LOW) - 1);
                        if (BITS != 4) code |= ((high[r][0] >> m) & 1) << LOW;
                        w[r][m] = levels[code] * scale[r];
                    }
                    UNROLL for (int k = 0; k < 3; k++) lows[r][k] = __funnelshift_r(lows[r][k], lows[r][k + 1], 4 * LOW);
                    lows[r][3] >>= 4 * LOW;
                    if (BITS != 4) {
                        high[r][0] = __funnelshift_r(high[r][0], high[r][1], 4);
                        high[r][1] >>= 4;
                    }
                }
                UNROLL for (int n = 0; n < W; n++) {
                    const float4 v = x[n];
                    UNROLL for (int r = 0; r < R; r++) add_products(w[r], v, sums[r][n]);
                }
                x += W;
            }
        }
    }
}

/// Four values, stored as f32 or f16.
FN void load_four(const float *from, u32 i, float *out) {
    const float4 x = ((const float4 *)from)[i];
    out[0] = x.x, out[1] = x.y, out[2] = x.z, out[3] = x.w;
}

FN void load_four(const u16 *from, u32 i, float *out) {
    const ushort4 x = ((const ushort4 *)from)[i];
    out[0] = from_half(x.x), out[1] = from_half(x.y), out[2] = from_half(x.z), out[3] = from_half(x.w);
}

/// `row . x`, with the row split across a warp.
template <typename T> FN float dense_row(const T *row, const float *x, u32 cols, u32 lane) {
    float sum = 0;
    _Pragma("unroll 6") for (u32 i = lane; i < cols / 4; i += LANES) {
        float w[4];
        load_four(row, i, w);
        add_products(w, ((const float4 *)x)[i], sum);
    }
    return warp_sum(sum);
}

/// One matrix, in any format, and where its input and output are.
struct Job {
    const u8 *payload;
    const float *x, *scales;
    float *out;
    /// Blocks of 32 rows, or single rows of dense matrices.
    u32 rows;
    /// Bits of grouped formats, 10 more than the rate of trellis ones, or for dense ones 0 (f32) or 1 (f16).
    u32 kind;
    /// Chunks (trellis), groups (grouped) or columns (dense) per row.
    u32 parts;
    /// Values from one input or output to the next.
    u32 x_stride, out_stride;
    u32 unused;
};

constexpr u32 MAX_JOBS = 8;

struct Multiply {
    /// Only needed for trellis matrices.
    const u32 *lut;
    const float *levels;
    /// The first input to use.
    u32 first;
    u32 jobs;
    Job job[MAX_JOBS];
};

/// The table is read at a different place by every lane, which constant memory is slow at.
FN void share_lut(u32 *to, const u32 *lut) {
    for (u32 i = threadIdx.x; i < 1024; i += blockDim.x) to[i] = lut[i];
}

/// `row . x` for `W` inputs that are `stride` floats apart, each summed as in `dense_row`. The row is read once.
template <int W, typename T> FN void dense_rows(const T *row, const float *x, u32 stride, u32 cols, u32 lane, float *sums) {
    UNROLL for (int n = 0; n < W; n++) sums[n] = 0;
    _Pragma("unroll (W == 1 ? 6 : 1)") for (u32 i = lane; i < cols / 4; i += LANES) {
        float w[4];
        load_four(row, i, w);
        UNROLL for (int n = 0; n < W; n++) add_products(w, ((const float4 *)(x + n * stride))[i], sums[n]);
    }
    UNROLL for (int n = 0; n < W; n++) sums[n] = warp_sum(sums[n]);
}

/// Rows of a job, counted as above, that one block handles. `Job::blocks` in src/cuda.rs must agree.
template <int W> FN u32 rows_per_block(u32 kind) {
    return kind <= 1 ? PARTS : NARROW<W> ? 1 : PARTS * WIDE_ROWS;
}

/// Compute a row for few inputs. Each warp adds a part of the row's `units` with `add(from, to, sums)`, and the
/// first one stores their sum times `scale()` at `place(n)`, unless that is null.
template <int W, typename Add, typename Place, typename Scale>
FN void in_parts(u32 units, float (*shared)[LANES * W], Add add, Place place, Scale scale) {
    const u32 lane = threadIdx.x % LANES, warp = threadIdx.x / LANES;
    float sums[W];
    UNROLL for (int n = 0; n < W; n++) sums[n] = 0;
    add(units * warp / PARTS, units * (warp + 1) / PARTS, sums);
    UNROLL for (int n = 0; n < W; n++) shared[warp][lane * W + n] = sums[n];
    __syncthreads();
    if (warp > 0) return;
    UNROLL for (int n = 0; n < W; n++) {
        float sum = shared[0][lane * W + n];
        UNROLL for (u32 part = 1; part < PARTS; part++) sum += shared[part][lane * W + n];
        if (float *out = place(n)) *out = sum * scale();
    }
}

/// A block's 32 rows of a job, for few inputs. `table` is what weights are looked up in.
template <int W, bool TRELLIS, typename T>
FN void narrow_rows(const Job &job, u32 row, const Inputs<W> &x, float *out, const T *table, float (*shared)[LANES * W]) {
    const u32 lane = threadIdx.x % LANES;
    if (row >= job.rows) return;
    const u32 bits = TRELLIS ? job.kind - 10 : job.kind;
    const size_t row_len = size_t(job.parts) * (TRELLIS ? CHUNK * bits : LANES * (bits == 5 ? 64 : 128) * bits / 8);
    const u8 *at = job.payload + row * row_len;
    const float *scales = job.scales + (TRELLIS ? row * LANES + lane : row * job.parts * LANES);
    auto add = [&](u32 from, u32 to, float *sums) {
        if constexpr (TRELLIS) {
            trellis_part<W>(bits, at, x, table, from, to, lane, sums);
        } else {
            switch (bits) {
            case 3: grouped_part<3, W>(at, scales, x, table, from, to, lane, sums); break;
            case 4: grouped_part<4, W>(at, scales, x, table, from, to, lane, sums); break;
            case 5: grouped_part<5, W>(at, scales, x, table, from, to, lane, sums); break;
            }
        }
    };
    in_parts<W>(
        TRELLIS ? job.parts * 9 : job.parts, shared, add, [&](int n) { return out + n * job.out_stride + row * LANES; },
        [&]() { return TRELLIS ? scales[0] * TRELLIS_SCALE : 1.0f; });
}

/// A block's 256 rows of a job, for many inputs. Its warps go through the columns together, a tile at a time, as
/// they share the inputs. `table` is what weights are looked up in.
template <int W, bool TRELLIS, typename T>
FN void wide_rows(const Job &job, u32 block, const float *start, float *out, const T *table, float4 *x) {
    constexpr int R = WIDE_ROWS;
    const u32 lane = threadIdx.x % LANES;
    const u32 row = (block * PARTS + threadIdx.x / LANES) * R, bits = TRELLIS ? job.kind - 10 : job.kind;
    // A unit is an iteration of a trellis matrix, or a group of a grouped one.
    const u32 steps = TRELLIS || bits == 5 ? 16 : 32, units = TRELLIS ? job.parts * 9 : job.parts, tile = TILE_STEPS / steps;
    // Past the end, a warp only helps copying the inputs.
    const bool working = row < job.rows;
    const u32 count = working ? min(job.rows - row, u32(R)) : 0;
    const size_t row_len = size_t(job.parts) * (TRELLIS ? CHUNK * bits : LANES * (bits == 5 ? 64 : 128) * bits / 8);
    const u8 *at = job.payload + (working ? row : 0) * row_len;
    // If only one row is left, it's computed twice and stored once.
    const size_t step = count == R ? row_len : 0;
    const u32 row_scales = job.parts * LANES, scale_step = step ? row_scales : 0;
    const float *scales = job.scales + (!working ? 0 : TRELLIS ? row * LANES + lane : row * row_scales);
    // This thread copies the same input every time.
    const float4 *from = (const float4 *)(start + (threadIdx.x % W) * job.x_stride);
    float sums[R][W];
    for (u32 part = 0; part < PARTS; part++) {
        const u32 end = units * (part + 1) / PARTS;
        UNROLL for (int r = 0; r < R; r++) UNROLL for (int n = 0; n < W; n++) sums[r][n] = 0;
        for (u32 first = units * part / PARTS; first < end; first += tile) {
            const u32 last = min(first + tile, end);
            for (u32 i = threadIdx.x; i < (last - first) * steps * W; i += blockDim.x) x[i] = from[first * steps + i / W];
            __syncthreads();
            if (working) {
                if constexpr (TRELLIS) {
                    trellis_tile<W>(bits, at, step, x, table, first, first, last, lane, sums);
                } else {
                    switch (bits) {
                    case 3: grouped_tile<3, W>(at, step, scales, scale_step, x, table, first, first, last, lane, sums); break;
                    case 4: grouped_tile<4, W>(at, step, scales, scale_step, x, table, first, first, last, lane, sums); break;
                    case 5: grouped_tile<5, W>(at, step, scales, scale_step, x, table, first, first, last, lane, sums); break;
                    }
                }
            }
            __syncthreads();
        }
        UNROLL for (int r = 0; r < R; r++) {
            if (r >= int(count)) break;
            const float factor = TRELLIS && part == PARTS - 1 ? scales[r * LANES] * TRELLIS_SCALE : 1.0f;
            UNROLL for (int n = 0; n < W; n++) {
                float *to = out + n * job.out_stride + (row + r) * LANES;
                *to = (part == 0 ? sums[r][n] : *to + sums[r][n]) * factor;
            }
        }
    }
}

/// Several matrices at once, as small ones don't fill the GPU. The grid is blocks by groups of `W` inputs.
template <int W> FN void multiply(const Multiply &p) {
    __shared__ u32 lut[1024];
    __shared__ float levels[LEVELS];
    __shared__ float shared[NARROW<W> ? PARTS : 1][LANES * W];
    __shared__ float4 tile[NARROW<W> ? 1 : TILE_STEPS * W];
    if (p.lut) share_lut(lut, p.lut);
    if (threadIdx.x < LEVELS) levels[threadIdx.x] = p.levels[threadIdx.x];
    __syncthreads();

    const u32 lane = threadIdx.x % LANES, warp = threadIdx.x / LANES, first = p.first + blockIdx.y * W;
    u32 block = blockIdx.x, j = 0;
    for (; j < p.jobs; j++) {
        const u32 per_block = rows_per_block<W>(p.job[j].kind), blocks = (p.job[j].rows + per_block - 1) / per_block;
        if (block < blocks) break;
        block -= blocks;
    }
    if (j == p.jobs) return;
    const Job &job = p.job[j];
    const float *start = job.x + first * job.x_stride;

    if (job.kind <= 1) {
        const u32 row = block * PARTS + warp;
        if (row >= job.rows) return;
        float sums[W];
        if (job.kind == 0) dense_rows<W>((const float *)job.payload + row * job.parts, start, job.x_stride, job.parts, lane, sums);
        else dense_rows<W>((const u16 *)job.payload + row * job.parts, start, job.x_stride, job.parts, lane, sums);
        if (lane == 0) {
            UNROLL for (int n = 0; n < W; n++) job.out[(first + n) * job.out_stride + row] = sums[n];
        }
        return;
    }
    float *out = job.out + first * job.out_stride + lane;
    if constexpr (!NARROW<W>) {
        if (job.kind > 10) wide_rows<W, true>(job, block, start, out, lut, tile);
        else wide_rows<W, false>(job, block, start, out, levels, tile);
        return;
    }
    Inputs<W> x;
    UNROLL for (int n = 0; n < W; n++) x.at[n] = (const float4 *)(start + n * job.x_stride);
    if (job.kind > 10) narrow_rows<W, true>(job, block, x, out, lut, shared);
    else narrow_rows<W, false>(job, block, x, out, levels, shared);
}

KERNEL multiply_16(Multiply p) { multiply<16>(p); }
KERNEL multiply_8(Multiply p) { multiply<8>(p); }
KERNEL multiply_4(Multiply p) { multiply<4>(p); }
KERNEL multiply_2(Multiply p) { multiply<2>(p); }
KERNEL multiply_1(Multiply p) { multiply<1>(p); }

// ---- The rest of the model, for a batch of consecutive tokens. Per-token values are stored one token
// after another.

constexpr u32 HIDDEN = 2304;
constexpr u32 INNER = 1152;
constexpr u32 HEADS = 24;
constexpr u32 HEAD_DIM = 128;
constexpr u32 KV_DIM = 1024;
constexpr u32 KV_HEADS = KV_DIM / HEAD_DIM;
constexpr u32 THREADS = 256;
constexpr u32 WARPS = THREADS / LANES;
constexpr u32 EXTENT = 1024;
constexpr u32 EXPERTS = 128;
constexpr u32 TOP_K = 8;
constexpr u32 MAX_STATES = 6;
constexpr u32 GATE_RANK = 64;
constexpr u32 MESSAGES = 48;
constexpr float EPS = 1e-6f;

FN float sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }
FN float softcap(float x, float cap) { return tanhf(x / cap) * cap; }

/// Sum over the whole block.
FN float block_sum(float x, float *scratch) {
    x = warp_sum(x);
    if (threadIdx.x % LANES == 0) scratch[threadIdx.x / LANES] = x;
    __syncthreads();
    x = 0;
    for (u32 i = 0; i < WARPS; i++) x += scratch[i];
    __syncthreads();
    return x;
}

struct Rotation {
    const float *signs, *q;
    u32 blocks, size;
};

/// The stages of a Hadamard transform that combine values `DONE` to `DONE * R / 2` apart. Each thread does all of
/// them for `R` values in registers, which takes fewer barriers than a stage at a time and gives the same sums.
template <int TOTAL, int DONE, int R> FN void hadamard_pass(float *x) {
    for (u32 n = threadIdx.x; n < TOTAL / R; n += THREADS) {
        const u32 start = n / DONE * DONE * R + n % DONE;
        float v[R];
        UNROLL for (int i = 0; i < R; i++) v[i] = x[start + i * DONE];
        UNROLL for (int half = 1; half < R; half *= 2) {
            UNROLL for (int i = 0; i < R; i++) {
                if (i & half) continue;
                const float a = v[i], b = v[i + half];
                v[i] = a + b;
                v[i + half] = a - b;
            }
        }
        UNROLL for (int i = 0; i < R; i++) x[start + i * DONE] = v[i];
    }
    __syncthreads();
}

/// Rotate `x` in place, then write it out: signs, a Hadamard transform per block, then a mix of blocks.
template <int BLOCKS, int SIZE> FN void rotate_out(float *x, const Rotation &r, float *out) {
    constexpr u32 TOTAL = BLOCKS * SIZE, EACH = (TOTAL + THREADS - 1) / THREADS;
    __shared__ float q[BLOCKS * BLOCKS];
    const u32 tid = threadIdx.x;
    if (tid < BLOCKS * BLOCKS) q[tid] = r.q[tid];
    float signs[EACH];
    UNROLL for (u32 n = 0; n < EACH; n++) signs[n] = tid + n * THREADS < TOTAL ? r.signs[tid + n * THREADS] : 0.0f;
    UNROLL for (u32 n = 0; n < EACH; n++) if (tid + n * THREADS < TOTAL) x[tid + n * THREADS] *= signs[n];
    __syncthreads();
    if constexpr (SIZE == 128) {
        hadamard_pass<TOTAL, 1, 16>(x);
        hadamard_pass<TOTAL, 16, 8>(x);
    } else if constexpr (SIZE == 256) {
        hadamard_pass<TOTAL, 1, 16>(x);
        hadamard_pass<TOTAL, 16, 16>(x);
    } else {
        static_assert(SIZE == 1024);
        hadamard_pass<TOTAL, 1, 16>(x);
        hadamard_pass<TOTAL, 16, 8>(x);
        hadamard_pass<TOTAL, 128, 8>(x);
    }
    // From the parameter, as the compiler rounds a constant differently than the GPU does if the size is 128.
    const float scale = rsqrtf(float(r.size));
    for (u32 i = tid; i < TOTAL; i += THREADS) {
        const u32 block = i / SIZE, at = i % SIZE;
        float sum = 0;
        UNROLL for (u32 j = 0; j < BLOCKS; j++) sum = fmaf(q[block * BLOCKS + j], x[j * SIZE + at], sum);
        out[i] = sum * scale;
    }
}

/// Mix normalized states, weighted by their similarity to a query.
FN void attend_states(const float *const *states, u32 count, const float *query, u32 token, float *out,
                      float (*scratch)[LANES]) {
    constexpr u32 EACH = HIDDEN / THREADS;
    const u32 tid = threadIdx.x, lane = tid % LANES, warp = tid / LANES;
    const u32 shift = token * HIDDEN + tid;
    // Load everything before using any of it. Missing states are copies of the first, and get no weight.
    float x[MAX_STATES][EACH], q[EACH];
    UNROLL for (u32 s = 0; s < MAX_STATES; s++) {
        const float *state = (s < count ? states[s] : states[0]) + shift;
        UNROLL for (u32 n = 0; n < EACH; n++) x[s][n] = state[n * THREADS];
    }
    UNROLL for (u32 n = 0; n < EACH; n++) q[n] = query[tid + n * THREADS];
    // For each state, its square and its product with the query.
    float sums[LANES] = {};
    UNROLL for (u32 s = 0; s < MAX_STATES; s++) {
        UNROLL for (u32 n = 0; n < EACH; n++) {
            sums[s * 2] = fmaf(x[s][n], x[s][n], sums[s * 2]);
            sums[s * 2 + 1] = fmaf(x[s][n], q[n], sums[s * 2 + 1]);
        }
    }
    scratch[warp][lane] = warp_sums(sums, lane);
    __syncthreads();
    float scales[MAX_STATES], scores[MAX_STATES], top = -INF, total = 0;
    UNROLL for (u32 s = 0; s < MAX_STATES; s++) {
        float square = 0, product = 0;
        UNROLL for (u32 g = 0; g < WARPS; g++) square += scratch[g][s * 2], product += scratch[g][s * 2 + 1];
        scales[s] = rsqrtf(square / HIDDEN + EPS);
        scores[s] = s < count ? product * scales[s] / 48.0f : -INF; // The square root of HIDDEN.
        top = fmaxf(top, scores[s]);
    }
    UNROLL for (u32 s = 0; s < MAX_STATES; s++) total += scores[s] = expf(scores[s] - top);
    UNROLL for (u32 s = 0; s < MAX_STATES; s++) scales[s] *= scores[s] / total;
    UNROLL for (u32 n = 0; n < EACH; n++) {
        float sum = 0;
        UNROLL for (u32 s = 0; s < MAX_STATES; s++) sum = fmaf(scales[s], x[s][n], sum);
        out[tid + n * THREADS] = sum;
    }
    __syncthreads();
}

struct Mix {
    const float *states[MAX_STATES];
    const float *query;
    const u16 *down;
    const float *message_low;
    float *low;
    /// What normalizes a gated input.
    float *scale;
    const float *norm;
    Rotation rotation;
    float *out, *rotated;
    u32 count;
    /// Stop before normalizing, and save the scale for `project_gates`.
    u32 gated;
};

struct Mixes {
    Mix mix[3];
};

/// Build inputs: mix states, normalize and rotate. A count of zero uses the first state as is.
/// The grid is tokens by inputs.
KERNEL mix_inputs(Mixes all) {
    __shared__ float x[HIDDEN];
    __shared__ float pairs[WARPS][LANES];
    __shared__ float scratch[WARPS];
    const Mix &p = all.mix[blockIdx.y];
    const u32 token = blockIdx.x, tid = threadIdx.x, shift = token * HIDDEN;
    if (p.count == 0) {
        UNROLL for (u32 n = 0; n < HIDDEN / THREADS; n++) x[tid + n * THREADS] = p.states[0][shift + tid + n * THREADS];
        __syncthreads();
    } else {
        attend_states(p.states, p.count, p.query, token, x, pairs);
    }
    float square = 0;
    UNROLL for (u32 n = 0; n < HIDDEN / THREADS; n++) square = fmaf(x[tid + n * THREADS], x[tid + n * THREADS], square);
    const float scale = rsqrtf(block_sum(square, scratch) / HIDDEN + EPS);
    if (p.gated) {
        if (tid == 0) p.scale[token] = scale;
        for (u32 i = tid; i < HIDDEN; i += THREADS) p.out[shift + i] = x[i];
        return;
    }
    float norms[HIDDEN / THREADS];
    UNROLL for (u32 n = 0; n < HIDDEN / THREADS; n++) norms[n] = p.norm[tid + n * THREADS];
    UNROLL for (u32 n = 0; n < HIDDEN / THREADS; n++) {
        const u32 i = tid + n * THREADS;
        x[i] *= scale * norms[n];
        p.out[shift + i] = x[i];
    }
    __syncthreads();
    if (!p.rotation.signs) return;
    rotate_out<9, 256>(x, p.rotation, p.rotated + shift);
}

/// The first projection of the message gates, one row per warp. These matrices are large for what they do, so all
/// of the GPU has to help reading them. The grid is groups of four rows, tokens and inputs.
KERNEL project_gates(Mixes all) {
    const Mix &p = all.mix[blockIdx.z];
    const u32 token = blockIdx.y, lane = threadIdx.x % LANES;
    const u32 row = blockIdx.x * (MUL_THREADS / LANES) + threadIdx.x / LANES;
    const float v = dense_row(p.down + row * 2 * HIDDEN, p.out + token * HIDDEN, HIDDEN, lane) * p.scale[token];
    if (lane == 0) p.low[token * GATE_RANK + row] = v + p.message_low[token * MESSAGES * GATE_RANK + row];
}

struct PrepareMessages {
    const float *states[2];
    const float *query;
    const u16 *down;
    float *messages, *lows;
};

/// Mix the previous pass's states into the message for one input of one layer, along with its half
/// of the gate's first projection. The grid is messages by tokens.
KERNEL prepare_messages(PrepareMessages p) {
    __shared__ float x[HIDDEN];
    __shared__ float pairs[WARPS][LANES];
    __shared__ float scratch[WARPS];
    const u32 n = blockIdx.x, token = blockIdx.y, tid = threadIdx.x, lane = tid % LANES;
    const u32 out = token * MESSAGES + n;
    attend_states(p.states, 2, p.query + n * HIDDEN, token, x, pairs);
    float square = 0;
    for (u32 i = tid; i < HIDDEN; i += THREADS) {
        square = fmaf(x[i], x[i], square);
        p.messages[out * HIDDEN + i] = x[i];
    }
    const float scale = rsqrtf(block_sum(square, scratch) / HIDDEN + EPS);
    const u16 *down = p.down + n * GATE_RANK * 2 * HIDDEN + HIDDEN;
    for (u32 r = tid / LANES; r < GATE_RANK; r += WARPS) {
        const float v = dense_row(down + r * 2 * HIDDEN, x, HIDDEN, lane) * scale;
        if (lane == 0) p.lows[out * GATE_RANK + r] = v;
    }
}

struct Blend {
    float *x;
    const float *message, *low;
    const u16 *forget, *gain;
};

struct Blends {
    Blend blend[3];
    /// The first token to handle.
    u32 first, unused;
};

/// The product of a row of `N` with a vector, in one thread.
template <u32 N, typename T> FN float short_dot(const T *row, const float *x) {
    float sum = 0;
    UNROLL for (u32 j = 0; j < N / 4; j++) {
        float w[4];
        load_four(row, j, w);
        add_products(w, ((const float4 *)x)[j], sum);
    }
    return sum;
}

/// Blend messages into inputs, in place, for `W` tokens at a time: they share the gates' weights, which are most of
/// what's loaded. One thread per element; the grid is elements, groups of tokens and inputs.
template <int W> FN void blend_messages(const Blends &all) {
    __shared__ float z[W * GATE_RANK];
    const Blend &p = all.blend[blockIdx.z];
    const u32 first = all.first + blockIdx.y * W, i = blockIdx.x * blockDim.x + threadIdx.x;
    // Every thread needs the same inner vectors. From shared memory, that's cheap.
    for (u32 j = threadIdx.x; j < W * GATE_RANK; j += blockDim.x) z[j] = p.low[first * GATE_RANK + j];
    __syncthreads();
    float a[W], b[W];
    UNROLL for (int n = 0; n < W; n++) a[n] = b[n] = 0;
    UNROLL for (u32 j = 0; j < GATE_RANK / 4; j++) {
        float forget[4], gain[4];
        load_four(p.forget + i * GATE_RANK, j, forget);
        load_four(p.gain + i * GATE_RANK, j, gain);
        UNROLL for (int n = 0; n < W; n++) {
            const float4 low = ((const float4 *)z)[n * (GATE_RANK / 4) + j];
            add_products(forget, low, a[n]);
            add_products(gain, low, b[n]);
        }
    }
    UNROLL for (int n = 0; n < W; n++) {
        const size_t at = size_t(first + n) * HIDDEN + i;
        p.x[at] = (1 - tanhf(a[n])) * p.x[at] + tanhf(b[n]) * p.message[size_t(first + n) * MESSAGES * HIDDEN + i];
    }
}

KERNEL blend_messages_8(Blends p) { blend_messages<8>(p); }
KERNEL blend_messages_1(Blends p) { blend_messages<1>(p); }

/// A low-rank (multiple of 4) correction. `z` is the inner vector; null or rank 0 if there's none.
struct LowRank {
    const u16 *a;
    const float *z;
    u32 rank, unused;

    FN float at(u32 token, u32 row) const {
        if (!z || !rank) return 0.0f;
        const u16 *ar = a + size_t(row) * rank;
        const float *zt = z + size_t(token) * rank;
        float sum = 0;
        const u32 groups = rank / 4;
        for (u32 j = 0; j < groups; j++) {
            float w[4];
            load_four(ar, j, w);
            add_products(w, ((const float4 *)zt)[j], sum);
        }
        return sum;
    }
};

struct PrepareQ {
    const float *q, *rel, *q_scale, *rel_scale;
    LowRank low;
    float *q_out, *rel_out;
    /// Queries are stretched after this many tokens.
    float log_scale_floor;
    u32 position;
};

/// Finish one head's query and position query, in a warp.
FN void prepare_q(const PrepareQ &p, u32 token, u32 h, u32 lane) {
    const float log_scale = 1 + 0.1f * logf(fmaxf((p.position + token + 1) / p.log_scale_floor, 1.0f));
    const u32 q_at = token * HEADS * HEAD_DIM, rel_at = token * HEADS * 16;
    float q[4], square = 0;
    UNROLL for (u32 i = 0; i < 4; i++) {
        const u32 row = h * HEAD_DIM + lane * 4 + i;
        q[i] = (p.q[q_at + row] + p.low.at(token, row)) * p.q_scale[row];
        square = fmaf(q[i], q[i], square);
    }
    float scale = fminf(1.0f, 22.627417f / (sqrtf(warp_sum(square)) + 1e-6f)) * log_scale;
    UNROLL for (u32 i = 0; i < 4; i++) p.q_out[q_at + h * HEAD_DIM + lane * 4 + i] = q[i] * scale;

    const u32 at = h * 16 + lane;
    const float rel = lane < 16 ? p.rel[rel_at + at] * p.rel_scale[at] : 0.0f;
    scale = fminf(1.0f, 8.0f / (sqrtf(warp_sum(rel * rel)) + 1e-6f)) * log_scale;
    if (lane < 16) p.rel_out[rel_at + at] = rel * scale;
}

struct PrepareKv {
    const float *raw, *input, *conv, *project;
    /// Inputs of the last three tokens before this batch, newest first, and where to save the
    /// last ones for the next.
    const float *history;
    float *next_history;
    u16 *cache, *scales;
    u32 dynamic, is_key;
    u32 tokens;
    /// Whether to store bytes.
    u32 small;
    /// Inputs to save: three, and more in case tokens are undone.
    u32 saved;
    /// Where the batch's first token goes in the cache, and where the one at `boundary` in the batch goes, as a ring or
    /// a piece of the text ends there. The others follow these.
    u32 first_entry, boundary, next_entry;
};

struct PrepareHeads {
    PrepareQ q;
    /// For keys and values.
    PrepareKv kv[2];
};

/// Convolve one head's key or value with the last three tokens, normalize it, and store it in the cache, in a warp.
FN void prepare_kv(const PrepareKv &p, u32 token, u32 head, u32 lane) {
    const u32 at = head * HEAD_DIM + lane * 4;
    // Newest first. History starts as zeros.
    float past[4][4];
    UNROLL for (u32 t = 0; t < 4; t++) {
        const float *from = t <= token ? p.raw + (token - t) * KV_DIM : p.history + (t - token - 1) * KV_DIM;
        UNROLL for (u32 i = 0; i < 4; i++) past[t][i] = from[at + i];
    }
    if (token == 0) {
        for (u32 t = 0; t < p.saved; t++) {
            const float *from = t < p.tokens ? p.raw + (p.tokens - 1 - t) * KV_DIM : p.history + (t - p.tokens) * KV_DIM;
            UNROLL for (u32 i = 0; i < 4; i++) p.next_history[t * KV_DIM + at + i] = from[at + i];
        }
    }
    float x[4];
    UNROLL for (u32 i = 0; i < 4; i++) x[i] = past[0][i];
    if (p.dynamic) {
        for (u32 t = 0; t < 4; t++) {
            const float tap = dense_row(p.project + (head * 4 + t) * HIDDEN, p.input + token * HIDDEN, HIDDEN, lane);
            UNROLL for (u32 i = 0; i < 4; i++) x[i] = fmaf(past[t][i], p.conv[t * KV_DIM + at + i] + tap, x[i]);
        }
        UNROLL for (u32 i = 0; i < 4; i++) x[i] /= 3;
    } else {
        const float norm = rsqrtf(5.0f);
        UNROLL for (u32 i = 0; i < 4; i++) {
            const float *taps = p.conv + (at + i) * 4;
            UNROLL for (u32 t = 0; t < 4; t++) x[i] = fmaf(taps[t], past[3 - t][i], x[i]);
            x[i] *= norm;
        }
    }
    float square = 0;
    UNROLL for (u32 i = 0; i < 4; i++) square = fmaf(x[i], x[i], square);
    square = warp_sum(square);
    const float norm = p.is_key ? fminf(1.0f, 22.627417f / (sqrtf(square) + 1e-6f)) : rsqrtf(square / HEAD_DIM + EPS);
    UNROLL for (u32 i = 0; i < 4; i++) x[i] *= norm;
    const size_t entry = token < p.boundary ? p.first_entry + token : p.next_entry + token - p.boundary;
    if (p.small) {
        // Whole multiples of a scale that makes the head's largest value 127.
        const float top = warp_max(fmaxf(fmaxf(fabsf(x[0]), fabsf(x[1])), fmaxf(fabsf(x[2]), fabsf(x[3]))));
        const u16 stored = to_half(top / 127);
        const float scale = from_half(stored);
        signed char *out = (signed char *)p.cache + entry * KV_DIM + at;
        UNROLL for (u32 i = 0; i < 4; i++) {
            out[i] = scale > 0 ? (signed char)fminf(fmaxf(rintf(x[i] / scale), -127.0f), 127.0f) : 0;
        }
        if (lane == 0) p.scales[entry * KV_HEADS + head] = stored;
    } else {
        UNROLL for (u32 i = 0; i < 4; i++) p.cache[entry * KV_DIM + at + i] = to_half(x[i]);
    }
}

/// One warp per head: those of queries, then keys, then values. The grid is groups of four heads by tokens.
KERNEL prepare_heads(PrepareHeads p) {
    const u32 head = blockIdx.x * (MUL_THREADS / LANES) + threadIdx.x / LANES, lane = threadIdx.x % LANES;
    if (head < HEADS) prepare_q(p.q, blockIdx.y, head, lane);
    else prepare_kv(p.kv[(head - HEADS) / KV_HEADS], blockIdx.y, (head - HEADS) % KV_HEADS, lane);
}

struct Attend {
    const float *q, *rel, *sinks, *gate, *profiles;
    /// Each `capacity` entries, used as a ring. Bytes have scales.
    const u16 *keys, *values, *key_scales, *value_scales;
    /// Best score and total weight, then weighted values, by token, head and split.
    float *scores, *sums;
    float *out;
    u32 capacity;
    /// The first token's position, and how many tokens each can see.
    u32 position, window;
    /// Every `splits`th group of earlier tokens goes to the same warp.
    u32 splits;
    /// The first token of the batch to handle.
    u32 first;
    /// With forgetting, in full layers: which pieces of the text are where. There are `splits / PIECE_GROUPS` lists, this
    /// far apart, and each has a count, then for every piece where it starts, its first entry, and the position from
    /// which it's dropped, in rising order. Otherwise null, and a token's entry is its position.
    u32 list_len;
    const u32 *lists;
};

constexpr int SHARED = 3; // Query heads for each key and value head.

template <bool SMALL> FN void load_entry(const u16 *from, size_t at, float *out) {
    if (SMALL) {
        const char4 x = *(const char4 *)((const char *)from + at);
        out[0] = x.x, out[1] = x.y, out[2] = x.z, out[3] = x.w;
    } else {
        const ushort4 x = *(const ushort4 *)(from + at);
        out[0] = from_half(x.x), out[1] = from_half(x.y), out[2] = from_half(x.z), out[3] = from_half(x.w);
    }
}

/// Earlier tokens are handled this many at a time.
constexpr int KEYS = 8;
/// Such groups in a piece of the text, which has 128 tokens.
constexpr int PIECE_GROUPS = 16;

/// One split of the attention over earlier tokens per warp, for one key and value head. The cache is read
/// once for all the query heads that share it, and for `W` tokens. A row is a query head of a token.
///
/// Every `splits`th group of `KEYS` tokens, by absolute position, goes to the same warp. That gives the same
/// sums, in the same order, for any batch.
template <int W, bool SMALL> FN void attend(const Attend &p) {
    constexpr int ROWS = W * SHARED, SCORES = ROWS * KEYS;
    // For each warp: scores and then weights, and how much to keep of the sums so far.
    __shared__ float all_scores[MUL_THREADS / LANES][(SCORES + LANES - 1) / LANES * LANES];
    __shared__ float all_keeps[MUL_THREADS / LANES][ROWS];
    float *scores = all_scores[threadIdx.x / LANES], *keeps = all_keeps[threadIdx.x / LANES];
    const u32 lane = threadIdx.x % LANES, warp = blockIdx.x * (MUL_THREADS / LANES) + threadIdx.x / LANES;
    const u32 kv_head = warp / p.splits, split = warp % p.splits, first = p.first + blockIdx.y * W;
    if (kv_head >= KV_HEADS) return;
    float q[ROWS][4], rel[ROWS], sums[ROWS][4];
    UNROLL for (int r = 0; r < ROWS; r++) {
        const u32 head = (first + r / SHARED) * HEADS + kv_head * SHARED + r % SHARED;
        const float4 x = ((const float4 *)(p.q + head * HEAD_DIM))[lane];
        q[r][0] = x.x, q[r][1] = x.y, q[r][2] = x.z, q[r][3] = x.w;
        rel[r] = lane < 16 ? p.rel[head * 16 + lane] : 0.0f;
        UNROLL for (int i = 0; i < 4; i++) sums[r][i] = 0;
    }
    // Running softmax: everything is relative to the best score so far. Lane `r` has these for row `r`.
    float top = -1e30f, total = 0;
    const float norm = rsqrtf(float(HEAD_DIM));
    const int newest = p.position + first + W - 1;
    const int oldest = max(0, int(p.position + first + 1) - int(p.window)) / KEYS;
    const int start = newest / KEYS;
    // Either way, the newest group comes first.
    const u32 *list = p.lists ? p.lists + split / PIECE_GROUPS * p.list_len : nullptr;
    int left = list ? int(list[0]) : 0;
    for (int next = start - (start + p.splits - split) % p.splits; list ? left > 0 : next >= oldest; next -= p.splits) {
        int group = next;
        u32 begin = u32(group * KEYS) % p.capacity, dropped = ~0u;
        if (list) {
            const u32 *piece = list + 1 + --left * 3, within = split % PIECE_GROUPS * KEYS;
            group = (piece[0] + within) / KEYS, begin = piece[1] + within, dropped = piece[2];
            if (group > start || dropped <= p.position + first) continue;
        }
        float key[KEYS][4], value[KEYS][4], key_scales[KEYS], value_scales[KEYS], profiles[KEYS][W];
        UNROLL for (int k = 0; k < KEYS; k++) {
            const u32 entry = begin + k < p.capacity ? begin + k : (begin + k) % p.capacity;
            const size_t from = size_t(entry) * KV_DIM + kv_head * HEAD_DIM + lane * 4;
            load_entry<SMALL>(p.keys, from, key[k]);
            load_entry<SMALL>(p.values, from, value[k]);
            key_scales[k] = norm;
            if (SMALL) {
                key_scales[k] *= from_half(p.key_scales[entry * KV_HEADS + kv_head]);
                value_scales[k] = from_half(p.value_scales[entry * KV_HEADS + kv_head]);
            }
            UNROLL for (int n = 0; n < W; n++) {
                const int distance = int(p.position + first + n) - (group * KEYS + k);
                const bool near = distance >= 0 && distance < int(EXTENT) && lane < 16;
                profiles[k][n] = near ? p.profiles[distance * 16 + lane] : 0.0f;
            }
        }
        // Constant bounds and indices keep these arrays in registers.
        UNROLL for (int sum = 0; sum < (SCORES + int(LANES) - 1) / int(LANES); sum++) {
            float parts[LANES];
            UNROLL for (int i = 0; i < int(LANES); i++) {
                const int at = sum * LANES + i, k = at / ROWS, r = at % ROWS;
                float score = 0;
                if (at < SCORES) {
                    UNROLL for (int j = 0; j < 4; j++) score = fmaf(q[r][j], key[k][j], score);
                    score = fmaf(rel[r], profiles[k][r / SHARED], score * key_scales[k]);
                }
                parts[i] = score;
            }
            scores[sum * LANES + lane] = warp_sums(parts, lane);
        }
        __syncwarp();
        if (lane < ROWS) {
            // Tokens don't see later ones, past their window, or what was dropped before them. Such scores leave
            // everything unchanged.
            const int distance = int(p.position + first + lane / SHARED) - group * KEYS;
            const bool gone = p.position + first + lane / SHARED >= dropped;
            float mine[KEYS], best = top;
            UNROLL for (int k = 0; k < KEYS; k++) {
                const bool hidden = gone || distance < k || u32(distance - k) >= p.window;
                mine[k] = hidden ? -INF : scores[k * ROWS + lane];
                best = fmaxf(best, mine[k]);
            }
            const float keep = expf(top - best);
            top = best;
            total *= keep;
            UNROLL for (int k = 0; k < KEYS; k++) {
                const float weight = expf(mine[k] - best);
                total += weight;
                scores[k * ROWS + lane] = SMALL ? weight * value_scales[k] : weight;
            }
            keeps[lane] = keep;
        }
        __syncwarp();
        UNROLL for (int r = 0; r < ROWS; r++) {
            const float keep = keeps[r];
            UNROLL for (int i = 0; i < 4; i++) sums[r][i] *= keep;
            UNROLL for (int k = 0; k < KEYS; k++) {
                const float weight = scores[k * ROWS + r];
                UNROLL for (int i = 0; i < 4; i++) sums[r][i] = fmaf(weight, value[k][i], sums[r][i]);
            }
        }
        // The next group overwrites the scores.
        __syncwarp();
    }
    const u32 head = first * HEADS + kv_head * SHARED;
    if (lane < ROWS) {
        const u32 at = (head + lane / SHARED * HEADS + lane % SHARED) * p.splits + split;
        p.scores[at * 2] = top, p.scores[at * 2 + 1] = total;
    }
    UNROLL for (int r = 0; r < ROWS; r++) {
        const u32 at = (head + r / SHARED * HEADS + r % SHARED) * p.splits + split;
        ((float4 *)(p.sums + size_t(at) * HEAD_DIM))[lane] = make_float4(sums[r][0], sums[r][1], sums[r][2], sums[r][3]);
    }
}

KERNEL attend_4(Attend p) { attend<4, false>(p); }
KERNEL attend_2(Attend p) { attend<2, false>(p); }
KERNEL attend_1(Attend p) { attend<1, false>(p); }
KERNEL attend_small_4(Attend p) { attend<4, true>(p); }
KERNEL attend_small_2(Attend p) { attend<2, true>(p); }
KERNEL attend_small_1(Attend p) { attend<1, true>(p); }

/// Combine the splits, for one head per warp. The grid is groups of four heads by tokens.
KERNEL finish_attend(Attend p) {
    const u32 lane = threadIdx.x % LANES;
    const u32 head = blockIdx.y * HEADS + blockIdx.x * (MUL_THREADS / LANES) + threadIdx.x / LANES;
    const float *scores = p.scores + head * p.splits * 2;
    const float4 *sums = (const float4 *)(p.sums + size_t(head) * p.splits * HEAD_DIM) + lane;
    // The sink takes attention weight but contributes nothing.
    const float sink = p.sinks[head];
    float best = sink;
    _Pragma("unroll 16") for (u32 s = 0; s < p.splits; s++) best = fmaxf(best, scores[s * 2]);
    float total = expf(sink - best);
    float4 sum = make_float4(0, 0, 0, 0);
    _Pragma("unroll 8") for (u32 s = 0; s < p.splits; s++) {
        const float scale = expf(scores[s * 2] - best);
        const float4 x = sums[s * LANES];
        total = fmaf(scores[s * 2 + 1], scale, total);
        sum.x = fmaf(x.x, scale, sum.x);
        sum.y = fmaf(x.y, scale, sum.y);
        sum.z = fmaf(x.z, scale, sum.z);
        sum.w = fmaf(x.w, scale, sum.w);
    }
    const u32 at = head * HEAD_DIM + lane * 4;
    p.out[at] = sum.x / total * sigmoid(p.gate[at]);
    p.out[at + 1] = sum.y / total * sigmoid(p.gate[at + 1]);
    p.out[at + 2] = sum.z / total * sigmoid(p.gate[at + 2]);
    p.out[at + 3] = sum.w / total * sigmoid(p.gate[at + 3]);
}

struct Rotate {
    const float *input;
    Rotation rotation;
    float *rotated;
};

template <int BLOCKS, int SIZE> FN void rotate(const Rotate &p) {
    constexpr u32 TOTAL = BLOCKS * SIZE, EACH = TOTAL / THREADS;
    __shared__ float x[TOTAL];
    const float *input = p.input + blockIdx.x * TOTAL + threadIdx.x;
    float mine[EACH];
    UNROLL for (u32 n = 0; n < EACH; n++) mine[n] = input[n * THREADS];
    UNROLL for (u32 n = 0; n < EACH; n++) x[threadIdx.x + n * THREADS] = mine[n];
    __syncthreads();
    rotate_out<BLOCKS, SIZE>(x, p.rotation, p.rotated + blockIdx.x * TOTAL);
}

/// Attention results, one block per token.
KERNEL rotate_attended(Rotate p) { rotate<3, 1024>(p); }

/// The draft model's final state.
KERNEL rotate_state(Rotate p) { rotate<9, 256>(p); }

struct FinishLogits {
    /// Scores of the output layer's three tiers and then of special tokens, for each token of the batch.
    const float *rows[4];
    /// The first row of each, and the end.
    u32 starts[5];
    u32 tokens;
    /// The row of every token of the vocabulary.
    const u32 *row_of_token;
    float *out;
};

/// Sort scores by token, and cap them. The grid is tokens of the vocabulary by those of the batch.
KERNEL finish_logits(FinishLogits p) {
    const u32 token = blockIdx.x * blockDim.x + threadIdx.x;
    if (token >= p.tokens) return;
    const u32 row = p.row_of_token[token];
    u32 tier = 0;
    while (row >= p.starts[tier + 1]) tier++;
    const u32 count = p.starts[tier + 1] - p.starts[tier];
    p.out[blockIdx.y * p.tokens + token] = softcap(p.rows[tier][blockIdx.y * count + row - p.starts[tier]], 30);
}

constexpr u32 NEAREST = 4096;

struct Shortlist {
    const float *logits;
    /// For each token of the batch: how many passed, an unused word, then up to `NEAREST` pairs of token and score.
    u32 *out;
    u32 tokens;
    /// How far below the best a score may be.
    float margin;
};

/// List the tokens that score close to the best, in order. One block per token of the batch. Each thread has a range of
/// the vocabulary, so that the order follows from how many the threads before it found.
KERNEL shortlist(Shortlist p) {
    __shared__ float tops[THREADS];
    __shared__ u32 counts[THREADS];
    const u32 tid = threadIdx.x, each = (p.tokens + THREADS - 1) / THREADS;
    const u32 start = min(tid * each, p.tokens), end = min(start + each, p.tokens);
    const float *logits = p.logits + blockIdx.x * p.tokens;
    u32 *out = p.out + blockIdx.x * (2 + 2 * NEAREST);
    float top = -INF;
    _Pragma("unroll 8") for (u32 i = start; i < end; i++) top = fmaxf(top, logits[i]);
    tops[tid] = top;
    __syncthreads();
    for (u32 t = 0; t < THREADS; t++) top = fmaxf(top, tops[t]);
    const float least = top - p.margin;
    u32 count = 0;
    _Pragma("unroll 8") for (u32 i = start; i < end; i++) count += logits[i] >= least;
    __syncthreads();
    counts[tid] = count;
    __syncthreads();
    u32 at = 0, total = 0;
    for (u32 t = 0; t < THREADS; t++) {
        if (t == tid) at = total;
        total += counts[t];
    }
    if (tid == 0) out[0] = total;
    if (count == 0 || total > NEAREST) return;
    for (u32 i = start; i < end; i++) {
        const float score = logits[i];
        if (score < least) continue;
        out[2 + at * 2] = i;
        out[3 + at * 2] = __float_as_uint(score);
        at++;
    }
}

/// Causal convolution of one channel over a batch's tokens, in order. Also saves the last inputs for the next
/// batch: `saved` of them, newest first.
struct Convolution {
    /// Inputs of the last three tokens, newest first.
    float past[3];
    float taps[4];
    float norm;
    float *next_history;
    /// Tokens that come after the next one.
    u32 left, saved;

    FN Convolution(const float *history, float *next_history, const float *conv, u32 tokens, u32 saved, u32 c)
        : next_history(next_history + c), left(tokens), saved(saved) {
        // Short batches leave some of the older ones.
        for (u32 t = tokens; t < saved; t++) next_history[t * HIDDEN + c] = history[(t - tokens) * HIDDEN + c];
        UNROLL for (u32 t = 0; t < 3; t++) past[t] = history[t * HIDDEN + c];
        UNROLL for (u32 t = 0; t < 4; t++) taps[t] = conv[c * 4 + t];
        norm = rsqrtf(5.0f);
    }

    FN float next(float x) {
        if (--left < saved) next_history[left * HIDDEN] = x;
        float sum = fmaf(x, taps[3], x);
        UNROLL for (u32 t = 0; t < 3; t++) sum = fmaf(past[t], taps[2 - t], sum);
        past[2] = past[1], past[1] = past[0], past[0] = x;
        return sum * norm;
    }
};

struct FinishAttention {
    const float *raw;
    LowRank low;
    const float *conv, *history;
    float *next_history;
    /// Added to the result, unless null.
    const float *hidden;
    float *out;
    u32 tokens, saved;
};

/// One thread per channel.
KERNEL finish_attention(FinishAttention p) {
    const u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    Convolution conv(p.history, p.next_history, p.conv, p.tokens, p.saved, i);
    for (u32 token = 0; token < p.tokens; token++) {
        const u32 at = token * HIDDEN + i;
        const float x = conv.next(p.raw[at] + p.low.at(token, i));
        p.out[at] = p.hidden ? p.hidden[at] + x : x;
    }
}

struct Router {
    const float *logits, *bias;
    /// By pick: one of a token's eight experts, numbered token * 8 + rank.
    u32 *experts;
    float *weights;
};

/// Pick a token's experts. One block of 128 threads per token.
KERNEL route(Router p) {
    __shared__ float scores[EXPERTS], ranked[EXPERTS];
    __shared__ u32 order[TOP_K];
    const u32 token = blockIdx.x, tid = threadIdx.x;
    scores[tid] = sigmoid(p.logits[token * EXPERTS + tid]);
    ranked[tid] = scores[tid] + p.bias[tid];
    __syncthreads();
    const float mine = ranked[tid];
    u32 rank = 0;
    for (u32 e = 0; e < EXPERTS; e++) rank += ranked[e] > mine || (ranked[e] == mine && e < tid);
    if (rank < TOP_K) order[rank] = tid;
    __syncthreads();
    if (tid >= TOP_K) return;
    float sum = 1e-20f;
    for (u32 i = 0; i < TOP_K; i++) sum += scores[order[i]];
    p.experts[token * TOP_K + tid] = order[tid];
    p.weights[token * TOP_K + tid] = scores[order[tid]] / sum * 8;
}

struct ExpertMul {
    const u8 *payload;
    const u32 *lut;
    /// Rates and payload positions, by expert.
    const uint4 *table;
    const float *scales, *x;
    float *out;
    /// Up to `W` picks of one expert, as first position in `users` * 256 + expert. If null, every pick
    /// is a task of its own.
    const u32 *tasks, *users;
    const u32 *experts;
    u32 count;
    /// Gate/up (0) or down (1). Gate/up inputs are per token, and down inputs per pick.
    u32 part, chunks, x_stride;
};

/// Every task of one width, for few inputs. A block has 32 rows of a task.
template <int W> FN void expert_mul(const ExpertMul &p) {
    __shared__ u32 lut[1024];
    __shared__ float shared[PARTS][LANES * W];
    share_lut(lut, p.lut);
    __syncthreads();
    constexpr u32 PER_TASK = HIDDEN / LANES;
    const u32 lane = threadIdx.x % LANES, number = blockIdx.x / PER_TASK, row = blockIdx.x % PER_TASK;
    if (number >= p.count) return;
    const u32 task = p.tasks ? p.tasks[number] : p.experts[number];
    const u32 expert = task & 255;
    // Tasks with fewer picks repeat one, and mark it so that it isn't stored again.
    constexpr u32 REPEATED = 1u << 31;
    u32 picks[W];
    Inputs<W> x;
    UNROLL for (int n = 0; n < W; n++) {
        picks[n] = p.tasks ? p.users[(task >> 8) + n] : number;
        x.at[n] = (const float4 *)(p.x + (p.part == 0 ? (picks[n] & ~REPEATED) / TOP_K : picks[n] & ~REPEATED) * p.x_stride);
    }
    const uint4 entry = p.table[expert];
    const u32 rate = p.part == 0 ? entry.x : entry.y;
    const size_t row_len = p.chunks * (CHUNK * rate);
    const u8 *payload = p.payload + (p.part == 0 ? entry.z : entry.w) + row * row_len;
    in_parts<W>(
        p.chunks * 9, shared, [&](u32 from, u32 to, float *sums) { trellis_part<W>(rate, payload, x, lut, from, to, lane, sums); },
        [&](int n) { return picks[n] & REPEATED ? nullptr : p.out + picks[n] * HIDDEN + row * LANES + lane; },
        [&]() { return p.scales[expert * HIDDEN + row * LANES + lane] * TRELLIS_SCALE; });
}

/// Every task of one width, for many inputs. A block has 256 rows of a task. Its warps go through the columns
/// together, a tile at a time, as they share the inputs: loaded from where they are, 16 inputs are 16 streams
/// that keep missing the cache, and from shared memory they cost one cheap load each.
template <int W> FN void expert_wide(const ExpertMul &p) {
    constexpr int R = WIDE_ROWS;
    constexpr u32 PER_TASK = HIDDEN / LANES / R, TILE = TILE_STEPS / 16;
    // Tasks with fewer picks repeat one, and mark it so that it isn't stored again.
    constexpr u32 REPEATED = 1u << 31;
    __shared__ u32 lut[1024];
    __shared__ float4 x[TILE_STEPS * W];
    __shared__ u32 picks[W];
    share_lut(lut, p.lut);
    const u32 lane = threadIdx.x % LANES, at = blockIdx.x * PARTS + threadIdx.x / LANES;
    const u32 number = at / PER_TASK, row = at % PER_TASK * R;
    if (number >= p.count) return;
    const u32 task = p.tasks[number], expert = task & 255;
    if (threadIdx.x < W) picks[threadIdx.x] = p.users[(task >> 8) + threadIdx.x];
    __syncthreads();
    const uint4 entry = p.table[expert];
    const u32 rate = p.part == 0 ? entry.x : entry.y, units = p.chunks * 9;
    const size_t row_len = p.chunks * (CHUNK * rate);
    const u8 *payload = p.payload + (p.part == 0 ? entry.z : entry.w) + row * row_len;
    // This thread copies the same input every time.
    const u32 input = threadIdx.x % W, pick = picks[input] & ~REPEATED;
    const float4 *from = (const float4 *)(p.x + size_t(p.part == 0 ? pick / TOP_K : pick) * p.x_stride);
    float sums[R][W];
    for (u32 part = 0; part < PARTS; part++) {
        const u32 end = units * (part + 1) / PARTS;
        UNROLL for (int r = 0; r < R; r++) UNROLL for (int n = 0; n < W; n++) sums[r][n] = 0;
        for (u32 first = units * part / PARTS; first < end; first += TILE) {
            const u32 last = min(first + TILE, end);
            for (u32 i = threadIdx.x; i < (last - first) * 16 * W; i += blockDim.x) x[i] = from[first * 16 + i / W];
            __syncthreads();
            trellis_tile<W>(rate, payload, row_len, x, lut, first, first, last, lane, sums);
            __syncthreads();
        }
        const float factor = part == PARTS - 1 ? TRELLIS_SCALE : 1.0f;
        UNROLL for (int r = 0; r < R; r++) {
            const float scale = part == PARTS - 1 ? p.scales[expert * HIDDEN + (row + r) * LANES + lane] * factor : 1.0f;
            UNROLL for (int n = 0; n < W; n++) {
                if (picks[n] & REPEATED) continue;
                float *out = p.out + size_t(picks[n]) * HIDDEN + (row + r) * LANES + lane;
                *out = (part == 0 ? sums[r][n] : *out + sums[r][n]) * scale;
            }
        }
    }
}

KERNEL expert_mul_16(ExpertMul p) { expert_wide<16>(p); }
KERNEL expert_mul_8(ExpertMul p) { expert_wide<8>(p); }
KERNEL expert_mul_4(ExpertMul p) { expert_mul<4>(p); }
KERNEL expert_mul_2(ExpertMul p) { expert_mul<2>(p); }
KERNEL expert_mul_1(ExpertMul p) { expert_mul<1>(p); }

/// Combine each expert's gate and up halves, and rotate the result. One block per pick.
KERNEL activate_experts(Rotate p) {
    __shared__ float x[INNER];
    const float *input = p.input + blockIdx.x * HIDDEN;
    UNROLL for (u32 n = 0; n < (INNER + THREADS - 1) / THREADS; n++) {
        const u32 i = threadIdx.x + n * THREADS;
        if (i >= INNER) break;
        const float gate = input[i], up = input[INNER + i];
        x[i] = softcap(gate, 4) * sigmoid(gate) * softcap(up, 25);
    }
    __syncthreads();
    rotate_out<9, 128>(x, p.rotation, p.rotated + blockIdx.x * INNER);
}

struct FinishMlp {
    const float *parts, *weights, *conv, *history;
    float *next_history;
    const float *residual;
    float *out;
    u32 tokens, saved;
};

/// One thread per channel.
KERNEL finish_mlp(FinishMlp p) {
    const u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    Convolution conv(p.history, p.next_history, p.conv, p.tokens, p.saved, i);
    for (u32 token = 0; token < p.tokens; token++) {
        float x = 0;
        UNROLL for (u32 rank = 0; rank < TOP_K; rank++) {
            const u32 pick = token * TOP_K + rank;
            x = fmaf(p.weights[pick], p.parts[pick * HIDDEN + i], x);
        }
        p.out[token * HIDDEN + i] = p.residual[token * HIDDEN + i] + conv.next(x);
    }
}

// ---- The draft model, which guesses what comes next. See docs/NOTES.md. Neutrino-2 checks its guesses, so unlike
// everything above, these results may depend on how tokens are batched.

struct DraftFuse {
    /// Neutrino-2's states, and their norms.
    const float *taps[4], *tap_norms[4];
    /// Weights of each tap in each mix, and norms of the mixes.
    const float *weights, *norms[4];
    /// Where the mixes go: for each of the draft model's layers, and for its input.
    float *outs[4];
};

/// Mix Neutrino-2's states. One block per token.
KERNEL draft_fuse(DraftFuse p) {
    __shared__ float scratch[WARPS];
    constexpr u32 EACH = HIDDEN / THREADS;
    const u32 tid = threadIdx.x, shift = blockIdx.x * HIDDEN;
    float mixes[4][EACH] = {};
    for (u32 t = 0; t < 4; t++) {
        const float *tap = p.taps[t] + shift;
        float square = 0;
        for (u32 n = 0; n < EACH; n++) square = fmaf(tap[tid + n * THREADS], tap[tid + n * THREADS], square);
        const float scale = rsqrtf(block_sum(square, scratch) / HIDDEN + EPS);
        for (u32 n = 0; n < EACH; n++) {
            const u32 i = tid + n * THREADS;
            const float x = tap[i] * scale * p.tap_norms[t][i];
            for (u32 k = 0; k < 4; k++) mixes[k][n] = fmaf(x, p.weights[(k * 4 + t) * HIDDEN + i], mixes[k][n]);
        }
    }
    for (u32 k = 0; k < 4; k++) {
        float square = 0;
        for (u32 n = 0; n < EACH; n++) square = fmaf(mixes[k][n], mixes[k][n], square);
        const float scale = rsqrtf(block_sum(square, scratch) / HIDDEN + EPS);
        for (u32 n = 0; n < EACH; n++) {
            const u32 i = tid + n * THREADS;
            p.outs[k][shift + i] = mixes[k][n] * scale * p.norms[k][i];
        }
    }
}

struct DraftBegin {
    const float *embedding, *from;
    /// Normalizes `from` first, unless null.
    const float *norm;
    const float *gate, *bias;
    float *state;
};

/// The state that a guess starts from.
KERNEL draft_begin(DraftBegin p) {
    __shared__ float scratch[WARPS];
    const u32 tid = threadIdx.x;
    float scale = 1;
    if (p.norm) {
        float square = 0;
        for (u32 i = tid; i < HIDDEN; i += THREADS) square = fmaf(p.from[i], p.from[i], square);
        scale = rsqrtf(block_sum(square, scratch) / HIDDEN + EPS);
    }
    // `from` may be the state itself, but every thread only needs its own values now.
    for (u32 i = tid; i < HIDDEN; i += THREADS) {
        const float from = p.from[i] * (p.norm ? scale * p.norm[i] : 1.0f);
        p.state[i] = p.embedding[i] + from * p.gate[i] + p.bias[i];
    }
}

struct DraftNorm {
    float *x;
    const float *add, *norm;
    float *out;
};

/// Add a layer's output to the state `x`, unless null, then write a normalized copy.
KERNEL draft_norm(DraftNorm p) {
    __shared__ float scratch[WARPS];
    const u32 tid = threadIdx.x;
    float square = 0;
    for (u32 i = tid; i < HIDDEN; i += THREADS) {
        if (p.add) p.x[i] += p.add[i];
        square = fmaf(p.x[i], p.x[i], square);
    }
    const float scale = rsqrtf(block_sum(square, scratch) / HIDDEN + EPS);
    for (u32 i = tid; i < HIDDEN; i += THREADS) p.out[i] = p.x[i] * scale * p.norm[i];
}

struct DraftHeads {
    const float *x, *values, *norm, *frequencies;
    float *out;
    /// Keys, then values, each `capacity` entries used as a ring.
    u16 *keys;
    u32 position, capacity;
};

/// Normalize a query or key, and turn it by its position. One warp per head.
FN void draft_turned(const DraftHeads &p, u32 from, u32 position, u32 lane, float *x) {
    float square = 0;
    UNROLL for (u32 i = 0; i < 4; i++) {
        x[i] = p.x[from + i];
        square = fmaf(x[i], x[i], square);
    }
    const float scale = rsqrtf(warp_sum(square) / HEAD_DIM + EPS);
    UNROLL for (u32 i = 0; i < 4; i++) x[i] *= scale * p.norm[lane * 4 + i];
    UNROLL for (u32 i = 0; i < 4; i++) {
        const float other = __shfl_xor_sync(~0u, x[i], 16);
        const float angle = position * p.frequencies[(lane & 15) * 4 + i];
        x[i] = x[i] * cosf(angle) + (lane < 16 ? -other : other) * sinf(angle);
    }
}

/// The grid is groups of four heads.
KERNEL draft_query(DraftHeads p) {
    const u32 lane = threadIdx.x % LANES, head = blockIdx.x * (MUL_THREADS / LANES) + threadIdx.x / LANES;
    float x[4];
    draft_turned(p, head * HEAD_DIM + lane * 4, p.position, lane, x);
    UNROLL for (u32 i = 0; i < 4; i++) p.out[head * HEAD_DIM + lane * 4 + i] = x[i];
}

/// Store keys and values. The grid is groups of four heads by tokens.
KERNEL draft_store(DraftHeads p) {
    const u32 lane = threadIdx.x % LANES, head = blockIdx.x * (MUL_THREADS / LANES) + threadIdx.x / LANES;
    const u32 token = blockIdx.y, in_head = head * HEAD_DIM + lane * 4, from = token * KV_DIM + in_head;
    const u32 to = (p.position + token) % p.capacity * KV_DIM + in_head;
    float x[4];
    draft_turned(p, from, p.position + token, lane, x);
    UNROLL for (u32 i = 0; i < 4; i++) {
        p.keys[to + i] = to_half(x[i]);
        p.keys[p.capacity * KV_DIM + to + i] = to_half(p.values[from + i]);
    }
}

struct DraftAttend {
    const float *q;
    const u16 *keys;
    float *sums, *scores, *out;
    u32 capacity, first, position, splits;
};

/// Attention of one query. Each warp reads one split of the tokens, for the heads that share keys.
KERNEL draft_attend(DraftAttend p) {
    const u32 lane = threadIdx.x % LANES, warp = blockIdx.x * (MUL_THREADS / LANES) + threadIdx.x / LANES;
    const u32 kv_head = warp / p.splits, split = warp % p.splits;
    if (kv_head >= KV_HEADS) return;
    const float norm = rsqrtf(float(HEAD_DIM));
    float q[SHARED][4], sums[SHARED][4], top[SHARED], total[SHARED];
    UNROLL for (int h = 0; h < SHARED; h++) {
        UNROLL for (u32 i = 0; i < 4; i++) {
            q[h][i] = p.q[(kv_head * SHARED + h) * HEAD_DIM + lane * 4 + i] * norm;
            sums[h][i] = 0;
        }
        top[h] = -1e30f;
        total[h] = 0;
    }
    for (u32 at = p.first + split; at <= p.position; at += p.splits) {
        const size_t from = size_t(at % p.capacity) * KV_DIM + kv_head * HEAD_DIM + lane * 4;
        float key[4], value[4];
        load_entry<false>(p.keys, from, key);
        load_entry<false>(p.keys + p.capacity * KV_DIM, from, value);
        UNROLL for (int h = 0; h < SHARED; h++) {
            float score = 0;
            UNROLL for (u32 i = 0; i < 4; i++) score = fmaf(q[h][i], key[i], score);
            score = warp_sum(score);
            const float best = fmaxf(top[h], score), keep = expf(top[h] - best), weight = expf(score - best);
            UNROLL for (u32 i = 0; i < 4; i++) sums[h][i] = fmaf(value[i], weight, sums[h][i] * keep);
            total[h] = fmaf(total[h], keep, weight);
            top[h] = best;
        }
    }
    UNROLL for (int h = 0; h < SHARED; h++) {
        const u32 head = split * HEADS + kv_head * SHARED + h;
        UNROLL for (u32 i = 0; i < 4; i++) p.sums[head * HEAD_DIM + lane * 4 + i] = sums[h][i];
        if (lane == 0) p.scores[head * 2] = top[h], p.scores[head * 2 + 1] = total[h];
    }
}

/// Combine the splits. One thread per value.
KERNEL draft_attended(DraftAttend p) {
    const u32 i = blockIdx.x * blockDim.x + threadIdx.x, head = i / HEAD_DIM;
    float top = -INF, total = 0, sum = 0;
    for (u32 s = 0; s < p.splits; s++) top = fmaxf(top, p.scores[(s * HEADS + head) * 2]);
    for (u32 s = 0; s < p.splits; s++) {
        const float weight = expf(p.scores[(s * HEADS + head) * 2] - top);
        total = fmaf(weight, p.scores[(s * HEADS + head) * 2 + 1], total);
        sum = fmaf(weight, p.sums[s * HEADS * HEAD_DIM + i], sum);
    }
    p.out[i] = sum / total;
}

struct DraftActivate {
    const float *gate, *up;
    float *out;
};

/// One thread per value.
KERNEL draft_activate(DraftActivate p) {
    const u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    p.out[i] = p.gate[i] * sigmoid(p.gate[i]) * p.up[i];
}

struct DraftPick {
    const float *scores;
    /// The best row, and as a float its probability.
    u32 *out;
    u32 count, unused;
};

/// Pick the most likely token. A single block.
KERNEL draft_pick(DraftPick p) {
    __shared__ float tops[THREADS], scratch[WARPS];
    __shared__ u32 rows[THREADS];
    const u32 tid = threadIdx.x;
    float top = -INF;
    u32 row = 0;
    for (u32 i = tid; i < p.count; i += THREADS) {
        if (p.scores[i] > top) top = p.scores[i], row = i;
    }
    tops[tid] = top;
    rows[tid] = row;
    __syncthreads();
    for (u32 i = 0; i < THREADS; i++) {
        if (tops[i] > top || (tops[i] == top && rows[i] < row)) top = tops[i], row = rows[i];
    }
    __syncthreads();
    const float capped = softcap(top, 30);
    float total = 0;
    for (u32 i = tid; i < p.count; i += THREADS) total += expf(softcap(p.scores[i], 30) - capped);
    total = block_sum(total, scratch);
    if (tid == 0) p.out[0] = row, p.out[1] = __float_as_uint(1 / total);
}

// ---- Majorana-1 (Syzygy trellis + mixed-radix FWHT). Fixed sum order across b-tiles so batch size changes no bit.

constexpr int MAJORANA_KIND_HASH = 0;
constexpr int MAJORANA_KIND_NVFP4 = 2;
constexpr int MAJORANA_KIND_VHASH = 3;

__device__ __constant__ u32 MAJORANA_H12[12] = {
    0x00ffd, 0x00554, 0x00c37, 0x00691, 0x000df, 0x00a45,
    0x00373, 0x00919, 0x00dc3, 0x00469, 0x0070f, 0x001a5,
};
__device__ __constant__ u32 MAJORANA_H20[20] = {
    0xffffd, 0x55554, 0x0c3f7, 0xa6951, 0x30cdf, 0x9a645, 0xc307f, 0x69a15, 0x0fd0f, 0xa54a5,
    0x33733, 0x99199, 0xc1fc3, 0x68569, 0xf430f, 0x529a5, 0xdcc33, 0x46699, 0x7f0c3, 0x15a69,
};
__device__ __constant__ float MAJORANA_E2M1[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};

FN float majorana_sign(const u8 *bits, u32 i) {
    return ((bits[i >> 3] >> (7u - (i & 7u))) & 1u) ? 1.0f : -1.0f;
}

FN float majorana_e4m3(u8 x) {
    const u32 ax = x & 0x7Fu;
    if (ax == 0x7Fu) return __uint_as_float(0x7FC00000u);
    const u32 e = ax >> 3, mt = ax & 7u;
    const float v = e == 0 ? float(mt) * (1.0f / 512.0f) : __uint_as_float(((e + 120u) << 23) | (mt << 20));
    return (x & 0x80u) ? -v : v;
}

template <int R> FN void majorana_radix(float *x, u32 p2, float s, const u32 *H) {
    float v[R];
    UNROLL for (int c = 0; c < R; c++) v[c] = x[c * p2];
    UNROLL for (int a = 0; a < R; a++) {
        const u32 row = H[a];
        float acc = 0.0f;
        UNROLL for (int c = 0; c < R; c++) acc += ((row >> c) & 1u) ? v[c] : -v[c];
        x[a * p2] = acc * s;
    }
}

/// In-place mixed-radix FWHT over `total` floats in shared memory in blocks of `block` (`2^k`, `12*2^k`, or `20*2^k`).
FN void majorana_fwht(float *x, u32 total, u32 block) {
    if (block <= 1u) return;
    const u32 tid = threadIdx.x;
    const u32 radix = (block % 12u == 0u) ? 12u : (block % 20u == 0u) ? 20u : 1u;
    const u32 p2 = block / radix;
    for (u32 h = 1u; h < p2; h <<= 1) {
        for (u32 idx = tid; idx < total / 2u; idx += THREADS) {
            const u32 i = ((idx & ~(h - 1u)) << 1) | (idx & (h - 1u));
            const float a = x[i], b = x[i + h];
            x[i] = a + b;
            x[i + h] = a - b;
        }
        __syncthreads();
    }
    const float s = rsqrtf(float(block));
    if (radix == 12u) {
        for (u32 t = tid; t < total / 12u; t += THREADS) {
            majorana_radix<12>(x + (t / p2) * block + (t % p2), p2, s, MAJORANA_H12);
        }
    } else if (radix == 20u) {
        for (u32 t = tid; t < total / 20u; t += THREADS) {
            majorana_radix<20>(x + (t / p2) * block + (t % p2), p2, s, MAJORANA_H20);
        }
    } else {
        for (u32 i = tid; i < total; i += THREADS) x[i] *= s;
    }
    __syncthreads();
}

struct MajoranaWeight {
    const u16 *codes;
    const int *desc;
    const u16 *gamma;
    const u8 *signs;
    const float *scale;
    const float *rbs;
    const float *io_scale;
    const float *head_rs;
    u32 m, n, n_part, rot_in, rot_out, rbs_groups;
};

struct MajoranaRotIn {
    MajoranaWeight w;
    const float *x;
    float *xr;
    const u32 *experts;
    u32 x_per_token;
    u32 blk;
};

/// Prepare rotated inputs for Majorana-1. Grid `(n / blk, slots * n_part, 1)`, 256 threads per FWHT block.
KERNEL majorana_rotate_in(MajoranaRotIn p) {
    __shared__ float buf[3072];
    const u32 tid = threadIdx.x;
    const u32 item = blockIdx.y;
    const u32 slot = item / p.w.n_part, part = item % p.w.n_part;
    const u32 e = p.experts ? p.experts[slot] : 0u;
    const u32 im = e * p.w.n_part + part;
    const int kind = p.w.desc[im * 8];
    const u32 x_idx = p.x_per_token ? (slot / TOP_K) : slot;
    const u32 c0 = blockIdx.x * p.blk;
    const float *xs = p.x + size_t(x_idx) * p.w.n + c0;
    const float *si = p.w.io_scale ? p.w.io_scale + size_t(e) * (p.w.n + p.w.n_part * p.w.m) + c0 : nullptr;
    const u8 *su = p.w.signs + size_t(im) * ((p.w.n + p.w.m) / 8u);
    float *dst = p.xr + size_t(item) * p.w.n + c0;
    if (kind == MAJORANA_KIND_NVFP4 || p.w.rot_in <= 1u) {
        for (u32 i = tid; i < p.blk; i += THREADS) {
            float v = si ? xs[i] * si[i] : xs[i];
            if (kind != MAJORANA_KIND_NVFP4) v *= majorana_sign(su, c0 + i);
            dst[i] = v;
        }
        return;
    }
    for (u32 i = tid; i < p.blk; i += THREADS) {
        float v = si ? xs[i] * si[i] : xs[i];
        buf[i] = v * majorana_sign(su, c0 + i);
    }
    __syncthreads();
    majorana_fwht(buf, p.blk, p.w.rot_in);
    for (u32 i = tid; i < p.blk; i += THREADS) dst[i] = buf[i];
}

constexpr u32 MAJORANA_MM_THREADS = 256; // 16 tile-lanes x 16 rows per strip.

struct MajoranaMm {
    MajoranaWeight w;
    const u16 *lut;
    const float *xr;
    float *z;
    float *out;
    const u32 *tasks;
    const u32 *users;
    const u32 *experts;
    u32 first;
    u32 count;
    u32 is_moe;
    u32 total_items;
};

struct MajoranaAttn5 {
    MajoranaWeight w[5];
    const float *x[5];
    float *xr[5];
    float *z[5];
    float *out[5];
    const u16 *lut;
    u32 first;
    u32 count;
    u32 total_items;
    u32 unused;
};

template <bool MASK16> FN u32 majorana_u_state(const u32 *u, int o) {
    const int k = o >> 5, r = o & 31;
    if (r <= 16) {
        const u32 v = u[k] >> (16 - r);
        return MASK16 ? (v & 0xFFFFu) : v;
    }
    return __funnelshift_l(u[k + 1], u[k], r) >> 16;
}

/// Wide (`W >= 8`, `R = 2`) shift-register strip loop with runtime `bits` (one compact loop per kind -> 0 spill).
/// Cooperatively loads 16 consecutive tiles (`256` floats = 1 KB contiguous per token) across all 256 threads
/// into `sx[16][4][W + 1]` (100% coalesced 128-byte transactions, zero bank conflicts on broadcast), then reuses
/// each loaded `float4` across `R = 2` strips. Bit-identical across all `W` and `R`.
template <int W, int R, bool HAS_VHASH>
FN void majorana_run_strips_wide(
    const MajoranaWeight &w, int kind, u32 bits, const float *tab_ptr, const float *xr,
    u32 e, u32 part, u32 a0_strip, const u32 *s_xoff, float4 (*sx)[4][W + 1], float (&acc)[R][W])
{
    const u32 tid = threadIdx.x;
    const u32 tl = tid >> 4, row_in = tid & 15u;
    const u32 mb = w.m >> 4, nb = w.n >> 4;
    const u32 im = e * w.n_part + part;
    const int *d = w.desc + size_t(im) * 8;
    const u32 word_off = u32(d[2]);
    const u32 a0 = u32(d[4]), a1 = u32(d[5]);
    const int gamma_mode = d[6];
    const u16 *g_row = w.gamma + size_t(im) * (mb + nb);
    const u32 rbs_step = w.rbs ? ((w.n / w.rbs_groups) >> 4) : 1u;
    const float inv_rbs_step = 1.0f / float(rbs_step);
    const float *rbrs[R];
    UNROLL for (int r = 0; r < R; r++) {
        const u32 a = (a0_strip + u32(r) < mb) ? (a0_strip + u32(r)) : (mb - 1u);
        rbrs[r] = w.rbs ? (w.rbs + size_t(a * 16u + row_in) * w.rbs_groups) : nullptr;
    }

    const float4 *x_base = (const float4 *)xr;
    const u32 k_sub = tid >> 6; // 0..3
    const u32 col4 = tid & 63u; // 0..63 contiguous float4s across 16 tiles
    const u32 sx_tl = col4 >> 2, sx_j = col4 & 3u;

    UNROLL for (int r = 0; r < R; r++) {
        UNROLL for (int k = 0; k < W; k++) acc[r][k] = 0.0f;
    }

    if constexpr (HAS_VHASH) {
        if (kind == MAJORANA_KIND_NVFP4) {
            const u8 *q8 = (const u8 *)(w.codes + word_off);
            const u8 *sc_ptr = q8 + (size_t(w.m) * w.n) / 2u;
            for (u32 b_base = 0u; b_base < nb; b_base += 16u) {
                const u32 b = b_base + tl;
                const bool in_b = b_base + sx_tl < nb;
                UNROLL for (int kg = 0; kg < W / 4; kg++) {
                    const u32 k = u32(kg * 4) + k_sub;
                    sx[sx_tl][sx_j][k] = in_b ? x_base[size_t(s_xoff[k]) + b_base * 4u + col4] : make_float4(0, 0, 0, 0);
                }
                __syncthreads();
                if (b < nb) {
                    u32 qv[R][2];
                    float sb[R];
                    UNROLL for (int r = 0; r < R; r++) {
                        const u32 a = (a0_strip + u32(r) < mb) ? (a0_strip + u32(r)) : (mb - 1u);
                        const size_t base = size_t(a * 16u + row_in) * w.n + size_t(b) * 16u;
                        sb[r] = majorana_e4m3(sc_ptr[base >> 4]);
                        const u32 *qp = (const u32 *)(q8 + (base >> 1));
                        qv[r][0] = qp[0];
                        qv[r][1] = qp[1];
                    }
                    for (int j = 0; j < 4; j++) {
                        float w4[R][4];
                        UNROLL for (int r = 0; r < R; r++) {
                            const u32 packed = ((j < 2) ? qv[r][0] : qv[r][1]) >> ((j & 1) * 16);
                            UNROLL for (int c = 0; c < 4; c++) {
                                const u32 v = (packed >> (4 * c)) & 15u;
                                w4[r][c] = ((v & 8u) ? -MAJORANA_E2M1[v & 7u] : MAJORANA_E2M1[v & 7u]) * sb[r];
                            }
                        }
                        UNROLL for (int k = 0; k < W; k++) {
                            const float4 xv = sx[tl][j][k];
                            UNROLL for (int r = 0; r < R; r++) add_products(w4[r], xv, acc[r][k]);
                        }
                    }
                }
                __syncthreads();
            }
            return;
        }
    }

    const bool is_hash = (!HAS_VHASH) || (kind == MAJORANA_KIND_HASH);
    const u32 tw32 = is_hash ? (8u * bits) : (2u * bits);
    const u32 bit0 = (is_hash ? 16u : 4u) * bits * row_in;
    const u32 q0 = bit0 >> 5;
    const u32 q1 = (q0 + 1u == tw32) ? 0u : (q0 + 1u);
    const u32 q2 = (q1 + 1u == tw32) ? 0u : (q1 + 1u);
    const u32 sh = bit0 & 31u;
    const bool need3 = is_hash ? (bits >= 3u) : (bits >= 7u);
    const u32 a0s = a0 << 16, a1s = a1 << 16;
    const u32 *codes32 = (const u32 *)(w.codes + word_off);
    const size_t strip_stride = size_t(nb) * tw32;
    const u32 c_base = mb + nb - 1u - a0_strip;

    for (u32 b_base = 0u; b_base < nb; b_base += 16u) {
        const u32 b = b_base + tl;
        const bool in_b = b_base + sx_tl < nb;
        float4 lx[W / 4];
        UNROLL for (int kg = 0; kg < W / 4; kg++) {
            const u32 k = u32(kg * 4) + k_sub;
            lx[kg] = in_b ? x_base[size_t(s_xoff[k]) + b_base * 4u + col4] : make_float4(0, 0, 0, 0);
        }
        u32 u0[R], u1[R], u2[R];
        float gs[R];
        if (b < nb) {
            const u32 gi = w.rbs ? u32(__fmul_rn(__fadd_rn(float(b), 0.5f), inv_rbs_step)) : 0u;
            UNROLL for (int r = 0; r < R; r++) {
                const u32 a = (a0_strip + u32(r) < mb) ? (a0_strip + u32(r)) : (mb - 1u);
                const u32 *tile = codes32 + size_t(a) * strip_stride + size_t(b) * tw32;
                const u32 w0 = __byte_perm(__ldg(tile + q0), 0u, 0x1032u);
                const u32 w1 = __byte_perm(__ldg(tile + q1), 0u, 0x1032u);
                const u32 w2 = need3 ? __byte_perm(__ldg(tile + q2), 0u, 0x1032u) : 0u;
                u0[r] = __funnelshift_l(w1, w0, sh);
                u1[r] = need3 ? __funnelshift_l(w2, w1, sh) : (w1 << sh);
                u2[r] = need3 ? (w2 << sh) : 0u;
                const u32 wv = (gamma_mode == 1) ? b
                    : ((a + b < nb) ? (c_base - u32(r) - b) : (c_base - 1u - u32(r) - b));
                float g = from_half(__ldg(g_row + wv));
                if (w.rbs) g *= __ldg(rbrs[r] + gi);
                gs[r] = g;
            }
        }
        UNROLL for (int kg = 0; kg < W / 4; kg++) {
            sx[sx_tl][sx_j][u32(kg * 4) + k_sub] = lx[kg];
        }
        __syncthreads();
        if (b < nb) {
            for (int j = 0; j < 4; j++) {
                float w4[R][4];
                if (is_hash) {
                    UNROLL for (int r = 0; r < R; r++) {
                        UNROLL for (int c = 0; c < 4; c++) {
                            const u32 st = u0[r] >> 16;
                            u0[r] = __funnelshift_l(u1[r], u0[r], bits);
                            u1[r] = __funnelshift_l(u2[r], u1[r], bits);
                            u2[r] <<= bits;
                            const u32 idx = ((st * a0s) >> 26) + ((st * a1s) >> 26);
                            w4[r][c] = tab_ptr[idx] * gs[r];
                        }
                    }
                } else {
                    UNROLL for (int r = 0; r < R; r++) {
                        const u32 st = u0[r] >> 16;
                        u0[r] = __funnelshift_l(u1[r], u0[r], bits);
                        u1[r] = __funnelshift_l(u2[r], u1[r], bits);
                        u2[r] <<= bits;
                        const u32 x1 = st * a0, x2 = st * a1;
                        w4[r][0] = tab_ptr[(x1 >> 16) & 255u] * gs[r];
                        w4[r][1] = tab_ptr[x1 >> 24] * gs[r];
                        w4[r][2] = tab_ptr[(x2 >> 16) & 255u] * gs[r];
                        w4[r][3] = tab_ptr[x2 >> 24] * gs[r];
                    }
                }
                UNROLL for (int k = 0; k < W; k++) {
                    const float4 xv = sx[tl][j][k];
                    UNROLL for (int r = 0; r < R; r++) add_products(w4[r], xv, acc[r][k]);
                }
            }
        }
        __syncthreads();
    }
}

/// Core 256-thread (16 tile-lanes x 16 rows) strip-group loop for narrow (`W <= 4`) compile-time `(KIND, BITS, W, R)`.
/// Streams 4 weights at a time pre-scaled by `gs`, bit-identical across all `W` and `R`.
template <int KIND, int BITS, int W, int R>
FN void majorana_run_strips(
    const MajoranaWeight &w, const float *tab_ptr, const float *xr,
    u32 e, u32 part, u32 a0_strip, const u32 *s_xoff, float (&acc)[R][W])
{
    const u32 tid = threadIdx.x;
    const u32 tl = tid >> 4, row_in = tid & 15u, lane = tid & 31u;
    const u32 mb = w.m >> 4, nb = w.n >> 4;
    const u32 im = e * w.n_part + part;
    const int *d = w.desc + size_t(im) * 8;
    const u32 word_off = u32(d[2]);
    const u32 a0 = u32(d[4]), a1 = u32(d[5]);
    const int gamma_mode = d[6];
    const u16 *g_row = w.gamma + size_t(im) * (mb + nb);
    const u32 rbs_step = w.rbs ? ((w.n / w.rbs_groups) >> 4) : 1u;
    const float inv_rbs_step = 1.0f / float(rbs_step);
    const float *rbrs[R];
    UNROLL for (int r = 0; r < R; r++) {
        const u32 a = (a0_strip + u32(r) < mb) ? (a0_strip + u32(r)) : (mb - 1u);
        rbrs[r] = w.rbs ? (w.rbs + size_t(a * 16u + row_in) * w.rbs_groups) : nullptr;
    }

    const float4 *x_base = (const float4 *)xr;

    UNROLL for (int r = 0; r < R; r++) {
        UNROLL for (int k = 0; k < W; k++) acc[r][k] = 0.0f;
    }

    if constexpr (KIND == MAJORANA_KIND_NVFP4) {
        const u8 *q8 = (const u8 *)(w.codes + word_off);
        const u8 *sc_ptr = q8 + (size_t(w.m) * w.n) / 2u;
        for (u32 b = tl; b < nb; b += 16u) {
            const u32 b4 = b * 4u;
            UNROLL for (int r = 0; r < R; r++) {
                const u32 a = (a0_strip + u32(r) < mb) ? (a0_strip + u32(r)) : (mb - 1u);
                const size_t base = size_t(a * 16u + row_in) * w.n + size_t(b) * 16u;
                const float sb = majorana_e4m3(sc_ptr[base >> 4]);
                const u32 *qp = (const u32 *)(q8 + (base >> 1));
                const u32 qv[2] = {qp[0], qp[1]};
                UNROLL for (int j = 0; j < 4; j++) {
                    const u32 packed = qv[j >> 1] >> ((j & 1) * 16);
                    float w4[4];
                    UNROLL for (int c = 0; c < 4; c++) {
                        const u32 v = (packed >> (4 * c)) & 15u;
                        w4[c] = ((v & 8u) ? -MAJORANA_E2M1[v & 7u] : MAJORANA_E2M1[v & 7u]) * sb;
                    }
                    UNROLL for (int k = 0; k < W; k++) {
                        add_products(w4, x_base[size_t(s_xoff[k]) + b4 + u32(j)], acc[r][k]);
                    }
                }
            }
        }
        return;
    }

    constexpr int V = (KIND == MAJORANA_KIND_HASH) ? 1 : 4;
    constexpr int S = 16 / V;
    constexpr u32 TW32 = u32((256 / V) * BITS / 32);
    constexpr bool NEED3 = (KIND == MAJORANA_KIND_HASH) ? (BITS >= 3) : (BITS >= 7);
    const u32 bit0 = u32(S * BITS) * row_in;
    const u32 q0 = bit0 >> 5;
    const u32 q1 = (q0 + 1u == TW32) ? 0u : (q0 + 1u);
    const u32 q2 = (q1 + 1u == TW32) ? 0u : (q1 + 1u);
    const u32 sh = bit0 & 31u;
    const u32 a0s = a0 << 16, a1s = a1 << 16;
    const u32 lane8 = lane * 8u;
    const char *tab_bytes = (const char *)tab_ptr;
    const u32 *codes32 = (const u32 *)(w.codes + word_off);
    const size_t strip_stride = size_t(nb) * TW32;
    const u32 c_base = mb + nb - 1u - a0_strip;

    for (u32 b = tl; b < nb; b += 16u) {
        const u32 b4 = b * 4u;
        const u32 gi = w.rbs ? u32(__fmul_rn(__fadd_rn(float(b), 0.5f), inv_rbs_step)) : 0u;
        float4 xq0[4];
        if constexpr (W == 1) {
            const float4 *xk = x_base + size_t(s_xoff[0]) + b4;
            xq0[0] = xk[0]; xq0[1] = xk[1]; xq0[2] = xk[2]; xq0[3] = xk[3];
        }
        UNROLL for (int r = 0; r < R; r++) {
            const u32 a = (a0_strip + u32(r) < mb) ? (a0_strip + u32(r)) : (mb - 1u);
            const u32 *tile = codes32 + size_t(a) * strip_stride + size_t(b) * TW32;
            const u32 w0 = __byte_perm(__ldg(tile + q0), 0u, 0x1032u);
            const u32 w1 = __byte_perm(__ldg(tile + q1), 0u, 0x1032u);
            const u32 w2 = NEED3 ? __byte_perm(__ldg(tile + q2), 0u, 0x1032u) : 0u;
            const u32 u[3] = {
                __funnelshift_l(w1, w0, sh),
                NEED3 ? __funnelshift_l(w2, w1, sh) : (w1 << sh),
                NEED3 ? (w2 << sh) : 0u,
            };
            const u32 wv = (gamma_mode == 1) ? b
                : ((a + b < nb) ? (c_base - u32(r) - b) : (c_base - 1u - u32(r) - b));
            float gs = from_half(__ldg(g_row + wv));
            if (w.rbs) gs *= __ldg(rbrs[r] + gi);

            UNROLL for (int j = 0; j < 4; j++) {
                float w4[4];
                if constexpr (KIND == MAJORANA_KIND_HASH) {
                    UNROLL for (int c = 0; c < 4; c++) {
                        const u32 st = majorana_u_state<false>(u, (4 * j + c) * BITS);
                        const u32 idx = ((st * a0s) >> 26) + ((st * a1s) >> 26);
                        w4[c] = tab_ptr[idx * 32u + lane] * gs;
                    }
                } else {
                    const u32 st = majorana_u_state<true>(u, j * BITS);
                    const u32 x1 = st * a0, x2 = st * a1;
                    w4[0] = *(const float *)(tab_bytes + (__byte_perm(x1, lane8, 0x5524u) >> 1)) * gs;
                    w4[1] = *(const float *)(tab_bytes + (__byte_perm(x1, lane8, 0x5534u) >> 1)) * gs;
                    w4[2] = *(const float *)(tab_bytes + (__byte_perm(x2, lane8, 0x5524u) >> 1)) * gs;
                    w4[3] = *(const float *)(tab_bytes + (__byte_perm(x2, lane8, 0x5534u) >> 1)) * gs;
                }
                if constexpr (W == 1) {
                    add_products(w4, xq0[j], acc[r][0]);
                } else {
                    UNROLL for (int k = 0; k < W; k++) {
                        add_products(w4, x_base[size_t(s_xoff[k]) + b4 + u32(j)], acc[r][k]);
                    }
                }
            }
        }
    }
}

/// Reduce and write `W` inputs for `R` strips in fixed order (`tl` xor-16, then 0..7).
/// For `W * R <= 16` reduces all outputs in 1 barrier; for `W = 16, R = 2` reduces one strip per barrier (2 barriers).
template <int W, int R>
FN void majorana_write_strips(
    const MajoranaWeight &w, float *z, float *out, int kind, u32 e, u32 part, u32 a0_strip,
    const u32 *s_raw_slots, float (&acc)[R][W], float (&red)[8][W * R <= 16 ? 16 * W * R : 16 * W])
{
    constexpr u32 REPEATED = 1u << 31;
    const u32 tid = threadIdx.x;
    const u32 tl = tid >> 4, row_in = tid & 15u;
    const u32 im = e * w.n_part + part;
    const bool direct_out = w.rot_out <= 1u;

    if constexpr (W * R <= 16) {
        UNROLL for (int k = 0; k < W; k++) {
            UNROLL for (int r = 0; r < R; r++) {
                float v = acc[r][k];
                v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
                if ((tl & 1u) == 0u) red[tl >> 1][(k * R + r) * 16 + row_in] = v;
            }
        }
        __syncthreads();
        if (tid < u32(16 * W * R)) {
            const u32 kr = tid >> 4;
            const u32 k = kr / u32(R), r = kr % u32(R);
            const u32 r_in = tid & 15u;
            const u32 raw_slot = s_raw_slots[k];
            const u32 row = (a0_strip + r) * 16u + r_in;
            if ((raw_slot & REPEATED) == 0u && row < w.m) {
                float sum = 0.0f;
                UNROLL for (int s = 0; s < 8; s++) sum += red[s][tid];
                const size_t dst_idx = size_t(raw_slot * w.n_part + part) * w.m + row;
                if (direct_out) {
                    float post = w.scale[im];
                    if (kind != MAJORANA_KIND_NVFP4) {
                        const u8 *sv_base = w.signs + size_t(im) * ((w.n + w.m) / 8u) + (w.n / 8u);
                        post *= majorana_sign(sv_base, row);
                    }
                    if (w.io_scale) {
                        post *= w.io_scale[size_t(e) * (w.n + w.n_part * w.m) + w.n + size_t(part) * w.m + row];
                    }
                    if (w.head_rs) post *= w.head_rs[row];
                    out[dst_idx] = sum * post;
                } else {
                    z[dst_idx] = sum;
                }
            }
        }
        __syncthreads();
    } else {
        UNROLL for (int r = 0; r < R; r++) {
            UNROLL for (int k = 0; k < W; k++) {
                float v = acc[r][k];
                v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
                if ((tl & 1u) == 0u) red[tl >> 1][k * 16 + row_in] = v;
            }
            __syncthreads();
            if (tid < u32(16 * W)) {
                const u32 k = tid >> 4, r_in = tid & 15u;
                const u32 raw_slot = s_raw_slots[k];
                const u32 row = (a0_strip + u32(r)) * 16u + r_in;
                if ((raw_slot & REPEATED) == 0u && row < w.m) {
                    float sum = 0.0f;
                    UNROLL for (int s = 0; s < 8; s++) sum += red[s][tid];
                    const size_t dst_idx = size_t(raw_slot * w.n_part + part) * w.m + row;
                    if (direct_out) {
                        float post = w.scale[im];
                        if (kind != MAJORANA_KIND_NVFP4) {
                            const u8 *sv_base = w.signs + size_t(im) * ((w.n + w.m) / 8u) + (w.n / 8u);
                            post *= majorana_sign(sv_base, row);
                        }
                        if (w.io_scale) {
                            post *= w.io_scale[size_t(e) * (w.n + w.n_part * w.m) + w.n + size_t(part) * w.m + row];
                        }
                        if (w.head_rs) post *= w.head_rs[row];
                        out[dst_idx] = sum * post;
                    } else {
                        z[dst_idx] = sum;
                    }
                }
            }
            __syncthreads();
        }
    }
}

/// Dispatch one strip-group of `R` strips with LUT caching (`FLAT_LUT` = 1 KB for W>=8; banked 16/32 KB for W<=4).
template <int W, int R, bool HAS_VHASH>
FN void majorana_exec_group(
    const MajoranaWeight &w, const u16 *lut, const float *xr, float *z, float *out,
    u32 e, u32 part, u32 a0_strip, const u32 *s_xoff, const u32 *s_raw_slots,
    float *tab_ptr, float4 (*sx)[4][W + 1], float (&red)[8][W * R <= 16 ? 16 * W * R : 16 * W],
    int &cached_kind, u32 &cached_lut_off)
{
    constexpr bool FLAT_LUT = W >= 4;
    const u32 tid = threadIdx.x;
    const u32 im = e * w.n_part + part;
    const int *d = w.desc + size_t(im) * 8;
    const int kind = d[0];
    const u32 bits = u32(d[1]);
    const u32 lut_off = u32(d[3]);

    if (kind != MAJORANA_KIND_NVFP4 && (kind != cached_kind || lut_off != cached_lut_off)) {
        if (cached_kind != -1) __syncthreads();
        const u32 n_lut = (HAS_VHASH && kind == MAJORANA_KIND_VHASH) ? 256u : 127u;
        if constexpr (FLAT_LUT) {
            if (tid < n_lut) tab_ptr[tid] = from_half(__ldg(lut + lut_off + tid));
        } else {
            float4 *dst4 = (float4 *)tab_ptr;
            for (u32 k = tid; k < n_lut * 8u; k += MAJORANA_MM_THREADS) {
                const float v = from_half(__ldg(lut + lut_off + (k >> 3)));
                dst4[k] = make_float4(v, v, v, v);
            }
        }
        cached_kind = kind;
        cached_lut_off = lut_off;
        __syncthreads();
    }

    float acc[R][W];
    if constexpr (FLAT_LUT) {
        majorana_run_strips_wide<W, R, HAS_VHASH>(w, kind, bits, tab_ptr, xr, e, part, a0_strip, s_xoff, sx, acc);
    } else if (kind == MAJORANA_KIND_HASH) {
        switch (bits) {
            case 1u: majorana_run_strips<MAJORANA_KIND_HASH, 1, W, R>(w, tab_ptr, xr, e, part, a0_strip, s_xoff, acc); break;
            case 2u: majorana_run_strips<MAJORANA_KIND_HASH, 2, W, R>(w, tab_ptr, xr, e, part, a0_strip, s_xoff, acc); break;
            case 3u: majorana_run_strips<MAJORANA_KIND_HASH, 3, W, R>(w, tab_ptr, xr, e, part, a0_strip, s_xoff, acc); break;
            default: majorana_run_strips<MAJORANA_KIND_HASH, 4, W, R>(w, tab_ptr, xr, e, part, a0_strip, s_xoff, acc); break;
        }
    } else if constexpr (HAS_VHASH) {
        if (kind == MAJORANA_KIND_VHASH) {
            switch (bits) {
                case 2u:  majorana_run_strips<MAJORANA_KIND_VHASH,  2, W, R>(w, tab_ptr, xr, e, part, a0_strip, s_xoff, acc); break;
                case 3u:  majorana_run_strips<MAJORANA_KIND_VHASH,  3, W, R>(w, tab_ptr, xr, e, part, a0_strip, s_xoff, acc); break;
                case 4u:  majorana_run_strips<MAJORANA_KIND_VHASH,  4, W, R>(w, tab_ptr, xr, e, part, a0_strip, s_xoff, acc); break;
                case 5u:  majorana_run_strips<MAJORANA_KIND_VHASH,  5, W, R>(w, tab_ptr, xr, e, part, a0_strip, s_xoff, acc); break;
                case 6u:  majorana_run_strips<MAJORANA_KIND_VHASH,  6, W, R>(w, tab_ptr, xr, e, part, a0_strip, s_xoff, acc); break;
                case 7u:  majorana_run_strips<MAJORANA_KIND_VHASH,  7, W, R>(w, tab_ptr, xr, e, part, a0_strip, s_xoff, acc); break;
                case 8u:  majorana_run_strips<MAJORANA_KIND_VHASH,  8, W, R>(w, tab_ptr, xr, e, part, a0_strip, s_xoff, acc); break;
                case 9u:  majorana_run_strips<MAJORANA_KIND_VHASH,  9, W, R>(w, tab_ptr, xr, e, part, a0_strip, s_xoff, acc); break;
                default:  majorana_run_strips<MAJORANA_KIND_VHASH, 10, W, R>(w, tab_ptr, xr, e, part, a0_strip, s_xoff, acc); break;
            }
        } else {
            majorana_run_strips<MAJORANA_KIND_NVFP4, 0, W, R>(w, tab_ptr, xr, e, part, a0_strip, s_xoff, acc);
        }
    }
    majorana_write_strips<W, R>(w, z, out, kind, e, part, a0_strip, s_raw_slots, acc, red);
}

/// Persistent-grid Majorana trellis matmul (`FLAT_LUT` + warp-shared `sx` + `R=2` for W>=8; banked LUT for W<=4).
template <int W, int R, bool HAS_VHASH> FN void majorana_mm(const MajoranaMm &p) {
    constexpr u32 REPEATED = 1u << 31;
    constexpr u32 LUT_CAP = (HAS_VHASH ? 256u : 128u) * (W >= 4 ? 1u : 32u);
    constexpr u32 SX_ROWS = (W >= 4) ? 16u : 1u;
    __shared__ float tab_s[LUT_CAP];
    __shared__ union {
        float4 sx[SX_ROWS][4][W + 1];
        float red[8][W * R <= 16 ? 16 * W * R : 16 * W];
    } smem;
    __shared__ u32 s_xoff[16];
    __shared__ u32 s_raw_slots[16];
    const u32 tid = threadIdx.x;
    const u32 mb = p.w.m >> 4;
    const u32 mb_r = (mb + u32(R) - 1u) / u32(R);
    const u32 x_stride4 = p.w.n >> 2;
    const u32 i0 = u32((unsigned long long)blockIdx.x * p.total_items / gridDim.x);
    const u32 i1 = u32((unsigned long long)(blockIdx.x + 1u) * p.total_items / gridDim.x);
    int cached_kind = -1;
    u32 cached_lut_off = ~0u;
    u32 prev_key = ~0u, prev_part = ~0u;

    for (u32 item = i0; item < i1; item++) {
        u32 e, part, g, key;
        if (p.is_moe) {
            const u32 per_task = p.w.n_part * mb_r;
            key = item / per_task;
            const u32 rem = item % per_task;
            part = rem / mb_r;
            g = rem % mb_r;
            if (p.tasks) {
                const u32 task = p.tasks[key];
                e = task & 255u;
                if (key != prev_key || part != prev_part) {
                    if (tid < u32(W)) {
                        const u32 raw = p.users[(task >> 8) + tid];
                        s_raw_slots[tid] = raw;
                        s_xoff[tid] = ((raw & ~REPEATED) * p.w.n_part + part) * x_stride4;
                    }
                    __syncthreads();
                    prev_key = key;
                    prev_part = part;
                }
            } else {
                e = p.experts[key];
                if (key != prev_key || part != prev_part) {
                    if (tid == 0u) {
                        s_raw_slots[0] = key;
                        s_xoff[0] = (key * p.w.n_part + part) * x_stride4;
                    }
                    __syncthreads();
                    prev_key = key;
                    prev_part = part;
                }
            }
        } else {
            key = item / mb_r;
            g = item % mb_r;
            e = 0u;
            part = 0u;
            if (key != prev_key) {
                const u32 rem_tok = p.count - key * u32(W);
                const u32 used = rem_tok < u32(W) ? rem_tok : u32(W);
                if (tid < u32(W)) {
                    const u32 sl = p.first + key * u32(W) + (tid < used ? tid : (used - 1u));
                    s_xoff[tid] = sl * x_stride4;
                    s_raw_slots[tid] = (tid < used) ? sl : (sl | REPEATED);
                }
                __syncthreads();
                prev_key = key;
            }
        }
        majorana_exec_group<W, R, HAS_VHASH>(
            p.w, p.lut, p.xr, p.z, p.out, e, part, g * u32(R), s_xoff, s_raw_slots,
            tab_s, smem.sx, smem.red, cached_kind, cached_lut_off);
    }
}

KERNEL __launch_bounds__(256, 2) majorana_trellis_mm_16(MajoranaMm p) { majorana_mm<16, 4, true>(p); }
KERNEL __launch_bounds__(256, 2) majorana_trellis_mm_8(MajoranaMm p) { majorana_mm<8, 4, true>(p); }
KERNEL __launch_bounds__(256, 3) majorana_trellis_mm_4(MajoranaMm p) { majorana_mm<4, 4, true>(p); }
KERNEL __launch_bounds__(256, 2) majorana_trellis_mm_2(MajoranaMm p) { majorana_mm<2, 4, true>(p); }
KERNEL __launch_bounds__(256, 2) majorana_trellis_mm_1(MajoranaMm p) { majorana_mm<1, 4, true>(p); }

KERNEL __launch_bounds__(256, 2) majorana_hash_mm_16(MajoranaMm p) { majorana_mm<16, 4, false>(p); }
KERNEL __launch_bounds__(256, 2) majorana_hash_mm_8(MajoranaMm p) { majorana_mm<8, 4, false>(p); }
KERNEL __launch_bounds__(256, 3) majorana_hash_mm_4(MajoranaMm p) { majorana_mm<4, 4, false>(p); }
KERNEL __launch_bounds__(256, 3) majorana_hash_mm_2(MajoranaMm p) { majorana_mm<2, 4, false>(p); }
KERNEL __launch_bounds__(256, 3) majorana_hash_mm_1(MajoranaMm p) { majorana_mm<1, 4, false>(p); }

/// Fused 5-projection attention input rotation (`q, rel, out_gate, k, v` in one launch).
/// Grid `(max_blks, 5 * count, 1)`.
KERNEL majorana_attn5_rot_in(MajoranaAttn5 p) {
    __shared__ float buf[3072];
    const u32 tid = threadIdx.x;
    const u32 mat = blockIdx.y / p.count, slot = blockIdx.y % p.count;
    const MajoranaWeight &w = p.w[mat];
    const u32 blk = (w.rot_in > 1u) ? w.rot_in : 128u;
    if (blockIdx.x >= w.n / blk) return;
    const int kind = w.desc[0];
    const u32 c0 = blockIdx.x * blk;
    const float *xs = p.x[mat] + size_t(slot) * w.n + c0;
    const float *si = w.io_scale ? w.io_scale + c0 : nullptr;
    const u8 *su = w.signs;
    float *dst = p.xr[mat] + size_t(slot) * w.n + c0;
    if (kind == MAJORANA_KIND_NVFP4 || w.rot_in <= 1u) {
        for (u32 i = tid; i < blk; i += THREADS) {
            float v = si ? xs[i] * si[i] : xs[i];
            if (kind != MAJORANA_KIND_NVFP4) v *= majorana_sign(su, c0 + i);
            dst[i] = v;
        }
        return;
    }
    for (u32 i = tid; i < blk; i += THREADS) {
        float v = si ? xs[i] * si[i] : xs[i];
        buf[i] = v * majorana_sign(su, c0 + i);
    }
    __syncthreads();
    majorana_fwht(buf, blk, w.rot_in);
    for (u32 i = tid; i < blk; i += THREADS) dst[i] = buf[i];
}

/// Fused 5-projection persistent-grid attention matmul (`q, rel, out_gate, k, v` sharing one HASH LUT).
template <int W> FN void majorana_attn5_mm(const MajoranaAttn5 &p) {
    constexpr int R = 4;
    constexpr u32 REPEATED = 1u << 31;
    constexpr u32 LUT_CAP = 128u * (W >= 4 ? 1u : 32u);
    constexpr u32 SX_ROWS = (W >= 4) ? 16u : 1u;
    __shared__ float tab_s[LUT_CAP];
    __shared__ union {
        float4 sx[SX_ROWS][4][W + 1];
        float red[8][W * R <= 16 ? 16 * W * R : 16 * W];
    } smem;
    __shared__ u32 s_xoff[16];
    __shared__ u32 s_raw_slots[16];
    const u32 tid = threadIdx.x;
    const u32 m0 = ((p.w[0].m >> 4) + u32(R) - 1u) / u32(R);
    const u32 m1 = ((p.w[1].m >> 4) + u32(R) - 1u) / u32(R);
    const u32 m2 = ((p.w[2].m >> 4) + u32(R) - 1u) / u32(R);
    const u32 m3 = ((p.w[3].m >> 4) + u32(R) - 1u) / u32(R);
    const u32 m4 = ((p.w[4].m >> 4) + u32(R) - 1u) / u32(R);
    const u32 per_group = m0 + m1 + m2 + m3 + m4;
    const u32 x_stride4 = p.w[0].n >> 2;
    const u32 i0 = u32((unsigned long long)blockIdx.x * p.total_items / gridDim.x);
    const u32 i1 = u32((unsigned long long)(blockIdx.x + 1u) * p.total_items / gridDim.x);
    int cached_kind = -1;
    u32 cached_lut_off = ~0u;
    u32 prev_group = ~0u;

    for (u32 item = i0; item < i1; item++) {
        const u32 group = item / per_group;
        u32 rem = item % per_group;
        u32 mat = 0u;
        if (rem < m0) { mat = 0u; }
        else if ((rem -= m0) < m1) { mat = 1u; }
        else if ((rem -= m1) < m2) { mat = 2u; }
        else if ((rem -= m2) < m3) { mat = 3u; }
        else { rem -= m3; mat = 4u; }
        if (group != prev_group) {
            const u32 rem_tok = p.count - group * u32(W);
            const u32 used = rem_tok < u32(W) ? rem_tok : u32(W);
            if (tid < u32(W)) {
                const u32 sl = p.first + group * u32(W) + (tid < used ? tid : (used - 1u));
                s_xoff[tid] = sl * x_stride4;
                s_raw_slots[tid] = (tid < used) ? sl : (sl | REPEATED);
            }
            __syncthreads();
            prev_group = group;
        }
        majorana_exec_group<W, R, false>(
            p.w[mat], p.lut, p.xr[mat], p.z[mat], p.out[mat], 0u, 0u, rem * u32(R), s_xoff, s_raw_slots,
            tab_s, smem.sx, smem.red, cached_kind, cached_lut_off);
    }
}

KERNEL __launch_bounds__(256, 2) majorana_attn5_mm_16(MajoranaAttn5 p) { majorana_attn5_mm<16>(p); }
KERNEL __launch_bounds__(256, 2) majorana_attn5_mm_8(MajoranaAttn5 p) { majorana_attn5_mm<8>(p); }
KERNEL __launch_bounds__(256, 3) majorana_attn5_mm_4(MajoranaAttn5 p) { majorana_attn5_mm<4>(p); }
KERNEL __launch_bounds__(256, 2) majorana_attn5_mm_2(MajoranaAttn5 p) { majorana_attn5_mm<2>(p); }
KERNEL __launch_bounds__(256, 2) majorana_attn5_mm_1(MajoranaAttn5 p) { majorana_attn5_mm<1>(p); }

/// Fused 5-projection attention output rotation (`q, rel, out_gate, k, v` in one launch).
KERNEL majorana_attn5_rot_out(MajoranaAttn5 p) {
    __shared__ float buf[3072];
    const u32 tid = threadIdx.x;
    const u32 mat = blockIdx.y / p.count, slot = blockIdx.y % p.count;
    const MajoranaWeight &w = p.w[mat];
    if (w.rot_out <= 1u) return;
    const u32 blk = w.rot_out;
    if (blockIdx.x >= w.m / blk) return;
    const int kind = w.desc[0];
    const u32 r0 = blockIdx.x * blk;
    const float *src = p.z[mat] + size_t(slot) * w.m + r0;
    for (u32 i = tid; i < blk; i += THREADS) buf[i] = src[i];
    __syncthreads();
    if (kind != MAJORANA_KIND_NVFP4) majorana_fwht(buf, blk, w.rot_out);
    const float sc = w.scale[0];
    const u8 *sv = w.signs + (w.n / 8u);
    const float *so = w.io_scale ? w.io_scale + w.n + r0 : nullptr;
    float *dst = p.out[mat] + size_t(slot) * w.m + r0;
    for (u32 i = tid; i < blk; i += THREADS) {
        float v = sc * buf[i];
        if (kind != MAJORANA_KIND_NVFP4) v *= majorana_sign(sv, r0 + i);
        if (so) v *= so[i];
        dst[i] = v;
    }
}

struct MajoranaRotOut {
    MajoranaWeight w;
    const float *z;
    float *out;
    const u32 *experts;
    u32 blk, unused1;
};

/// Apply output mixed-radix FWHT, signs, scale, and io output scale. Grid `(m / blk, slots * n_part, 1)`.
KERNEL majorana_rotate_out(MajoranaRotOut p) {
    __shared__ float buf[3072];
    const u32 tid = threadIdx.x;
    const u32 item = blockIdx.y;
    const u32 slot = item / p.w.n_part, part = item % p.w.n_part;
    const u32 e = p.experts ? p.experts[slot] : 0u;
    const u32 im = e * p.w.n_part + part;
    const int kind = p.w.desc[im * 8];
    const u32 r0 = blockIdx.x * p.blk;
    const float *src = p.z + size_t(item) * p.w.m + r0;
    for (u32 i = tid; i < p.blk; i += THREADS) buf[i] = src[i];
    __syncthreads();
    if (kind != MAJORANA_KIND_NVFP4) majorana_fwht(buf, p.blk, p.w.rot_out);
    const float sc = p.w.scale[im];
    const u8 *sv = p.w.signs + size_t(im) * ((p.w.n + p.w.m) / 8u) + (p.w.n / 8u);
    const float *so = p.w.io_scale
        ? p.w.io_scale + size_t(e) * (p.w.n + p.w.n_part * p.w.m) + p.w.n + size_t(part) * p.w.m + r0
        : nullptr;
    float *dst = p.out + size_t(item) * p.w.m + r0;
    for (u32 i = tid; i < p.blk; i += THREADS) {
        float v = sc * buf[i];
        if (kind != MAJORANA_KIND_NVFP4) v *= majorana_sign(sv, r0 + i);
        if (so) v *= so[i];
        dst[i] = v;
    }
}

struct MajoranaMoeMid {
    MajoranaWeight gu;
    MajoranaWeight dn;
    const float *z_gu;
    float *xr_dn;
    const u32 *experts;
};

/// Fused gate_up output FWHT + activation + down input FWHT. One block per pick.
KERNEL majorana_moe_mid(MajoranaMoeMid p) {
    __shared__ float buf_g[INNER];
    __shared__ float buf_u[INNER];
    const u32 tid = threadIdx.x;
    const u32 slot = blockIdx.x;
    const u32 e = p.experts[slot];
    const u32 im_g = e * 2u, im_u = im_g + 1u;
    const int kind_g = p.gu.desc[im_g * 8], kind_u = p.gu.desc[im_u * 8], kind_d = p.dn.desc[e * 8];
    const float *zg = p.z_gu + size_t(slot * 2u) * INNER;
    const float *zu = zg + INNER;
    for (u32 r = tid; r < INNER; r += THREADS) {
        buf_g[r] = zg[r];
        buf_u[r] = zu[r];
    }
    __syncthreads();
    if (kind_g != MAJORANA_KIND_NVFP4) majorana_fwht(buf_g, INNER, p.gu.rot_out);
    if (kind_u != MAJORANA_KIND_NVFP4) majorana_fwht(buf_u, INNER, p.gu.rot_out);

    const float sc_g = p.gu.scale[im_g], sc_u = p.gu.scale[im_u];
    const u32 gu_sign_stride = (p.gu.n + p.gu.m) / 8u;
    const u8 *sv_g = p.gu.signs + size_t(im_g) * gu_sign_stride + (p.gu.n / 8u);
    const u8 *sv_u = p.gu.signs + size_t(im_u) * gu_sign_stride + (p.gu.n / 8u);
    const float *so_g = p.gu.io_scale
        ? p.gu.io_scale + size_t(e) * (p.gu.n + 2u * INNER) + p.gu.n
        : nullptr;
    const float *so_u = so_g ? (so_g + INNER) : nullptr;
    const float *si_d = p.dn.io_scale
        ? p.dn.io_scale + size_t(e) * (p.dn.n + p.dn.m)
        : nullptr;
    const u8 *su_d = p.dn.signs + size_t(e) * ((p.dn.n + p.dn.m) / 8u);

    for (u32 r = tid; r < INNER; r += THREADS) {
        float g = sc_g * buf_g[r];
        if (kind_g != MAJORANA_KIND_NVFP4) g *= majorana_sign(sv_g, r);
        if (so_g) g *= so_g[r];
        float u = sc_u * buf_u[r];
        if (kind_u != MAJORANA_KIND_NVFP4) u *= majorana_sign(sv_u, r);
        if (so_u) u *= so_u[r];
        float h = softcap(g, 4) * sigmoid(g) * softcap(u, 25);
        if (si_d) h *= si_d[r];
        if (kind_d != MAJORANA_KIND_NVFP4) h *= majorana_sign(su_d, r);
        buf_g[r] = h;
    }
    __syncthreads();
    if (kind_d != MAJORANA_KIND_NVFP4) majorana_fwht(buf_g, INNER, p.dn.rot_in);
    float *dst = p.xr_dn + size_t(slot) * INNER;
    for (u32 r = tid; r < INNER; r += THREADS) dst[r] = buf_g[r];
}

// ---- Vision encoder (Inkling-2-Mini 23-layer dense BF16 ViT) ----

FN float vision_bf16(u16 v) { return __uint_as_float(u32(v) << 16); }

FN float vision_gelu(float x) {
    const float z = fabsf(x) * 0.7071067811865475f;
    const float t = 1.0f / (1.0f + 0.3275911f * z);
    float sum = 1.0614054f;
    sum = fmaf(sum, t, -1.4531521f);
    sum = fmaf(sum, t, 1.4214138f);
    sum = fmaf(sum, t, -0.28449672f);
    sum = fmaf(sum, t, 0.2548296f);
    const float above = 0.5f * sum * t * expf(-z * z);
    return x * (x > 0.0f ? (1.0f - above) : above);
}

struct VisionGemm {
    const u16 *w;
    const u16 *b;
    const float *x;
    float *out;
    u32 m, n, k, flags;
};

/// Tiled BF16-weight x F32-input GEMM (`BM=128, BN=128, BK=8`, 256 threads = 16x16 grid of 8x8 register tiles).
/// Computes `Y[M, N] = act(X[M, K] @ W[N, K]^T + bias[N])` with optional `add_to_out`.
KERNEL __launch_bounds__(256, 2) vision_gemm_bf16(VisionGemm p) {
    __shared__ float As[8][129];
    __shared__ float Bs[8][129];

    const u32 tid = threadIdx.x;
    const u32 tx = tid & 15u, ty = tid >> 4;
    const u32 m0 = blockIdx.y * 128u, n0 = blockIdx.x * 128u;

    float acc[8][8];
    UNROLL for (u32 im = 0; im < 8u; im++) {
        UNROLL for (u32 in = 0; in < 8u; in++) acc[im][in] = 0.0f;
    }

    for (u32 k0 = 0; k0 < p.k; k0 += 8u) {
        UNROLL for (u32 step = 0; step < 4u; step++) {
            const u32 idx = tid + step * 256u;
            const u32 r = idx >> 3, c = idx & 7u;
            const u32 gm = m0 + r, gn = n0 + r, gk = k0 + c;
            As[c][r] = (gm < p.m && gk < p.k) ? p.x[size_t(gm) * p.k + gk] : 0.0f;
            Bs[c][r] = (gn < p.n && gk < p.k) ? vision_bf16(p.w[size_t(gn) * p.k + gk]) : 0.0f;
        }
        __syncthreads();

        UNROLL for (u32 kk = 0; kk < 8u; kk++) {
            float a[8], b[8];
            UNROLL for (u32 im = 0; im < 8u; im++) a[im] = As[kk][ty + im * 16u];
            UNROLL for (u32 in = 0; in < 8u; in++) b[in] = Bs[kk][tx + in * 16u];
            UNROLL for (u32 im = 0; im < 8u; im++) {
                UNROLL for (u32 in = 0; in < 8u; in++) acc[im][in] = fmaf(a[im], b[in], acc[im][in]);
            }
        }
        __syncthreads();
    }

    const bool has_bias = (p.flags & 1u) != 0u;
    const bool do_gelu = (p.flags & 2u) != 0u;
    const bool add_to_out = (p.flags & 4u) != 0u;
    float bias[8];
    UNROLL for (u32 in = 0; in < 8u; in++) {
        const u32 gn = n0 + tx + in * 16u;
        bias[in] = (has_bias && gn < p.n) ? vision_bf16(p.b[gn]) : 0.0f;
    }
    UNROLL for (u32 im = 0; im < 8u; im++) {
        const u32 gm = m0 + ty + im * 16u;
        if (gm >= p.m) continue;
        float *row = p.out + size_t(gm) * p.n;
        UNROLL for (u32 in = 0; in < 8u; in++) {
            const u32 gn = n0 + tx + in * 16u;
            if (gn < p.n) {
                float v = acc[im][in] + bias[in];
                if (do_gelu) v = vision_gelu(v);
                row[gn] = add_to_out ? (row[gn] + v) : v;
            }
        }
    }
}

struct VisionNorm {
    const u16 *w;
    const u16 *b;
    const float *x;
    float *out;
    u32 rows, width;
};

/// Exact LayerNorm (`eps = 1e-5`) with BF16 weight and bias. Grid `(rows, 1, 1)`, 256 threads.
KERNEL vision_layernorm(VisionNorm p) {
    __shared__ float scratch[WARPS];
    const u32 tid = threadIdx.x;
    const float *src = p.x + size_t(blockIdx.x) * p.width;
    float *dst = p.out + size_t(blockIdx.x) * p.width;

    float sum = 0.0f;
    for (u32 i = tid; i < p.width; i += THREADS) sum += src[i];
    const float mean = block_sum(sum, scratch) / float(p.width);

    float sq = 0.0f;
    for (u32 i = tid; i < p.width; i += THREADS) {
        const float d = src[i] - mean;
        sq = fmaf(d, d, sq);
    }
    const float scale = rsqrtf(block_sum(sq, scratch) / float(p.width) + 1e-5f);
    for (u32 i = tid; i < p.width; i += THREADS) {
        dst[i] = fmaf((src[i] - mean) * scale, vision_bf16(p.w[i]), vision_bf16(p.b[i]));
    }
}

struct VisionRope {
    float *q;
    float *k;
    const float *angles;
    u32 rows, unused;
};

/// 2D RoPE on vision Q and K in place (`16` heads x `64` dim = `32` pairs). Grid `(rows, 16, 1)`, 32 threads.
KERNEL vision_rope(VisionRope p) {
    const u32 row = blockIdx.x, head = blockIdx.y, pair = threadIdx.x;
    const float cos_v = p.angles[size_t(row) * 64u + pair * 2u];
    const float sin_v = p.angles[size_t(row) * 64u + pair * 2u + 1u];
    const size_t at = size_t(row) * 1024u + head * 64u + pair * 2u;
    float *q = p.q + at;
    float *k = p.k + at;
    const float q0 = q[0], q1 = q[1];
    q[0] = q0 * cos_v - q1 * sin_v;
    q[1] = q1 * cos_v + q0 * sin_v;
    const float k0 = k[0], k1 = k[1];
    k[0] = k0 * cos_v - k1 * sin_v;
    k[1] = k1 * cos_v + k0 * sin_v;
}

struct VisionAttend {
    const float *q;
    const float *k;
    const float *v;
    float *out;
    u32 rows, unused;
};

/// Tiled non-causal FlashAttention (`16` heads, `HEAD = 64`, `scale = 0.125`).
/// Grid `(ceil(rows / 32), 16, 1)`, 256 threads (8 warps x 4 query rows = 32 query rows sharing 32-key tiles).
KERNEL vision_attend(VisionAttend p) {
    __shared__ float Qt[32][64];
    __shared__ union {
        float Kt[64][33];
        float Vt[32][65];
    } kv;

    const u32 tid = threadIdx.x;
    const u32 sg = tid >> 5, lane = tid & 31u;
    const u32 head = blockIdx.y;
    const u32 q_base = blockIdx.x * 32u + sg * 4u;

    UNROLL for (u32 r = 0; r < 4u; r++) {
        const u32 qr = q_base + r;
        if (qr < p.rows) {
            const size_t q_at = size_t(qr) * 1024u + head * 64u;
            Qt[sg * 4u + r][lane] = p.q[q_at + lane];
            Qt[sg * 4u + r][lane + 32u] = p.q[q_at + lane + 32u];
        } else {
            Qt[sg * 4u + r][lane] = 0.0f;
            Qt[sg * 4u + r][lane + 32u] = 0.0f;
        }
    }
    float o0[4], o1[4], m[4], l[4];
    UNROLL for (u32 r = 0; r < 4u; r++) {
        o0[r] = 0.0f;
        o1[r] = 0.0f;
        m[r] = -INF;
        l[r] = 0.0f;
    }

    for (u32 kb = 0; kb < p.rows; kb += 32u) {
        const u32 k_len = min(32u, p.rows - kb);
        for (u32 idx = tid; idx < 32u * 64u; idx += THREADS) {
            const u32 kr = idx >> 6, kc = idx & 63u;
            kv.Kt[kc][kr] = (kr < k_len) ? p.k[size_t(kb + kr) * 1024u + head * 64u + kc] : 0.0f;
        }
        __syncthreads();

        float dot[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        UNROLL for (u32 d = 0; d < 64u; d++) {
            const float kd = kv.Kt[d][lane];
            UNROLL for (u32 r = 0; r < 4u; r++) dot[r] = fmaf(Qt[sg * 4u + r][d], kd, dot[r]);
        }
        float w[4];
        UNROLL for (u32 r = 0; r < 4u; r++) {
            const float score = (lane < k_len) ? (dot[r] * 0.125f) : -INF;
            const float m_new = fmaxf(m[r], warp_max(score));
            const float alpha = expf(m[r] - m_new);
            w[r] = (lane < k_len) ? expf(score - m_new) : 0.0f;
            l[r] = fmaf(l[r], alpha, warp_sum(w[r]));
            m[r] = m_new;
            o0[r] *= alpha;
            o1[r] *= alpha;
        }
        __syncthreads();

        for (u32 idx = tid; idx < 32u * 64u; idx += THREADS) {
            const u32 kr = idx >> 6, kc = idx & 63u;
            kv.Vt[kr][kc] = (kr < k_len) ? p.v[size_t(kb + kr) * 1024u + head * 64u + kc] : 0.0f;
        }
        __syncthreads();

        for (u32 kr = 0; kr < k_len; kr++) {
            const float v0 = kv.Vt[kr][lane], v1 = kv.Vt[kr][lane + 32u];
            UNROLL for (u32 r = 0; r < 4u; r++) {
                const float wk = __shfl_sync(~0u, w[r], kr);
                o0[r] = fmaf(wk, v0, o0[r]);
                o1[r] = fmaf(wk, v1, o1[r]);
            }
        }
        __syncthreads();
    }

    UNROLL for (u32 r = 0; r < 4u; r++) {
        const u32 qr = q_base + r;
        if (qr < p.rows) {
            const size_t out_at = size_t(qr) * 1024u + head * 64u;
            const float inv_l = 1.0f / l[r];
            p.out[out_at + lane] = o0[r] * inv_l;
            p.out[out_at + lane + 32u] = o1[r] * inv_l;
        }
    }
}

struct VisionAddScaled {
    const u16 *gamma;
    const float *more;
    float *x;
    u32 count, width;
};

/// LayerScale residual add: `x[i] += bf16(gamma[i % width]) * more[i]`.
KERNEL vision_add_scaled(VisionAddScaled p) {
    const u32 i = blockIdx.x * THREADS + threadIdx.x;
    if (i < p.count) p.x[i] = fmaf(vision_bf16(p.gamma[i % p.width]), p.more[i], p.x[i]);
}

struct ApplyEngram {
    float *hidden;
    const float *key, *value, *mask;
    float gate_temp, gate_bias;
};

/// Cosine-similarity context-gated Engram residual: `h += mask[t] * alpha * v` (one block per token).
KERNEL apply_engram(ApplyEngram p) {
    const u32 token = blockIdx.x, tid = threadIdx.x;
    const float m = p.mask[token];
    if (m == 0.0f) return;
    __shared__ float scratch[WARPS];
    float *h = p.hidden + size_t(token) * HIDDEN;
    const float *k = p.key + size_t(token) * HIDDEN;
    const float *v = p.value + size_t(token) * HIDDEN;
    float hh = 0.0f, kk = 0.0f, hk = 0.0f;
    for (u32 i = tid; i < HIDDEN; i += THREADS) {
        const float hv = h[i], kv = k[i];
        hh += hv * hv;
        kk += kv * kv;
        hk += hv * kv;
    }
    hh = block_sum(hh, scratch);
    kk = block_sum(kk, scratch);
    hk = block_sum(hk, scratch);
    float alpha = 1.0f;
    if (kk > 1e-12f) {
        const float cos_sim = hk / (sqrtf(hh + 1e-12f) * sqrtf(kk + 1e-12f));
        const float z = fminf(fmaxf(cos_sim * p.gate_temp + p.gate_bias, -40.0f), 40.0f);
        alpha = 1.0f / (1.0f + expf(-z));
    }
    const float coeff = m * alpha;
    for (u32 i = tid; i < HIDDEN; i += THREADS) {
        h[i] += coeff * v[i];
    }
}

// ---- Clean-room CHRKVC1 cross-layer int4 KV codec (single-pass folded online softmax) ----

static constexpr u32 KVC_SPLITS = 16;
static constexpr u32 KVC_U_TILE = 16;
static constexpr u32 KVC_HOT_RING = 640;
static constexpr u32 REL_DIM = 16;

FN u32 kvc_pack_half2(float a, float b) {
#if __CUDA_ARCH__ >= 800
    u32 out;
    asm("cvt.rn.f16x2.f32 %0, %2, %1;" : "=r"(out) : "f"(a), "f"(b));
    return out;
#else
    return u32(to_half(a)) | (u32(to_half(b)) << 16);
#endif
}

FN u32 kvc_unpack_pair_h2(unsigned char byte) {
    return kvc_pack_half2(float(byte & 0xFu) - 7.5f, float(byte >> 4) - 7.5f);
}

#if __CUDA_ARCH__ >= 800
FN void kvc_mma_m16n8k16(
    float &d0, float &d1, float &d2, float &d3,
    u32 a0, u32 a1, u32 a2, u32 a3,
    u32 b0, u32 b1,
    float c0, float c1, float c2, float c3)
{
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%10, %11, %12, %13};"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3));
}
#endif

struct KvCodecEncode {
    const u16 *enc;
    const float *bias;
    const u16 *cache_k[3];
    const u16 *cache_v[3];
    unsigned char *codes;
    u32 rank;
    u32 n_runs;
    u32 start_pos;
    u32 sinks;
    u32 count;
    u32 _pad;
};

/// Pack completed tokens' full-attention [K; V] into symmetric half-integer int4 codes.
/// Tiles up to 8 tokens per block so `enc` weights are read once per 8 tokens during prefill.
/// Grid: (rank / 8, ceil(count / 8), 1), Threads: 128 (4 warps; each warp packs 1 byte = 2 rows).
KERNEL kv_codec_encode(KvCodecEncode p) {
    const u32 warp = threadIdx.x / LANES;
    const u32 lane = threadIdx.x % LANES;
    const u32 byte_idx = blockIdx.x * 4u + warp;
    const u32 row0 = byte_idx * 2u;
    const u32 row1 = row0 + 1u;
    const u32 tok0 = blockIdx.y * 8u;
    const u32 n_tok = (p.count - tok0 < 8u) ? (p.count - tok0) : 8u;
    const size_t in_dim = size_t(p.n_runs) * 2u * KV_DIM;
    const u16 *w0 = p.enc + size_t(row0) * in_dim;
    const u16 *w1 = p.enc + size_t(row1) * in_dim;

    u32 slots[8];
    float acc0[8], acc1[8];
    UNROLL for (u32 k = 0u; k < 8u; k++) {
        const u32 u = p.start_pos + tok0 + (k < n_tok ? k : 0u);
        slots[k] = p.sinks + (u % KVC_HOT_RING);
        acc0[k] = 0.0f;
        acc1[k] = 0.0f;
    }

    for (u32 m = 0u; m < p.n_runs; m++) {
        const size_t base_k = size_t(m) * 2u * KV_DIM;
        const size_t base_v = base_k + KV_DIM;
        for (u32 i = lane * 4u; i < KV_DIM; i += LANES * 4u) {
            float wk0[4], wk1[4], wv0[4], wv1[4];
            UNROLL for (u32 j = 0u; j < 4u; j++) {
                wk0[j] = from_half(w0[base_k + i + j]);
                wk1[j] = from_half(w1[base_k + i + j]);
                wv0[j] = from_half(w0[base_v + i + j]);
                wv1[j] = from_half(w1[base_v + i + j]);
            }
            for (u32 k = 0u; k < n_tok; k++) {
                const u16 *xk = p.cache_k[m] + size_t(slots[k]) * KV_DIM + i;
                const u16 *xv = p.cache_v[m] + size_t(slots[k]) * KV_DIM + i;
                UNROLL for (u32 j = 0u; j < 4u; j++) {
                    const float vk = from_half(xk[j]);
                    const float vv = from_half(xv[j]);
                    acc0[k] += wk0[j] * vk + wv0[j] * vv;
                    acc1[k] += wk1[j] * vk + wv1[j] * vv;
                }
            }
        }
    }
    const float b0 = p.bias[row0];
    const float b1 = p.bias[row1];
    for (u32 k = 0u; k < n_tok; k++) {
        const float v0 = warp_sum(acc0[k]) + b0;
        const float v1 = warp_sum(acc1[k]) + b1;
        if (lane == 0u) {
            const u32 u = p.start_pos + tok0 + k;
            const unsigned char q0 = (unsigned char)fminf(fmaxf(floorf(v0 + 0.5f), 0.0f), 15.0f);
            const unsigned char q1 = (unsigned char)fminf(fmaxf(floorf(v1 + 0.5f), 0.0f), 15.0f);
            p.codes[size_t(u) * size_t(p.rank >> 1) + byte_idx] = (unsigned char)(q0 | (q1 << 4));
        }
    }
}

struct KvCodecFoldQ {
    const float *q;
    const u16 *wk;
    const float *mu_k;
    float *q_tilde;
    float *b_mean;
    u32 first_tok;
    u32 rank;
    u32 chunk;
    u32 _pad;
};

/// Fold query heads once per KV head across all `chunk * SHARED` (<= 24) query heads so W_K is read once.
/// Grid: (KV_HEADS, ceil(rank / 128), 1), Threads: 128.
KERNEL kv_codec_fold_q(KvCodecFoldQ p) {
    __shared__ float q_sh[24][HEAD_DIM];
    const u32 kv = blockIdx.x;
    const u32 c = blockIdx.y * 128u + threadIdx.x;
    const u32 tid = threadIdx.x;
    const u32 n_q = p.chunk * SHARED;
    const float scale = rsqrtf(float(HEAD_DIM));

    for (u32 qi = 0u; qi < n_q; qi++) {
        const u32 tok = qi / SHARED;
        const u32 r = qi % SHARED;
        const u32 h = kv * SHARED + r;
        const float *qh = p.q + size_t((p.first_tok + tok) * HEADS + h) * HEAD_DIM;
        q_sh[qi][tid] = qh[tid] * scale;
    }
    __syncthreads();

    if (blockIdx.y == 0u) {
        const u32 warp = tid >> 5;
        const u32 lane = tid & 31u;
        const float *mk = p.mu_k + kv * HEAD_DIM;
        for (u32 qi = warp; qi < n_q; qi += 4u) {
            float b = 0.0f;
            for (u32 d = lane * 4u; d < HEAD_DIM; d += LANES * 4u) {
                b += q_sh[qi][d] * mk[d] + q_sh[qi][d + 1u] * mk[d + 1u] + q_sh[qi][d + 2u] * mk[d + 2u]
                     + q_sh[qi][d + 3u] * mk[d + 3u];
            }
            b = warp_sum(b);
            if (lane == 0u) {
                const u32 tok = qi / SHARED;
                const u32 r = qi % SHARED;
                p.b_mean[tok * HEADS + kv * SHARED + r] = b;
            }
        }
    }

    if (c < p.rank) {
        float acc[24];
        for (u32 qi = 0u; qi < n_q; qi++) acc[qi] = 0.0f;
        const u16 *wk_base = p.wk + size_t(kv * HEAD_DIM) * size_t(p.rank) + c;
        for (u32 d = 0u; d < HEAD_DIM; d++) {
            const float w = from_half(wk_base[size_t(d) * size_t(p.rank)]);
            for (u32 qi = 0u; qi < n_q; qi++) {
                acc[qi] += q_sh[qi][d] * w;
            }
        }
        for (u32 qi = 0u; qi < n_q; qi++) {
            const u32 tok = qi / SHARED;
            const u32 r = qi % SHARED;
            const u32 h = kv * SHARED + r;
            p.q_tilde[size_t(tok * HEADS + h) * size_t(p.rank) + c] = acc[qi];
        }
    }
}

struct KvCodecAttend {
    const float *rel;
    const float *profiles;
    const unsigned char *codes;
    const float *q_tilde;
    const float *b_mean;
    float *scores;
    float *sums;
    u32 first_tok;
    u32 position;
    u32 sinks;
    u32 recent;
    u32 rank;
    u32 total_rows;
};

/// Warp-sliced tiled online softmax over packed int4 codes [sinks .. t - recent].
/// Each block handles 16 query rows (tok, head) and 1 split of 16-key tiles; each warp owns 128 latent dims.
/// Uses FP16->FP32 Tensor Core MMA (mma.sync.m16n8k16) on sm_80+ and register-tiled scalar fallback on older GPUs.
/// Grid: (KVC_SPLITS, ceil(chunk * HEADS / 16), 1), Threads: max(1, ceil(rank / 128)) * 32.
template <u32 MAX_HALF_RANK>
FN void kv_codec_attend_impl(const KvCodecAttend &p) {
    __shared__ unsigned char c_smem[KVC_U_TILE][MAX_HALF_RANK + 4u];
    __shared__ float s_red[MAX_HALF_RANK <= 1024u ? 16 : 8][256];
    __shared__ float s_acc[256];
    __shared__ u16 p_smem[16][KVC_U_TILE];
    __shared__ float b_sh[16];
    __shared__ float rel_sh[16][REL_DIM];
    __shared__ u32 t_sh[16];
    __shared__ u32 comp_end_sh[16];
    __shared__ float m_sh[16];
    __shared__ float z_sh[16];
    __shared__ float alpha_sh[16];
    __shared__ float beta_sh[16];

    const u32 split = blockIdx.x;
    const u32 row_base = blockIdx.y * 16u;
    const u32 tid = threadIdx.x;
    const u32 warp = tid >> 5;
    const u32 lane = tid & 31u;
    const u32 warps = blockDim.x >> 5;
    const u32 half_rank = p.rank >> 1;
    const u32 warp_dim = warp * 128u;
    const u32 warp_byte = warp * 64u;
    const u32 gid = lane >> 2;
    const u32 tid4 = lane & 3u;

    if (tid < 16u) {
        const u32 row = row_base + tid;
        if (row < p.total_rows) {
            const u32 tok = row / HEADS;
            const u32 t = p.position + p.first_tok + tok;
            t_sh[tid] = t;
            comp_end_sh[tid] = (t >= p.sinks + p.recent) ? (t - p.recent + 1u) : p.sinks;
            b_sh[tid] = p.b_mean[row];
        } else {
            t_sh[tid] = 0u;
            comp_end_sh[tid] = p.sinks;
            b_sh[tid] = 0.0f;
        }
        m_sh[tid] = -1e30f;
        z_sh[tid] = 0.0f;
    }
    for (u32 idx = tid; idx < 16u * REL_DIM; idx += blockDim.x) {
        const u32 r = idx / REL_DIM;
        const u32 d = idx % REL_DIM;
        const u32 row = row_base + r;
        if (row < p.total_rows) {
            const u32 tok = row / HEADS;
            const u32 h = row % HEADS;
            rel_sh[r][d] = p.rel[((p.first_tok + tok) * HEADS + h) * REL_DIM + d];
        } else {
            rel_sh[r][d] = 0.0f;
        }
    }
    __syncthreads();

    const u32 last_r = (row_base + 15u < p.total_rows) ? 15u : (p.total_rows - 1u - row_base);
    const u32 max_comp_end = comp_end_sh[last_r];

    const u32 r0 = row_base + gid;
    const u32 r1 = row_base + gid + 8u;
    const float *qt0 = (r0 < p.total_rows) ? (p.q_tilde + size_t(r0) * size_t(p.rank)) : nullptr;
    const float *qt1 = (r1 < p.total_rows) ? (p.q_tilde + size_t(r1) * size_t(p.rank)) : nullptr;

#if __CUDA_ARCH__ >= 800
    u32 q_reg[8][4];
    UNROLL for (int kt = 0; kt < 8; kt++) {
        const u32 c0 = warp_dim + u32(kt) * 16u + tid4 * 2u;
        const u32 c1 = c0 + 8u;
        q_reg[kt][0] = (qt0 && c0 < p.rank) ? kvc_pack_half2(qt0[c0], qt0[c0 + 1u]) : 0u;
        q_reg[kt][1] = (qt1 && c0 < p.rank) ? kvc_pack_half2(qt1[c0], qt1[c0 + 1u]) : 0u;
        q_reg[kt][2] = (qt0 && c1 < p.rank) ? kvc_pack_half2(qt0[c1], qt0[c1 + 1u]) : 0u;
        q_reg[kt][3] = (qt1 && c1 < p.rank) ? kvc_pack_half2(qt1[c1], qt1[c1 + 1u]) : 0u;
    }
#else
    float q_reg[16][4];
    UNROLL for (int nt = 0; nt < 16; nt++) {
        const u32 c = warp_dim + u32(nt) * 8u + tid4 * 2u;
        q_reg[nt][0] = (qt0 && c < p.rank) ? qt0[c] : 0.0f;
        q_reg[nt][1] = (qt0 && c < p.rank) ? qt0[c + 1u] : 0.0f;
        q_reg[nt][2] = (qt1 && c < p.rank) ? qt1[c] : 0.0f;
        q_reg[nt][3] = (qt1 && c < p.rank) ? qt1[c + 1u] : 0.0f;
    }
#endif

    float o_reg[16][4];
    UNROLL for (int nt = 0; nt < 16; nt++) {
        o_reg[nt][0] = 0.0f;
        o_reg[nt][1] = 0.0f;
        o_reg[nt][2] = 0.0f;
        o_reg[nt][3] = 0.0f;
    }

    const u32 words_per_key = half_rank >> 2;
    for (u32 base = p.sinks + split * KVC_U_TILE; base < max_comp_end; base += KVC_SPLITS * KVC_U_TILE) {
        const u32 u_count = (max_comp_end - base < KVC_U_TILE) ? (max_comp_end - base) : KVC_U_TILE;
        for (u32 idx = tid; idx < KVC_U_TILE * words_per_key; idx += blockDim.x) {
            const u32 k = idx / words_per_key;
            const u32 w = idx % words_per_key;
            u32 val = 0u;
            if (k < u_count) {
                val = ((const u32 *)(p.codes + size_t(base + k) * size_t(half_rank)))[w];
            }
            ((u32 *)c_smem[k])[w] = val;
        }
        __syncthreads();

        float s0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float s1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#if __CUDA_ARCH__ >= 800
        UNROLL for (int kt = 0; kt < 8; kt++) {
            const u32 kb = warp_byte + u32(kt) * 8u;
            if (kb < half_rank) {
                const u32 b0_lo = kvc_unpack_pair_h2(c_smem[gid][kb + tid4]);
                const u32 b1_lo = kvc_unpack_pair_h2(c_smem[gid][kb + tid4 + 4u]);
                kvc_mma_m16n8k16(
                    s0[0], s0[1], s0[2], s0[3],
                    q_reg[kt][0], q_reg[kt][1], q_reg[kt][2], q_reg[kt][3],
                    b0_lo, b1_lo, s0[0], s0[1], s0[2], s0[3]);
                const u32 b0_hi = kvc_unpack_pair_h2(c_smem[gid + 8u][kb + tid4]);
                const u32 b1_hi = kvc_unpack_pair_h2(c_smem[gid + 8u][kb + tid4 + 4u]);
                kvc_mma_m16n8k16(
                    s1[0], s1[1], s1[2], s1[3],
                    q_reg[kt][0], q_reg[kt][1], q_reg[kt][2], q_reg[kt][3],
                    b0_hi, b1_hi, s1[0], s1[1], s1[2], s1[3]);
            }
        }
#else
        // Fallback for sm < 80: exact same 16x16 partial scores per warp, reduced across tid4 via shfl.
        UNROLL for (int k = 0; k < 16; k++) {
            float acc0 = 0.0f, acc1 = 0.0f;
            UNROLL for (int nt = 0; nt < 16; nt++) {
                const u32 b_idx = warp_byte + u32(nt) * 4u + tid4;
                if (b_idx < half_rank) {
                    const unsigned char byte = c_smem[k][b_idx];
                    const float c0 = float(byte & 0xFu) - 7.5f;
                    const float c1 = float(byte >> 4) - 7.5f;
                    acc0 = fmaf(q_reg[nt][0], c0, fmaf(q_reg[nt][1], c1, acc0));
                    acc1 = fmaf(q_reg[nt][2], c0, fmaf(q_reg[nt][3], c1, acc1));
                }
            }
            acc0 += __shfl_xor_sync(~0u, acc0, 1);
            acc0 += __shfl_xor_sync(~0u, acc0, 2);
            acc1 += __shfl_xor_sync(~0u, acc1, 1);
            acc1 += __shfl_xor_sync(~0u, acc1, 2);
            if (k < 8) {
                if (u32(k) == tid4 * 2u) { s0[0] = acc0; s0[2] = acc1; }
                if (u32(k) == tid4 * 2u + 1u) { s0[1] = acc0; s0[3] = acc1; }
            } else {
                const u32 k8 = u32(k - 8);
                if (k8 == tid4 * 2u) { s1[0] = acc0; s1[2] = acc1; }
                if (k8 == tid4 * 2u + 1u) { s1[1] = acc0; s1[3] = acc1; }
            }
        }
#endif

        constexpr u32 RED_SLOTS = (MAX_HALF_RANK <= 1024u) ? 16u : 8u;
        for (u32 w0 = 0u; w0 < warps; w0 += RED_SLOTS) {
            if (warp >= w0 && warp < w0 + RED_SLOTS) {
                const u32 slot = warp - w0;
                s_red[slot][gid * 16u + tid4 * 2u] = s0[0];
                s_red[slot][gid * 16u + tid4 * 2u + 1u] = s0[1];
                s_red[slot][(gid + 8u) * 16u + tid4 * 2u] = s0[2];
                s_red[slot][(gid + 8u) * 16u + tid4 * 2u + 1u] = s0[3];
                s_red[slot][gid * 16u + 8u + tid4 * 2u] = s1[0];
                s_red[slot][gid * 16u + 8u + tid4 * 2u + 1u] = s1[1];
                s_red[slot][(gid + 8u) * 16u + 8u + tid4 * 2u] = s1[2];
                s_red[slot][(gid + 8u) * 16u + 8u + tid4 * 2u + 1u] = s1[3];
            }
            __syncthreads();
            const u32 w_cnt = (warps - w0 < RED_SLOTS) ? (warps - w0) : RED_SLOTS;
            const bool last_wave = (w0 + RED_SLOTS >= warps);
            for (u32 idx = tid; idx < 256u; idx += blockDim.x) {
                float acc = (w0 == 0u) ? 0.0f : s_acc[idx];
                for (u32 w = 0u; w < w_cnt; w++) {
                    acc += s_red[w][idx];
                }
                if (last_wave) {
                    const u32 r = idx >> 4;
                    const u32 k = idx & 15u;
                    const u32 u = base + k;
                    if (u < comp_end_sh[r]) {
                        acc += b_sh[r];
                        const u32 dist = t_sh[r] - u;
                        if (dist < EXTENT) {
                            const float *prof = p.profiles + dist * REL_DIM;
                            float rb = 0.0f;
                            UNROLL for (u32 d = 0u; d < REL_DIM; d++) {
                                rb = fmaf(rel_sh[r][d], prof[d], rb);
                            }
                            acc += rb;
                        }
                    } else {
                        acc = -1e30f;
                    }
                }
                s_acc[idx] = acc;
            }
            __syncthreads();
        }

        if (tid < 16u) {
            const u32 r = tid;
            if (base < comp_end_sh[r]) {
                float mt = -1e30f;
                UNROLL for (int k = 0; k < 16; k++) {
                    mt = fmaxf(mt, s_acc[r * 16u + u32(k)]);
                }
                float zt = 0.0f;
                UNROLL for (int k = 0; k < 16; k++) {
                    const u16 h_e = (base + u32(k) < comp_end_sh[r]) ? to_half(expf(s_acc[r * 16u + u32(k)] - mt)) : 0u;
                    p_smem[r][k] = h_e;
                    zt += from_half(h_e);
                }
                const float m_old = m_sh[r];
                const float m_new = fmaxf(m_old, mt);
                const float a = (z_sh[r] > 0.0f) ? expf(m_old - m_new) : 0.0f;
                const float b = expf(mt - m_new);
                m_sh[r] = m_new;
                z_sh[r] = fmaf(a, z_sh[r], b * zt);
                alpha_sh[r] = a;
                beta_sh[r] = b;
            } else {
                UNROLL for (int k = 0; k < 16; k++) p_smem[r][k] = 0u;
                alpha_sh[r] = 1.0f;
                beta_sh[r] = 0.0f;
            }
        }
        __syncthreads();

        const float a0 = alpha_sh[gid], b0 = beta_sh[gid];
        const float a1 = alpha_sh[gid + 8u], b1 = beta_sh[gid + 8u];
#if __CUDA_ARCH__ >= 800
        const u32 p_a0 = u32(p_smem[gid][tid4 * 2u]) | (u32(p_smem[gid][tid4 * 2u + 1u]) << 16);
        const u32 p_a1 = u32(p_smem[gid + 8u][tid4 * 2u]) | (u32(p_smem[gid + 8u][tid4 * 2u + 1u]) << 16);
        const u32 p_a2 = u32(p_smem[gid][tid4 * 2u + 8u]) | (u32(p_smem[gid][tid4 * 2u + 9u]) << 16);
        const u32 p_a3 = u32(p_smem[gid + 8u][tid4 * 2u + 8u]) | (u32(p_smem[gid + 8u][tid4 * 2u + 9u]) << 16);
        UNROLL for (int nt = 0; nt < 16; nt++) {
            const u32 dim_in_warp = u32(nt) * 8u + gid;
            const u32 byte_idx = warp_byte + (dim_in_warp >> 1);
            if (byte_idx < half_rank) {
                const u32 shift = (dim_in_warp & 1u) << 2;
                const u32 cb0 = kvc_pack_half2(
                    float((c_smem[tid4 * 2u][byte_idx] >> shift) & 0xFu) - 7.5f,
                    float((c_smem[tid4 * 2u + 1u][byte_idx] >> shift) & 0xFu) - 7.5f);
                const u32 cb1 = kvc_pack_half2(
                    float((c_smem[tid4 * 2u + 8u][byte_idx] >> shift) & 0xFu) - 7.5f,
                    float((c_smem[tid4 * 2u + 9u][byte_idx] >> shift) & 0xFu) - 7.5f);
                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                kvc_mma_m16n8k16(d0, d1, d2, d3, p_a0, p_a1, p_a2, p_a3, cb0, cb1, 0.0f, 0.0f, 0.0f, 0.0f);
                if (b0 != 0.0f) {
                    o_reg[nt][0] = fmaf(a0, o_reg[nt][0], b0 * d0);
                    o_reg[nt][1] = fmaf(a0, o_reg[nt][1], b0 * d1);
                }
                if (b1 != 0.0f) {
                    o_reg[nt][2] = fmaf(a1, o_reg[nt][2], b1 * d2);
                    o_reg[nt][3] = fmaf(a1, o_reg[nt][3], b1 * d3);
                }
            }
        }
#else
        UNROLL for (int nt = 0; nt < 16; nt++) {
            const u32 b_idx = warp_byte + u32(nt) * 4u + tid4;
            if (b_idx < half_rank) {
                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                UNROLL for (int k = 0; k < 16; k++) {
                    const unsigned char byte = c_smem[k][b_idx];
                    const float c0 = float(byte & 0xFu) - 7.5f;
                    const float c1 = float(byte >> 4) - 7.5f;
                    const float p0 = from_half(p_smem[gid][k]);
                    const float p1 = from_half(p_smem[gid + 8u][k]);
                    d0 = fmaf(p0, c0, d0);
                    d1 = fmaf(p0, c1, d1);
                    d2 = fmaf(p1, c0, d2);
                    d3 = fmaf(p1, c1, d3);
                }
                if (b0 != 0.0f) {
                    o_reg[nt][0] = fmaf(a0, o_reg[nt][0], b0 * d0);
                    o_reg[nt][1] = fmaf(a0, o_reg[nt][1], b0 * d1);
                }
                if (b1 != 0.0f) {
                    o_reg[nt][2] = fmaf(a1, o_reg[nt][2], b1 * d2);
                    o_reg[nt][3] = fmaf(a1, o_reg[nt][3], b1 * d3);
                }
            }
        }
#endif
        __syncthreads();
    }

    if (tid < 16u) {
        const u32 row = row_base + tid;
        if (row < p.total_rows) {
            const size_t sc_base = size_t(row * KVC_SPLITS + split) * 2u;
            p.scores[sc_base] = m_sh[tid];
            p.scores[sc_base + 1u] = z_sh[tid];
        }
    }
    const size_t sum_stride = size_t(p.rank);
    const size_t r0_off = size_t(r0 * KVC_SPLITS + split) * sum_stride;
    const size_t r1_off = size_t(r1 * KVC_SPLITS + split) * sum_stride;
    UNROLL for (int nt = 0; nt < 16; nt++) {
        const u32 col = warp_dim + u32(nt) * 8u + tid4 * 2u;
        if (col < p.rank) {
            if (r0 < p.total_rows) {
                p.sums[r0_off + col] = o_reg[nt][0];
                p.sums[r0_off + col + 1u] = o_reg[nt][1];
            }
            if (r1 < p.total_rows) {
                p.sums[r1_off + col] = o_reg[nt][2];
                p.sums[r1_off + col + 1u] = o_reg[nt][3];
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(512, 1) kv_codec_attend_2k(KvCodecAttend p) { kv_codec_attend_impl<1024u>(p); }
extern "C" __global__ void __launch_bounds__(1024, 1) kv_codec_attend_4k(KvCodecAttend p) { kv_codec_attend_impl<2048u>(p); }

struct KvCodecFinish {
    const float *q;
    const float *rel;
    const float *sinks_act;
    const float *gate;
    const float *profiles;
    const u16 *cache_k;
    const u16 *cache_v;
    const u16 *wv;
    const float *mu_v;
    const float *scores;
    const float *sums;
    float *out;
    u32 first_tok;
    u32 position;
    u32 sinks;
    u32 recent;
    u32 rank;
};

/// Merge KVC_SPLITS compressed splits and unfold W_V once across all 3 GQA heads of a KV head,
/// then run zero-barrier warp-per-head exact attention over sinks + recent ring and apply gate.
/// Grid: (KV_HEADS, chunk_tokens, 1), Threads: 128.
KERNEL kv_codec_finish(KvCodecFinish p) {
    __shared__ float lat[SHARED][HEAD_DIM];
    __shared__ float sw[SHARED][KVC_SPLITS];
    __shared__ float m_comp_sh[SHARED];
    __shared__ float z_comp_sh[SHARED];
    __shared__ float o_comp_sh[SHARED][HEAD_DIM];
    const u32 kv = blockIdx.x;
    const u32 tok = blockIdx.y;
    const u32 tid = threadIdx.x;
    const u32 warp = tid >> 5;
    const u32 lane = tid & 31u;
    const u32 abs_tok = p.first_tok + tok;
    const u32 t = p.position + abs_tok;
    const u32 comp_end = (t >= p.sinks + p.recent) ? (t - p.recent + 1u) : p.sinks;

    float o_comp[SHARED] = {0.0f, 0.0f, 0.0f};
    if (tid < SHARED) {
        const u32 h = kv * SHARED + tid;
        float mc = -1e30f;
        float zc = 0.0f;
        if (comp_end > p.sinks) {
            const size_t sc_base = size_t((tok * HEADS + h) * KVC_SPLITS) * 2u;
            for (u32 s = 0u; s < KVC_SPLITS; s++) {
                const float zs = p.scores[sc_base + s * 2u + 1u];
                if (zs > 0.0f) mc = fmaxf(mc, p.scores[sc_base + s * 2u]);
            }
            for (u32 s = 0u; s < KVC_SPLITS; s++) {
                const float zs = p.scores[sc_base + s * 2u + 1u];
                const float ws = zs > 0.0f ? expf(p.scores[sc_base + s * 2u] - mc) : 0.0f;
                sw[tid][s] = ws;
                zc += ws * zs;
            }
        }
        m_comp_sh[tid] = mc;
        z_comp_sh[tid] = zc;
    }
    __syncthreads();

    if (comp_end > p.sinks && (z_comp_sh[0] > 0.0f || z_comp_sh[1] > 0.0f || z_comp_sh[2] > 0.0f)) {
        const u16 *wv_row = p.wv + size_t(kv * HEAD_DIM + tid) * size_t(p.rank);
        for (u32 c0 = 0u; c0 < p.rank; c0 += HEAD_DIM) {
            UNROLL for (u32 r = 0u; r < SHARED; r++) {
                float merged = 0.0f;
                if (z_comp_sh[r] > 0.0f && c0 + tid < p.rank) {
                    const size_t sum_base = size_t((tok * HEADS + kv * SHARED + r) * KVC_SPLITS) * size_t(p.rank);
                    for (u32 s = 0u; s < KVC_SPLITS; s++) {
                        if (sw[r][s] != 0.0f) {
                            merged += sw[r][s] * p.sums[sum_base + size_t(s) * size_t(p.rank) + c0 + tid];
                        }
                    }
                }
                lat[r][tid] = merged;
            }
            __syncthreads();
            const u32 lim = (p.rank - c0 < HEAD_DIM) ? (p.rank - c0) : HEAD_DIM;
            for (u32 j = 0u; j < lim; j++) {
                const float w = from_half(wv_row[c0 + j]);
                o_comp[0] += w * lat[0][j];
                o_comp[1] += w * lat[1][j];
                o_comp[2] += w * lat[2][j];
            }
            __syncthreads();
        }
        const float mv = p.mu_v[kv * HEAD_DIM + tid];
        UNROLL for (u32 r = 0u; r < SHARED; r++) {
            if (z_comp_sh[r] > 0.0f) o_comp[r] += z_comp_sh[r] * mv;
        }
    }
    UNROLL for (u32 r = 0u; r < SHARED; r++) {
        o_comp_sh[r][tid] = o_comp[r];
    }
    __syncthreads();

    // Exact FP16 sinks + recent attention: 1 warp per GQA head (warps 0, 1, 2), ZERO block barriers!
    if (warp < SHARED) {
        const u32 r = warp;
        const u32 h = kv * SHARED + r;
        const float q_scale = rsqrtf(float(HEAD_DIM));
        const float *qh = p.q + size_t(abs_tok * HEADS + h) * HEAD_DIM + lane * 4u;
        float qv[4];
        UNROLL for (u32 j = 0u; j < 4u; j++) qv[j] = qh[j] * q_scale;
        const float rel_v = (lane < REL_DIM) ? p.rel[(abs_tok * HEADS + h) * REL_DIM + lane] : 0.0f;

        float m_ex = -1e30f;
        float z_ex = 0.0f;
        float o_ex[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        const u32 sink_end = p.sinks < t + 1u ? p.sinks : t + 1u;
        const u32 recent_start = sink_end > comp_end ? sink_end : comp_end;
        for (u32 pass = 0u; pass < 2u; pass++) {
            const u32 u0 = pass == 0u ? 0u : recent_start;
            const u32 u1 = pass == 0u ? sink_end : (t + 1u);
            for (u32 u = u0; u < u1; u++) {
                const u32 slot = (u < p.sinks) ? u : (p.sinks + (u % KVC_HOT_RING));
                const size_t kv_off = size_t(slot) * KV_DIM + kv * HEAD_DIM + lane * 4u;
                float kv_v[4], vv[4];
                UNROLL for (u32 j = 0u; j < 4u; j++) {
                    kv_v[j] = from_half(p.cache_k[kv_off + j]);
                    vv[j] = from_half(p.cache_v[kv_off + j]);
                }
                float dot_p = qv[0] * kv_v[0] + qv[1] * kv_v[1] + qv[2] * kv_v[2] + qv[3] * kv_v[3];
                const u32 dist = t - u;
                if (dist < EXTENT && lane < REL_DIM) {
                    dot_p += rel_v * p.profiles[dist * REL_DIM + lane];
                }
                const float score = warp_sum(dot_p);
                const float nm = fmaxf(m_ex, score);
                const float a = expf(m_ex - nm);
                const float e = expf(score - nm);
                z_ex = a * z_ex + e;
                UNROLL for (u32 j = 0u; j < 4u; j++) o_ex[j] = a * o_ex[j] + e * vv[j];
                m_ex = nm;
            }
        }

        const float m_comp = m_comp_sh[r];
        const float z_comp = z_comp_sh[r];
        const float sink_s = p.sinks_act[abs_tok * HEADS + h];
        const float m_all = fmaxf(fmaxf(m_comp, m_ex), sink_s);
        const float wc = z_comp > 0.0f ? expf(m_comp - m_all) : 0.0f;
        const float we = z_ex > 0.0f ? expf(m_ex - m_all) : 0.0f;
        const float ws = expf(sink_s - m_all);
        const float z_all = wc * z_comp + we * z_ex + ws;
        const size_t out_base = size_t(abs_tok * HEADS + h) * HEAD_DIM + lane * 4u;
        UNROLL for (u32 j = 0u; j < 4u; j++) {
            const float gate = 1.0f / (1.0f + expf(-p.gate[out_base + j]));
            p.out[out_base + j] = ((wc * o_comp_sh[r][lane * 4u + j] + we * o_ex[j]) / z_all) * gate;
        }
    }
}

// ---- Clean-room CHRKVC1 v2: Per-KV-head separate K/V dynamic-int4 (11x fewer FLOPs, K8/V8-class speed) ----

static constexpr u32 KVC2_KEYS = 32;

struct KvCodec2Encode {
    const u16 *enc_k;
    const float *bias_k;
    const u16 *enc_v;
    const float *bias_v;
    const u16 *cache_k[3];
    const u16 *cache_v[3];
    unsigned char *code_k;
    unsigned char *code_v;
    u16 *scale_k;
    u16 *scale_v;
    u32 rank_k;
    u32 rank_v;
    u32 n_runs;
    u32 start_pos;
    u32 sinks;
    u32 pos_stride;
};

/// Encode one (kv_head, token) of a v2 group into separate dynamic-FP16-scaled int4 code_k and code_v.
/// Grid: (KV_HEADS, count, 1), Threads: 256.
KERNEL kv_codec2_encode(KvCodec2Encode p) {
    __shared__ float xk_sh[3 * HEAD_DIM];
    __shared__ float xv_sh[3 * HEAD_DIM];
    __shared__ float red[WARPS];
    __shared__ unsigned char q_sh[256];

    const u32 kv = blockIdx.x;
    const u32 u = p.start_pos + blockIdx.y;
    const u32 tid = threadIdx.x;
    const u32 warp = tid >> 5;
    const u32 lane = tid & 31u;
    const u32 slot = p.sinks + (u % KVC_HOT_RING);
    const u32 head_in = p.n_runs * HEAD_DIM;

    for (u32 i = tid; i < head_in; i += THREADS) {
        const u32 m = i / HEAD_DIM;
        const u32 d = i % HEAD_DIM;
        const size_t off = size_t(slot) * KV_DIM + kv * HEAD_DIM + d;
        xk_sh[i] = from_half(p.cache_k[m][off]);
        xv_sh[i] = from_half(p.cache_v[m][off]);
    }
    __syncthreads();

    // 1. Encode K with dynamic per-(token, kv_head) FP16 scale.
    float zk = 0.0f;
    if (tid < p.rank_k) {
        const u16 *ek = p.enc_k + size_t(kv * p.rank_k + tid) * size_t(head_in);
        zk = p.bias_k[kv * p.rank_k + tid];
        for (u32 i = 0u; i < head_in; i++) {
            zk += from_half(ek[i]) * xk_sh[i];
        }
    }
    float w_max = warp_max(tid < p.rank_k ? fabsf(zk) : 0.0f);
    if (lane == 0u) red[warp] = w_max;
    __syncthreads();
    float max_k = red[0];
    UNROLL for (u32 g = 1u; g < WARPS; g++) max_k = fmaxf(max_k, red[g]);
    const u16 sk_h = to_half(fmaxf(max_k / 7.5f, 1e-8f));
    const float sk = from_half(sk_h);
    if (tid < p.rank_k) {
        q_sh[tid] = (unsigned char)fminf(fmaxf(floorf(zk / sk + 7.5f + 0.5f), 0.0f), 15.0f);
    }
    __syncthreads();
    const u32 half_rk = p.rank_k >> 1;
    const size_t head_u = size_t(kv) * size_t(p.pos_stride) + size_t(u);
    if (tid < half_rk) {
        p.code_k[head_u * size_t(half_rk) + tid] =
            (unsigned char)(q_sh[tid * 2u] | (q_sh[tid * 2u + 1u] << 4));
    }
    if (tid == 0u) {
        p.scale_k[head_u] = sk_h;
    }
    __syncthreads();

    // 2. Encode V with dynamic per-(token, kv_head) FP16 scale.
    float zv = 0.0f;
    if (tid < p.rank_v) {
        const u16 *ev = p.enc_v + size_t(kv * p.rank_v + tid) * size_t(head_in);
        zv = p.bias_v[kv * p.rank_v + tid];
        for (u32 i = 0u; i < head_in; i++) {
            zv += from_half(ev[i]) * xv_sh[i];
        }
    }
    w_max = warp_max(tid < p.rank_v ? fabsf(zv) : 0.0f);
    if (lane == 0u) red[warp] = w_max;
    __syncthreads();
    float max_v = red[0];
    UNROLL for (u32 g = 1u; g < WARPS; g++) max_v = fmaxf(max_v, red[g]);
    const u16 sv_h = to_half(fmaxf(max_v / 7.5f, 1e-8f));
    const float sv = from_half(sv_h);
    if (tid < p.rank_v) {
        q_sh[tid] = (unsigned char)fminf(fmaxf(floorf(zv / sv + 7.5f + 0.5f), 0.0f), 15.0f);
    }
    __syncthreads();
    const u32 half_rv = p.rank_v >> 1;
    if (tid < half_rv) {
        p.code_v[head_u * size_t(half_rv) + tid] =
            (unsigned char)(q_sh[tid * 2u] | (q_sh[tid * 2u + 1u] << 4));
    }
    if (tid == 0u) {
        p.scale_v[head_u] = sv_h;
    }
}

struct KvCodec2FoldQ {
    const float *q;
    const u16 *wk;
    const float *mu_k;
    float *q_tilde;
    float *b_mean;
    u32 first_tok;
    u32 rank_k;
};

/// Fold all 3 GQA query heads of (kv_head, tok) into per-head key latent space (rank_k <= 256).
/// Grid: (KV_HEADS, chunk, 1), Threads: 256.
KERNEL kv_codec2_fold_q(KvCodec2FoldQ p) {
    __shared__ float q_sh[SHARED][HEAD_DIM];
    const u32 kv = blockIdx.x;
    const u32 tok = blockIdx.y;
    const u32 tid = threadIdx.x;
    const u32 warp = tid >> 5;
    const u32 lane = tid & 31u;
    const u32 abs_tok = p.first_tok + tok;
    const float scale = rsqrtf(float(HEAD_DIM));

    for (u32 i = tid; i < SHARED * HEAD_DIM; i += THREADS) {
        const u32 r = i / HEAD_DIM;
        const u32 d = i % HEAD_DIM;
        q_sh[r][d] = p.q[size_t(abs_tok * HEADS + kv * SHARED + r) * HEAD_DIM + d] * scale;
    }
    __syncthreads();

    if (warp < SHARED) {
        const float *mk = p.mu_k + kv * HEAD_DIM;
        float b = 0.0f;
        for (u32 d = lane * 4u; d < HEAD_DIM; d += LANES * 4u) {
            b += q_sh[warp][d] * mk[d] + q_sh[warp][d + 1u] * mk[d + 1u] + q_sh[warp][d + 2u] * mk[d + 2u]
                 + q_sh[warp][d + 3u] * mk[d + 3u];
        }
        b = warp_sum(b);
        if (lane == 0u) {
            p.b_mean[tok * HEADS + kv * SHARED + warp] = b;
        }
    }

    if (tid < p.rank_k) {
        const u16 *wk_base = p.wk + size_t(kv * HEAD_DIM) * size_t(p.rank_k) + tid;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
        for (u32 d = 0u; d < HEAD_DIM; d++) {
            const float w = from_half(wk_base[size_t(d) * size_t(p.rank_k)]);
            a0 += q_sh[0][d] * w;
            a1 += q_sh[1][d] * w;
            a2 += q_sh[2][d] * w;
        }
        const size_t base_out = size_t(tok * HEADS + kv * SHARED) * size_t(p.rank_k) + tid;
        p.q_tilde[base_out] = a0;
        p.q_tilde[base_out + p.rank_k] = a1;
        p.q_tilde[base_out + size_t(2u) * p.rank_k] = a2;
    }
}

struct KvCodec2Attend {
    const float *rel;
    const float *profiles;
    const unsigned char *code_k;
    const unsigned char *code_v;
    const u16 *scale_k;
    const u16 *scale_v;
    const float *q_tilde;
    const float *b_mean;
    float *scores;
    float *sums;
    u32 first_tok;
    u32 tok_in_chunk;
    u32 position;
    u32 sinks;
    u32 recent;
    u32 rank_k;
    u32 rank_v;
    u32 pos_stride;
};

/// Fast per-KV-head online softmax over 32-key blocks of separate dynamic-int4 K and V codes.
/// Head-major `[kv_head, pos, rank/2]` layout enables coalesced 128-bit `uint4` loads;
/// V_TILES=4 (32 dims/warp) keeps all 4 warps active for rank_v<=128 (`--kv-bits 4`) and halves
/// `o_reg`, enabling WIDTH=16 (48 rows) for 2x less prefill KV traffic. All widths are 0-ULP exact.
/// Grid: (KV_HEADS * KVC_SPLITS, count_w, 1), Threads: 128 (4 warps).
template <u32 WIDTH, u32 MAX_RK, u32 V_TILES>
FN void kv_codec2_attend_impl(const KvCodec2Attend &p) {
    constexpr u32 ROWS = WIDTH * SHARED;
    constexpr u32 M_BLOCKS = (ROWS + 15u) / 16u;
    constexpr u32 WARP_V_DIMS = V_TILES * 8u;
    constexpr u32 WARP_V_BYTES = WARP_V_DIMS >> 1;
    constexpr u32 CSMEM_STRIDE = (MAX_RK >> 1) + 4u; // 68 or 132 bytes

    __shared__ u16 q_sh[ROWS][MAX_RK];
    __shared__ unsigned char c_smem[KVC2_KEYS][CSMEM_STRIDE];
    __shared__ float s_sh[ROWS][KVC2_KEYS];
    __shared__ u16 p_sh[ROWS][KVC2_KEYS];
    __shared__ float rel_sh[ROWS][REL_DIM];
    __shared__ float sk_sh[KVC2_KEYS];
    __shared__ float sv_sh[KVC2_KEYS];
    __shared__ float b_sh[ROWS];
    __shared__ u32 t_sh[ROWS];
    __shared__ u32 comp_end_sh[ROWS];
    __shared__ float m_sh[ROWS];
    __shared__ float z_sh[ROWS];
    __shared__ float alpha_sh[ROWS];
    __shared__ float beta_sh[ROWS];
    __shared__ u32 any_beta_sh;

    const u32 kv = blockIdx.x / KVC_SPLITS;
    const u32 split = blockIdx.x % KVC_SPLITS;
    const u32 tok0 = p.tok_in_chunk + blockIdx.y * WIDTH;
    const u32 tid = threadIdx.x;
    const u32 warp = tid >> 5;
    const u32 lane = tid & 31u;
    const u32 gid = lane >> 2;
    const u32 tid4 = lane & 3u;
    const u32 half_rk = p.rank_k >> 1;
    const u32 half_rv = p.rank_v >> 1;
    const u32 qwords_rk = half_rk >> 4; // 16-byte uint4 chunks per key (4 for r=128, 8 for r=256)
    const u32 qwords_rv = half_rv >> 4;
    const u32 warp_v_dim = warp * WARP_V_DIMS;
    const u32 warp_v_byte = warp * WARP_V_BYTES;
    const size_t head_pos_base = size_t(kv) * size_t(p.pos_stride);
    const unsigned char *code_k_head = p.code_k + head_pos_base * size_t(half_rk);
    const unsigned char *code_v_head = p.code_v + head_pos_base * size_t(half_rv);
    const u16 *scale_k_head = p.scale_k + head_pos_base;
    const u16 *scale_v_head = p.scale_v + head_pos_base;

    for (u32 idx = tid; idx < ROWS * MAX_RK; idx += 128u) {
        const u32 r = idx / MAX_RK;
        const u32 c = idx % MAX_RK;
        u16 val = 0u;
        if (c < p.rank_k) {
            const u32 tok = tok0 + r / SHARED;
            const u32 h = kv * SHARED + r % SHARED;
            val = to_half(p.q_tilde[size_t(tok * HEADS + h) * size_t(p.rank_k) + c]);
        }
        q_sh[r][c] = val;
    }
    if (tid < ROWS) {
        const u32 tok = tok0 + tid / SHARED;
        const u32 h = kv * SHARED + tid % SHARED;
        const u32 t = p.position + p.first_tok + tok;
        t_sh[tid] = t;
        comp_end_sh[tid] = (t >= p.sinks + p.recent) ? (t - p.recent + 1u) : p.sinks;
        b_sh[tid] = p.b_mean[tok * HEADS + h];
        m_sh[tid] = -1e30f;
        z_sh[tid] = 0.0f;
    }
    for (u32 idx = tid; idx < ROWS * REL_DIM; idx += 128u) {
        const u32 r = idx / REL_DIM;
        const u32 d = idx % REL_DIM;
        const u32 tok = tok0 + r / SHARED;
        const u32 h = kv * SHARED + r % SHARED;
        rel_sh[r][d] = p.rel[((p.first_tok + tok) * HEADS + h) * REL_DIM + d];
    }
    __syncthreads();

    const u32 max_comp_end = comp_end_sh[ROWS - 1u];

    float o_reg[M_BLOCKS][V_TILES][4];
    UNROLL for (u32 mb = 0u; mb < M_BLOCKS; mb++) {
        UNROLL for (u32 nt = 0u; nt < V_TILES; nt++) {
            o_reg[mb][nt][0] = 0.0f;
            o_reg[mb][nt][1] = 0.0f;
            o_reg[mb][nt][2] = 0.0f;
            o_reg[mb][nt][3] = 0.0f;
        }
    }

    const u32 k_base = warp * 8u;
    const u32 k_tiles = p.rank_k >> 4;
    for (u32 base = p.sinks + split * KVC2_KEYS; base < max_comp_end; base += KVC_SPLITS * KVC2_KEYS) {
        const u32 u_count = (max_comp_end - base < KVC2_KEYS) ? (max_comp_end - base) : KVC2_KEYS;
        if (tid < KVC2_KEYS) {
            if (tid < u_count) {
                sk_sh[tid] = from_half(scale_k_head[base + tid]);
                sv_sh[tid] = from_half(scale_v_head[base + tid]);
            } else {
                sk_sh[tid] = 0.0f;
                sv_sh[tid] = 0.0f;
            }
        }
        if (tid == 0u) any_beta_sh = 0u;
        // Coalesced 128-bit loads from contiguous head-major code_k_head.
        for (u32 idx = tid; idx < KVC2_KEYS * qwords_rk; idx += 128u) {
            const u32 k = idx / qwords_rk;
            const u32 qw = idx % qwords_rk;
            uint4 val = make_uint4(0u, 0u, 0u, 0u);
            if (k < u_count) {
                val = ((const uint4 *)(code_k_head + size_t(base + k) * size_t(half_rk)))[qw];
            }
            u32 *dst = ((u32 *)c_smem[k]) + qw * 4u;
            dst[0] = val.x;
            dst[1] = val.y;
            dst[2] = val.z;
            dst[3] = val.w;
        }
        __syncthreads();

        // 1. S[ROWS, 32] = Q[ROWS, rank_k] @ K[32, rank_k]^T (each warp owns 8 complete keys, 0 cross-warp sync!)
#if __CUDA_ARCH__ >= 800
        float s_acc[M_BLOCKS][4];
        UNROLL for (u32 mb = 0u; mb < M_BLOCKS; mb++) {
            s_acc[mb][0] = 0.0f;
            s_acc[mb][1] = 0.0f;
            s_acc[mb][2] = 0.0f;
            s_acc[mb][3] = 0.0f;
        }
        for (u32 kt = 0u; kt < k_tiles; kt++) {
            const u32 kb = kt * 8u;
            const u32 b0 = kvc_unpack_pair_h2(c_smem[k_base + gid][kb + tid4]);
            const u32 b1 = kvc_unpack_pair_h2(c_smem[k_base + gid][kb + tid4 + 4u]);
            const u32 c0 = kt * 16u + tid4 * 2u;
            UNROLL for (u32 mb = 0u; mb < M_BLOCKS; mb++) {
                const u32 r0 = mb * 16u + gid;
                const u32 r1 = r0 + 8u;
                const u32 a0 = (r0 < ROWS) ? *(const u32 *)&q_sh[r0][c0] : 0u;
                const u32 a1 = (r1 < ROWS) ? *(const u32 *)&q_sh[r1][c0] : 0u;
                const u32 a2 = (r0 < ROWS) ? *(const u32 *)&q_sh[r0][c0 + 8u] : 0u;
                const u32 a3 = (r1 < ROWS) ? *(const u32 *)&q_sh[r1][c0 + 8u] : 0u;
                kvc_mma_m16n8k16(
                    s_acc[mb][0], s_acc[mb][1], s_acc[mb][2], s_acc[mb][3],
                    a0, a1, a2, a3, b0, b1,
                    s_acc[mb][0], s_acc[mb][1], s_acc[mb][2], s_acc[mb][3]);
            }
        }
        UNROLL for (u32 mb = 0u; mb < M_BLOCKS; mb++) {
            const u32 r0 = mb * 16u + gid;
            const u32 r1 = r0 + 8u;
            if (r0 < ROWS) {
                s_sh[r0][k_base + tid4 * 2u] = s_acc[mb][0];
                s_sh[r0][k_base + tid4 * 2u + 1u] = s_acc[mb][1];
            }
            if (r1 < ROWS) {
                s_sh[r1][k_base + tid4 * 2u] = s_acc[mb][2];
                s_sh[r1][k_base + tid4 * 2u + 1u] = s_acc[mb][3];
            }
        }
#else
        UNROLL for (u32 kl = 0u; kl < 8u; kl++) {
            const u32 kg = k_base + kl;
            UNROLL for (u32 mb = 0u; mb < M_BLOCKS; mb++) {
                const u32 r0 = mb * 16u + gid;
                const u32 r1 = r0 + 8u;
                float acc0 = 0.0f, acc1 = 0.0f;
                for (u32 b_idx = tid4; b_idx < half_rk; b_idx += 4u) {
                    const unsigned char byte = c_smem[kg][b_idx];
                    const float c0 = float(byte & 0xFu) - 7.5f;
                    const float c1 = float(byte >> 4) - 7.5f;
                    const u32 d = b_idx * 2u;
                    if (r0 < ROWS) {
                        acc0 = fmaf(from_half(q_sh[r0][d]), c0, fmaf(from_half(q_sh[r0][d + 1u]), c1, acc0));
                    }
                    if (r1 < ROWS) {
                        acc1 = fmaf(from_half(q_sh[r1][d]), c0, fmaf(from_half(q_sh[r1][d + 1u]), c1, acc1));
                    }
                }
                acc0 += __shfl_xor_sync(~0u, acc0, 1);
                acc0 += __shfl_xor_sync(~0u, acc0, 2);
                acc1 += __shfl_xor_sync(~0u, acc1, 1);
                acc1 += __shfl_xor_sync(~0u, acc1, 2);
                if (tid4 == 0u) {
                    if (r0 < ROWS) s_sh[r0][kg] = acc0;
                    if (r1 < ROWS) s_sh[r1][kg] = acc1;
                }
            }
        }
#endif
        __syncthreads();

        // 2. Online softmax over 32 keys (1 lane = 1 key, 1 warp per row; 0 serial reduction!)
        for (u32 r = warp; r < ROWS; r += 4u) {
            const u32 ce = comp_end_sh[r];
            const u32 u = base + lane;
            float sc = -1e30f;
            if (u < ce) {
                sc = fmaf(s_sh[r][lane], sk_sh[lane], b_sh[r]);
                const u32 dist = t_sh[r] - u;
                if (dist < EXTENT) {
                    const float *prof = p.profiles + dist * REL_DIM;
                    float rb = 0.0f;
                    UNROLL for (u32 d = 0u; d < REL_DIM; d++) {
                        rb = fmaf(rel_sh[r][d], prof[d], rb);
                    }
                    sc += rb;
                }
            }
            if (base < ce) {
                const float mt = warp_max(sc);
                const u16 h_e = (u < ce) ? to_half(expf(sc - mt)) : 0u;
                p_sh[r][lane] = h_e;
                const float zt = warp_sum(from_half(h_e));
                if (lane == 0u) {
                    const float m_old = m_sh[r];
                    const float m_new = fmaxf(m_old, mt);
                    const float a = (z_sh[r] > 0.0f) ? expf(m_old - m_new) : 0.0f;
                    const float b = expf(mt - m_new);
                    m_sh[r] = m_new;
                    z_sh[r] = fmaf(a, z_sh[r], b * zt);
                    alpha_sh[r] = a;
                    beta_sh[r] = b;
                    if (b != 0.0f) any_beta_sh = 1u;
                }
            } else {
                p_sh[r][lane] = 0u;
                if (lane == 0u) {
                    alpha_sh[r] = 1.0f;
                    beta_sh[r] = 0.0f;
                }
            }
        }
        __syncthreads();

        if (any_beta_sh != 0u) {
            // Coalesced 128-bit loads from contiguous head-major code_v_head (skipped entirely when all beta == 0).
            for (u32 idx = tid; idx < KVC2_KEYS * qwords_rv; idx += 128u) {
                const u32 k = idx / qwords_rv;
                const u32 qw = idx % qwords_rv;
                uint4 val = make_uint4(0u, 0u, 0u, 0u);
                if (k < u_count) {
                    val = ((const uint4 *)(code_v_head + size_t(base + k) * size_t(half_rv)))[qw];
                }
                u32 *dst = ((u32 *)c_smem[k]) + qw * 4u;
                dst[0] = val.x;
                dst[1] = val.y;
                dst[2] = val.z;
                dst[3] = val.w;
            }
            __syncthreads();

            // 3. O = alpha * O + beta * (P[ROWS, 32] @ (sv * V[32, rank_v])), WARP_V_DIMS per warp.
            if (warp_v_dim < p.rank_v) {
#if __CUDA_ARCH__ >= 800
                const u32 k0 = tid4 * 2u;
                const u32 k1 = k0 + 1u;
                const u32 k2 = k0 + 8u;
                const u32 k3 = k2 + 1u;
                const u32 k4 = 16u + k0;
                const u32 k5 = k4 + 1u;
                const u32 k6 = 16u + k2;
                const u32 k7 = k6 + 1u;
                const float sv0 = sv_sh[k0], sv1 = sv_sh[k1], sv2 = sv_sh[k2], sv3 = sv_sh[k3];
                const float sv4 = sv_sh[k4], sv5 = sv_sh[k5], sv6 = sv_sh[k6], sv7 = sv_sh[k7];
                UNROLL for (u32 nt = 0u; nt < V_TILES; nt++) {
                    const u32 dim_in_warp = nt * 8u + gid;
                    const u32 byte_idx = warp_v_byte + (dim_in_warp >> 1);
                    if (byte_idx < half_rv) {
                        const u32 shift = (dim_in_warp & 1u) << 2;
                        const u32 vb0 = kvc_pack_half2(
                            (float((c_smem[k0][byte_idx] >> shift) & 0xFu) - 7.5f) * sv0,
                            (float((c_smem[k1][byte_idx] >> shift) & 0xFu) - 7.5f) * sv1);
                        const u32 vb1 = kvc_pack_half2(
                            (float((c_smem[k2][byte_idx] >> shift) & 0xFu) - 7.5f) * sv2,
                            (float((c_smem[k3][byte_idx] >> shift) & 0xFu) - 7.5f) * sv3);
                        const u32 vb2 = kvc_pack_half2(
                            (float((c_smem[k4][byte_idx] >> shift) & 0xFu) - 7.5f) * sv4,
                            (float((c_smem[k5][byte_idx] >> shift) & 0xFu) - 7.5f) * sv5);
                        const u32 vb3 = kvc_pack_half2(
                            (float((c_smem[k6][byte_idx] >> shift) & 0xFu) - 7.5f) * sv6,
                            (float((c_smem[k7][byte_idx] >> shift) & 0xFu) - 7.5f) * sv7);
                        UNROLL for (u32 mb = 0u; mb < M_BLOCKS; mb++) {
                            const u32 r0 = mb * 16u + gid;
                            const u32 r1 = r0 + 8u;
                            const u32 p0 = (r0 < ROWS) ? *(const u32 *)&p_sh[r0][k0] : 0u;
                            const u32 p1 = (r1 < ROWS) ? *(const u32 *)&p_sh[r1][k0] : 0u;
                            const u32 p2 = (r0 < ROWS) ? *(const u32 *)&p_sh[r0][k2] : 0u;
                            const u32 p3 = (r1 < ROWS) ? *(const u32 *)&p_sh[r1][k2] : 0u;
                            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                            kvc_mma_m16n8k16(d0, d1, d2, d3, p0, p1, p2, p3, vb0, vb1, d0, d1, d2, d3);
                            const u32 p4 = (r0 < ROWS) ? *(const u32 *)&p_sh[r0][k4] : 0u;
                            const u32 p5 = (r1 < ROWS) ? *(const u32 *)&p_sh[r1][k4] : 0u;
                            const u32 p6 = (r0 < ROWS) ? *(const u32 *)&p_sh[r0][k6] : 0u;
                            const u32 p7 = (r1 < ROWS) ? *(const u32 *)&p_sh[r1][k6] : 0u;
                            kvc_mma_m16n8k16(d0, d1, d2, d3, p4, p5, p6, p7, vb2, vb3, d0, d1, d2, d3);
                            if (r0 < ROWS && beta_sh[r0] != 0.0f) {
                                const float a = alpha_sh[r0], b = beta_sh[r0];
                                o_reg[mb][nt][0] = fmaf(a, o_reg[mb][nt][0], b * d0);
                                o_reg[mb][nt][1] = fmaf(a, o_reg[mb][nt][1], b * d1);
                            }
                            if (r1 < ROWS && beta_sh[r1] != 0.0f) {
                                const float a = alpha_sh[r1], b = beta_sh[r1];
                                o_reg[mb][nt][2] = fmaf(a, o_reg[mb][nt][2], b * d2);
                                o_reg[mb][nt][3] = fmaf(a, o_reg[mb][nt][3], b * d3);
                            }
                        }
                    }
                }
#else
                UNROLL for (u32 nt = 0u; nt < V_TILES; nt++) {
                    const u32 b_idx = warp_v_byte + nt * 4u + tid4;
                    if (b_idx < half_rv) {
                        UNROLL for (u32 mb = 0u; mb < M_BLOCKS; mb++) {
                            const u32 r0 = mb * 16u + gid;
                            const u32 r1 = r0 + 8u;
                            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                            for (u32 k = 0u; k < KVC2_KEYS; k++) {
                                const unsigned char byte = c_smem[k][b_idx];
                                const float sv = sv_sh[k];
                                const float v0 = (float(byte & 0xFu) - 7.5f) * sv;
                                const float v1 = (float(byte >> 4) - 7.5f) * sv;
                                if (r0 < ROWS) {
                                    const float pv0 = from_half(p_sh[r0][k]);
                                    d0 = fmaf(pv0, v0, d0);
                                    d1 = fmaf(pv0, v1, d1);
                                }
                                if (r1 < ROWS) {
                                    const float pv1 = from_half(p_sh[r1][k]);
                                    d2 = fmaf(pv1, v0, d2);
                                    d3 = fmaf(pv1, v1, d3);
                                }
                            }
                            if (r0 < ROWS && beta_sh[r0] != 0.0f) {
                                const float a = alpha_sh[r0], b = beta_sh[r0];
                                o_reg[mb][nt][0] = fmaf(a, o_reg[mb][nt][0], b * d0);
                                o_reg[mb][nt][1] = fmaf(a, o_reg[mb][nt][1], b * d1);
                            }
                            if (r1 < ROWS && beta_sh[r1] != 0.0f) {
                                const float a = alpha_sh[r1], b = beta_sh[r1];
                                o_reg[mb][nt][2] = fmaf(a, o_reg[mb][nt][2], b * d2);
                                o_reg[mb][nt][3] = fmaf(a, o_reg[mb][nt][3], b * d3);
                            }
                        }
                    }
                }
#endif
            }
        }
        __syncthreads();
    }

    if (tid < ROWS) {
        const u32 tok = tok0 + tid / SHARED;
        const u32 h = kv * SHARED + tid % SHARED;
        const size_t sc_base = size_t((tok * HEADS + h) * KVC_SPLITS + split) * 2u;
        p.scores[sc_base] = m_sh[tid];
        p.scores[sc_base + 1u] = z_sh[tid];
    }
    if (warp_v_dim < p.rank_v) {
        UNROLL for (u32 mb = 0u; mb < M_BLOCKS; mb++) {
            const u32 r0 = mb * 16u + gid;
            const u32 r1 = r0 + 8u;
            const u32 tok_r0 = tok0 + r0 / SHARED;
            const u32 h_r0 = kv * SHARED + r0 % SHARED;
            const u32 tok_r1 = tok0 + r1 / SHARED;
            const u32 h_r1 = kv * SHARED + r1 % SHARED;
            const size_t off0 = size_t((tok_r0 * HEADS + h_r0) * KVC_SPLITS + split) * size_t(p.rank_v);
            const size_t off1 = size_t((tok_r1 * HEADS + h_r1) * KVC_SPLITS + split) * size_t(p.rank_v);
            UNROLL for (u32 nt = 0u; nt < V_TILES; nt++) {
                const u32 col = warp_v_dim + nt * 8u + tid4 * 2u;
                if (col < p.rank_v) {
                    if (r0 < ROWS) {
                        p.sums[off0 + col] = o_reg[mb][nt][0];
                        p.sums[off0 + col + 1u] = o_reg[mb][nt][1];
                    }
                    if (r1 < ROWS) {
                        p.sums[off1 + col] = o_reg[mb][nt][2];
                        p.sums[off1 + col + 1u] = o_reg[mb][nt][3];
                    }
                }
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(128, 2) kv_codec2_attend_w16_r128(KvCodec2Attend p) {
    kv_codec2_attend_impl<16u, 128u, 4u>(p);
}
extern "C" __global__ void __launch_bounds__(128, 4) kv_codec2_attend_w8_r128(KvCodec2Attend p) {
    kv_codec2_attend_impl<8u, 128u, 4u>(p);
}
extern "C" __global__ void __launch_bounds__(128, 4) kv_codec2_attend_w4_r128(KvCodec2Attend p) {
    kv_codec2_attend_impl<4u, 128u, 4u>(p);
}
extern "C" __global__ void __launch_bounds__(128, 4) kv_codec2_attend_w2_r128(KvCodec2Attend p) {
    kv_codec2_attend_impl<2u, 128u, 4u>(p);
}
extern "C" __global__ void __launch_bounds__(128, 4) kv_codec2_attend_w1_r128(KvCodec2Attend p) {
    kv_codec2_attend_impl<1u, 128u, 4u>(p);
}
extern "C" __global__ void __launch_bounds__(128, 2) kv_codec2_attend_w8(KvCodec2Attend p) {
    kv_codec2_attend_impl<8u, 256u, 8u>(p);
}
extern "C" __global__ void __launch_bounds__(128, 4) kv_codec2_attend_w4(KvCodec2Attend p) {
    kv_codec2_attend_impl<4u, 256u, 8u>(p);
}
extern "C" __global__ void __launch_bounds__(128, 4) kv_codec2_attend_w2(KvCodec2Attend p) {
    kv_codec2_attend_impl<2u, 256u, 8u>(p);
}
extern "C" __global__ void __launch_bounds__(128, 4) kv_codec2_attend_w1(KvCodec2Attend p) {
    kv_codec2_attend_impl<1u, 256u, 8u>(p);
}

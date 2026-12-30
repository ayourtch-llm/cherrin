#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

// Multiply 32-row blocks of a trellis-coded matrix by a vector, decoding on the fly.
// Each SIMD lane decodes one row. See docs/FORMAT.md for the layout.

constant uint RATE [[function_constant(0)]];
/// Inputs multiplied at once: 1, 2, 4, 8 or 16. Weights are decoded once for all of them.
constant uint WIDTH [[function_constant(2)]];
constant uint MAX_WIDTH = 16;

constant uint LANES = 32;
constant uint CHUNK = 576;
constant uint ITERATIONS = 9;

inline ushort hash(ushort x) {
    x ^= x >> 8;
    x *= 0x88B5;
    x ^= x >> 7;
    x *= 0xDB2D;
    return x ^ (x >> 9);
}

/// Four weights, times 32.
inline half4 weights(ushort state, constant uint *lut) {
    ushort h = hash(state);
    uint packed = rotate(lut[h & 1023], 32 - 8 * uint(h >> 14));
    half4 w = half4(as_type<char4>(packed));
    return select(w, -w, (ushort4(h) & ushort4(1 << 10, 1 << 11, 1 << 12, 1 << 13)) != 0);
}

/// Streams are 32-bit words in order (16-bit for the odd halves), each from its most significant bit.
inline void load(device const uchar *at, uint lane, thread ushort *h) {
    if (RATE == 8) {
        device const ushort4 *p = (device const ushort4 *)(at + lane * 16);
        ushort4 a = p[0], b = p[1];
        h[1] = a.y; h[2] = a.x; h[3] = a.w; h[4] = a.z;
        h[5] = b.y; h[6] = b.x; h[7] = b.w; h[8] = b.z;
        return;
    }
    ushort4 a = *(device const ushort4 *)(at + lane * 8);
    h[1] = a.y; h[2] = a.x; h[3] = a.w; h[4] = a.z;
    if (RATE == 5) {
        h[5] = *(device const ushort *)(at + LANES * 8 + lane * 2);
    }
    if (RATE == 6 || RATE == 7) {
        ushort2 b = *(device const ushort2 *)(at + LANES * 8 + lane * 4);
        h[5] = b.y; h[6] = b.x;
    }
    if (RATE == 7) {
        h[7] = *(device const ushort *)(at + LANES * 12 + lane * 2);
    }
}

inline void add_products(float4 w, half4 x, thread float &sum) {
    const float4 v = float4(x);
    for (uint i = 0; i < 4; i++) sum = fma(w[i], v[i], sum);
}

/// One row's dot product with each input, before scaling. `at` is the row's first block, and
/// `starts` says where each input begins, in units of four values. One sum per input, rather than a
/// vector of them, leaves more registers free, which makes wide versions faster.
inline void trellis_row(device const uchar *at, device const half4 *x, thread const uint *starts, constant uint *lut,
                        uint chunks, uint lane, thread float *out) {
    const uint iteration_len = LANES * 2 * RATE;
    for (uint n = 0; n < WIDTH; n++) out[n] = 0;
    ushort h[9];
    for (uint c = 0; c < chunks; c++) {
        // Streams are tail-biting: the state starts as the last 16 bits.
        load(at + (ITERATIONS - 1) * iteration_len, lane, h);
        h[0] = h[RATE];
        for (uint i = 0; i < ITERATIONS; i++) {
            load(at, lane, h);
            for (uint step = 0; step < 16; step++) {
                const uint end = 16 + RATE * (step + 1);
                const uint word = (end - 1) / 16;
                const uint shift = 16 * (word + 1) - end;
                ushort state = ushort(((uint(h[word - 1]) << 16) | h[word]) >> shift);
                const float4 w = float4(weights(state, lut));
                for (uint n = 0; n < WIDTH; n++) add_products(w, x[starts[n] + step], out[n]);
            }
            h[0] = h[RATE];
            x += 16;
            at += iteration_len;
        }
    }
    for (uint n = 0; n < WIDTH; n++) out[n] *= 8.0f / 9.0f / 32.0f;
}

struct Multiply {
    /// Chunks (trellis) or groups (grouped) per row.
    uint parts;
    /// Values from one input or output to the next.
    uint x_stride, out_stride;
};

/// The grid is 32-row blocks by groups of `WIDTH` inputs.
kernel void trellis_mul(
    device const uchar *payload [[buffer(0)]],
    device const half4 *x [[buffer(1)]],
    device const float *scales [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant uint *lut [[buffer(4)]],
    constant Multiply &p [[buffer(5)]],
    uint2 at [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]])
{
    const uint row = at.x * LANES + lane, first = at.y * WIDTH;
    uint starts[MAX_WIDTH];
    float sums[MAX_WIDTH];
    for (uint n = 0; n < WIDTH; n++) starts[n] = (first + n) * p.x_stride / 4;
    trellis_row(payload + at.x * p.parts * (CHUNK * RATE), x, starts, lut, p.parts, lane, sums);
    for (uint n = 0; n < WIDTH; n++) out[(first + n) * p.out_stride + row] = sums[n] * scales[row];
}

// Grouped formats: 3, 4 or 5 bits per weight, with one scale per group of 128 (64 for 5 bits).

constant uint BITS [[function_constant(1)]];

/// One group's dot product with each input, before scaling. `at` is the group's first byte, and `x` where it starts
/// in an input. Weights are looked up in pairs. A pair's index is its two low codes, then its two high bits.
/// 4-bit codes have no high bits.
inline void grouped_sums(device const uchar *at, device const half4 *x, thread const uint *starts, constant half2 *pairs,
                         uint lane, thread float *sums) {
    const uint segment_len = LANES * 16;
    const uint low_segments = BITS == 4 ? 4 : 2;
    for (uint n = 0; n < WIDTH; n++) sums[n] = 0;
    for (uint s = 0; s < low_segments; s++) {
        uint4 low = *(device const uint4 *)(at + s * segment_len + lane * 16);
        device const uchar *high = at + 2 * segment_len;
        if (BITS == 3) {
            // 64 weights per segment.
            uint2 top = *(device const uint2 *)(high + lane * 16 + s * 8);
            for (uint j = 0; j < 4; j++) {
                uint l = low[j], t = top[j / 2] >> (16 * (j & 1));
                for (uint k = 0; k < 4; k++) {
                    half2 a = pairs[(l & 15) | (t & 3) << 4];
                    half2 b = pairs[(l >> 4 & 15) | (t >> 2 & 3) << 4];
                    const float4 w = float4(half4(a, b));
                    for (uint n = 0; n < WIDTH; n++) add_products(w, x[starts[n]], sums[n]);
                    x++;
                    l >>= 8;
                    t >>= 4;
                }
            }
        } else {
            // 32 weights per segment.
            uint t = BITS == 5 ? *(device const uint *)(high + lane * 8 + s * 4) : 0;
            for (uint j = 0; j < 4; j++) {
                uint l = low[j];
                for (uint k = 0; k < 2; k++) {
                    half2 a = pairs[(l & 255) | (t & 3) << 8];
                    half2 b = pairs[(l >> 8 & 255) | (t >> 2 & 3) << 8];
                    const float4 w = float4(half4(a, b));
                    for (uint n = 0; n < WIDTH; n++) add_products(w, x[starts[n]], sums[n]);
                    x++;
                    l >>= 16;
                    t >>= 4;
                }
            }
        }
    }
}

constant uint GROUP = BITS == 5 ? 64 : 128;
constant uint GROUP_LEN = LANES * GROUP * BITS / 8;

kernel void grouped_mul(
    device const uchar *payload [[buffer(0)]],
    device const half4 *x [[buffer(1)]],
    device const float *scales [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant half2 *pairs [[buffer(4)]],
    constant Multiply &p [[buffer(5)]],
    uint2 position [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]])
{
    const uint groups = p.parts, block = position.x, first = position.y * WIDTH;
    device const uchar *at = payload + block * groups * GROUP_LEN;
    scales += block * groups * LANES + lane;
    uint starts[MAX_WIDTH];
    float totals[MAX_WIDTH];
    for (uint n = 0; n < WIDTH; n++) {
        starts[n] = (first + n) * p.x_stride / 4;
        totals[n] = 0;
    }
    for (uint g = 0; g < groups; g++) {
        float sums[MAX_WIDTH];
        grouped_sums(at, x, starts, pairs, lane, sums);
        // `grouped_shared` must add these up in the same way.
        for (uint n = 0; n < WIDTH; n++) totals[n] = fma(sums[n], *scales, totals[n]);
        scales += LANES;
        x += GROUP / 4;
        at += GROUP_LEN;
    }
    for (uint n = 0; n < WIDTH; n++) out[(first + n) * p.out_stride + block * LANES + lane] = totals[n];
}

struct MultiplyShared {
    uint parts, x_stride, out_stride;
    /// Groups for each SIMD group, and how many of those there are.
    uint share, simd_groups;
};

/// `grouped_mul` for few inputs. Whole rows would keep a few SIMD groups busy for long, while most of the GPU has
/// nothing to do. So several SIMD groups share each block of 32 rows.
kernel void grouped_shared(
    device const uchar *payload [[buffer(0)]],
    device const half4 *x [[buffer(1)]],
    device const float *scales [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant half2 *pairs [[buffer(4)]],
    constant MultiplyShared &p [[buffer(5)]],
    threadgroup float *sums [[threadgroup(0)]],
    uint2 position [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint groups = p.parts, block = position.x, first = position.y * WIDTH;
    uint starts[MAX_WIDTH];
    for (uint n = 0; n < WIDTH; n++) starts[n] = (first + n) * p.x_stride / 4;
    const uint start = min(sg * p.share, groups), end = min(start + p.share, groups);
    device const uchar *at = payload + (block * groups + start) * GROUP_LEN;
    x += start * (GROUP / 4);
    for (uint g = start; g < end; g++) {
        float mine[MAX_WIDTH];
        grouped_sums(at, x, starts, pairs, lane, mine);
        for (uint n = 0; n < WIDTH; n++) sums[(g * WIDTH + n) * LANES + lane] = mine[n];
        x += GROUP / 4;
        at += GROUP_LEN;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Then each adds up some inputs, in the order of `grouped_mul`.
    scales += block * groups * LANES + lane;
    for (uint n = sg; n < WIDTH; n += p.simd_groups) {
        float total = 0;
        for (uint g = 0; g < groups; g++) total = fma(sums[(g * WIDTH + n) * LANES + lane], scales[g * LANES], total);
        out[(first + n) * p.out_stride + block * LANES + lane] = total;
    }
}

// The rest of the model, for a batch of consecutive tokens. Offsets count elements, not bytes.
// Per-token values are stored one token after another, and grids have one row or element per token.
//
// Buffers: 8 activations (f32), 9 rotated inputs (f16), 10 f32 weights, 11 f16 weights,
// 12 keys and values (f16), 13 expert routes, 14 expert table, 15 parameters.

constant uint HIDDEN = 2304;
constant uint INNER = 1152;
constant uint HEADS = 24;
constant uint HEAD_DIM = 128;
constant uint KV_DIM = 1024;
constant uint KV_HEADS = KV_DIM / HEAD_DIM;
constant uint THREADS = 256;
constant uint GROUPS = THREADS / LANES;
constant uint EXTENT = 1024;
constant uint EXPERTS = 128;
constant uint TOP_K = 8;
constant uint MAX_STATES = 6;
constant uint GATE_RANK = 64;
constant uint MESSAGES = 48;
constant uint MAX_BATCH = 128;
constant float EPS = 1e-6;

// Large inputs overflow the fast version of tanh.
inline float safe_tanh(float x) { return tanh(clamp(x, -20.0f, 20.0f)); }
inline float sigmoid(float x) { return 1.0f / (1.0f + exp(-x)); }
inline float softcap(float x, float cap) { return safe_tanh(x / cap) * cap; }

/// `row . x`, with the row split across a SIMD group.
template <typename T, typename X>
inline float simd_dot(device const T *row, X x, uint cols, uint lane) {
    float sum = 0;
    for (uint i = lane; i < cols / 4; i += LANES) {
        sum += dot(float4(((device const vec<T, 4> *)row)[i]), float4(x[i]));
    }
    return simd_sum(sum);
}

/// Sum over the whole threadgroup.
inline float group_sum(float x, uint sg, uint lane, threadgroup float *scratch) {
    float s = simd_sum(x);
    if (lane == 0) scratch[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    s = 0;
    for (uint i = 0; i < GROUPS; i++) s += scratch[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return s;
}

/// Rotate `x` in place, then write it out: signs, a Hadamard transform per block, then a mix of blocks.
inline void rotate_out(threadgroup float *x, device const float *signs, device const float *q, uint blocks, uint size,
                       device half *out, uint tid) {
    const uint total = blocks * size;
    for (uint i = tid; i < total; i += THREADS) x[i] *= signs[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint half_size = 1; half_size < size; half_size *= 2) {
        for (uint b = tid; b < total / 2; b += THREADS) {
            uint i = ((b & ~(half_size - 1)) << 1) | (b & (half_size - 1));
            float u = x[i], v = x[i + half_size];
            x[i] = u + v;
            x[i + half_size] = u - v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float scale = rsqrt(float(size));
    for (uint i = tid; i < total; i += THREADS) {
        float sum = 0;
        for (uint j = 0; j < blocks; j++) sum += q[i / size * blocks + j] * x[j * size + i % size];
        out[i] = half(sum * scale);
    }
}

/// Mix normalized states, weighted by their similarity to a query.
inline void attend_states(device const float *act, constant uint *states, uint count, device const float *query,
                          uint token, threadgroup float *out, threadgroup float2 (*scratch)[MAX_STATES], uint tid, uint sg, uint lane) {
    float2 sums[MAX_STATES];
    for (uint s = 0; s < count; s++) {
        float2 sum = 0;
        for (uint i = tid; i < HIDDEN; i += THREADS) {
            float x = act[states[s] + token * HIDDEN + i];
            sum += float2(x * x, x * query[i]);
        }
        sum = simd_sum(sum);
        if (lane == 0) scratch[sg][s] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float top = -INFINITY;
    for (uint s = 0; s < count; s++) {
        float2 sum = 0;
        for (uint g = 0; g < GROUPS; g++) sum += scratch[g][s];
        float scale = rsqrt(sum.x / HIDDEN + EPS);
        sums[s] = float2(scale, sum.y * scale / sqrt(float(HIDDEN)));
        top = max(top, sums[s].y);
    }
    float total = 0;
    for (uint s = 0; s < count; s++) total += exp(sums[s].y - top);
    for (uint i = tid; i < HIDDEN; i += THREADS) {
        float x = 0;
        for (uint s = 0; s < count; s++) x += exp(sums[s].y - top) / total * sums[s].x * act[states[s] + token * HIDDEN + i];
        out[i] = x;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

struct Mix {
    uint states[MAX_STATES];
    uint count;
    uint query;
    /// Stop before normalizing, and save what `project_gate` needs.
    uint gated;
    uint down, message_low, low, scale;
    uint norm;
    uint signs, q, blocks, size;
    uint out, rotated;
    uint tokens;
};

/// Build one input: mix states, normalize and rotate. A count of zero uses the first state as is.
kernel void mix_input(
    device float *act [[buffer(8)]], device half *rotated [[buffer(9)]],
    device const float *f [[buffer(10)]],
    constant Mix &p [[buffer(15)]],
    threadgroup float *x [[threadgroup(0)]],
    uint token [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float2 pairs[GROUPS][MAX_STATES];
    threadgroup float scratch[GROUPS];
    const uint shift = token * HIDDEN;
    if (p.count == 0) {
        for (uint i = tid; i < HIDDEN; i += THREADS) x[i] = act[p.states[0] + shift + i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    } else {
        attend_states(act, p.states, p.count, f + p.query, token, x, pairs, tid, sg, lane);
    }
    float xx = 0;
    for (uint i = tid; i < HIDDEN; i += THREADS) xx += x[i] * x[i];
    const float scale = rsqrt(group_sum(xx, sg, lane, scratch) / HIDDEN + EPS);
    if (p.gated) {
        if (tid == 0) act[p.scale + token] = scale;
        for (uint i = tid; i < HIDDEN; i += THREADS) act[p.out + shift + i] = x[i];
        return;
    }
    for (uint i = tid; i < HIDDEN; i += THREADS) {
        x[i] *= scale * f[p.norm + i];
        act[p.out + shift + i] = x[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (p.blocks == 0) return;
    rotate_out(x, f + p.signs, f + p.q, p.blocks, p.size, rotated + p.rotated + shift, tid);
}

template <uint W>
inline void project_gate_impl(
    device float *act, device const half *hf, constant Mix &p, uint2 grid, uint lane)
{
    const uint row = grid.x, base = grid.y * W;
    const uint used = min(p.tokens - base, W);
    device const half4 *w = (device const half4 *)(hf + p.down + row * 2 * HIDDEN);
    float sums[W];
    for (uint k = 0; k < W; k++) sums[k] = 0;
    for (uint i = lane; i < HIDDEN / 4; i += LANES) {
        const float4 wv = float4(w[i]);
        for (uint k = 0; k < W; k++) {
            if (k < used) sums[k] += dot(wv, ((device const float4 *)(act + p.out + (base + k) * HIDDEN))[i]);
        }
    }
    for (uint k = 0; k < used; k++) {
        const float v = simd_sum(sums[k]) * act[p.scale + base + k];
        if (lane == 0) act[p.low + (base + k) * GATE_RANK + row] = v + act[p.message_low + (base + k) * MESSAGES * GATE_RANK + row];
    }
}

/// The input's half of a message gate's first projection. One threadgroup per row, sharing weights across `WIDTH` tokens.
kernel void project_gate(
    device float *act [[buffer(8)]], device const half *hf [[buffer(11)]], constant Mix &p [[buffer(15)]],
    uint2 grid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]])
{
    if (WIDTH == 1u) project_gate_impl<1u>(act, hf, p, grid, lane);
    else project_gate_impl<8u>(act, hf, p, grid, lane);
}

struct PrepareMessages {
    uint states[2];
    uint query, down, messages, lows;
};

/// Mix the previous pass's states into the message for one input of one layer, along with its half
/// of the gate's first projection. One threadgroup per message.
kernel void prepare_messages(
    device float *act [[buffer(8)]], device const float *f [[buffer(10)]], device const half *hf [[buffer(11)]],
    constant PrepareMessages &p [[buffer(15)]],
    threadgroup float *x [[threadgroup(0)]],
    uint2 grid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float2 pairs[GROUPS][MAX_STATES];
    threadgroup float scratch[GROUPS];
    const uint n = grid.x, out = grid.y * MESSAGES + n;
    attend_states(act, p.states, 2, f + p.query + n * HIDDEN, grid.y, x, pairs, tid, sg, lane);
    float xx = 0;
    for (uint i = tid; i < HIDDEN; i += THREADS) {
        xx += x[i] * x[i];
        act[p.messages + out * HIDDEN + i] = x[i];
    }
    const float scale = rsqrt(group_sum(xx, sg, lane, scratch) / HIDDEN + EPS);
    device const half *down = hf + p.down + n * GATE_RANK * 2 * HIDDEN + HIDDEN;
    for (uint r = sg; r < GATE_RANK; r += GROUPS) {
        float v = simd_dot(down + r * 2 * HIDDEN, (threadgroup const float4 *)x, HIDDEN, lane) * scale;
        if (lane == 0) act[p.lows + out * GATE_RANK + r] = v;
    }
}

struct Blend {
    uint x, message, low, forget, gain, tokens;
};

template <uint W>
inline void blend_message_impl(
    device float *act, device const half *hf, constant Blend &p, uint2 grid)
{
    const uint i = grid.x, base = grid.y * W;
    const uint used = min(p.tokens - base, W);
    device const half4 *forget = (device const half4 *)(hf + p.forget + i * GATE_RANK);
    device const half4 *gain = (device const half4 *)(hf + p.gain + i * GATE_RANK);
    float a[W], b[W];
    for (uint k = 0; k < W; k++) a[k] = 0, b[k] = 0;
    for (uint j = 0; j < GATE_RANK / 4; j++) {
        const float4 fv = float4(forget[j]), gv = float4(gain[j]);
        for (uint k = 0; k < W; k++) {
            if (k < used) {
                const float4 zv = ((device const float4 *)(act + p.low + (base + k) * GATE_RANK))[j];
                a[k] += dot(fv, zv);
                b[k] += dot(gv, zv);
            }
        }
    }
    for (uint k = 0; k < used; k++) {
        const uint x = p.x + (base + k) * HIDDEN + i;
        act[x] = (1 - safe_tanh(a[k])) * act[x] + safe_tanh(b[k]) * act[p.message + (base + k) * MESSAGES * HIDDEN + i];
    }
}

/// Blend a message into an input, in place. One thread per element across `WIDTH` tokens (sharing forget/gain weights).
kernel void blend_message(
    device float *act [[buffer(8)]], device const half *hf [[buffer(11)]], constant Blend &p [[buffer(15)]],
    uint2 grid [[thread_position_in_grid]])
{
    if (WIDTH == 1u) blend_message_impl<1u>(act, hf, p, grid);
    else blend_message_impl<8u>(act, hf, p, grid);
}

struct DenseMul {
    uint matrix, x, cols, rows, out, tokens;
};

template <uint W>
inline void dense_mul_impl(
    device float *act, device const half *hf, constant DenseMul &p, uint2 grid, uint lane)
{
    const uint base = grid.y * W;
    const uint used = min(p.tokens - base, W);
    device const half4 *row = (device const half4 *)(hf + p.matrix + grid.x * p.cols);
    float sums[W];
    for (uint k = 0; k < W; k++) sums[k] = 0;
    for (uint i = lane; i < p.cols / 4; i += LANES) {
        const float4 wv = float4(row[i]);
        for (uint k = 0; k < W; k++) {
            if (k < used) sums[k] += dot(wv, ((device const float4 *)(act + p.x + (base + k) * p.cols))[i]);
        }
    }
    for (uint k = 0; k < used; k++) {
        const float v = simd_sum(sums[k]);
        if (lane == 0) act[p.out + (base + k) * p.rows + grid.x] = v;
    }
}

/// Multiply by a small f16 matrix, one row per threadgroup across `WIDTH` tokens.
kernel void dense_mul(
    device float *act [[buffer(8)]], device const half *hf [[buffer(11)]], constant DenseMul &p [[buffer(15)]],
    uint2 grid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]])
{
    if (WIDTH == 1u) dense_mul_impl<1u>(act, hf, p, grid, lane);
    else dense_mul_impl<8u>(act, hf, p, grid, lane);
}

template <uint W>
inline void dense_mul_f32_impl(
    device float *act, device const float *f, constant DenseMul &p, uint2 grid, uint lane)
{
    const uint base = grid.y * W;
    const uint used = min(p.tokens - base, W);
    device const float4 *row = (device const float4 *)(f + p.matrix + grid.x * p.cols);
    float sums[W];
    for (uint k = 0; k < W; k++) sums[k] = 0;
    for (uint i = lane; i < p.cols / 4; i += LANES) {
        const float4 wv = row[i];
        for (uint k = 0; k < W; k++) {
            if (k < used) sums[k] += dot(wv, ((device const float4 *)(act + p.x + (base + k) * p.cols))[i]);
        }
    }
    for (uint k = 0; k < used; k++) {
        const float v = simd_sum(sums[k]);
        if (lane == 0) act[p.out + (base + k) * p.rows + grid.x] = v;
    }
}

/// Multiply by a small f32 matrix, one row per threadgroup across `WIDTH` tokens.
kernel void dense_mul_f32(
    device float *act [[buffer(8)]], device const float *f [[buffer(10)]], constant DenseMul &p [[buffer(15)]],
    uint2 grid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]])
{
    if (WIDTH == 1u) dense_mul_f32_impl<1u>(act, f, p, grid, lane);
    else dense_mul_f32_impl<8u>(act, f, p, grid, lane);
}

/// `row` of a rank-`rank` (multiple of 4) correction times its inner vector.
inline float low_rank(device const half *a, device const float *z, uint row, uint rank) {
    float sum = 0;
    const uint groups = rank / 4;
    for (uint j = 0; j < groups; j++) {
        sum += dot(float4(((device const half4 *)(a + row * rank))[j]), ((device const float4 *)z)[j]);
    }
    return sum;
}

struct PrepareQ {
    uint q, rel;
    uint q_scale, rel_scale;
    uint rank, a, z;
    /// Queries are stretched after this many tokens.
    float log_scale_floor;
    uint position;
    uint q_out, rel_out;
};

/// Finish queries and position queries for one head per threadgroup.
kernel void prepare_q(
    device float *act [[buffer(8)]], device const float *f [[buffer(10)]], device const half *hf [[buffer(11)]],
    constant PrepareQ &p [[buffer(15)]],
    uint2 grid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]])
{
    const uint h = grid.x, token = grid.y;
    const float log_scale = 1 + 0.1f * log(max((p.position + token + 1) / p.log_scale_floor, 1.0f));
    const uint q_at = token * HEADS * HEAD_DIM, rel_at = token * HEADS * 16;
    float4 q;
    for (uint i = 0; i < 4; i++) {
        uint row = h * HEAD_DIM + lane * 4 + i;
        float v = act[p.q + q_at + row];
        if (p.rank) v += low_rank(hf + p.a, act + p.z + token * p.rank, row, p.rank);
        q[i] = v * f[p.q_scale + row];
    }
    float norm = sqrt(simd_sum(dot(q, q)));
    q *= min(1.0f, 22.627417f / (norm + 1e-6f)) * log_scale;
    ((device float4 *)(act + p.q_out + q_at + h * HEAD_DIM))[lane] = q;

    float4 rel = 0;
    if (lane < 4) {
        uint at = h * 16 + lane * 4;
        rel = *(device const float4 *)(act + p.rel + rel_at + at) * *(device const float4 *)(f + p.rel_scale + at);
    }
    norm = sqrt(simd_sum(dot(rel, rel)));
    rel *= min(1.0f, 8.0f / (norm + 1e-6f)) * log_scale;
    if (lane < 4) *(device float4 *)(act + p.rel_out + rel_at + h * 16 + lane * 4) = rel;
}

struct PrepareKv {
    uint raw, input;
    uint conv, project;
    uint dynamic, is_key;
    /// Inputs of the last three tokens before this batch, newest first, and where to save the
    /// last `saved` ones for the next one.
    uint history, next_history, saved;
    uint position, tokens;
    uint cache, capacity;
    /// Whether to store bytes, and where their scales go.
    uint small, scales;
    /// In full layers every piece of 128 positions has a place of its own: where the batch's first token goes,
    /// and where the token at `boundary` goes if the batch reaches into the next piece.
    uint placed, boundary, first_entry, next_entry;
};

/// Convolve keys or values with the last three tokens, normalize, and store them in the cache.
/// One threadgroup per token, and one SIMD group per head.
kernel void prepare_kv(
    device float *act [[buffer(8)]], device const float *f [[buffer(10)]], device const half *hf [[buffer(11)]],
    device half *cache [[buffer(12)]], constant PrepareKv &p [[buffer(15)]],
    uint token [[threadgroup_position_in_grid]],
    uint head [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    const uint at = head * HEAD_DIM + lane * 4;
    // Newest first. History starts as zeros.
    float4 past[4];
    for (uint t = 0; t < 4; t++) {
        uint from = t <= token ? p.raw + (token - t) * KV_DIM : p.history + (t - token - 1) * KV_DIM;
        past[t] = *(device const float4 *)(act + from + at);
    }
    if (token == 0) {
        for (uint t = 0; t < p.saved; t++) {
            uint from = t < p.tokens ? p.raw + (p.tokens - 1 - t) * KV_DIM : p.history + (t - p.tokens) * KV_DIM;
            *(device float4 *)(act + p.next_history + t * KV_DIM + at) = *(device const float4 *)(act + from + at);
        }
    }
    float4 x = past[0];
    if (p.dynamic) {
        for (uint t = 0; t < 4; t++) {
            float tap = simd_dot(hf + p.project + (head * 4 + t) * HIDDEN, (device const float4 *)(act + p.input + token * HIDDEN), HIDDEN, lane);
            x += past[t] * (*(device const float4 *)(f + p.conv + t * KV_DIM + at) + tap);
        }
        x /= 3;
    } else {
        for (uint i = 0; i < 4; i++) {
            float4 taps = *(device const float4 *)(f + p.conv + (at + i) * 4);
            x[i] += dot(taps, float4(past[3][i], past[2][i], past[1][i], past[0][i]));
        }
        x *= rsqrt(5.0f);
    }
    float square = simd_sum(dot(x, x));
    x *= p.is_key ? min(1.0f, 22.627417f / (sqrt(square) + 1e-6f)) : rsqrt(square / HEAD_DIM + EPS);
    // Sliding layers use their cache as a ring.
    const uint here = p.position + token;
    const uint entry = !p.placed ? here % p.capacity : here < p.boundary ? p.first_entry + token : p.next_entry + here - p.boundary;
    if (p.small) {
        // Whole multiples of a scale that makes the head's largest value 127.
        const float4 size = abs(x);
        const half scale = half(simd_max(max(max(size.x, size.y), max(size.z, size.w))) / 127);
        const float4 steps = scale > 0 ? clamp(rint(x / float(scale)), -127.0f, 127.0f) : float4(0);
        *(device char4 *)((device char *)(cache + p.cache) + entry * KV_DIM + at) = char4(steps);
        if (lane == 0) cache[p.scales + entry * KV_HEADS + head] = scale;
    } else {
        *(device half4 *)(cache + p.cache + entry * KV_DIM + at) = half4(x);
    }
}

struct Attend {
    uint q, rel, sinks, gate, profiles;
    /// Keys, then values, each `capacity` entries used as a ring.
    uint cache, capacity;
    /// The first token's position, and how many tokens each can see.
    uint position, window;
    /// Every `splits`th earlier token goes to the same SIMD group.
    uint splits;
    /// Best score and total weight, then weighted values, by token, head and split.
    uint scores, sums;
    uint out;
    /// The first token of the batch to handle.
    uint first;
    /// For full layers: how far apart the splits' lists of pieces are.
    uint lists;
};

constant uint SHARED = 3; // Query heads for each key and value head.

/// One split of the attention over earlier tokens, for one key and value head. The cache is read
/// once for all the query heads that share it, and for `WIDTH` tokens.
kernel void attend(
    device float *act [[buffer(8)]], device const float *f [[buffer(10)]],
    device const half *cache [[buffer(12)]], constant Attend &p [[buffer(15)]],
    uint2 grid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]])
{
    const uint kv_head = grid.x / p.splits, split = grid.x % p.splits, first = p.first + grid.y * WIDTH;
    device const float4 *q[MAX_WIDTH], *rel[MAX_WIDTH];
    // Running softmax: everything is relative to the best score so far.
    float3 tops[MAX_WIDTH], totals[MAX_WIDTH];
    float4 sums[MAX_WIDTH][SHARED];
    for (uint n = 0; n < WIDTH; n++) {
        const uint head = (first + n) * HEADS + kv_head * SHARED;
        q[n] = (device const float4 *)(act + p.q + head * HEAD_DIM) + lane;
        rel[n] = (device const float4 *)(act + p.rel + head * 16) + lane;
        tops[n] = -1e30;
        totals[n] = 0;
        for (uint h = 0; h < SHARED; h++) sums[n][h] = 0;
    }
    device const half *keys = cache + p.cache + kv_head * HEAD_DIM;
    device const half *values = keys + p.capacity * KV_DIM;
    device const char *small_keys = (device const char *)(cache + p.cache) + kv_head * HEAD_DIM;
    device const char *small_values = small_keys + p.capacity * KV_DIM;
    device const half *key_scales = cache + p.cache + p.capacity * KV_DIM + kv_head;
    device const half *value_scales = key_scales + p.capacity * KV_HEADS;
    // Splitting by position gives the same sums, in the same order, for any batch.
    const int newest = p.position + first + WIDTH - 1;
    const int oldest = max(0, int(p.position + first + 1) - int(p.window));
    const int start = newest - (newest + p.splits - split) % p.splits;
    uint entry = uint(max(start, 0)) % p.capacity;
    for (int at = start; at >= oldest; at -= p.splits) {
        float4 key, value;
        float k_scale = 1.0f, v_scale = 1.0f;
        if (BITS == 8) {
            key = float4(((device const char4 *)(small_keys + entry * KV_DIM))[lane]);
            value = float4(((device const char4 *)(small_values + entry * KV_DIM))[lane]);
            k_scale = float(key_scales[entry * KV_HEADS]);
            v_scale = float(value_scales[entry * KV_HEADS]);
        } else {
            key = float4(((device const half4 *)(keys + entry * KV_DIM))[lane]);
            value = float4(((device const half4 *)(values + entry * KV_DIM))[lane]);
        }
        entry = entry >= p.splits ? entry - p.splits : entry + p.capacity - p.splits;
        for (uint n = 0; n < WIDTH; n++) {
            const int distance = int(p.position + first + n) - at;
            float3 part;
            for (uint h = 0; h < SHARED; h++) part[h] = dot(q[n][h * LANES], key);
            part *= rsqrt(float(HEAD_DIM));
            if (BITS == 8) part *= k_scale;
            if (lane < 4 && distance >= 0 && distance < int(EXTENT)) {
                const float4 profile = ((device const float4 *)(f + p.profiles + distance * 16))[lane];
                for (uint h = 0; h < SHARED; h++) part[h] += dot(rel[n][h * 4], profile);
            }
            float3 score = simd_sum(part);
            // Tokens don't see later ones, or past their window. This leaves everything unchanged.
            if (distance < 0 || uint(distance) >= p.window) score = -INFINITY;
            const float3 best = max(tops[n], score);
            const float3 keep = exp(tops[n] - best), weight = exp(score - best);
            tops[n] = best;
            totals[n] = totals[n] * keep + weight;
            const float3 v_weight = BITS == 8 ? weight * v_scale : weight;
            for (uint h = 0; h < SHARED; h++) sums[n][h] = sums[n][h] * keep[h] + v_weight[h] * value;
        }
    }
    for (uint n = 0; n < WIDTH; n++) {
        for (uint h = 0; h < SHARED; h++) {
            const uint at = ((first + n) * HEADS + kv_head * SHARED + h) * p.splits + split;
            if (lane == 0) *(device float2 *)(act + p.scores + at * 2) = float2(tops[n][h], totals[n][h]);
            ((device float4 *)(act + p.sums + at * HEAD_DIM))[lane] = sums[n][h];
        }
    }
}

constant uint CHUNK_KEYS = 128;
constant uint CHUNK_WIDTH = 8; // Most tokens at once.
constant uint ROWS = SHARED * (WIDTH < CHUNK_WIDTH ? WIDTH : CHUNK_WIDTH);
constant uint ROW_BLOCKS = (ROWS + 7) / 8;
constant uint MAX_ROWS = SHARED * CHUNK_WIDTH;

/// Like `attend`, with matrix products, for layers that see everything. Earlier tokens are handled
/// in chunks by absolute position, and every `splits`th chunk goes to the same threadgroup. Rows are
/// the query heads of each token. Unused ones stay zero.
///
/// With 8 `BITS`, keys and values are bytes. Each has one scale, so it's applied to the scores and
/// weights instead of to every byte.
kernel void attend_chunks(
    device const uint *pieces [[buffer(6)]],
    device float *act [[buffer(8)]], device const float *f [[buffer(10)]],
    device const half *cache [[buffer(12)]], constant Attend &p [[buffer(15)]],
    uint2 grid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float q[MAX_ROWS * HEAD_DIM];
    threadgroup float scores[MAX_ROWS * CHUNK_KEYS];
    // Diagonal matrices that scale each row's sums when its best score changes.
    threadgroup float keeps[MAX_ROWS * 8];
    // Sixteen by sixteen bytes for each SIMD group, unpacked for the matrix instructions.
    threadgroup half unpacked[GROUPS * 256];
    const uint kv_head = grid.x / p.splits, split = grid.x % p.splits, first = p.first + grid.y * WIDTH;
    for (uint i = tid; i < ROW_BLOCKS * 8 * HEAD_DIM; i += THREADS) {
        const uint row = i / HEAD_DIM, head = (first + row / SHARED) * HEADS + kv_head * SHARED + row % SHARED;
        q[i] = row < ROWS ? act[p.q + head * HEAD_DIM + i % HEAD_DIM] : 0;
    }
    for (uint i = tid; i < ROW_BLOCKS * 8 * CHUNK_KEYS; i += THREADS) scores[i] = 0;
    for (uint i = tid; i < ROW_BLOCKS * 64; i += THREADS) keeps[i] = 0;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Each SIMD group handles two blocks of eight keys, three rows, or two blocks of eight dimensions.
    const uint key_block = sg * 2, first_row = sg * SHARED, dim_block = sg * 2;
    float tops[SHARED], totals[SHARED];
    for (uint r = 0; r < SHARED; r++) tops[r] = -1e30, totals[r] = 0;
    simdgroup_float8x8 sums[MAX_ROWS / 8][2];
    for (uint b = 0; b < ROW_BLOCKS; b++) sums[b][0] = sums[b][1] = simdgroup_float8x8(0);

    const uint newest = p.position + first + WIDTH - 1;
    device const half *keys = cache + p.cache + kv_head * HEAD_DIM;
    device const half *values = keys + p.capacity * KV_DIM;
    device const char *small_keys = (device const char *)(cache + p.cache) + kv_head * HEAD_DIM;
    device const char *small_values = small_keys + p.capacity * KV_DIM;
    // After the bytes, which take as much room as one half-precision part.
    device const half *key_scales = cache + p.cache + p.capacity * KV_DIM + kv_head;
    device const half *value_scales = key_scales + p.capacity * KV_HEADS;
    threadgroup half *mine = unpacked + sg * 256;
    // The pieces of the text that this split reads, in rising order: where each starts, where its keys and values
    // are, and the position from which it has been dropped. Until something is dropped, a piece is where it starts.
    device const uint *list = pieces + split * p.lists;
    for (uint piece = 0; piece < list[0]; piece++) {
        const uint start = list[1 + piece * 3], at = list[2 + piece * 3], dropped = list[3 + piece * 3];
        if (start > newest) break;
        if (dropped <= p.position + first) continue;
        simdgroup_float8x8 part[MAX_ROWS / 8][2];
        for (uint b = 0; b < ROW_BLOCKS; b++) part[b][0] = part[b][1] = simdgroup_float8x8(0);
        for (uint d = 0; d < HEAD_DIM / 8; d++) {
            simdgroup_half8x8 k[2];
            if (BITS == 8) {
                // Sixteen keys, sixteen dimensions at a time.
                if (d % 2 == 0) {
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                    const uint key = at + key_block * 8 + lane / 2;
                    device const char4 *from = (device const char4 *)(small_keys + key * KV_DIM + d * 8) + lane % 2 * 2;
                    threadgroup half4 *to = (threadgroup half4 *)mine + lane * 2;
                    to[0] = half4(from[0]);
                    to[1] = half4(from[1]);
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                }
                for (uint j = 0; j < 2; j++) simdgroup_load(k[j], mine + j * 128 + d % 2 * 8, 16, ulong2(0), true);
            } else {
                for (uint j = 0; j < 2; j++)
                    simdgroup_load(k[j], keys + (at + (key_block + j) * 8) * KV_DIM + d * 8, KV_DIM, ulong2(0), true);
            }
            for (uint b = 0; b < ROW_BLOCKS; b++) {
                simdgroup_float8x8 rows;
                simdgroup_load(rows, q + b * 8 * HEAD_DIM + d * 8, HEAD_DIM);
                for (uint j = 0; j < 2; j++) simdgroup_multiply_accumulate(part[b][j], rows, k[j], part[b][j]);
            }
        }
        for (uint b = 0; b < ROW_BLOCKS; b++)
            for (uint j = 0; j < 2; j++)
                simdgroup_store(part[b][j], scores + b * 8 * CHUNK_KEYS + (key_block + j) * 8, CHUNK_KEYS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint r = 0; r < SHARED; r++) {
            const uint row = first_row + r;
            if (row >= ROWS) break;
            const uint n = row / SHARED, head = (first + n) * HEADS + kv_head * SHARED + row % SHARED;
            threadgroup float4 &out = ((threadgroup float4 *)(scores + row * CHUNK_KEYS))[lane];
            // Negative for later tokens, which this one can't see.
            const int4 distance = int(p.position + first + n) - int(start + lane * 4) - int4(0, 1, 2, 3);
            float4 score = out * rsqrt(float(HEAD_DIM));
            if (BITS == 8)
                for (uint i = 0; i < 4; i++) score[i] *= float(key_scales[(at + lane * 4 + i) * KV_HEADS]);
            device const float4 *rel = (device const float4 *)(act + p.rel + head * 16);
            for (uint i = 0; i < 4; i++) {
                if (distance[i] < 0 || distance[i] >= int(EXTENT)) continue;
                device const float4 *profile = (device const float4 *)(f + p.profiles + distance[i] * 16);
                float sum = 0;
                for (uint j = 0; j < 4; j++) sum += dot(rel[j], profile[j]);
                score[i] += sum;
            }
            score = select(score, float4(-INFINITY), distance < 0);
            // Nor what was dropped before them. This too leaves everything unchanged.
            if (p.position + first + n >= dropped) score = float4(-INFINITY);
            const float best = max(tops[r], simd_max(max(max(score.x, score.y), max(score.z, score.w))));
            const float keep = exp(tops[r] - best);
            const float4 weight = exp(score - best);
            tops[r] = best;
            totals[r] = totals[r] * keep + simd_sum(weight.x + weight.y + weight.z + weight.w);
            out = weight;
            if (BITS == 8)
                for (uint i = 0; i < 4; i++) out[i] *= float(value_scales[(at + lane * 4 + i) * KV_HEADS]);
            if (lane == 0) keeps[row * 8 + row % 8] = keep;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint b = 0; b < ROW_BLOCKS; b++) {
            simdgroup_float8x8 keep;
            simdgroup_load(keep, keeps + b * 64, 8);
            for (uint j = 0; j < 2; j++) sums[b][j] = keep * sums[b][j];
        }
        for (uint i = 0; i < CHUNK_KEYS / 8; i++) {
            simdgroup_half8x8 v[2];
            if (BITS == 8) {
                // Sixteen values, sixteen dimensions at a time.
                if (i % 2 == 0) {
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                    const uint value = at + i * 8 + lane / 2;
                    device const char4 *from = (device const char4 *)(small_values + value * KV_DIM + dim_block * 8) + lane % 2 * 2;
                    threadgroup half4 *to = (threadgroup half4 *)mine + lane * 2;
                    to[0] = half4(from[0]);
                    to[1] = half4(from[1]);
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                }
                for (uint j = 0; j < 2; j++) simdgroup_load(v[j], mine + i % 2 * 128 + j * 8, 16);
            } else {
                for (uint j = 0; j < 2; j++)
                    simdgroup_load(v[j], values + (at + i * 8) * KV_DIM + (dim_block + j) * 8, KV_DIM);
            }
            for (uint b = 0; b < ROW_BLOCKS; b++) {
                simdgroup_float8x8 weight;
                simdgroup_load(weight, scores + b * 8 * CHUNK_KEYS + i * 8, CHUNK_KEYS);
                for (uint j = 0; j < 2; j++) simdgroup_multiply_accumulate(sums[b][j], weight, v[j], sums[b][j]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint b = 0; b < ROW_BLOCKS; b++)
        for (uint j = 0; j < 2; j++)
            simdgroup_store(sums[b][j], q + b * 8 * HEAD_DIM + (dim_block + j) * 8, HEAD_DIM);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < ROWS * HEAD_DIM; i += THREADS) {
        const uint row = i / HEAD_DIM, head = (first + row / SHARED) * HEADS + kv_head * SHARED + row % SHARED;
        act[p.sums + (head * p.splits + split) * HEAD_DIM + i % HEAD_DIM] = q[i];
    }
    for (uint r = 0; r < SHARED; r++) {
        const uint row = first_row + r;
        const uint head = (first + row / SHARED) * HEADS + kv_head * SHARED + row % SHARED;
        if (lane == 0 && row < ROWS) *(device float2 *)(act + p.scores + (head * p.splits + split) * 2) = float2(tops[r], totals[r]);
    }
}

/// Combine the splits, for one head of one token per threadgroup.
kernel void finish_attend(
    device float *act [[buffer(8)]], constant Attend &p [[buffer(15)]],
    uint2 grid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]])
{
    const uint head = grid.y * HEADS + grid.x, at = head * HEAD_DIM + lane * 4;
    device const float2 *scores = (device const float2 *)(act + p.scores) + head * p.splits;
    device const float4 *sums = (device const float4 *)(act + p.sums + head * p.splits * HEAD_DIM) + lane;
    // The sink takes attention weight but contributes nothing.
    const float sink = act[p.sinks + head];
    float best = sink;
    for (uint s = 0; s < p.splits; s++) best = max(best, scores[s].x);
    float total = exp(sink - best);
    float4 sum = 0;
    for (uint s = 0; s < p.splits; s++) {
        const float scale = exp(scores[s].x - best);
        total += scores[s].y * scale;
        sum += sums[s * LANES] * scale;
    }
    const float4 gate = *(device const float4 *)(act + p.gate + at);
    *(device float4 *)(act + p.out + at) = sum / total / (1 + exp(-gate));
}

struct Rotate {
    uint input, signs, q, blocks, size, rotated;
};

kernel void rotate_input(
    device const float *act [[buffer(8)]], device half *rotated [[buffer(9)]], device const float *f [[buffer(10)]],
    constant Rotate &p [[buffer(15)]], threadgroup float *x [[threadgroup(0)]],
    uint token [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]])
{
    const uint shift = token * p.blocks * p.size;
    for (uint i = tid; i < p.blocks * p.size; i += THREADS) x[i] = act[p.input + shift + i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (p.blocks == 0) return;
    rotate_out(x, f + p.signs, f + p.q, p.blocks, p.size, rotated + p.rotated + shift, tid);
}

/// Causal convolution of one channel over a batch's tokens, in order.
struct Convolution {
    /// Inputs of the last three tokens, newest first.
    float3 past;

    Convolution(device const float *history, uint c) : past(history[c], history[HIDDEN + c], history[2 * HIDDEN + c]) {}

    float next(float4 taps, float x) {
        float sum = x * taps.w + x + dot(past, taps.zyx);
        past = float3(x, past.xy);
        return sum * rsqrt(5.0f);
    }

    /// Save an input for the next batch, if it's one of the last ones.
    static void save(device float *history, uint c, uint saved, uint tokens, uint token, float x) {
        const uint row = tokens - 1 - token;
        if (row < saved) history[row * HIDDEN + c] = x;
    }

    /// Save those from before this batch that are still needed. Call this before `next`.
    void save_past(device float *history, uint c, uint saved, uint tokens) const {
        for (uint row = tokens; row < saved; row++) history[row * HIDDEN + c] = past[row - tokens];
    }
};

struct FinishAttention {
    uint raw;
    uint rank, a, z;
    uint conv, history, next_history, saved, tokens;
    uint add_hidden, hidden, out;
};

/// One thread per channel.
kernel void finish_attention(
    device float *act [[buffer(8)]], device const float *f [[buffer(10)]], device const half *hf [[buffer(11)]],
    constant FinishAttention &p [[buffer(15)]], uint i [[thread_position_in_grid]])
{
    Convolution conv(act + p.history, i);
    conv.save_past(act + p.next_history, i, p.saved, p.tokens);
    const float4 taps = ((device const float4 *)(f + p.conv))[i];
    for (uint token = 0; token < p.tokens; token++) {
        const uint at = token * HIDDEN + i;
        float x = act[p.raw + at];
        if (p.rank) x += low_rank(hf + p.a, act + p.z + token * p.rank, i, p.rank);
        conv.save(act + p.next_history, i, p.saved, p.tokens, token, x);
        x = conv.next(taps, x);
        act[p.out + at] = p.add_hidden ? act[p.hidden + at] + x : x;
    }
}

constant uint RATES = 5;
/// Kernel widths, by index: 8, 4, 2 and 1.
constant uint WIDTHS = 5;
constant uint WIDTH_INDEX = WIDTH == 16 ? 0 : WIDTH == 8 ? 1 : WIDTH == 4 ? 2 : WIDTH == 2 ? 3 : 4;

/// Which experts a batch uses. A pick is one of a token's eight experts, numbered token * 8 + rank.
struct Route {
    /// Threadgroup counts for indirect dispatches, by part (gate/up, down), rate and width.
    uint groups[2][RATES][WIDTHS][3];
    /// Up to `width` picks of one expert, as (picks - 1) << 20 | first position in `users` << 8 | expert.
    uint tasks[2][RATES][WIDTHS][EXPERTS];
    /// Picks, sorted by expert.
    uint users[MAX_BATCH * TOP_K];
    /// By pick.
    uint experts[MAX_BATCH * TOP_K];
    float weights[MAX_BATCH * TOP_K];
};

struct Router {
    uint logits, bias, table, tokens;
};

/// Pick a token's experts. One threadgroup per token.
kernel void route(
    device const float *act [[buffer(8)]], device const float *f [[buffer(10)]],
    device Route &out [[buffer(13)]], constant Router &p [[buffer(15)]],
    uint token [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]])
{
    threadgroup float scores[EXPERTS], ranked[EXPERTS];
    threadgroup uint order[TOP_K];
    if (tid < EXPERTS) {
        scores[tid] = sigmoid(act[p.logits + token * EXPERTS + tid]);
        ranked[tid] = scores[tid] + f[p.bias + tid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < EXPERTS) {
        uint rank = 0;
        for (uint e = 0; e < EXPERTS; e++) {
            rank += ranked[e] > ranked[tid] || (ranked[e] == ranked[tid] && e < tid);
        }
        if (rank < TOP_K) order[rank] = tid;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid > 0) return;
    float sum = 1e-20;
    for (uint i = 0; i < TOP_K; i++) sum += scores[order[i]];
    for (uint i = 0; i < TOP_K; i++) {
        out.experts[token * TOP_K + i] = order[i];
        out.weights[token * TOP_K + i] = scores[order[i]] / sum * 8;
    }
}

/// How many unused inputs cost less than decoding an expert once more.
constant uint SPARE_INPUTS = 6;

/// Collect the picks of each expert, and split them into tasks. A single threadgroup.
kernel void group_picks(
    device Route &out [[buffer(13)]], device const uint4 *table [[buffer(14)]], constant Router &p [[buffer(15)]],
    uint expert [[thread_index_in_threadgroup]])
{
    threadgroup uint counts[EXPERTS];
    threadgroup atomic_uint tasks[2 * RATES * WIDTHS];
    const uint picks = p.tokens * TOP_K;
    if (expert < 2 * RATES * WIDTHS) atomic_store_explicit(&tasks[expert], 0, memory_order_relaxed);
    if (expert < EXPERTS) {
        uint count = 0;
        for (uint i = 0; i < picks; i++) count += out.experts[i] == expert;
        counts[expert] = count;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (expert < EXPERTS && counts[expert] > 0) {
        uint first = 0;
        for (uint e = 0; e < expert; e++) first += counts[e];
        for (uint i = 0, at = first; i < picks; i++) {
            if (out.experts[i] == expert) out.users[at++] = i;
        }
        uint left = counts[expert];
        const uint2 rates = table[p.table + expert].xy - 4;
        while (left > 0) {
            uint width = MAX_WIDTH;
            if (left < MAX_WIDTH) {
                // Decoding costs about as much as six more inputs. So one kernel with unused inputs can be
                // cheaper than several that fit exactly.
                uint up = 1;
                while (up < left) up *= 2;
                const uint unused = up - left;
                width = unused < SPARE_INPUTS * (popcount(left) - 1) || unused == 0 ? up : up / 2;
            }
            const uint used = min(left, width), w = 4 - ctz(width);
            for (uint part = 0; part < 2; part++) {
                const uint kind = (part * RATES + rates[part]) * WIDTHS + w;
                const uint slot = atomic_fetch_add_explicit(&tasks[kind], 1, memory_order_relaxed);
                out.tasks[part][rates[part]][w][slot] = (used - 1) << 20 | first << 8 | expert;
            }
            left -= used;
            first += used;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (expert < 2 * RATES * WIDTHS) {
        device uint *groups = &out.groups[0][0][0][0] + expert * 3;
        groups[0] = atomic_load_explicit(&tasks[expert], memory_order_relaxed) * (HIDDEN / LANES);
        groups[1] = 1;
        groups[2] = 1;
    }
}

struct ExpertMul {
    uint part, chunks, table, scales;
    /// Gate/up inputs are per token, and down inputs per pick.
    uint x, x_stride;
    uint out;
};

/// Every task with this rate and width, 32 rows per threadgroup.
kernel void expert_mul(
    device const uchar *payload [[buffer(0)]], constant uint *lut [[buffer(4)]],
    device float *act [[buffer(8)]], device const half *rotated [[buffer(9)]], device const float *f [[buffer(10)]],
    device const Route &route [[buffer(13)]], device const uint4 *table [[buffer(14)]],
    constant ExpertMul &p [[buffer(15)]],
    uint group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]])
{
    const uint blocks = HIDDEN / LANES;
    const uint task = route.tasks[p.part][RATE - 4][WIDTH_INDEX][group / blocks];
    const uint expert = task & 255, first = task >> 8 & 0xFFF, used = (task >> 20) + 1;
    const uint block = group % blocks, row = block * LANES + lane;
    uint picks[MAX_WIDTH], starts[MAX_WIDTH];
    float sums[MAX_WIDTH];
    for (uint n = 0; n < WIDTH; n++) {
        // Unused inputs repeat the last pick, and aren't written.
        picks[n] = route.users[first + min(n, used - 1)];
        starts[n] = (p.part == 0 ? picks[n] / TOP_K : picks[n]) * p.x_stride / 4;
    }
    device const uchar *at = payload + table[p.table + expert][2 + p.part] + block * p.chunks * (CHUNK * RATE);
    trellis_row(at, (device const half4 *)(rotated + p.x), starts, lut, p.chunks, lane, sums);
    const float scale = f[p.scales + expert * HIDDEN + row];
    for (uint n = 0; n < used; n++) act[p.out + picks[n] * HIDDEN + row] = sums[n] * scale;
}

/// Combine each expert's gate and up halves, and rotate the result. One threadgroup per pick.
kernel void activate_experts(
    device const float *act [[buffer(8)]], device half *rotated [[buffer(9)]], device const float *f [[buffer(10)]],
    constant Rotate &p [[buffer(15)]], threadgroup float *x [[threadgroup(0)]],
    uint pick [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]])
{
    for (uint i = tid; i < INNER; i += THREADS) {
        const float gate = act[p.input + pick * HIDDEN + i], up = act[p.input + pick * HIDDEN + INNER + i];
        x[i] = softcap(gate, 4) * sigmoid(gate) * softcap(up, 25);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    rotate_out(x, f + p.signs, f + p.q, p.blocks, p.size, rotated + p.rotated + pick * INNER, tid);
}

struct FinishMlp {
    uint parts, conv, history, next_history, saved, tokens, residual, out;
};

/// One thread per channel.
kernel void finish_mlp(
    device float *act [[buffer(8)]], device const float *f [[buffer(10)]],
    device const Route &route [[buffer(13)]], constant FinishMlp &p [[buffer(15)]],
    uint i [[thread_position_in_grid]])
{
    Convolution conv(act + p.history, i);
    conv.save_past(act + p.next_history, i, p.saved, p.tokens);
    const float4 taps = ((device const float4 *)(f + p.conv))[i];
    for (uint token = 0; token < p.tokens; token++) {
        float x = 0;
        for (uint pick = token * TOP_K; pick < (token + 1) * TOP_K; pick++) {
            x += route.weights[pick] * act[p.parts + pick * HIDDEN + i];
        }
        conv.save(act + p.next_history, i, p.saved, p.tokens, token, x);
        act[p.out + token * HIDDEN + i] = act[p.residual + token * HIDDEN + i] + conv.next(taps, x);
    }
}

struct FinishLogits {
    /// Scores of the output layer's three tiers and then of special/dense tokens, for each token of the batch.
    uint rows[4];
    /// The first row of each, and the end. Rows at or beyond `starts[4]` score zero.
    uint starts[5];
    uint tokens;
    uint out;
};

/// Sort scores by token, and cap them. Grid is `(ceil(tokens / THREADS), outputs)`, 256 threads.
kernel void finish_logits(
    device const uint *row_of_token [[buffer(6)]],
    device float *act [[buffer(8)]],
    constant FinishLogits &p [[buffer(15)]],
    uint2 grid [[thread_position_in_grid]])
{
    const uint token = grid.x, batch = grid.y;
    if (token >= p.tokens) return;
    const uint row = row_of_token[token];
    float v = 0.0f;
    if (row < p.starts[4]) {
        uint tier = 0;
        while (row >= p.starts[tier + 1]) tier++;
        const uint count = p.starts[tier + 1] - p.starts[tier];
        v = act[p.rows[tier] + ulong(batch) * count + (row - p.starts[tier])];
    }
    act[p.out + ulong(batch) * p.tokens + token] = softcap(v, 30.0f);
}

constant uint NEAREST = 4096;

struct Shortlist {
    uint logits;
    /// For each token of the batch: how many passed, an unused word, then up to `NEAREST` pairs of token and score.
    uint out;
    uint tokens;
    /// How far below the best a score may be.
    float margin;
};

/// List tokens scoring within `margin` of the best, in ascending token order. One threadgroup per output token.
/// Each SIMD-group owns a contiguous slice of the vocabulary and walks it 32-wide coalesced (zero barriers in emit).
kernel void shortlist(
    device float *act [[buffer(8)]],
    constant Shortlist &p [[buffer(15)]],
    uint batch [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float group_tops[GROUPS];
    threadgroup uint group_counts[GROUPS];
    const uint slice = ((p.tokens + GROUPS - 1u) / GROUPS + LANES - 1u) & ~(LANES - 1u);
    const uint sg_start = min(sg * slice, p.tokens);
    const uint sg_end = min(sg_start + slice, p.tokens);
    device const float *logits = act + p.logits + ulong(batch) * p.tokens;
    device uint *out = (device uint *)(act + p.out + ulong(batch) * (2u + 2u * NEAREST));

    float top = -INFINITY;
    for (uint i = sg_start + lane; i < sg_end; i += LANES) top = max(top, logits[i]);
    const float sg_top = simd_max(top);
    if (lane == 0u) group_tops[sg] = sg_top;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    top = group_tops[0];
    for (uint g = 1u; g < GROUPS; g++) top = max(top, group_tops[g]);
    const float least = top - p.margin;

    uint sg_count = 0u;
    for (uint i = sg_start + lane; i < sg_end; i += LANES) sg_count += uint(logits[i] >= least);
    sg_count = simd_sum(sg_count);
    if (lane == 0u) group_counts[sg] = sg_count;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint group_off = 0u, total = 0u;
    for (uint g = 0u; g < GROUPS; g++) {
        if (g == sg) group_off = total;
        total += group_counts[g];
    }
    if (tid == 0u) out[0] = total;
    if (sg_count == 0u || total > NEAREST) return;

    uint at = group_off;
    for (uint base = sg_start; base < sg_end; base += LANES) {
        const uint i = base + lane;
        const float score = (i < sg_end) ? logits[i] : -INFINITY;
        const uint ok = uint(score >= least);
        const uint off = simd_prefix_exclusive_sum(ok);
        const uint cnt = simd_sum(ok);
        if (ok) {
            out[2u + (at + off) * 2u] = i;
            out[3u + (at + off) * 2u] = as_type<uint>(score);
        }
        at += cnt;
    }
}

// The draft model, which guesses what comes next. See docs/NOTES.md. Neutrino-2 checks its guesses, so unlike
// everything above, these results may depend on how tokens are batched.

struct DraftFuse {
    /// Neutrino-2's states, and their norms.
    uint taps[4], tap_norms[4];
    /// Weights of each tap in each mix, and norms of the mixes.
    uint weights, norms[4];
    /// Where the first three mixes go, for the draft model's layers, and the last, for its input.
    uint layers[3], input;
};

/// Mix Neutrino-2's states for one token per threadgroup.
kernel void draft_fuse(
    device float *act [[buffer(8)]], device half *rotated [[buffer(9)]], device const float *f [[buffer(10)]],
    constant DraftFuse &p [[buffer(15)]],
    uint token [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float scratch[GROUPS];
    const uint shift = token * HIDDEN;
    float mixes[4][HIDDEN / THREADS] = {};
    for (uint t = 0; t < 4; t++) {
        float xx = 0;
        for (uint i = tid; i < HIDDEN; i += THREADS) xx += act[p.taps[t] + shift + i] * act[p.taps[t] + shift + i];
        const float scale = rsqrt(group_sum(xx, sg, lane, scratch) / HIDDEN + EPS);
        for (uint n = 0; n < HIDDEN / THREADS; n++) {
            const uint i = tid + n * THREADS;
            const float x = act[p.taps[t] + shift + i] * scale * f[p.tap_norms[t] + i];
            for (uint k = 0; k < 4; k++) mixes[k][n] += x * f[p.weights + (k * 4 + t) * HIDDEN + i];
        }
    }
    for (uint k = 0; k < 4; k++) {
        float xx = 0;
        for (uint n = 0; n < HIDDEN / THREADS; n++) xx += mixes[k][n] * mixes[k][n];
        const float scale = rsqrt(group_sum(xx, sg, lane, scratch) / HIDDEN + EPS);
        for (uint n = 0; n < HIDDEN / THREADS; n++) {
            const uint i = tid + n * THREADS;
            const float x = mixes[k][n] * scale * f[p.norms[k] + i];
            if (k < 3) rotated[p.layers[k] + shift + i] = half(x);
            else act[p.input + shift + i] = x;
        }
    }
}

struct DraftNorm {
    uint x, add, adds, norm, out, rotated;
};

/// Add a layer's output to the state `x`, then write a normalized copy.
kernel void draft_norm(
    device float *act [[buffer(8)]], device half *rotated [[buffer(9)]], device const float *f [[buffer(10)]],
    constant DraftNorm &p [[buffer(15)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float scratch[GROUPS];
    float xx = 0;
    for (uint i = tid; i < HIDDEN; i += THREADS) {
        if (p.adds) act[p.x + i] += act[p.add + i];
        xx += act[p.x + i] * act[p.x + i];
    }
    const float scale = rsqrt(group_sum(xx, sg, lane, scratch) / HIDDEN + EPS);
    for (uint i = tid; i < HIDDEN; i += THREADS) {
        const float x = act[p.x + i] * scale * f[p.norm + i];
        act[p.out + i] = x;
        rotated[p.rotated + i] = half(x);
    }
}

struct DraftHeads {
    uint x, values, norm, frequencies, position;
    uint heads, out, cache, capacity;
};

/// Normalize a query or key, and turn it by its position. One threadgroup per head and token.
inline float4 draft_turned(device const float *act, device const float *f, constant DraftHeads &p, uint2 grid, uint lane) {
    float4 x = *(device const float4 *)(act + p.x + (grid.y * p.heads + grid.x) * HEAD_DIM + lane * 4);
    x *= rsqrt(simd_sum(dot(x, x)) / HEAD_DIM + EPS) * *(device const float4 *)(f + p.norm + lane * 4);
    const float4 other = simd_shuffle(x, lane ^ 16);
    const float4 angle = (p.position + grid.y) * *(device const float4 *)(f + p.frequencies + (lane & 15) * 4);
    return x * cos(angle) + (lane < 16 ? -other : other) * sin(angle);
}

kernel void draft_query(
    device float *act [[buffer(8)]], device const float *f [[buffer(10)]], constant DraftHeads &p [[buffer(15)]],
    uint2 grid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]])
{
    *(device float4 *)(act + p.out + (grid.y * p.heads + grid.x) * HEAD_DIM + lane * 4) = draft_turned(act, f, p, grid, lane);
}

/// Store keys and values.
kernel void draft_store(
    device float *act [[buffer(8)]], device const float *f [[buffer(10)]], device half *cache [[buffer(12)]],
    constant DraftHeads &p [[buffer(15)]],
    uint2 grid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]])
{
    const uint from = (grid.y * p.heads + grid.x) * HEAD_DIM + lane * 4;
    const uint to = p.cache + (p.position + grid.y) % p.capacity * KV_DIM + grid.x * HEAD_DIM + lane * 4;
    *(device half4 *)(cache + to) = half4(draft_turned(act, f, p, grid, lane));
    *(device half4 *)(cache + p.capacity * KV_DIM + to) = half4(*(device const float4 *)(act + p.values + from));
}

constant uint DRAFT_SHARED = HEADS / KV_HEADS;

struct DraftAttend {
    uint q, cache, capacity, first, position;
    uint splits, sums, scores, out;
};

/// Attention of one query. Each threadgroup reads one split of the tokens, for the heads that share keys.
kernel void draft_attend(
    device float *act [[buffer(8)]], device const half *cache [[buffer(12)]], constant DraftAttend &p [[buffer(15)]],
    uint2 grid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]])
{
    float4 q[DRAFT_SHARED], sums[DRAFT_SHARED];
    float top[DRAFT_SHARED], total[DRAFT_SHARED];
    for (uint h = 0; h < DRAFT_SHARED; h++) {
        q[h] = *(device const float4 *)(act + p.q + (grid.x * DRAFT_SHARED + h) * HEAD_DIM + lane * 4) * rsqrt(float(HEAD_DIM));
        sums[h] = 0;
        top[h] = -INFINITY;
        total[h] = 0;
    }
    for (uint at = p.first + grid.y; at <= p.position; at += p.splits) {
        device const half *entry = cache + p.cache + at % p.capacity * KV_DIM + grid.x * HEAD_DIM + lane * 4;
        const float4 key = float4(*(device const half4 *)entry);
        const float4 value = float4(*(device const half4 *)(entry + p.capacity * KV_DIM));
        float3 scores;
        for (uint h = 0; h < DRAFT_SHARED; h++) scores[h] = dot(q[h], key);
        scores = simd_sum(scores);
        for (uint h = 0; h < DRAFT_SHARED; h++) {
            const float best = max(top[h], scores[h]);
            const float old = exp(top[h] - best), weight = exp(scores[h] - best);
            sums[h] = sums[h] * old + value * weight;
            total[h] = total[h] * old + weight;
            top[h] = best;
        }
    }
    for (uint h = 0; h < DRAFT_SHARED; h++) {
        const uint head = grid.y * HEADS + grid.x * DRAFT_SHARED + h;
        *(device float4 *)(act + p.sums + head * HEAD_DIM + lane * 4) = sums[h];
        if (lane == 0) *(device float2 *)(act + p.scores + head * 2) = float2(top[h], total[h]);
    }
}

/// Combine the splits. One thread per four values.
kernel void draft_attended(
    device const float *act [[buffer(8)]], device half *rotated [[buffer(9)]], constant DraftAttend &p [[buffer(15)]],
    uint i [[thread_position_in_grid]])
{
    const uint head = i * 4 / HEAD_DIM;
    device const float2 *scores = (device const float2 *)(act + p.scores);
    float top = -INFINITY, total = 0;
    for (uint s = 0; s < p.splits; s++) top = max(top, scores[s * HEADS + head].x);
    float4 sum = 0;
    for (uint s = 0; s < p.splits; s++) {
        const float2 score = scores[s * HEADS + head];
        const float weight = exp(score.x - top);
        total += weight * score.y;
        sum += weight * *(device const float4 *)(act + p.sums + s * HEADS * HEAD_DIM + i * 4);
    }
    *(device half4 *)(rotated + p.out + i * 4) = half4(sum / total);
}

struct DraftActivate {
    uint gate, up, out;
};

/// One thread per four values.
kernel void draft_activate(
    device const float *act [[buffer(8)]], device half *rotated [[buffer(9)]], constant DraftActivate &p [[buffer(15)]],
    uint i [[thread_position_in_grid]])
{
    const float4 gate = *(device const float4 *)(act + p.gate + i * 4), up = *(device const float4 *)(act + p.up + i * 4);
    *(device half4 *)(rotated + p.out + i * 4) = half4(gate / (1 + exp(-gate)) * up);
}

struct DraftPick {
    uint scores, out, count, unused;
};

/// Pick the draft model's highest-scoring candidate and its softmax probability. One threadgroup.
kernel void draft_pick(
    device float *act [[buffer(8)]], constant DraftPick &p [[buffer(15)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float g_tops[GROUPS];
    threadgroup uint g_rows[GROUPS];
    threadgroup float scratch[GROUPS];
    device const float *scores = act + p.scores;
    float top = -INFINITY;
    uint row = 0u;
    for (uint i = tid; i < p.count; i += THREADS) {
        const float v = scores[i];
        if (v > top) top = v, row = i;
    }
    const float sg_top = simd_max(top);
    const uint mask = uint(static_cast<simd_vote::vote_t>(simd_ballot(top == sg_top)));
    const uint best_lane = ctz(mask);
    const uint sg_row = simd_shuffle(row, ushort(best_lane));
    if (lane == 0u) g_tops[sg] = sg_top, g_rows[sg] = sg_row;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    top = g_tops[0];
    row = g_rows[0];
    for (uint g = 1u; g < GROUPS; g++) {
        if (g_tops[g] > top || (g_tops[g] == top && g_rows[g] < row)) top = g_tops[g], row = g_rows[g];
    }
    const float capped = softcap(top, 30.0f);
    const float floor_s = top - 25.0f;
    float total = 0.0f;
    for (uint i = tid; i < p.count; i += THREADS) {
        const float v = scores[i];
        if (v > floor_s) total += exp(softcap(v, 30.0f) - capped);
    }
    total = group_sum(total, sg, lane, scratch);
    if (tid == 0u) {
        device uint *out = (device uint *)(act + p.out);
        out[0] = row;
        out[1] = as_type<uint>(1.0f / total);
    }
}

// ---- Majorana-1 (Syzygy trellis + mixed-radix FWHT). Fixed sum order across b-tiles so batch size changes no bit.

constant int MAJORANA_KIND_HASH = 0;
constant int MAJORANA_KIND_NVFP4 = 2;
constant int MAJORANA_KIND_VHASH = 3;

constant uint MAJORANA_H12[12] = {
    0x00ffd, 0x00554, 0x00c37, 0x00691, 0x000df, 0x00a45,
    0x00373, 0x00919, 0x00dc3, 0x00469, 0x0070f, 0x001a5,
};
constant uint MAJORANA_H20[20] = {
    0xffffd, 0x55554, 0x0c3f7, 0xa6951, 0x30cdf, 0x9a645, 0xc307f, 0x69a15, 0x0fd0f, 0xa54a5,
    0x33733, 0x99199, 0xc1fc3, 0x68569, 0xf430f, 0x529a5, 0xdcc33, 0x46699, 0x7f0c3, 0x15a69,
};
constant float MAJORANA_E2M1[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};

inline float majorana_sign(device const uchar *bits, uint i) {
    return ((bits[i >> 3] >> (7u - (i & 7u))) & 1u) ? 1.0f : -1.0f;
}

inline float majorana_e4m3(uchar x) {
    const uint ax = x & 0x7Fu;
    if (ax == 0x7Fu) return as_type<float>(0x7FC00000u);
    const uint e = ax >> 3, mt = ax & 7u;
    const float v = e == 0 ? float(mt) * (1.0f / 512.0f) : as_type<float>(((e + 120u) << 23) | (mt << 20));
    return (x & 0x80u) ? -v : v;
}

template <int R>
inline void majorana_radix(threadgroup float *x, uint p2, float s, constant uint *H) {
    float v[R];
    for (int c = 0; c < R; c++) v[c] = x[c * p2];
    for (int a = 0; a < R; a++) {
        const uint row = H[a];
        float acc = 0.0f;
        for (int c = 0; c < R; c++) acc += ((row >> c) & 1u) ? v[c] : -v[c];
        x[a * p2] = acc * s;
    }
}

/// In-place mixed-radix FWHT over `total` floats in threadgroup memory in blocks of `block`.
/// Uses register `simd_shuffle_xor` butterflies for the first 5 stages (h = 1..16) when `p2 >= 32`,
/// eliminating 5 threadgroup barriers per transform while keeping exact bit-identical sum order.
inline void majorana_fwht(threadgroup float *x, uint total, uint block, uint tid) {
    if (block <= 1u) return;
    const uint radix = (block % 12u == 0u) ? 12u : (block % 20u == 0u) ? 20u : 1u;
    const uint p2 = block / radix;
    uint h_start = 1u;
    if (p2 >= 32u) {
        const uint sg = tid >> 5, lane = tid & 31u;
        for (uint base = sg * 32u; base < total; base += THREADS) {
            float v = x[base + lane];
            for (uint h = 1u; h < 32u; h <<= 1) {
                const float other = simd_shuffle_xor(v, ushort(h));
                v = ((lane & h) == 0u) ? (v + other) : (other - v);
            }
            x[base + lane] = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        h_start = 32u;
    }
    for (uint h = h_start; h < p2; h <<= 1) {
        for (uint idx = tid; idx < total / 2u; idx += THREADS) {
            const uint i = ((idx & ~(h - 1u)) << 1) | (idx & (h - 1u));
            const float a = x[i], b = x[i + h];
            x[i] = a + b;
            x[i + h] = a - b;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float s = rsqrt(float(block));
    if (radix == 12u) {
        for (uint t = tid; t < total / 12u; t += THREADS) {
            majorana_radix<12>(x + (t / p2) * block + (t % p2), p2, s, MAJORANA_H12);
        }
    } else if (radix == 20u) {
        for (uint t = tid; t < total / 20u; t += THREADS) {
            majorana_radix<20>(x + (t / p2) * block + (t % p2), p2, s, MAJORANA_H20);
        }
    } else {
        for (uint i = tid; i < total; i += THREADS) x[i] *= s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

/// Byte offsets into mapped Majorana GGUF (`[[buffer(0)]]`), desc indices into `[[buffer(14)]]`,
/// and float offsets into `f [[buffer(10)]]` (0 means absent for optional fields).
struct MajoranaWeight {
    ulong codes, gamma, signs;
    uint desc, scale, rbs, io_scale, head_rs;
    uint m, n, n_part, rot_in, rot_out, rbs_groups, _pad;
};

struct MajoranaRotIn {
    MajoranaWeight w;
    uint x, xr, is_moe, x_per_token, blk, unused;
};

/// Prepare rotated inputs for Majorana-1. Grid `(n / blk, slots * n_part)`, 256 threads per FWHT block.
kernel void majorana_rotate_in(
    device const uchar *gguf [[buffer(0)]],
    device float *act [[buffer(8)]],
    device const float *f [[buffer(10)]],
    device const Route &route [[buffer(13)]],
    device const int *desc_buf [[buffer(14)]],
    constant MajoranaRotIn &p [[buffer(15)]],
    threadgroup float *buf [[threadgroup(0)]],
    uint2 bid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const uint item = bid.y;
    const uint slot = item / p.w.n_part, part = item % p.w.n_part;
    const uint e = p.is_moe ? route.experts[slot] : 0u;
    const uint im = e * p.w.n_part + part;
    const int kind = desc_buf[p.w.desc + im * 8u];
    const uint x_idx = p.x_per_token ? (slot / TOP_K) : slot;
    const uint c0 = bid.x * p.blk;
    device const float *xs = act + p.x + ulong(x_idx) * p.w.n + c0;
    device const float *si = p.w.io_scale
        ? (f + p.w.io_scale + ulong(e) * (p.w.n + p.w.n_part * p.w.m) + c0)
        : nullptr;
    device const uchar *su = gguf + p.w.signs + ulong(im) * ((p.w.n + p.w.m) / 8u);
    device float *dst = act + p.xr + ulong(item) * p.w.n + c0;
    if (kind == MAJORANA_KIND_NVFP4 || p.w.rot_in <= 1u) {
        for (uint i = tid; i < p.blk; i += THREADS) {
            float v = si ? xs[i] * si[i] : xs[i];
            if (kind != MAJORANA_KIND_NVFP4) v *= majorana_sign(su, c0 + i);
            dst[i] = v;
        }
        return;
    }
    for (uint i = tid; i < p.blk; i += THREADS) {
        float v = si ? xs[i] * si[i] : xs[i];
        buf[i] = v * majorana_sign(su, c0 + i);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    majorana_fwht(buf, p.blk, p.w.rot_in, tid);
    for (uint i = tid; i < p.blk; i += THREADS) dst[i] = buf[i];
}

inline uint majorana_moe_bucket(device const int *desc_buf, uint desc_off) {
    const int kind = desc_buf[desc_off];
    if (kind == MAJORANA_KIND_VHASH) return 0u;
    if (kind == MAJORANA_KIND_HASH && desc_buf[desc_off + 1u] == 2) return 1u;
    return 2u;
}

/// Group Majorana expert picks by (matrix-half, encoding-bucket, width) into `route.tasks` and `route.groups`.
/// Buckets 0..2 = gate (VHASH, HASH_B2, OTHER), 3..5 = up (same), 6..8 = down (same), fitting inside 10 slots of Route.
/// `p.logits` carries `gu.desc` and `p.bias` carries `dn.desc`.
kernel void majorana_group_picks(
    device Route &out [[buffer(13)]],
    device const int *desc_buf [[buffer(14)]],
    constant Router &p [[buffer(15)]],
    uint expert [[thread_index_in_threadgroup]])
{
    constexpr uint BUCKETS = 9u;
    threadgroup uint counts[EXPERTS];
    threadgroup atomic_uint tasks[BUCKETS * WIDTHS];
    const uint picks = p.tokens * TOP_K;
    if (expert < BUCKETS * WIDTHS) atomic_store_explicit(&tasks[expert], 0u, memory_order_relaxed);
    if (expert < EXPERTS) {
        uint count = 0u;
        for (uint i = 0u; i < picks; i++) count += uint(out.experts[i] == expert);
        counts[expert] = count;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (expert < EXPERTS && counts[expert] > 0u) {
        uint first = 0u;
        for (uint e = 0u; e < expert; e++) first += counts[e];
        for (uint i = 0u, at = first; i < picks; i++) {
            if (out.experts[i] == expert) out.users[at++] = i;
        }
        const uint b_g = majorana_moe_bucket(desc_buf, p.logits + (expert * 2u) * 8u);
        const uint b_u = 3u + majorana_moe_bucket(desc_buf, p.logits + (expert * 2u + 1u) * 8u);
        const uint b_d = 6u + majorana_moe_bucket(desc_buf, p.bias + expert * 8u);
        uint left = counts[expert];
        while (left > 0u) {
            uint width = MAX_WIDTH;
            if (left < MAX_WIDTH) {
                uint up = 1u;
                while (up < left) up *= 2u;
                const uint unused = up - left;
                width = unused < SPARE_INPUTS * (popcount(left) - 1u) || unused == 0u ? up : up / 2u;
            }
            const uint used = min(left, width), w = 4u - ctz(width);
            const uint packed = (used - 1u) << 20 | first << 8 | expert;
            const uint bs[3] = {b_g, b_u, b_d};
            for (uint m = 0u; m < 3u; m++) {
                const uint bk = bs[m];
                const uint flat = bk * WIDTHS + w;
                const uint slot = atomic_fetch_add_explicit(&tasks[flat], 1u, memory_order_relaxed);
                (&out.tasks[0][0][0][0])[flat * EXPERTS + slot] = packed;
            }
            left -= used;
            first += used;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (expert < BUCKETS * WIDTHS) {
        const uint bk = expert / WIDTHS;
        const uint w_idx = expert % WIDTHS;
        const uint n = atomic_load_explicit(&tasks[expert], memory_order_relaxed);
        uint strips = (bk < 6u) ? 72u : 144u;
        // Wide VHASH / HASH_B2 at W = 8 (w_idx == 1) process R = 2 strips per threadgroup; W = 16 uses R = 1.
        if ((bk % 3u) != 2u && w_idx == 1u) strips >>= 1;
        device uint *g = &out.groups[0][0][0][0] + expert * 3u;
        g[0] = n * strips;
        g[1] = 1u;
        g[2] = 1u;
    }
}

inline uint majorana_win(uint hi, uint lo, uint o) {
    return (hi << o) | ((lo >> 1) >> (31u - o));
}

template <int B0, int HALF>
inline float4 majorana_hash4(
    uint A, uint M, ushort a0, ushort a1, constant half *lut_ptr)
{
    float w[4];
    for (int k = 0; k < 4; k++) {
        const int t = (HALF * 4 + k) * B0;
        const ushort s = (t <= 16) ? ushort(A >> (16 - t)) : ushort(M >> (32 - t));
        w[k] = float(lut_ptr[(ushort(s * a0) >> 10) + (ushort(s * a1) >> 10)]);
    }
    return float4(w[0], w[1], w[2], w[3]);
}

inline float4 majorana_hash4_rt(
    uint A, uint M, uint bits, uint half_idx, ushort a0, ushort a1, constant half *lut_ptr)
{
    float w[4];
    for (uint k = 0; k < 4u; k++) {
        const uint t = (half_idx * 4u + k) * bits;
        const ushort s = ushort(t <= 16u ? (A >> (16u - t)) : (M >> (32u - t)));
        w[k] = float(lut_ptr[(ushort(s * a0) >> 10) + (ushort(s * a1) >> 10)]);
    }
    return float4(w[0], w[1], w[2], w[3]);
}

struct MajoranaMm {
    MajoranaWeight w;
    ulong lut;
    uint xr, z, out, first, count, is_moe;
};

#define MAJORANA_ACC4_DENSE(w4, gs, b, half_idx)                                                  \
    do {                                                                                          \
        const float4 ws = (w4) * (gs);                                                            \
        if constexpr (W == 1u) {                                                                  \
            const float4 vx = ((device const float4 *)(x0 + 16u * (b)))[half_idx];                \
            float a0_ = fma(ws.x, vx.x, acc[0]);                                                  \
            a0_ = fma(ws.y, vx.y, a0_);                                                           \
            a0_ = fma(ws.z, vx.z, a0_);                                                           \
            acc[0] = fma(ws.w, vx.w, a0_);                                                        \
        } else {                                                                                  \
            device const float *xb = x0 + 16u * (b);                                              \
            for (uint k = 0; k < W; k++) {                                                        \
                const uint off = (k < used ? k : (used - 1u)) * p.w.n;                            \
                const float4 vx = ((device const float4 *)(xb + off))[half_idx];                  \
                float ak = fma(ws.x, vx.x, acc[k]);                                               \
                ak = fma(ws.y, vx.y, ak);                                                         \
                ak = fma(ws.z, vx.z, ak);                                                         \
                acc[k] = fma(ws.w, vx.w, ak);                                                     \
            }                                                                                     \
        }                                                                                         \
    } while (0)

/// Lean dense-only HASH matmul (`BITS` in 1..4 via function constant, `ks = 4` = 128 threads/strip).
/// Zero MoE/VHASH/NVFP4 state, zero initial barrier for all `W`, and constant-cache `lut_all`.
template <uint W, int B0>
inline void majorana_hash_dense_impl(
    device const uchar *gguf,
    constant half *lut_all,
    device float *act,
    device const float *f,
    device const int *desc_buf,
    constant MajoranaMm &p,
    uint bid,
    uint tid,
    threadgroup float *partial)
{
    const uint sgitg = tid >> 5, lane = tid & 31u;
    const uint row_in = lane >> 1, ci = (lane & 1u) * 8u;
    const uint mb = p.w.m >> 4, nb = p.w.n >> 4;
    const uint group = bid / mb, a = bid % mb;
    const uint used = min(p.count - group * W, W);

    device const int *d = desc_buf + p.w.desc;
    const uint word_off = uint(d[2]);
    const uint lut_off = uint(d[3]);
    const ushort ca0s = ushort(uint(d[4])), ca1s = ushort(uint(d[5]));
    const int gamma_mode = d[6];
    constant half *lut_ptr = lut_all + lut_off;

    float acc[W];
    for (uint k = 0; k < W; k++) acc[k] = 0.0f;

    const uint row = a * 16u + row_in;
    constexpr uint W32 = 8u * uint(B0);
    const uint pb = 8u * lane * uint(B0);
    const uint j0 = pb >> 5;
    const uint j1 = (j0 + 1u == W32) ? 0u : (j0 + 1u);
    const uint o = pb & 31u;
    device const uint *tw = (device const uint *)(gguf + p.w.codes) + (word_off >> 1) + ulong(a) * nb * W32 + lane;
    device const half *g_row = (device const half *)(gguf + p.w.gamma);
    const uint c_base = mb + nb - 1u - a;
    device const float *x0 = act + p.xr + ulong(p.first + group * W) * p.w.n + ci;

    const bool has_rbs = p.w.rbs != 0u;
    const uint rbs_step = has_rbs ? ((p.w.n / p.w.rbs_groups) >> 4) : 1u;
    const float inv_rbs_step = has_rbs ? (1.0f / float(rbs_step)) : 0.0f;
    device const float *rbr = has_rbs ? (f + p.w.rbs + row) : nullptr;

    uint vn = (sgitg < nb && (B0 == 4 || lane < W32)) ? tw[ulong(sgitg) * W32] : 0u;
    for (uint b = sgitg; b < nb; b += 4u) {
        uint v = vn;
        if (b + 4u < nb && (B0 == 4 || lane < W32)) vn = tw[ulong(b + 4u) * W32];
        v = (v << 16) | (v >> 16);
        uint A, M;
        if constexpr (B0 == 4) {
            const uint lo = simd_shuffle(v, ushort((lane + 1u) & 31u));
            A = v;
            M = (v << 16) | (lo >> 16);
        } else if constexpr (B0 == 2) {
            const uint hi = simd_shuffle(v, ushort(j0));
            const uint lo = simd_shuffle(v, ushort(j1));
            A = ((lane & 1u) == 0u) ? hi : ((hi << 16) | (lo >> 16));
            M = 0u;
        } else {
            const uint hi = simd_shuffle(v, ushort(j0));
            const uint lo = simd_shuffle(v, ushort(j1));
            A = majorana_win(hi, lo, o);
            M = (B0 > 2) ? ((A << 16) | ((lo << o) >> 16)) : 0u;
        }
        float gs = float(g_row[(gamma_mode == 1) ? b : ((a + b < nb) ? (c_base - b) : (c_base - 1u - b))]);
        if (has_rbs) {
            const uint g_idx = uint((float(b) + 0.5f) * inv_rbs_step);
            gs *= rbr[ulong(g_idx) * p.w.m];
        }
        if constexpr (W == 1u) {
            device const float4 *xk = (device const float4 *)(x0 + 16u * b);
            const float4 vx0 = xk[0], vx1 = xk[1];
            const float4 wa = majorana_hash4<B0, 0>(A, 0u, ca0s, ca1s, lut_ptr) * gs;
            const float4 wb = majorana_hash4<B0, 1>(A, M, ca0s, ca1s, lut_ptr) * gs;
            float a0_ = fma(wa.x, vx0.x, acc[0]);
            a0_ = fma(wa.y, vx0.y, a0_);
            a0_ = fma(wa.z, vx0.z, a0_);
            a0_ = fma(wa.w, vx0.w, a0_);
            a0_ = fma(wb.x, vx1.x, a0_);
            a0_ = fma(wb.y, vx1.y, a0_);
            a0_ = fma(wb.z, vx1.z, a0_);
            acc[0] = fma(wb.w, vx1.w, a0_);
        } else {
            const float4 wa = majorana_hash4<B0, 0>(A, 0u, ca0s, ca1s, lut_ptr);
            MAJORANA_ACC4_DENSE(wa, gs, b, 0);
            const float4 wb = majorana_hash4<B0, 1>(A, M, ca0s, ca1s, lut_ptr);
            MAJORANA_ACC4_DENSE(wb, gs, b, 1);
        }
    }

    for (uint k = 0; k < W; k++) {
        acc[k] += simd_shuffle_xor(acc[k], 1);
        if ((lane & 1u) == 0u) partial[(sgitg * 16u + row_in) * W + k] = acc[k];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgitg != 0u || (lane & 1u) != 0u) return;

    float post = 1.0f;
    if (p.w.rot_out <= 1u) {
        post = f[p.w.scale];
        device const uchar *sv = gguf + p.w.signs + (p.w.n / 8u);
        post *= majorana_sign(sv, row);
        if (p.w.io_scale) post *= f[p.w.io_scale + p.w.n + row];
        if (p.w.head_rs) post *= f[p.w.head_rs + row];
    }

    const uint base_tok = p.first + group * W;
    for (uint k = 0; k < W; k++) {
        if (k >= used) break;
        float sum = 0.0f;
        for (uint s = 0; s < 4u; s++) sum += partial[(s * 16u + row_in) * W + k];
        const ulong dst_idx = ulong(base_tok + k) * p.w.m + row;
        if (p.w.rot_out <= 1u) {
            act[p.out + dst_idx] = sum * post;
        } else {
            act[p.z + dst_idx] = sum;
        }
    }
}
#undef MAJORANA_ACC4_DENSE

/// Lean MoE-only VHASH kernel (`ks = 4`, 128 threads/strip). Zero HASH/NVFP4/rbs code for max occupancy.
/// `p.first` carries the Route bucket index (0, 3, or 6) and `p.count` carries `part` (0 for gate/down, 1 for up).
template <uint W>
inline void majorana_vhash_moe_impl(
    device const uchar *gguf,
    constant half *lut_all,
    device float *act,
    device const Route &route,
    device const int *desc_buf,
    constant MajoranaMm &p,
    uint bid,
    uint tid,
    threadgroup float *partial,
    threadgroup uint *s_slots,
    threadgroup uint *s_xoff)
{
    const uint sgitg = tid >> 5, lane = tid & 31u;
    const uint row_in = lane >> 1, ci = (lane & 1u) * 8u;
    const uint mb = p.w.m >> 4, nb = p.w.n >> 4;
    const uint task_idx = bid / mb, a = bid % mb;
    const uint part = p.count;
    const uint flat = p.first * WIDTHS + WIDTH_INDEX;
    const uint task = (&route.tasks[0][0][0][0])[flat * EXPERTS + task_idx];
    const uint used = (task >> 20) + 1u;
    const uint first = (task >> 8) & 0xFFFu;
    const uint e = task & 255u;

    uint slot0 = 0u, xoff0 = 0u;
    if constexpr (W == 1u) {
        slot0 = route.users[first];
        xoff0 = (slot0 * p.w.n_part + part) * p.w.n;
    } else {
        if (tid < W) {
            const uint sl_k = route.users[first + min(tid, used - 1u)];
            s_slots[tid] = sl_k;
            s_xoff[tid] = (sl_k * p.w.n_part + part) * p.w.n;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint im = e * p.w.n_part + part;
    device const int *d = desc_buf + p.w.desc + ulong(im) * 8;
    const uint bits = uint(d[1]);
    const uint word_off = uint(d[2]);
    const uint lut_off = uint(d[3]);
    const uint ca0 = uint(d[4]), ca1 = uint(d[5]);
    const int gamma_mode = d[6];
    constant half *lut_ptr = lut_all + lut_off;

    float acc[W];
    for (uint k = 0; k < W; k++) acc[k] = 0.0f;

    const uint W32 = 2u * bits;
    const uint pb = 2u * lane * bits;
    const uint j0 = pb >> 5;
    const uint j1 = (j0 + 1u == W32) ? 0u : (j0 + 1u);
    const uint o = pb & 31u;
    const uint sh1 = 16u - bits;
    device const uint *tw = (device const uint *)(gguf + p.w.codes) + (word_off >> 1) + ulong(a) * nb * W32 + lane;
    device const half *g_row = (device const half *)(gguf + p.w.gamma) + ulong(im) * (mb + nb);
    const uint c_base = mb + nb - 1u - a;
    device const float *xbase = act + p.xr + ci;
    device const float *x0 = xbase + xoff0;

    uint vn = (sgitg < nb && lane < W32) ? tw[ulong(sgitg) * W32] : 0u;
    for (uint b = sgitg; b < nb; b += 4u) {
        uint v = vn;
        if (b + 4u < nb && lane < W32) vn = tw[ulong(b + 4u) * W32];
        v = (v << 16) | (v >> 16);
        const uint hi = simd_shuffle(v, ushort(j0));
        const uint lo = simd_shuffle(v, ushort(j1));
        const uint A = majorana_win(hi, lo, o);
        const float gs = float(g_row[(gamma_mode == 1) ? b : ((a + b < nb) ? (c_base - b) : (c_base - 1u - b))]);
        if constexpr (W == 1u) {
            device const float4 *xk = (device const float4 *)(x0 + 16u * b);
            const float4 vx0 = xk[0], vx1 = xk[1];
            const uint s0 = A >> 16, s1 = uint(ushort(A >> sh1));
            const uint m00 = s0 * ca0, m01 = s0 * ca1;
            const uint m10 = s1 * ca0, m11 = s1 * ca1;
            const float4 wa = float4(
                float(lut_ptr[(m00 >> 16) & 255u]), float(lut_ptr[m00 >> 24]),
                float(lut_ptr[(m01 >> 16) & 255u]), float(lut_ptr[m01 >> 24])) * gs;
            const float4 wb = float4(
                float(lut_ptr[(m10 >> 16) & 255u]), float(lut_ptr[m10 >> 24]),
                float(lut_ptr[(m11 >> 16) & 255u]), float(lut_ptr[m11 >> 24])) * gs;
            float a0_ = fma(wa.x, vx0.x, acc[0]);
            a0_ = fma(wa.y, vx0.y, a0_);
            a0_ = fma(wa.z, vx0.z, a0_);
            a0_ = fma(wa.w, vx0.w, a0_);
            a0_ = fma(wb.x, vx1.x, a0_);
            a0_ = fma(wb.y, vx1.y, a0_);
            a0_ = fma(wb.z, vx1.z, a0_);
            acc[0] = fma(wb.w, vx1.w, a0_);
        } else {
            device const float *xb = xbase + 16u * b;
            const uint s0 = A >> 16;
            const uint m00 = s0 * ca0, m01 = s0 * ca1;
            const float4 wa = float4(
                float(lut_ptr[(m00 >> 16) & 255u]), float(lut_ptr[m00 >> 24]),
                float(lut_ptr[(m01 >> 16) & 255u]), float(lut_ptr[m01 >> 24])) * gs;
            for (uint k = 0; k < W; k++) {
                const float4 vx = ((device const float4 *)(xb + s_xoff[k]))[0];
                float ak = fma(wa.x, vx.x, acc[k]);
                ak = fma(wa.y, vx.y, ak);
                ak = fma(wa.z, vx.z, ak);
                acc[k] = fma(wa.w, vx.w, ak);
            }
            const uint s1 = uint(ushort(A >> sh1));
            const uint m10 = s1 * ca0, m11 = s1 * ca1;
            const float4 wb = float4(
                float(lut_ptr[(m10 >> 16) & 255u]), float(lut_ptr[m10 >> 24]),
                float(lut_ptr[(m11 >> 16) & 255u]), float(lut_ptr[m11 >> 24])) * gs;
            for (uint k = 0; k < W; k++) {
                const float4 vx = ((device const float4 *)(xb + s_xoff[k]))[1];
                float ak = fma(wb.x, vx.x, acc[k]);
                ak = fma(wb.y, vx.y, ak);
                ak = fma(wb.z, vx.z, ak);
                acc[k] = fma(wb.w, vx.w, ak);
            }
        }
    }

    for (uint k = 0; k < W; k++) {
        acc[k] += simd_shuffle_xor(acc[k], 1);
        if ((lane & 1u) == 0u) partial[(sgitg * 16u + row_in) * W + k] = acc[k];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgitg != 0u || (lane & 1u) != 0u) return;

    const uint row = a * 16u + row_in;
    for (uint k = 0; k < W; k++) {
        if (k >= used) break;
        float sum = 0.0f;
        for (uint s = 0; s < 4u; s++) sum += partial[(s * 16u + row_in) * W + k];
        const uint sl_k = (W == 1u) ? slot0 : s_slots[k];
        act[p.z + ulong(sl_k * p.w.n_part + part) * p.w.m + row] = sum;
    }
}

/// Lean MoE-only 2-bit HASH kernel (`B0 = 2`, zero `M`, zero VHASH/NVFP4/rbs code).
template <uint W>
inline void majorana_hash2_moe_impl(
    device const uchar *gguf,
    constant half *lut_all,
    device float *act,
    device const Route &route,
    device const int *desc_buf,
    constant MajoranaMm &p,
    uint bid,
    uint tid,
    threadgroup float *partial,
    threadgroup uint *s_slots,
    threadgroup uint *s_xoff)
{
    const uint sgitg = tid >> 5, lane = tid & 31u;
    const uint row_in = lane >> 1, ci = (lane & 1u) * 8u;
    const uint mb = p.w.m >> 4, nb = p.w.n >> 4;
    const uint task_idx = bid / mb, a = bid % mb;
    const uint part = p.count;
    const uint flat = p.first * WIDTHS + WIDTH_INDEX;
    const uint task = (&route.tasks[0][0][0][0])[flat * EXPERTS + task_idx];
    const uint used = (task >> 20) + 1u;
    const uint first = (task >> 8) & 0xFFFu;
    const uint e = task & 255u;

    uint slot0 = 0u, xoff0 = 0u;
    if constexpr (W == 1u) {
        slot0 = route.users[first];
        xoff0 = (slot0 * p.w.n_part + part) * p.w.n;
    } else {
        if (tid < W) {
            const uint sl_k = route.users[first + min(tid, used - 1u)];
            s_slots[tid] = sl_k;
            s_xoff[tid] = (sl_k * p.w.n_part + part) * p.w.n;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint im = e * p.w.n_part + part;
    device const int *d = desc_buf + p.w.desc + ulong(im) * 8;
    const uint word_off = uint(d[2]);
    const uint lut_off = uint(d[3]);
    const ushort ca0s = ushort(uint(d[4])), ca1s = ushort(uint(d[5]));
    const int gamma_mode = d[6];
    constant half *lut_ptr = lut_all + lut_off;

    float acc[W];
    for (uint k = 0; k < W; k++) acc[k] = 0.0f;

    constexpr uint W32 = 16u;
    const uint j0 = lane >> 1;
    const uint j1 = (j0 + 1u) & 15u;
    device const uint *tw = (device const uint *)(gguf + p.w.codes) + (word_off >> 1) + ulong(a) * nb * W32 + lane;
    device const half *g_row = (device const half *)(gguf + p.w.gamma) + ulong(im) * (mb + nb);
    const uint c_base = mb + nb - 1u - a;
    device const float *xbase = act + p.xr + ci;
    device const float *x0 = xbase + xoff0;

    uint vn = (sgitg < nb && lane < W32) ? tw[ulong(sgitg) * W32] : 0u;
    for (uint b = sgitg; b < nb; b += 4u) {
        uint v = vn;
        if (b + 4u < nb && lane < W32) vn = tw[ulong(b + 4u) * W32];
        v = (v << 16) | (v >> 16);
        const uint hi = simd_shuffle(v, ushort(j0));
        const uint lo = simd_shuffle(v, ushort(j1));
        const uint A = ((lane & 1u) == 0u) ? hi : ((hi << 16) | (lo >> 16));
        const float gs = float(g_row[(gamma_mode == 1) ? b : ((a + b < nb) ? (c_base - b) : (c_base - 1u - b))]);
        if constexpr (W == 1u) {
            device const float4 *xk = (device const float4 *)(x0 + 16u * b);
            const float4 vx0 = xk[0], vx1 = xk[1];
            const float4 wa = majorana_hash4<2, 0>(A, 0u, ca0s, ca1s, lut_ptr) * gs;
            const float4 wb = majorana_hash4<2, 1>(A, 0u, ca0s, ca1s, lut_ptr) * gs;
            float a0_ = fma(wa.x, vx0.x, acc[0]);
            a0_ = fma(wa.y, vx0.y, a0_);
            a0_ = fma(wa.z, vx0.z, a0_);
            a0_ = fma(wa.w, vx0.w, a0_);
            a0_ = fma(wb.x, vx1.x, a0_);
            a0_ = fma(wb.y, vx1.y, a0_);
            a0_ = fma(wb.z, vx1.z, a0_);
            acc[0] = fma(wb.w, vx1.w, a0_);
        } else {
            device const float *xb = xbase + 16u * b;
            const float4 wa = majorana_hash4<2, 0>(A, 0u, ca0s, ca1s, lut_ptr) * gs;
            for (uint k = 0; k < W; k++) {
                const float4 vx = ((device const float4 *)(xb + s_xoff[k]))[0];
                float ak = fma(wa.x, vx.x, acc[k]);
                ak = fma(wa.y, vx.y, ak);
                ak = fma(wa.z, vx.z, ak);
                acc[k] = fma(wa.w, vx.w, ak);
            }
            const float4 wb = majorana_hash4<2, 1>(A, 0u, ca0s, ca1s, lut_ptr) * gs;
            for (uint k = 0; k < W; k++) {
                const float4 vx = ((device const float4 *)(xb + s_xoff[k]))[1];
                float ak = fma(wb.x, vx.x, acc[k]);
                ak = fma(wb.y, vx.y, ak);
                ak = fma(wb.z, vx.z, ak);
                acc[k] = fma(wb.w, vx.w, ak);
            }
        }
    }

    for (uint k = 0; k < W; k++) {
        acc[k] += simd_shuffle_xor(acc[k], 1);
        if ((lane & 1u) == 0u) partial[(sgitg * 16u + row_in) * W + k] = acc[k];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgitg != 0u || (lane & 1u) != 0u) return;

    const uint row = a * 16u + row_in;
    for (uint k = 0; k < W; k++) {
        if (k >= used) break;
        float sum = 0.0f;
        for (uint s = 0; s < 4u; s++) sum += partial[(s * 16u + row_in) * W + k];
        const uint sl_k = (W == 1u) ? slot0 : s_slots[k];
        act[p.z + ulong(sl_k * p.w.n_part + part) * p.w.m + row] = sum;
    }
}

/// Exact-width (`W`) mixed HASH/VHASH/NVFP4 Majorana trellis matmul (fallback for non-VHASH/non-2-bit MoE & generic dense).
template <uint W>
inline void majorana_mm_impl(
    device const uchar *gguf,
    constant half *lut_all,
    device float *act,
    device const float *f,
    device const Route &route,
    device const int *desc_buf,
    constant MajoranaMm &p,
    uint bid,
    uint tid,
    threadgroup float *partial,
    threadgroup uint *s_slots,
    threadgroup uint *s_xoff)
{
    const uint sgitg = tid >> 5, lane = tid & 31u;
    const uint row_in = lane >> 1, ci = (lane & 1u) * 8u;
    const uint mb = p.w.m >> 4, nb = p.w.n >> 4;

    uint e, part, a, used;
    uint slot0 = 0u, xoff0 = 0u;
    if (p.is_moe) {
        const uint task_idx = bid / mb;
        part = p.count;
        a = bid % mb;
        const uint flat = p.first * WIDTHS + WIDTH_INDEX;
        const uint task = (&route.tasks[0][0][0][0])[flat * EXPERTS + task_idx];
        used = (task >> 20) + 1u;
        const uint first = (task >> 8) & 0xFFFu;
        e = task & 255u;
        if constexpr (W == 1u) {
            slot0 = route.users[first];
            xoff0 = (slot0 * p.w.n_part + part) * p.w.n;
        } else if (tid < W) {
            const uint sl_k = route.users[first + min(tid, used - 1u)];
            s_slots[tid] = sl_k;
            s_xoff[tid] = (sl_k * p.w.n_part + part) * p.w.n;
        }
    } else {
        const uint group = bid / mb;
        a = bid % mb;
        e = 0u;
        part = 0u;
        const uint rem_tok = p.count - group * W;
        used = min(rem_tok, W);
        if constexpr (W == 1u) {
            slot0 = p.first + group;
            xoff0 = slot0 * p.w.n;
        } else if (tid < W) {
            const uint sl_k = p.first + group * W + min(tid, used - 1u);
            s_slots[tid] = sl_k;
            s_xoff[tid] = sl_k * p.w.n;
        }
    }
    if constexpr (W > 1u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint im = e * p.w.n_part + part;
    device const int *d = desc_buf + p.w.desc + ulong(im) * 8;
    const int kind = d[0];
    const uint bits = uint(d[1]);
    const uint word_off = uint(d[2]);
    const uint lut_off = uint(d[3]);
    const uint ca0 = uint(d[4]), ca1 = uint(d[5]);
    const int gamma_mode = d[6];
    constant half *lut_ptr = lut_all + lut_off;

    float acc[W];
    for (uint k = 0; k < W; k++) acc[k] = 0.0f;

    const uint row = a * 16u + row_in;
    device const uint *cw = (device const uint *)(gguf + p.w.codes) + (word_off >> 1);
    device const half *g_row = (device const half *)(gguf + p.w.gamma) + ulong(im) * (mb + nb);
    const uint c_base = mb + nb - 1u - a;
    device const float *xbase = act + p.xr + ci;
    device const float *x0 = xbase + xoff0;
    const bool has_rbs = !p.is_moe && p.w.rbs != 0u;
    const uint rbs_step = has_rbs ? ((p.w.n / p.w.rbs_groups) >> 4) : 1u;
    const float inv_rbs_step = has_rbs ? (1.0f / float(rbs_step)) : 0.0f;
    device const float *rbr = has_rbs ? (f + p.w.rbs + row) : nullptr;

#define MAJORANA_ACC4(w4, gs, b, half_idx)                                                        \
    do {                                                                                          \
        const float4 ws = (w4) * (gs);                                                            \
        if constexpr (W == 1u) {                                                                  \
            const float4 vx = ((device const float4 *)(x0 + 16u * (b)))[half_idx];                \
            float a0_ = fma(ws.x, vx.x, acc[0]);                                                  \
            a0_ = fma(ws.y, vx.y, a0_);                                                           \
            a0_ = fma(ws.z, vx.z, a0_);                                                           \
            acc[0] = fma(ws.w, vx.w, a0_);                                                        \
        } else {                                                                                  \
            device const float *xb = xbase + 16u * (b);                                           \
            for (uint k = 0; k < W; k++) {                                                        \
                const float4 vx = ((device const float4 *)(xb + s_xoff[k]))[half_idx];            \
                float ak = fma(ws.x, vx.x, acc[k]);                                               \
                ak = fma(ws.y, vx.y, ak);                                                         \
                ak = fma(ws.z, vx.z, ak);                                                         \
                acc[k] = fma(ws.w, vx.w, ak);                                                     \
            }                                                                                     \
        }                                                                                         \
    } while (0)

#define MAJORANA_LOAD_GS(gs, b)                                                                   \
    float gs = float(g_row[(gamma_mode == 1) ? (b) : ((a + (b) < nb) ? (c_base - (b)) : (c_base - 1u - (b)))]); \
    if (has_rbs) {                                                                                \
        const uint g_idx = uint((float(b) + 0.5f) * inv_rbs_step);                                \
        gs *= rbr[ulong(g_idx) * p.w.m];                                                          \
    }

    if (kind == MAJORANA_KIND_VHASH) {
        const uint W32 = 2u * bits;
        const uint pb = 2u * lane * bits;
        const uint j0 = pb >> 5;
        const uint j1 = (j0 + 1u == W32) ? 0u : (j0 + 1u);
        const uint o = pb & 31u;
        const uint sh1 = 16u - bits;
        device const uint *tw = cw + ulong(a) * nb * W32 + lane;
        uint vn = (sgitg < nb && lane < W32) ? tw[ulong(sgitg) * W32] : 0u;
        for (uint b = sgitg; b < nb; b += 4u) {
            uint v = vn;
            if (b + 4u < nb && lane < W32) vn = tw[ulong(b + 4u) * W32];
            v = (v << 16) | (v >> 16);
            const uint hi = simd_shuffle(v, ushort(j0));
            const uint lo = simd_shuffle(v, ushort(j1));
            const uint A = majorana_win(hi, lo, o);
            MAJORANA_LOAD_GS(gs, b);
            const uint s0 = A >> 16;
            const uint m00 = s0 * ca0, m01 = s0 * ca1;
            const float4 wa = float4(
                float(lut_ptr[(m00 >> 16) & 255u]), float(lut_ptr[m00 >> 24]),
                float(lut_ptr[(m01 >> 16) & 255u]), float(lut_ptr[m01 >> 24]));
            MAJORANA_ACC4(wa, gs, b, 0);
            const uint s1 = uint(ushort(A >> sh1));
            const uint m10 = s1 * ca0, m11 = s1 * ca1;
            const float4 wb = float4(
                float(lut_ptr[(m10 >> 16) & 255u]), float(lut_ptr[m10 >> 24]),
                float(lut_ptr[(m11 >> 16) & 255u]), float(lut_ptr[m11 >> 24]));
            MAJORANA_ACC4(wb, gs, b, 1);
        }
    } else if (kind == MAJORANA_KIND_HASH) {
        const uint W32 = 8u * bits;
        const uint pb = 8u * lane * bits;
        const uint j0 = pb >> 5;
        const uint j1 = (j0 + 1u == W32) ? 0u : (j0 + 1u);
        const uint o = pb & 31u;
        const ushort ca0s = ushort(ca0), ca1s = ushort(ca1);
        device const uint *tw = cw + ulong(a) * nb * W32 + lane;
        uint vn = (sgitg < nb && lane < W32) ? tw[ulong(sgitg) * W32] : 0u;
        for (uint b = sgitg; b < nb; b += 4u) {
            uint v = vn;
            if (b + 4u < nb && lane < W32) vn = tw[ulong(b + 4u) * W32];
            v = (v << 16) | (v >> 16);
            const uint hi = simd_shuffle(v, ushort(j0));
            const uint lo = simd_shuffle(v, ushort(j1));
            const uint A = majorana_win(hi, lo, o);
            const uint M = (A << 16) | ((lo << o) >> 16);
            MAJORANA_LOAD_GS(gs, b);
            const float4 wa = majorana_hash4_rt(A, M, bits, 0u, ca0s, ca1s, lut_ptr);
            MAJORANA_ACC4(wa, gs, b, 0);
            const float4 wb = majorana_hash4_rt(A, M, bits, 1u, ca0s, ca1s, lut_ptr);
            MAJORANA_ACC4(wb, gs, b, 1);
        }
    } else {
        device const uchar *q8 = (device const uchar *)cw;
        device const uchar *sc_ptr = q8 + (ulong(p.w.m) * p.w.n) / 2u;
        const ulong rb = ulong(row) * p.w.n;
        for (uint b = sgitg; b < nb; b += 4u) {
            const ulong c = rb + ulong(b) * 16u + ci;
            const uint qv = *(device const uint *)(q8 + (c >> 1));
            const float sb = majorana_e4m3(sc_ptr[c >> 4]);
            float w[8];
            for (uint j = 0; j < 8u; j++) {
                const uint nib = (qv >> (4u * j)) & 15u;
                w[j] = (nib & 8u) ? -MAJORANA_E2M1[nib & 7u] : MAJORANA_E2M1[nib & 7u];
            }
            const float4 wa = float4(w[0], w[1], w[2], w[3]);
            MAJORANA_ACC4(wa, sb, b, 0);
            const float4 wb = float4(w[4], w[5], w[6], w[7]);
            MAJORANA_ACC4(wb, sb, b, 1);
        }
    }
#undef MAJORANA_LOAD_GS
#undef MAJORANA_ACC4

    for (uint k = 0; k < W; k++) {
        acc[k] += simd_shuffle_xor(acc[k], 1);
        if ((lane & 1u) == 0u) partial[(sgitg * 16u + row_in) * W + k] = acc[k];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgitg != 0u || (lane & 1u) != 0u) return;

    float post = 1.0f;
    if (p.w.rot_out <= 1u) {
        post = f[p.w.scale + im];
        if (kind != MAJORANA_KIND_NVFP4) {
            device const uchar *sv = gguf + p.w.signs + ulong(im) * ((p.w.n + p.w.m) / 8u) + (p.w.n / 8u);
            post *= majorana_sign(sv, row);
        }
        if (p.w.io_scale) {
            post *= f[p.w.io_scale + ulong(e) * (p.w.n + p.w.n_part * p.w.m) + p.w.n + ulong(part) * p.w.m + row];
        }
        if (p.w.head_rs) post *= f[p.w.head_rs + row];
    }

    for (uint k = 0; k < W; k++) {
        if (k >= used) break;
        float sum = 0.0f;
        for (uint s = 0; s < 4u; s++) sum += partial[(s * 16u + row_in) * W + k];
        const uint sl_k = (W == 1u) ? slot0 : s_slots[k];
        const ulong dst_idx = ulong(sl_k * p.w.n_part + part) * p.w.m + row;
        if (p.w.rot_out <= 1u) {
            act[p.out + dst_idx] = sum * post;
        } else {
            act[p.z + dst_idx] = sum;
        }
    }
}

/// Wide dense-only HASH matmul (`W` in {4, 8, 16}, `R = 2` strips/TG) with cooperative coalesced SMEM `sx[4][4][W]`.
/// Reuses `partial` (`4 * 16 * W * 4` bytes == `4 * 4 * W` float4s) so total SMEM stays <= 4 KB at W=16; bit-identical to W=1.
template <uint W, int B0, uint R>
inline void majorana_hash_dense_wide_impl(
    device const uchar *gguf,
    constant half *lut_all,
    device float *act,
    device const float *f,
    device const int *desc_buf,
    constant MajoranaMm &p,
    uint bid,
    uint tid,
    threadgroup float *partial)
{
    threadgroup float4 *sx = (threadgroup float4 *)partial;

    const uint sgitg = tid >> 5, lane = tid & 31u;
    const uint row_in = lane >> 1, ci4 = (lane & 1u) * 2u;
    const uint mb = p.w.m >> 4, nb = p.w.n >> 4;
    const uint mb_r = (mb + R - 1u) / R;
    const uint group = bid / mb_r, a0 = (bid % mb_r) * R;
    const uint used = min(p.count - group * W, W);

    device const int *d = desc_buf + p.w.desc;
    const uint word_off = uint(d[2]);
    const uint lut_off = uint(d[3]);
    const ushort ca0s = ushort(uint(d[4])), ca1s = ushort(uint(d[5]));
    const int gamma_mode = d[6];
    constant half *lut_ptr = lut_all + lut_off;

    float acc[R][W];
    for (uint r = 0u; r < R; r++) {
        for (uint k = 0u; k < W; k++) acc[r][k] = 0.0f;
    }

    constexpr uint W32 = 8u * uint(B0);
    const uint pb = 8u * lane * uint(B0);
    const uint j0 = pb >> 5;
    const uint j1 = (j0 + 1u == W32) ? 0u : (j0 + 1u);
    const uint o = pb & 31u;
    device const uint *cw = (device const uint *)(gguf + p.w.codes) + (word_off >> 1);
    device const half *g_row = (device const half *)(gguf + p.w.gamma);
    const ulong strip_stride = ulong(nb) * W32;

    const bool has_rbs = p.w.rbs != 0u;
    const uint rbs_step = has_rbs ? ((p.w.n / p.w.rbs_groups) >> 4) : 1u;
    const float inv_rbs_step = has_rbs ? (1.0f / float(rbs_step)) : 0.0f;

    uint a_idx[R];
    device const uint *tw_r[R];
    device const float *rbr_r[R];
    for (uint r = 0u; r < R; r++) {
        a_idx[r] = min(a0 + r, mb - 1u);
        tw_r[r] = cw + ulong(a_idx[r]) * strip_stride + lane;
        rbr_r[r] = has_rbs ? (f + p.w.rbs + a_idx[r] * 16u + row_in) : nullptr;
    }

    const uint col4 = tid & 15u;
    const uint t_ld = col4 >> 2;
    const uint j_ld = col4 & 3u;
    const uint k_ld = tid >> 4;
    const uint x_stride4 = p.w.n >> 2;
    device const float4 *x_base4 = (device const float4 *)(act + p.xr) + ulong(p.first + group * W) * x_stride4;

    constexpr uint CHUNK_T = (W == 16u) ? 8u : 4u;
    for (uint b_base = 0u; b_base < nb; b_base += CHUNK_T) {
        if constexpr (W == 4u) {
            if (k_ld < 4u) {
                const bool valid_t = (b_base + t_ld) < nb;
                const uint kk = min(k_ld, used - 1u);
                sx[(t_ld * 4u + j_ld) * W + k_ld] = valid_t ? x_base4[ulong(kk) * x_stride4 + b_base * 4u + col4] : float4(0.0f);
            }
        } else if constexpr (W == 8u) {
            const bool valid_t = (b_base + t_ld) < nb;
            const uint kk = min(k_ld, used - 1u);
            sx[(t_ld * 4u + j_ld) * W + k_ld] = valid_t ? x_base4[ulong(kk) * x_stride4 + b_base * 4u + col4] : float4(0.0f);
        } else {
            const uint kk0 = min(k_ld, used - 1u);
            const uint kk1 = min(k_ld + 8u, used - 1u);
            const ulong xo0 = ulong(kk0) * x_stride4, xo1 = ulong(kk1) * x_stride4;
            for (uint tc = 0u; tc < 2u; tc++) {
                const uint tb = b_base + tc * 4u;
                const bool valid_t = (tb + t_ld) < nb;
                const uint sx_t = tc * 4u + t_ld;
                sx[(sx_t * 4u + j_ld) * W + k_ld] = valid_t ? x_base4[xo0 + tb * 4u + col4] : float4(0.0f);
                sx[(sx_t * 4u + j_ld) * W + k_ld + 8u] = valid_t ? x_base4[xo1 + tb * 4u + col4] : float4(0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint tc = 0u; tc < CHUNK_T / 4u; tc++) {
            const uint b = b_base + tc * 4u + sgitg;
            const uint sx_t = tc * 4u + sgitg;
            if (b < nb) {
                const uint g_idx = has_rbs ? uint((float(b) + 0.5f) * inv_rbs_step) : 0u;
                uint A_r[R], M_r[R];
                float gs_r[R];
                for (uint r = 0u; r < R; r++) {
                    uint v = (B0 == 4 || lane < W32) ? tw_r[r][ulong(b) * W32] : 0u;
                    v = (v << 16) | (v >> 16);
                    if constexpr (B0 == 4) {
                        const uint lo = simd_shuffle(v, ushort((lane + 1u) & 31u));
                        A_r[r] = v;
                        M_r[r] = (v << 16) | (lo >> 16);
                    } else if constexpr (B0 == 2) {
                        const uint hi = simd_shuffle(v, ushort(j0));
                        const uint lo = simd_shuffle(v, ushort(j1));
                        A_r[r] = ((lane & 1u) == 0u) ? hi : ((hi << 16) | (lo >> 16));
                        M_r[r] = 0u;
                    } else {
                        const uint hi = simd_shuffle(v, ushort(j0));
                        const uint lo = simd_shuffle(v, ushort(j1));
                        A_r[r] = majorana_win(hi, lo, o);
                        M_r[r] = (B0 > 2) ? ((A_r[r] << 16) | ((lo << o) >> 16)) : 0u;
                    }
                    const uint a = a_idx[r];
                    const uint c_base = mb + nb - 1u - a;
                    float gs = float(g_row[(gamma_mode == 1) ? b : (c_base - b - uint(a + b >= nb))]);
                    if (has_rbs) gs *= rbr_r[r][ulong(g_idx) * p.w.m];
                    gs_r[r] = gs;
                }
                float4 ws_r[R];
                for (uint r = 0u; r < R; r++) {
                    ws_r[r] = majorana_hash4<B0, 0>(A_r[r], 0u, ca0s, ca1s, lut_ptr) * gs_r[r];
                }
                for (uint k = 0u; k < W; k++) {
                    const float4 vx = sx[(sx_t * 4u + ci4) * W + k];
                    for (uint r = 0u; r < R; r++) {
                        float ak = fma(ws_r[r].x, vx.x, acc[r][k]);
                        ak = fma(ws_r[r].y, vx.y, ak);
                        ak = fma(ws_r[r].z, vx.z, ak);
                        acc[r][k] = fma(ws_r[r].w, vx.w, ak);
                    }
                }
                for (uint r = 0u; r < R; r++) {
                    ws_r[r] = majorana_hash4<B0, 1>(A_r[r], M_r[r], ca0s, ca1s, lut_ptr) * gs_r[r];
                }
                for (uint k = 0u; k < W; k++) {
                    const float4 vx = sx[(sx_t * 4u + ci4 + 1u) * W + k];
                    for (uint r = 0u; r < R; r++) {
                        float ak = fma(ws_r[r].x, vx.x, acc[r][k]);
                        ak = fma(ws_r[r].y, vx.y, ak);
                        ak = fma(ws_r[r].z, vx.z, ak);
                        acc[r][k] = fma(ws_r[r].w, vx.w, ak);
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint base_tok = p.first + group * W;
    for (uint r = 0u; r < R; r++) {
        if (r > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k = 0u; k < W; k++) {
            float v = acc[r][k] + simd_shuffle_xor(acc[r][k], 1);
            if ((lane & 1u) == 0u) partial[(sgitg * 16u + row_in) * W + k] = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint a_cur = a0 + r;
        if (sgitg == 0u && (lane & 1u) == 0u && a_cur < mb) {
            const uint row = a_cur * 16u + row_in;
            float post = 1.0f;
            if (p.w.rot_out <= 1u) {
                post = f[p.w.scale];
                device const uchar *sv = gguf + p.w.signs + (p.w.n / 8u);
                post *= majorana_sign(sv, row);
                if (p.w.io_scale) post *= f[p.w.io_scale + p.w.n + row];
                if (p.w.head_rs) post *= f[p.w.head_rs + row];
            }
            for (uint k = 0u; k < used; k++) {
                float sum = 0.0f;
                for (uint s = 0u; s < 4u; s++) sum += partial[(s * 16u + row_in) * W + k];
                const ulong dst_idx = ulong(base_tok + k) * p.w.m + row;
                if (p.w.rot_out <= 1u) {
                    act[p.out + dst_idx] = sum * post;
                } else {
                    act[p.z + dst_idx] = sum;
                }
            }
        }
    }
}

/// Wide MoE-only VHASH kernel (`W` in {4, 8, 16}, `R = 2` strips/TG) with cooperative coalesced SMEM `sx[4][4][W]`.
template <uint W, uint R>
inline void majorana_vhash_moe_wide_impl(
    device const uchar *gguf,
    constant half *lut_all,
    device float *act,
    device const Route &route,
    device const int *desc_buf,
    constant MajoranaMm &p,
    uint bid,
    uint tid,
    threadgroup float *partial,
    threadgroup uint *s_slots,
    threadgroup uint *s_xoff4)
{
    threadgroup float4 *sx = (threadgroup float4 *)partial;

    const uint sgitg = tid >> 5, lane = tid & 31u;
    const uint row_in = lane >> 1, ci4 = (lane & 1u) * 2u;
    const uint mb = p.w.m >> 4, nb = p.w.n >> 4;
    const uint mb_r = mb / R;
    const uint task_idx = bid / mb_r, a0 = (bid % mb_r) * R;
    const uint part = p.count;
    const uint flat = p.first * WIDTHS + WIDTH_INDEX;
    const uint task = (&route.tasks[0][0][0][0])[flat * EXPERTS + task_idx];
    const uint used = (task >> 20) + 1u;
    const uint first = (task >> 8) & 0xFFFu;
    const uint e = task & 255u;

    if (tid < W) {
        const uint sl_k = route.users[first + min(tid, used - 1u)];
        s_slots[tid] = sl_k;
        s_xoff4[tid] = ((sl_k * p.w.n_part + part) * p.w.n) >> 2;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint im = e * p.w.n_part + part;
    device const int *d = desc_buf + p.w.desc + ulong(im) * 8;
    const uint bits = uint(d[1]);
    const uint word_off = uint(d[2]);
    const uint lut_off = uint(d[3]);
    const uint ca0 = uint(d[4]), ca1 = uint(d[5]);
    const int gamma_mode = d[6];
    constant half *lut_ptr = lut_all + lut_off;

    float acc[R][W];
    for (uint r = 0u; r < R; r++) {
        for (uint k = 0u; k < W; k++) acc[r][k] = 0.0f;
    }

    const uint W32 = 2u * bits;
    const uint pb = 2u * lane * bits;
    const uint j0 = pb >> 5;
    const uint j1 = (j0 + 1u == W32) ? 0u : (j0 + 1u);
    const uint o = pb & 31u;
    const uint sh1 = 16u - bits;
    device const uint *cw = (device const uint *)(gguf + p.w.codes) + (word_off >> 1);
    device const half *g_row = (device const half *)(gguf + p.w.gamma) + ulong(im) * (mb + nb);
    const ulong strip_stride = ulong(nb) * W32;

    device const uint *tw_r[R];
    for (uint r = 0u; r < R; r++) tw_r[r] = cw + ulong(a0 + r) * strip_stride + lane;

    const uint col4 = tid & 15u;
    const uint t_ld = col4 >> 2;
    const uint j_ld = col4 & 3u;
    const uint k_ld = tid >> 4;
    device const float4 *x_base4 = (device const float4 *)(act + p.xr);

    constexpr uint CHUNK_T = (W == 16u) ? 8u : 4u;
    for (uint b_base = 0u; b_base < nb; b_base += CHUNK_T) {
        if constexpr (W == 4u) {
            if (k_ld < 4u) {
                const bool valid_t = (b_base + t_ld) < nb;
                sx[(t_ld * 4u + j_ld) * W + k_ld] = valid_t ? x_base4[ulong(s_xoff4[k_ld]) + b_base * 4u + col4] : float4(0.0f);
            }
        } else if constexpr (W == 8u) {
            const bool valid_t = (b_base + t_ld) < nb;
            sx[(t_ld * 4u + j_ld) * W + k_ld] = valid_t ? x_base4[ulong(s_xoff4[k_ld]) + b_base * 4u + col4] : float4(0.0f);
        } else {
            const ulong xo0 = ulong(s_xoff4[k_ld]), xo1 = ulong(s_xoff4[k_ld + 8u]);
            for (uint tc = 0u; tc < 2u; tc++) {
                const uint tb = b_base + tc * 4u;
                const bool valid_t = (tb + t_ld) < nb;
                const uint sx_t = tc * 4u + t_ld;
                sx[(sx_t * 4u + j_ld) * W + k_ld] = valid_t ? x_base4[xo0 + tb * 4u + col4] : float4(0.0f);
                sx[(sx_t * 4u + j_ld) * W + k_ld + 8u] = valid_t ? x_base4[xo1 + tb * 4u + col4] : float4(0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint tc = 0u; tc < CHUNK_T / 4u; tc++) {
            const uint b = b_base + tc * 4u + sgitg;
            const uint sx_t = tc * 4u + sgitg;
            if (b < nb) {
                uint A_r[R];
                float gs_r[R];
                for (uint r = 0u; r < R; r++) {
                    uint v = (lane < W32) ? tw_r[r][ulong(b) * W32] : 0u;
                    v = (v << 16) | (v >> 16);
                    const uint hi = simd_shuffle(v, ushort(j0));
                    const uint lo = simd_shuffle(v, ushort(j1));
                    A_r[r] = majorana_win(hi, lo, o);
                    const uint a = a0 + r;
                    const uint c_base = mb + nb - 1u - a;
                    gs_r[r] = float(g_row[(gamma_mode == 1) ? b : (c_base - b - uint(a + b >= nb))]);
                }
                float4 ws_r[R];
                for (uint r = 0u; r < R; r++) {
                    const uint s0 = A_r[r] >> 16;
                    const uint m00 = s0 * ca0, m01 = s0 * ca1;
                    ws_r[r] = float4(
                        float(lut_ptr[(m00 >> 16) & 255u]), float(lut_ptr[m00 >> 24]),
                        float(lut_ptr[(m01 >> 16) & 255u]), float(lut_ptr[m01 >> 24])) * gs_r[r];
                }
                for (uint k = 0u; k < W; k++) {
                    const float4 vx = sx[(sx_t * 4u + ci4) * W + k];
                    for (uint r = 0u; r < R; r++) {
                        float ak = fma(ws_r[r].x, vx.x, acc[r][k]);
                        ak = fma(ws_r[r].y, vx.y, ak);
                        ak = fma(ws_r[r].z, vx.z, ak);
                        acc[r][k] = fma(ws_r[r].w, vx.w, ak);
                    }
                }
                for (uint r = 0u; r < R; r++) {
                    const uint s1 = uint(ushort(A_r[r] >> sh1));
                    const uint m10 = s1 * ca0, m11 = s1 * ca1;
                    ws_r[r] = float4(
                        float(lut_ptr[(m10 >> 16) & 255u]), float(lut_ptr[m10 >> 24]),
                        float(lut_ptr[(m11 >> 16) & 255u]), float(lut_ptr[m11 >> 24])) * gs_r[r];
                }
                for (uint k = 0u; k < W; k++) {
                    const float4 vx = sx[(sx_t * 4u + ci4 + 1u) * W + k];
                    for (uint r = 0u; r < R; r++) {
                        float ak = fma(ws_r[r].x, vx.x, acc[r][k]);
                        ak = fma(ws_r[r].y, vx.y, ak);
                        ak = fma(ws_r[r].z, vx.z, ak);
                        acc[r][k] = fma(ws_r[r].w, vx.w, ak);
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint r = 0u; r < R; r++) {
        if (r > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k = 0u; k < W; k++) {
            float v = acc[r][k] + simd_shuffle_xor(acc[r][k], 1);
            if ((lane & 1u) == 0u) partial[(sgitg * 16u + row_in) * W + k] = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgitg == 0u && (lane & 1u) == 0u) {
            const uint row = (a0 + r) * 16u + row_in;
            for (uint k = 0u; k < used; k++) {
                float sum = 0.0f;
                for (uint s = 0u; s < 4u; s++) sum += partial[(s * 16u + row_in) * W + k];
                act[p.z + ulong(s_slots[k] * p.w.n_part + part) * p.w.m + row] = sum;
            }
        }
    }
}

/// Wide MoE-only 2-bit HASH kernel (`W` in {4, 8, 16}, `R = 2` strips/TG) with cooperative coalesced SMEM `sx[4][4][W]`.
template <uint W, uint R>
inline void majorana_hash2_moe_wide_impl(
    device const uchar *gguf,
    constant half *lut_all,
    device float *act,
    device const Route &route,
    device const int *desc_buf,
    constant MajoranaMm &p,
    uint bid,
    uint tid,
    threadgroup float *partial,
    threadgroup uint *s_slots,
    threadgroup uint *s_xoff4)
{
    threadgroup float4 *sx = (threadgroup float4 *)partial;

    const uint sgitg = tid >> 5, lane = tid & 31u;
    const uint row_in = lane >> 1, ci4 = (lane & 1u) * 2u;
    const uint mb = p.w.m >> 4, nb = p.w.n >> 4;
    const uint mb_r = mb / R;
    const uint task_idx = bid / mb_r, a0 = (bid % mb_r) * R;
    const uint part = p.count;
    const uint flat = p.first * WIDTHS + WIDTH_INDEX;
    const uint task = (&route.tasks[0][0][0][0])[flat * EXPERTS + task_idx];
    const uint used = (task >> 20) + 1u;
    const uint first = (task >> 8) & 0xFFFu;
    const uint e = task & 255u;

    if (tid < W) {
        const uint sl_k = route.users[first + min(tid, used - 1u)];
        s_slots[tid] = sl_k;
        s_xoff4[tid] = ((sl_k * p.w.n_part + part) * p.w.n) >> 2;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint im = e * p.w.n_part + part;
    device const int *d = desc_buf + p.w.desc + ulong(im) * 8;
    const uint word_off = uint(d[2]);
    const uint lut_off = uint(d[3]);
    const ushort ca0s = ushort(uint(d[4])), ca1s = ushort(uint(d[5]));
    const int gamma_mode = d[6];
    constant half *lut_ptr = lut_all + lut_off;

    float acc[R][W];
    for (uint r = 0u; r < R; r++) {
        for (uint k = 0u; k < W; k++) acc[r][k] = 0.0f;
    }

    constexpr uint W32 = 16u;
    const uint j0 = lane >> 1;
    const uint j1 = (j0 + 1u) & 15u;
    device const uint *cw = (device const uint *)(gguf + p.w.codes) + (word_off >> 1);
    device const half *g_row = (device const half *)(gguf + p.w.gamma) + ulong(im) * (mb + nb);
    const ulong strip_stride = ulong(nb) * W32;

    device const uint *tw_r[R];
    for (uint r = 0u; r < R; r++) tw_r[r] = cw + ulong(a0 + r) * strip_stride + lane;

    const uint col4 = tid & 15u;
    const uint t_ld = col4 >> 2;
    const uint j_ld = col4 & 3u;
    const uint k_ld = tid >> 4;
    device const float4 *x_base4 = (device const float4 *)(act + p.xr);

    constexpr uint CHUNK_T = (W == 16u) ? 8u : 4u;
    for (uint b_base = 0u; b_base < nb; b_base += CHUNK_T) {
        if constexpr (W == 4u) {
            if (k_ld < 4u) {
                const bool valid_t = (b_base + t_ld) < nb;
                sx[(t_ld * 4u + j_ld) * W + k_ld] = valid_t ? x_base4[ulong(s_xoff4[k_ld]) + b_base * 4u + col4] : float4(0.0f);
            }
        } else if constexpr (W == 8u) {
            const bool valid_t = (b_base + t_ld) < nb;
            sx[(t_ld * 4u + j_ld) * W + k_ld] = valid_t ? x_base4[ulong(s_xoff4[k_ld]) + b_base * 4u + col4] : float4(0.0f);
        } else {
            const ulong xo0 = ulong(s_xoff4[k_ld]), xo1 = ulong(s_xoff4[k_ld + 8u]);
            for (uint tc = 0u; tc < 2u; tc++) {
                const uint tb = b_base + tc * 4u;
                const bool valid_t = (tb + t_ld) < nb;
                const uint sx_t = tc * 4u + t_ld;
                sx[(sx_t * 4u + j_ld) * W + k_ld] = valid_t ? x_base4[xo0 + tb * 4u + col4] : float4(0.0f);
                sx[(sx_t * 4u + j_ld) * W + k_ld + 8u] = valid_t ? x_base4[xo1 + tb * 4u + col4] : float4(0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint tc = 0u; tc < CHUNK_T / 4u; tc++) {
            const uint b = b_base + tc * 4u + sgitg;
            const uint sx_t = tc * 4u + sgitg;
            if (b < nb) {
                uint A_r[R];
                float gs_r[R];
                for (uint r = 0u; r < R; r++) {
                    uint v = (lane < W32) ? tw_r[r][ulong(b) * W32] : 0u;
                    v = (v << 16) | (v >> 16);
                    const uint hi = simd_shuffle(v, ushort(j0));
                    const uint lo = simd_shuffle(v, ushort(j1));
                    A_r[r] = ((lane & 1u) == 0u) ? hi : ((hi << 16) | (lo >> 16));
                    const uint a = a0 + r;
                    const uint c_base = mb + nb - 1u - a;
                    gs_r[r] = float(g_row[(gamma_mode == 1) ? b : (c_base - b - uint(a + b >= nb))]);
                }
                float4 ws_r[R];
                for (uint r = 0u; r < R; r++) {
                    ws_r[r] = majorana_hash4<2, 0>(A_r[r], 0u, ca0s, ca1s, lut_ptr) * gs_r[r];
                }
                for (uint k = 0u; k < W; k++) {
                    const float4 vx = sx[(sx_t * 4u + ci4) * W + k];
                    for (uint r = 0u; r < R; r++) {
                        float ak = fma(ws_r[r].x, vx.x, acc[r][k]);
                        ak = fma(ws_r[r].y, vx.y, ak);
                        ak = fma(ws_r[r].z, vx.z, ak);
                        acc[r][k] = fma(ws_r[r].w, vx.w, ak);
                    }
                }
                for (uint r = 0u; r < R; r++) {
                    ws_r[r] = majorana_hash4<2, 1>(A_r[r], 0u, ca0s, ca1s, lut_ptr) * gs_r[r];
                }
                for (uint k = 0u; k < W; k++) {
                    const float4 vx = sx[(sx_t * 4u + ci4 + 1u) * W + k];
                    for (uint r = 0u; r < R; r++) {
                        float ak = fma(ws_r[r].x, vx.x, acc[r][k]);
                        ak = fma(ws_r[r].y, vx.y, ak);
                        ak = fma(ws_r[r].z, vx.z, ak);
                        acc[r][k] = fma(ws_r[r].w, vx.w, ak);
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint r = 0u; r < R; r++) {
        if (r > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k = 0u; k < W; k++) {
            float v = acc[r][k] + simd_shuffle_xor(acc[r][k], 1);
            if ((lane & 1u) == 0u) partial[(sgitg * 16u + row_in) * W + k] = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgitg == 0u && (lane & 1u) == 0u) {
            const uint row = (a0 + r) * 16u + row_in;
            for (uint k = 0u; k < used; k++) {
                float sum = 0.0f;
                for (uint s = 0u; s < 4u; s++) sum += partial[(s * 16u + row_in) * W + k];
                act[p.z + ulong(s_slots[k] * p.w.n_part + part) * p.w.m + row] = sum;
            }
        }
    }
}

/// Lean MoE-only VHASH kernel (bucket 0, 3, or 6).
kernel void majorana_vhash_moe(
    device const uchar *gguf [[buffer(0)]],
    constant half *lut_all [[buffer(4)]],
    device float *act [[buffer(8)]],
    device const Route &route [[buffer(13)]],
    device const int *desc_buf [[buffer(14)]],
    constant MajoranaMm &p [[buffer(15)]],
    threadgroup float *partial [[threadgroup(0)]],
    uint bid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup uint s_slots[MAX_WIDTH];
    threadgroup uint s_xoff[MAX_WIDTH];
    if (WIDTH == 1u) {
        majorana_vhash_moe_impl<1u>(gguf, lut_all, act, route, desc_buf, p, bid, tid, partial, s_slots, s_xoff);
    } else if (WIDTH == 2u) {
        majorana_vhash_moe_impl<2u>(gguf, lut_all, act, route, desc_buf, p, bid, tid, partial, s_slots, s_xoff);
    } else if (WIDTH == 4u) {
        majorana_vhash_moe_impl<4u>(gguf, lut_all, act, route, desc_buf, p, bid, tid, partial, s_slots, s_xoff);
    } else if (WIDTH == 8u) {
        majorana_vhash_moe_wide_impl<8u, 2u>(gguf, lut_all, act, route, desc_buf, p, bid, tid, partial, s_slots, s_xoff);
    } else {
        majorana_vhash_moe_wide_impl<16u, 1u>(gguf, lut_all, act, route, desc_buf, p, bid, tid, partial, s_slots, s_xoff);
    }
}

/// Lean MoE-only 2-bit HASH kernel (bucket 1, 4, or 7).
kernel void majorana_hash2_moe(
    device const uchar *gguf [[buffer(0)]],
    constant half *lut_all [[buffer(4)]],
    device float *act [[buffer(8)]],
    device const Route &route [[buffer(13)]],
    device const int *desc_buf [[buffer(14)]],
    constant MajoranaMm &p [[buffer(15)]],
    threadgroup float *partial [[threadgroup(0)]],
    uint bid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup uint s_slots[MAX_WIDTH];
    threadgroup uint s_xoff[MAX_WIDTH];
    if (WIDTH == 1u) {
        majorana_hash2_moe_impl<1u>(gguf, lut_all, act, route, desc_buf, p, bid, tid, partial, s_slots, s_xoff);
    } else if (WIDTH == 2u) {
        majorana_hash2_moe_impl<2u>(gguf, lut_all, act, route, desc_buf, p, bid, tid, partial, s_slots, s_xoff);
    } else if (WIDTH == 4u) {
        majorana_hash2_moe_impl<4u>(gguf, lut_all, act, route, desc_buf, p, bid, tid, partial, s_slots, s_xoff);
    } else if (WIDTH == 8u) {
        majorana_hash2_moe_wide_impl<8u, 2u>(gguf, lut_all, act, route, desc_buf, p, bid, tid, partial, s_slots, s_xoff);
    } else {
        majorana_hash2_moe_wide_impl<16u, 1u>(gguf, lut_all, act, route, desc_buf, p, bid, tid, partial, s_slots, s_xoff);
    }
}

/// Mixed HASH/VHASH/NVFP4 Majorana trellis matmul (bucket 2, 5, or 8 for MoE, or generic dense fallback).
kernel void majorana_trellis_mm(
    device const uchar *gguf [[buffer(0)]],
    constant half *lut_all [[buffer(4)]],
    device float *act [[buffer(8)]],
    device const float *f [[buffer(10)]],
    device const Route &route [[buffer(13)]],
    device const int *desc_buf [[buffer(14)]],
    constant MajoranaMm &p [[buffer(15)]],
    threadgroup float *partial [[threadgroup(0)]],
    uint bid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup uint s_slots[MAX_WIDTH];
    threadgroup uint s_xoff[MAX_WIDTH];
    if (WIDTH == 1u) {
        majorana_mm_impl<1u>(gguf, lut_all, act, f, route, desc_buf, p, bid, tid, partial, s_slots, s_xoff);
    } else if (WIDTH == 2u) {
        majorana_mm_impl<2u>(gguf, lut_all, act, f, route, desc_buf, p, bid, tid, partial, s_slots, s_xoff);
    } else if (WIDTH == 4u) {
        majorana_mm_impl<4u>(gguf, lut_all, act, f, route, desc_buf, p, bid, tid, partial, s_slots, s_xoff);
    } else if (WIDTH == 8u) {
        majorana_mm_impl<8u>(gguf, lut_all, act, f, route, desc_buf, p, bid, tid, partial, s_slots, s_xoff);
    } else {
        majorana_mm_impl<16u>(gguf, lut_all, act, f, route, desc_buf, p, bid, tid, partial, s_slots, s_xoff);
    }
}

template <int B0>
inline void majorana_hash_dispatch(
    device const uchar *gguf,
    constant half *lut_all,
    device float *act,
    device const float *f,
    device const int *desc_buf,
    constant MajoranaMm &p,
    uint bid,
    uint tid,
    threadgroup float *partial)
{
    if (WIDTH == 1u) {
        majorana_hash_dense_impl<1u, B0>(gguf, lut_all, act, f, desc_buf, p, bid, tid, partial);
    } else if (WIDTH == 2u) {
        majorana_hash_dense_impl<2u, B0>(gguf, lut_all, act, f, desc_buf, p, bid, tid, partial);
    } else if (WIDTH == 4u) {
        majorana_hash_dense_impl<4u, B0>(gguf, lut_all, act, f, desc_buf, p, bid, tid, partial);
    } else if (WIDTH == 8u) {
        majorana_hash_dense_impl<8u, B0>(gguf, lut_all, act, f, desc_buf, p, bid, tid, partial);
    } else {
        majorana_hash_dense_wide_impl<16u, B0, 1u>(gguf, lut_all, act, f, desc_buf, p, bid, tid, partial);
    }
}

/// Bit-width-specialized dense HASH-only Majorana trellis matmul (`BITS` in 1..4 via function constant).
kernel void majorana_hash_mm(
    device const uchar *gguf [[buffer(0)]],
    constant half *lut_all [[buffer(4)]],
    device float *act [[buffer(8)]],
    device const float *f [[buffer(10)]],
    device const int *desc_buf [[buffer(14)]],
    constant MajoranaMm &p [[buffer(15)]],
    threadgroup float *partial [[threadgroup(0)]],
    uint bid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    if (BITS == 1u) {
        majorana_hash_dispatch<1>(gguf, lut_all, act, f, desc_buf, p, bid, tid, partial);
    } else if (BITS == 2u) {
        majorana_hash_dispatch<2>(gguf, lut_all, act, f, desc_buf, p, bid, tid, partial);
    } else if (BITS == 3u) {
        majorana_hash_dispatch<3>(gguf, lut_all, act, f, desc_buf, p, bid, tid, partial);
    } else {
        majorana_hash_dispatch<4>(gguf, lut_all, act, f, desc_buf, p, bid, tid, partial);
    }
}

struct MajoranaRotOut {
    MajoranaWeight w;
    uint z, out, is_moe, blk;
};

/// Apply output mixed-radix FWHT, signs, scale, and io output scale. Grid `(m / blk, slots * n_part)`.
kernel void majorana_rotate_out(
    device const uchar *gguf [[buffer(0)]],
    device float *act [[buffer(8)]],
    device const float *f [[buffer(10)]],
    device const Route &route [[buffer(13)]],
    device const int *desc_buf [[buffer(14)]],
    constant MajoranaRotOut &p [[buffer(15)]],
    threadgroup float *buf [[threadgroup(0)]],
    uint2 bid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const uint item = bid.y;
    const uint slot = item / p.w.n_part, part = item % p.w.n_part;
    const uint e = p.is_moe ? route.experts[slot] : 0u;
    const uint im = e * p.w.n_part + part;
    const int kind = desc_buf[p.w.desc + im * 8u];
    const uint r0 = bid.x * p.blk;
    device const float *src = act + p.z + ulong(item) * p.w.m + r0;
    for (uint i = tid; i < p.blk; i += THREADS) buf[i] = src[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (kind != MAJORANA_KIND_NVFP4) majorana_fwht(buf, p.blk, p.w.rot_out, tid);
    const float sc = f[p.w.scale + im];
    device const uchar *sv = gguf + p.w.signs + ulong(im) * ((p.w.n + p.w.m) / 8u) + (p.w.n / 8u);
    device const float *so = p.w.io_scale
        ? (f + p.w.io_scale + ulong(e) * (p.w.n + p.w.n_part * p.w.m) + p.w.n + ulong(part) * p.w.m + r0)
        : nullptr;
    device float *dst = act + p.out + ulong(item) * p.w.m + r0;
    for (uint i = tid; i < p.blk; i += THREADS) {
        float v = sc * buf[i];
        if (kind != MAJORANA_KIND_NVFP4) v *= majorana_sign(sv, r0 + i);
        if (so) v *= so[i];
        dst[i] = v;
    }
}

struct MajoranaMoeMid {
    MajoranaWeight gu;
    MajoranaWeight dn;
    uint z_gu, xr_dn;
};

/// Fused gate_up output FWHT + activation + down input FWHT. One threadgroup per pick.
kernel void majorana_moe_mid(
    device const uchar *gguf [[buffer(0)]],
    device float *act [[buffer(8)]],
    device const float *f [[buffer(10)]],
    device const Route &route [[buffer(13)]],
    device const int *desc_buf [[buffer(14)]],
    constant MajoranaMoeMid &p [[buffer(15)]],
    threadgroup float *buf [[threadgroup(0)]],
    uint slot [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup float *buf_g = buf;
    threadgroup float *buf_u = buf + INNER;
    const uint e = route.experts[slot];
    const uint im_g = e * 2u, im_u = im_g + 1u;
    const int kind_g = desc_buf[p.gu.desc + im_g * 8u];
    const int kind_u = desc_buf[p.gu.desc + im_u * 8u];
    const int kind_d = desc_buf[p.dn.desc + e * 8u];
    device const float *zg = act + p.z_gu + ulong(slot * 2u) * INNER;
    device const float *zu = zg + INNER;
    for (uint r = tid; r < INNER; r += THREADS) {
        buf_g[r] = zg[r];
        buf_u[r] = zu[r];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (kind_g != MAJORANA_KIND_NVFP4) majorana_fwht(buf_g, INNER, p.gu.rot_out, tid);
    if (kind_u != MAJORANA_KIND_NVFP4) majorana_fwht(buf_u, INNER, p.gu.rot_out, tid);

    const float sc_g = f[p.gu.scale + im_g], sc_u = f[p.gu.scale + im_u];
    const uint gu_sign_stride = (p.gu.n + p.gu.m) / 8u;
    device const uchar *sv_g = gguf + p.gu.signs + ulong(im_g) * gu_sign_stride + (p.gu.n / 8u);
    device const uchar *sv_u = gguf + p.gu.signs + ulong(im_u) * gu_sign_stride + (p.gu.n / 8u);
    device const float *so_g = p.gu.io_scale
        ? (f + p.gu.io_scale + ulong(e) * (p.gu.n + 2u * INNER) + p.gu.n)
        : nullptr;
    device const float *so_u = so_g ? (so_g + INNER) : nullptr;
    device const float *si_d = p.dn.io_scale
        ? (f + p.dn.io_scale + ulong(e) * (p.dn.n + p.dn.m))
        : nullptr;
    device const uchar *su_d = gguf + p.dn.signs + ulong(e) * ((p.dn.n + p.dn.m) / 8u);

    for (uint r = tid; r < INNER; r += THREADS) {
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
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (kind_d != MAJORANA_KIND_NVFP4) majorana_fwht(buf_g, INNER, p.dn.rot_in, tid);
    device float *dst = act + p.xr_dn + ulong(slot) * INNER;
    for (uint r = tid; r < INNER; r += THREADS) dst[r] = buf_g[r];
}

// ---- Vision encoder (Inkling-2-Mini 23-layer dense BF16 ViT) ----

inline float vision_bf16(ushort v) {
    return as_type<float>(uint(v) << 16);
}

inline float vision_gelu(float x) {
    const float z = fabs(x) * 0.7071067811865475f;
    const float t = 1.0f / (1.0f + 0.3275911f * z);
    float sum = 1.0614054f;
    sum = fma(sum, t, -1.4531521f);
    sum = fma(sum, t, 1.4214138f);
    sum = fma(sum, t, -0.28449672f);
    sum = fma(sum, t, 0.2548296f);
    const float above = 0.5f * sum * t * exp(-z * z);
    return x * (x > 0.0f ? (1.0f - above) : above);
}

struct VisionGemm {
    ulong w_off, b_off;
    uint x_off, out_off, m, n, k, flags;
};

/// Tiled BF16-weight x F32-input GEMM using Apple GPU 8x8 simdgroup matrix multiply (`BM=64, BN=32, BK=16`, 128 threads).
/// Computes `Y[M, N] = act(X[M, K] @ W[N, K]^T + bias[N])` with optional `add_to_out`.
kernel void vision_gemm_bf16(
    device const ushort *weights [[buffer(0)]],
    device const float *x_buf [[buffer(1)]],
    device float *out_buf [[buffer(2)]],
    constant VisionGemm &p [[buffer(15)]],
    uint2 bid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup union {
        struct {
            float As[64][20];
            float Bs[32][20];
        } ab;
        float out[64][36];
    } smem;

    const uint m0 = bid.y * 64u, n0 = bid.x * 32u;
    const uint sg_m = (sg >> 1) * 32u, sg_n = (sg & 1u) * 16u;
    const uint lr = tid >> 2, lc = (tid & 3u) * 4u;
    const uint gn_l = n0 + lr;
    device const float *X = x_buf + p.x_off;
    device const ushort *W = weights + p.w_off;

    simdgroup_float8x8 acc[4][2];
    for (uint im = 0; im < 4u; im++) {
        for (uint in = 0; in < 2u; in++) {
            acc[im][in] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    for (uint k0 = 0; k0 < p.k; k0 += 16u) {
        const uint gk = k0 + lc;
        for (uint half_m = 0; half_m < 2u; half_m++) {
            const uint r = half_m * 32u + lr;
            const uint gm = m0 + r;
            if (gm < p.m) {
                const float4 xv = *(device const float4 *)(X + ulong(gm) * p.k + gk);
                smem.ab.As[r][lc + 0u] = xv.x;
                smem.ab.As[r][lc + 1u] = xv.y;
                smem.ab.As[r][lc + 2u] = xv.z;
                smem.ab.As[r][lc + 3u] = xv.w;
            } else {
                smem.ab.As[r][lc + 0u] = 0.0f;
                smem.ab.As[r][lc + 1u] = 0.0f;
                smem.ab.As[r][lc + 2u] = 0.0f;
                smem.ab.As[r][lc + 3u] = 0.0f;
            }
        }
        if (gn_l < p.n) {
            device const ushort *wr = W + ulong(gn_l) * p.k + gk;
            smem.ab.Bs[lr][lc + 0u] = vision_bf16(wr[0]);
            smem.ab.Bs[lr][lc + 1u] = vision_bf16(wr[1]);
            smem.ab.Bs[lr][lc + 2u] = vision_bf16(wr[2]);
            smem.ab.Bs[lr][lc + 3u] = vision_bf16(wr[3]);
        } else {
            smem.ab.Bs[lr][lc + 0u] = 0.0f;
            smem.ab.Bs[lr][lc + 1u] = 0.0f;
            smem.ab.Bs[lr][lc + 2u] = 0.0f;
            smem.ab.Bs[lr][lc + 3u] = 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0; kk < 16u; kk += 8u) {
            simdgroup_float8x8 mb[2];
            simdgroup_load(mb[0], &smem.ab.Bs[sg_n + 0u][kk], 20, ulong2(0), true);
            simdgroup_load(mb[1], &smem.ab.Bs[sg_n + 8u][kk], 20, ulong2(0), true);
            for (uint im = 0; im < 4u; im++) {
                simdgroup_float8x8 ma;
                simdgroup_load(ma, &smem.ab.As[sg_m + im * 8u][kk], 20);
                simdgroup_multiply_accumulate(acc[im][0], ma, mb[0], acc[im][0]);
                simdgroup_multiply_accumulate(acc[im][1], ma, mb[1], acc[im][1]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint im = 0; im < 4u; im++) {
        for (uint in = 0; in < 2u; in++) {
            simdgroup_store(acc[im][in], &smem.out[sg_m + im * 8u][sg_n + in * 8u], 36);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const ushort *bias = (p.flags & 1u) ? (weights + p.b_off) : nullptr;
    const bool do_gelu = (p.flags & 2u) != 0u;
    const bool add_to_out = (p.flags & 4u) != 0u;
    device float *Y = out_buf + p.out_off;
    for (uint idx = tid; idx < 2048u; idx += 128u) {
        const uint r = idx >> 5, c = idx & 31u;
        const uint gm = m0 + r, gn = n0 + c;
        if (gm < p.m && gn < p.n) {
            float v = smem.out[r][c];
            if (bias) v += vision_bf16(bias[gn]);
            if (do_gelu) v = vision_gelu(v);
            const ulong dst = ulong(gm) * p.n + gn;
            Y[dst] = add_to_out ? (Y[dst] + v) : v;
        }
    }
}

struct VisionNorm {
    ulong w_off, b_off;
    uint rows, width;
};

/// Exact LayerNorm (`eps = 1e-5`) with BF16 weight and bias. Grid `(rows, 1)`, 256 threads.
kernel void vision_layernorm(
    device const ushort *weights [[buffer(0)]],
    device const float *x_buf [[buffer(1)]],
    device float *out_buf [[buffer(2)]],
    constant VisionNorm &p [[buffer(15)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float scratch[GROUPS];
    device const float *src = x_buf + ulong(row) * p.width;
    device float *dst = out_buf + ulong(row) * p.width;
    device const ushort *w = weights + p.w_off;
    device const ushort *b = weights + p.b_off;

    float sum = 0.0f;
    for (uint i = tid; i < p.width; i += THREADS) sum += src[i];
    const float mean = group_sum(sum, sg, lane, scratch) / float(p.width);

    float sq = 0.0f;
    for (uint i = tid; i < p.width; i += THREADS) {
        const float d = src[i] - mean;
        sq = fma(d, d, sq);
    }
    const float scale = rsqrt(group_sum(sq, sg, lane, scratch) / float(p.width) + 1e-5f);
    for (uint i = tid; i < p.width; i += THREADS) {
        dst[i] = fma((src[i] - mean) * scale, vision_bf16(w[i]), vision_bf16(b[i]));
    }
}

struct VisionRope {
    uint rows, q_off, k_off, unused;
};

/// 2D RoPE on vision Q and K in place (`16` heads x `64` dim = `32` pairs). Grid `(rows, 16)`, 32 threads.
kernel void vision_rope(
    device float *qkv [[buffer(1)]],
    device const float *angles [[buffer(3)]],
    constant VisionRope &p [[buffer(15)]],
    uint2 bid [[threadgroup_position_in_grid]],
    uint pair [[thread_index_in_threadgroup]])
{
    const uint row = bid.x, head = bid.y;
    const float cos_v = angles[ulong(row) * 64u + pair * 2u];
    const float sin_v = angles[ulong(row) * 64u + pair * 2u + 1u];
    const ulong at = ulong(row) * 1024u + head * 64u + pair * 2u;
    device float *q = qkv + p.q_off + at;
    device float *k = qkv + p.k_off + at;
    const float q0 = q[0], q1 = q[1];
    q[0] = q0 * cos_v - q1 * sin_v;
    q[1] = q1 * cos_v + q0 * sin_v;
    const float k0 = k[0], k1 = k[1];
    k[0] = k0 * cos_v - k1 * sin_v;
    k[1] = k1 * cos_v + k0 * sin_v;
}

struct VisionAttend {
    uint rows, q_off, k_off, v_off;
};

/// Tiled non-causal FlashAttention using Apple GPU 8x8 simdgroup matrix multiply (`16` heads, `HEAD = 64`).
/// Grid `(ceil(rows / 32), 16)`, 128 threads (4 SIMD-groups x 8 query rows sharing 32-key tiles in SMEM).
/// Keeps SMEM at 13.8 KB (2 TGs/core) by computing the 64-wide `P @ V` product in two 32-wide halves.
kernel void vision_attend(
    device const float *qkv [[buffer(1)]],
    device float *out_buf [[buffer(2)]],
    constant VisionAttend &p [[buffer(15)]],
    uint2 bid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup union {
        float Kt[64][36];
        float Vt[32][68];
    } kv;
    threadgroup float S[4][8][36];

    const uint head = bid.y;
    const uint q0 = bid.x * 32u + sg * 8u;
    device const float *Q = qkv + p.q_off;
    device const float *K = qkv + p.k_off;
    device const float *V = qkv + p.v_off;

    // Load this simdgroup's 8x64 query tile into `mq[8]` in two 32-wide halves via `S[sg]`.
    simdgroup_float8x8 mq[8];
    for (uint half_q = 0; half_q < 2u; half_q++) {
        for (uint r = 0; r < 8u; r++) {
            const uint qr = q0 + r;
            S[sg][r][lane] = (qr < p.rows) ? Q[ulong(qr) * 1024u + head * 64u + half_q * 32u + lane] : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = 0; i < 4u; i++) {
            simdgroup_load(mq[half_q * 4u + i], &S[sg][0][i * 8u], 36);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float o0[8], o1[8], m[8], l[8];
    for (uint r = 0; r < 8u; r++) {
        o0[r] = 0.0f;
        o1[r] = 0.0f;
        m[r] = -INFINITY;
        l[r] = 0.0f;
    }

    for (uint kb = 0; kb < p.rows; kb += 32u) {
        const uint k_len = min(32u, p.rows - kb);
        for (uint idx = tid; idx < 32u * 64u; idx += 128u) {
            const uint kr = idx >> 6, kc = idx & 63u;
            kv.Kt[kc][kr] = (kr < k_len) ? K[ulong(kb + kr) * 1024u + head * 64u + kc] : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 ms[4];
        for (uint j = 0; j < 4u; j++) ms[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (uint kk = 0; kk < 8u; kk++) {
            for (uint j = 0; j < 4u; j++) {
                simdgroup_float8x8 mk;
                simdgroup_load(mk, &kv.Kt[kk * 8u][j * 8u], 36);
                simdgroup_multiply_accumulate(ms[j], mq[kk], mk, ms[j]);
            }
        }
        for (uint j = 0; j < 4u; j++) {
            simdgroup_store(ms[j], &S[sg][0][j * 8u], 36);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint idx = tid; idx < 32u * 64u; idx += 128u) {
            const uint kr = idx >> 6, kc = idx & 63u;
            kv.Vt[kr][kc] = (kr < k_len) ? V[ulong(kb + kr) * 1024u + head * 64u + kc] : 0.0f;
        }
        for (uint r = 0; r < 8u; r++) {
            const float score = (lane < k_len) ? (S[sg][r][lane] * 0.125f) : -INFINITY;
            const float m_new = max(m[r], simd_max(score));
            const float alpha = exp(m[r] - m_new);
            const float w = (lane < k_len) ? exp(score - m_new) : 0.0f;
            l[r] = fma(l[r], alpha, simd_sum(w));
            m[r] = m_new;
            o0[r] *= alpha;
            o1[r] *= alpha;
            S[sg][r][lane] = w;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 mp[4];
        for (uint j = 0; j < 4u; j++) simdgroup_load(mp[j], &S[sg][0][j * 8u], 36);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint half_v = 0; half_v < 2u; half_v++) {
            simdgroup_float8x8 mpv[4];
            for (uint c = 0; c < 4u; c++) mpv[c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            for (uint j = 0; j < 4u; j++) {
                for (uint c = 0; c < 4u; c++) {
                    simdgroup_float8x8 mv;
                    simdgroup_load(mv, &kv.Vt[j * 8u][(half_v * 4u + c) * 8u], 68);
                    simdgroup_multiply_accumulate(mpv[c], mp[j], mv, mpv[c]);
                }
            }
            for (uint c = 0; c < 4u; c++) {
                simdgroup_store(mpv[c], &S[sg][0][c * 8u], 36);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (half_v == 0u) {
                for (uint r = 0; r < 8u; r++) o0[r] += S[sg][r][lane];
            } else {
                for (uint r = 0; r < 8u; r++) o1[r] += S[sg][r][lane];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    for (uint r = 0; r < 8u; r++) {
        const uint qr = q0 + r;
        if (qr < p.rows) {
            const ulong out_at = ulong(qr) * 1024u + head * 64u;
            const float inv_l = 1.0f / l[r];
            out_buf[out_at + lane] = o0[r] * inv_l;
            out_buf[out_at + lane + 32u] = o1[r] * inv_l;
        }
    }
}

struct VisionAddScaled {
    ulong gamma_off;
    uint count, width;
};

/// LayerScale residual add: `x[i] += bf16(gamma[i % width]) * more[i]`.
kernel void vision_add_scaled(
    device const ushort *weights [[buffer(0)]],
    device const float *more [[buffer(1)]],
    device float *x [[buffer(2)]],
    constant VisionAddScaled &p [[buffer(15)]],
    uint i [[thread_position_in_grid]])
{
    if (i >= p.count) return;
    x[i] = fma(vision_bf16(weights[p.gamma_off + (i % p.width)]), more[i], x[i]);
}

struct ApplyEngram {
    uint hidden, key, value, mask;
    float gate_temp, gate_bias;
};

/// Cosine-similarity context-gated Engram residual: `h += mask[t] * alpha * v`.
/// One threadgroup per token; `engram` staging buffer is bound at `buffer(7)`.
kernel void apply_engram(
    device float *act [[buffer(8)]],
    device const float *engram [[buffer(7)]],
    constant ApplyEngram &p [[buffer(15)]],
    uint token [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const float m = engram[p.mask + token];
    if (m == 0.0f) return;
    threadgroup float scratch[GROUPS];
    device float *h = act + p.hidden + token * HIDDEN;
    device const float *k = engram + p.key + token * HIDDEN;
    device const float *v = engram + p.value + token * HIDDEN;
    float hh = 0.0f, kk = 0.0f, hk = 0.0f;
    for (uint i = tid; i < HIDDEN; i += THREADS) {
        const float hv = h[i], kv = k[i];
        hh += hv * hv;
        kk += kv * kv;
        hk += hv * kv;
    }
    hh = group_sum(hh, sg, lane, scratch);
    kk = group_sum(kk, sg, lane, scratch);
    hk = group_sum(hk, sg, lane, scratch);
    float alpha = 1.0f;
    if (kk > 1e-12f) {
        const float cos_sim = hk / (sqrt(hh + 1e-12f) * sqrt(kk + 1e-12f));
        const float z = clamp(cos_sim * p.gate_temp + p.gate_bias, -40.0f, 40.0f);
        alpha = 1.0f / (1.0f + exp(-z));
    }
    const float coeff = m * alpha;
    for (uint i = tid; i < HIDDEN; i += THREADS) {
        h[i] += coeff * v[i];
    }
}

// ---- Clean-room CHRKVC1 cross-layer int4 KV codec (single-pass folded online softmax) ----

constant uint KVC_SPLITS = 16;
constant uint KVC_U_TILE = 16;
constant uint KVC_HOT_RING = 640;
constant uint REL_DIM = 16;

struct KvCodecEncode {
    uint enc_off;
    uint bias_off;
    uint rank;
    uint n_runs;
    uint cache_k[3];
    uint cache_v[3];
    uint start_pos;
    uint sinks;
    uint count;
};

/// Pack completed tokens' full-attention [K; V] into symmetric half-integer int4 codes.
/// Tiles up to 8 tokens per threadgroup so `enc` weights are read once per 8 tokens during prefill.
/// Grid: (rank / 8, ceil(count / 8)), Threads: 128 (4 SIMD groups; each SIMD group packs 1 byte = 2 rows).
kernel void kv_codec_encode(
    device const half *cache [[buffer(12)]],
    device const half *codec_h [[buffer(16)]],
    device const float *codec_f [[buffer(17)]],
    device uchar *codes [[buffer(18)]],
    constant KvCodecEncode &p [[buffer(15)]],
    uint2 grid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint byte_idx = grid.x * 4u + sg;
    const uint row0 = byte_idx * 2u;
    const uint row1 = row0 + 1u;
    const uint tok0 = grid.y * 8u;
    const uint n_tok = min(8u, p.count - tok0);
    const uint in_dim = p.n_runs * 2u * KV_DIM;
    device const half *w0 = codec_h + ulong(p.enc_off) + ulong(row0) * ulong(in_dim);
    device const half *w1 = codec_h + ulong(p.enc_off) + ulong(row1) * ulong(in_dim);

    uint slots[8];
    float acc0[8], acc1[8];
    for (uint k = 0u; k < 8u; k++) {
        const uint u = p.start_pos + tok0 + (k < n_tok ? k : 0u);
        slots[k] = p.sinks + (u % KVC_HOT_RING);
        acc0[k] = 0.0f;
        acc1[k] = 0.0f;
    }

    for (uint m = 0u; m < p.n_runs; m++) {
        const uint base_k = m * 2u * KV_DIM;
        const uint base_v = base_k + KV_DIM;
        for (uint i = lane * 4u; i < KV_DIM; i += LANES * 4u) {
            const float4 wk0 = float4(*(device const half4 *)(w0 + base_k + i));
            const float4 wk1 = float4(*(device const half4 *)(w1 + base_k + i));
            const float4 wv0 = float4(*(device const half4 *)(w0 + base_v + i));
            const float4 wv1 = float4(*(device const half4 *)(w1 + base_v + i));
            for (uint k = 0u; k < n_tok; k++) {
                const float4 vk = float4(*(device const half4 *)(cache + ulong(p.cache_k[m]) + ulong(slots[k]) * KV_DIM + i));
                const float4 vv = float4(*(device const half4 *)(cache + ulong(p.cache_v[m]) + ulong(slots[k]) * KV_DIM + i));
                acc0[k] += dot(wk0, vk) + dot(wv0, vv);
                acc1[k] += dot(wk1, vk) + dot(wv1, vv);
            }
        }
    }
    const float b0 = codec_f[p.bias_off + row0];
    const float b1 = codec_f[p.bias_off + row1];
    for (uint k = 0u; k < n_tok; k++) {
        const float v0 = simd_sum(acc0[k]) + b0;
        const float v1 = simd_sum(acc1[k]) + b1;
        if (lane == 0u) {
            const uint u = p.start_pos + tok0 + k;
            const uchar q0 = uchar(clamp(floor(v0 + 0.5f), 0.0f, 15.0f));
            const uchar q1 = uchar(clamp(floor(v1 + 0.5f), 0.0f, 15.0f));
            codes[ulong(u) * ulong(p.rank >> 1) + byte_idx] = q0 | (q1 << 4);
        }
    }
}

struct KvCodecFoldQ {
    uint q;
    uint first_tok;
    uint wk_off;
    uint mu_k_off;
    uint rank;
    uint chunk;
    uint q_tilde;
    uint b_mean;
};

/// Fold query heads once per KV head across all `chunk * SHARED` (<= 24) query heads so W_K is read once.
/// Grid: (KV_HEADS, ceil(rank / 128)), Threads: 128.
kernel void kv_codec_fold_q(
    device const float *act [[buffer(8)]],
    device const half *codec_h [[buffer(16)]],
    device const float *codec_f [[buffer(17)]],
    device float *scratch [[buffer(19)]],
    constant KvCodecFoldQ &p [[buffer(15)]],
    uint2 grid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float q_sh[24][HEAD_DIM];
    const uint kv = grid.x;
    const uint c = grid.y * 128u + tid;
    const uint n_q = p.chunk * SHARED;
    const float scale = rsqrt(float(HEAD_DIM));

    for (uint qi = 0u; qi < n_q; qi++) {
        const uint tok = qi / SHARED;
        const uint r = qi % SHARED;
        const uint h = kv * SHARED + r;
        q_sh[qi][tid] = act[p.q + ((p.first_tok + tok) * HEADS + h) * HEAD_DIM + tid] * scale;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (grid.y == 0u) {
        device const float *mk = codec_f + p.mu_k_off + kv * HEAD_DIM;
        for (uint qi = sg; qi < n_q; qi += 4u) {
            float b = 0.0f;
            for (uint d = lane * 4u; d < HEAD_DIM; d += LANES * 4u) {
                b += q_sh[qi][d] * mk[d] + q_sh[qi][d + 1u] * mk[d + 1u] + q_sh[qi][d + 2u] * mk[d + 2u]
                     + q_sh[qi][d + 3u] * mk[d + 3u];
            }
            b = simd_sum(b);
            if (lane == 0u) {
                const uint tok = qi / SHARED;
                const uint r = qi % SHARED;
                scratch[p.b_mean + tok * HEADS + kv * SHARED + r] = b;
            }
        }
    }

    if (c < p.rank) {
        float acc[24];
        for (uint qi = 0u; qi < n_q; qi++) acc[qi] = 0.0f;
        device const half *wk_base = codec_h + ulong(p.wk_off) + ulong(kv * HEAD_DIM) * ulong(p.rank) + c;
        for (uint d = 0u; d < HEAD_DIM; d++) {
            const float w = float(wk_base[ulong(d) * ulong(p.rank)]);
            for (uint qi = 0u; qi < n_q; qi++) {
                acc[qi] += q_sh[qi][d] * w;
            }
        }
        for (uint qi = 0u; qi < n_q; qi++) {
            const uint tok = qi / SHARED;
            const uint r = qi % SHARED;
            const uint h = kv * SHARED + r;
            scratch[ulong(p.q_tilde) + ulong(tok * HEADS + h) * ulong(p.rank) + c] = acc[qi];
        }
    }
}

struct KvCodecAttend {
    uint rel;
    uint profiles;
    uint first_tok;
    uint position;
    uint sinks;
    uint recent;
    uint rank;
    uint total_rows;
    uint q_tilde;
    uint b_mean;
    uint scores;
    uint sums;
};

/// Warp-sliced tiled online softmax over packed int4 codes [sinks .. t - recent] using simdgroup_matrix.
/// Each threadgroup handles 8 query rows (exact divisor of HEADS=24 -> zero padding even at batch=1)
/// and 1 split of 16-key tiles; each SIMD group owns 128 latent dims, loading Q on the fly to keep registers ~48/thr.
/// Grid: (KVC_SPLITS, (chunk * HEADS) / 8), Threads: max(1, ceil(rank / 128)) * 32.
template <uint MAX_SG>
kernel void kv_codec_attend_impl(
    device const float *act [[buffer(8)]],
    device const float *f [[buffer(10)]],
    device const uchar *codes [[buffer(18)]],
    device float *scratch [[buffer(19)]],
    constant KvCodecAttend &p [[buffer(15)]],
    uint2 grid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tg_size [[threads_per_threadgroup]])
{
    const uint threads_per_tg = tg_size.x;
    constexpr uint RED_SLOTS = (MAX_SG <= 16u) ? 16u : 8u;
    threadgroup half c_unp[MAX_SG][256];
    threadgroup float s_red[RED_SLOTS][128];
    threadgroup float s_acc[128];
    threadgroup half p_smem[8][KVC_U_TILE];
    threadgroup float keeps[64];
    threadgroup float betas[64];
    threadgroup float b_sh[8];
    threadgroup float rel_sh[8][REL_DIM];
    threadgroup uint t_sh[8];
    threadgroup uint comp_end_sh[8];
    threadgroup float m_sh[8];
    threadgroup float z_sh[8];

    const uint split = grid.x;
    const uint row_base = grid.y * 8u;
    const uint warps = threads_per_tg >> 5;
    const uint half_rank = p.rank >> 1;
    const uint sg_dim = sg * 128u;
    const uint sg_byte = sg * 64u;

    for (uint i = tid; i < 64u; i += threads_per_tg) {
        keeps[i] = 0.0f;
        betas[i] = 0.0f;
    }
    if (tid < 8u) {
        const uint row = row_base + tid;
        const uint tok = row / HEADS;
        const uint t = p.position + p.first_tok + tok;
        t_sh[tid] = t;
        comp_end_sh[tid] = (t >= p.sinks + p.recent) ? (t - p.recent + 1u) : p.sinks;
        b_sh[tid] = scratch[p.b_mean + row];
        m_sh[tid] = -1e30f;
        z_sh[tid] = 0.0f;
    }
    for (uint idx = tid; idx < 8u * REL_DIM; idx += threads_per_tg) {
        const uint r = idx / REL_DIM;
        const uint d = idx % REL_DIM;
        const uint row = row_base + r;
        const uint tok = row / HEADS;
        const uint h = row % HEADS;
        rel_sh[r][d] = act[p.rel + ((p.first_tok + tok) * HEADS + h) * REL_DIM + d];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint max_comp_end = comp_end_sh[7];
    device const float *q_base = scratch + ulong(p.q_tilde) + ulong(row_base) * ulong(p.rank);

    simdgroup_float8x8 o_mat[16];
    for (uint col = 0u; col < 16u; col++) {
        o_mat[col] = simdgroup_float8x8(0);
    }

    for (uint base = p.sinks + split * KVC_U_TILE; base < max_comp_end; base += KVC_SPLITS * KVC_U_TILE) {
        const uint u_count = min(KVC_U_TILE, max_comp_end - base);

        // 1. S_partial[8, 16] = Q[8, 128] @ C[16, 128]^T (Q loaded directly from SLC/L2 via simdgroup_load)
        simdgroup_float8x8 s_mat[2];
        s_mat[0] = simdgroup_float8x8(0);
        s_mat[1] = simdgroup_float8x8(0);

        for (uint kt = 0u; kt < 8u; kt++) {
            const uint k_byte = sg_byte + kt * 8u;
            if (k_byte < half_rank) {
                const uint key = lane >> 1;
                const uint half_chunk = lane & 1u;
                const uint dst_off = key * 16u + half_chunk * 8u;
                if (key < u_count) {
                    device const uchar *src = codes + ulong(base + key) * ulong(half_rank) + k_byte + half_chunk * 4u;
                    for (uint b = 0u; b < 4u; b++) {
                        const uchar byte = src[b];
                        c_unp[sg][dst_off + b * 2u] = half(float(byte & 0xFu) - 7.5f);
                        c_unp[sg][dst_off + b * 2u + 1u] = half(float(byte >> 4) - 7.5f);
                    }
                } else {
                    for (uint d = 0u; d < 8u; d++) c_unp[sg][dst_off + d] = half(0.0f);
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                for (uint sub = 0u; sub < 2u; sub++) {
                    const uint dim_off = sg_dim + kt * 16u + sub * 8u;
                    simdgroup_float8x8 q_tile;
                    simdgroup_load(q_tile, q_base + dim_off, p.rank);
                    for (uint kb = 0u; kb < 2u; kb++) {
                        simdgroup_half8x8 c_t;
                        simdgroup_load(c_t, c_unp[sg] + kb * 8u * 16u + sub * 8u, 16, ulong2(0), true);
                        simdgroup_multiply_accumulate(s_mat[kb], q_tile, c_t, s_mat[kb]);
                    }
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        // 2. Deterministic cross-SIMD-group reduction of S_partial[8, 16] + bias + rel + mask.
        for (uint w0 = 0u; w0 < warps; w0 += RED_SLOTS) {
            if (sg >= w0 && sg < w0 + RED_SLOTS) {
                const uint slot = sg - w0;
                simdgroup_store(s_mat[0], s_red[slot], 16);
                simdgroup_store(s_mat[1], s_red[slot] + 8, 16);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint w_cnt = min(RED_SLOTS, warps - w0);
            const bool last_wave = (w0 + RED_SLOTS >= warps);
            for (uint idx = tid; idx < 128u; idx += threads_per_tg) {
                float acc = (w0 == 0u) ? 0.0f : s_acc[idx];
                for (uint w = 0u; w < w_cnt; w++) {
                    acc += s_red[w][idx];
                }
                if (last_wave) {
                    const uint r = idx >> 4;
                    const uint k = idx & 15u;
                    const uint u = base + k;
                    if (u < comp_end_sh[r]) {
                        acc += b_sh[r];
                        const uint dist = t_sh[r] - u;
                        if (dist < EXTENT) {
                            device const float *prof = f + p.profiles + dist * REL_DIM;
                            float rb = 0.0f;
                            for (uint d = 0u; d < REL_DIM; d++) {
                                rb += rel_sh[r][d] * prof[d];
                            }
                            acc += rb;
                        }
                    } else {
                        acc = -1e30f;
                    }
                }
                s_acc[idx] = acc;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // 3. Block-wise online softmax over 8 rows x 16 keys.
        if (tid < 8u) {
            const uint r = tid;
            if (base < comp_end_sh[r]) {
                float mt = -1e30f;
                for (uint k = 0u; k < 16u; k++) mt = max(mt, s_acc[r * 16u + k]);
                float zt = 0.0f;
                for (uint k = 0u; k < 16u; k++) {
                    const half h_e = (base + k < comp_end_sh[r]) ? half(exp(s_acc[r * 16u + k] - mt)) : half(0.0f);
                    p_smem[r][k] = h_e;
                    zt += float(h_e);
                }
                const float m_old = m_sh[r];
                const float m_new = max(m_old, mt);
                const float a = (z_sh[r] > 0.0f) ? exp(m_old - m_new) : 0.0f;
                const float b = exp(mt - m_new);
                m_sh[r] = m_new;
                z_sh[r] = a * z_sh[r] + b * zt;
                keeps[r * 8u + r] = a;
                betas[r * 8u + r] = b;
            } else {
                for (uint k = 0u; k < 16u; k++) p_smem[r][k] = half(0.0f);
                keeps[r * 8u + r] = 1.0f;
                betas[r * 8u + r] = 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 4. O_mat[16] = keep * O_mat[16] + beta * (P_mat @ C)
        simdgroup_half8x8 p_mat0, p_mat1;
        simdgroup_load(p_mat0, &p_smem[0][0], 16);
        simdgroup_load(p_mat1, &p_smem[0][8], 16);
        simdgroup_float8x8 keep_m, beta_m;
        simdgroup_load(keep_m, keeps, 8);
        simdgroup_load(beta_m, betas, 8);

        for (uint kt = 0u; kt < 8u; kt++) {
            const uint k_byte = sg_byte + kt * 8u;
            if (k_byte < half_rank) {
                const uint key = lane >> 1;
                const uint half_chunk = lane & 1u;
                const uint dst_off = key * 16u + half_chunk * 8u;
                if (key < u_count) {
                    device const uchar *src = codes + ulong(base + key) * ulong(half_rank) + k_byte + half_chunk * 4u;
                    for (uint b = 0u; b < 4u; b++) {
                        const uchar byte = src[b];
                        c_unp[sg][dst_off + b * 2u] = half(float(byte & 0xFu) - 7.5f);
                        c_unp[sg][dst_off + b * 2u + 1u] = half(float(byte >> 4) - 7.5f);
                    }
                } else {
                    for (uint d = 0u; d < 8u; d++) c_unp[sg][dst_off + d] = half(0.0f);
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                for (uint sub = 0u; sub < 2u; sub++) {
                    const uint col = kt * 2u + sub;
                    simdgroup_half8x8 c0, c1;
                    simdgroup_load(c0, c_unp[sg] + sub * 8u, 16);
                    simdgroup_load(c1, c_unp[sg] + 8u * 16u + sub * 8u, 16);
                    simdgroup_float8x8 delta(0);
                    simdgroup_multiply_accumulate(delta, p_mat0, c0, delta);
                    simdgroup_multiply_accumulate(delta, p_mat1, c1, delta);
                    simdgroup_multiply(o_mat[col], keep_m, o_mat[col]);
                    simdgroup_multiply_accumulate(o_mat[col], beta_m, delta, o_mat[col]);
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid < 8u) {
        const uint row = row_base + tid;
        const ulong sc_base = ulong(p.scores) + ulong(row * KVC_SPLITS + split) * 2ul;
        scratch[sc_base] = m_sh[tid];
        scratch[sc_base + 1ul] = z_sh[tid];
    }

    // Store O_mat[16] to scratch via per-SIMD-group 64-float staging (reusing c_unp[sg]).
    threadgroup float *o_tmp = (threadgroup float *)c_unp[sg];
    for (uint col = 0u; col < 16u; col++) {
        const uint dim_base = sg_dim + col * 8u;
        if (dim_base >= p.rank) break;
        simdgroup_store(o_mat[col], o_tmp, 8);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = lane; idx < 64u; idx += 32u) {
            const uint r = idx >> 3;
            const uint c = idx & 7u;
            const uint row = row_base + r;
            const uint dim = dim_base + c;
            if (dim < p.rank) {
                scratch[ulong(p.sums) + ulong(row * KVC_SPLITS + split) * ulong(p.rank) + dim] = o_tmp[idx];
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

template [[host_name("kv_codec_attend_2k")]] kernel void kv_codec_attend_impl<16u>(
    device const float *, device const float *, device const uchar *, device float *,
    constant KvCodecAttend &, uint2, uint, uint, uint, uint2);
template [[host_name("kv_codec_attend_4k")]] kernel void kv_codec_attend_impl<32u>(
    device const float *, device const float *, device const uchar *, device float *,
    constant KvCodecAttend &, uint2, uint, uint, uint, uint2);

struct KvCodecFinish {
    uint q;
    uint rel;
    uint sinks_act;
    uint gate;
    uint profiles;
    uint cache_k;
    uint cache_v;
    uint wv_off;
    uint mu_v_off;
    uint first_tok;
    uint position;
    uint sinks;
    uint recent;
    uint rank;
    uint scores;
    uint sums;
    uint out;
};

/// Merge KVC_SPLITS compressed splits and unfold W_V once across all 3 GQA heads of a KV head,
/// then run zero-barrier SIMD-group-per-head exact attention over sinks + recent ring and apply gate.
/// Grid: (KV_HEADS, chunk_tokens), Threads: 128.
kernel void kv_codec_finish(
    device float *act [[buffer(8)]],
    device const float *f [[buffer(10)]],
    device const half *cache [[buffer(12)]],
    device const half *codec_h [[buffer(16)]],
    device const float *codec_f [[buffer(17)]],
    device const float *scratch [[buffer(19)]],
    constant KvCodecFinish &p [[buffer(15)]],
    uint2 grid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float lat[SHARED][HEAD_DIM];
    threadgroup float sw[SHARED][KVC_SPLITS];
    threadgroup float m_comp_sh[SHARED];
    threadgroup float z_comp_sh[SHARED];
    threadgroup float o_comp_sh[SHARED][HEAD_DIM];
    const uint kv = grid.x;
    const uint tok = grid.y;
    const uint abs_tok = p.first_tok + tok;
    const uint t = p.position + abs_tok;
    const uint comp_end = (t >= p.sinks + p.recent) ? (t - p.recent + 1u) : p.sinks;

    float o_comp[SHARED] = {0.0f, 0.0f, 0.0f};
    if (tid < SHARED) {
        const uint h = kv * SHARED + tid;
        float mc = -1e30f;
        float zc = 0.0f;
        if (comp_end > p.sinks) {
            const ulong sc_base = ulong(p.scores) + ulong((tok * HEADS + h) * KVC_SPLITS) * 2ul;
            for (uint s = 0u; s < KVC_SPLITS; s++) {
                const float zs = scratch[sc_base + s * 2u + 1u];
                if (zs > 0.0f) mc = max(mc, scratch[sc_base + s * 2u]);
            }
            for (uint s = 0u; s < KVC_SPLITS; s++) {
                const float zs = scratch[sc_base + s * 2u + 1u];
                const float ws = zs > 0.0f ? exp(scratch[sc_base + s * 2u] - mc) : 0.0f;
                sw[tid][s] = ws;
                zc += ws * zs;
            }
        }
        m_comp_sh[tid] = mc;
        z_comp_sh[tid] = zc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (comp_end > p.sinks && (z_comp_sh[0] > 0.0f || z_comp_sh[1] > 0.0f || z_comp_sh[2] > 0.0f)) {
        device const half *wv_row = codec_h + ulong(p.wv_off) + ulong(kv * HEAD_DIM + tid) * ulong(p.rank);
        for (uint c0 = 0u; c0 < p.rank; c0 += HEAD_DIM) {
            for (uint r = 0u; r < SHARED; r++) {
                float merged = 0.0f;
                if (z_comp_sh[r] > 0.0f && c0 + tid < p.rank) {
                    const ulong sum_base = ulong(p.sums) + ulong((tok * HEADS + kv * SHARED + r) * KVC_SPLITS) * ulong(p.rank);
                    for (uint s = 0u; s < KVC_SPLITS; s++) {
                        if (sw[r][s] != 0.0f) {
                            merged += sw[r][s] * scratch[sum_base + ulong(s) * ulong(p.rank) + c0 + tid];
                        }
                    }
                }
                lat[r][tid] = merged;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint lim = min(HEAD_DIM, p.rank - c0);
            for (uint j = 0u; j < lim; j++) {
                const float w = float(wv_row[c0 + j]);
                o_comp[0] += w * lat[0][j];
                o_comp[1] += w * lat[1][j];
                o_comp[2] += w * lat[2][j];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        const float mv = codec_f[p.mu_v_off + kv * HEAD_DIM + tid];
        for (uint r = 0u; r < SHARED; r++) {
            if (z_comp_sh[r] > 0.0f) o_comp[r] += z_comp_sh[r] * mv;
        }
    }
    for (uint r = 0u; r < SHARED; r++) {
        o_comp_sh[r][tid] = o_comp[r];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Exact FP16 sinks + recent attention: 1 SIMD group per GQA head (sg 0, 1, 2), ZERO threadgroup barriers!
    if (sg < SHARED) {
        const uint r = sg;
        const uint h = kv * SHARED + r;
        const float q_scale = rsqrt(float(HEAD_DIM));
        const float4 qv = (*(device const float4 *)(act + p.q + (abs_tok * HEADS + h) * HEAD_DIM + lane * 4u)) * q_scale;
        const float rel_v = (lane < REL_DIM) ? act[p.rel + (abs_tok * HEADS + h) * REL_DIM + lane] : 0.0f;

        float m_ex = -1e30f;
        float z_ex = 0.0f;
        float4 o_ex = float4(0.0f);

        const uint sink_end = min(p.sinks, t + 1u);
        const uint recent_start = max(sink_end, comp_end);
        for (uint pass = 0u; pass < 2u; pass++) {
            const uint u0 = pass == 0u ? 0u : recent_start;
            const uint u1 = pass == 0u ? sink_end : (t + 1u);
            for (uint u = u0; u < u1; u++) {
                const uint slot = (u < p.sinks) ? u : (p.sinks + (u % KVC_HOT_RING));
                const ulong kv_off = ulong(slot) * KV_DIM + kv * HEAD_DIM + lane * 4u;
                const float4 kv_v = float4(*(device const half4 *)(cache + ulong(p.cache_k) + kv_off));
                const float4 vv = float4(*(device const half4 *)(cache + ulong(p.cache_v) + kv_off));
                float dot_p = dot(qv, kv_v);
                const uint dist = t - u;
                if (dist < EXTENT && lane < REL_DIM) {
                    dot_p += rel_v * f[p.profiles + dist * REL_DIM + lane];
                }
                const float score = simd_sum(dot_p);
                const float nm = max(m_ex, score);
                const float a = exp(m_ex - nm);
                const float e = exp(score - nm);
                z_ex = a * z_ex + e;
                o_ex = a * o_ex + e * vv;
                m_ex = nm;
            }
        }

        const float m_comp = m_comp_sh[r];
        const float z_comp = z_comp_sh[r];
        const float sink_s = act[p.sinks_act + abs_tok * HEADS + h];
        const float m_all = max(max(m_comp, m_ex), sink_s);
        const float wc = z_comp > 0.0f ? exp(m_comp - m_all) : 0.0f;
        const float we = z_ex > 0.0f ? exp(m_ex - m_all) : 0.0f;
        const float ws = exp(sink_s - m_all);
        const float z_all = wc * z_comp + we * z_ex + ws;
        const uint out_base = (abs_tok * HEADS + h) * HEAD_DIM + lane * 4u;
        const float4 gate_in = *(device const float4 *)(act + p.gate + out_base);
        const float4 gate = 1.0f / (1.0f + exp(-gate_in));
        const float4 oc = float4(
            o_comp_sh[r][lane * 4u],
            o_comp_sh[r][lane * 4u + 1u],
            o_comp_sh[r][lane * 4u + 2u],
            o_comp_sh[r][lane * 4u + 3u]);
        *(device float4 *)(act + p.out + out_base) = ((wc * oc + we * o_ex) / z_all) * gate;
    }
}

// ---- Clean-room CHRKVC1 v2: Per-KV-head separate K/V dynamic-int4 (11x fewer FLOPs, K8/V8-class speed) ----

constant uint KVC2_KEYS = 64;

struct KvCodec2Encode {
    uint enc_k_off;
    uint bias_k_off;
    uint enc_v_off;
    uint bias_v_off;
    uint rank_k;
    uint rank_v;
    uint n_runs;
    uint start_pos;
    uint sinks;
    uint pos_stride;
    uint cache_k[3];
    uint cache_v[3];
    ulong code_v_off;
    ulong scale_k_off;
    ulong scale_v_off;
};

/// Encode one (kv_head, token) of a v2 group into separate dynamic-FP16-scaled int4 code_k and code_v.
/// Grid: (KV_HEADS, count), Threads: 256.
kernel void kv_codec2_encode(
    device const half *cache [[buffer(12)]],
    device const half *codec_h [[buffer(16)]],
    device const float *codec_f [[buffer(17)]],
    device uchar *codes [[buffer(18)]],
    constant KvCodec2Encode &p [[buffer(15)]],
    uint2 grid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float xk_sh[3 * HEAD_DIM];
    threadgroup float xv_sh[3 * HEAD_DIM];
    threadgroup float red[GROUPS];
    threadgroup uchar q_sh[256];

    const uint kv = grid.x;
    const uint u = p.start_pos + grid.y;
    const uint slot = p.sinks + (u % KVC_HOT_RING);
    const uint head_in = p.n_runs * HEAD_DIM;

    for (uint i = tid; i < head_in; i += THREADS) {
        const uint m = i / HEAD_DIM;
        const uint d = i % HEAD_DIM;
        const ulong off = ulong(slot) * KV_DIM + kv * HEAD_DIM + d;
        xk_sh[i] = float(cache[ulong(p.cache_k[m]) + off]);
        xv_sh[i] = float(cache[ulong(p.cache_v[m]) + off]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 1. Encode K with dynamic per-(token, kv_head) FP16 scale.
    float zk = 0.0f;
    if (tid < p.rank_k) {
        device const half *ek = codec_h + ulong(p.enc_k_off) + ulong(kv * p.rank_k + tid) * ulong(head_in);
        zk = codec_f[p.bias_k_off + kv * p.rank_k + tid];
        for (uint i = 0u; i < head_in; i++) {
            zk += float(ek[i]) * xk_sh[i];
        }
    }
    float sg_max = simd_max(tid < p.rank_k ? abs(zk) : 0.0f);
    if (lane == 0u) red[sg] = sg_max;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float max_k = red[0];
    for (uint g = 1u; g < GROUPS; g++) max_k = max(max_k, red[g]);
    const half sk_h = half(max(max_k / 7.5f, 1e-8f));
    const float sk = float(sk_h);
    if (tid < p.rank_k) {
        q_sh[tid] = uchar(clamp(floor(zk / sk + 7.5f + 0.5f), 0.0f, 15.0f));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint half_rk = p.rank_k >> 1;
    const ulong head_u = ulong(kv) * ulong(p.pos_stride) + ulong(u);
    if (tid < half_rk) {
        codes[head_u * ulong(half_rk) + tid] = q_sh[tid * 2u] | (q_sh[tid * 2u + 1u] << 4);
    }
    if (tid == 0u) {
        ((device half *)(codes + p.scale_k_off))[head_u] = sk_h;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2. Encode V with dynamic per-(token, kv_head) FP16 scale.
    float zv = 0.0f;
    if (tid < p.rank_v) {
        device const half *ev = codec_h + ulong(p.enc_v_off) + ulong(kv * p.rank_v + tid) * ulong(head_in);
        zv = codec_f[p.bias_v_off + kv * p.rank_v + tid];
        for (uint i = 0u; i < head_in; i++) {
            zv += float(ev[i]) * xv_sh[i];
        }
    }
    sg_max = simd_max(tid < p.rank_v ? abs(zv) : 0.0f);
    if (lane == 0u) red[sg] = sg_max;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float max_v = red[0];
    for (uint g = 1u; g < GROUPS; g++) max_v = max(max_v, red[g]);
    const half sv_h = half(max(max_v / 7.5f, 1e-8f));
    const float sv = float(sv_h);
    if (tid < p.rank_v) {
        q_sh[tid] = uchar(clamp(floor(zv / sv + 7.5f + 0.5f), 0.0f, 15.0f));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint half_rv = p.rank_v >> 1;
    if (tid < half_rv) {
        (codes + p.code_v_off)[head_u * ulong(half_rv) + tid] =
            q_sh[tid * 2u] | (q_sh[tid * 2u + 1u] << 4);
    }
    if (tid == 0u) {
        ((device half *)(codes + p.scale_v_off))[head_u] = sv_h;
    }
}

struct KvCodec2FoldQ {
    uint q;
    uint first_tok;
    uint wk_off;
    uint mu_k_off;
    uint rank_k;
    uint q_tilde;
    uint b_mean;
};

/// Fold all 3 GQA query heads of (kv_head, tok) into per-head key latent space (rank_k <= 256).
/// Grid: (KV_HEADS, chunk), Threads: 256.
kernel void kv_codec2_fold_q(
    device const float *act [[buffer(8)]],
    device const half *codec_h [[buffer(16)]],
    device const float *codec_f [[buffer(17)]],
    device float *scratch [[buffer(19)]],
    constant KvCodec2FoldQ &p [[buffer(15)]],
    uint2 grid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float q_sh[SHARED][HEAD_DIM];
    const uint kv = grid.x;
    const uint tok = grid.y;
    const uint abs_tok = p.first_tok + tok;
    const float scale = rsqrt(float(HEAD_DIM));

    for (uint i = tid; i < SHARED * HEAD_DIM; i += THREADS) {
        const uint r = i / HEAD_DIM;
        const uint d = i % HEAD_DIM;
        q_sh[r][d] = act[p.q + (abs_tok * HEADS + kv * SHARED + r) * HEAD_DIM + d] * scale;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg < SHARED) {
        device const float *mk = codec_f + p.mu_k_off + kv * HEAD_DIM;
        float b = 0.0f;
        for (uint d = lane * 4u; d < HEAD_DIM; d += LANES * 4u) {
            b += q_sh[sg][d] * mk[d] + q_sh[sg][d + 1u] * mk[d + 1u] + q_sh[sg][d + 2u] * mk[d + 2u]
                 + q_sh[sg][d + 3u] * mk[d + 3u];
        }
        b = simd_sum(b);
        if (lane == 0u) {
            scratch[p.b_mean + tok * HEADS + kv * SHARED + sg] = b;
        }
    }

    if (tid < p.rank_k) {
        device const half *wk_base = codec_h + ulong(p.wk_off) + ulong(kv * HEAD_DIM) * ulong(p.rank_k) + tid;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
        for (uint d = 0u; d < HEAD_DIM; d++) {
            const float w = float(wk_base[ulong(d) * ulong(p.rank_k)]);
            a0 += q_sh[0][d] * w;
            a1 += q_sh[1][d] * w;
            a2 += q_sh[2][d] * w;
        }
        const ulong base_out = ulong(p.q_tilde) + ulong(tok * HEADS + kv * SHARED) * ulong(p.rank_k) + tid;
        scratch[base_out] = a0;
        scratch[base_out + p.rank_k] = a1;
        scratch[base_out + 2ul * p.rank_k] = a2;
    }
}

struct KvCodec2Attend {
    uint rel;
    uint profiles;
    uint first_tok;
    uint tok_in_chunk;
    uint position;
    uint sinks;
    uint recent;
    uint rank_k;
    uint rank_v;
    uint q_tilde;
    uint b_mean;
    uint scores;
    uint sums;
    uint pos_stride;
    ulong code_v_off;
    ulong scale_k_off;
    ulong scale_v_off;
};

/// Fast per-KV-head attend_chunks-style simdgroup_matrix online softmax over 64-key blocks.
/// Head-major `[kv_head, pos, rank/2]` layout gives contiguous cache-line reads, aliased s_sh/p_sh
/// fits WIDTH=16 (48 rows) in 32 KB threadgroup memory, and V_PER_SG=16 keeps all 8 SIMD groups
/// active for rank_v<=128 (`--kv-bits 4`). All widths execute identical per-row math (0-ULP exact).
/// Grid: (KV_HEADS * KVC_SPLITS, count_w), Threads: 256 (8 SIMD groups).
template <uint WIDTH, uint MAX_RK, uint V_PER_SG>
kernel void kv_codec2_attend_impl(
    device const float *act [[buffer(8)]],
    device const float *f [[buffer(10)]],
    device const uchar *codes [[buffer(18)]],
    device float *scratch [[buffer(19)]],
    constant KvCodec2Attend &p [[buffer(15)]],
    uint2 grid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    constexpr uint ROWS = WIDTH * SHARED;
    constexpr uint ROW_BLOCKS = (ROWS + 7u) / 8u;
    constexpr uint MAX_ROWS = ROW_BLOCKS * 8u;
    constexpr uint V_TILES = V_PER_SG >> 3;
    constexpr uint UNP_STRIDE = (V_PER_SG > 16u) ? V_PER_SG : 16u;
    constexpr uint P_STRIDE = KVC2_KEYS * 2u; // alias p_sh (half) inside s_sh (float) per row

    threadgroup half q_sh[MAX_ROWS * MAX_RK];
    threadgroup float s_sh[MAX_ROWS * KVC2_KEYS];
    threadgroup float keeps[ROW_BLOCKS * 64u];
    threadgroup float betas[ROW_BLOCKS * 64u];
    threadgroup half unp[GROUPS][8u * UNP_STRIDE];
    threadgroup float b_sh[MAX_ROWS];
    threadgroup uint t_sh[MAX_ROWS];
    threadgroup uint comp_end_sh[MAX_ROWS];
    threadgroup float sk_sh[KVC2_KEYS];
    threadgroup float sv_sh[KVC2_KEYS];
    threadgroup uint any_beta_sh;

    threadgroup half *p_sh = (threadgroup half *)s_sh;

    const uint kv = grid.x / KVC_SPLITS;
    const uint split = grid.x % KVC_SPLITS;
    const uint tok0 = p.tok_in_chunk + grid.y * WIDTH;
    const uint half_rk = p.rank_k >> 1;
    const uint half_rv = p.rank_v >> 1;
    const ulong head_pos_base = ulong(kv) * ulong(p.pos_stride);
    device const uchar *code_k_head = codes + head_pos_base * ulong(half_rk);
    device const uchar *code_v_head = codes + p.code_v_off + head_pos_base * ulong(half_rv);
    device const half *scale_k_head = ((device const half *)(codes + p.scale_k_off)) + head_pos_base;
    device const half *scale_v_head = ((device const half *)(codes + p.scale_v_off)) + head_pos_base;

    for (uint i = tid; i < MAX_ROWS * MAX_RK; i += THREADS) {
        const uint r = i / MAX_RK;
        const uint c = i % MAX_RK;
        half v = half(0.0f);
        if (r < ROWS && c < p.rank_k) {
            const uint tok = tok0 + r / SHARED;
            const uint h = kv * SHARED + r % SHARED;
            v = half(scratch[ulong(p.q_tilde) + ulong(tok * HEADS + h) * ulong(p.rank_k) + c]);
        }
        q_sh[i] = v;
    }
    for (uint i = tid; i < ROW_BLOCKS * 64u; i += THREADS) {
        keeps[i] = 0.0f;
        betas[i] = 0.0f;
    }
    if (tid < MAX_ROWS) {
        if (tid < ROWS) {
            const uint tok = tok0 + tid / SHARED;
            const uint h = kv * SHARED + tid % SHARED;
            const uint t = p.position + p.first_tok + tok;
            t_sh[tid] = t;
            comp_end_sh[tid] = (t >= p.sinks + p.recent) ? (t - p.recent + 1u) : p.sinks;
            b_sh[tid] = scratch[p.b_mean + tok * HEADS + h];
        } else {
            t_sh[tid] = 0u;
            comp_end_sh[tid] = p.sinks;
            b_sh[tid] = 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint max_comp_end = comp_end_sh[ROWS - 1u];

    // Each SIMD group owns ROWS/8 rows during softmax (sg, sg+8, ...) so WIDTH=16 (48 rows = 6/SG) works cleanly.
    constexpr uint ROWS_PER_SG = (ROWS + GROUPS - 1u) / GROUPS;
    float tops[ROWS_PER_SG], totals[ROWS_PER_SG];
    for (uint r = 0u; r < ROWS_PER_SG; r++) tops[r] = -1e30f, totals[r] = 0.0f;

    simdgroup_float8x8 o_mat[ROW_BLOCKS][V_TILES];
    for (uint b = 0u; b < ROW_BLOCKS; b++) {
        for (uint j = 0u; j < V_TILES; j++) o_mat[b][j] = simdgroup_float8x8(0);
    }

    const uint sg_v_dim = sg * V_PER_SG;
    const uint sg_v_byte = sg * (V_PER_SG >> 1);

    for (uint base = p.sinks + split * KVC2_KEYS; base < max_comp_end; base += KVC_SPLITS * KVC2_KEYS) {
        const uint u_count = min(KVC2_KEYS, max_comp_end - base);
        if (tid < KVC2_KEYS) {
            if (tid < u_count) {
                sk_sh[tid] = float(scale_k_head[base + tid]);
                sv_sh[tid] = float(scale_v_head[base + tid]);
            } else {
                sk_sh[tid] = 0.0f;
                sv_sh[tid] = 0.0f;
            }
        }
        if (tid == 0u) any_beta_sh = 0u;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 1. S[ROWS, 64] = Q[ROWS, rank_k] @ K[64, rank_k]^T (each SIMD group owns 8 contiguous keys).
        simdgroup_float8x8 part[ROW_BLOCKS];
        for (uint b = 0u; b < ROW_BLOCKS; b++) part[b] = simdgroup_float8x8(0);
        const uint k_base = sg * 8u;
        for (uint d = 0u; d < p.rank_k; d += 16u) {
            const uint key_local = lane >> 2; // 0..7
            const uint chunk2 = lane & 3u;    // 0..3 -> 2 bytes = 4 dims
            const uint dst_off = key_local * 16u + chunk2 * 4u;
            const uint key_g = k_base + key_local;
            if (key_g < u_count) {
                const uchar2 pair = *(device const uchar2 *)(code_k_head + ulong(base + key_g) * ulong(half_rk)
                                                             + (d >> 1) + chunk2 * 2u);
                unp[sg][dst_off] = half(float(pair.x & 0xFu) - 7.5f);
                unp[sg][dst_off + 1u] = half(float(pair.x >> 4) - 7.5f);
                unp[sg][dst_off + 2u] = half(float(pair.y & 0xFu) - 7.5f);
                unp[sg][dst_off + 3u] = half(float(pair.y >> 4) - 7.5f);
            } else {
                unp[sg][dst_off] = half(0.0f);
                unp[sg][dst_off + 1u] = half(0.0f);
                unp[sg][dst_off + 2u] = half(0.0f);
                unp[sg][dst_off + 3u] = half(0.0f);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint sub = 0u; sub < 2u; sub++) {
                simdgroup_half8x8 kt;
                simdgroup_load(kt, unp[sg] + sub * 8u, 16, ulong2(0), true);
                for (uint b = 0u; b < ROW_BLOCKS; b++) {
                    simdgroup_half8x8 qr;
                    simdgroup_load(qr, q_sh + b * 8u * MAX_RK + d + sub * 8u, MAX_RK);
                    simdgroup_multiply_accumulate(part[b], qr, kt, part[b]);
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        for (uint b = 0u; b < ROW_BLOCKS; b++) {
            simdgroup_store(part[b], s_sh + b * 8u * KVC2_KEYS + k_base, KVC2_KEYS);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2. Online softmax over 64 keys (in-place s_sh -> aliased p_sh, 2 keys/lane, 0 cross-row overlap).
        for (uint r_l = 0u; r_l < ROWS_PER_SG; r_l++) {
            const uint row = sg + r_l * GROUPS;
            if (row >= ROWS) break;
            const uint tok = tok0 + row / SHARED;
            const uint h = kv * SHARED + row % SHARED;
            const uint abs_tok = p.first_tok + tok;
            const uint t_r = t_sh[row];
            const uint ce = comp_end_sh[row];
            const float bm = b_sh[row];
            device const float4 *rel_ptr = (device const float4 *)(act + p.rel + (abs_tok * HEADS + h) * REL_DIM);

            const uint k0 = lane * 2u;
            const uint k1 = k0 + 1u;
            float s0 = -1e30f;
            float s1 = -1e30f;
            if (base + k0 < ce) {
                s0 = s_sh[row * KVC2_KEYS + k0] * sk_sh[k0] + bm;
                const uint dist = t_r - (base + k0);
                if (dist < EXTENT) {
                    device const float4 *prof = (device const float4 *)(f + p.profiles + dist * REL_DIM);
                    s0 += dot(rel_ptr[0], prof[0]) + dot(rel_ptr[1], prof[1]) + dot(rel_ptr[2], prof[2])
                          + dot(rel_ptr[3], prof[3]);
                }
            }
            if (base + k1 < ce) {
                s1 = s_sh[row * KVC2_KEYS + k1] * sk_sh[k1] + bm;
                const uint dist = t_r - (base + k1);
                if (dist < EXTENT) {
                    device const float4 *prof = (device const float4 *)(f + p.profiles + dist * REL_DIM);
                    s1 += dot(rel_ptr[0], prof[0]) + dot(rel_ptr[1], prof[1]) + dot(rel_ptr[2], prof[2])
                          + dot(rel_ptr[3], prof[3]);
                }
            }
            const uint rb = row >> 3;
            const uint r8 = row & 7u;
            threadgroup half *p_row = p_sh + row * P_STRIDE;
            if (base < ce) {
                const float mt = simd_max(max(s0, s1));
                const half h0 = (base + k0 < ce) ? half(exp(s0 - mt)) : half(0.0f);
                const half h1 = (base + k1 < ce) ? half(exp(s1 - mt)) : half(0.0f);
                const float zt = simd_sum(float(h0) + float(h1));
                p_row[k0] = h0;
                p_row[k1] = h1;
                const float m_old = tops[r_l];
                const float m_new = max(m_old, mt);
                const float a = (totals[r_l] > 0.0f) ? exp(m_old - m_new) : 0.0f;
                const float b = exp(mt - m_new);
                tops[r_l] = m_new;
                totals[r_l] = a * totals[r_l] + b * zt;
                if (lane == 0u) {
                    keeps[rb * 64u + r8 * 8u + r8] = a;
                    betas[rb * 64u + r8 * 8u + r8] = b;
                    if (b != 0.0f) any_beta_sh = 1u;
                }
            } else {
                p_row[k0] = half(0.0f);
                p_row[k1] = half(0.0f);
                if (lane == 0u) {
                    keeps[rb * 64u + r8 * 8u + r8] = 1.0f;
                    betas[rb * 64u + r8 * 8u + r8] = 0.0f;
                }
            }
        }
        // Zero padded rows in p_sh and set identity keeps/betas for padded rows.
        for (uint i = tid; i < (MAX_ROWS - ROWS) * KVC2_KEYS; i += THREADS) {
            const uint pr = ROWS + i / KVC2_KEYS;
            const uint pc = i % KVC2_KEYS;
            p_sh[pr * P_STRIDE + pc] = half(0.0f);
        }
        if (tid >= ROWS && tid < MAX_ROWS) {
            const uint rb = tid >> 3;
            const uint r8 = tid & 7u;
            keeps[rb * 64u + r8 * 8u + r8] = 1.0f;
            betas[rb * 64u + r8 * 8u + r8] = 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. O_mat = keep * O_mat + beta * (P[ROWS, 64] @ (scale_v * V[64, V_PER_SG]))
        if (any_beta_sh != 0u && sg_v_dim < p.rank_v) {
            simdgroup_float8x8 delta[ROW_BLOCKS][V_TILES];
            for (uint b = 0u; b < ROW_BLOCKS; b++) {
                for (uint j = 0u; j < V_TILES; j++) delta[b][j] = simdgroup_float8x8(0);
            }
            for (uint kb = 0u; kb < KVC2_KEYS / 8u; kb++) {
                const uint key_local = lane >> 2; // 0..7
                const uint chunk = lane & 3u;     // 0..3
                const uint key_g = kb * 8u + key_local;
                if (V_PER_SG == 16u) {
                    const uint dst_off = key_local * 16u + chunk * 4u;
                    if (key_g < u_count) {
                        const float sv = sv_sh[key_g];
                        const uchar2 pair = *(device const uchar2 *)(code_v_head + ulong(base + key_g) * ulong(half_rv)
                                                                     + sg_v_byte + chunk * 2u);
                        unp[sg][dst_off] = half((float(pair.x & 0xFu) - 7.5f) * sv);
                        unp[sg][dst_off + 1u] = half((float(pair.x >> 4) - 7.5f) * sv);
                        unp[sg][dst_off + 2u] = half((float(pair.y & 0xFu) - 7.5f) * sv);
                        unp[sg][dst_off + 3u] = half((float(pair.y >> 4) - 7.5f) * sv);
                    } else {
                        unp[sg][dst_off] = half(0.0f);
                        unp[sg][dst_off + 1u] = half(0.0f);
                        unp[sg][dst_off + 2u] = half(0.0f);
                        unp[sg][dst_off + 3u] = half(0.0f);
                    }
                } else {
                    const uint dst_off = key_local * 32u + chunk * 8u;
                    if (key_g < u_count) {
                        const float sv = sv_sh[key_g];
                        const uchar4 quad = *(device const uchar4 *)(code_v_head + ulong(base + key_g) * ulong(half_rv)
                                                                     + sg_v_byte + chunk * 4u);
                        unp[sg][dst_off] = half((float(quad.x & 0xFu) - 7.5f) * sv);
                        unp[sg][dst_off + 1u] = half((float(quad.x >> 4) - 7.5f) * sv);
                        unp[sg][dst_off + 2u] = half((float(quad.y & 0xFu) - 7.5f) * sv);
                        unp[sg][dst_off + 3u] = half((float(quad.y >> 4) - 7.5f) * sv);
                        unp[sg][dst_off + 4u] = half((float(quad.z & 0xFu) - 7.5f) * sv);
                        unp[sg][dst_off + 5u] = half((float(quad.z >> 4) - 7.5f) * sv);
                        unp[sg][dst_off + 6u] = half((float(quad.w & 0xFu) - 7.5f) * sv);
                        unp[sg][dst_off + 7u] = half((float(quad.w >> 4) - 7.5f) * sv);
                    } else {
                        for (uint di = 0u; di < 8u; di++) unp[sg][dst_off + di] = half(0.0f);
                    }
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                for (uint b = 0u; b < ROW_BLOCKS; b++) {
                    simdgroup_half8x8 pm;
                    simdgroup_load(pm, p_sh + b * 8u * P_STRIDE + kb * 8u, P_STRIDE);
                    for (uint j = 0u; j < V_TILES; j++) {
                        simdgroup_half8x8 vj;
                        simdgroup_load(vj, unp[sg] + j * 8u, V_PER_SG);
                        simdgroup_multiply_accumulate(delta[b][j], pm, vj, delta[b][j]);
                    }
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
            for (uint b = 0u; b < ROW_BLOCKS; b++) {
                simdgroup_float8x8 keep_m, beta_m;
                simdgroup_load(keep_m, keeps + b * 64u, 8);
                simdgroup_load(beta_m, betas + b * 64u, 8);
                for (uint j = 0u; j < V_TILES; j++) {
                    simdgroup_multiply(o_mat[b][j], keep_m, o_mat[b][j]);
                    simdgroup_multiply_accumulate(o_mat[b][j], beta_m, delta[b][j], o_mat[b][j]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Store scores (m, z)
    if (lane == 0u) {
        for (uint r_l = 0u; r_l < ROWS_PER_SG; r_l++) {
            const uint row = sg + r_l * GROUPS;
            if (row >= ROWS) break;
            const uint tok = tok0 + row / SHARED;
            const uint h = kv * SHARED + row % SHARED;
            const ulong sc_base = ulong(p.scores) + ulong((tok * HEADS + h) * KVC_SPLITS + split) * 2ul;
            scratch[sc_base] = tops[r_l];
            scratch[sc_base + 1ul] = totals[r_l];
        }
    }

    // Store O_mat[ROW_BLOCKS][V_TILES] via unp[sg] (64 floats = 128 halfs).
    if (sg_v_dim < p.rank_v) {
        threadgroup float *o_tmp = (threadgroup float *)unp[sg];
        for (uint b = 0u; b < ROW_BLOCKS; b++) {
            for (uint j = 0u; j < V_TILES; j++) {
                const uint dim_base = sg_v_dim + j * 8u;
                simdgroup_store(o_mat[b][j], o_tmp, 8);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                for (uint idx = lane; idx < 64u; idx += 32u) {
                    const uint row = b * 8u + (idx >> 3);
                    const uint c = idx & 7u;
                    if (row < ROWS) {
                        const uint tok = tok0 + row / SHARED;
                        const uint h = kv * SHARED + row % SHARED;
                        scratch[ulong(p.sums) + ulong((tok * HEADS + h) * KVC_SPLITS + split) * ulong(p.rank_v)
                                + dim_base + c] = o_tmp[idx];
                    }
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
}

template [[host_name("kv_codec2_attend_w16_r128")]] kernel void kv_codec2_attend_impl<16u, 128u, 16u>(
    device const float *, device const float *, device const uchar *, device float *,
    constant KvCodec2Attend &, uint2, uint, uint, uint);
template [[host_name("kv_codec2_attend_w8_r128")]] kernel void kv_codec2_attend_impl<8u, 128u, 16u>(
    device const float *, device const float *, device const uchar *, device float *,
    constant KvCodec2Attend &, uint2, uint, uint, uint);
template [[host_name("kv_codec2_attend_w4_r128")]] kernel void kv_codec2_attend_impl<4u, 128u, 16u>(
    device const float *, device const float *, device const uchar *, device float *,
    constant KvCodec2Attend &, uint2, uint, uint, uint);
template [[host_name("kv_codec2_attend_w2_r128")]] kernel void kv_codec2_attend_impl<2u, 128u, 16u>(
    device const float *, device const float *, device const uchar *, device float *,
    constant KvCodec2Attend &, uint2, uint, uint, uint);
template [[host_name("kv_codec2_attend_w1_r128")]] kernel void kv_codec2_attend_impl<1u, 128u, 16u>(
    device const float *, device const float *, device const uchar *, device float *,
    constant KvCodec2Attend &, uint2, uint, uint, uint);
template [[host_name("kv_codec2_attend_w8")]] kernel void kv_codec2_attend_impl<8u, 256u, 32u>(
    device const float *, device const float *, device const uchar *, device float *,
    constant KvCodec2Attend &, uint2, uint, uint, uint);
template [[host_name("kv_codec2_attend_w4")]] kernel void kv_codec2_attend_impl<4u, 256u, 32u>(
    device const float *, device const float *, device const uchar *, device float *,
    constant KvCodec2Attend &, uint2, uint, uint, uint);
template [[host_name("kv_codec2_attend_w2")]] kernel void kv_codec2_attend_impl<2u, 256u, 32u>(
    device const float *, device const float *, device const uchar *, device float *,
    constant KvCodec2Attend &, uint2, uint, uint, uint);
template [[host_name("kv_codec2_attend_w1")]] kernel void kv_codec2_attend_impl<1u, 256u, 32u>(
    device const float *, device const float *, device const uchar *, device float *,
    constant KvCodec2Attend &, uint2, uint, uint, uint);

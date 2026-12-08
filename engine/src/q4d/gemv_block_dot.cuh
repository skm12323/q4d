// Included inside gemv.cu's anonymous namespace, after the GGUF load helpers.
// Every output has eight FP32 chains, one per (q8_1 block index % 8).
// The last add tree is identical for a warp, two warps, and an MMA CTA.
inline bool block_dot_enabled() {
    static const bool on = [] { const char* e = std::getenv("Q4D_MMA"); return !e || e[0] != '0'; }();
    return on;
}

__host__ __device__ inline bool block_dot_type(WType type) {
    return type == WType::Q8_0 || type == WType::Q6_K || type == WType::Q5_K || type == WType::Q4_K;
}

constexpr uint64_t IDENTITY_ROWS = 0xfedcba9876543210ull;
static_assert(VMAX_DEEP <= 16 && TOPK == 8);
__device__ __forceinline__ int token_row(uint64_t rows, int t) {
    return int((rows >> (4 * t)) & 15);
}

template<int Q>
__device__ __forceinline__ const uint8_t* quant_block(const uint8_t* row, int b) {
    if constexpr (Q == 8) return row + 34 * b;
    return row + (b / 8) * (Q == 6 ? 210 : Q == 5 ? 176 : 144);
}

template<int Q>
__device__ __forceinline__ int quant_word(const uint8_t* p, int b, int word) {
    constexpr unsigned lo = 0x0f0f0f0fu;
    const int g = b & 7;
    if constexpr (Q == 8) {
        return load_word_u16(p + 2 + 4 * word);
    } else if constexpr (Q == 6) {
        const unsigned ql = load_word_u16(p + 64 * (g / 4) + 32 * (g & 1) + 4 * word);
        const unsigned qh = load_word_u16(p + 128 + 32 * (g / 4) + 4 * word);
        const unsigned v = ((ql >> (4 * ((g >> 1) & 1))) & lo)
                         | (((qh >> (2 * (g & 3))) & 0x03030303u) << 4);
        return __vsub4(v, 0x20202020u);
    } else {
        const unsigned q = reinterpret_cast<const unsigned*>(p + (Q == 5 ? 48 : 16))[8 * (g / 2) + word];
        unsigned v = (q >> (4 * (g & 1))) & lo;
        if constexpr (Q == 5) {
            const unsigned h = reinterpret_cast<const unsigned*>(p + 16)[word];
            v |= ((h >> g) & 0x01010101u) << 4;
        }
        return v;
    }
}

struct BlockScale { float d, second; };

template<int Q>
__device__ __forceinline__ BlockScale block_scale(const uint8_t* p, int b) {
    if constexpr (Q == 8) {
        return {h2f(*reinterpret_cast<const uint16_t*>(p)), 0.f};
    } else if constexpr (Q == 6) {
        const float d = h2f(*reinterpret_cast<const uint16_t*>(p + 208));
        const auto* sc = reinterpret_cast<const int8_t*>(p + 192) + 2 * (b & 7);
        return {d * sc[0], d * sc[1]};
    } else {
        int s, m;
        scale_min_k4(b & 7, p + 4, s, m);
        return {h2f(*reinterpret_cast<const uint16_t*>(p)) * s,
               -h2f(*reinterpret_cast<const uint16_t*>(p + 2)) * m};
    }
}

template<int Q>
__device__ __forceinline__ float add_block(float acc, BlockScale w, float dx, float sx, int dot, int high) {
    acc = __fmaf_rn(__fmul_rn(w.d, dx), float(dot), acc);
    if constexpr (Q == 6) acc = __fmaf_rn(__fmul_rn(w.second, dx), float(high), acc);
    if constexpr (Q == 4 || Q == 5) acc = __fmaf_rn(w.second, sx, acc);
    return acc;
}

__device__ __forceinline__ void store_block_dot(const Gemv2Args& j, int nr, int r, int t, float v) {
    const auto& a = j.a;
    if (a.y_scale) v = __fmul_rn(v, a.y_scale[t * j.y_scale_stride + a.y_scale_idx]);
    float& y = a.y[t * (j.y_stride ? j.y_stride : nr) + r];
    if (a.mode) y += v; else y = v;
}

// A single warp covers all eight chains with four lanes per block, taking
// adjacent word pairs so the first eight products accumulate in dp4a.
// The two-warp shared-expert shape uses eight lanes per block instead.
template<int Q, int CAP, int WPR>
__device__ __forceinline__ void scalar_block_row(const uint8_t* row, const Q8_1Block* x, int nx,
        int nh, uint64_t yrows, const float* hc, const Gemv2Args& j, int nr, int r, float* red) {
    constexpr int WIDTH = 4 * WPR;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int word = (lane % WIDTH) * (8 / WIDTH);
    float sum[CAP] = {};
    for (int base = 4 * (warp % WPR); base < nx; base += 8) {
        const int b = base + lane / WIDTH;
        const unsigned mask = FULL_WARP >> (32 - WIDTH * min(32 / WIDTH, nx - base));
        if (b >= nx) continue;
        const uint8_t* blk = quant_block<Q>(row, b);
        const int w0 = quant_word<Q>(blk, b, word);
        int w1 = 0;
        if constexpr (WPR == 1) w1 = quant_word<Q>(blk, b, word + 1);
        const BlockScale scale = block_scale<Q>(blk, b);
#pragma unroll
        for (int t = 0; t < CAP; ++t) {
            if (t >= nh) break;
            const auto& a = x[t * nx + b];
            int dot;
            if constexpr (WPR == 1) {
                const int2 q = reinterpret_cast<const int2*>(a.qs)[word / 2];
                dot = __dp4a(w1, q.y, __dp4a(w0, q.x, 0));
            } else dot = __dp4a(w0, a.qs[word], 0);
#pragma unroll
            for (int offset = 1; offset < (Q == 6 ? WIDTH / 2 : WIDTH); offset *= 2)
                dot += __shfl_down_sync(mask, dot, offset, WIDTH);
            int high = 0;
            if constexpr (Q == 6) high = __shfl_sync(mask, dot, WIDTH / 2, WIDTH);
            BlockScale s = scale;
            if constexpr (Q == 8) if (hc) s.d = __fmul_rn(s.d, hc[t * HC + b / (N_EMBD / 32)]);
            sum[t] = add_block<Q>(sum[t], s, a.d, a.s, dot, high);
        }
    }
#pragma unroll
    for (int t = 0; t < CAP; ++t) {
        if (t >= nh) break;
        float v = sum[t];
        v = __fadd_rn(v, __shfl_down_sync(FULL_WARP, v, 2 * WIDTH));
        v = __fadd_rn(v, __shfl_down_sync(FULL_WARP, v, WIDTH));
        if constexpr (WPR == 1) v = __fadd_rn(v, __shfl_down_sync(FULL_WARP, v, 16));
        else if (!lane) red[t * (blockDim.x / 32) + warp] = v;
        sum[t] = v;
    }
    if constexpr (WPR == 2) __syncthreads();
    if (!lane && !(warp % WPR) && r < nr) {
#pragma unroll
        for (int t = 0; t < CAP; ++t) {
            if (t >= nh) break;
            float v = sum[t];
            if constexpr (WPR == 2) v = __fadd_rn(v, red[t * (blockDim.x / 32) + warp + 1]);
            store_block_dot(j, nr, r, token_row(yrows, t), v);
        }
    }
    if constexpr (WPR == 2) __syncthreads();
}

struct Dot4 { int v[4]; };

__device__ __forceinline__ Dot4 mma32(int a0, int a1, int a2, int a3, int b0, int b1) {
    Dot4 d;
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%10,%10,%10,%10};"
        : "=r"(d.v[0]), "=r"(d.v[1]), "=r"(d.v[2]), "=r"(d.v[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(0));
    return d;
}

__device__ __forceinline__ Dot4 mma16(int a0, int a1, int b) {
    Dot4 d;
    asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3},{%4,%5},{%6},{%7,%7,%7,%7};"
        : "=r"(d.v[0]), "=r"(d.v[1]), "=r"(d.v[2]), "=r"(d.v[3])
        : "r"(a0), "r"(a1), "r"(b), "r"(0));
    return d;
}

// Eight warps split K. D registers belong to (group [+8], 2*quad_lane [+1]).
// Shuffle B scales from the lanes that loaded the corresponding B columns.
template<int Q, int PANELS>
__device__ __forceinline__ void mma_tile(const uint8_t* weights, size_t rb, int nx,
        const Q8_1Block* x, int nh, uint64_t xrows, uint64_t yrows, const float* hc,
        const Gemv2Args& j, int nr, int first, float* partial) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int group = lane / 4, word = lane & 3;
    const auto* row0 = weights + size_t(min(first + group, nr - 1)) * rb;
    const auto* row1 = weights + size_t(min(first + group + 8, nr - 1)) * rb;
    float sum[PANELS][4] = {};
    for (int b = warp; b < nx; b += 8) {
        const auto* blk0 = quant_block<Q>(row0, b);
        const auto* blk1 = quant_block<Q>(row1, b);
        const int a0 = quant_word<Q>(blk0, b, word), a1 = quant_word<Q>(blk1, b, word);
        const int a2 = quant_word<Q>(blk0, b, word + 4), a3 = quant_word<Q>(blk1, b, word + 4);
        const BlockScale ws[2] = {block_scale<Q>(blk0, b), block_scale<Q>(blk1, b)};
#pragma unroll
        for (int p = 0; p < PANELS; ++p) {
            if (8 * p >= nh) break;
            const int t = min(p * 8 + group, nh - 1); // valid duplicate for padded B columns
            const auto& act = x[token_row(xrows, t) * nx + b];
            const int b0 = act.qs[word], b1 = act.qs[word + 4];
            Dot4 dot, hi{};
            if constexpr (Q == 6) {
                dot = mma16(a0, a1, b0);
                hi = mma16(a2, a3, b1);
            } else dot = mma32(a0, a1, a2, a3, b0, b1);
            float norm = 1.f;
            if constexpr (Q == 8) if (hc) norm = hc[t * HC + b / (N_EMBD / 32)];
#pragma unroll
            for (int c = 0; c < 2; ++c) {
                const int src = 4 * (2 * word + c);
                const float dx = __shfl_sync(FULL_WARP, act.d, src);
                float sx = 0.f, h = 1.f;
                if constexpr (Q == 4 || Q == 5) sx = __shfl_sync(FULL_WARP, act.s, src);
                if constexpr (Q == 8) if (hc) h = __shfl_sync(FULL_WARP, norm, src);
#pragma unroll
                for (int m = 0; m < 2; ++m) {
                    const int i = 2 * m + c;
                    BlockScale s = ws[m];
                    if constexpr (Q == 8) if (hc) s.d = __fmul_rn(s.d, h);
                    sum[p][i] = add_block<Q>(sum[p][i], s, dx, sx, dot.v[i], hi.v[i]);
                }
            }
        }
    }
#pragma unroll
    for (int p = 0; p < PANELS; ++p) {
        if (8 * p >= nh) break;
#pragma unroll
        for (int i = 0; i < 4; ++i) partial[warp * 128 + 32 * i + lane] = sum[p][i];
        __syncthreads();
        if (warp < 4) {
            const int r = first + group + 8 * (warp / 2), t = 8 * p + 2 * word + (warp & 1);
            if (r < nr && t < nh) {
                const float* v = partial + warp * 32 + lane;
                constexpr int S = 128; // stride between successive K residues
                const float lo = __fadd_rn(__fadd_rn(v[0], v[2*S]), __fadd_rn(v[S], v[3*S]));
                const float high = __fadd_rn(__fadd_rn(v[4*S], v[6*S]), __fadd_rn(v[5*S], v[7*S]));
                store_block_dot(j, nr, r, token_row(yrows, t), __fadd_rn(lo, high));
            }
        }
        __syncthreads(); // partial can be reused by the next panel or tile
    }
}

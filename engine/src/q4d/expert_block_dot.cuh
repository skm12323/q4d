// Included after the expert pipeline and fused-router helpers in gemv.cu.
// Packed nibble t is the original token index of hit t (and the output row).
__device__ __forceinline__ uint64_t expert_hit_rows(const Gemv2Args& j, int tokens, int& nh) {
    if (!j.umap) return IDENTITY_ROWS;
    const int lane = threadIdx.x & 31;
    unsigned mask = 0;
    for (int base = 0; base < tokens; base += 4) {
        const int idx = base * TOPK + lane;
        const unsigned hits = __ballot_sync(FULL_WARP, idx < tokens * TOPK && j.umap[idx] == j.a.mat_slot);
#pragma unroll
        for (int k = 0; k < 4; ++k) mask |= unsigned(((hits >> (8 * k)) & 255) != 0) << (base + k);
    }
    nh = __popc(mask);
    if (nh == tokens) return IDENTITY_ROWS;
    uint64_t rows = 0;
    for (int t = 0; mask; mask &= mask - 1, ++t) rows |= uint64_t(__ffs(mask) - 1) << (4 * t);
    return rows;
}

template<int NX>
__device__ __forceinline__ void expert_fused_x(const Gemv2Args& j, Q8_1Block* dst, int nh, uint64_t rows) {
    const int lane = threadIdx.x & 31;
    for (int i = threadIdx.x / 32; i < nh * NX; i += blockDim.x / 32) {
        const int k = (token_row(rows, i / NX) * NX + i % NX) * 32 + lane;
        fu_quant_warp_q8_1(fu_silu(j.sg[k]) * j.su[k], dst + i);
    }
    __syncthreads();
}

template<int Q, bool DOWN, int CAP, bool PIPE>
__device__ __forceinline__ void block_expert_stripe(const Gemv2Args& j, int mat, int stripe, int stripes,
        int nh, uint64_t rows, uint8_t* buf, uint64_t* bar, float* red) {
    constexpr int NX = DOWN ? 16 : 64, NR = DOWN ? 2048 : 512;
    constexpr int RB = Q == 8 ? NX * 34 : expert_rb(DOWN, Q);
    constexpr int TILE = expert_tile_rows(DOWN, Q == 8, PIPE);
    constexpr int BYTES = TILE * RB, STAGES = PIPE ? EXPERT_PIPE_STAGES : 2;
    constexpr int WARPS = PIPE ? EXPERT_PIPE_WARPS : 8;
    constexpr int WPR = Q == 8 && !DOWN ? 2 : 1;
    const uint8_t* weights = j.a.w.p + size_t(mat) * j.a.w.mat_bytes;
    const bool fused = DOWN && j.sg;

    if constexpr (CAP > 4) {
        if (nh >= 5) {
            // The hot branch needs only the CTA reduction and optional fused X.
            // Reuse the cold pipeline's allocation. Each warp consumes one K residue.
            const int first = stripe * (NR / 16) / stripes;
            const int end = (stripe + 1) * (NR / 16) / stripes;
            if (first == end) return;
            auto* x = reinterpret_cast<Q8_1Block*>(buf + 1024 * sizeof(float));
            if (fused) expert_fused_x<NX>(j, x, nh, rows);
            for (int tile = first; tile < end; ++tile) {
                mma_tile<Q, (CAP + 7) / 8>(weights, RB, NX, fused ? x : j.qx, nh,
                        fused ? IDENTITY_ROWS : rows, rows, nullptr, j, NR, tile * 16,
                        reinterpret_cast<float*>(buf));
            }
            return;
        }
    }

    const int first = stripe * (NR / TILE) / stripes;
    const int count = (stripe + 1) * (NR / TILE) / stripes - first;
    if (!count) return;
    auto* x = reinterpret_cast<Q8_1Block*>(buf + STAGES * BYTES);
    expert_init_barriers<STAGES>(bar);
    const int s = threadIdx.x;
    if (s < STAGES && s < count) {
        // Stage the hit activations once, in the same order as the output map.
        constexpr int XBYTES = NX * sizeof(Q8_1Block);
        const auto* src = weights + (first + s) * BYTES;
        if (s == 0 && !fused && rows != IDENTITY_ROWS) {
            asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                         :: "r"(sm_addr(bar)), "r"(BYTES + nh * XBYTES) : "memory");
            expert_copy(buf, src, BYTES, bar);
            for (int t = 0; t < nh; ++t)
                expert_copy(x + t * NX, j.qx + token_row(rows, t) * NX, XBYTES, bar);
        } else {
            expert_fill(buf + s * BYTES, src, BYTES, bar + s, x, j.qx, !s && !fused ? nh * XBYTES : 0);
        }
    }
    if (fused) expert_fused_x<NX>(j, x, nh, rows);
    for (int tile = 0; tile < count; ++tile) {
        const int slot = tile % STAGES;
        asm volatile("{ .reg .pred p; Lwait: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;"
                     " @!p bra Lwait; }" :: "r"(sm_addr(bar + slot)), "r"((tile / STAGES) & 1) : "memory");
        for (int base = 0; base < TILE; base += WARPS / WPR) {
            const int r = base + threadIdx.x / (32 * WPR);
            const auto* row = buf + slot * BYTES + r * RB;
            scalar_block_row<Q, (CAP <= 4 ? CAP : 4), WPR>(row, x, NX, nh,
                    rows, nullptr, j, NR, (first + tile) * TILE + r, red);
        }
        const int next = tile + STAGES;
        if (next < count) {
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            __syncthreads();
            if (!threadIdx.x) expert_fill(buf + slot * BYTES, weights + (first + next) * BYTES,
                                         BYTES, bar + slot, x, j.qx, 0);
        }
    }
}

template<int CAP, bool PIPE>
__global__ void __launch_bounds__(PIPE ? 128 : 256, 4)
k_expert_block(ExpertGemvPlan p, const Gemv2Args* jobs, int tokens) {
    constexpr int WARPS = PIPE ? EXPERT_PIPE_WARPS : 8;
    extern __shared__ __align__(128) uint8_t buf[];
    __shared__ uint64_t bar[PIPE ? EXPERT_PIPE_STAGES : 2];
    __shared__ float red[WARPS * (CAP <= 4 ? CAP : 4)];
    const int shared_stripes = (PIPE && p.down ? 1 : 2) * p.stripes;
    const int dense_block = int(blockIdx.x) - p.scalar;
    const int routed_block = dense_block - p.shared * shared_stripes;
    const bool routed = routed_block >= 0;
    const bool shared = !routed && dense_block >= 0;
    const int job = routed ? routed_block / p.stripes : p.routed + (shared ? dense_block / shared_stripes : p.shared);
    const auto& j = jobs[job];
    const int stripes = shared ? shared_stripes : p.stripes;
    const int stripe = (shared ? dense_block : routed_block) % stripes;
    if constexpr (CAP == 1 && !PIPE) {
        if (shared && !p.down && p.pf_shared) {
            constexpr int TILE = expert_tile_rows(false, true, false), NT = 512 / TILE;
            const int first = stripe * NT / stripes, end = (stripe + 1) * NT / stripes;
            const uint8_t* row = j.a.w.p + size_t(j.a.mat) * j.a.w.mat_bytes;
            for (int i = first * TILE * 64 * 34 + threadIdx.x * 128; i < end * TILE * 64 * 34; i += 256 * 128)
                asm volatile("prefetch.global.L2 [%0];" :: "l"(row + i));
        }
    }
    pdl_sync();
    if (!routed && !shared) {
        const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
        for (int t = 0; t < tokens; ++t) {
            if (warp < 2) {
                float v = row_dot_float(j.a.w.p, WType::F32, 2048, j.a.x + t * 2048, lane, warp, 2);
                v = warp_sum(v);
                if (!lane) red[warp] = v;
            }
            __syncthreads();
            if (!threadIdx.x) j.a.y[t * (j.y_stride ? j.y_stride : 1)] = red[0] + red[1];
            __syncthreads();
        }
        return;
    }
    int mat;
    if constexpr (CAP == 1 && !PIPE) {
        if (routed && p.rl) {
            __shared__ int ids[TOPK]; __shared__ float rw[TOPK];
            fu_router(p.rl, ids, rw);
            __syncthreads();
            if (!routed_block && threadIdx.x < TOPK) {
                p.ids_out[threadIdx.x] = ids[threadIdx.x];
                p.rw_out[threadIdx.x] = rw[threadIdx.x];
            }
            mat = ids[j.a.mat_slot];
        } else mat = routed ? j.a.mat_ids[j.a.mat_slot] : j.a.mat;
    } else mat = routed ? j.a.mat_ids[j.a.mat_slot] : j.a.mat;
    if (j.skip_neg && mat < 0) return;
    int nh = tokens;
    const uint64_t rows = routed && p.v3 ? expert_hit_rows(j, tokens, nh) : IDENTITY_ROWS;
    if (!nh) return;
    if (p.down) {
        if (shared) block_expert_stripe<8,true,CAP,PIPE>(j, mat, stripe, stripes, nh, rows, buf, bar, red);
        else if (p.kt == 6) block_expert_stripe<6,true,CAP,PIPE>(j, mat, stripe, stripes, nh, rows, buf, bar, red);
        else block_expert_stripe<5,true,CAP,PIPE>(j, mat, stripe, stripes, nh, rows, buf, bar, red);
    } else {
        if (shared) block_expert_stripe<8,false,CAP,PIPE>(j, mat, stripe, stripes, nh, rows, buf, bar, red);
        else if (p.kt == 5) block_expert_stripe<5,false,CAP,PIPE>(j, mat, stripe, stripes, nh, rows, buf, bar, red);
        else block_expert_stripe<4,false,CAP,PIPE>(j, mat, stripe, stripes, nh, rows, buf, bar, red);
    }
}

#include "q4d/gemv.hpp"

#include <array>
#include <cstring>
#include <random>
#include <vector>

using namespace q4d;

namespace {

constexpr int MAX_T = 4, MAX_EXPERTS = TOPK * MAX_T, REPLAYS = 30;
constexpr uint32_t UNWRITTEN = 0xffffffffu;

struct Stage {
    const char* name;
    WType type;
    int block_bytes;
    bool down;

    int in() const { return down ? FF_EXP : N_EMBD; }
    int out() const { return down ? N_EMBD : FF_EXP; }
    int matrices() const { return down ? 1 : 2; }
};

struct LayerWeights {
    WView routed[2], shared[2], scalar;
};

void fill_quant(uint8_t* dst, const WView& w, std::mt19937& rng) {
    const int width = w.type == WType::Q8_0 ? 32 : 256;
    const size_t block_bytes = w.row_bytes / (w.in / width);
    const size_t bytes = w.n_mat * w.mat_bytes;
    size_t i = 0;
    for (; i + sizeof(uint32_t) <= bytes; i += sizeof(uint32_t)) {
        const uint32_t bits = rng();
        std::memcpy(dst + i, &bits, sizeof bits);
    }
    for (; i < bytes; ++i) dst[i] = static_cast<uint8_t>(rng());
    const auto half = [&] { return static_cast<uint16_t>(0x2000 + (rng() & 0xfff)); };
    for (size_t b = 0; b < bytes; b += block_bytes) {
        const uint16_t d = half();
        const size_t scale = w.type == WType::Q6_K ? 208 : 0;
        std::memcpy(dst + b + scale, &d, sizeof d);
        if (w.type == WType::Q4_K || w.type == WType::Q5_K) {
            const uint16_t dmin = half();
            std::memcpy(dst + b + 2, &dmin, sizeof dmin);
        }
    }
}

uint8_t* make_weights(const Stage& stage, std::array<LayerWeights, N_LAYER>& weights,
                      cudaStream_t st, std::mt19937& rng) {
    const size_t routed_row = stage.in() / 256 * stage.block_bytes;
    const size_t shared_row = stage.in() / 32 * 34;
    const size_t scalar_bytes = stage.down ? 0 : stage.in() * sizeof(float);
    const size_t layer_bytes = stage.matrices() * stage.out() * (MAX_EXPERTS * routed_row + shared_row) + scalar_bytes;
    uint8_t* device;
    Q4D_CK(cudaMalloc(&device, N_LAYER * layer_bytes));
    std::vector<uint8_t> host(layer_bytes);
    std::uniform_real_distribution<float> f(-1.f, 1.f);
    for (int l = 0; l < N_LAYER; ++l) {
        uint8_t* layer = device + l * layer_bytes;
        size_t off = 0;
        const auto quant = [&](WType type, int mats, size_t row) {
            WView w{layer + off, type, stage.in(), stage.out(), mats, row, row * stage.out()};
            fill_quant(host.data() + off, w, rng);
            off += mats * w.mat_bytes;
            return w;
        };
        for (int m = 0; m < stage.matrices(); ++m) {
            weights[l].routed[m] = quant(stage.type, MAX_EXPERTS, routed_row);
            weights[l].shared[m] = quant(WType::Q8_0, 1, shared_row);
        }
        if (!stage.down) {
            weights[l].scalar = {layer + off, WType::F32, stage.in(), 1, 1, scalar_bytes, scalar_bytes};
            for (int i = 0; i < stage.in(); ++i) {
                const float v = f(rng);
                std::memcpy(host.data() + off + i * sizeof v, &v, sizeof v);
            }
        }
        Q4D_CK(cudaMemcpyAsync(layer, host.data(), layer_bytes, cudaMemcpyHostToDevice, st));
        Q4D_CK(cudaStreamSynchronize(st));
    }
    return device;
}

struct Inputs {
    float *x = nullptr, *su = nullptr, *scale = nullptr;
    Q8_1Block* qx = nullptr;
    int32_t* ids = nullptr;
};

Inputs make_inputs(const Stage& stage, int T, int slots, cudaStream_t st, std::mt19937& rng) {
    Inputs d;
    const int active = T * TOPK;
    const int inputs = stage.down ? slots + 1 : 1;
    const size_t stride = T * stage.in();
    std::vector<int32_t> ids(N_LAYER * slots, -1);
    for (int l = 0; l < N_LAYER; ++l)
        for (int u = 0; u < active; ++u) ids[l * slots + u] = (5 * u + l) % active;
    Q4D_CK(cudaMalloc(&d.ids, ids.size() * sizeof(int32_t)));
    Q4D_CK(cudaMemcpyAsync(d.ids, ids.data(), ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice, st));
    std::uniform_real_distribution<float> f(-2.f, 2.f);
    std::vector<float> x(inputs * stride);
    for (float& v : x) v = f(rng);
    Q4D_CK(cudaMalloc(&d.x, x.size() * sizeof(float)));
    Q4D_CK(cudaMemcpyAsync(d.x, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice, st));
    std::vector<float> su, scale;
    if (stage.down) {
        if (moe_fuse_enabled()) {
            su.resize(x.size());
            for (float& v : su) v = f(rng);
            Q4D_CK(cudaMalloc(&d.su, su.size() * sizeof(float)));
            Q4D_CK(cudaMemcpyAsync(d.su, su.data(), su.size() * sizeof(float), cudaMemcpyHostToDevice, st));
        }
        scale.resize(slots * T);
        for (float& v : scale) v = (f(rng) + 2.f) * 0.25f;
        Q4D_CK(cudaMalloc(&d.scale, scale.size() * sizeof(float)));
        Q4D_CK(cudaMemcpyAsync(d.scale, scale.data(), scale.size() * sizeof(float), cudaMemcpyHostToDevice, st));
    }
    Q4D_CK(cudaMalloc(&d.qx, x.size() / 32 * sizeof(Q8_1Block)));
    for (int u = 0; u < inputs; ++u)
        gemv2_quantize(d.x + u * stride, d.qx + u * (stride / 32), stage.in(), T, st);
    Q4D_CK(cudaStreamSynchronize(st));
    return d;
}

cudaGraphExec_t capture(cudaStream_t st, const std::array<ExpertGemvPlan, N_LAYER>& plans,
                        const Gemv2Args* jobs, int n_jobs, int T, bool use_pipe) {
    cudaGraph_t graph;
    Q4D_CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
    for (int l = 0; l < N_LAYER; ++l) {
        ExpertGemvPlan p = plans[l];
        if (!use_pipe) p.pipe = false;
        gemv2_expert_batch(p, jobs + l * n_jobs, n_jobs, 0, T, st);
    }
    Q4D_CK(cudaStreamEndCapture(st, &graph));
    cudaGraphExec_t exec;
    Q4D_CK(cudaGraphInstantiate(&exec, graph, 0));
    Q4D_CK(cudaGraphDestroy(graph));
    return exec;
}

bool bench(const Stage& stage, const std::array<LayerWeights, N_LAYER>& weights, int T, cudaStream_t st,
           cudaEvent_t start, cudaEvent_t end, std::mt19937& rng) {
    const int active = T * TOPK;
    const int slots = T == 2 ? MAX_EXPERTS : active;  // mirrors decode_verify.cpp
    const int n_jobs = (slots + 1) * stage.matrices() + !stage.down;
    const size_t output_stride = T * stage.out();
    const size_t output_count = N_LAYER * n_jobs * output_stride;
    const size_t output_bytes = output_count * sizeof(float);
    const Inputs d = make_inputs(stage, T, slots, st, rng);

    float* output[2];
    Gemv2Args* device_jobs[2];
    cudaGraphExec_t graphs[2];
    std::array<ExpertGemvPlan, N_LAYER> plans;
    std::vector<Gemv2Args> host_jobs(N_LAYER * n_jobs);
    for (int v = 0; v < 2; ++v) {
        Q4D_CK(cudaMalloc(&output[v], output_bytes));
        for (int l = 0; l < N_LAYER; ++l) {
            Gemv2Args* layer = host_jobs.data() + l * n_jobs;
            int j = 0;
            for (int u = 0; u <= slots; ++u) {
                for (int m = 0; m < stage.matrices(); ++m, ++j) {
                    Gemv2Args& a = layer[j];
                    a.a.w = u < slots ? weights[l].routed[m] : weights[l].shared[m];
                    a.a.y = output[v] + (l * n_jobs + j) * output_stride;
                    if (u < slots) {
                        a.a.mat_ids = d.ids + l * slots;
                        a.a.mat_slot = u;
                        a.skip_neg = T > 1;
                        if (stage.down) { a.a.y_scale = d.scale + u * T; a.y_scale_stride = 1; }
                    }
                    const size_t input = stage.down ? u * T * stage.in() : 0;
                    a.qx = d.qx + input / 32;
                    if (d.su) { a.sg = d.x + input; a.su = d.su + input; }
                }
            }
            if (!stage.down) {
                layer[j].a.w = weights[l].scalar;
                layer[j].a.x = d.x;
                layer[j].a.y = output[v] + (l * n_jobs + j) * output_stride;
                layer[j].y_stride = 8;
            }
            if (v == 0) {
                plans[l] = make_expert_gemv_plan(layer, n_jobs);
                if (!plans[l].stripes) {
                    std::fprintf(stderr, "%s T=%d: no expert plan (check Q4D_EXPERT_GEMV)\n", stage.name, T);
                    std::abort();
                }
            }
        }
        Q4D_CK(cudaMalloc(&device_jobs[v], host_jobs.size() * sizeof(Gemv2Args)));
        Q4D_CK(cudaMemcpyAsync(device_jobs[v], host_jobs.data(), host_jobs.size() * sizeof(Gemv2Args), cudaMemcpyHostToDevice, st));
        Q4D_CK(cudaStreamSynchronize(st));
        graphs[v] = capture(st, plans, device_jobs[v], n_jobs, T, v == 1);
        Q4D_CK(cudaMemsetAsync(output[v], 0xff, output_bytes, st));
        for (int i = 0; i < 3; ++i) Q4D_CK(cudaGraphLaunch(graphs[v], st));
        Q4D_CK(cudaStreamSynchronize(st));
    }

    double total_us[2] = {};
    for (int rep = 0; rep < REPLAYS; ++rep) {
        for (int k = 0; k < 2; ++k) {
            const int v = (rep + k) % 2;
            Q4D_CK(cudaEventRecord(start, st));
            Q4D_CK(cudaGraphLaunch(graphs[v], st));
            Q4D_CK(cudaEventRecord(end, st));
            Q4D_CK(cudaEventSynchronize(end));
            float ms;
            Q4D_CK(cudaEventElapsedTime(&ms, start, end));
            total_us[v] += 1000.0 * ms;
        }
    }

    std::vector<uint32_t> old_y(output_count), new_y(output_count);
    Q4D_CK(cudaMemcpy(old_y.data(), output[0], output_bytes, cudaMemcpyDeviceToHost));
    Q4D_CK(cudaMemcpy(new_y.data(), output[1], output_bytes, cudaMemcpyDeviceToHost));
    bool match = true;
    for (size_t i = 0; i < output_count; ++i) {
        const int job = (i / output_stride) % n_jobs;
        const size_t offset = i % output_stride;
        const bool scalar = !stage.down && job == n_jobs - 1;
        const bool written = scalar ? offset < size_t(8 * T) && offset % 8 == 0
                                    : job / stage.matrices() < active || job / stage.matrices() == slots;
        if (old_y[i] != new_y[i] || (old_y[i] != UNWRITTEN) != written) {
            std::fprintf(stderr, "%s T=%d: layer %zu job %d output %zu, old=%08x new=%08x expected %s\n",
                         stage.name, T, i / (output_stride * n_jobs), job, offset, old_y[i], new_y[i],
                         written ? "written" : "untouched");
            match = false;
            break;
        }
    }
    std::printf("%-12s %d %3d %3d %11.3f %11.3f   %s\n", stage.name, T, active, slots,
                total_us[0] / (REPLAYS * N_LAYER), total_us[1] / (REPLAYS * N_LAYER), match ? "PASS" : "FAIL");
    for (int v = 0; v < 2; ++v) {
        Q4D_CK(cudaGraphExecDestroy(graphs[v]));
        Q4D_CK(cudaFree(device_jobs[v]));
        Q4D_CK(cudaFree(output[v]));
    }
    Q4D_CK(cudaFree(d.qx));
    Q4D_CK(cudaFree(d.ids));
    Q4D_CK(cudaFree(d.x));
    if (d.scale) Q4D_CK(cudaFree(d.scale));
    if (d.su) Q4D_CK(cudaFree(d.su));
    return match;
}

bool check_umap(const Stage& stage, const LayerWeights& w, int T, cudaStream_t st, std::mt19937& rng) {
    const int slots = T == 2 ? MAX_EXPERTS : T * TOPK;
    const int n_jobs = (slots + 1) * stage.matrices() + !stage.down;
    const size_t output_stride = T * stage.out();
    const size_t output_count = n_jobs * output_stride;
    const size_t output_bytes = output_count * sizeof(float);

    // 构造带稀疏命中和非连续空槽（-1）的 umap / ids，覆盖验证路径常见分布
    std::vector<int32_t> umap(T * TOPK, 0);
    std::vector<int32_t> ids(slots, -1);
    std::vector<uint8_t> hit(slots * T, 0);
    for (int r = 0; r < T; ++r) {
        for (int k = 0; k < TOPK; ++k) {
            // 覆盖 nh=1..T、非连续命中行（如 {0,2}）及非连续空槽（-1）
            const int u = (k == 7 && r == 2) ? 0 : ((r * 4 + k * 2 + (k >= 6 ? (r & 1) : 0)) % slots);
            umap[r * TOPK + k] = u;
            hit[u * T + r] = 1;
            ids[u] = (3 * u + 7) % MAX_EXPERTS;
        }
    }

    const int inputs = stage.down ? slots + 1 : 1;
    const size_t x_stride = T * stage.in();
    std::uniform_real_distribution<float> f(-2.f, 2.f);
    std::vector<float> hx(inputs * x_stride), hsu, hscale;
    for (float& v : hx) v = f(rng);
    float *dx = nullptr, *dsu = nullptr, *dscale = nullptr;
    Q8_1Block* dqx = nullptr;
    int32_t *dids = nullptr, *dumap = nullptr;
    Q4D_CK(cudaMalloc(&dids, ids.size() * sizeof(int32_t)));
    Q4D_CK(cudaMemcpyAsync(dids, ids.data(), ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice, st));
    Q4D_CK(cudaMalloc(&dumap, umap.size() * sizeof(int32_t)));
    Q4D_CK(cudaMemcpyAsync(dumap, umap.data(), umap.size() * sizeof(int32_t), cudaMemcpyHostToDevice, st));
    Q4D_CK(cudaMalloc(&dx, hx.size() * sizeof(float)));
    Q4D_CK(cudaMemcpyAsync(dx, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice, st));
    if (stage.down) {
        if (moe_fuse_enabled()) {
            hsu.resize(hx.size());
            for (float& v : hsu) v = f(rng);
            Q4D_CK(cudaMalloc(&dsu, hsu.size() * sizeof(float)));
            Q4D_CK(cudaMemcpyAsync(dsu, hsu.data(), hsu.size() * sizeof(float), cudaMemcpyHostToDevice, st));
        }
        hscale.resize(slots * T);
        for (float& v : hscale) v = (f(rng) + 2.f) * 0.25f;
        Q4D_CK(cudaMalloc(&dscale, hscale.size() * sizeof(float)));
        Q4D_CK(cudaMemcpyAsync(dscale, hscale.data(), hscale.size() * sizeof(float), cudaMemcpyHostToDevice, st));
    }
    Q4D_CK(cudaMalloc(&dqx, hx.size() / 32 * sizeof(Q8_1Block)));
    for (int u = 0; u < inputs; ++u)
        gemv2_quantize(dx + u * x_stride, dqx + u * (x_stride / 32), stage.in(), T, st);

    float* output[2];
    Gemv2Args* djobs[2];
    std::vector<Gemv2Args> hjobs(n_jobs);
    ExpertGemvPlan base_plan;
    for (int v = 0; v < 2; ++v) {
        Q4D_CK(cudaMalloc(&output[v], output_bytes));
        Q4D_CK(cudaMemsetAsync(output[v], 0xff, output_bytes, st));
        int j = 0;
        for (int u = 0; u <= slots; ++u) {
            for (int m = 0; m < stage.matrices(); ++m, ++j) {
                Gemv2Args a{};
                a.a.w = u < slots ? w.routed[m] : w.shared[m];
                a.a.y = output[v] + j * output_stride;
                if (u < slots) {
                    a.a.mat_ids = dids;
                    a.a.mat_slot = u;
                    a.skip_neg = 1;
                    a.umap = dumap;
                    if (stage.down) { a.a.y_scale = dscale + u * T; a.y_scale_stride = 1; }
                }
                const size_t input = stage.down ? (size_t) u * T * stage.in() : 0;
                a.qx = dqx + input / 32;
                if (dsu) { a.sg = dx + input; a.su = dsu + input; }
                hjobs[j] = a;
            }
        }
        if (!stage.down) {
            Gemv2Args sc{};
            sc.a.w = w.scalar;
            sc.a.x = dx;
            sc.a.y = output[v] + j * output_stride;
            sc.y_stride = 8;
            hjobs[j] = sc;
        }
        if (v == 0) {
            base_plan = make_expert_gemv_plan(hjobs.data(), n_jobs);
            if (!base_plan.stripes) {
                std::fprintf(stderr, "umap %s T=%d: no expert plan (check Q4D_EXPERT_GEMV)\n", stage.name, T);
                std::abort();
            }
        }
        Q4D_CK(cudaMalloc(&djobs[v], hjobs.size() * sizeof(Gemv2Args)));
        Q4D_CK(cudaMemcpyAsync(djobs[v], hjobs.data(), hjobs.size() * sizeof(Gemv2Args), cudaMemcpyHostToDevice, st));
        Q4D_CK(cudaStreamSynchronize(st));
        ExpertGemvPlan p = base_plan;
        p.v3 = true;
        if (v == 0) p.pipe = false;
        gemv2_expert_batch(p, djobs[v], n_jobs, 0, T, st);
    }
    Q4D_CK(cudaStreamSynchronize(st));

    std::vector<uint32_t> old_y(output_count), new_y(output_count);
    Q4D_CK(cudaMemcpy(old_y.data(), output[0], output_bytes, cudaMemcpyDeviceToHost));
    Q4D_CK(cudaMemcpy(new_y.data(), output[1], output_bytes, cudaMemcpyDeviceToHost));
    bool match = true;
    for (size_t i = 0; i < output_count; ++i) {
        const int job = (int) (i / output_stride);
        const size_t off = i % output_stride;
        const bool scalar = !stage.down && job == n_jobs - 1;
        bool written;
        if (scalar) {
            written = off < size_t(8 * T) && off % 8 == 0;
        } else {
            const int u = job / stage.matrices();
            const int r = (int) (off / stage.out());
            written = u == slots || (ids[u] >= 0 && hit[u * T + r]);
        }
        if (old_y[i] != new_y[i] || (old_y[i] != UNWRITTEN) != written) {
            std::fprintf(stderr, "umap %s T=%d: job %d off %zu, old=%08x new=%08x expected %s\n",
                         stage.name, T, job, off, old_y[i], new_y[i], written ? "written" : "untouched");
            match = false;
            break;
        }
    }
    for (int v = 0; v < 2; ++v) {
        Q4D_CK(cudaFree(djobs[v]));
        Q4D_CK(cudaFree(output[v]));
    }
    Q4D_CK(cudaFree(dqx));
    Q4D_CK(cudaFree(dids));
    Q4D_CK(cudaFree(dumap));
    Q4D_CK(cudaFree(dx));
    if (dscale) Q4D_CK(cudaFree(dscale));
    if (dsu) Q4D_CK(cudaFree(dsu));
    return match;
}

}  // namespace

int main() {
    const Stage stages[] = {{"gate/up Q4_K", WType::Q4_K, 144, false},
                            {"gate/up Q5_K", WType::Q5_K, 176, false},
                            {"down Q5_K", WType::Q5_K, 176, true},
                            {"down Q6_K", WType::Q6_K, 210, true}};
    std::mt19937 rng(1);
    cudaStream_t st;
    cudaEvent_t start, end;
    Q4D_CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    Q4D_CK(cudaEventCreate(&start));
    Q4D_CK(cudaEventCreate(&end));
    const char* pipe_env = std::getenv("Q4D_EXPERT_PIPE");
    const bool pipe_on = !pipe_env || pipe_env[0] != '0';
    std::printf("%d layers/graph, %d timed replays, PDL %s, fused SwiGLU %s, pipe %s\n", N_LAYER, REPLAYS,
                std::getenv("Q4D_NO_PDL") ? "off" : "on", moe_fuse_enabled() ? "on" : "off",
                pipe_on ? "on" : "off");
    std::puts("stage        T exp slots old us/layer new us/layer   bitwise");

    bool match = true, umap_match = true;
    for (const Stage& stage : stages) {
        std::array<LayerWeights, N_LAYER> weights;
        uint8_t* device = make_weights(stage, weights, st, rng);
        for (int T = 1; T <= MAX_T; ++T) match &= bench(stage, weights, T, st, start, end, rng);
        for (int T = 2; T <= MAX_T; ++T) umap_match &= check_umap(stage, weights[0], T, st, rng);
        Q4D_CK(cudaFree(device));
    }
    std::printf("umap sparse-hit bitwise check (4 stages x T=2..4): %s\n", umap_match ? "PASS" : "FAIL");
    match &= umap_match;
    Q4D_CK(cudaEventDestroy(end));
    Q4D_CK(cudaEventDestroy(start));
    Q4D_CK(cudaStreamDestroy(st));
    return match ? 0 : 1;
}

#include <cstdlib>
// 用法：gemv2_bench shard1.gguf [passes=20] [case]
#include "q4d/gemv.hpp"
#include "q4d/kernels.cuh"
#include "ggml.h"
#include "gguf.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <initializer_list>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace q4d;

namespace {

constexpr int MAX_T = 8;

template <class T> struct DeviceBuffer {
    T* p = nullptr;
    explicit DeviceBuffer(size_t n) { Q4D_CK(cudaMalloc(&p, n * sizeof(T))); }
    ~DeviceBuffer() { Q4D_CK(cudaFree(p)); }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
};

template <class T> void upload(T* dst, const std::vector<T>& src) {
    Q4D_CK(cudaMemcpy(dst, src.data(), src.size() * sizeof(T), cudaMemcpyHostToDevice));
}

template <class T> void download(std::vector<T>& dst, const T* src) {
    Q4D_CK(cudaMemcpy(dst.data(), src, dst.size() * sizeof(T), cudaMemcpyDeviceToHost));
}

void load_file(std::ifstream& file, uint8_t* d_file, size_t bytes) {
    const size_t chunk = 256ull << 20;
    char* pinned;
    Q4D_CK(cudaMallocHost(&pinned, std::min(chunk, bytes)));
    file.seekg(0);
    for (size_t off = 0; off < bytes;) {
        const size_t n = std::min(chunk, bytes - off);
        if (!file.read(pinned, n)) {
            Q4D_CK(cudaFreeHost(pinned));
            throw std::runtime_error("short GGUF read");
        }
        Q4D_CK(cudaMemcpy(d_file + off, pinned, n, cudaMemcpyHostToDevice));
        off += n;
    }
    Q4D_CK(cudaFreeHost(pinned));
}

struct TensorSpec {
    const char* name;
    WType type;
    int in, out, mats = 1;
};

struct TensorIndex {
    const gguf_context* gguf;
    ggml_context* meta;
    const uint8_t* data;
    size_t bytes;

    WView find(const std::string& name, const TensorSpec& spec) const {
        const ggml_tensor* t = ggml_get_tensor(meta, name.c_str());
        if (!t || (WType) t->type != spec.type || t->ne[0] != spec.in || t->ne[1] != spec.out ||
            t->ne[2] != spec.mats || t->ne[3] != 1) return {};
        const int64_t id = gguf_find_tensor(gguf, name.c_str());
        if (id < 0) throw std::runtime_error("missing GGUF index for " + name);
        const size_t begin = gguf_get_data_offset(gguf), off = gguf_get_tensor_offset(gguf, id);
        if (begin > bytes || off > bytes - begin || ggml_nbytes(t) > bytes - begin - off)
            throw std::runtime_error("tensor outside shard: " + name);
        return {data + begin + off, spec.type, spec.in, spec.out, spec.mats, t->nb[1], t->nb[2]};
    }

    std::vector<WView> layer(const std::vector<TensorSpec>& specs) const {
        for (int l = 0; l < N_LAYER; ++l) {
            const std::string prefix = "blk." + std::to_string(l) + ".";
            std::vector<WView> result;
            for (const auto& s : specs) {
                const WView w = find(prefix + s.name, s);
                if (!w.valid()) break;
                result.push_back(w);
            }
            if (result.size() == specs.size()) {
                for (const auto& s : specs) std::printf("  %s%s\n", prefix.c_str(), s.name);
                return result;
            }
        }
        throw std::runtime_error(std::string("no layer with requested types/shapes for ") + specs.begin()->name);
    }
};

struct JobSpec { WView w; int input = 0, slot = -1; };
struct Workload {
    const char* name;
    std::vector<JobSpec> jobs;
    bool norm = false, scale = false, union_slots = false;
};

// 在计时前读写超过 L2 大小的独立缓冲，避免小矩阵被当成 DRAM 带宽。
__global__ void evict_l2(uint4* data, size_t count) {
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += gridDim.x * blockDim.x) {
        uint4 v = __ldcg(data + i);
        const uint32_t h = (uint32_t) i * 0x9e3779b9u;
        v.x += h; v.y ^= h; v.z -= h; v.w += h ^ 0xa511e9b3u;
        __stcg(data + i, v);
    }
}

void quantize_reference(const std::vector<float>& x, std::vector<Q8_1Block>& qx, std::vector<float>& qdq) {
    for (size_t b = 0; b < qx.size(); ++b) {
        const float* p = x.data() + b * 32;
        float amax = 0.f;
        for (int i = 0; i < 32; ++i) amax = std::max(amax, std::abs(p[i]));
        const float d = amax / 127.f;
        int sum = 0;
        auto* qs = reinterpret_cast<unsigned char*>(qx[b].qs);
        for (int i = 0; i < 32; ++i) {
            const int q = d == 0.f ? 0 : (int) std::round(p[i] / d);
            qs[i] = (unsigned char) q;
            qdq[b * 32 + i] = d * q;
            sum += q;
        }
        qx[b].d = d;
        qx[b].s = d * sum;
    }
}

bool run_case(const Workload& c, int passes, uint4* cold, size_t ncold, int sms, cudaStream_t st) {
    const int njobs = (int) c.jobs.size();
    size_t weight_bytes = 0, ny = 0;
    std::vector<int> dims;
    std::vector<size_t> y_offset;
    for (const auto& j : c.jobs) {
        if (j.input == (int) dims.size()) dims.push_back(j.w.in);
        y_offset.push_back(ny);
        ny += MAX_T * (size_t) j.w.out;
        weight_bytes += j.w.mat_bytes;
    }
    std::vector<size_t> x_offset;
    size_t nx = 0;
    for (int in : dims) {
        x_offset.push_back(nx);
        nx += MAX_T * (size_t) in;
    }

    std::mt19937 rng(123);
    std::uniform_real_distribution<float> dist(-1.f, 1.f);
    const int slots = c.union_slots ? 32 : TOPK;
    std::vector<float> x(nx), qdq(nx), x3(MAX_T * HC * 8), scales(MAX_T * slots);
    for (float& v : x) v = dist(rng);
    for (float& v : x3) v = 64.f + 32.f * dist(rng);
    for (float& v : scales) v = 0.125f + 0.0625f * dist(rng);
    for (size_t off : x_offset) {
        // 全零块和正负半整数，覆盖量化的零尺度和舍入。
        std::fill_n(x.data() + off, 32, 0.f);
        x[off + 32] = 127.f;
        x[off + 33] = 0.5f;
        x[off + 34] = -0.5f;
    }
    std::vector<int32_t> ids{3, 223, 91, 35, 149, 61, 11, 191};
    if (c.union_slots) {
        ids.resize(slots);
        for (int i = 0; i < slots; ++i) ids[i] = i % 2 ? -1 : (3 + 7 * i) % N_EXPERT;
    }
    DeviceBuffer<float> dx(nx), dq(nx), dy(ny), d_single(ny), d_ref(ny), d_x3(x3.size()), d_scales(scales.size());
    DeviceBuffer<Q8_1Block> d_qx(nx / 32);
    DeviceBuffer<int32_t> d_ids(ids.size());
    DeviceBuffer<Gemv2Args> d_jobs(njobs);
    upload(dx.p, x);
    upload(d_x3.p, x3);
    upload(d_scales.p, scales);
    upload(d_ids.p, ids);
    // 空槽应保留原值；参考、单列和批量输出都从相同的非零位模式开始。
    for (float* p : {dy.p, d_single.p, d_ref.p}) Q4D_CK(cudaMemset(p, 0x3f, ny * sizeof(float)));

    std::vector<Q8_1Block> expected(nx / 32), got(nx / 32);
    quantize_reference(x, expected, qdq);
    for (size_t i = 0; i < dims.size(); ++i) {
        const size_t off = x_offset[i];
        gemv2_quantize(dx.p + off, d_qx.p + off / 32, dims[i], MAX_T, st);
    }
    Q4D_CK(cudaGetLastError());
    Q4D_CK(cudaStreamSynchronize(st));
    download(got, d_qx.p);
    for (size_t b = 0; b < got.size(); ++b) {
        if (std::memcmp(&expected[b], &got[b], sizeof(got[b])) != 0) {
            std::fprintf(stderr, "%s: q8_1 mismatch at block %zu (d %.9g / %.9g, s %.9g / %.9g)\n",
                         c.name, b, got[b].d, expected[b].d, got[b].s, expected[b].s);
            return false;
        }
    }
    upload(dq.p, qdq);

    std::vector<Gemv2Args> jobs(njobs);
    int blocks = 0;
    for (int i = 0; i < njobs; ++i) {
        const JobSpec& spec = c.jobs[i];
        Gemv2Args& j = jobs[i];
        j.a.w = spec.w;
        j.a.x = dx.p + x_offset[spec.input];
        j.qx = d_qx.p + x_offset[spec.input] / 32;
        j.a.y = dy.p + y_offset[i];
        if (spec.slot >= 0) {
            j.a.mat_ids = d_ids.p;
            j.a.mat_slot = spec.slot;
            j.skip_neg = c.union_slots;
            if (c.scale) {
                j.a.y_scale = d_scales.p;
                j.a.y_scale_idx = spec.slot * (c.union_slots ? MAX_T : 1);
                j.y_scale_stride = c.union_slots ? 1 : TOPK;
            }
        }
        if (c.norm) {
            j.a.xmode = XM_HCNORM;
            j.a.x3 = d_x3.p;
            j.x3_stride = HC * 8;
        }
        j.block0 = blocks;
        blocks += gemv2_blocks(j);
    }

    const ExpertGemvPlan plan = make_expert_gemv_plan(jobs.data(), njobs);
    std::printf("  T=1..4 kernel %s, stripes/job %d\n", plan.stripes ? "bulk" : "legacy", plan.stripes);
    // 同一列单独运算一次，再走 M1 row_dot 的 QDQ 参考。
    std::vector<Gemv2Args> singles = jobs;
    for (int t = 0; t < MAX_T; ++t) {
        for (int i = 0; i < njobs; ++i) {
            const Gemv2Args& j = jobs[i];
            Gemv2Args& s = singles[i];
            s.a.y = d_single.p + y_offset[i] + (size_t) t * j.a.w.out;
            s.a.x = j.a.x + (size_t) t * j.a.w.in;
            s.qx = j.qx + t * (j.a.w.in / 32);
            if (j.a.x3) s.a.x3 = j.a.x3 + t * j.x3_stride;
            if (j.a.y_scale) s.a.y_scale = j.a.y_scale + t * j.y_scale_stride;
            GemvArgs ref = s.a;
            if (j.a.w.type != WType::F32) ref.x = dq.p + x_offset[c.jobs[i].input] + (size_t) t * j.a.w.in;
            ref.y = d_ref.p + y_offset[i] + (size_t) t * j.a.w.out;
            if (!s.skip_neg || ids[s.a.mat_slot] >= 0) gemv(ref, st);
        }
        upload(d_jobs.p, singles);
        gemv2_expert_batch(plan, d_jobs.p, njobs, blocks, 1, st);
        Q4D_CK(cudaStreamSynchronize(st));
    }
    std::vector<float> single(ny), ref(ny), out(ny);
    download(single, d_single.p);
    download(ref, d_ref.p);
    if (const char* dp = std::getenv("GEMV2_DUMP")) {   // 逐位对比不同版本：写出单列结果
        const std::string fn = std::string(dp) + "." + c.name + ".bin";
        FILE* f = std::fopen(fn.c_str(), "wb");
        if (!f) throw std::runtime_error("cannot open dump: " + fn);
        const size_t written = std::fwrite(single.data(), sizeof(float), single.size(), f);
        if (std::fclose(f) || written != single.size()) throw std::runtime_error("short dump: " + fn);
    }
    upload(d_jobs.p, jobs);
    std::vector<float> legacy;
    if (plan.stripes) {
        legacy.resize(ny);
        gemv2_batch(d_jobs.p, njobs, blocks, MAX_T, st);
        Q4D_CK(cudaStreamSynchronize(st));
        download(legacy, dy.p);
        Q4D_CK(cudaMemset(dy.p, 0x3f, ny * sizeof(float)));
    }

    cudaEvent_t e0, e1;
    Q4D_CK(cudaEventCreate(&e0));
    Q4D_CK(cudaEventCreate(&e1));
    bool ok = true;
    float t1 = 0.f;
    for (int t = 1; t <= MAX_T; ++t) {
        Q4D_CK(cudaMemsetAsync(dy.p, 0x3f, ny * sizeof(float), st));
        gemv2_expert_batch(plan, d_jobs.p, njobs, blocks, t, st);
        Q4D_CK(cudaGetLastError());
        Q4D_CK(cudaStreamSynchronize(st));
        download(out, dy.p);

        double rel = 0.0, max_abs = 0.0;
        bool bits = true;
        for (int i = 0; i < njobs; ++i) {
            const int rows = jobs[i].a.w.out;
            const size_t off = y_offset[i];
            bits &= std::memcmp(out.data() + off, single.data() + off, t * (size_t) rows * sizeof(float)) == 0;
            if (!legacy.empty()) bits &= std::memcmp(out.data() + off, legacy.data() + off, t * (size_t) rows * sizeof(float)) == 0;
            for (int col = 0; col < t; ++col) {
                double err2 = 0.0, ref2 = 0.0;
                for (int r = 0; r < rows; ++r) {
                    const size_t idx = off + col * (size_t) rows + r;
                    const double rv = ref[idx], diff = (double) out[idx] - rv;
                    max_abs = std::max(max_abs, std::abs(diff));
                    err2 += diff * diff;
                    ref2 += rv * rv;
                }
                const double rel2 = err2 == 0.0 ? 0.0 : err2 / ref2;
                if (!std::isfinite(rel2)) rel = INFINITY;
                else rel = std::max(rel, std::sqrt(rel2));
            }
        }
        ok &= bits && rel <= 1e-4;
        if (t > 4 && (t & (t - 1))) {
            if (!bits || rel > 1e-4) std::printf("T=%d FAILED: rel_L2 %.3g bits %s\n", t, rel, bits ? "OK" : "FAIL");
            continue;
        }

        std::vector<float> times;
        for (int p = 0; p < passes + 2; ++p) {
            evict_l2<<<2 * sms, 256, 0, st>>>(cold, ncold);
            Q4D_CK(cudaEventRecord(e0, st));
            gemv2_expert_batch(plan, d_jobs.p, njobs, blocks, t, st);
            Q4D_CK(cudaEventRecord(e1, st));
            Q4D_CK(cudaEventSynchronize(e1));
            float ms;
            Q4D_CK(cudaEventElapsedTime(&ms, e0, e1));
            if (p >= 2) times.push_back(ms);
        }
        std::sort(times.begin(), times.end());
        const float ms = times[times.size() / 2];
        if (t == 1) t1 = ms;
        std::printf("  T=%d  %8.2f us  %5.3f TB/s  vs %dxT1 %4.2fx  rel_L2 %.3g  max_abs %.3g  bits %s\n",
                    t, ms * 1000.f, weight_bytes / (ms * 1e9), t, t * t1 / ms, rel, max_abs, bits ? "OK" : "FAIL");
    }
    Q4D_CK(cudaEventDestroy(e0));
    Q4D_CK(cudaEventDestroy(e1));

    if (c.scale) {
        // 检查路由缩放后的累加、r0 行切片和显式输出 stride。
        Gemv2Args sliced = jobs.front();
        const int rows = sliced.a.w.out;
        sliced.a.r0 = 1;
        sliced.a.nrows = rows - 2;
        sliced.a.y = dy.p + 1;
        sliced.a.mode = 1;
        sliced.y_stride = rows;
        std::vector<float> init(MAX_T * rows, 0.75f);
        upload(dy.p, init);
        gemv2(sliced, MAX_T, st);
        Q4D_CK(cudaGetLastError());
        Q4D_CK(cudaStreamSynchronize(st));
        download(init, dy.p);
        bool accum = true;
        for (int t = 0; t < MAX_T; ++t) {
            for (int r = 0; r < rows; ++r) {
                const int i = t * rows + r;
                const float want = r == 0 || r == rows - 1 ? 0.75f : 0.75f + single[i];
                accum &= std::memcmp(&init[i], &want, sizeof(float)) == 0;
            }
        }
        std::printf("  scaled accumulate / row slice %s\n", accum ? "OK" : "FAIL");
        ok &= accum;
    }

    if (plan.stripes && !plan.down && !c.union_slots) {
        // 两组跨 warp 的并列分数，覆盖组内排序与 top-8 截断。
        std::vector<float> logits(N_EXPERT, -12.f), rw(TOPK), fused_rw(TOPK);
        std::vector<int32_t> expected_ids(TOPK), fused_ids(TOPK);
        for (int k = 0; k <= TOPK; ++k) {
            const int id = 3 + 29 * k;
            logits[id] = k < 4 ? 1.75f : 1.f;
            if (k < TOPK) expected_ids[k] = id;
        }
        DeviceBuffer<float> d_logits(N_EXPERT), d_rw(TOPK);
        upload(d_logits.p, logits);
        const auto fused = make_expert_gemv_plan(jobs.data(), njobs, {d_logits.p, d_ids.p, d_rw.p});
        Q4D_CK(cudaMemsetAsync(dy.p, 0x3f, ny * sizeof(float), st));
        router_top8(d_logits.p, d_ids.p, d_rw.p, st);
        gemv2_expert_batch(plan, d_jobs.p, njobs, blocks, 1, st);
        Q4D_CK(cudaStreamSynchronize(st));
        download(ref, dy.p);
        download(rw, d_rw.p);
        Q4D_CK(cudaMemsetAsync(dy.p, 0x3f, ny * sizeof(float), st));
        Q4D_CK(cudaMemsetAsync(d_ids.p, 0, TOPK * sizeof(int32_t), st));
        Q4D_CK(cudaMemsetAsync(d_rw.p, 0, TOPK * sizeof(float), st));
        gemv2_expert_batch(fused, d_jobs.p, njobs, blocks, 1, st);
        Q4D_CK(cudaStreamSynchronize(st));
        download(out, dy.p);
        download(fused_ids, d_ids.p);
        download(fused_rw, d_rw.p);
        const bool bits = fused.fuses_router(1) && fused_ids == expected_ids &&
                          std::memcmp(rw.data(), fused_rw.data(), TOPK * sizeof(float)) == 0 &&
                          std::memcmp(out.data(), ref.data(), ny * sizeof(float)) == 0;
        std::printf("  fused router T=1 bits %s\n", bits ? "OK" : "FAIL");
        ok &= bits;
    }

    if (plan.stripes && plan.down) {
        // 列间留空，检查融合 down 的 FP32 列距和每个并集槽的输出。
        constexpr int stride = FF_EXP + 32;
        std::vector<float> gates(dims.size() * MAX_T * stride), ups(gates.size());
        DeviceBuffer<float> d_g(gates.size()), d_u(ups.size());
        DeviceBuffer<Q8_1Block> zero_qx(nx / 32);
        DeviceBuffer<Gemv2Args> d_fused(njobs);
        std::vector<Gemv2Args> fused_jobs = jobs;
        for (size_t i = 0; i < dims.size(); ++i) {
            for (int t = 0; t < MAX_T; ++t) {
                const float* src = x.data() + x_offset[i] + t * FF_EXP;
                const size_t dst = (i * MAX_T + t) * stride;
                std::copy_n(src, FF_EXP, gates.data() + dst);
                std::rotate_copy(src, src + 32, src + FF_EXP, ups.data() + dst);
            }
        }
        upload(d_g.p, gates);
        upload(d_u.p, ups);
        Q4D_CK(cudaMemset(zero_qx.p, 0, nx / 32 * sizeof(Q8_1Block)));
        for (int i = 0; i < njobs; ++i) {
            const int input = c.jobs[i].input;
            auto& j = fused_jobs[i];
            j.swiglu_g = d_g.p + input * MAX_T * stride;
            j.swiglu_u = d_u.p + input * MAX_T * stride;
            j.swiglu_stride = stride;
            j.qx = zero_qx.p;   // 融合路径只读 gate/up。
        }
        upload(d_fused.p, fused_jobs);
        const auto fused = make_expert_gemv_plan(fused_jobs.data(), njobs);
        for (size_t i = 0; i < dims.size(); ++i) {
            for (int t = 0; t < 4; ++t) {
                const size_t src = (i * MAX_T + t) * stride, dst = x_offset[i] + t * FF_EXP;
                swiglu(d_g.p + src, d_u.p + src, dq.p + dst, FF_EXP, st, d_qx.p + dst / 32);
            }
        }
        for (int t = 1; t <= 4; ++t) {
            Q4D_CK(cudaMemsetAsync(dy.p, 0x3f, ny * sizeof(float), st));
            gemv2_expert_batch(plan, d_jobs.p, njobs, blocks, t, st);
            Q4D_CK(cudaStreamSynchronize(st));
            download(ref, dy.p);
            Q4D_CK(cudaMemsetAsync(dy.p, 0x3f, ny * sizeof(float), st));
            gemv2_expert_batch(fused, d_fused.p, njobs, blocks, t, st);
            Q4D_CK(cudaStreamSynchronize(st));
            download(out, dy.p);
            const bool bits = fused.fuses_swiglu(t) && std::memcmp(out.data(), ref.data(), ny * sizeof(float)) == 0;
            std::printf("  fused swiglu T=%d bits %s\n", t, bits ? "OK" : "FAIL");
            ok &= bits;
        }
    }
    return ok;
}

// 流式：shard 里每个含专家的层各一张 gate_up 表与 down 表（权重各不相同，像 decode 那样逐层发射），
// 连续发射 reps 轮，总时间 / (层数 * reps) = 每层 gate_up + down 的稳态时间（含发射间隙）。
void run_stream(const TensorIndex& ti, int reps, bool full, cudaStream_t st) {
    std::vector<std::vector<Gemv2Args>> tabs;
    std::vector<int> totals;
    std::mt19937 rng(7);
    std::vector<float> hx(MAX_T * 2048);
    for (auto& v : hx) v = std::uniform_real_distribution<float>(-1.f, 1.f)(rng);
    DeviceBuffer<float> dx(MAX_T * 2048), dh(MAX_T * 9 * 512), dg(MAX_T * 9 * 512), du(MAX_T * 9 * 512),
                        dy(MAX_T * 9 * 2048), dsc(MAX_T * TOPK), dgate(MAX_T);
    DeviceBuffer<Q8_1Block> qx(MAX_T * 64), qh(MAX_T * 9 * 16);
    DeviceBuffer<int32_t> ids(TOPK);
    upload(dx.p, hx);
    std::vector<int32_t> hid = {3, 41, 77, 100, 150, 201, 230, 255};
    upload(ids.p, hid);
    std::vector<float> hs(MAX_T * TOPK, 0.125f);
    upload(dsc.p, hs);
    std::vector<float> hh(MAX_T * 9 * 512);
    for (auto& v : hh) v = std::uniform_real_distribution<float>(-1.f, 1.f)(rng);
    upload(dh.p, hh);
    gemv2_quantize(dx.p, qx.p, 2048, MAX_T, st);
    for (int k = 0; k <= TOPK; ++k)
        gemv2_quantize(dh.p + k * MAX_T * 512, qh.p + k * MAX_T * 16, 512, MAX_T, st);
    for (int l = 0; l < N_LAYER; ++l) {
        const std::string pre = "blk." + std::to_string(l) + ".";
        const WView g = ti.find(pre + "ffn_gate_exps.weight", {"", WType::Q4_K, 2048, 512, N_EXPERT});
        const WView u = ti.find(pre + "ffn_up_exps.weight", {"", WType::Q4_K, 2048, 512, N_EXPERT});
        const WView d = ti.find(pre + "ffn_down_exps.weight", {"", WType::Q5_K, 512, 2048, N_EXPERT});
        if (!g.valid() || !u.valid() || !d.valid()) continue;
        std::vector<Gemv2Args> gu, dn;
        for (int k = 0; k < TOPK; ++k) {
            Gemv2Args a; a.a.w = g; a.a.x = dx.p; a.qx = qx.p; a.a.y = dg.p + k * 512; a.y_stride = 9 * 512; a.a.mat_ids = ids.p; a.a.mat_slot = k;
            Gemv2Args b = a; b.a.w = u; b.a.y = du.p + k * 512;
            gu.push_back(a); gu.push_back(b);
            Gemv2Args c; c.a.w = d; c.a.x = dh.p + k * MAX_T * 512; c.qx = qh.p + k * MAX_T * 16; c.a.y = dy.p + k * 2048; c.y_stride = 9 * 2048;
            c.a.mat_ids = ids.p; c.a.mat_slot = k; c.a.y_scale = dsc.p; c.a.y_scale_idx = k; c.y_scale_stride = TOPK;
            dn.push_back(c);
        }
        if (full) {
            auto shared = [&](const char* name, WType type, int in, int out, float* y, size_t stride) {
                Gemv2Args j;
                j.a.w = ti.find(pre + name, {"", type, in, out});
                if (!j.a.w.valid()) throw std::runtime_error("missing tensor: " + pre + name);
                j.a.x = in == 2048 ? dx.p : dh.p + TOPK * MAX_T * 512;
                j.qx = in == 2048 ? qx.p : qh.p + TOPK * MAX_T * 16;
                j.a.y = y; j.y_stride = stride;
                return j;
            };
            gu.push_back(shared("ffn_gate_shexp.weight", WType::Q8_0, 2048, 512, dg.p + TOPK * 512, 9 * 512));
            gu.push_back(shared("ffn_up_shexp.weight", WType::Q8_0, 2048, 512, du.p + TOPK * 512, 9 * 512));
            gu.push_back(shared("ffn_gate_inp_shexp.weight", WType::F32, 2048, 1, dgate.p, 1));
            dn.push_back(shared("ffn_down_shexp.weight", WType::Q8_0, 512, 2048, dy.p + TOPK * 2048, 9 * 2048));
        }
        for (auto* t : {&gu, &dn}) {
            int acc = 0;
            for (auto& j : *t) { j.block0 = acc; acc += gemv2_blocks(j); }
            tabs.push_back(*t); totals.push_back(acc);
        }
    }
    if (tabs.empty()) throw std::runtime_error("no expert layers in shard");
    std::vector<Gemv2Args*> dtabs;
    std::vector<ExpertGemvPlan> plans;
    for (auto& t : tabs) {
        Gemv2Args* p; Q4D_CK(cudaMalloc(&p, t.size() * sizeof(Gemv2Args)));
        Q4D_CK(cudaMemcpy(p, t.data(), t.size() * sizeof(Gemv2Args), cudaMemcpyHostToDevice));
        dtabs.push_back(p);
        plans.push_back(make_expert_gemv_plan(t.data(), (int) t.size()));
    }
    const int layers = (int) tabs.size() / 2;
    const auto bulk = std::count_if(plans.begin(), plans.end(), [](const ExpertGemvPlan& p) { return p.stripes != 0; });
    std::printf("%s: %zu/%zu bulk batches\n", full ? "stream_full" : "stream", (size_t) bulk, plans.size());
    cudaEvent_t e0, e1; Q4D_CK(cudaEventCreate(&e0)); Q4D_CK(cudaEventCreate(&e1));
    for (int T : {1, 2, 3, 4}) {
        for (int pass = 0; pass < 2; ++pass) {
            Q4D_CK(cudaEventRecord(e0, st));
            for (int r = 0; r < reps; ++r)
                for (size_t i = 0; i < dtabs.size(); ++i)
                    gemv2_expert_batch(plans[i], dtabs[i], (int) tabs[i].size(), totals[i], T, st);
            Q4D_CK(cudaEventRecord(e1, st));
            Q4D_CK(cudaEventSynchronize(e1));
            float ms; Q4D_CK(cudaEventElapsedTime(&ms, e0, e1));
            if (pass == 1)
                std::printf("stream T=%d: %d layers x %d reps, per layer gate_up+down %.2f us\n", T, layers, reps, ms * 1000.f / (layers * reps));
        }
    }
    Q4D_CK(cudaGetLastError());
    for (auto* p : dtabs) Q4D_CK(cudaFree(p));
    Q4D_CK(cudaEventDestroy(e0));
    Q4D_CK(cudaEventDestroy(e1));
}

}  // namespace

int main(int argc, char** argv) try {
    if (argc < 2 || argc > 4) {
        std::fprintf(stderr, "usage: %s shard1.gguf [passes=20] [stream|stream_full|gate_up|down|gate_up_union|down_union|gdn|hc_down|hc_up|out_proj|lm_head]\n", argv[0]);
        return 1;
    }
    const int passes = argc > 2 ? std::stoi(argv[2]) : 20;
    if (passes <= 0 || passes > 100000) throw std::runtime_error("passes must be in [1, 100000]");
    const std::string only = argc > 3 ? argv[3] : "";

    ggml_context* meta = nullptr;
    std::unique_ptr<gguf_context, decltype(&gguf_free)> gguf(gguf_init_from_file(argv[1], {true, &meta}), gguf_free);
    std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx(meta, ggml_free);
    if (!gguf || !ctx) throw std::runtime_error("cannot read GGUF tensor table");
    std::ifstream file(argv[1], std::ios::binary | std::ios::ate);
    const std::streamoff size = file.tellg();
    if (size <= 0) throw std::runtime_error("cannot open shard");
    DeviceBuffer<uint8_t> d_file((size_t) size);
    const TensorIndex tensors{gguf.get(), ctx.get(), d_file.p, (size_t) size};

    using enum WType;
    std::vector<Workload> cases;
    auto select = [&](const char* name) {
        if (!only.empty() && only != name) return false;
        std::printf("%s tensors\n", name);
        cases.push_back({name, {}});
        return true;
    };
    const bool gu_union = only == "gate_up_union", dn_union = only == "down_union";
    if (select(gu_union ? "gate_up_union" : "gate_up")) {
        std::vector<TensorSpec> specs{{"ffn_gate_exps.weight", Q4_K, 2048, 512, N_EXPERT},
                                      {"ffn_up_exps.weight", Q4_K, 2048, 512, N_EXPERT},
                                      {"ffn_gate_shexp.weight", Q8_0, 2048, 512},
                                      {"ffn_up_shexp.weight", Q8_0, 2048, 512}};
        if (gu_union) specs.push_back({"ffn_gate_inp_shexp.weight", F32, 2048, 1});
        const auto w = tensors.layer(specs);
        cases.back().union_slots = gu_union;
        for (int k = 0; k < (gu_union ? 32 : TOPK); ++k) {
            cases.back().jobs.push_back({w[0], 0, k});
            cases.back().jobs.push_back({w[1], 0, k});
        }
        cases.back().jobs.push_back({w[2]});
        cases.back().jobs.push_back({w[3]});
        if (gu_union) cases.back().jobs.push_back({w[4]});   // 常规 gate_up 保持历史 dump 布局
    }
    if (select(dn_union ? "down_union" : "down")) {
        const auto w = tensors.layer({{"ffn_down_exps.weight", Q5_K, 512, 2048, N_EXPERT},
                                      {"ffn_down_shexp.weight", Q8_0, 512, 2048}});
        cases.back().union_slots = dn_union;
        const int slots = dn_union ? 32 : TOPK;
        for (int k = 0; k < slots; ++k) cases.back().jobs.push_back({w[0], k, k});
        cases.back().jobs.push_back({w[1], slots});
        cases.back().scale = true;
    }
    if (select("gdn")) {
        const auto w = tensors.layer({{"attn_qkv_gate.weight", Q8_0, 2048, 12288}, {"ssm_beta_alpha.weight", Q8_0, 2048, 64}});
        cases.back().jobs = {{w[0]}, {w[1]}};
    }
    if (select("hc_down")) {
        cases.back().jobs = {{tensors.layer({{"hc_attn_down_inject.weight", Q8_0, 8192, 260}}).front()}};
        cases.back().norm = true;
    }
    if (select("hc_up")) cases.back().jobs = {{tensors.layer({{"hc_attn_up.weight", Q8_0, 256, 8192}}).front()}};
    if (select("out_proj")) cases.back().jobs = {{tensors.layer({{"ssm_out.weight", Q8_0, 4096, 2048}}).front()}};
    if (select("lm_head")) {
        const TensorSpec spec{"output.weight", Q6_K, 2048, N_VOCAB};
        const WView w = tensors.find(spec.name, spec);
        if (!w.valid()) throw std::runtime_error("missing Q6_K output.weight with requested shape");
        std::printf("  %s\n", spec.name);
        cases.back().jobs = {{w}};
    }
    const bool stream = only == "stream" || only == "stream_full";
    if (cases.empty() && !stream) throw std::runtime_error("unknown case: " + only);

    int dev;
    cudaDeviceProp prop;
    Q4D_CK(cudaGetDevice(&dev));
    Q4D_CK(cudaGetDeviceProperties(&prop, dev));
    std::printf("%s | shard %.2f GB | L2 %.1f MB | %d passes\n", prop.name, size / 1e9, prop.l2CacheSize / 1e6, passes);
    load_file(file, d_file.p, (size_t) size);
    const size_t ncold = std::max(2ull * prop.l2CacheSize, 32ull << 20) / sizeof(uint4);
    DeviceBuffer<uint4> cold(ncold);
    Q4D_CK(cudaMemset(cold.p, 0, ncold * sizeof(uint4)));
    cudaStream_t st;
    Q4D_CK(cudaStreamCreate(&st));
    bool ok = true;
    if (stream) run_stream(tensors, passes, only == "stream_full", st);
    for (const auto& c : cases) {
        std::printf("%s (%zu jobs, GEMV only, cold L2)\n", c.name, c.jobs.size());
        ok &= run_case(c, passes, cold.p, ncold, prop.multiProcessorCount, st);
    }
    Q4D_CK(cudaStreamDestroy(st));
    std::printf("gemv2 %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
} catch (const std::exception& e) {
    std::fprintf(stderr, "gemv2_bench: %s\n", e.what());
    return 1;
}

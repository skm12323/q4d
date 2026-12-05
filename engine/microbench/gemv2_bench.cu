// 用法：gemv2_bench shard1.gguf [passes=20] [case]
#include "q4d/gemv.hpp"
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
constexpr int UNION_SLOTS = 4 * TOPK;
constexpr float UNWRITTEN = -12345.f;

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

    std::vector<WView> layer(std::initializer_list<TensorSpec> specs) const {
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
    bool norm = false, scale = false, union_table = false;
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
    const int njobs = (int) c.jobs.size(), max_t = c.union_table ? 4 : MAX_T;
    std::vector<int32_t> ids{3, 223, 91, 35, 149, 61, 11, 191};
    if (c.union_table) {
        // 每 8 槽取 5 个，20 个不同专家与 12 个空槽交错。
        ids.assign(UNION_SLOTS, -1);
        for (int u = 0; u < UNION_SLOTS; ++u) {
            if (u % 8 < 5) ids[u] = (37 * u + 3) % N_EXPERT;
        }
    }
    size_t weight_bytes = 0, ny = 0;
    bool routed = false;
    std::vector<int> dims;
    std::vector<size_t> y_offset;
    for (const auto& j : c.jobs) {
        if (j.input == (int) dims.size()) dims.push_back(j.w.in);
        y_offset.push_back(ny);
        ny += max_t * (size_t) j.w.out;
        if (j.slot < 0 || ids[j.slot] >= 0) weight_bytes += j.w.mat_bytes;
        routed |= j.slot >= 0;
    }
    std::vector<size_t> x_offset;
    size_t nx = 0;
    for (int in : dims) {
        x_offset.push_back(nx);
        nx += max_t * (size_t) in;
    }

    std::mt19937 rng(123);
    std::uniform_real_distribution<float> dist(-1.f, 1.f);
    std::vector<float> x(nx), qdq(nx), x3(max_t * HC * 8), scales(max_t * ids.size());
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
    DeviceBuffer<float> dx(nx), dq(nx), dy(ny), d_single(ny), d_ref(ny), d_x3(x3.size()), d_scales(scales.size());
    DeviceBuffer<Q8_1Block> d_qx(nx / 32);
    DeviceBuffer<int32_t> d_ids(ids.size());
    DeviceBuffer<Gemv2Args> d_jobs(njobs);
    upload(dx.p, x);
    upload(d_x3.p, x3);
    upload(d_scales.p, scales);
    upload(d_ids.p, ids);
    std::vector<float> out(ny, UNWRITTEN);
    if (c.union_table) upload(d_single.p, out);

    std::vector<Q8_1Block> expected(nx / 32), got(nx / 32);
    quantize_reference(x, expected, qdq);
    for (size_t i = 0; i < dims.size(); ++i) {
        const size_t off = x_offset[i];
        gemv2_quantize(dx.p + off, d_qx.p + off / 32, dims[i], max_t, st);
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
        if (c.union_table) j.y_stride = spec.w.out;
        if (spec.slot >= 0) {
            j.a.mat_ids = d_ids.p;
            j.a.mat_slot = spec.slot;
            j.skip_neg = c.union_table;
            if (c.scale) {
                if (c.union_table) {
                    j.a.y_scale = d_scales.p + spec.slot * max_t;
                    j.y_scale_stride = 1;
                } else {
                    j.a.y_scale = d_scales.p;
                    j.a.y_scale_idx = spec.slot;
                    j.y_scale_stride = TOPK;
                }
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

    // 同一列单独运算一次，另算旧 GEMV2 与 M1 row_dot 的 QDQ 参考。
    std::vector<Gemv2Args> singles = jobs;
    for (int t = 0; t < max_t; ++t) {
        for (int i = 0; i < njobs; ++i) {
            const Gemv2Args& j = jobs[i];
            Gemv2Args& s = singles[i];
            s.a.y = d_single.p + y_offset[i] + (size_t) t * j.a.w.out;
            s.a.x = j.a.x + (size_t) t * j.a.w.in;
            s.qx = j.qx + t * (j.a.w.in / 32);
            if (j.a.x3) s.a.x3 = j.a.x3 + t * j.x3_stride;
            if (j.a.y_scale) s.a.y_scale = j.a.y_scale + t * j.y_scale_stride;
            const int slot = c.jobs[i].slot;
            if (slot >= 0) {
                if (ids[slot] < 0) continue;
                // 直接指向同一专家的单矩阵视图，走原分块与原读取路径。
                Gemv2Args legacy = s;
                legacy.a.w.p += (size_t) ids[slot] * legacy.a.w.mat_bytes;
                legacy.a.w.n_mat = 1;
                legacy.a.mat_ids = nullptr;
                legacy.skip_neg = 0;
                legacy.a.y = dy.p + y_offset[i] + (size_t) t * j.a.w.out;
                gemv2(legacy, 1, st);
            }
            GemvArgs ref = s.a;
            ref.x = dq.p + x_offset[c.jobs[i].input] + (size_t) t * j.a.w.in;
            ref.y = d_ref.p + y_offset[i] + (size_t) t * j.a.w.out;
            gemv(ref, st);
        }
        upload(d_jobs.p, singles);
        gemv2_batch(d_jobs.p, njobs, blocks, 1, st);
        Q4D_CK(cudaStreamSynchronize(st));
    }
    std::vector<float> single(ny), ref(ny), legacy(routed ? ny : 0);
    download(single, d_single.p);
    download(ref, d_ref.p);
    if (routed) download(legacy, dy.p);
    upload(dy.p, out);
    upload(d_jobs.p, jobs);

    cudaEvent_t e0, e1;
    Q4D_CK(cudaEventCreate(&e0));
    Q4D_CK(cudaEventCreate(&e1));
    bool ok = true;
    float t1 = 0.f;
    for (int t = 1; t <= max_t; ++t) {
        gemv2_batch(d_jobs.p, njobs, blocks, t, st);
        Q4D_CK(cudaGetLastError());
        Q4D_CK(cudaStreamSynchronize(st));
        download(out, dy.p);

        double rel = 0.0, max_abs = 0.0;
        bool bits = true, legacy_bits = true, skipped = true;
        for (int i = 0; i < njobs; ++i) {
            const int rows = jobs[i].a.w.out;
            const size_t off = y_offset[i];
            const int slot = c.jobs[i].slot;
            if (slot >= 0 && ids[slot] < 0) {
                for (size_t k = off; k < off + max_t * (size_t) rows; ++k)
                    skipped &= out[k] == UNWRITTEN && single[k] == UNWRITTEN;
                continue;
            }
            const size_t bytes = t * (size_t) rows * sizeof(float);
            bits &= std::memcmp(out.data() + off, single.data() + off, bytes) == 0;
            if (slot >= 0) legacy_bits &= std::memcmp(out.data() + off, legacy.data() + off, bytes) == 0;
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
        const bool correct = bits && legacy_bits && skipped && rel <= 1e-4;
        ok &= correct;
        if ((t & (t - 1)) && !(routed && t == 3)) {
            if (!correct)
                std::printf("T=%d FAILED: rel_L2 %.3g bits %s legacy bits %s skipped %s\n",
                            t, rel, bits ? "OK" : "FAIL", legacy_bits ? "OK" : "FAIL", skipped ? "OK" : "FAIL");
            continue;
        }

        std::vector<float> times;
        for (int p = 0; p < passes + 2; ++p) {
            evict_l2<<<2 * sms, 256, 0, st>>>(cold, ncold);
            Q4D_CK(cudaEventRecord(e0, st));
            gemv2_batch(d_jobs.p, njobs, blocks, t, st);
            Q4D_CK(cudaEventRecord(e1, st));
            Q4D_CK(cudaEventSynchronize(e1));
            float ms;
            Q4D_CK(cudaEventElapsedTime(&ms, e0, e1));
            if (p >= 2) times.push_back(ms);
        }
        std::sort(times.begin(), times.end());
        const float ms = times[times.size() / 2];
        if (t == 1) t1 = ms;
        std::printf("  T=%d  %8.2f us  %5.3f TB/s  vs %dxT1 %4.2fx  rel_L2 %.3g  max_abs %.3g  bits %s",
                    t, ms * 1000.f, weight_bytes / (ms * 1e9), t, t * t1 / ms, rel, max_abs, bits ? "OK" : "FAIL");
        if (routed) std::printf("  legacy bits %s", legacy_bits ? "OK" : "FAIL");
        if (c.union_table) std::printf("  skipped %s", skipped ? "OK" : "FAIL");
        std::printf("\n");
    }
    Q4D_CK(cudaEventDestroy(e0));
    Q4D_CK(cudaEventDestroy(e1));

    if (routed) {
        // 检查累加、r0 行切片和显式输出 stride（down 另带路由缩放）。
        Gemv2Args sliced = jobs.front();
        const int rows = sliced.a.w.out;
        sliced.a.r0 = 1;
        sliced.a.nrows = rows - 2;
        sliced.a.y = dy.p + 1;
        sliced.a.mode = 1;
        sliced.y_stride = rows;
        std::vector<float> init(max_t * rows, 0.75f);
        upload(dy.p, init);
        gemv2(sliced, max_t, st);
        Q4D_CK(cudaGetLastError());
        Q4D_CK(cudaStreamSynchronize(st));
        download(init, dy.p);
        bool accum = true;
        for (int t = 0; t < max_t; ++t) {
            for (int r = 0; r < rows; ++r) {
                const int i = t * rows + r;
                const float want = r == 0 || r == rows - 1 ? 0.75f : 0.75f + single[i];
                accum &= std::memcmp(&init[i], &want, sizeof(float)) == 0;
            }
        }
        std::printf("  %saccumulate / row slice %s\n", c.scale ? "scaled " : "", accum ? "OK" : "FAIL");
        ok &= accum;
    }
    return ok;
}

}  // namespace

int main(int argc, char** argv) try {
    if (argc < 2 || argc > 4) {
        std::fprintf(stderr, "usage: %s shard1.gguf [passes=20] "
                             "[gate_up|down|gate_up_union|down_union|gdn|hc_down|hc_up|out_proj|lm_head]\n", argv[0]);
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
    for (bool union_table : {false, true}) {
        const int slots = union_table ? UNION_SLOTS : TOPK;
        if (select(union_table ? "gate_up_union" : "gate_up")) {
            const auto w = tensors.layer({{"ffn_gate_exps.weight", Q4_K, 2048, 512, N_EXPERT},
                                          {"ffn_up_exps.weight", Q4_K, 2048, 512, N_EXPERT},
                                          {"ffn_gate_shexp.weight", Q8_0, 2048, 512},
                                          {"ffn_up_shexp.weight", Q8_0, 2048, 512}});
            Workload& c = cases.back();
            c.union_table = union_table;
            for (int k = 0; k < slots; ++k) {
                c.jobs.push_back({w[0], 0, k});
                c.jobs.push_back({w[1], 0, k});
            }
            c.jobs.push_back({w[2]});
            c.jobs.push_back({w[3]});
        }
        if (select(union_table ? "down_union" : "down")) {
            const auto w = tensors.layer({{"ffn_down_exps.weight", Q5_K, 512, 2048, N_EXPERT},
                                          {"ffn_down_shexp.weight", Q8_0, 512, 2048}});
            Workload& c = cases.back();
            c.union_table = union_table;
            c.scale = true;
            for (int k = 0; k < slots; ++k) c.jobs.push_back({w[0], k, k});
            c.jobs.push_back({w[1], slots});
        }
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
    if (cases.empty()) throw std::runtime_error("unknown case: " + only);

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

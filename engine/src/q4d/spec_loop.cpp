#include "spec_loop.hpp"
#include "kernels.cuh"
#include "spec_kernels.cuh"
#include "qsa_idx.cuh"
#include "ggml.h"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <unistd.h>

namespace q4d {

namespace {
template <class T> T* dalloc(size_t n) { T* p; Q4D_CK(cudaMalloc(&p, n * sizeof(T))); Q4D_CK(cudaMemset(p, 0, n * sizeof(T))); return p; }
std::vector<cudaGraphConditionalHandle> make_handles(cudaGraph_t graph, int count) {
    std::vector<cudaGraphConditionalHandle> handles(count);
    for (auto& h : handles) Q4D_CK(cudaGraphConditionalHandleCreate(&h, graph, 0, 0));
    return handles;
}

}  // namespace

int SpecLoop::lookup_depth(int mtp_depth) {
    const char* adapt = std::getenv("Q4D_ADAPT");
    const char* lookup = std::getenv("Q4D_LOOKUP");
    if (mtp_depth < 2 || (adapt && std::strcmp(adapt, "0") == 0) || (lookup && *lookup == '0')) return 0;
    const char* value = std::getenv("Q4D_LOOKUP_D");
    if (!value) return VMAX_DEEP - 1;
    char* end;
    const long depth = std::strtol(value, &end, 10);
    if (end == value || *end || depth < 1 || depth >= VMAX_DEEP) {
        std::fprintf(stderr, "q4d: Q4D_LOOKUP_D must be 1..%d\n", VMAX_DEEP - 1);
        std::abort();
    }
    // D=3 is the compatibility setting, also for an MTP cap of two.
    return depth == 3 ? std::min(3, mtp_depth) : (int)depth;
}

SpecLoop::SpecLoop(Decoder& dec, Mtp& mtp, const ModelW& w, int depth, int max_out, const std::vector<int32_t>& eog)
    : dec_(dec), mtp_(mtp), w_(w), D_(depth), dl_(lookup_depth(depth)), max_out_(max_out) {
    if (D_ < 1 || D_ + 1 > VMAX_DEEP) { std::fprintf(stderr, "q4d: SpecLoop depth must be 1..%d\n", VMAX_DEEP - 1); std::abort(); }
    if (std::max(D_, dl_) + 1 > dec.verify_rows_) {
        // 长上下文显存不足时 Decoder 只建了浅验证：查找草稿上限钳到其容量内
        dl_ = std::min(dl_, dec.verify_rows_ - 1);
        std::fprintf(stderr, "q4d: lookup depth clamped to %d (decoder verify capacity %d)\n", dl_, dec.verify_rows_);
    }
    const int rows = std::max(D_, dl_) + 1;
    // token 嵌入表整张放显存（IQ4_NL 原样字节）
    const ggml_tensor* te = w.tok_embd;
    if (te->type != GGML_TYPE_IQ4_NL) { std::fprintf(stderr, "q4d: token_embd type %d, expected IQ4_NL\n", (int) te->type); std::abort(); }
    const size_t te_bytes = ggml_nbytes(te);
    Q4D_CK(cudaMalloc(&tok_embd_, te_bytes));
    Q4D_CK(cudaMemcpy(tok_embd_, te->data, te_bytes, cudaMemcpyHostToDevice));
    // PLE 表（11.5 GB）留在主机内存，GPU 经 PCIe 直接读：优先 cudaHostRegister 映射；失败再拷到 pinned 内存
    const ggml_tensor* pt = w.ple_table;
    if (pt->type != GGML_TYPE_IQ4_NL) { std::fprintf(stderr, "q4d: PLE table type %d, expected IQ4_NL\n", (int) pt->type); std::abort(); }
    // PLE 表（11.5 GB）不能进显存。要求它已在 pinned 主机内存里（加载时 per_layer_token_embd 用 CUDA host buffer type、
    // load_mode = NONE、lazy_mode = OFF），GPU 经 PCIe 原地读。不在这里另拷一份：64 GB 内存上限下再锁 11.5 GB 会触发 OOM（实测）。
    const uint8_t* dev_tab = nullptr;
    {
        cudaPointerAttributes at{};
        if (cudaPointerGetAttributes(&at, pt->data) == cudaSuccess && at.type == cudaMemoryTypeHost && at.devicePointer) {
            dev_tab = (const uint8_t*) at.devicePointer;
        } else {
            cudaGetLastError();
            int dev = 0, pageable = 0;
            Q4D_CK(cudaGetDevice(&dev));
            Q4D_CK(cudaDeviceGetAttribute(&pageable, cudaDevAttrPageableMemoryAccess, dev));
            if (!pageable) {
                std::fprintf(stderr, "q4d: PLE table is not in pinned host memory; load per_layer_token_embd with "
                                     "ggml_backend_cuda_host_buffer_type() and use_mmap = false\n");
                std::abort();
            }
            dev_tab = (const uint8_t*) pt->data;
        }
    }
    PleParams p;
    p.table = dev_tab; p.row_bytes = pt->nb[1];
    for (int i = 0; i < 3; ++i) p.mult[i] = w.ple_mult[i];
    for (int h = 0; h < 16; ++h) { p.vocab[h] = w.ple_vocab[h]; p.offset[h] = w.ple_offset[h]; }
    p.eos = w.ple_eos; p.scale = w.ple_scale;

    const int max_ctx = IDX_MAX_POOLS * KPOOL + dec.max_tail_;   // 索引器上限 + tail
    d_hist_ = dalloc<int32_t>(max_ctx);
    d_x_ = dalloc<int32_t>(1); d_draft_ = dalloc<int32_t>(rows); d_vtok_ = dalloc<int32_t>(rows);
    d_a_ = dalloc<int32_t>(1); d_P_ = dalloc<int32_t>(1); d_out_ = dalloc<int32_t>(max_out + rows + 1);
    d_nout_ = dalloc<int32_t>(1); d_stop_ = dalloc<int32_t>(1); d_stats_ = dalloc<int32_t>(2); d_ncyc_ = dalloc<int32_t>(1);
    n_eog_ = (int) eog.size();
    d_eog_ = dalloc<int32_t>(eog.size() + 1);
    if (n_eog_) Q4D_CK(cudaMemcpy(d_eog_, eog.data(), eog.size() * 4, cudaMemcpyHostToDevice));
    d_hprev_ = dalloc<float>((size_t) HC * N_EMBD);
    log_path_ = std::getenv("Q4D_SPEC_LOG");
    if (log_path_ && *log_path_) {
        d_stamps_ = dalloc<uint64_t>((size_t) LOG_CAP * NSTAMP); d_logp_ = dalloc<float>((size_t) LOG_CAP * (2 + D_));
        d_probs_ = dalloc<float>(rows); d_lcyc_ = dalloc<int32_t>(1);
    } else log_path_ = nullptr;
    if (const char* e = std::getenv("Q4D_ADAPT"); D_ >= 2 && !(e && e[0] == '0' && e[1] == '\0')) {   // 默认开；Q4D_ADAPT=0 关（固定深度）
        adapt_ = true;
        float t2 = 0.65f, t3 = 0.5f;   // 专家 v3 后验证更便宜，重新回放 + 24 条实测（12-07）   // 起草阈值 td、验证阈值 tv（均按累乘概率）
        if (e && *e) std::sscanf(e, "%f,%f", &t2, &t3);
        tau_[1] = t2; tau_[2] = t3;
        d_deff_ = dalloc<int32_t>(1);
        if (!d_probs_) d_probs_ = dalloc<float>(rows);
        std::fprintf(stderr, "q4d: adaptive depth <= %d, draft cumprob >= %.2f, verify cumprob >= %.2f\n", D_, t2, t3);
        if (dl_ > 0) {
            lookup_ = true;
            if (const char* lp = std::getenv("Q4D_LOOKUP_P")) std::sscanf(lp, "%d,%f,%d,%f", &lk_min_, &lk_thr_, &lk_kmax_, &lk_alpha_);
            Q4D_CK(cudaMalloc(&d_lk_, sizeof(LookupState)));
            const LookupState init{};
            Q4D_CK(cudaMemcpy(d_lk_, &init, sizeof init, cudaMemcpyHostToDevice));
            std::fprintf(stderr, "q4d: lookup drafts: max %d, min_match %d, ema >= %.2f, kmax %d, alpha %.2f\n", dl_, lk_min_, lk_thr_, lk_kmax_, lk_alpha_);
        }
    }

    const char* merge = std::getenv("Q4D_MTP_MERGE");
    merge_ = !merge || std::strcmp(merge, "0") != 0;
    if (merge_ && !d_probs_) d_probs_ = dalloc<float>(rows);

    dec.tok_embd_dev_ = tok_embd_; dec.tok_row_bytes_ = te->nb[1]; dec.ple_dev_ = p; dec.d_hist_ = d_hist_;
    mtp.tok_embd_dev_ = tok_embd_; mtp.tok_row_bytes_ = te->nb[1];
}

SpecLoop::~SpecLoop() {
    if (g_) cudaGraphExecDestroy(g_);
    if (st3_) cudaStreamDestroy(st3_);
    if (st2_) cudaStreamDestroy(st2_);
    cudaFree(tok_embd_);
    if (d_limit_) cudaFree(d_limit_);
    if (h_out_) cudaFreeHost(h_out_);
    if (h_ctl_) cudaFreeHost(h_ctl_);
}

void SpecLoop::enable_streaming() {
    if (g_) { std::fprintf(stderr, "q4d: enable_streaming() must precede the first start()\n"); std::abort(); }
    if (h_ctl_) return;
    d_limit_ = dalloc<int32_t>(1);
    Q4D_CK(cudaMallocHost(&h_out_, (size_t) (max_out_ + VMAX_DEEP + 1) * 4));
    Q4D_CK(cudaMallocHost(&h_ctl_, 32 * 4));
    std::memset(h_ctl_, 0, 32 * 4);
}

void SpecLoop::start(const std::vector<int32_t>& hist, int32_t x, const float* hprev_dev) {
    Q4D_CK(cudaMemcpy(d_hist_, hist.data(), hist.size() * 4, cudaMemcpyHostToDevice));
    Q4D_CK(cudaMemcpy(d_x_, &x, 4, cudaMemcpyHostToDevice));
    Q4D_CK(cudaMemcpy(d_hprev_, hprev_dev, (size_t) HC * N_EMBD * 4, cudaMemcpyDeviceToDevice));
    Q4D_CK(cudaMemset(d_nout_, 0, 4)); Q4D_CK(cudaMemset(d_stop_, 0, 4)); Q4D_CK(cudaMemset(d_stats_, 0, 8));
    stats_[0] = stats_[1] = 0;
    if (d_lk_) { const LookupState init{}; Q4D_CK(cudaMemcpy(d_lk_, &init, sizeof init, cudaMemcpyHostToDevice)); }
    if (g_ && base_generation_ != dec_.base_generation_) {
        Q4D_CK(cudaGraphExecDestroy(g_));
        g_ = nullptr;
    }
    if (!g_) {
        capture();
        base_generation_ = dec_.base_generation_;
    }
}

template <class F> void SpecLoop::add_if(cudaStream_t st, cudaGraphConditionalHandle h, F&& body) {
    cudaStreamCaptureStatus cs; cudaGraph_t cg; const cudaGraphNode_t* deps; const cudaGraphEdgeData* ed; size_t nd;
    Q4D_CK(cudaStreamGetCaptureInfo(st, &cs, nullptr, &cg, &deps, &ed, &nd));
    cudaGraphNodeParams ip{};
    ip.type = cudaGraphNodeTypeConditional;
    ip.conditional.handle = h; ip.conditional.type = cudaGraphCondTypeIf; ip.conditional.size = 1;
    cudaGraphNode_t in;
    Q4D_CK(cudaGraphAddNode(&in, cg, deps, ed, nd, &ip));
    Q4D_CK(cudaStreamUpdateCaptureDependencies(st, &in, nullptr, 1, cudaStreamSetCaptureDependencies));
    const auto child = st == st2_ ? st3_ : st2_;
    Q4D_CK(cudaStreamBeginCaptureToGraph(child, ip.conditional.phGraph_out[0], nullptr, nullptr, 0, cudaStreamCaptureModeThreadLocal));
    body(child);
    cudaGraph_t tmp;
    Q4D_CK(cudaStreamEndCapture(child, &tmp));
    if (std::getenv("Q4D_DBG_EDGES")) {   // 调试：子图里程序化（PDL）边的数量
        cudaGraph_t bg = ip.conditional.phGraph_out[0];
        size_t ne = 0;
        Q4D_CK(cudaGraphGetEdges(bg, nullptr, nullptr, nullptr, &ne));
        std::vector<cudaGraphNode_t> fr(ne), to(ne); std::vector<cudaGraphEdgeData> ed2(ne);
        Q4D_CK(cudaGraphGetEdges(bg, fr.data(), to.data(), ed2.data(), &ne));
        size_t np = 0; for (auto& e : ed2) np += e.type == cudaGraphDependencyTypeProgrammatic;
        std::fprintf(stderr, "q4d: IF body edges %zu, programmatic %zu\n", ne, np);
    }
}

// Keep the normal MTP choices directly in the WHILE body. Only a deep round
// traverses the bank of additional IFs. first is 0 for merge and 1 for drafts.
template <class F> void SpecLoop::add_choices(cudaStream_t st, const std::vector<cudaGraphConditionalHandle>& root,
                                               int first, int last, const int32_t* value, bool cumulative, F&& body) {
    for (int n = first; n <= std::min(last, MTP_MAX_DRAFT); ++n)
        add_if(st, root[n - first], [&](cudaStream_t child) { body(n, child); });
    if (last <= MTP_MAX_DRAFT) return;
    add_if(st, root.back(), [&](cudaStream_t child) {
        cudaStreamCaptureStatus status;
        cudaGraph_t graph;
        Q4D_CK(cudaStreamGetCaptureInfo(child, &status, nullptr, &graph, nullptr, nullptr, nullptr));
        const int count = last - MTP_MAX_DRAFT;
        auto handles = make_handles(graph, count);
        set_deep_conds(handles.data(), count, value, cumulative, child);
        for (int i = 0; i < count; ++i)
            add_if(child, handles[i], [&](cudaStream_t leaf) { body(MTP_MAX_DRAFT + 1 + i, leaf); });
    });
}

void SpecLoop::capture() {
    cudaStream_t st = dec_.st_;
    cudaStream_t mst = mtp_.st_;
    if (!st2_) Q4D_CK(cudaStreamCreateWithFlags(&st2_, cudaStreamNonBlocking));
    if (merge_) mtp_.alloc_merge();
    dec_.dev_mode_ = mtp_.dev_mode_ = true;
    mtp_.st_ = st;
    const int depth = std::max(D_, dl_);
    const int T = depth + 1;
    const int root_depth = std::min(depth, MTP_MAX_DRAFT + 1);
    if (depth > MTP_MAX_DRAFT && !st3_) Q4D_CK(cudaStreamCreateWithFlags(&st3_, cudaStreamNonBlocking));
    auto draft_step = [&](int k) {
        mtp_.dev_tok_in_ = k == 0 ? d_x_ : d_draft_ + (k - 1);
        mtp_.dev_h_in_ = k == 0 ? d_hprev_ : mtp_.d_R_;
        mtp_.dev_tok_out_ = d_draft_ + k;
        mtp_.dev_prob_out_ = (adapt_ || log_path_ || (merge_ && k == 0)) ? d_probs_ + k : nullptr;
        mtp_.forward(true);
    };
    auto catchup = [&](cudaGraph_t graph) {
        auto hc = make_handles(graph, root_depth);
        set_catchup_conds(hc.data(), root_depth, d_a_, st);
        add_choices(st, hc, 1, depth, d_a_, true, [&](int n, cudaStream_t child) {
            mtp_.st_ = child;
            mtp_.dev_tok_in_ = d_draft_ + n - 1;
            mtp_.dev_h_in_ = dec_.hrow_dev(n - 1);
            mtp_.forward(false);
            mtp_.st_ = st;
        });
    };
    // 顶层：一个 WHILE 节点，循环体 = 一轮；每轮末尾由 kernel 决定是否继续（EOS / 轮数上限 / 上下文余量）
    cudaGraph_t G;
    Q4D_CK(cudaGraphCreate(&G, 0));
    cudaGraphConditionalHandle hw;
    Q4D_CK(cudaGraphConditionalHandleCreate(&hw, G, 1, cudaGraphCondAssignDefault));
    cudaGraphNodeParams wp{};
    wp.type = cudaGraphNodeTypeConditional;
    wp.conditional.handle = hw; wp.conditional.type = cudaGraphCondTypeWhile; wp.conditional.size = 1;
    cudaGraphNode_t wn;
    if (merge_) {
        // Compute the first draft once per graph launch, using the inputs from start().
        Q4D_CK(cudaStreamBeginCaptureToGraph(st, G, nullptr, nullptr, 0, cudaStreamCaptureModeThreadLocal));
        set_pos_from(mtp_.d_posn_, dec_.d_posn_, 0, st);
        draft_step(0);
        cudaStreamCaptureStatus cs;
        const cudaGraphNode_t* deps;
        size_t nd;
        Q4D_CK(cudaStreamGetCaptureInfo(st, &cs, nullptr, nullptr, &deps, nullptr, &nd));
        Q4D_CK(cudaGraphAddNode(&wn, G, deps, nullptr, nd, &wp));
        Q4D_CK(cudaStreamUpdateCaptureDependencies(st, &wn, nullptr, 1, cudaStreamSetCaptureDependencies));
        cudaGraph_t tmp;
        Q4D_CK(cudaStreamEndCapture(st, &tmp));
    } else {
        Q4D_CK(cudaGraphAddNode(&wn, G, nullptr, nullptr, 0, &wp));
    }
    cudaGraph_t B = wp.conditional.phGraph_out[0];
    Q4D_CK(cudaStreamBeginCaptureToGraph(st, B, nullptr, nullptr, 0, cudaStreamCaptureModeThreadLocal));

    if (!merge_) copy_i32(d_P_, dec_.d_posn_, st);
    if (log_path_) stamp(d_stamps_, d_lcyc_, 0, NSTAMP, LOG_CAP, st);
    if (!merge_) set_pos_from(mtp_.d_posn_, d_P_, 0, st);
    if (adapt_) adapt_reset(d_draft_, d_probs_, depth, d_deff_, merge_, st);
    // The serial path still needs the KV at P. Produce it before a deep
    // lookup can replace draft[0]; retain the legacy schedule for equal caps.
    const bool first_before_lookup = !merge_ && lookup_ && dl_ != D_;
    if (first_before_lookup) draft_step(0);
    if (lookup_) {   // P4：后缀查找草稿（命中且近期接受率高时替代 MTP 起草）
        lookup_scan(d_hist_, dec_.d_posn_, d_x_, d_lk_, lk_kmax_, st);
        lookup_decide(d_hist_, dec_.d_posn_, d_x_, d_lk_, d_draft_, d_probs_, d_deff_, dl_, dec_.max_tail_, mtp_.max_ctx_, lk_min_, lk_thr_, lk_alpha_, st);
    }
    for (int k = (merge_ || first_before_lookup) ? 1 : 0; k < D_; ++k) {
        if (adapt_ && k > 0) {
            cudaGraphConditionalHandle h;
            Q4D_CK(cudaGraphConditionalHandleCreate(&h, B, 0, 0));
            set_draft_cond(h, d_probs_, tau_[1], k, d_deff_, st, lookup_ ? &d_lk_->use : nullptr);
            add_if(st, h, [&](cudaStream_t child) { mtp_.st_ = child; draft_step(k); mtp_.st_ = st; });
        } else {
            draft_step(k);
        }
    }
    mtp_.dev_prob_out_ = nullptr;
    if (log_path_) stamp(d_stamps_, d_lcyc_, 1, NSTAMP, LOG_CAP, st);
    build_vtok(d_vtok_, d_x_, d_draft_, depth, st);
    dec_.d_vtok_in_ = d_vtok_;
    AcceptArgs aa;
    aa.D = D_; aa.deff = d_deff_; aa.draft = d_draft_; aa.vtok = d_vtok_; aa.vout = dec_.v_tok_; aa.pos_n = dec_.d_posn_; aa.hist = d_hist_;
    aa.x = d_x_; aa.a_out = d_a_; aa.out = d_out_; aa.nout = d_nout_; aa.stop = d_stop_; aa.max_out = max_out_;
    aa.eog = d_eog_; aa.n_eog = n_eog_; aa.stats = d_stats_;
    if (h_ctl_) { aa.limit = d_limit_; aa.h_out = h_out_; aa.h_nout = h_ctl_; aa.h_cancel = h_ctl_ + 16; }
    auto accept = [&](cudaStream_t stream) {
        if (log_path_) stamp(d_stamps_, d_lcyc_, 2, NSTAMP, LOG_CAP, stream);
        spec_accept(aa, stream);
    };
    // Keep materialization in the selected deep graph, after accept publishes
    // both a and the destination slot. Shallow choices need only accept.
    const bool deep_commits = T > Decoder::VMAX && gdn_deep_enabled();
    auto verify = [&](int rows, cudaStream_t stream) {
        dec_.st_ = stream;
        dec_.verify_forward(rows);
        dec_.st_ = st;
        if (deep_commits) {
            accept(stream);
            if (rows > Decoder::VMAX) dec_.commit_gdn_deep(rows, d_a_, 0, stream);
        }
    };
    if (adapt_) {   // 每个 T = 2..D+1 一份验证子图，按有效深度选一个
        auto hv = make_handles(B, root_depth);
        set_verify_conds(hv.data(), root_depth, d_deff_, d_probs_, tau_[2], d_draft_, st, lookup_ ? &d_lk_->use : nullptr);
        add_choices(st, hv, 1, depth, d_deff_, false, [&](int n, cudaStream_t child) {
            verify(n + 1, child);
        });
    } else if (std::getenv("Q4D_IFWRAP")) {   // 调试：固定深度的验证也包进一个恒真的 IF 子图，测嵌套子图本身的开销
        cudaGraphConditionalHandle h;
        Q4D_CK(cudaGraphConditionalHandleCreate(&h, B, 1, cudaGraphCondAssignDefault));
        add_if(st, h, [&](cudaStream_t child) { verify(T, child); });
    } else {
        verify(T, st);
    }
    if (!deep_commits) accept(st);
    if (log_path_) stamp(d_stamps_, d_lcyc_, 3, NSTAMP, LOG_CAP, st);
    if (merge_) {
        // Record this round's probabilities before the head overwrites probs[0].
        if (log_path_) log_cycle(d_lcyc_, d_a_, d_probs_, D_, d_deff_, d_logp_, LOG_CAP, st);
        auto hm = make_handles(B, root_depth + 1);
        set_merge_conds(hm.data(), root_depth + 1, d_a_, mtp_.d_posn_, hw, d_stop_, d_ncyc_, cap_, dec_.d_posn_,
                        D_ + 1, dec_.max_tail_, mtp_.max_ctx_, st);
        add_choices(st, hm, 0, depth, d_a_, false, [&](int a, cudaStream_t child) {
            mtp_.st_ = child;
            mtp_.dev_tok_out_ = d_draft_;
            mtp_.dev_prob_out_ = d_probs_;
            if (a == 0) {
                mtp_.dev_tok_in_ = d_x_;
                mtp_.dev_h_in_ = dec_.hrow_dev(0);
                mtp_.forward(true);
            } else {
                mtp_.forward_merge(a + 1, d_draft_, d_x_, dec_.hrow_dev(0));
            }
            mtp_.st_ = st;
        });
        if (log_path_) stamp(d_stamps_, d_lcyc_, 4, NSTAMP, LOG_CAP, st, true);
    } else {
        set_pos_from(mtp_.d_posn_, d_P_, 1, st);
        catchup(B);
        if (log_path_) {
            stamp(d_stamps_, d_lcyc_, 4, NSTAMP, LOG_CAP, st);
            log_cycle(d_lcyc_, d_a_, d_probs_, D_, d_deff_, d_logp_, LOG_CAP, st);
        }
        select_rows(d_hprev_, dec_.d_vhrow_, (size_t) HC * N_EMBD, HC * N_EMBD, d_a_, st);
        set_loop_cond(hw, d_stop_, d_ncyc_, cap_, dec_.d_posn_, D_ + 1, dec_.max_tail_, mtp_.max_ctx_, st);
    }
    cudaGraph_t tmp;
    Q4D_CK(cudaStreamEndCapture(st, &tmp));
    if (merge_) {
        // On exit, fix only the accepted KV. There may be no cache slot for the next draft.
        Q4D_CK(cudaStreamBeginCaptureToGraph(st, G, &wn, nullptr, 1, cudaStreamCaptureModeThreadLocal));
        catchup(G);
        if (log_path_) stamp(d_stamps_, d_lcyc_, 4, NSTAMP, LOG_CAP, st, true);
        Q4D_CK(cudaStreamEndCapture(st, &tmp));
    }
    if (std::getenv("Q4D_DBG_EDGES")) {
        size_t ne = 0;
        Q4D_CK(cudaGraphGetEdges(B, nullptr, nullptr, nullptr, &ne));
        std::vector<cudaGraphNode_t> fr(ne), to(ne); std::vector<cudaGraphEdgeData> ed2(ne);
        Q4D_CK(cudaGraphGetEdges(B, fr.data(), to.data(), ed2.data(), &ne));
        size_t np = 0; for (auto& e : ed2) np += e.type == cudaGraphDependencyTypeProgrammatic;
        std::fprintf(stderr, "q4d: WHILE body edges %zu, programmatic %zu\n", ne, np);
    }
    Q4D_CK(cudaGraphInstantiate(&g_, G, 0));
    cudaGraphDestroy(G);
    dec_.dev_mode_ = mtp_.dev_mode_ = false;
    mtp_.dev_prob_out_ = nullptr;
    mtp_.st_ = mst;
}

bool SpecLoop::launch() {
    cudaStream_t st = dec_.st_;
    int32_t posn[3];
    Q4D_CK(cudaMemcpy(posn, dec_.d_posn_, sizeof posn, cudaMemcpyDeviceToHost));
    if (posn[1] + D_ + 1 > dec_.max_tail_ || posn[0] + D_ + 1 > mtp_.max_ctx_) {
        std::fprintf(stderr, "q4d: SpecLoop out of context\n"); return false;
    }
    Q4D_CK(cudaMemsetAsync(d_ncyc_, 0, 4, st));
    Q4D_CK(cudaGraphLaunch(g_, st));   // 一次发射跑完整段生成
    return true;
}

void SpecLoop::sync_decoder() {
    int32_t posn[3];
    Q4D_CK(cudaMemcpy(posn, dec_.d_posn_, sizeof posn, cudaMemcpyDeviceToHost));
    dec_.hist_.resize(posn[0]);
    Q4D_CK(cudaMemcpy(dec_.hist_.data(), d_hist_, posn[0] * 4, cudaMemcpyDeviceToHost));
    dec_.n_tail_ = posn[1];
    dec_.recur_slot_ = posn[2];
    dec_.vT_ = 0;
}

int SpecLoop::run_stream(int limit, const std::function<bool(const int32_t*, int)>& on_tokens) {
    if (!h_ctl_) { std::fprintf(stderr, "q4d: run_stream without enable_streaming()\n"); std::abort(); }
    cudaStream_t st = dec_.st_;
    const int32_t lim = std::clamp(limit, 1, max_out_);
    Q4D_CK(cudaMemcpy(d_limit_, &lim, 4, cudaMemcpyHostToDevice));
    auto* count = reinterpret_cast<std::atomic<int32_t>*>(h_ctl_);
    auto* cancel = reinterpret_cast<std::atomic<int32_t>*>(h_ctl_ + 16);
    count->store(0); cancel->store(0);
    if (!launch()) return -1;
    int sent = 0;
    bool open = true;
    for (bool done = false; !done;) {
        // 先查 stream 再读计数：stream 完成后的那次读取一定包含全部 token
        const cudaError_t q = cudaStreamQuery(st);
        if (q != cudaSuccess && q != cudaErrorNotReady) Q4D_CK(q);
        done = q == cudaSuccess;
        const int n = count->load(std::memory_order_acquire);
        if (n > sent) {
            if (open && !on_tokens(h_out_ + sent, n - sent)) { open = false; cancel->store(1, std::memory_order_release); }
            sent = n;
        } else if (!done) {
            std::this_thread::sleep_for(std::chrono::microseconds(100));
        }
    }
    Q4D_CK(cudaStreamSynchronize(st));
    Q4D_CK(cudaMemcpy(stats_, d_stats_, 8, cudaMemcpyDeviceToHost));
    sync_decoder();
    return sent;
}

std::vector<int32_t> SpecLoop::run(int /*batch*/) {
    cudaStream_t st = dec_.st_;
    int32_t h_nout = 0, h_stop = 0;
    if (d_limit_) Q4D_CK(cudaMemcpy(d_limit_, &max_out_, 4, cudaMemcpyHostToDevice));
    if (!launch()) return {};
    Q4D_CK(cudaMemcpyAsync(&h_nout, d_nout_, 4, cudaMemcpyDeviceToHost, st));
    Q4D_CK(cudaMemcpyAsync(&h_stop, d_stop_, 4, cudaMemcpyDeviceToHost, st));
    Q4D_CK(cudaStreamSynchronize(st));
    if (!h_stop) std::fprintf(stderr, "q4d: SpecLoop stopped by cycle cap / context limit\n");
    std::vector<int32_t> out(h_nout);
    if (h_nout) Q4D_CK(cudaMemcpy(out.data(), d_out_, h_nout * 4, cudaMemcpyDeviceToHost));
    Q4D_CK(cudaMemcpy(stats_, d_stats_, 8, cudaMemcpyDeviceToHost));
    if (log_path_) {   // 每轮一行：t0..t4（ns，相对本轮开始）、a、p1..pD
        int32_t nc = 0; Q4D_CK(cudaMemcpy(&nc, d_lcyc_, 4, cudaMemcpyDeviceToHost));
        const int n = std::min(nc, LOG_CAP);
        std::vector<uint64_t> ts((size_t) n * NSTAMP); std::vector<float> lp((size_t) n * (2 + D_));
        Q4D_CK(cudaMemcpy(ts.data(), d_stamps_, ts.size() * 8, cudaMemcpyDeviceToHost));
        Q4D_CK(cudaMemcpy(lp.data(), d_logp_, lp.size() * 4, cudaMemcpyDeviceToHost));
        if (FILE* f = std::fopen(log_path_, "a")) {
            for (int c = 0; c < n; ++c) {
                const uint64_t* t = &ts[(size_t) c * NSTAMP];
                const float* row = &lp[(size_t)c * (2 + D_)];
                std::fprintf(f, "%d D%d draft_us %.1f verify_us %.1f commit_us %.1f catchup_us %.1f T %d a %d p", c, D_,
                             (t[1] - t[0]) / 1e3, (t[2] - t[1]) / 1e3, (t[3] - t[2]) / 1e3, (t[4] - t[3]) / 1e3,
                             (int)row[1 + D_], (int)row[0]);
                for (int k = 0; k < D_; ++k) std::fprintf(f, " %.4f", row[1 + k]);
                std::fprintf(f, "\n");
            }
            std::fclose(f);
        }
        Q4D_CK(cudaMemset(d_lcyc_, 0, 4));
    }
    sync_decoder();   // 便于之后继续用主机路径
    return out;
}

}  // namespace q4d

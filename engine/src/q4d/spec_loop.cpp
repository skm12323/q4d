#include "spec_loop.hpp"
#include "kernels.cuh"
#include "spec_kernels.cuh"
#include "ggml.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <unistd.h>

namespace q4d {

namespace {
template <class T> T* dalloc(size_t n) { T* p; Q4D_CK(cudaMalloc(&p, n * sizeof(T))); Q4D_CK(cudaMemset(p, 0, n * sizeof(T))); return p; }
void** dptrs(const std::vector<void*>& v) {
    void** p; Q4D_CK(cudaMalloc(&p, v.size() * sizeof(void*)));
    Q4D_CK(cudaMemcpy(p, v.data(), v.size() * sizeof(void*), cudaMemcpyHostToDevice));
    return p;
}
}  // namespace

SpecLoop::SpecLoop(Decoder& dec, Mtp& mtp, const ModelW& w, int depth, int max_out, const std::vector<int32_t>& eog)
    : dec_(dec), mtp_(mtp), w_(w), D_(depth), max_out_(max_out) {
    if (D_ < 1 || D_ + 1 > Decoder::VMAX) { std::fprintf(stderr, "q4d: SpecLoop depth must be 1..%d\n", Decoder::VMAX - 1); std::abort(); }
    // token 嵌入表整张放显存（IQ4_NL 原样字节）
    const ggml_tensor* te = w.tok_embd;
    if (te->type != GGML_TYPE_IQ4_NL) { std::fprintf(stderr, "q4d: token_embd type %d, expected IQ4_NL\n", (int) te->type); std::abort(); }
    const size_t te_bytes = ggml_nbytes(te);
    Q4D_CK(cudaMalloc(&tok_embd_, te_bytes));
    Q4D_CK(cudaMemcpy(tok_embd_, te->data, te_bytes, cudaMemcpyHostToDevice));
    // PLE 表（11.5 GB）留在主机内存，GPU 经 PCIe 直接读：优先 cudaHostRegister 映射；失败再拷到 pinned 内存
    const ggml_tensor* pt = w.ple_table;
    if (pt->type != GGML_TYPE_IQ4_NL) { std::fprintf(stderr, "q4d: PLE table type %d, expected IQ4_NL\n", (int) pt->type); std::abort(); }
    const size_t pt_bytes = ggml_nbytes(pt);
    const size_t pg = (size_t) sysconf(_SC_PAGESIZE);
    uint8_t* base = (uint8_t*) ((uintptr_t) pt->data & ~(pg - 1));
    const size_t span = ((uintptr_t) pt->data + pt_bytes - (uintptr_t) base + pg - 1) & ~(pg - 1);
    const uint8_t* dev_tab = nullptr;
    cudaError_t e = cudaHostRegister(base, span, cudaHostRegisterMapped | cudaHostRegisterReadOnly);
    if (e == cudaSuccess) {
        ple_reg_ = base; ple_registered_ = true;
        void* dp; Q4D_CK(cudaHostGetDevicePointer(&dp, base, 0));
        dev_tab = (const uint8_t*) dp + ((const uint8_t*) pt->data - base);
        std::fprintf(stderr, "q4d: PLE table %.1f GB host-registered (mapped)\n", pt_bytes / 1e9);
    } else {
        cudaGetLastError();
        std::fprintf(stderr, "q4d: cudaHostRegister failed (%s), copying PLE table to pinned memory\n", cudaGetErrorString(e));
        Q4D_CK(cudaHostAlloc(&ple_copy_, pt_bytes, cudaHostAllocMapped));
        std::memcpy(ple_copy_, pt->data, pt_bytes);
        void* dp; Q4D_CK(cudaHostGetDevicePointer(&dp, ple_copy_, 0));
        dev_tab = (const uint8_t*) dp;
    }
    PleParams p;
    p.table = dev_tab; p.row_bytes = pt->nb[1];
    for (int i = 0; i < 3; ++i) p.mult[i] = w.ple_mult[i];
    for (int h = 0; h < 16; ++h) { p.vocab[h] = w.ple_vocab[h]; p.offset[h] = w.ple_offset[h]; }
    p.eos = w.ple_eos; p.scale = w.ple_scale;

    const int max_ctx = 16384 + dec.max_tail_;   // 索引器上限 16K + tail
    d_hist_ = dalloc<int32_t>(max_ctx);
    d_x_ = dalloc<int32_t>(1); d_draft_ = dalloc<int32_t>(Decoder::VMAX); d_vtok_ = dalloc<int32_t>(Decoder::VMAX);
    d_a_ = dalloc<int32_t>(1); d_P_ = dalloc<int32_t>(1); d_out_ = dalloc<int32_t>(max_out + Decoder::VMAX + 1);
    d_nout_ = dalloc<int32_t>(1); d_stop_ = dalloc<int32_t>(1); d_stats_ = dalloc<int32_t>(2);
    n_eog_ = (int) eog.size();
    d_eog_ = dalloc<int32_t>(eog.size() + 1);
    if (n_eog_) Q4D_CK(cudaMemcpy(d_eog_, eog.data(), eog.size() * 4, cudaMemcpyHostToDevice));
    d_hprev_ = dalloc<float>((size_t) HC * N_EMBD);

    std::vector<void*> dS, sS, dC, sC;
    for (int il = 0; il < N_LAYER; ++il) {
        if (is_qsa(il)) continue;
        dS.push_back(dec.d_S_[il]); dC.push_back(dec.d_cs_[il]);
        for (int r = 0; r < Decoder::VMAX; ++r) { sS.push_back(dec.S_slot_[il][r]); sC.push_back(dec.cs_slot_[il][r]); }
    }
    n_gdn_ = (int) dS.size();
    d_dstS_ = dptrs(dS); d_srcS_ = dptrs(sS); d_dstC_ = dptrs(dC); d_srcC_ = dptrs(sC);
    std::vector<void*> dP = {dec.d_ple_hist_}, sP;
    for (int r = 0; r < Decoder::VMAX; ++r) sP.push_back(dec.ple_slot_[r]);
    d_dstP_ = dptrs(dP); d_srcP_ = dptrs(sP);

    dec.tok_embd_dev_ = tok_embd_; dec.tok_row_bytes_ = te->nb[1]; dec.ple_dev_ = p; dec.d_hist_ = d_hist_;
    mtp.tok_embd_dev_ = tok_embd_; mtp.tok_row_bytes_ = te->nb[1];
}

SpecLoop::~SpecLoop() {
    if (g_) cudaGraphExecDestroy(g_);
    if (ple_registered_) cudaHostUnregister(ple_reg_);
    if (ple_copy_) cudaFreeHost(ple_copy_);
    cudaFree(tok_embd_);
}

void SpecLoop::start(const std::vector<int32_t>& hist, int32_t x, const float* hprev_dev) {
    Q4D_CK(cudaMemcpy(d_hist_, hist.data(), hist.size() * 4, cudaMemcpyHostToDevice));
    Q4D_CK(cudaMemcpy(d_x_, &x, 4, cudaMemcpyHostToDevice));
    Q4D_CK(cudaMemcpy(d_hprev_, hprev_dev, (size_t) HC * N_EMBD * 4, cudaMemcpyDeviceToDevice));
    Q4D_CK(cudaMemset(d_nout_, 0, 4)); Q4D_CK(cudaMemset(d_stop_, 0, 4)); Q4D_CK(cudaMemset(d_stats_, 0, 8));
    stats_[0] = stats_[1] = 0;
    if (!g_) capture();
}

void SpecLoop::capture() {
    cudaStream_t st = dec_.st_;
    cudaStream_t mst = mtp_.st_;
    mtp_.st_ = st;
    dec_.dev_mode_ = mtp_.dev_mode_ = true;
    const int T = D_ + 1;
    cudaGraph_t gr;
    Q4D_CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
    copy_i32(d_P_, dec_.d_posn_, st);
    // 草稿：MTP 在 P 处理 (x, h_{P-1})，再链式
    set_pos_from(mtp_.d_posn_, d_P_, 0, st);
    for (int k = 0; k < D_; ++k) {
        mtp_.dev_tok_in_ = k == 0 ? d_x_ : d_draft_ + (k - 1);
        mtp_.dev_h_in_ = k == 0 ? d_hprev_ : mtp_.d_R_;
        mtp_.dev_tok_out_ = d_draft_ + k;
        mtp_.forward(true);
    }
    build_vtok(d_vtok_, d_x_, d_draft_, D_, st);
    dec_.d_vtok_in_ = d_vtok_;
    dec_.verify_forward(T);
    AcceptArgs aa;
    aa.D = D_; aa.draft = d_draft_; aa.vtok = d_vtok_; aa.vout = dec_.v_tok_; aa.pos_n = dec_.d_posn_; aa.hist = d_hist_;
    aa.x = d_x_; aa.a_out = d_a_; aa.out = d_out_; aa.nout = d_nout_; aa.stop = d_stop_; aa.max_out = max_out_;
    aa.eog = d_eog_; aa.n_eog = n_eog_; aa.stats = d_stats_;
    spec_accept(aa, st);
    select_copy(d_dstS_, d_srcS_, Decoder::VMAX, n_gdn_, (size_t) GDN_HV * GDN_S * GDN_S * 4, d_a_, st);
    select_copy(d_dstC_, d_srcC_, Decoder::VMAX, n_gdn_, (size_t) GDN_QKV * 3 * 4, d_a_, st);
    select_copy(d_dstP_, d_srcP_, Decoder::VMAX, 1, (size_t) HC * N_EMBD * 9 * 4, d_a_, st);
    // MTP 追赶 P+1..P+D（a 之后的步写到下一轮会先覆盖的位置）
    set_pos_from(mtp_.d_posn_, d_P_, 1, st);
    for (int i = 1; i <= D_; ++i) {
        mtp_.dev_tok_in_ = d_draft_ + (i - 1);
        mtp_.dev_h_in_ = dec_.hrow_dev(i - 1);
        mtp_.forward(false);
    }
    select_rows(d_hprev_, dec_.d_vhrow_, (size_t) HC * N_EMBD, HC * N_EMBD, d_a_, st);
    Q4D_CK(cudaStreamEndCapture(st, &gr));
    Q4D_CK(cudaGraphInstantiate(&g_, gr, 0));
    cudaGraphDestroy(gr);
    dec_.dev_mode_ = mtp_.dev_mode_ = false;
    mtp_.st_ = mst;
}

std::vector<int32_t> SpecLoop::run(int batch) {
    cudaStream_t st = dec_.st_;
    int32_t h_nout = 0, h_stop = 0, posn[2];
    while (true) {
        Q4D_CK(cudaMemcpy(posn, dec_.d_posn_, 8, cudaMemcpyDeviceToHost));
        const int room = std::min(dec_.max_tail_ - posn[1], mtp_.max_ctx_ - posn[0]) / (D_ + 1) - 1;
        const int nb = std::min(batch, room);
        if (nb <= 0) { std::fprintf(stderr, "q4d: SpecLoop out of context\n"); break; }
        for (int i = 0; i < nb; ++i) Q4D_CK(cudaGraphLaunch(g_, st));
        Q4D_CK(cudaMemcpyAsync(&h_nout, d_nout_, 4, cudaMemcpyDeviceToHost, st));
        Q4D_CK(cudaMemcpyAsync(&h_stop, d_stop_, 4, cudaMemcpyDeviceToHost, st));
        Q4D_CK(cudaStreamSynchronize(st));
        if (h_stop) break;
    }
    std::vector<int32_t> out(h_nout);
    if (h_nout) Q4D_CK(cudaMemcpy(out.data(), d_out_, h_nout * 4, cudaMemcpyDeviceToHost));
    Q4D_CK(cudaMemcpy(stats_, d_stats_, 8, cudaMemcpyDeviceToHost));
    // 把主机侧镜像同步回 Decoder，便于之后继续用主机路径
    Q4D_CK(cudaMemcpy(posn, dec_.d_posn_, 8, cudaMemcpyDeviceToHost));
    dec_.hist_.resize(posn[0]);
    Q4D_CK(cudaMemcpy(dec_.hist_.data(), d_hist_, posn[0] * 4, cudaMemcpyDeviceToHost));
    dec_.n_tail_ = posn[1];
    return out;
}

}  // namespace q4d

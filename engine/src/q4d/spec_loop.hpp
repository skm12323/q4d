#pragma once
// M3：GPU 常驻投机循环。一轮（草稿 D 步 -> verify(D+1) -> 接受 -> 按设备端 a 提交 -> MTP 追赶 -> 选下一轮 h）
// 捕获成一个 CUDA graph，主机连续发射若干轮后才同步一次（看 EOS / 取输出）。token 全程在设备上。
// 整段生成是一个 WHILE 条件节点（一次发射跑到 EOS）；循环内用 IF(a == j) 选择合并的 MTP 前向。
#include "decode.hpp"
#include "mtp.hpp"
#include "spec_kernels.cuh"
#include <functional>
#include <vector>

namespace q4d {

class SpecLoop {
public:
    SpecLoop(Decoder& dec, Mtp& mtp, const ModelW& w, int depth, int max_out, const std::vector<int32_t>& eog);
    ~SpecLoop();
    // Zero when lookup is disabled. Used before allocating decoder snapshots.
    static int lookup_depth(int mtp_depth);
    // 前提：dec 已 attach（hist = 全部已提交 token），mtp 已追赶到提示末尾。x = 下一个输入 token，hprev = h_{pos-1}
    void start(const std::vector<int32_t>& hist, int32_t x, const float* hprev_dev);
    // 跑到 EOS 或 max_out 个 token；batch = 每次同步之间发射的轮数
    std::vector<int32_t> run(int batch = 8);
    // 流式（服务端用）：须在第一次 start() 之前调用 enable_streaming()。run_stream 在 GPU 跑的同时把新 token 交给 on_tokens，
    // 返回 false 则在当前轮之后停止；limit = 本次最多输出的 token 数（≤ 构造时的 max_out）。返回值 = 输出总数，< 0 表示上下文不足。
    void enable_streaming();
    int run_stream(int limit, const std::function<bool(const int32_t*, int)>& on_tokens);
    int cycles() const { return stats_[0]; }
    int accepted() const { return stats_[1]; }

private:
    void capture();
    bool launch();          // 检查余量并发射整段生成
    void sync_decoder();    // 生成结束后把设备端位置 / 历史同步回 Decoder 的主机镜像
    int32_t *d_limit_ = nullptr, *h_out_ = nullptr, *h_ctl_ = nullptr;   // h_ctl_: [0] 已输出总数 [16] 取消标志（分开缓存行）
    Decoder& dec_;
    Mtp& mtp_;
    const ModelW& w_;
    int D_, dl_, max_out_;
    cudaGraphExec_t g_ = nullptr;
    uint64_t base_generation_ = 0;
    uint8_t* tok_embd_ = nullptr;
    int32_t *d_hist_ = nullptr, *d_x_ = nullptr, *d_draft_ = nullptr, *d_vtok_ = nullptr, *d_a_ = nullptr, *d_P_ = nullptr;
    int32_t *d_out_ = nullptr, *d_nout_ = nullptr, *d_stop_ = nullptr, *d_eog_ = nullptr, *d_stats_ = nullptr;
    int n_eog_ = 0;
    int32_t* d_ncyc_ = nullptr;
    int cap_ = 1 << 30;   // 每次发射的轮数上限
    cudaStream_t st2_ = nullptr, st3_ = nullptr;
    float* d_hprev_ = nullptr;
    int stats_[2] = {0, 0};
    // 测量（Q4D_SPEC_LOG=<文件>）：每轮 5 个时间戳（开始 / 草稿完 / 验证完 / 接受+提交完 / 追赶完）、接受数与草稿概率
    static constexpr int LOG_CAP = 8192, NSTAMP = 5;
    const char* log_path_ = nullptr;
    uint64_t* d_stamps_ = nullptr; float* d_logp_ = nullptr; float* d_probs_ = nullptr; int32_t* d_lcyc_ = nullptr;
    // M4 P2b 自适应深度（默认开，最大深度 ≥ 2 时；Q4D_ADAPT="td,tv" 调阈值，默认 0.65,0.5；Q4D_ADAPT=0 关）：前 k 步 MTP top-1 概率累乘 ≥ td 才起草第 k+1 步；起草后只验证累乘 ≥ tv 的前缀。D_ 为最大深度。
    // 后续草稿步与各 T 的验证子图都包在 IF 节点里，由设备端有效深度 d_deff_ 选择。
    bool adapt_ = false;
    bool merge_ = true;   // Q4D_MTP_MERGE=0 恢复逐步追赶
    float tau_[4] = {0.f, 0.9f, 0.9f, 0.9f};
    int32_t* d_deff_ = nullptr;
    // P4 查找草稿（Q4D_LOOKUP=0 关；Q4D_LOOKUP_P=min_match,thr,kmax,alpha）
    bool lookup_ = false; int lk_min_ = 8, lk_kmax_ = 96; float lk_thr_ = 0.6f, lk_alpha_ = 0.3f;   // 12-11 网格（各两遍）：最长匹配 24 -> 96 智能体 edit/quote/multi +2.2/+3.6/+0.9%，24 条与 96K / 269K 长上下文不变；匹配 ≥ 8（12-11）
    LookupState* d_lk_ = nullptr;
    // 在当前捕获流 st 上加一个 IF 节点，并把 body() 捕获进它的子图（在 st2_ 上）
    template <class F> void add_choices(cudaStream_t st, const std::vector<cudaGraphConditionalHandle>& root,
                                        int first, int last, const int32_t* value, bool cumulative, F&& body);
    template <class F> void add_if(cudaStream_t st, cudaGraphConditionalHandle h, F&& body);
};

}  // namespace q4d

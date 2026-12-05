#pragma once
// M3：GPU 常驻投机循环。一轮（草稿 D 步 -> verify(D+1) -> 接受 -> 按设备端 a 提交 -> MTP 追赶 -> 选下一轮 h）
// 捕获成一个 CUDA graph，主机连续发射若干轮后才同步一次（看 EOS / 取输出）。token 全程在设备上。
// 整段生成是一个 WHILE 条件节点（一次发射跑到 EOS）；MTP 追赶第 i 步包在 IF(a >= i) 里。
#include "decode.hpp"
#include "mtp.hpp"
#include <vector>

namespace q4d {

class SpecLoop {
public:
    SpecLoop(Decoder& dec, Mtp& mtp, const ModelW& w, int depth, int max_out, const std::vector<int32_t>& eog);
    ~SpecLoop();
    // 前提：dec 已 attach（hist = 全部已提交 token），mtp 已追赶到提示末尾。x = 下一个输入 token，hprev = h_{pos-1}
    void start(const std::vector<int32_t>& hist, int32_t x, const float* hprev_dev);
    // 跑到 EOS 或 max_out 个 token；batch = 每次同步之间发射的轮数
    std::vector<int32_t> run(int batch = 8);
    int cycles() const { return stats_[0]; }
    int accepted() const { return stats_[1]; }

private:
    void capture();
    Decoder& dec_;
    Mtp& mtp_;
    const ModelW& w_;
    int D_, max_out_;
    cudaGraphExec_t g_ = nullptr;
    uint8_t* tok_embd_ = nullptr;
    int32_t *d_hist_ = nullptr, *d_x_ = nullptr, *d_draft_ = nullptr, *d_vtok_ = nullptr, *d_a_ = nullptr, *d_P_ = nullptr;
    int32_t *d_out_ = nullptr, *d_nout_ = nullptr, *d_stop_ = nullptr, *d_eog_ = nullptr, *d_stats_ = nullptr;
    int n_eog_ = 0;
    int32_t* d_ncyc_ = nullptr;
    int cap_ = 1 << 30;   // 每次发射的轮数上限
    cudaStream_t st2_ = nullptr;
    float* d_hprev_ = nullptr;
    void **d_dstS_ = nullptr, **d_srcS_ = nullptr, **d_dstC_ = nullptr, **d_srcC_ = nullptr, **d_dstP_ = nullptr, **d_srcP_ = nullptr;
    int n_gdn_ = 0;
    int stats_[2] = {0, 0};
    // 测量（Q4D_SPEC_LOG=<文件>）：每轮 5 个时间戳（开始 / 草稿完 / 验证完 / 接受+提交完 / 追赶完）、接受数与草稿概率
    static constexpr int LOG_CAP = 8192, NSTAMP = 5;
    const char* log_path_ = nullptr;
    uint64_t* d_stamps_ = nullptr; float* d_logp_ = nullptr; float* d_probs_ = nullptr; int32_t* d_lcyc_ = nullptr;
};

}  // namespace q4d

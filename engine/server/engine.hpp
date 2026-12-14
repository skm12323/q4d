#pragma once
// 服务端与推理引擎之间的接口。HTTP / OpenAI 层只依赖这里，不依赖 CUDA 与 llama.cpp，
// 所以可以接一个假引擎（engine_fake.cpp）在没有 GPU 的机器上测试。
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace q4d_server {

// 提示按段给出：control = true 的段按控制 token 解析（<|im_start|> 等），false 的段只当普通文本，
// 用户内容里写的 "<|im_end|>" 不会变成控制 token。
struct Segment {
    std::string text;
    bool control = false;
};

struct GenStats {
    int prompt_tokens = 0;
    int completion_tokens = 0;   // 不含结束 token
    int cycles = 0;              // 投机轮数
    double prompt_ms = 0;        // 预填充（含首个 token 的选出）
    double gen_ms = 0;           // 首个 token 之后到结束
    bool hit_eog = false;
};

struct EngineOptions {
    std::string model;       // 分片 1
    std::string subvocab;    // 草稿子词表（空 = 全词表）
    int ctx = 32768;
    int depth = 5;
    int ubatch = 1024;
};

class Engine {
public:
    virtual ~Engine() = default;
    virtual int context() const = 0;          // 提示 + 输出的上限
    virtual std::string description() const = 0;
    virtual std::vector<int32_t> tokenize(const std::vector<Segment>& prompt) = 0;
    virtual std::string piece(int32_t token) = 0;   // 原始字节（可能是半个 UTF-8 字符）
    // 贪心生成。on_tokens 在生成过程中被多次调用（不含结束 token），返回 false = 取消。失败返回 false 并写 error。
    // 调用方保证同一时刻只有一个 generate。
    virtual bool generate(const std::vector<int32_t>& prompt, int max_new,
                          const std::function<bool(const int32_t*, int)>& on_tokens, GenStats& stats, std::string& error) = 0;
    // 自检（--selftest）：流式输出与引擎单步贪心逐 token 一致，两种 attach 方式的 logits 逐位一致。
    virtual bool self_test(const std::vector<int32_t>& prompt, int n, std::string& report) = 0;
};

std::unique_ptr<Engine> make_engine(const EngineOptions& options);

}  // namespace q4d_server

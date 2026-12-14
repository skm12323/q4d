// 假引擎：不需要 GPU 和模型，用来测试 HTTP / OpenAI 层（engine/server/test_server.mjs）。输出没有任何性能意义。
// token = 一个字节；用户消息里的 "SAY:<文本>" 决定输出内容，否则循环输出一段固定文字。每 5 ms 交出 1..6 个 token，模拟投机轮次。
#include "engine.hpp"
#include <chrono>
#include <cstdlib>
#include <thread>

namespace q4d_server {
namespace {

class FakeEngine : public Engine {
public:
    explicit FakeEngine(const EngineOptions& o) : ctx_(o.ctx) {}
    int context() const override { return ctx_; }
    std::string description() const override { return "fake engine (no model)"; }
    std::vector<int32_t> tokenize(const std::vector<Segment>& prompt) override {
        std::vector<int32_t> out;
        for (const auto& s : prompt) {
            if (s.control) out.push_back(256 + (int) s.text.size());   // 控制段算一个 token
            else for (unsigned char c : s.text) out.push_back(c);
        }
        return out;
    }
    std::string piece(int32_t t) override { return std::string(1, (char) t); }
    bool generate(const std::vector<int32_t>& prompt, int max_new, const std::function<bool(const int32_t*, int)>& on_tokens,
                  GenStats& s, std::string& error) override {
        using clock = std::chrono::steady_clock;
        std::string text;
        for (int32_t t : prompt) text += t < 256 ? (char) t : '\x01';
        std::string say;
        const size_t p = text.rfind("SAY:");
        if (p != std::string::npos) say = text.substr(p + 4, text.find('\x01', p) - p - 4);
        if (say == "FAIL") { error = "fake failure"; return false; }
        const bool eog = !say.empty();
        if (say.empty()) while ((int) say.size() < max_new) say += "the boats came slowly home and ";
        s = GenStats{};
        s.prompt_tokens = (int) prompt.size();
        auto t0 = clock::now();
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        s.prompt_ms = std::chrono::duration<double, std::milli>(clock::now() - t0).count();
        t0 = clock::now();
        const int total = std::min<int>(max_new, (int) say.size());
        for (int i = 0, k = 1; i < total; k = k % 6 + 1) {
            const int n = i == 0 ? 1 : std::min(k, total - i);
            std::vector<int32_t> out;
            for (int j = 0; j < n; ++j) out.push_back((unsigned char) say[i + j]);
            i += n; s.completion_tokens = i; ++s.cycles;
            if (!on_tokens(out.data(), n)) break;
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        s.hit_eog = eog && s.completion_tokens == (int) say.size() && (int) say.size() < max_new;
        s.gen_ms = std::chrono::duration<double, std::milli>(clock::now() - t0).count();
        return true;
    }
    bool self_test(const std::vector<int32_t>&, int, std::string& report) override { report = "fake engine: nothing to test"; return true; }

private:
    int ctx_;
};

}  // namespace

std::unique_ptr<Engine> make_engine(const EngineOptions& o) { return std::make_unique<FakeEngine>(o); }

}  // namespace q4d_server

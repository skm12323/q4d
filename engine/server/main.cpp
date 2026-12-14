// q4d_server：把引擎包成 OpenAI 兼容的本地服务。一次处理一个请求，其余排队；只有贪心解码。
// 接口：GET /health、GET /v1/models、POST /v1/chat/completions（流式与非流式）。
#include "engine.hpp"
#include "openai.hpp"
#include <cpp-httplib/httplib.h>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <memory>
#include <mutex>
#include <string>

using namespace q4d_server;

namespace {

struct Options {
    EngineOptions engine;
    std::string host = "127.0.0.1", alias = "qwen4-35b-a3b", api_key, effort = "high";
    int port = 8080, max_queue = 16;
    bool warmup = true, selftest = false;
};

void usage(const char* exe) {
    std::fprintf(stderr,
        "usage: %s -m <UD-Q4_K_XL shard 1 .gguf> [options]\n"
        "  --host ADDR        listen address (default 127.0.0.1)\n"
        "  --port N           port (default 8080)\n"
        "  --ctx N            context size, prompt + output tokens (default 32768)\n"
        "  --depth N          max MTP draft depth (default 5)\n"
        "  --ubatch N         prefill chunk in tokens (default 1024)\n"
        "  --subvocab FILE    draft sub-vocabulary (default $Q4D_SUBVOCAB)\n"
        "  --effort LEVEL     default reasoning effort: high, xhigh, low, off (default high, as the model's template)\n"
        "  --alias NAME       model name reported to clients (default qwen4-35b-a3b)\n"
        "  --api-key KEY      require 'Authorization: Bearer KEY' (or env Q4D_API_KEY)\n"
        "  --max-queue N      requests allowed to wait (default 16)\n"
        "  --no-warmup        skip the warmup generations at startup\n"
        "  --selftest         compare streamed output with step-by-step greedy decoding, then exit\n"
        "One request runs at a time. Decoding is greedy: temperature and other sampling settings are ignored.\n", exe);
}

bool parse_args(int argc, char** argv, Options& o) {
    if (const char* e = std::getenv("Q4D_SUBVOCAB")) o.engine.subvocab = e;
    if (const char* e = std::getenv("Q4D_API_KEY")) o.api_key = e;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--no-warmup") { o.warmup = false; continue; }
        if (a == "--selftest") { o.selftest = true; continue; }
        if (a == "-h" || a == "--help") return false;
        if (i + 1 >= argc) { std::fprintf(stderr, "missing value for %s\n", a.c_str()); return false; }
        const std::string v = argv[++i];
        auto num = [&](int lo, int hi) {
            char* end; const long n = std::strtol(v.c_str(), &end, 10);
            if (v.empty() || *end || n < lo || n > hi) { std::fprintf(stderr, "%s must be %d..%d\n", a.c_str(), lo, hi); std::exit(1); }
            return (int) n;
        };
        if (a == "-m" || a == "--model") o.engine.model = v;
        else if (a == "--host") o.host = v;
        else if (a == "--port") o.port = num(1, 65535);
        else if (a == "--ctx") o.engine.ctx = num(1024, 1 << 20);
        else if (a == "--depth") o.engine.depth = num(1, 12);
        else if (a == "--ubatch") o.engine.ubatch = num(64, 8192);
        else if (a == "--subvocab") o.engine.subvocab = v;
        else if (a == "--alias") o.alias = v;
        else if (a == "--api-key") o.api_key = v;
        else if (a == "--max-queue") o.max_queue = num(0, 10000);
        else if (a == "--effort") {
            if (v != "high" && v != "xhigh" && v != "low" && v != "off") { std::fprintf(stderr, "bad --effort %s\n", v.c_str()); return false; }
            o.effort = v;
        } else { std::fprintf(stderr, "unknown option %s\n", a.c_str()); return false; }
    }
    if (o.engine.model.empty()) { std::fprintf(stderr, "-m is required\n"); return false; }
    return true;
}

// 先到先得的单槽队列
class Gate {
public:
    explicit Gate(int max_waiting) : max_waiting_(max_waiting) {}
    bool enter() {
        std::unique_lock<std::mutex> l(m_);
        if (tail_ - head_ > max_waiting_) return false;   // head_ 号正在运行
        const long ticket = tail_++;
        cv_.wait(l, [&] { return ticket == head_; });
        return true;
    }
    void leave() { { std::lock_guard<std::mutex> l(m_); ++head_; } cv_.notify_all(); }
    long pending() { std::lock_guard<std::mutex> l(m_); return tail_ - head_; }
private:
    std::mutex m_; std::condition_variable cv_;
    long head_ = 0, tail_ = 0; const int max_waiting_;
};
struct Slot {   // 析构时让出
    Gate& g; bool held;
    explicit Slot(Gate& gate) : g(gate), held(gate.enter()) {}
    ~Slot() { if (held) g.leave(); }
    Slot(const Slot&) = delete; Slot& operator=(const Slot&) = delete;
};

httplib::Server* g_server = nullptr;
void on_signal(int) { if (g_server) g_server->stop(); }

std::vector<Segment> dummy_prompt(int words) {
    std::string t;
    static const char* w[] = {"The ", "harbour ", "was ", "quiet ", "and ", "the ", "boats ", "came ", "slowly ", "home. "};
    for (int i = 0; i < words; ++i) t += w[(i * 7 + i / 10) % 10];
    return render_prompt(json::array({{{"role", "user"}, {"content", t + "\n\nContinue this story in the same style."}}}), "off");
}

void send_json(httplib::Response& res, int status, const json& j) {
    res.status = status;
    res.set_content(dump(j), "application/json; charset=utf-8");
}

}  // namespace

int main(int argc, char** argv) {
    Options opt;
    if (!parse_args(argc, argv, opt)) { usage(argv[0]); return 1; }
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    std::unique_ptr<Engine> engine = make_engine(opt.engine);
    if (!engine) return 1;

    if (opt.selftest) {
        bool ok = true;
        for (int words : {20, 500, 1500}) {
            std::string report;
            const bool pass = engine->self_test(engine->tokenize(dummy_prompt(words)), 200, report);
            std::printf("%s\n", report.c_str());
            ok = ok && pass;
        }
        std::printf("selftest: %s\n", ok ? "PASS" : "FAIL");
        return ok ? 0 : 1;
    }
    if (opt.warmup) {   // 首次生成要捕获 CUDA graph、分配缓冲，提前做掉
        for (int words : {20, 500, 480}) {
            GenStats s; std::string err;
            if (!engine->generate(engine->tokenize(dummy_prompt(words)), 64, [](const int32_t*, int) { return true; }, s, err)) {
                std::fprintf(stderr, "warmup failed: %s\n", err.c_str());
                return 1;
            }
            std::printf("warmup: %d prompt tokens in %.0f ms, %d generated in %.0f ms\n", s.prompt_tokens, s.prompt_ms, s.completion_tokens, s.gen_ms);
        }
    }

    Gate gate(opt.max_queue);
    std::atomic<unsigned long> request_no{0};
    const long started = (long) std::time(nullptr);

    httplib::Server server;
    server.new_task_queue = [&] { return new httplib::ThreadPool((size_t) opt.max_queue + 8); };
    server.set_payload_max_length((size_t) 64 << 20);
    server.set_read_timeout(60);
    server.set_write_timeout(60);
    server.set_error_handler([](const httplib::Request&, httplib::Response& res) {
        if (res.body.empty()) res.set_content(dump(error_json(res.status == 404 ? "not found" : "request failed", "invalid_request_error")), "application/json");
    });
    server.set_exception_handler([](const httplib::Request&, httplib::Response& res, std::exception_ptr e) {
        try { std::rethrow_exception(e); }
        catch (const BadRequest& b) { send_json(res, 400, error_json(b.what(), "invalid_request_error", b.param)); }
        catch (const json::exception& b) { send_json(res, 400, error_json(std::string("bad JSON: ") + b.what(), "invalid_request_error")); }
        catch (const std::exception& b) { send_json(res, 500, error_json(b.what(), "server_error")); }
        catch (...) { send_json(res, 500, error_json("internal error", "server_error")); }
    });
    server.set_pre_routing_handler([&](const httplib::Request& req, httplib::Response& res) {
        if (opt.api_key.empty() || req.path == "/health") return httplib::Server::HandlerResponse::Unhandled;
        if (req.get_header_value("Authorization") == "Bearer " + opt.api_key) return httplib::Server::HandlerResponse::Unhandled;
        send_json(res, 401, error_json("invalid API key", "authentication_error"));
        return httplib::Server::HandlerResponse::Handled;
    });

    server.Get("/health", [&](const httplib::Request&, httplib::Response& res) {
        send_json(res, 200, {{"status", "ok"}, {"pending", gate.pending()}});
    });
    const auto models = [&](const httplib::Request&, httplib::Response& res) {
        send_json(res, 200, {{"object", "list"}, {"data", json::array({{{"id", opt.alias}, {"object", "model"}, {"created", started},
            {"owned_by", "q4d"}, {"meta", {{"n_ctx", engine->context()}, {"engine", engine->description()}}}}})}});
    };
    server.Get("/v1/models", models);

    const auto chat = [&](const httplib::Request& req, httplib::Response& res) {
        const auto r = std::make_shared<ChatRequest>(parse_chat_request(json::parse(req.body), opt.effort));
        const auto tokens = std::make_shared<std::vector<int32_t>>(engine->tokenize(r->prompt));
        const int room = engine->context() - (int) tokens->size();
        if (room < 1) throw BadRequest("prompt has " + std::to_string(tokens->size()) + " tokens, context is " + std::to_string(engine->context()), "messages");
        const int max_new = r->max_tokens > 0 ? std::min(r->max_tokens, room) : room;
        if (r->sampling_ignored) res.set_header("X-Q4D-Note", "greedy decoding only; sampling parameters ignored");

        const unsigned long no = ++request_no;
        const std::string id = "chatcmpl-q4d-" + std::to_string(started) + "-" + std::to_string(no);
        const long created = (long) std::time(nullptr);
        const std::string alias = opt.alias;
        auto log = [no](const GenStats& s, const char* why) {
            std::printf("request %lu: prompt %d tok %.0f ms | output %d tok %.0f ms (%.1f tok/s) | %s\n", no, s.prompt_tokens, s.prompt_ms,
                        s.completion_tokens, s.gen_ms, s.gen_ms > 0 && s.completion_tokens > 1 ? (s.completion_tokens - 1) * 1e3 / s.gen_ms : 0.0, why);
        };
        auto slot = std::make_shared<Slot>(gate);
        if (!slot->held) return send_json(res, 503, error_json("server is busy", "server_error"));

        if (!r->stream) {
            TextStream text(r->thinking(), r->stop);
            std::string content, reasoning;
            auto take = [&](const std::vector<TextStream::Delta>& ds) { for (const auto& d : ds) (d.reasoning ? reasoning : content) += d.text; };
            GenStats s; std::string err;
            const bool ok = engine->generate(*tokens, max_new, [&](const int32_t* t, int n) {
                std::string bytes; for (int i = 0; i < n; ++i) bytes += engine->piece(t[i]);
                take(text.feed(bytes));
                return !text.stopped() && !req.is_connection_closed();
            }, s, err);
            if (!ok) return send_json(res, 500, error_json(err, "server_error"));
            take(text.finish());
            const char* why = text.stopped() || s.hit_eog ? "stop" : "length";
            log(s, why);
            json msg = {{"role", "assistant"}, {"content", content}};
            if (!reasoning.empty()) msg["reasoning_content"] = reasoning;
            return send_json(res, 200, {{"id", id}, {"object", "chat.completion"}, {"created", created}, {"model", alias},
                {"choices", json::array({{{"index", 0}, {"message", msg}, {"logprobs", nullptr}, {"finish_reason", why}}})},
                {"usage", usage_json(s)}, {"timings", timings_json(s)}});
        }

        res.set_header("Cache-Control", "no-cache");
        // slot 随回调对象一起释放：客户端提前断开时也会让出
        res.set_chunked_content_provider("text/event-stream", [&engine, r, tokens, max_new, id, created, alias, log, slot](size_t, httplib::DataSink& sink) {
            auto event = [&](const json& j) { const std::string s = "data: " + dump(j) + "\n\n"; return sink.write(s.data(), s.size()); };
            auto chunk = [&](json choices) {
                json j = {{"id", id}, {"object", "chat.completion.chunk"}, {"created", created}, {"model", alias}, {"choices", std::move(choices)}};
                if (r->include_usage) j["usage"] = nullptr;
                return j;
            };
            auto delta = [&](json d, json finish) { return chunk(json::array({{{"index", 0}, {"delta", std::move(d)}, {"logprobs", nullptr}, {"finish_reason", std::move(finish)}}})); };
            TextStream text(r->thinking(), r->stop);
            auto send = [&](const std::vector<TextStream::Delta>& ds) {
                for (const auto& d : ds) if (!event(delta({{d.reasoning ? "reasoning_content" : "content", d.text}}, nullptr))) return false;
                return true;
            };
            GenStats s; std::string err;
            bool open = event(delta({{"role", "assistant"}, {"content", ""}}, nullptr));
            const bool ok = open && engine->generate(*tokens, max_new, [&](const int32_t* t, int n) {
                std::string bytes; for (int i = 0; i < n; ++i) bytes += engine->piece(t[i]);
                open = send(text.feed(bytes));
                return open && !text.stopped();
            }, s, err);
            if (!open) { log(s, "client closed"); return false; }
            if (!ok) { event(error_json(err, "server_error")); sink.done(); return true; }
            send(text.finish());
            const char* why = text.stopped() || s.hit_eog ? "stop" : "length";
            log(s, why);
            json last = delta(json::object(), why);
            last["timings"] = timings_json(s);
            event(last);
            if (r->include_usage) { json u = chunk(json::array()); u["usage"] = usage_json(s); event(u); }
            static const char fin[] = "data: [DONE]\n\n";
            sink.write(fin, sizeof fin - 1);
            sink.done();
            return true;
        });
    };
    server.Post("/v1/chat/completions", chat);

    g_server = &server;
    std::signal(SIGINT, on_signal);
    std::signal(SIGTERM, on_signal);
    std::printf("q4d_server: %s\nlistening on http://%s:%d/v1 (model %s, context %d)\n", engine->description().c_str(), opt.host.c_str(), opt.port,
                opt.alias.c_str(), engine->context());
    if (opt.api_key.empty() && opt.host != "127.0.0.1" && opt.host != "localhost")
        std::printf("warning: reachable from the network without an API key\n");
    if (!server.listen(opt.host, opt.port)) {
        if (!server.is_running() && g_server) std::fprintf(stderr, "cannot listen on %s:%d\n", opt.host.c_str(), opt.port);
        return 1;
    }
    return 0;
}

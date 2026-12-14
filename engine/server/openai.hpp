#pragma once
// OpenAI chat 请求 -> Qwen4 提示段，以及 token 字节流 -> 推理 / 正文增量。纯函数，无 GPU 依赖。
// 提示格式按 llama.cpp 4f96610ea 的 models/templates/Qwen4-35B-A3B.jinja（不含工具与多模态部分）。
#include "engine.hpp"
#include <nlohmann/json.hpp>
#include <algorithm>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace q4d_server {

using json = nlohmann::ordered_json;

// 客户端的错误（HTTP 400）
struct BadRequest : std::runtime_error {
    std::string param;
    BadRequest(const std::string& message, std::string p = "") : std::runtime_error(message), param(std::move(p)) {}
};

struct ChatRequest {
    std::vector<Segment> prompt;
    std::vector<std::string> stop;
    std::string effort;          // high / xhigh / low / off
    int max_tokens = -1;         // -1 = 到上下文上限
    bool stream = false, include_usage = false;
    bool sampling_ignored = false;   // 请求了非贪心采样（本引擎只有贪心）
    bool thinking() const { return effort != "off"; }
};

inline std::string trim(const std::string& s) {
    const char* ws = " \t\r\n\f\v";
    const size_t a = s.find_first_not_of(ws);
    return a == std::string::npos ? "" : s.substr(a, s.find_last_not_of(ws) - a + 1);
}

inline std::string content_text(const json& c, const char* where) {
    if (c.is_null()) return "";
    if (c.is_string()) return c.get<std::string>();
    if (c.is_array()) {
        std::string out;
        for (const auto& part : c) {
            if (part.is_string()) { out += part.get<std::string>(); continue; }
            if (!part.is_object() || part.value("type", json()) != "text") throw BadRequest("only text content is supported", where);
            const auto t = part.find("text");
            if (t != part.end() && t->is_string()) out += t->get<std::string>();
        }
        return out;
    }
    throw BadRequest("content must be a string or an array of text parts", where);
}

inline bool is_set(const json& b, const char* key) {
    const auto it = b.find(key);
    return it != b.end() && !it->is_null();
}

inline std::string parse_effort(const json& b, const std::string& fallback) {
    std::string effort = fallback;
    bool given = false;
    if (is_set(b, "reasoning_effort")) {
        if (!b["reasoning_effort"].is_string()) throw BadRequest("reasoning_effort must be a string", "reasoning_effort");
        const std::string e = b["reasoning_effort"];
        // OpenAI 的取值映射到模型模板支持的四档
        if (e == "off" || e == "none" || e == "minimal") effort = "off";
        else if (e == "low") effort = "low";
        else if (e == "medium" || e == "high") effort = "high";
        else if (e == "xhigh") effort = "xhigh";
        else throw BadRequest("unknown reasoning_effort '" + e + "'", "reasoning_effort");
        given = true;
    }
    if (is_set(b, "chat_template_kwargs") && b["chat_template_kwargs"].is_object() && is_set(b["chat_template_kwargs"], "enable_thinking")) {
        const auto& v = b["chat_template_kwargs"]["enable_thinking"];
        if (!v.is_boolean()) throw BadRequest("enable_thinking must be a boolean", "chat_template_kwargs");
        const bool on = v.get<bool>();
        if (given && on != (effort != "off")) throw BadRequest("enable_thinking conflicts with reasoning_effort", "reasoning_effort");
        if (!on) effort = "off";
        else if (effort == "off") effort = "high";
    }
    return effort;
}

inline std::vector<Segment> render_prompt(const json& messages, const std::string& effort) {
    std::vector<Segment> out;
    auto ctl = [&](const char* t) { out.push_back({t, true}); };
    // 相邻的普通文本合成一段，让分词结果与整段文本一起分词时一致
    auto txt = [&](const std::string& t) {
        if (t.empty()) return;
        if (!out.empty() && !out.back().control) out.back().text += t; else out.push_back({t, false});
    };
    ctl("<|im_start|>"); txt("system\nReasoning effort is set to " + effort + "."); ctl("<|im_end|>"); txt("\n");
    for (const auto& m : messages) {
        if (!m.is_object() || !is_set(m, "role") || !m["role"].is_string()) throw BadRequest("each message needs a role", "messages");
        std::string role = m["role"];
        if (role == "developer") role = "system";
        if (role == "tool" || is_set(m, "tool_calls")) throw BadRequest("tool calls are not supported", "messages");
        const std::string text = content_text(m.contains("content") ? m["content"] : json(), "messages");
        if (role == "system" || role == "user") {
            ctl("<|im_start|>"); txt(role + "\n" + text); ctl("<|im_end|>"); txt("\n");
        } else if (role == "assistant") {
            std::string reasoning;
            if (is_set(m, "reasoning_content")) reasoning = content_text(m["reasoning_content"], "messages");
            else if (is_set(m, "reasoning")) reasoning = content_text(m["reasoning"], "messages");
            ctl("<|im_start|>"); txt("assistant\n"); ctl("<think>"); txt(trim(reasoning)); ctl("</think>"); txt(trim(text));
            ctl("<|im_end|>"); txt("\n");
        } else {
            throw BadRequest("unsupported role '" + role + "'", "messages");
        }
    }
    ctl("<|im_start|>"); txt("assistant\n"); ctl("<think>");
    if (effort == "off") ctl("</think>");
    return out;
}

inline ChatRequest parse_chat_request(const json& b, const std::string& default_effort) {
    if (!b.is_object()) throw BadRequest("request body must be a JSON object");
    if (!is_set(b, "messages") || !b["messages"].is_array() || b["messages"].empty()) throw BadRequest("messages must be a non-empty array", "messages");
    // 不支持的功能明确报错，不悄悄忽略
    if (is_set(b, "tools") && !(b["tools"].is_array() && b["tools"].empty())) throw BadRequest("tools are not supported", "tools");
    if (is_set(b, "n") && b["n"] != 1) throw BadRequest("only n = 1 is supported", "n");
    if (is_set(b, "logprobs") && b["logprobs"] != false) throw BadRequest("logprobs are not supported", "logprobs");
    if (is_set(b, "response_format") && !(b["response_format"].is_object() && b["response_format"].value("type", json()) == "text"))
        throw BadRequest("only response_format type 'text' is supported", "response_format");

    ChatRequest r;
    auto boolean = [&](const json& o, const char* k) {
        if (!is_set(o, k)) return false;
        if (!o[k].is_boolean()) throw BadRequest(std::string(k) + " must be a boolean", k);
        return o[k].get<bool>();
    };
    r.stream = boolean(b, "stream");
    if (is_set(b, "stream_options") && b["stream_options"].is_object()) r.include_usage = boolean(b["stream_options"], "include_usage");
    for (const char* k : {"max_tokens", "max_completion_tokens"}) {
        if (!is_set(b, k)) continue;
        if (!b[k].is_number_integer() || b[k].get<int64_t>() < 1) throw BadRequest(std::string(k) + " must be a positive integer", k);
        r.max_tokens = (int) std::min<int64_t>(b[k].get<int64_t>(), 1 << 30);
    }
    if (is_set(b, "stop")) {
        const auto& s = b["stop"];
        if (s.is_string()) r.stop.push_back(s);
        else if (s.is_array()) for (const auto& x : s) { if (!x.is_string()) throw BadRequest("stop must hold strings", "stop"); r.stop.push_back(x); }
        else throw BadRequest("stop must be a string or an array of strings", "stop");
        r.stop.erase(std::remove(r.stop.begin(), r.stop.end(), std::string()), r.stop.end());
    }
    r.sampling_ignored = is_set(b, "temperature") && b["temperature"].is_number() && b["temperature"].get<double>() != 0.0;
    r.effort = parse_effort(b, default_effort);
    r.prompt = render_prompt(b["messages"], r.effort);
    return r;
}

// 把 token 的字节流切成推理 / 正文增量：不输出半个 UTF-8 字符，在 </think> 处切换，遇到停止串截断。
class TextStream {
public:
    struct Delta { bool reasoning; std::string text; };
    TextStream(bool thinking, std::vector<std::string> stop) : reasoning_(thinking), stop_(std::move(stop)) {}

    bool stopped() const { return stopped_; }
    std::vector<Delta> feed(const std::string& bytes) { buf_ += bytes; return drain(false); }
    std::vector<Delta> finish() { return drain(true); }

private:
    static constexpr const char* END = "</think>";
    bool reasoning_, stopped_ = false, strip_ = false;
    std::vector<std::string> stop_;
    std::string buf_;

    // s 的末尾可能是 pat 的前缀时，返回需要留住的长度
    static size_t held(const std::string& s, const std::string& pat) {
        for (size_t n = std::min(s.size(), pat.size() - 1); n > 0; --n)
            if (s.compare(s.size() - n, n, pat, 0, n) == 0) return n;
        return 0;
    }
    // 末尾不完整的 UTF-8 字符的字节数
    static size_t partial_utf8(const std::string& s) {
        for (size_t n = 1; n <= std::min<size_t>(3, s.size()); ++n) {
            const unsigned char c = s[s.size() - n];
            if ((c & 0xC0) == 0x80) continue;
            const size_t need = c >= 0xF0 ? 4 : c >= 0xE0 ? 3 : c >= 0xC0 ? 2 : 1;
            return need > n ? n : 0;
        }
        return 0;
    }
    void emit(std::vector<Delta>& out, bool reasoning, std::string t) {
        if (!reasoning && strip_) {   // </think> 之后、正文之前的换行不算正文
            const size_t p = t.find_first_not_of("\r\n");
            if (p == std::string::npos) return;
            t.erase(0, p); strip_ = false;
        }
        if (!t.empty()) out.push_back({reasoning, std::move(t)});
    }
    std::vector<Delta> drain(bool last) {
        std::vector<Delta> out;
        if (stopped_) { buf_.clear(); return out; }
        if (reasoning_) {
            const size_t p = buf_.find(END);
            if (p == std::string::npos) {
                const size_t keep = last ? 0 : std::max(held(buf_, END), partial_utf8(buf_));
                emit(out, true, buf_.substr(0, buf_.size() - keep));
                buf_.erase(0, buf_.size() - keep);
                return out;
            }
            emit(out, true, buf_.substr(0, p));
            buf_.erase(0, p + std::string(END).size());
            reasoning_ = false; strip_ = true;
        }
        // 停止串只作用于正文
        size_t cut = std::string::npos, keep = 0;
        for (const auto& s : stop_) {
            cut = std::min(cut, buf_.find(s));
            if (!last) keep = std::max(keep, held(buf_, s));
        }
        if (cut != std::string::npos) {
            emit(out, false, buf_.substr(0, cut));
            buf_.clear(); stopped_ = true;
            return out;
        }
        if (!last) keep = std::max(keep, partial_utf8(buf_));
        emit(out, false, buf_.substr(0, buf_.size() - keep));
        buf_.erase(0, buf_.size() - keep);
        return out;
    }
};

inline std::string dump(const json& j) { return j.dump(-1, ' ', false, json::error_handler_t::replace); }

inline json usage_json(const GenStats& s) {
    return {{"prompt_tokens", s.prompt_tokens}, {"completion_tokens", s.completion_tokens}, {"total_tokens", s.prompt_tokens + s.completion_tokens}};
}
// 引擎侧计时。predicted 从首个 token 之后算起，所以速度 = (输出 token 数 - 1) / 时间
inline json timings_json(const GenStats& s) {
    return {{"prompt_n", s.prompt_tokens}, {"prompt_ms", s.prompt_ms},
            {"prompt_per_second", s.prompt_ms > 0 ? s.prompt_tokens * 1e3 / s.prompt_ms : 0.0},
            {"predicted_n", s.completion_tokens}, {"predicted_ms", s.gen_ms},
            {"predicted_per_second", s.gen_ms > 0 && s.completion_tokens > 1 ? (s.completion_tokens - 1) * 1e3 / s.gen_ms : 0.0},
            {"speculative_cycles", s.cycles}};
}
inline json error_json(const std::string& message, const std::string& type, const std::string& param = "") {
    return {{"error", {{"message", message}, {"type", type}, {"param", param.empty() ? json() : json(param)}, {"code", nullptr}}}};
}

}  // namespace q4d_server

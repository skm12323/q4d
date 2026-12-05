// nextn_export (MTP-FT, from feat_export): EXP_NEXTN=1 exports the target h_nextn rows (4-stream last-layer residual,
// 8192 floats/token, what llama_get_embeddings_nextn_ith returns and what the MTP block reads as h) instead of the
// DFlash2 layer taps. Rows are written as BF16 [n, 4, 2048] (i.e. "layers" = the 4 HC streams).
// feat_export: teacher-forced export of DFlash2 target features (5 taps) from the private tap-fixed llama.cpp.
// Built out-of-tree against ~/draft-study/llama.cpp-tap (read-only use), see build.sh.
//
// Input  (EXP_IN, jsonl): {"id": "...", "np": <prompt tokens>, "toks": [prompt + continuation token ids]}
// Output (EXP_OUT dir):   feats_<shard>.bin  little-endian BF16 rows [n_tok, n_layers, n_embd]
//                         index.jsonl        one line per sequence (shard, row offset, n_tok, np, argmax check)
// Env:
//   EXP_LAYERS   comma list of GGUF layer ids (default 20,24,28,32,36)
//   EXP_START    first sequence index to process (resume), EXP_END exclusive end
//   EXP_MAX_SEC  stop at a sequence boundary after this many seconds of processing (lock lease)
//   EXP_ARGMAX=1 compute the target argmax at prompt_end-1 .. n-2 and compare with the continuation
//   EXP_SHARD_ROWS  rows per shard file (default 100000 ~ 2 GB)
//   EXP_MODE=decode  also re-run each sequence in small steps (EXP_STEP rows per call, default 1) and
//                    report feature rel-L2 / argmax agreement against the one-shot prefill (check mode, no files)
//   EXP_CB=1     capture "layer_inp-<il>" via the eval callback (FP32) and compare with the API readout and BF16
#include "arg.h"
#include "common.h"
#include "log.h"
#include "llama.h"
#include "ggml-backend.h"

#include <algorithm>
#include <chrono>
#include <clocale>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <string>
#include <vector>
#include <thread>

static std::vector<int> parse_ints(const std::string & s) {
    std::vector<int> v; size_t p = 0;
    while (p < s.size()) {
        size_t q = s.find_first_of(",]", p);
        std::string t = s.substr(p, q == std::string::npos ? std::string::npos : q - p);
        t.erase(std::remove_if(t.begin(), t.end(), [](char c){ return c == '[' || c == ' '; }), t.end());
        if (!t.empty()) v.push_back(std::stoi(t));
        if (q == std::string::npos || s[q] == ']') break;
        p = q + 1;
    }
    return v;
}
static std::string jstr(const std::string & line, const std::string & key) {
    size_t p = line.find("\"" + key + "\":"); if (p == std::string::npos) return "";
    p = line.find('"', p + key.size() + 3); size_t q = line.find('"', p + 1);
    return line.substr(p + 1, q - p - 1);
}
static long jint(const std::string & line, const std::string & key) {
    size_t p = line.find("\"" + key + "\":"); if (p == std::string::npos) return -1;
    return std::stol(line.substr(p + key.size() + 3));
}
static std::vector<int> jarr(const std::string & line, const std::string & key) {
    size_t p = line.find("\"" + key + "\":"); if (p == std::string::npos) return {};
    p = line.find('[', p); size_t q = line.find(']', p);
    return parse_ints(line.substr(p + 1, q - p - 1) + "]");
}
// minimal extraction of "key": "value" from a single-line JSON object (values may contain escapes)
static std::string jget(const std::string & line, const std::string & key) {
    const std::string pat = "\"" + key + "\":";
    size_t p = line.find(pat);
    if (p == std::string::npos) return "";
    p = line.find('"', p + pat.size());
    if (p == std::string::npos) return "";
    std::string out;
    for (size_t i = p + 1; i < line.size(); ++i) {
        char c = line[i];
        if (c == '\\' && i + 1 < line.size()) {
            char n = line[++i];
            if (n == 'n') out += '\n';
            else if (n == 't') out += '\t';
            else if (n == 'r') out += '\r';
            else if (n == 'u' && i + 4 < line.size()) {
                unsigned cp = std::stoul(line.substr(i + 1, 4), nullptr, 16);
                i += 4;
                if (cp >= 0xD800 && cp <= 0xDBFF && i + 6 < line.size() && line[i + 1] == '\\' && line[i + 2] == 'u') {
                    unsigned lo = std::stoul(line.substr(i + 3, 4), nullptr, 16);
                    cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                    i += 6;
                }
                if (cp < 0x80) out += (char) cp;
                else if (cp < 0x800) { out += (char) (0xC0 | (cp >> 6)); out += (char) (0x80 | (cp & 0x3F)); }
                else if (cp < 0x10000) { out += (char) (0xE0 | (cp >> 12)); out += (char) (0x80 | ((cp >> 6) & 0x3F)); out += (char) (0x80 | (cp & 0x3F)); }
                else { out += (char) (0xF0 | (cp >> 18)); out += (char) (0x80 | ((cp >> 12) & 0x3F)); out += (char) (0x80 | ((cp >> 6) & 0x3F)); out += (char) (0x80 | (cp & 0x3F)); }
            } else out += n;
        } else if (c == '"') break;
        else out += c;
    }
    return out;
}

static inline uint16_t f2bf(float f) {
    uint32_t u; memcpy(&u, &f, 4);
    if ((u & 0x7fffffff) > 0x7f800000) return 0x7fc0;
    u += 0x7fff + ((u >> 16) & 1);
    return (uint16_t) (u >> 16);
}
static inline float bf2f(uint16_t b) { uint32_t u = (uint32_t) b << 16; float f; memcpy(&f, &u, 4); return f; }
static double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

struct cb_state {
    std::map<std::string, std::vector<float>> cap;  // name -> data (all tokens of last graph)
    std::vector<std::string> want;
};
static bool cb_eval(struct ggml_tensor * t, bool ask, void * ud) {
    auto * st = (cb_state *) ud;
    const std::string name(t->name);
    bool hit = std::find(st->want.begin(), st->want.end(), name) != st->want.end();
    if (ask) return hit;
    if (hit && t->type == GGML_TYPE_F32) {
        auto & v = st->cap[name];
        v.resize(ggml_nelements(t));
        ggml_backend_tensor_get(t, v.data(), 0, ggml_nbytes(t));
    }
    return true;
}

int main(int argc, char ** argv) {
    std::setlocale(LC_NUMERIC, "C");
    common_params params;
    common_init();
    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_COMMON)) return 1;

    std::vector<int> layers = parse_ints(getenv("EXP_LAYERS") ? getenv("EXP_LAYERS") : "20,24,28,32,36");
    const char * in_path = getenv("EXP_IN");
    const std::string out_dir = getenv("EXP_OUT") ? getenv("EXP_OUT") : ".";
    const long start = getenv("EXP_START") ? atol(getenv("EXP_START")) : 0;
    const long end_  = getenv("EXP_END") ? atol(getenv("EXP_END")) : -1;
    const double max_sec = getenv("EXP_MAX_SEC") ? atof(getenv("EXP_MAX_SEC")) : 1e9;
    const bool do_argmax = getenv("EXP_ARGMAX") && atoi(getenv("EXP_ARGMAX"));
    const bool decode_mode = getenv("EXP_MODE") && std::string(getenv("EXP_MODE")) == "decode";
    const int  step = getenv("EXP_STEP") ? atoi(getenv("EXP_STEP")) : 1;
    const bool do_cb = getenv("EXP_CB") && atoi(getenv("EXP_CB"));
    const long shard_rows = getenv("EXP_SHARD_ROWS") ? atol(getenv("EXP_SHARD_ROWS")) : 100000;

    cb_state cbs;
    if (do_cb) {
        for (int il : layers) cbs.want.push_back("layer_inp-" + std::to_string(il));
        params.cb_eval = cb_eval;
        params.cb_eval_user_data = &cbs;
    }
    params.n_outputs_max = params.n_batch;
    params.n_outputs_max_per_seq = params.n_batch;

    const double t_load0 = now_s();
    llama_backend_init();
    auto init = common_init_from_params(params);
    llama_model * model = init->model();
    llama_context * ctx = init->context();
    const int n_embd = llama_model_n_embd(model);
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    const bool do_nextn = getenv("EXP_NEXTN") && atoi(getenv("EXP_NEXTN"));
    if (do_nextn) {
        layers = {0, 1, 2, 3};                       // the 4 HC streams of h_nextn
        llama_set_embeddings_nextn(ctx, true, false); // all rows regardless of batch.logits
    } else {
        for (int il : layers) llama_set_embeddings_layer_inp(ctx, (uint32_t) il, true);
    }
    const double t_load = now_s() - t_load0;
    LOG_INF("export: model loaded in %.1f s, n_embd=%d, layers=%zu, n_batch=%d\n", t_load, n_embd, layers.size(), params.n_batch);

    std::ifstream fin(in_path);
    std::vector<std::string> lines; std::string line;
    while (std::getline(fin, line)) if (line.size() > 5) lines.push_back(line);
    const long n_end = end_ < 0 ? (long) lines.size() : std::min<long>(end_, lines.size());

    // shard bookkeeping: continue the last shard if resuming
    FILE * fidx = nullptr; FILE * fsh = nullptr; int shard = 0; long shard_off = 0;
    const bool step_write = decode_mode && getenv("EXP_WRITE") && atoi(getenv("EXP_WRITE"));
    if (!decode_mode || step_write) {
        fidx = fopen((out_dir + "/index.jsonl").c_str(), "a");
        // find next shard id from existing files
        while (true) {
            std::string p = out_dir + "/feats_" + std::to_string(shard) + ".bin";
            FILE * f = fopen(p.c_str(), "rb");
            if (!f) break;
            fseek(f, 0, SEEK_END); long sz = ftell(f); fclose(f);
            shard_off = sz / ((long) layers.size() * n_embd * 2);
            if (shard_off < shard_rows) break;
            shard++; shard_off = 0;
        }
        fsh = fopen((out_dir + "/feats_" + std::to_string(shard) + ".bin").c_str(), "ab");
    }

    const double t0 = now_s();
    double t_dec = 0, t_write = 0, t_arg = 0; long rows = 0, n_seq = 0, n_mis = 0, n_chk = 0;
    std::vector<uint16_t> obuf; std::vector<float> feat;
    double cb_maxrel = 0, cb_maxdiff = 0, bf_rel_sum = 0, bf_rel_max = 0; long bf_n = 0;
    double dec_rel_max = 0, dec_rel_sum = 0; long dec_n = 0, dec_arg_eq = 0, dec_arg_n = 0;
    long stop_at = n_end;

    for (long si = start; si < n_end; ++si) {
        if (now_s() - t0 > max_sec) { stop_at = si; break; }
        const std::string & L = lines[si];
        const std::string id = jstr(L, "id");
        int np = (int) jint(L, "np");
        std::vector<int> toks = jarr(L, "toks");
        if (toks.empty()) {
            // {"text": <chat-templated prompt>, "cont": [continuation ids]}: tokenize like spec_probe / llama-server
            std::vector<llama_token> pt = common_tokenize(ctx, jget(L, "text"), true, true);
            std::vector<int> cont = jarr(L, "cont");
            np = (int) pt.size();
            toks.assign(pt.begin(), pt.end());
            toks.insert(toks.end(), cont.begin(), cont.end());
        }
        const int n = (int) toks.size();
        if (n > params.n_batch) { LOG_ERR("seq %s too long (%d)\n", id.c_str(), n); return 1; }

        llama_memory_clear(llama_get_memory(ctx), true);
        common_batch batch(ctx);
        for (int i = 0; i < n; ++i) batch.add(toks[i], i, 0, do_argmax && i >= np - 1 && i < n - 1);
        double ta = now_s();
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) { LOG_ERR("decode failed\n"); return 1; }
        // gather features [n, L, E]
        feat.resize((size_t) n * layers.size() * n_embd);
        if (do_nextn) {
            for (int i = 0; i < n; ++i) {
                const float * h = llama_get_embeddings_nextn_ith(ctx, i);
                memcpy(&feat[(size_t) i * 4 * n_embd], h, 4 * n_embd * sizeof(float));
            }
        } else {
            for (size_t k = 0; k < layers.size(); ++k) {
                const float * src = llama_get_embeddings_layer_inp(ctx, (uint32_t) layers[k]);
                for (int i = 0; i < n; ++i)
                    memcpy(&feat[((size_t) i * layers.size() + k) * n_embd], src + (size_t) i * n_embd, n_embd * sizeof(float));
            }
        }
        t_dec += now_s() - ta;

        // argmax check: the target's greedy token at position i predicts toks[i+1]
        std::vector<int> mis; std::vector<int> amax;
        if (do_argmax) {
            ta = now_s();
            const int n_out = n - np;
            std::vector<const float *> lgp(n_out);
            for (int j = 0; j < n_out; ++j) lgp[j] = llama_get_logits_ith(ctx, np - 1 + j);
            amax.assign(n_out, 0);
            const int n_thr = 8;
            std::vector<std::thread> thr;
            for (int t = 0; t < n_thr; ++t) thr.emplace_back([&, t]() {
                for (int j = t; j < n_out; j += n_thr) amax[j] = (int) (std::max_element(lgp[j], lgp[j] + n_vocab) - lgp[j]);
            });
            for (auto & th : thr) th.join();
            for (int j = 0; j < n_out; ++j) if (amax[j] != toks[np + j]) mis.push_back(np + j);
            n_mis += mis.size(); n_chk += n - np;
            t_arg += now_s() - ta;
        }

        // FP32 callback vs API readout vs BF16 rounding
        if (do_cb) {
            for (size_t k = 0; k < layers.size(); ++k) {
                auto & v = cbs.cap["layer_inp-" + std::to_string(layers[k])];
                if (v.size() != (size_t) n * n_embd) { LOG_WRN("cb size mismatch %zu\n", v.size()); continue; }
                for (int i = 0; i < n; ++i) {
                    double num = 0, den = 0, bnum = 0; double md = 0;
                    for (int e = 0; e < n_embd; ++e) {
                        float a = v[(size_t) i * n_embd + e], b = feat[((size_t) i * layers.size() + k) * n_embd + e];
                        md = std::max(md, (double) fabsf(a - b));
                        num += (double) (a - b) * (a - b); den += (double) a * a;
                        float r = bf2f(f2bf(a)); bnum += (double) (a - r) * (a - r);
                    }
                    cb_maxdiff = std::max(cb_maxdiff, md);
                    cb_maxrel = std::max(cb_maxrel, sqrt(num / std::max(den, 1e-30)));
                    double br = sqrt(bnum / std::max(den, 1e-30));
                    bf_rel_sum += br; bf_rel_max = std::max(bf_rel_max, br); bf_n++;
                }
            }
        }

        if (decode_mode) {
            // re-run in steps of `step` rows (like decode / T-row verify) and compare with the one-shot prefill
            std::vector<float> ref = feat;
            llama_memory_clear(llama_get_memory(ctx), true);
            for (int b0 = 0; b0 < n; b0 += step) {
                int nb = std::min(step, n - b0);
                common_batch bt(ctx);
                for (int i = 0; i < nb; ++i) bt.add(toks[b0 + i], b0 + i, 0, do_argmax && (b0 + i) >= np - 1 && (b0 + i) < n - 1);
                if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, bt.get()) != 0) { LOG_ERR("step decode failed\n"); return 1; }
                int oi = 0;
                for (int i = 0; i < nb; ++i) {
                    int p = b0 + i;
                    for (size_t k = 0; k < layers.size(); ++k) {
                        const float * src = llama_get_embeddings_layer_inp(ctx, (uint32_t) layers[k]) + (size_t) i * n_embd;
                        if (step_write) memcpy(&feat[((size_t) p * layers.size() + k) * n_embd], src, n_embd * sizeof(float));
                        const float * r = &ref[((size_t) p * layers.size() + k) * n_embd];
                        double num = 0, den = 0;
                        for (int e = 0; e < n_embd; ++e) { double d = src[e] - r[e]; num += d * d; den += (double) r[e] * r[e]; }
                        double rel = sqrt(num / std::max(den, 1e-30));
                        dec_rel_max = std::max(dec_rel_max, rel); dec_rel_sum += rel; dec_n++;
                    }
                    if (do_argmax && p >= np - 1 && p < n - 1) {
                        const float * lg = llama_get_logits_ith(ctx, i);
                        int best = (int) (std::max_element(lg, lg + n_vocab) - lg);
                        dec_arg_n++; dec_arg_eq += (best == amax[p - (np - 1)]);
                    }
                }
            }
            n_seq++;
            LOG_INF("decode-check %s n=%d step=%d: rel-L2 mean %.5f max %.5f, argmax agree %ld/%ld\n", id.c_str(), n, step,
                    dec_rel_sum / std::max(dec_n, 1L), dec_rel_max, dec_arg_eq, dec_arg_n);
            if (!step_write) continue;
            n_seq--;   // counted again below
        }

        // write BF16
        ta = now_s();
        if (shard_off + n > shard_rows && shard_off > 0) {
            fclose(fsh); shard++; shard_off = 0;
            fsh = fopen((out_dir + "/feats_" + std::to_string(shard) + ".bin").c_str(), "ab");
        }
        obuf.resize(feat.size());
        for (size_t j = 0; j < feat.size(); ++j) obuf[j] = f2bf(feat[j]);
        fwrite(obuf.data(), 2, obuf.size(), fsh);
        fflush(fsh);
        t_write += now_s() - ta;
        std::string s = "{\"i\":" + std::to_string(si) + ",\"id\":\"" + id + "\",\"shard\":" + std::to_string(shard) +
                        ",\"off\":" + std::to_string(shard_off) + ",\"n\":" + std::to_string(n) + ",\"np\":" + std::to_string(np) +
                        ",\"mis\":[";
        for (size_t j = 0; j < mis.size(); ++j) s += (j ? "," : "") + std::to_string(mis[j]);
        s += "],\"amax_mis\":[";
        for (size_t j = 0; j < mis.size(); ++j) s += (j ? "," : "") + std::to_string(amax[mis[j] - np]);
        s += "],\"toks\":[";
        for (int j = 0; j < n; ++j) s += (j ? "," : "") + std::to_string(toks[j]);
        s += "]}\n";
        fputs(s.c_str(), fidx); fflush(fidx);
        shard_off += n; rows += n; n_seq++;
    }
    if (fsh) { fflush(fsh); fclose(fsh); }
    if (fidx) fclose(fidx);
    const double tt = now_s() - t0;
    printf("{\"done\":1,\"start\":%ld,\"stop_at\":%ld,\"n_end\":%ld,\"n_seq\":%ld,\"rows\":%ld,\"t_load\":%.2f,\"t_total\":%.2f,"
           "\"t_decode\":%.2f,\"t_argmax\":%.2f,\"t_write\":%.2f,\"rows_per_s\":%.1f,\"argmax_mis\":%ld,\"argmax_chk\":%ld,"
           "\"cb_maxrel\":%.3g,\"cb_maxdiff\":%.3g,\"bf16_rel_mean\":%.5f,\"bf16_rel_max\":%.5f,"
           "\"dec_rel_mean\":%.5f,\"dec_rel_max\":%.5f,\"dec_arg_eq\":%ld,\"dec_arg_n\":%ld}\n",
           start, stop_at, n_end, n_seq, rows, t_load, tt, t_dec, t_arg, t_write, rows / std::max(tt, 1e-9), n_mis, n_chk,
           cb_maxrel, cb_maxdiff, bf_rel_sum / std::max(bf_n, 1L), bf_rel_max,
           dec_rel_sum / std::max(dec_n, 1L), dec_rel_max, dec_arg_eq, dec_arg_n);
    fflush(stdout);
    llama_backend_free();
    return 0;
}

// spec_probe: speculative-simple, instrumented for draft studies (greedy target).
// Built out-of-tree against an existing llama.cpp build (see build.sh); does not modify llama.cpp.
//
// Prompts: --file <prompts.jsonl>, each line {"id": "...", "cat": "...", "text": "<already chat-templated>"}.
// Output:  env PROBE_OUT=<path.jsonl>, one line per verify cycle:
//   {"pid","cat","cyc","n_draft","acc","tgt":[target tokens of this cycle],"draft":[...],
//    "q":[[[id,p],...] per draft position]   (only with --spec-draft-sampling probabilistic)}
//   plus one summary line per prompt: {"pid","cat","sum":1,"n_pred","cycles","t_dec_s"}.
// Each prompt is decoded with -n tokens; KV/state are cleared between prompts.
#include "arg.h"
#include "common.h"
#include "sampling.h"
#include "speculative.h"
#include "log.h"
#include "llama.h"

#include <algorithm>
#include <clocale>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

static std::string jesc(const std::string & s) {
    std::string o;
    for (char c : s) {
        if (c == '"' || c == '\\') { o += '\\'; o += c; }
        else if (c == '\n') o += "\\n";
        else if ((unsigned char) c < 0x20) { char b[8]; snprintf(b, sizeof b, "\\u%04x", c); o += b; }
        else o += c;
    }
    return o;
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

int main(int argc, char ** argv) {
    std::setlocale(LC_NUMERIC, "C");
    common_params params;
    common_init();
    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_SPECULATIVE)) return 1;

    const auto output_limits = common_speculative_get_output_limits(
            params.n_batch, params.n_parallel, common_speculative_n_max(&params.speculative));
    params.n_outputs_max = output_limits.total;
    params.n_outputs_max_per_seq = output_limits.per_seq;

    llama_backend_init();
    llama_numa_init(params.numa);

    auto llama_init_tgt = common_init_from_params(params);
    llama_model   * model_tgt = llama_init_tgt->model();
    llama_context * ctx_tgt   = llama_init_tgt->context();
    const llama_vocab * vocab = llama_model_get_vocab(model_tgt);

    common_speculative_init_result_ptr spec_init;
    {
        common_params params_dft = common_base_params_to_speculative(params);
        spec_init = common_speculative_init_from_params(params_dft, model_tgt, ctx_tgt);
        params.speculative.draft.ctx_tgt = ctx_tgt;
        params.speculative.draft.ctx_dft = spec_init->context();
    }
    llama_context * ctx_dft = params.speculative.draft.ctx_dft;
    const bool use_ckpt_tgt = common_context_can_seq_rm(ctx_tgt) == COMMON_CONTEXT_SEQ_RM_TYPE_FULL;
    const bool use_ckpt_dft = ctx_dft && common_context_can_seq_rm(ctx_dft) == COMMON_CONTEXT_SEQ_RM_TYPE_FULL;
    const bool want_q = params.speculative.draft.probabilistic;

    const char * out_path = getenv("PROBE_OUT");
    FILE * fo = fopen(out_path ? out_path : "probe.jsonl", "w");

    // prompts file is passed via --file (params.prompt_file); read lines ourselves
    std::ifstream fin(params.prompt_file);
    std::string line;
    std::vector<std::pair<std::string, std::pair<std::string, std::string>>> prompts;
    while (std::getline(fin, line)) {
        if (line.size() < 5) continue;
        prompts.push_back({jget(line, "id"), {jget(line, "cat"), jget(line, "text")}});
    }
    LOG_INF("probe: %zu prompts, n_predict=%d, q=%d\n", prompts.size(), params.n_predict, (int) want_q);

    struct common_speculative * spec = nullptr;
    try { spec = common_speculative_init(params.speculative, 1); } catch (const std::exception & e) { LOG_ERR("%s\n", e.what()); }
    if (!spec) { LOG_ERR("failed to init speculative\n"); return 1; }

    const llama_seq_id seq_id = 0;
    long tot_pred = 0, tot_cyc = 0; double tot_t = 0;

    for (auto & pr : prompts) {
        const std::string & pid = pr.first;
        const std::string & cat = pr.second.first;
        llama_memory_clear(llama_get_memory(ctx_tgt), true);
        if (ctx_dft) llama_memory_clear(llama_get_memory(ctx_dft), true);

        std::vector<llama_token> inp = common_tokenize(ctx_tgt, pr.second.second, true, true);
        common_sampler_ptr smpl(common_sampler_init(model_tgt, params.sampling));
        {
            common_batch batch_prompt(ctx_tgt);
            for (size_t i = 0; i + 1 < inp.size(); ++i) batch_prompt.add(inp[i], i, seq_id, false);
            llama_process(ctx_tgt, LLAMA_PROCESS_TYPE_DECODE, batch_prompt.get());
            if (!common_speculative_process(spec, batch_prompt)) { LOG_ERR("prompt process failed\n"); return 1; }
        }
        llama_token id_last = inp.back();
        llama_tokens prompt_tgt(inp.begin(), inp.end() - 1);
        int n_past = inp.size() - 1;
        common_speculative_begin(spec, seq_id, prompt_tgt);
        common_batch batch_tgt(ctx_tgt);
        llama_tokens draft, draft_logged;
        std::vector<std::vector<llama_token_data>> q;
        common_prompt_checkpoint ckpt;
        int n_predict = 0, cyc = 0;
        bool reeval = false, has_eos = false;
        std::string out_text;
        const auto t0 = ggml_time_us();

        while (true) {
            if (draft.empty()) {
                ckpt.update_pos(prompt_tgt.size(),
                        llama_memory_seq_pos_min(llama_get_memory(ctx_tgt), seq_id),
                        llama_memory_seq_pos_max(llama_get_memory(ctx_tgt), seq_id));
                if (use_ckpt_dft) ckpt.update_dft(ctx_dft, seq_id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
                int n_draft_max = (int) llama_n_ctx(ctx_tgt) - n_past - 2;
                if (params.n_predict >= 0) n_draft_max = std::min(n_draft_max, params.n_predict - n_predict - 1);
                n_draft_max = std::max(n_draft_max, 0);
                q.clear();
                auto & dp = common_speculative_get_draft_params(spec, seq_id);
                dp = {};
                dp.drafting = true; dp.n_max = n_draft_max; dp.pos0 = n_past; dp.id_last = id_last;
                dp.prompt = &prompt_tgt; dp.result = &draft;
                dp.result_q = want_q ? &q : nullptr;
                dp.temp = 1.0f; dp.seed = 1234;
                common_speculative_draft(spec);
                draft_logged = draft;
                reeval = false;
                if (!draft.empty() && use_ckpt_tgt) ckpt.update_tgt(ctx_tgt, seq_id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
                if (ctx_dft) {
                    if (use_ckpt_dft) GGML_ASSERT(ckpt.load_dft(ctx_dft, seq_id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY));
                    llama_memory_seq_rm(llama_get_memory(ctx_dft), seq_id, ckpt.pos_max + 1, -1);
                }
            }
            batch_tgt.clear();
            batch_tgt.add(id_last, n_past++, seq_id, true);
            for (size_t i = 0; i < draft.size(); ++i) batch_tgt.add(draft[i], n_past + i, seq_id, true);
            llama_process(ctx_tgt, LLAMA_PROCESS_TYPE_DECODE, batch_tgt.get());
            if (!common_speculative_process(spec, batch_tgt)) { LOG_ERR("spec process failed\n"); break; }
            common_sampler_ptr smpl_save;
            if (use_ckpt_tgt) smpl_save.reset(common_sampler_clone(smpl.get()));
            const size_t n_draft = draft.size();
            auto ids = common_sampler_sample_and_accept_n(smpl.get(), ctx_tgt, draft);

            auto log_cycle = [&](const llama_tokens & tgt, int acc) {
                std::string s = "{\"pid\":\"" + jesc(pid) + "\",\"cat\":\"" + cat + "\",\"cyc\":" + std::to_string(cyc) +
                                ",\"n_draft\":" + std::to_string(draft_logged.size()) + ",\"acc\":" + std::to_string(acc) + ",\"tgt\":[";
                for (size_t i = 0; i < tgt.size(); ++i) s += (i ? "," : "") + std::to_string(tgt[i]);
                s += "],\"draft\":[";
                for (size_t i = 0; i < draft_logged.size(); ++i) s += (i ? "," : "") + std::to_string(draft_logged[i]);
                s += "]";
                if (want_q) {
                    s += ",\"q\":[";
                    for (size_t j = 0; j < q.size(); ++j) {
                        s += (j ? ",[" : "[");
                        auto qj = q[j];   // DFlash2 lattice candidates are not sorted: sort before truncating
                        std::sort(qj.begin(), qj.end(), [](const llama_token_data & a, const llama_token_data & b) { return a.p > b.p; });
                        for (size_t k = 0; k < qj.size() && k < 10; ++k) {
                            char b[64]; snprintf(b, sizeof b, "%s[%d,%.4f]", k ? "," : "", qj[k].id, qj[k].p);
                            s += b;
                        }
                        s += "]";
                    }
                    s += "]";
                }
                s += "}\n";
                fputs(s.c_str(), fo);
                cyc++;
            };

            if (use_ckpt_tgt && ids.size() - 1 < n_draft) {
                if (!reeval) log_cycle(ids, (int) ids.size() - 1);
                reeval = true;
                draft = std::move(ids);
                GGML_ASSERT(ckpt.load_tgt(ctx_tgt, seq_id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY));
                llama_memory_seq_rm(llama_get_memory(ctx_tgt), seq_id, ckpt.pos_max + 1, -1);
                if (ctx_dft) {
                    GGML_ASSERT(ckpt.load_dft(ctx_dft, seq_id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY));
                    llama_memory_seq_rm(llama_get_memory(ctx_dft), seq_id, ckpt.pos_max + 1, -1);
                }
                prompt_tgt.resize(ckpt.n_tokens);
                smpl = std::move(smpl_save);
                n_past = (int) prompt_tgt.size();
                continue;
            }
            if (!reeval) {
                log_cycle(ids, (int) ids.size() - 1);
            } else {
                // re-evaluation pass of a partially accepted draft: its last token is a fresh target
                // token produced without a draft; log it as a zero-draft cycle so token counts add up
                llama_tokens last(ids.end() - 1, ids.end());
                llama_tokens save = draft_logged; draft_logged.clear();
                auto qs = q; q.clear();
                log_cycle(last, 0);
                draft_logged = save; q = qs;
            }
            common_speculative_accept(spec, seq_id, ids.size() - 1);
            n_past += ids.size() - 1;
            n_predict += ids.size();
            for (size_t i = 0; i < ids.size(); ++i) {
                prompt_tgt.push_back(id_last);
                id_last = ids[i];
                if (llama_vocab_is_eog(vocab, id_last)) { has_eos = true; break; }
                out_text += common_token_to_piece(ctx_tgt, id_last);
            }
            draft.clear();
            llama_memory_seq_rm(llama_get_memory(ctx_tgt), seq_id, n_past, -1);
            if (ctx_dft) llama_memory_seq_rm(llama_get_memory(ctx_dft), seq_id, n_past, -1);
            if ((params.n_predict >= 0 && n_predict >= params.n_predict) || has_eos) break;
        }
        const double dt = (ggml_time_us() - t0) / 1e6;
        fprintf(fo, "{\"pid\":\"%s\",\"cat\":\"%s\",\"sum\":1,\"n_pred\":%d,\"cycles\":%d,\"t_dec_s\":%.4f,\"text\":\"%s\"}\n",
                jesc(pid).c_str(), cat.c_str(), n_predict, cyc, dt, jesc(out_text).c_str());
        fflush(fo);
        tot_pred += n_predict; tot_cyc += cyc; tot_t += dt;
        LOG_INF("probe: %s/%s n_pred=%d cycles=%d tok/s=%.1f\n", cat.c_str(), pid.c_str(), n_predict, cyc, n_predict / dt);
    }
    LOG_INF("probe: total n_pred=%ld cycles=%ld E(raw)=%.3f tok/s=%.1f\n", tot_pred, tot_cyc, (double) tot_pred / tot_cyc, tot_pred / tot_t);
    fclose(fo);
    common_speculative_free(spec);
    llama_backend_free();
    return 0;
}

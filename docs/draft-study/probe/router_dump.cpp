// router_dump: prefill prompt + greedy continuation in one batch and dump the routed expert ids
// (ffn_moe_topk-<il>, int32 [n_used, T]) of the continuation tokens, to measure the expert union U(T)
// of T consecutive tokens (= the verify batch of a speculative step).
// input: --file seqs.txt, lines "<pid>\t<cat>\t<prompt-escaped-json-string-free text id list>":
//        "<pid> <cat> <n_prompt_tokens> id id id ..." (prompt tokens followed by generated tokens)
// output (env DUMP_OUT): text, per sequence: "# pid cat n_gen n_layer n_used" then for each generated token
//        one line of n_layer*n_used ids.
#include "arg.h"
#include "common.h"
#include "log.h"
#include "llama.h"
#include "ggml-backend.h"

#include <clocale>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

struct dump_state {
    std::map<int, std::vector<int32_t>> topk; // layer -> [n_used * T]
    int n_used = 0;
    int T = 0;
};

static bool cb(struct ggml_tensor * t, bool ask, void * ud) {
    auto * st = (dump_state *) ud;
    const char * name = t->name;
    if (strncmp(name, "ffn_moe_topk-", 13) != 0) return ask ? false : true;
    if (ask) return true;
    int il = atoi(name + 13);
    if (t->type != GGML_TYPE_I32) return true;
    const int n_used = t->ne[0], T = t->ne[1];
    // the tensor may be a strided view (top-k columns of an argsort over all experts): honour nb[1]
    const size_t row = t->nb[1] / sizeof(int32_t);
    std::vector<int32_t> raw(row * (T - 1) + n_used);
    ggml_backend_tensor_get(t, raw.data(), 0, raw.size() * sizeof(int32_t));
    std::vector<int32_t> buf((size_t) n_used * T);
    for (int j = 0; j < T; ++j) for (int k = 0; k < n_used; ++k) buf[(size_t) j * n_used + k] = raw[(size_t) j * row + k];
    st->topk[il] = std::move(buf);
    st->n_used = n_used; st->T = T;
    return true;
}

int main(int argc, char ** argv) {
    std::setlocale(LC_NUMERIC, "C");
    common_params params;
    common_init();
    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_COMMON)) return 1;
    dump_state st;
    params.cb_eval = cb;
    params.cb_eval_user_data = &st;
    params.warmup = false;
    llama_backend_init();
    auto init = common_init_from_params(params);
    llama_context * ctx = init->context();
    const char * out_path = getenv("DUMP_OUT");
    FILE * fo = fopen(out_path ? out_path : "router.txt", "w");
    std::ifstream fin(params.prompt_file);
    std::string line;
    while (std::getline(fin, line)) {
        std::istringstream is(line);
        std::string pid, cat; int np;
        is >> pid >> cat >> np;
        std::vector<llama_token> toks; int x;
        while (is >> x) toks.push_back(x);
        llama_memory_clear(llama_get_memory(ctx), true);
        st.topk.clear();
        llama_batch b = llama_batch_init(toks.size(), 0, 1);
        for (size_t i = 0; i < toks.size(); ++i) {
            b.token[i] = toks[i]; b.pos[i] = i; b.n_seq_id[i] = 1; b.seq_id[i][0] = 0; b.logits[i] = (i + 1 == toks.size());
        }
        b.n_tokens = toks.size();
        if (llama_decode(ctx, b) != 0) { LOG_ERR("decode failed\n"); return 1; }
        llama_batch_free(b);
        const int n_layer = st.topk.size();
        const int n_gen = toks.size() - np;
        fprintf(fo, "# %s %s %d %d %d\n", pid.c_str(), cat.c_str(), n_gen, n_layer, st.n_used);
        for (int t = np; t < (int) toks.size(); ++t) {
            std::string s;
            for (auto & kv : st.topk) {
                for (int k = 0; k < st.n_used; ++k) { s += std::to_string(kv.second[(size_t) t * st.n_used + k]); s += ' '; }
            }
            s += '\n';
            fputs(s.c_str(), fo);
        }
        LOG_INF("router_dump: %s n_tok=%zu n_gen=%d layers=%d\n", pid.c_str(), toks.size(), n_gen, n_layer);
    }
    fclose(fo);
    llama_backend_free();
    return 0;
}

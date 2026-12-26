// Dump token ids and last-position logits for one prompt, to compare against
// the packed Puli runner. Private Puli helper, not part of upstream.

#include "arg.h"
#include "common.h"
#include "log.h"
#include "llama.h"

#include <clocale>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

int main(int argc, char ** argv) {
    std::setlocale(LC_NUMERIC, "C");

    std::string dump_path = "puli-logits.bin";
    bool warmup = false;
    std::vector<char *> args;
    for (int i = 0; i < argc; ++i) {
        if (strcmp(argv[i], "--dump") == 0 && i + 1 < argc) {
            dump_path = argv[++i];
            continue;
        }
        if (strcmp(argv[i], "--warmup") == 0) {
            warmup = true;
            continue;
        }
        args.push_back(argv[i]);
    }

    common_params params;
    common_init();

    if (!common_params_parse((int) args.size(), args.data(), params, LLAMA_EXAMPLE_COMMON)) {
        return 1;
    }

    params.warmup = warmup;

    llama_backend_init();
    llama_numa_init(params.numa);

    auto llama_init = common_init_from_params(params);

    const llama_model * model = llama_init->model();
    llama_context *     ctx   = llama_init->context();
    if (model == nullptr || ctx == nullptr) {
        LOG_ERR("%s : failed to init\n", __func__);
        return 1;
    }

    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);

    const bool add_bos = llama_vocab_get_add_bos(vocab);
    std::vector<llama_token> tokens = common_tokenize(ctx, params.prompt, add_bos, true);
    if (tokens.empty()) {
        LOG_ERR("%s : no input tokens (use -p)\n", __func__);
        return 1;
    }

    if (llama_decode(ctx, llama_batch_get_one(tokens.data(), tokens.size()))) {
        LOG_ERR("%s : failed to eval\n", __func__);
        return 1;
    }

    const float * logits = llama_get_logits_ith(ctx, -1);
    if (logits == nullptr) {
        LOG_ERR("%s : no logits\n", __func__);
        return 1;
    }

    FILE * f = fopen(dump_path.c_str(), "wb");
    if (f == nullptr) {
        LOG_ERR("%s : cannot open %s\n", __func__, dump_path.c_str());
        return 1;
    }
    const int32_t n_tok = (int32_t) tokens.size();
    fwrite(&n_tok,   sizeof(n_tok),   1, f);
    fwrite(&n_vocab, sizeof(n_vocab), 1, f);
    std::vector<int32_t> ids(tokens.begin(), tokens.end());
    fwrite(ids.data(), sizeof(int32_t), ids.size(), f);
    fwrite(logits, sizeof(float), (size_t) n_vocab, f);
    fclose(f);

    LOG_INF("%s : %d tokens, %d vocab, last token %d, dumped to %s\n",
            __func__, n_tok, n_vocab, tokens.back(), dump_path.c_str());

    llama_backend_free();
    return 0;
}

// edge cases of model, adapter and context creation, and of decoding, that must not end the process or give wrong results

#include "common.h"
#include "ggml.h"
#include "gguf.h"
#include "llama.h"
#include "llama-cpp.h"

#undef NDEBUG
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

static void rewrite_gguf(const std::string & src, const std::string & dst, const std::function<void(gguf_context *)> & edit) {
    ggml_context * ctx_data = nullptr;
    gguf_context * gguf_src = gguf_init_from_file(src.c_str(), { /*.no_alloc =*/ false, /*.ctx =*/ &ctx_data });
    assert(gguf_src != nullptr);
    gguf_context * gguf = gguf_init_empty();
    gguf_set_kv(gguf, gguf_src);
    for (int64_t i = 0; i < gguf_get_n_tensors(gguf_src); i++) {
        gguf_add_tensor(gguf, ggml_get_tensor(ctx_data, gguf_get_tensor_name(gguf_src, i)));
    }
    edit(gguf);
    assert(gguf_write_to_file(gguf, dst.c_str(), /*only_meta =*/ false));
    gguf_free(gguf);
    gguf_free(gguf_src);
    ggml_free(ctx_data);
}

static llama_model_ptr load(const std::string & path) {
    llama_model_params params = llama_model_default_params();
    params.n_gpu_layers = 0;
    return llama_model_ptr(llama_model_load_from_file(path.c_str(), params));
}

static llama_context_ptr make_ctx(llama_model * model, const std::function<void(llama_context_params &)> & edit = {}) {
    llama_context_params params = llama_context_default_params();
    params.n_ctx           = 128;
    params.n_seq_max       = 4;
    params.kv_unified      = true;
    params.n_threads       = 1;
    params.n_threads_batch = 1;
    if (edit) {
        edit(params);
    }
    return llama_context_ptr(llama_init_from_model(model, params));
}

// decodes the positions [p0, p1) for all seqs, every token is shared by them
static int32_t decode(llama_context * ctx, llama_pos p0, llama_pos p1, const std::vector<llama_seq_id> & seqs) {
    common_batch batch(ctx);
    for (llama_pos p = p0; p < p1; p++) {
        batch.add((p*7 + 3) % 128, p, seqs, p == p1 - 1);
    }
    return llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get());
}

static std::vector<float> last_logits(llama_context * ctx) {
    const float * logits = llama_get_logits_ith(ctx, -1);
    assert(logits != nullptr);
    return { logits, logits + llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(ctx))) };
}

static bool same_logits(const std::vector<float> & a, const std::vector<float> & b) {
    return std::equal(a.begin(), a.end(), b.begin(), b.end(), [](float x, float y) { return std::fabs(x - y) < 1e-4f; });
}

static void test_invalid_hparams(const std::string & dir, const std::string & tmp) {
    const auto set_u32 = [&](const std::string & arch, const char * key, uint32_t val) {
        rewrite_gguf(dir + "/" + arch + "-moe.gguf", tmp, [&](gguf_context * gguf) {
            gguf_set_val_u32(gguf, (arch + "." + key).c_str(), val);
        });
        printf("%s.%s = %u\n", arch.c_str(), key, val);
        return load(tmp);
    };

    assert(set_u32("llama", "expert_group_count", 0) != nullptr);

    assert(set_u32("llama", "block_count",                0) == nullptr);
    assert(set_u32("llama", "block_count",             1000) == nullptr);
    assert(set_u32("llama", "nextn_predict_layers",    1000) == nullptr);
    assert(set_u32("llama", "expert_group_count",      1000) == nullptr);
    assert(set_u32("deepseek2", "expert_gating_func",    99) == nullptr);

    for (const char * key : { "classifier.activation", "rope.scaling.type" }) {
        rewrite_gguf(dir + "/llama-dense.gguf", tmp, [&](gguf_context * gguf) {
            gguf_set_val_str(gguf, (std::string("llama.") + key).c_str(), "unknown");
        });
        assert(load(tmp) == nullptr);
    }
}

// more sequences than n_batch
static void test_n_seq_max(llama_model * model) {
    std::vector<float> logits[2];
    for (const uint32_t n_batch : { 64, 8 }) {
        llama_context_ptr ctx = make_ctx(model, [&](llama_context_params & params) {
            params.n_ctx     = 512;
            params.n_batch   = n_batch;
            params.n_seq_max = 16;
        });
        assert(ctx != nullptr);
        common_batch batch(ctx.get());
        for (llama_seq_id s = 0; s < 16; s++) {
            batch.add(s + 1, 0, s, true);
            if (batch.size() == 8) {
                assert(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0);
                batch.clear();
            }
        }
        logits[n_batch == 8] = last_logits(ctx.get());
    }
    assert(same_logits(logits[0], logits[1]));

    assert(make_ctx(model, [](llama_context_params & params) { params.n_batch = 0; }) == nullptr);
}

// a prefix that is shared by several sequences must give the same result as in one sequence
static void test_shared_tokens(llama_model * model) {
    std::vector<float> expected;
    for (const std::vector<llama_seq_id> & seqs : std::vector<std::vector<llama_seq_id>> { { 0 }, { 0, 1 }, { 0, 2 }, { 1, 3 } }) {
        llama_context_ptr ctx = make_ctx(model);
        assert(decode(ctx.get(), 0, 10, seqs) == 0);
        if (expected.empty()) {
            expected = last_logits(ctx.get());
        }
        assert(same_logits(expected, last_logits(ctx.get())));
    }
}

// after an abort, a decode that continues from seq_pos_max() + 1 must match a decode without an abort
static void test_abort(llama_model * model, bool can_rm_tail, bool can_share, uint32_t n_rs_seq) {
    const auto edit = [&](llama_context_params & params) { params.n_rs_seq = n_rs_seq; };
    for (const std::vector<llama_seq_id> & seqs : std::vector<std::vector<llama_seq_id>> { { 0 }, { 0, 1 } }) {
        if (seqs.size() > 1 && !can_share) {
            continue;
        }
        llama_context_ptr ref = make_ctx(model, edit);
        assert(decode(ref.get(), 0, 4, seqs) == 0);
        assert(decode(ref.get(), 4, 7, seqs) == 0);
        assert(decode(ref.get(), 7, 8, seqs) == 0);

        llama_context_ptr ctx = make_ctx(model, edit);
        assert(decode(ctx.get(), 0, 4, seqs) == 0);
        llama_set_abort_callback(ctx.get(), [](void *) { return true; }, nullptr);
        assert(decode(ctx.get(), 4, 7, seqs) == 2);
        llama_set_abort_callback(ctx.get(), nullptr, nullptr);

        const llama_pos pos_max = llama_memory_seq_pos_max(llama_get_memory(ctx.get()), 0);
        for (const llama_seq_id s : seqs) {
            assert(llama_memory_seq_pos_max(llama_get_memory(ctx.get()), s) == (can_rm_tail ? 3 : -1));
        }
        assert(decode(ctx.get(), pos_max + 1, 8, seqs) == 0);
        assert(same_logits(last_logits(ref.get()), last_logits(ctx.get())));
    }
}

static void test_state_seq_id(llama_model * model) {
    for (const bool kv_unified : { true, false }) {
        llama_context_ptr ctx = make_ctx(model, [&](llama_context_params & params) { params.kv_unified = kv_unified; });
        assert(decode(ctx.get(), 0, 4, { 0 }) == 0);
        std::vector<uint8_t> state(llama_state_seq_get_size(ctx.get(), 0));
        assert(llama_state_seq_get_data(ctx.get(), state.data(), state.size(), 0) == state.size());

        assert(llama_state_seq_set_data(ctx.get(), state.data(), state.size(), 1) == state.size());
        for (const llama_seq_id s : { -2, 1000 }) {
            assert(llama_state_seq_set_data(ctx.get(), state.data(), state.size(), s) == 0);
        }
        // n_seq_max itself: only some memory types accept it with a unified KV cache
        const size_t n_read = llama_state_seq_set_data(ctx.get(), state.data(), state.size(), 4);
        assert(n_read == 0 || (kv_unified && n_read == state.size()));
        assert(decode(ctx.get(), 4, 5, { 1 }) == 0);
    }
}

static llama_model_ptr load_vocab(const std::string & path, const std::string & tokenizer, const std::vector<std::pair<std::string, llama_token_type>> & tokens, const std::function<void(gguf_context *)> & edit = [](gguf_context *) {}) {
    std::vector<const char *> texts;
    std::vector<int32_t>      types;
    for (const auto & [text, type] : tokens) {
        texts.push_back(text.c_str());
        types.push_back(type);
    }
    const std::vector<float> scores(tokens.size());
    const char * merges[] = { "a b" };

    gguf_context * gguf = gguf_init_empty();
    gguf_set_val_str (gguf, "general.architecture", "llama");
    gguf_set_val_str (gguf, "tokenizer.ggml.model", tokenizer.c_str());
    gguf_set_arr_str (gguf, "tokenizer.ggml.tokens", texts.data(), texts.size());
    gguf_set_arr_data(gguf, "tokenizer.ggml.scores", GGUF_TYPE_FLOAT32, scores.data(), scores.size());
    gguf_set_arr_data(gguf, "tokenizer.ggml.token_type", GGUF_TYPE_INT32, types.data(), types.size());
    gguf_set_arr_str (gguf, "tokenizer.ggml.merges", merges, 1);
    edit(gguf);
    assert(gguf_write_to_file(gguf, path.c_str(), /*only_meta =*/ false));
    gguf_free(gguf);

    llama_model_params params = llama_model_default_params();
    params.vocab_only = true;
    return llama_model_ptr(llama_model_load_from_file(path.c_str(), params));
}

static std::vector<llama_token> tokenize(const llama_model_ptr & model, const std::string & text) {
    std::vector<llama_token> res(text.size() + 16);
    const int32_t n = llama_tokenize(llama_model_get_vocab(model.get()), text.c_str(), text.size(), res.data(), res.size(), /*add_special =*/ true, /*parse_special =*/ true);
    assert(n >= 0);
    res.resize(n);
    return res;
}

static void test_vocab(const std::string & tmp) {
    const auto normal  = LLAMA_TOKEN_TYPE_NORMAL;
    const auto control = LLAMA_TOKEN_TYPE_CONTROL;
    const auto unknown = LLAMA_TOKEN_TYPE_UNKNOWN;

    // the same token text twice
    assert(load_vocab(tmp, "t5", { { "<pad>", control }, { "</s>", control }, { "<unk>", unknown }, { "a", normal }, { "a", normal } }) == nullptr);

    // BOS, EOS or SEP is to be added, but the vocab does not have it
    const auto add_bos_eos = [](gguf_context * gguf) {
        gguf_set_val_bool(gguf, "tokenizer.ggml.add_bos_token", true);
        gguf_set_val_bool(gguf, "tokenizer.ggml.add_eos_token", true);
    };
    llama_model_ptr model = load_vocab(tmp, "llama", { { "a", normal } }, add_bos_eos);
    assert(model != nullptr);
    assert(!llama_vocab_get_add_bos(llama_model_get_vocab(model.get())));
    assert(!llama_vocab_get_add_eos(llama_model_get_vocab(model.get())));
    assert(tokenize(model, "a").back() == 0);

    model = load_vocab(tmp, "gpt2", { { "a", normal }, { "b", normal }, { "ab", normal } }, [&](gguf_context * gguf) {
        gguf_set_val_str(gguf, "tokenizer.ggml.pre", "llama-bpe");
        add_bos_eos(gguf);
    });
    assert(model != nullptr);
    assert(tokenize(model, "ab") == std::vector<llama_token>({ 2 }));

    model = load_vocab(tmp, "gemma4", { { "<pad>", control }, { "a", normal }, { "b", normal }, { "ab", normal } });
    assert(model != nullptr);
    assert(tokenize(model, "ab") == std::vector<llama_token>({ 3 }));

    model = load_vocab(tmp, "bert", { { "[PAD]", control }, { "[UNK]", control }, { "\xe2\x96\x81" "a", normal } });
    assert(model != nullptr);
    assert(tokenize(model, "a") == std::vector<llama_token>({ 2 }));

    model = load_vocab(tmp, "t5", { { "<pad>", control }, { "</s>", control }, { "<unk>", unknown }, { "b", normal }, { "a", normal } }, add_bos_eos);
    assert(model != nullptr);
    assert(tokenize(model, "a") == std::vector<llama_token>({ 4, 1 }));

    // no byte tokens: a character that is not in the vocab gives the unknown token
    model = load_vocab(tmp, "llama", { { "<unk>", unknown }, { "<s>", control }, { "</s>", control }, { "\xe2\x96\x81", normal }, { "a", normal } });
    assert(model != nullptr);
    assert(tokenize(model, "ab") == std::vector<llama_token>({ 1, 3, 4, 0 }));

    const llama_vocab * vocab = llama_model_get_vocab(model.get());
    assert( llama_vocab_is_control(vocab, 1));
    assert(!llama_vocab_is_control(vocab, 4));
    assert(!llama_vocab_is_control(vocab, LLAMA_TOKEN_NULL));
    assert(!llama_vocab_is_control(vocab, llama_vocab_n_tokens(vocab)));
}

static void test_grammar(const std::string & tmp) {
    const auto normal  = LLAMA_TOKEN_TYPE_NORMAL;
    const auto control = LLAMA_TOKEN_TYPE_CONTROL;
    const auto byte    = LLAMA_TOKEN_TYPE_BYTE;

    llama_model_ptr model = load_vocab(tmp, "llama", {
        { "<unk>", LLAMA_TOKEN_TYPE_UNKNOWN }, { "<s>", control }, { "</s>", control },
        { "a", normal }, { "a\xff", normal }, { "<0xC3>", byte }, { "<0xA9>", byte }, { "ab", normal }, { "b", normal },
    });
    assert(model != nullptr);
    const llama_vocab * vocab = llama_model_get_vocab(model.get());

    const auto allowed = [&](llama_sampler * smpl) {
        std::vector<llama_token_data> data;
        for (llama_token id = 0; id < llama_vocab_n_tokens(vocab); id++) {
            data.push_back({ id, 0.0f, 0.0f });
        }
        llama_token_data_array cur_p = { data.data(), data.size(), -1, false };
        llama_sampler_apply(smpl, &cur_p);
        std::vector<llama_token> res;
        for (const auto & cur : data) {
            if (!std::isinf(cur.logit)) {
                res.push_back(cur.id);
            }
        }
        return res;
    };

    // "a", a character of two byte tokens, "b"
    llama_sampler_ptr smpl(llama_sampler_init_grammar(vocab, "root ::= \"a\" \"\xc3\xa9\" \"b\"", "root"));
    assert(smpl != nullptr);
    assert(allowed(smpl.get()) == std::vector<llama_token>({ 3 }));

    // an end of generation token before the end of the grammar is an error that the caller can handle
    bool thrown = false;
    try {
        llama_sampler_accept(smpl.get(), llama_vocab_eos(vocab));
    } catch (const std::runtime_error &) {
        thrown = true;
    }
    assert(thrown);

    llama_sampler_accept(smpl.get(), 3);
    assert(allowed(smpl.get()) == std::vector<llama_token>({ 5 }));
    llama_sampler_accept(smpl.get(), 5);
    assert(allowed(smpl.get()) == std::vector<llama_token>({ 6 }));
    llama_sampler_accept(smpl.get(), 6);
    assert(allowed(smpl.get()) == std::vector<llama_token>({ 8 }));
    llama_sampler_accept(smpl.get(), 8);
    assert(allowed(smpl.get()) == std::vector<llama_token>({ 2 }));
    llama_sampler_accept(smpl.get(), llama_vocab_eos(vocab));

    const char * pattern = "[a";
    assert(llama_sampler_init_grammar_lazy_patterns(vocab, "root ::= \"a\"", "root", &pattern, 1, nullptr, 0) == nullptr);
}

// a model without data has the same number of tokens, but not the tokens
static void test_no_alloc(const std::string & src, const std::string & tmp) {
    rewrite_gguf(src, tmp, [](gguf_context * gguf) {
        const int64_t n_vocab = gguf_get_val_u32(gguf, gguf_find_key(gguf, "llama.vocab_size"));
        std::vector<std::string> texts = { "<unk>", "<s>", "</s>" };
        for (int64_t i = texts.size(); i < n_vocab; i++) {
            texts.push_back("t" + std::to_string(i));
        }
        std::vector<const char *> ptrs;
        for (const auto & text : texts) {
            ptrs.push_back(text.c_str());
        }
        gguf_set_val_str(gguf, "tokenizer.ggml.model", "llama");
        gguf_set_arr_str(gguf, "tokenizer.ggml.tokens", ptrs.data(), ptrs.size());
    });
    llama_model_ptr model = load(tmp);
    assert(model != nullptr);
    const llama_vocab * vocab = llama_model_get_vocab(model.get());
    assert(llama_vocab_type(vocab) == LLAMA_VOCAB_TYPE_SPM);

    for (const bool vocab_only : { false, true }) {
        llama_model_params params = llama_model_default_params();
        params.n_gpu_layers = 0;
        params.load_mode    = LLAMA_LOAD_MODE_NONE;
        params.no_alloc     = true;
        params.vocab_only   = vocab_only;
        llama_model_ptr measured(llama_model_load_from_file(tmp.c_str(), params));
        assert(measured != nullptr);
        const llama_vocab * vocab_measured = llama_model_get_vocab(measured.get());
        assert(llama_vocab_n_tokens(vocab_measured) == llama_vocab_n_tokens(vocab));
        assert(llama_vocab_type(vocab_measured) == (vocab_only ? LLAMA_VOCAB_TYPE_SPM : LLAMA_VOCAB_TYPE_NONE));
        assert(llama_model_size(measured.get()) == llama_model_size(model.get()));
    }
}

int main(int argc, char ** argv) {
    assert(argc == 2);
    const std::string dir = argv[1];
    const std::string tmp = "test-init-edge-cases.gguf";

    llama_backend_init();

    // unchanged copy: checks the helper
    rewrite_gguf(dir + "/deepseek4-moe.gguf", tmp, [](gguf_context *) {});
    assert(load(tmp) != nullptr);

    rewrite_gguf(dir + "/deepseek4-moe.gguf", tmp, [](gguf_context * gguf) {
        gguf_set_val_u32(gguf, "deepseek4.attention.output_group_count", 0);
    });
    assert(load(tmp) == nullptr);

    rewrite_gguf(dir + "/llama-dense.gguf", tmp, [](gguf_context * gguf) {
        gguf_set_val_str(gguf, "tokenizer.ggml.model", "gpt2");
        gguf_set_arr_str(gguf, "tokenizer.ggml.tokens", nullptr, 0);
    });
    assert(load(tmp) == nullptr);

    test_vocab(tmp);
    test_grammar(tmp);
    test_no_alloc(dir + "/llama-dense.gguf", tmp);

    llama_model_ptr model = load(dir + "/llama-dense.gguf");
    assert(model != nullptr);
    for (const bool valid : { true, false }) {
        gguf_context * gguf = gguf_init_empty();
        gguf_set_val_str(gguf, "general.type", "adapter");
        gguf_set_val_str(gguf, "general.architecture", "llama");
        gguf_set_val_str(gguf, "adapter.type", "lora");
        if (valid) {
            gguf_set_val_f32(gguf, "adapter.lora.alpha", 8.0f);
        } else {
            gguf_set_val_u32(gguf, "adapter.lora.alpha", 8);
        }
        assert(gguf_write_to_file(gguf, tmp.c_str(), /*only_meta =*/ false));
        gguf_free(gguf);

        llama_adapter_lora * adapter = llama_adapter_lora_init(model.get(), tmp.c_str());
        printf("adapter with %s alpha: %s\n", valid ? "f32" : "u32", adapter ? "loaded" : "rejected");
        assert(valid || adapter == nullptr);
    }

    // the ubatch size is not a multiple of the sequence count
    model = load(dir + "/kimi-linear-moe.gguf");
    assert(model != nullptr);
    for (const uint32_t n_seq_max : { 3, 5, 7 }) {
        llama_context_params params = llama_context_default_params();
        params.n_ctx      = 512 * n_seq_max;
        params.n_batch    = 512;
        params.n_ubatch   = 512;
        params.n_seq_max  = n_seq_max;
        params.kv_unified = false;
        llama_context_ptr ctx(llama_init_from_model(model.get(), params));
        assert(ctx != nullptr);
    }

    test_invalid_hparams(dir, tmp);

    model = load(dir + "/llama-dense.gguf");
    test_n_seq_max(model.get());
    {
        // a model without an encoder cannot encode
        llama_context_ptr ctx = make_ctx(model.get());
        common_batch batch(ctx.get());
        batch.add(1, 0, 0, true);
        assert(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_ENCODE, batch.get()) == -1);
        assert(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0);
    }
    {
        // the n-gram embeddings cannot use shared tokens
        llama_model_ptr model_ple = load(dir + "/qwen4exp-moe.gguf");
        llama_context_ptr ctx = make_ctx(model_ple.get());
        assert(decode(ctx.get(), 0, 4, { 0, 1 }) == -1);
        assert(decode(ctx.get(), 0, 4, { 0 }) == 0);
    }

    const struct {
        const char * name;
        bool         can_rm_tail;
        bool         can_share; // a recurrent memory without a KV cache does not support shared tokens
    } models[] = {
        { "llama-dense",     true,  true  },
        { "mamba-dense",     false, false },
        { "falcon-h1-dense", false, true  },
        { "lfm2-dense",      false, true  },
        { "minimax-01-moe",  false, true  },
        { "deepseek4-moe",   false, true  },
    };
    for (const auto & m : models) {
        printf("decode: %s\n", m.name);
        model = load(dir + "/" + m.name + ".gguf");
        assert(model != nullptr);
        if (m.can_share) {
            test_shared_tokens(model.get());
        }
        test_abort(model.get(), m.can_rm_tail, m.can_share, 0);
        test_abort(model.get(), m.can_rm_tail, m.can_share, 4);
        test_state_seq_id(model.get());
    }

    std::remove(tmp.c_str());
    llama_backend_free();
    return 0;
}

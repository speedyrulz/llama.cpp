// edge cases of model, adapter and context creation that must not end the process

#include "ggml.h"
#include "gguf.h"
#include "llama.h"
#include "llama-cpp.h"

#undef NDEBUG
#include <cassert>
#include <cstdio>
#include <functional>
#include <string>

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

    std::remove(tmp.c_str());
    llama_backend_free();
    return 0;
}

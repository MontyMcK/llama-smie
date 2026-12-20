#include "common.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "gguf.h"
#include "llama-cpp.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>
template <typename T>
static void set_tensor(ggml_tensor * t, const std::vector<T> & data) {
    GGML_ASSERT(data.size()*sizeof(T) == ggml_nbytes(t));
    ggml_backend_tensor_set(t, data.data(), 0, ggml_nbytes(t));
}
static void set_borrow_tensor(ggml_tensor * t, void *) {
    std::mt19937 gen(std::hash<std::string>{}(t->name));
    std::normal_distribution<float> dist(0.0f, 0.1f);
    std::vector<float> data(ggml_nelements(t));
    // keep the router's top-k the same across backends
    const bool bias = strstr(t->name, "exp_probs_b") != nullptr;
    for (size_t i = 0; i < data.size(); ++i) {
        data[i] = bias ? 2.0f*i : dist(gen);
    }
    set_tensor(t, data);
}

static gguf_context_ptr borrow_model_meta() {
    gguf_context_ptr meta(gguf_init_empty());
    gguf_set_val_str(meta.get(), "general.architecture", "qwen3moe");
    gguf_set_val_str(meta.get(), "tokenizer.ggml.model", "none");
    gguf_set_val_u32(meta.get(), "qwen3moe.vocab_size", 128);
    gguf_set_val_u32(meta.get(), "qwen3moe.context_length", 256);
    gguf_set_val_u32(meta.get(), "qwen3moe.embedding_length", 128);
    gguf_set_val_u32(meta.get(), "qwen3moe.feed_forward_length", 192);
    gguf_set_val_u32(meta.get(), "qwen3moe.block_count", 4);
    gguf_set_val_u32(meta.get(), "qwen3moe.attention.head_count", 2);
    gguf_set_val_u32(meta.get(), "qwen3moe.attention.head_count_kv", 1);
    gguf_set_val_u32(meta.get(), "qwen3moe.attention.key_length", 64);
    gguf_set_val_u32(meta.get(), "qwen3moe.attention.value_length", 64);
    gguf_set_val_f32(meta.get(), "qwen3moe.attention.layer_norm_rms_epsilon", 1e-5f);
    gguf_set_val_f32(meta.get(), "qwen3moe.rope.freq_base", 10000.0f);
    gguf_set_val_u32(meta.get(), "qwen3moe.expert_count", 64);
    gguf_set_val_u32(meta.get(), "qwen3moe.expert_used_count", 4);
    gguf_set_val_u32(meta.get(), "qwen3moe.expert_feed_forward_length", 64);
    return meta;
}

int main(int argc, char ** argv) {
    const float share = argc > 1 ? atof(argv[1]) : 0.5f;
    ggml_backend_load_all();
    llama_backend_init();
    ggml_backend_dev_t dev = nullptr;
    for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
        if (ggml_backend_dev_type(ggml_backend_dev_get(i)) != GGML_BACKEND_DEVICE_TYPE_CPU) { dev = ggml_backend_dev_get(i); break; }
    }
    if (!dev) { printf("no device\n"); return 1; }
    printf("device: %s\n", ggml_backend_dev_description(dev));
    gguf_context_ptr meta = borrow_model_meta();
    ggml_backend_dev_t cpu[] = { nullptr };
    llama_model_params mp = llama_model_default_params();
    mp.devices = cpu;
    llama_model_ptr model_cpu(llama_model_init_from_user(meta.get(), set_borrow_tensor, nullptr, mp));
    ggml_backend_dev_t devs[] = { dev, nullptr };
    const llama_model_tensor_buft_override overrides[] = { llm_ffn_exps_cpu_override(), { nullptr, nullptr } };
    mp.devices = devs;
    mp.tensor_buft_overrides = overrides;
    llama_model_ptr model(llama_model_init_from_user(meta.get(), set_borrow_tensor, nullptr, mp));
    llama_context_params cp = llama_context_default_params();
    cp.n_threads = 4; cp.n_threads_batch = 4; cp.n_ctx = 256; cp.n_ubatch = 8; cp.n_batch = 64;
    llama_context_ptr ctx_cpu(llama_init_from_model(model_cpu.get(), cp));
    cp.moe_cache_size = 2*1024*1024;
    cp.moe_cache_cpu_share = share;
    llama_context_ptr ctx(llama_init_from_model(model.get(), cp));
    if (!ctx || !ctx_cpu) { printf("ctx failed\n"); return 1; }
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
    const uint32_t chunks[] = { 8, 1, 1, 1, 3, 1, 1, 8, 1, 1, 2, 1, 1, 1, 5, 1, 1, 1, 1, 1, 4, 1, 1, 1, 1, 1, 1, 1, 7, 1, 1, 1 };
    int pos = 0; double worst = 0;
    for (uint32_t n : chunks) {
        for (llama_context * cur : { ctx_cpu.get(), ctx.get() }) {
            common_batch batch(cur);
            for (uint32_t i = 0; i < n; ++i) { const int idx = pos + i; batch.add((idx*7) % n_vocab, idx, 0, true); }
            if (llama_process(cur, LLAMA_PROCESS_TYPE_DECODE, batch.get())) { printf("decode failed at %d\n", pos); return 1; }
        }
        double error = 0, norm = 0;
        for (uint32_t i = 0; i < n; ++i) {
            const float * out = llama_get_logits_ith(ctx.get(), i);
            const float * r = llama_get_logits_ith(ctx_cpu.get(), i);
            for (int j = 0; j < n_vocab; ++j) { error += (out[j]-r[j])*(out[j]-r[j]); norm += r[j]*r[j]; }
        }
        worst = std::max(worst, error/norm);
        pos += n;
    }
    printf("tokens %d, worst NMSE vs CPU %.3g -> %s\n", pos, worst, worst <= 1e-4 ? "OK" : "FAIL");
    ctx.reset(); ctx_cpu.reset();
    return worst <= 1e-4 ? 0 : 1;
}

#pragma once

#include "llama.h"

#include "ggml-cpp.h"

#include <string>
#include <unordered_map>
#include <vector>

// TODO: pimpl

//
// llama_adapter_cvec
//

struct llama_adapter_cvec {
    ggml_tensor * tensor_for(int il) const;

    ggml_tensor * apply_to(ggml_context * ctx, ggml_tensor * cur, int  il) const;

    bool apply(
            const llama_model & model,
            const float * data,
            size_t len,
            int32_t n_embd,
            int32_t il_start,
            int32_t il_end);

private:
    bool init(const llama_model & model);

    int32_t layer_start = -1;
    int32_t layer_end   = -1;

    std::vector<ggml_context_ptr> ctxs;
    std::vector<ggml_backend_buffer_ptr> bufs;

    std::vector<ggml_tensor *> tensors; // per layer
};

using llama_adapter_cvec_ptr = std::shared_ptr<llama_adapter_cvec>;

//
// llama_adapter_lora
//

struct llama_adapter_lora_weight {
    ggml_tensor * a = nullptr; // [in_dim, r_r]  (V^T in row-major)
    ggml_tensor * b = nullptr; // [r_l, out_dim] (U in row-major)
    ggml_tensor * c = nullptr; // optional static shared-basis core [r_r, r_l] (C in row-major)
    std::vector<float> c_host; // host FP32 copy of static core c (if present)

    // get actual scale based on rank and alpha
    float get_scale(float alpha, float adapter_scale) const {
        const float rank  = (float) b->ne[0];
        const float scale = alpha ? adapter_scale * alpha / rank : adapter_scale;
        return scale;
    }

    int64_t r_r() const { return a ? a->ne[1] : 0; }
    int64_t r_l() const { return b ? b->ne[0] : 0; }

    llama_adapter_lora_weight() = default;
    llama_adapter_lora_weight(ggml_tensor * a, ggml_tensor * b, ggml_tensor * c = nullptr) : a(a), b(b), c(c) {}
};

struct llama_adapter_shared_basis_core {
    // base model tensor name (e.g. "blk.0.attn_q.weight") -> row-major FP32 [r_l, r_r] (GGML [r_r, r_l])
    std::unordered_map<std::string, std::vector<float>> cores;
    std::unordered_map<std::string, std::pair<int64_t, int64_t>> shapes; // {r_l, r_r}
};

struct llama_adapter_lora {
    llama_model * model = nullptr;

    // map tensor name to lora_a_b (and optional lora_c)
    std::unordered_map<std::string, llama_adapter_lora_weight> ab_map;

    std::vector<ggml_context_ptr> ctxs;
    std::vector<ggml_backend_buffer_ptr> bufs;

    float alpha = 0.0f;
    bool  is_shared_basis = false;

    // full untruncated shared-basis content SHA-256 (if present in GGUF metadata)
    std::string shared_basis_content_sha256;

    // gguf metadata
    std::unordered_map<std::string, std::string> gguf_kv;

    // activated lora (aLoRA)
    std::vector<llama_token> alora_invocation_tokens;

    explicit llama_adapter_lora(llama_model * model) : model(model) {}
    ~llama_adapter_lora() = default;

    llama_adapter_lora_weight * get_weight(ggml_tensor * w);
    const llama_adapter_lora_weight * get_weight(const std::string & name) const;

    uint32_t get_n_nodes() const {
        return ab_map.size() * (is_shared_basis ? 12u : 6u); // a, b, (c), scale, add, mul_mats
    }
};

using llama_adapter_loras = std::unordered_map<llama_adapter_lora *, float>;
using llama_adapter_loras_ptr = std::unique_ptr<llama_adapter_loras>;

// Adapters applied with per-sequence scales: each token of a batch uses the scales of its sequence, so sequences
// with different adapter mixtures can be decoded in one batch. The adapter list is part of the graph topology;
// the scales are graph inputs and can change between batches without rebuilding the graph.
// Shared-basis adapters additionally carry per-sequence summed core matrices C_seq [r_l, r_r] per target tensor.
struct llama_adapter_loras_seq {
    std::vector<llama_adapter_lora *> adapters;
    std::unordered_map<llama_seq_id, std::vector<float>> scales; // [seq_id] -> one scale per adapter

    // [adapter_ptr][seq_id][tensor_name] -> summed FP32 core [r_l * r_r] (GGML [r_r, r_l])
    std::unordered_map<
        llama_adapter_lora *,
        std::unordered_map<llama_seq_id, std::unordered_map<std::string, std::vector<float>>>> seq_cores;

    // scale of adapter i for seq_id; sequences without scales use 0 (base model)
    float get(llama_seq_id seq_id, size_t i) const {
        const auto it = scales.find(seq_id);
        return it == scales.end() ? 0.0f : it->second[i];
    }

    // pointer to summed FP32 core [r_l * r_r] for (adapter, seq_id, tensor_name), or nullptr if none
    const float * get_seq_core(llama_adapter_lora * adapter, llama_seq_id seq_id, const std::string & name) const {
        const auto ait = seq_cores.find(adapter);
        if (ait == seq_cores.end()) {
            return nullptr;
        }
        const auto sit = ait->second.find(seq_id);
        if (sit == ait->second.end()) {
            return nullptr;
        }
        const auto tit = sit->second.find(name);
        if (tit == sit->second.end()) {
            return nullptr;
        }
        return tit->second.data();
    }
};

using llama_adapter_loras_seq_ptr = std::unique_ptr<llama_adapter_loras_seq>;

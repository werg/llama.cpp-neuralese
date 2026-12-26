#pragma once

#include "llama.h"
#include "ggml.h"

#include <atomic>
#include <cstdint>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

struct llama_model;

// Per-sequence mutable state for Position-Memory (lives on llama_context)
struct llama_position_memory_seq_entry {
    bool        enabled            = true;
    std::string scope;             // empty / "*" / "all" = server default / all loaded scopes; comma-separated for multi-scope
    int64_t     hits               = 0;
    int64_t     tokens             = 0;
    int64_t     memory_token_reads = 0;
    // FWEM UncertaintyGatedMemoryTokenReader session caps
    int32_t     consecutive_reads  = 0;
    int32_t     total_reads        = 0;
};

struct llama_position_memory_seq_state {
    mutable std::mutex mtx;
    std::unordered_map<llama_seq_id, llama_position_memory_seq_entry> seqs;

    bool is_enabled(llama_seq_id seq_id) const {
        std::lock_guard<std::mutex> lock(mtx);
        auto it = seqs.find(seq_id);
        return it == seqs.end() ? true : it->second.enabled;
    }

    void set_enabled(llama_seq_id seq_id, bool enabled) {
        std::lock_guard<std::mutex> lock(mtx);
        seqs[seq_id].enabled = enabled;
    }

    std::string get_scope(llama_seq_id seq_id) const {
        std::lock_guard<std::mutex> lock(mtx);
        auto it = seqs.find(seq_id);
        return it == seqs.end() ? std::string() : it->second.scope;
    }

    void set_scope(llama_seq_id seq_id, const std::string & scope) {
        std::lock_guard<std::mutex> lock(mtx);
        seqs[seq_id].scope = scope;
    }

    void reset_seq(llama_seq_id seq_id) {
        std::lock_guard<std::mutex> lock(mtx);
        auto & e = seqs[seq_id];
        e.hits               = 0;
        e.tokens             = 0;
        e.memory_token_reads = 0;
        e.consecutive_reads  = 0;
        e.total_reads        = 0;
    }

    void add_lookup_stats(llama_seq_id seq_id, int64_t hits, int64_t tokens) {
        std::lock_guard<std::mutex> lock(mtx);
        auto & e = seqs[seq_id];
        e.hits   += hits;
        e.tokens += tokens;
    }

    llama_position_memory_seq_stats get_stats(llama_seq_id seq_id) const {
        std::lock_guard<std::mutex> lock(mtx);
        llama_position_memory_seq_stats out { 0, 0, 0 };
        auto it = seqs.find(seq_id);
        if (it != seqs.end()) {
            out.hits               = it->second.hits;
            out.tokens             = it->second.tokens;
            out.memory_token_reads = it->second.memory_token_reads;
        }
        return out;
    }
};

struct llama_pm_layer_reader {
    bool is_residual = false; // true: residual [hidden_dim, value_dim]; false: kv [2*kv_heads*head_dim, value_dim]
    bool is_kv       = false;
    int32_t gate_dim = 0;
    int32_t out_dim  = 0;

    std::vector<float> proj_w;        // [out_dim, value_dim]
    std::vector<float> gate_w;        // [gate_dim, hidden_dim]
    std::vector<float> memory_gate_w; // [gate_dim, value_dim]
};

struct llama_pm_match_verifier {
    bool        enabled          = false;
    bool        trained          = false;
    bool        is_hybrid        = true;
    float       coarse_threshold = 0.35f;
    int32_t     proj_dim         = 16;
    int32_t     in_dim           = 0;
    int32_t     hid_dim          = 0;

    std::vector<float> h_proj_w; // [proj_dim, hidden_dim]
    std::vector<float> k_proj_w; // [proj_dim, key_dim]
    std::vector<float> head0_w;  // [hid_dim, in_dim]
    std::vector<float> head0_b;  // [hid_dim]
    std::vector<float> head3_w;  // [1, hid_dim]
    float              head3_b   = 0.0f;
};

struct llama_pm_ffn_hyperlora_layer {
    std::vector<float> rank_mod_up_a;   // [rank, ctx_dim]
    std::vector<float> rank_mod_up_b;   // [rank, ctx_dim]
    std::vector<float> rank_mod_down_a; // [rank, ctx_dim]
    std::vector<float> rank_mod_down_b; // [rank, ctx_dim]

    std::vector<float> up_a_w;   // [hidden_dim, ctx_dim]
    std::vector<float> up_b_w;   // [ff_dim, ctx_dim]
    std::vector<float> down_a_w; // [ff_dim, ctx_dim]
    std::vector<float> down_b_w; // [hidden_dim, ctx_dim]

    float gate_up   = 0.0f;
    float gate_down = 0.0f;
};

struct llama_pm_ffn_hyperlora {
    bool    active      = false;
    int32_t rank        = 0;
    int32_t context_dim = 0;
    int32_t hidden_dim  = 0;
    int32_t ff_dim      = 0;
    int32_t value_dim   = 0;

    std::vector<float> value_proj_w; // [context_dim, value_dim]
    std::unordered_map<int32_t, llama_pm_ffn_hyperlora_layer> layers;

    std::atomic<float> last_norm { 0.0f };

    bool has_layer(int32_t il) const {
        return active && layers.find(il) != layers.end();
    }

    float gate_scale() const;
};

struct llama_pm_memory_token_reader {
    bool    active                  = false;
    int32_t hidden_dim              = 0;
    int32_t key_dim                 = 0;
    int32_t value_dim               = 0;
    int32_t memory_mlp_dim          = 0;
    float   tau                     = 0.0f;
    int32_t max_consecutive_reads   = 16;
    int32_t max_total_reads         = 64;
    int32_t memory_trigger_token_id = -1; // < 0 if unset
    float   target_embed_rms        = -1.0f; // < 0 if unset (fallback to model embedding_rms or 1.0)
    float   eps                     = 1e-6f;

    std::vector<float> gate_w;        // [1, hidden_dim]
    float              gate_b = 0.0f;
    std::vector<float> query_proj_w;  // [key_dim, hidden_dim]
    std::vector<float> query_proj_b;  // [key_dim]
    std::vector<float> value_in_w;    // [hidden_dim, value_dim]
    std::vector<float> mem_mlp_in_w;  // [memory_mlp_dim, hidden_dim]
    std::vector<float> mem_mlp_out_w; // [hidden_dim, memory_mlp_dim]
};

struct llama_position_memory {
    // Metadata & config
    std::string directory;
    std::string checkpoint_path;
    std::string scope;
    std::string decoder_identity;
    std::string cache_identity;

    int32_t query_layer      = 0;
    int32_t top_k            = 4;
    float   threshold        = 0.2f;
    bool    sliding          = false;
    bool    pre_address_norm = false;
    float   embed_rms_target = -1.0f; // < 0 if unset
    float   embedding_rms    = -1.0f; // computed from model.tok_embd

    int32_t hidden_dim = 0;
    int32_t ff_dim     = 0;
    int32_t kv_heads   = 0;
    int32_t head_dim   = 0;
    int32_t key_dim    = 0;
    int32_t value_dim  = 0;
    int64_t kb_records = 0;
    bool    has_usefulness = false;

    std::atomic<bool> enabled { true };

    // Resident KB bank (pre-normalized keys)
    std::vector<float> bank_keys;       // [kb_records, key_dim]
    std::vector<float> bank_values;     // [kb_records, value_dim]
    std::vector<float> bank_usefulness; // [kb_records]

    // Multi-scope bank metadata (empty bank_scope_ids for legacy single-scope GGUFs)
    std::vector<std::string>                 scope_table;    // scope_id -> scope name
    std::unordered_map<std::string, int32_t> scope_to_id;
    std::vector<int32_t>                     bank_scope_ids; // [kb_records]

    // Resolve a scope filter string ("" / "*" / "all" = unfiltered -> returns false; otherwise fills allowed[scope_id] and returns true).
    bool resolve_scope_mask(const std::string & req_scope, std::vector<uint8_t> & allowed) const;

    // Reader weights
    std::vector<float> query_hidden_mean; // [hidden_dim] (empty if unused)
    std::vector<float> address_w;         // [key_dim, hidden_dim]
    std::vector<float> address_b;         // [key_dim]
    std::unordered_map<int32_t, llama_pm_layer_reader> layer_readers;

    llama_pm_match_verifier      verifier;
    llama_pm_ffn_hyperlora       ffn_hyperlora;
    llama_pm_memory_token_reader mtr;

    // Live atomic counters
    std::atomic<int64_t> total_hits               { 0 };
    std::atomic<int64_t> total_tokens             { 0 };
    std::atomic<int64_t> total_queries            { 0 };
    std::atomic<int64_t> total_memory_token_reads { 0 };

    // Runtime helpers
    bool has_layer_reader(int32_t il) const {
        return layer_readers.find(il) != layer_readers.end();
    }
    bool is_layer_residual(int32_t il) const {
        auto it = layer_readers.find(il);
        return it != layer_readers.end() && it->second.is_residual;
    }
    bool is_layer_kv(int32_t il) const {
        auto it = layer_readers.find(il);
        return it != layer_readers.end() && it->second.is_kv;
    }

    // Core FP32 math methods (used by GGML custom ops and directly testable)
    void lookup_single(
            const float * q_norm,
            const float * hidden,
            float       * out_value,
            bool        * out_hit,
            const std::vector<uint8_t> * allowed_scopes = nullptr) const;

    void retrieve_tokens(
            const float * hidden,       // [n_tokens, hidden_dim]
            const int32_t * meta,       // [n_tokens, 4]: {seq_id, enabled, token_id, is_decode}
            int64_t n_tokens,
            int ith,
            int nth,
            llama_position_memory_seq_state * seq_state,
            float * out_retrieved) const; // [n_tokens, value_dim]

    void encode_ffn_context(
            const float * retrieved,    // [n_tokens, value_dim]
            int64_t n_tokens,
            int ith,
            int nth,
            float * out_z) const;       // [n_tokens, ctx_dim]

    void apply_layer_residual(
            int32_t il,
            const float * hidden,       // [n_tokens, hidden_dim]
            const float * retrieved,    // [n_tokens, value_dim]
            const int32_t * meta,       // [n_tokens, 4]
            int64_t n_tokens,
            int ith,
            int nth,
            float * out_hidden) const;  // [n_tokens, hidden_dim]

    void apply_layer_kv(
            int32_t il,
            const float * hidden,       // [n_tokens, hidden_dim]
            const float * retrieved,    // [n_tokens, value_dim]
            const int32_t * meta,       // [n_tokens, 4]
            int64_t n_tokens,
            int ith,
            int nth,
            float * out_kv_edit) const; // [n_tokens, 2 * kv_heads * head_dim]

    void apply_ffn_delta(
            int32_t il,
            bool is_up,
            const float * x,            // [n_tokens, d_in]
            const float * z_ctx,        // [n_tokens, ctx_dim]
            const int32_t * meta,       // [n_tokens, 4]
            int64_t n_tokens,
            int ith,
            int nth,
            float * out_delta) const;   // [n_tokens, d_out]

    void apply_memory_token_reads(
            const float * hidden,       // [n_tokens, hidden_dim]
            const int32_t * meta,       // [n_tokens, 4]: {seq_id, enabled, token_id, is_decode}
            int64_t n_tokens,
            int ith,
            int nth,
            llama_position_memory_seq_state * seq_state,
            float * out_hidden) const;  // [n_tokens, hidden_dim]

    void fill_info(llama_position_memory_info * out) const;
};

// Userdata payloads for ggml_custom_4d (owned by llm_graph_result / graph lifetime)
struct llama_pm_op_ctx {
    llama_position_memory           * pm        = nullptr;
    llama_position_memory_seq_state * seq_state = nullptr;
    int32_t                           il        = -1;
    bool                              is_up     = true;
};

// GGML custom op callbacks
void llama_pm_custom_retrieve(struct ggml_tensor * dst, int ith, int nth, void * userdata);
void llama_pm_custom_encode_z(struct ggml_tensor * dst, int ith, int nth, void * userdata);
void llama_pm_custom_layer_residual(struct ggml_tensor * dst, int ith, int nth, void * userdata);
void llama_pm_custom_layer_kv(struct ggml_tensor * dst, int ith, int nth, void * userdata);
void llama_pm_custom_ffn_delta(struct ggml_tensor * dst, int ith, int nth, void * userdata);
void llama_pm_custom_mtr(struct ggml_tensor * dst, int ith, int nth, void * userdata);

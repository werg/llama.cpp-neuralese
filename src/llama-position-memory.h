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

//
// Shared Graded Lattice Memory v4.6 (zero-dependency pure C++17, WASM-safe)
//

enum llama_pm_lattice_dtype : int32_t {
    LLAMA_PM_LATTICE_F32 = 0,
    LLAMA_PM_LATTICE_I8  = 1,
    LLAMA_PM_LATTICE_I4  = 2,
};

struct llama_pm_lattice_level_data {
    int32_t                depth       = 0;
    int32_t                value_dim   = 0;
    int32_t                packed_dim  = 0;
    int64_t                table_size  = 0;
    llama_pm_lattice_dtype dtype       = LLAMA_PM_LATTICE_F32;

    // Sparse sorted active rows (tiny RAM/WASM even for d=9..11!)
    std::vector<int64_t> indices;     // [U] strictly sorted
    std::vector<float>   masses;      // [U]
    std::vector<float>   val_f32;     // [U * value_dim] when dtype == F32
    std::vector<uint8_t> val_bytes;   // [U * packed_dim] when dtype == I8 (cast int8_t) or I4 (packed nibbles)
    std::vector<float>   val_scales;  // [U] when dtype == I8 or I4

    // Fast O(1) lookup table when table_size <= 262144 (maps slot_idx -> sparse row index, or -1 if blank)
    std::vector<int32_t> direct_pos;

    void build_index();
    bool lookup_row(int64_t slot_idx, float & out_mass, float * out_val_sum) const;
};

struct llama_pm_lattice_bank {
    std::vector<llama_pm_lattice_level_data> levels; // [L]
};

struct llama_pm_lattice_resblock {
    std::vector<float> norm_w; // [H]
    std::vector<float> norm_b; // [H]
    std::vector<float> up_w;   // [H, H]
    std::vector<float> up_b;   // [H]
    std::vector<float> down_w; // [H, H]
    std::vector<float> down_b; // [H]
};

struct llama_pm_lattice {
    bool    active               = false;
    int32_t key_dim              = 0;
    int32_t value_dim            = 0;
    int32_t simplex_dim          = 16;
    int32_t num_paths            = 8;
    int32_t num_levels           = 0;
    int32_t router_hidden_dim    = 0;
    int32_t router_num_layers    = 1;
    int32_t scratchpad_dim       = 0;
    int32_t ffn_h_s              = 0;
    int32_t ffn_h_v              = 0;
    int32_t num_node_facets      = 0;
    int32_t facet_rank           = 0;
    int32_t num_queries          = 1;
    int32_t step_top_k           = 2;
    float   alpha                = 0.05f;
    float   router_temp          = 0.5f;
    float   nav_logit_bound      = 3.0f;
    float   early_exit_threshold = 0.0f;
    float   min_hit_confidence   = 1e-4f;

    std::vector<int32_t> dyadic_depths;    // [L]
    std::vector<int32_t> level_value_dims; // [L]
    std::vector<float>   step_deltas;      // [L]
    std::vector<float>   depths_f;         // [L]
    std::vector<float>   level_scales;     // [L] = 1 + 0.5 * tanh(level_logits)

    // Pascal's triangle binomial table binom[n * binom_stride + k]
    int32_t              binom_stride = 0;
    std::vector<int64_t> binom;

    // Optional MultiQueryLatticeProjector (Q > 1)
    std::vector<float> mq_proj_w; // [Q * key_dim, key_dim]

    // SharedSimplexRouter (closed-loop residual curved-walk router)
    std::vector<float> router_norm_w;     // [key_dim]
    std::vector<float> router_norm_b;     // [key_dim]
    std::vector<float> router_fc1_w;      // [H, key_dim]
    std::vector<float> router_fc1_b;      // [H]
    std::vector<llama_pm_lattice_resblock> router_res_blocks;
    std::vector<float> router_out_norm_w; // [H]
    std::vector<float> router_out_norm_b; // [H]
    std::vector<float> router_fc2_w;      // [P * L * k, H]
    std::vector<float> router_fc2_b;      // [P * L * k]
    std::vector<float> pos_to_step_w;     // [L * k, k]
    std::vector<float> nav_to_step_w;     // [L * k, Ds]
    std::vector<float> nav_level_logits;  // [L]

    // LatticeValueWalker v4.6
    std::vector<std::vector<float>> level_read_projs_w; // [L], empty if d_l == value_dim, else [value_dim, d_l]
    std::vector<float> level_emb;            // [L, Ds]
    std::vector<float> q_proj_w;             // [Ds, H]
    std::vector<float> film_proj_w;          // [Dv, Ds]
    std::vector<float> facet_router_w;       // [F, Ds]
    std::vector<float> facet_down_w;         // [F * r, Dv]
    std::vector<float> facet_up_w;           // [Dv, F * r]
    std::vector<float> val_to_scratch_w;     // [Ds, Dv]
    std::vector<float> s_gate_up_w;          // [2 * ffn_h_s, 3 * Ds]
    std::vector<float> s_down_w;             // [Ds, ffn_h_s]
    std::vector<float> scratch_level_logits; // [L]
    std::vector<float> path_q_w;             // [Ds, Ds]
    std::vector<float> path_k_w;             // [Ds, Ds]
    std::vector<float> path_v_w;             // [Ds, Ds]
    std::vector<float> path_out_w;           // [Ds, Ds]
    std::vector<float> val_to_target_w;      // [Dv, Dv]
    std::vector<float> target_to_ctx_w;      // [Ds, Dv]
    std::vector<float> t_gate_up_w;          // [2 * ffn_h_v, 4 * Ds]
    std::vector<float> t_down_w;             // [Dv, ffn_h_v]
    std::vector<float> target_level_logits;  // [L]
    std::vector<float> depth_gate_proj_w;    // [1, Ds]
    std::vector<float> erase_proj_w;         // [Dv, Ds]
    std::vector<float> halt_proj_w;          // [1, Ds]

    // Fast-path flags for zero-init untrained branches (computed once on load -> bit-exact speedup!)
    bool has_nonzero_film       = false;
    bool has_nonzero_facets     = false;
    bool has_nonzero_depth_gate = false;
    bool has_nonzero_t_down     = false;
    bool has_nonzero_erase      = false;
    bool has_nonzero_halt       = false;
    bool has_nonzero_nav        = false;

    // Main bank + optional per-scope banks (matching LatticePositionKB._scope_banks)
    llama_pm_lattice_bank main_bank;
    std::unordered_map<std::string, llama_pm_lattice_bank> scope_banks;

    void finalize();
    int32_t rich_slot_count() const {
        return std::max(1, num_queries) * std::max(1, num_levels + num_paths);
    }

    void read_bank_single_query(
            const llama_pm_lattice_bank & bank,
            const float * key,
            float * out_value,        // [value_dim]
            float * out_slots,        // optional [(L + P) * value_dim]
            float * out_scores,       // optional [L + P]
            float & out_confidence,
            float & out_occupancy,
            bool  & out_hit) const;

    void read_single(
            const float * key,
            const std::vector<std::string> * scopes, // nullptr = unfiltered (main_bank)
            float * out_value,                       // [value_dim]
            float * out_rich_slots,                  // optional [Q * (L + P) * value_dim]
            float * out_rich_scores,                 // optional [Q * (L + P)]
            bool  * out_hit) const;
};

//
// PositionMemoryKVEditor (Channel 2: rich multi-slot additive KV edits + direct GQA KB KV prefix)
//

struct llama_pm_kv_editor_layer {
    std::vector<float> kv_proj_w;        // [2 * kv_heads * head_dim, context_dim]
    std::vector<float> slot_attn_logits; // [max_slots]
    float              kv_gate_k = 0.0f;
    float              kv_gate_v = 0.0f;

    bool               has_prefix = false;
    std::vector<float> prefix_kv_proj_w;        // [2 * kv_heads * head_dim, context_dim]
    std::vector<float> prefix_slot_attn_logits; // [num_kv_prefix_tokens * max_slots]
    float              prefix_gate_k = 0.0f;
    float              prefix_gate_v = 0.0f;
};

struct llama_pm_kv_editor {
    bool    active               = false;
    int32_t hidden_dim           = 0;
    int32_t value_dim            = 0;
    int32_t num_kv_heads         = 0;
    int32_t head_dim             = 0;
    int32_t num_kv_prefix_tokens = 0;
    int32_t context_dim          = 0;
    int32_t max_slots            = 128;
    float   max_gate_scale       = 0.25f;
    float   score_scale          = 1.0f;

    std::vector<float> q_proj_w;       // [context_dim, hidden_dim]
    std::vector<float> k_proj_w;       // [context_dim, value_dim]
    std::vector<float> v_proj_w;       // [context_dim, value_dim]
    std::vector<float> prefix_queries; // [num_kv_prefix_tokens * context_dim]

    std::unordered_map<int32_t, llama_pm_kv_editor_layer> layers;

    std::atomic<float> last_delta_norm  { 0.0f };
    std::atomic<float> last_prefix_norm { 0.0f };

    bool has_layer(int32_t il) const {
        return active && layers.find(il) != layers.end();
    }
    bool has_prefix_layer(int32_t il) const {
        if (!active || num_kv_prefix_tokens <= 0) return false;
        auto it = layers.find(il);
        return it != layers.end() && it->second.has_prefix;
    }
    float gate_scale() const;
};

//
// PositionMemoryControlProjector (Channel 4: full-lattice multi-layer steering/control vectors)
//

struct llama_pm_control_projector_layer {
    std::vector<float> layer_proj_w;     // [hidden_dim, context_dim]
    std::vector<float> slot_attn_logits; // [max_slots]
    float              control_gate = 0.0f;
};

struct llama_pm_control_projector {
    bool    active         = false;
    int32_t hidden_dim     = 0;
    int32_t value_dim      = 0;
    int32_t context_dim    = 0;
    int32_t max_slots      = 128;
    float   max_gate_scale = 0.25f;
    float   score_scale    = 1.0f;

    std::vector<float> q_proj_w; // [context_dim, hidden_dim]
    std::vector<float> k_proj_w; // [context_dim, value_dim]
    std::vector<float> v_proj_w; // [context_dim, value_dim]

    std::unordered_map<int32_t, llama_pm_control_projector_layer> layers;

    std::atomic<float> last_norm { 0.0f };

    bool has_layer(int32_t il) const {
        return active && layers.find(il) != layers.end();
    }
    float gate_scale() const;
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
    llama_pm_lattice             lattice;
    llama_pm_kv_editor           kv_editor;
    llama_pm_control_projector   control_projector;

    // Live atomic counters
    std::atomic<int64_t> total_hits               { 0 };
    std::atomic<int64_t> total_tokens             { 0 };
    std::atomic<int64_t> total_queries            { 0 };
    std::atomic<int64_t> total_memory_token_reads { 0 };

    // Runtime helpers
    bool needs_rich_pack() const {
        return kv_editor.active || control_projector.active;
    }
    int32_t rich_slot_count() const {
        return lattice.active ? lattice.rich_slot_count() : 1;
    }
    int32_t retrieve_pack_stride() const {
        if (!needs_rich_pack()) {
            return value_dim;
        }
        const int32_t k = rich_slot_count();
        return value_dim * (1 + k) + k;
    }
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
            const std::vector<uint8_t> * allowed_scopes = nullptr,
            const std::vector<std::string> * req_scope_names = nullptr,
            float       * out_rich_slots = nullptr,
            float       * out_rich_scores = nullptr) const;

    void retrieve_tokens(
            const float * hidden,       // [n_tokens, hidden_dim]
            const int32_t * meta,       // [n_tokens, 4]: {seq_id, enabled, token_id, is_decode}
            int64_t n_tokens,
            int ith,
            int nth,
            llama_position_memory_seq_state * seq_state,
            float * out_retrieved) const; // [n_tokens, retrieve_pack_stride()]

    void encode_ffn_context(
            const float * retrieved,    // [n_tokens, retrieve_pack_stride()]
            int64_t n_tokens,
            int ith,
            int nth,
            float * out_z) const;       // [n_tokens, ctx_dim]

    void apply_layer_control(
            int32_t il,
            const float * hidden,       // [n_tokens, hidden_dim]
            const float * retrieved,    // [n_tokens, retrieve_pack_stride()]
            const float * query_hidden, // [n_tokens, hidden_dim]
            const int32_t * meta,       // [n_tokens, 4]
            int64_t n_tokens,
            int ith,
            int nth,
            float * out_hidden) const;  // [n_tokens, hidden_dim]

    void apply_layer_residual(
            int32_t il,
            const float * hidden,       // [n_tokens, hidden_dim]
            const float * retrieved,    // [n_tokens, retrieve_pack_stride()]
            const int32_t * meta,       // [n_tokens, 4]
            int64_t n_tokens,
            int ith,
            int nth,
            float * out_hidden) const;  // [n_tokens, hidden_dim]

    void apply_layer_kv(
            int32_t il,
            const float * hidden,       // [n_tokens, hidden_dim]
            const float * retrieved,    // [n_tokens, retrieve_pack_stride()]
            const float * query_hidden, // [n_tokens, hidden_dim] (nullable)
            const int32_t * meta,       // [n_tokens, 4]
            int64_t n_tokens,
            int ith,
            int nth,
            float * out_kv_edit) const; // [n_tokens, 2 * kv_heads * head_dim]

    void apply_kv_prefix(
            int32_t il,
            float scale,
            const float * attn_out,     // [n_tokens, n_head_q * head_dim]
            const float * q_rot,        // [n_tokens, n_head_q * head_dim]
            int32_t n_head_q,
            const float * retrieved,    // [n_tokens, retrieve_pack_stride()]
            const float * query_hidden, // [n_tokens, hidden_dim]
            const int32_t * meta,       // [n_tokens, 4]
            int64_t n_tokens,
            int ith,
            int nth,
            float * out_attn) const;    // [n_tokens, n_head_q * head_dim]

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
    float                             scale     = 0.0f;
};

// GGML custom op callbacks
void llama_pm_custom_retrieve(struct ggml_tensor * dst, int ith, int nth, void * userdata);
void llama_pm_custom_encode_z(struct ggml_tensor * dst, int ith, int nth, void * userdata);
void llama_pm_custom_layer_control(struct ggml_tensor * dst, int ith, int nth, void * userdata);
void llama_pm_custom_layer_residual(struct ggml_tensor * dst, int ith, int nth, void * userdata);
void llama_pm_custom_layer_kv(struct ggml_tensor * dst, int ith, int nth, void * userdata);
void llama_pm_custom_kv_prefix(struct ggml_tensor * dst, int ith, int nth, void * userdata);
void llama_pm_custom_ffn_delta(struct ggml_tensor * dst, int ith, int nth, void * userdata);
void llama_pm_custom_mtr(struct ggml_tensor * dst, int ith, int nth, void * userdata);

#include "llama-position-memory.h"

#include "llama-impl.h"
#include "llama-mmap.h"
#include "llama-model.h"
#include "ggml-cpp.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace {

constexpr float kPyTorchF32Eps = 1.1920929e-7f;

inline float sigmoid_f32(float x) {
    if (x >= 0.0f) {
        const float z = std::exp(-x);
        return 1.0f / (1.0f + z);
    }
    const float z = std::exp(x);
    return z / (1.0f + z);
}

inline float silu_f32(float x) {
    return x * sigmoid_f32(x);
}

inline void rms_norm_vec(const float * src, float * dst, int32_t n, float eps) {
    double sq = 0.0;
    for (int32_t i = 0; i < n; ++i) {
        sq += (double) src[i] * (double) src[i];
    }
    const float inv = (float) (1.0 / std::sqrt(sq / (double) n + (double) eps));
    for (int32_t i = 0; i < n; ++i) {
        dst[i] = src[i] * inv;
    }
}

inline void layer_norm_vec(const float * src, float * dst, int32_t n, float eps = 1e-5f) {
    double sum = 0.0;
    for (int32_t i = 0; i < n; ++i) {
        sum += (double) src[i];
    }
    const double mean = sum / (double) n;
    double var = 0.0;
    for (int32_t i = 0; i < n; ++i) {
        const double d = (double) src[i] - mean;
        var += d * d;
    }
    const float inv = (float) (1.0 / std::sqrt(var / (double) n + (double) eps));
    for (int32_t i = 0; i < n; ++i) {
        dst[i] = (float) (((double) src[i] - mean) * (double) inv);
    }
}

inline void l2_normalize_vec(const float * src, float * dst, int32_t n, float eps = 1e-6f) {
    double sq = 0.0;
    for (int32_t i = 0; i < n; ++i) {
        sq += (double) src[i] * (double) src[i];
    }
    const float denom = std::max((float) std::sqrt(sq), eps);
    const float inv   = 1.0f / denom;
    for (int32_t i = 0; i < n; ++i) {
        dst[i] = src[i] * inv;
    }
}

inline void soft_rms_bound_vec(const float * src, float * dst, int32_t n) {
    double sq = 0.0;
    for (int32_t i = 0; i < n; ++i) {
        sq += (double) src[i] * (double) src[i];
    }
    const float inv = (float) (1.0 / std::sqrt(sq / (double) n + 1.0));
    for (int32_t i = 0; i < n; ++i) {
        dst[i] = src[i] * inv;
    }
}

inline void project_rms_ball_vec(float * v, int32_t n, float max_rms = 1.0f) {
    double sq = 0.0;
    for (int32_t i = 0; i < n; ++i) {
        sq += (double) v[i] * (double) v[i];
    }
    const float rms = (float) std::sqrt(sq / (double) n + 1e-12);
    const float sc  = std::min(max_rms / rms, 1.0f);
    if (sc < 1.0f) {
        for (int32_t i = 0; i < n; ++i) {
            v[i] *= sc;
        }
    }
}

inline void match_embedding_rms_vec(float * v, int32_t n, float target_rms, float eps = 1e-8f) {
    double sq = 0.0;
    for (int32_t i = 0; i < n; ++i) {
        sq += (double) v[i] * (double) v[i];
    }
    const float inv = (float) (1.0 / std::sqrt(sq / (double) n + (double) eps));
    const float sc  = inv * target_rms;
    for (int32_t i = 0; i < n; ++i) {
        v[i] *= sc;
    }
}

inline float dot_f32(const float * a, const float * b, int32_t n) {
    double acc = 0.0;
    for (int32_t i = 0; i < n; ++i) {
        acc += (double) a[i] * (double) b[i];
    }
    return (float) acc;
}

// y[out_dim] = W[out_dim, in_dim] @ x[in_dim] + (bias ? bias[out_dim] : 0)
inline void linear_f32(const float * w, const float * b, const float * x, float * y, int32_t out_dim, int32_t in_dim) {
    for (int32_t o = 0; o < out_dim; ++o) {
        const float * row = w + (size_t) o * (size_t) in_dim;
        double acc = b ? (double) b[o] : 0.0;
        for (int32_t i = 0; i < in_dim; ++i) {
            acc += (double) row[i] * (double) x[i];
        }
        y[o] = (float) acc;
    }
}

// y[col_dim] = W^T @ x where W is [row_dim, col_dim] (PyTorch F.linear(x, W.t()))
inline void linear_t_f32(const float * w, const float * x, float * y, int32_t row_dim, int32_t col_dim) {
    std::fill(y, y + col_dim, 0.0f);
    for (int32_t r = 0; r < row_dim; ++r) {
        const float xr = x[r];
        if (xr == 0.0f) {
            continue;
        }
        const float * row = w + (size_t) r * (size_t) col_dim;
        for (int32_t c = 0; c < col_dim; ++c) {
            y[c] += xr * row[c];
        }
    }
}

// Compute mean per-token RMS norm of model.tok_embd (handles F32/F16/BF16/quantized tensors via ggml_type_traits)
float compute_model_embedding_rms(const llama_model * model) {
    if (!model || !model->tok_embd) {
        return -1.0f;
    }
    const ggml_tensor * embd = model->tok_embd;
    const int64_t n_embd  = embd->ne[0];
    const int64_t n_vocab = embd->ne[1];
    if (n_embd <= 0 || n_vocab <= 0) {
        return -1.0f;
    }
    const size_t row_bytes = ggml_row_size(embd->type, n_embd);
    const auto * traits    = ggml_get_type_traits(embd->type);
    if (embd->type != GGML_TYPE_F32 && (!traits || !traits->to_float)) {
        return -1.0f;
    }

    std::vector<uint8_t> raw_row(row_bytes);
    std::vector<float>   f32_row((size_t) n_embd);

    double rms_sum = 0.0;
    for (int64_t v = 0; v < n_vocab; ++v) {
        ggml_backend_tensor_get(embd, raw_row.data(), (size_t) v * row_bytes, row_bytes);
        const float * ptr = nullptr;
        if (embd->type == GGML_TYPE_F32) {
            ptr = reinterpret_cast<const float *>(raw_row.data());
        } else {
            traits->to_float(raw_row.data(), f32_row.data(), n_embd);
            ptr = f32_row.data();
        }
        double sq = 0.0;
        for (int64_t d = 0; d < n_embd; ++d) {
            sq += (double) ptr[d] * (double) ptr[d];
        }
        rms_sum += std::sqrt(sq / (double) n_embd + 1e-8);
    }
    return (float) (rms_sum / (double) n_vocab);
}

bool read_gguf_tensor_f32(
        const gguf_context * ctx_gguf,
        llama_file & file,
        const ggml_tensor * t,
        std::vector<float> & dst) {
    const int tid = gguf_find_tensor(ctx_gguf, t->name);
    if (tid < 0) {
        return false;
    }
    const size_t offs  = gguf_get_data_offset(ctx_gguf) + gguf_get_tensor_offset(ctx_gguf, tid);
    const size_t nbytes = ggml_nbytes(t);
    const int64_t nelem = ggml_nelements(t);
    if (offs + nbytes > file.size()) {
        throw std::runtime_error(format("Position-Memory tensor '%s' exceeds file bounds", t->name));
    }
    std::vector<uint8_t> raw(nbytes);
    file.seek(offs, SEEK_SET);
    file.read_raw(raw.data(), nbytes);

    dst.resize((size_t) nelem);
    if (t->type == GGML_TYPE_F32) {
        std::memcpy(dst.data(), raw.data(), nbytes);
        return true;
    }
    const auto * traits = ggml_get_type_traits(t->type);
    if (!traits || !traits->to_float) {
        throw std::runtime_error(format("Position-Memory tensor '%s' has unsupported type %s", t->name, ggml_type_name(t->type)));
    }
    traits->to_float(raw.data(), dst.data(), nelem);
    return true;
}

bool read_gguf_tensor_i32(
        const gguf_context * ctx_gguf,
        llama_file & file,
        const ggml_tensor * t,
        std::vector<int32_t> & dst) {
    const int tid = gguf_find_tensor(ctx_gguf, t->name);
    if (tid < 0) {
        return false;
    }
    const size_t offs   = gguf_get_data_offset(ctx_gguf) + gguf_get_tensor_offset(ctx_gguf, tid);
    const size_t nbytes = ggml_nbytes(t);
    const int64_t nelem = ggml_nelements(t);
    if (offs + nbytes > file.size()) {
        throw std::runtime_error(format("Position-Memory tensor '%s' exceeds file bounds", t->name));
    }
    std::vector<uint8_t> raw(nbytes);
    file.seek(offs, SEEK_SET);
    file.read_raw(raw.data(), nbytes);

    dst.resize((size_t) nelem);
    if (t->type == GGML_TYPE_I32) {
        std::memcpy(dst.data(), raw.data(), nbytes);
        return true;
    }
    if (t->type == GGML_TYPE_F32) {
        const float * fptr = reinterpret_cast<const float *>(raw.data());
        for (int64_t i = 0; i < nelem; ++i) {
            dst[(size_t) i] = (int32_t) std::llround((double) fptr[i]);
        }
        return true;
    }
    throw std::runtime_error(format("Position-Memory i32 tensor '%s' has unsupported type %s", t->name, ggml_type_name(t->type)));
}

bool read_gguf_tensor_u8(
        const gguf_context * ctx_gguf,
        llama_file & file,
        const ggml_tensor * t,
        std::vector<uint8_t> & dst) {
    const int tid = gguf_find_tensor(ctx_gguf, t->name);
    if (tid < 0) {
        return false;
    }
    const size_t offs   = gguf_get_data_offset(ctx_gguf) + gguf_get_tensor_offset(ctx_gguf, tid);
    const size_t nbytes = ggml_nbytes(t);
    if (offs + nbytes > file.size()) {
        throw std::runtime_error(format("Position-Memory u8 tensor '%s' exceeds file bounds", t->name));
    }
    dst.resize(nbytes);
    file.seek(offs, SEEK_SET);
    file.read_raw(dst.data(), nbytes);
    return true;
}

inline void layer_norm_affine_vec(
        const float * src,
        const float * w,
        const float * b,
        float * dst,
        int32_t n,
        float eps = 1e-5f) {
    double sum = 0.0;
    for (int32_t i = 0; i < n; ++i) {
        sum += (double) src[i];
    }
    const double mean = sum / (double) n;
    double var = 0.0;
    for (int32_t i = 0; i < n; ++i) {
        const double d = (double) src[i] - mean;
        var += d * d;
    }
    const double inv = 1.0 / std::sqrt(var / (double) n + (double) eps);
    for (int32_t i = 0; i < n; ++i) {
        double v = ((double) src[i] - mean) * inv;
        if (w) v *= (double) w[i];
        if (b) v += (double) b[i];
        dst[i] = (float) v;
    }
}

inline void rms_norm_zero_safe_vec(const float * src, float * dst, int32_t n, float eps = 1e-6f) {
    double sq = 0.0;
    for (int32_t i = 0; i < n; ++i) {
        sq += (double) src[i] * (double) src[i];
    }
    const float inv = (float) (1.0 / std::sqrt(sq / (double) n + (double) eps));
    for (int32_t i = 0; i < n; ++i) {
        dst[i] = src[i] * inv;
    }
}

inline bool vec_has_nonzero(const std::vector<float> & v) {
    for (float x : v) {
        if (x != 0.0f) return true;
    }
    return false;
}

inline bool parse_scope_names(const std::string & req_scope, std::vector<std::string> & out_names) {
    out_names.clear();
    size_t pos = 0;
    while (pos <= req_scope.size()) {
        const size_t comma = req_scope.find(',', pos);
        const std::string raw = comma == std::string::npos ? req_scope.substr(pos) : req_scope.substr(pos, comma - pos);
        size_t b = 0;
        while (b < raw.size() && (raw[b] == ' ' || raw[b] == '\t' || raw[b] == '\r' || raw[b] == '\n')) ++b;
        size_t e = raw.size();
        while (e > b && (raw[e - 1] == ' ' || raw[e - 1] == '\t' || raw[e - 1] == '\r' || raw[e - 1] == '\n')) --e;
        if (e > b) {
            std::string tok = raw.substr(b, e - b);
            if (tok == "*" || tok == "all") {
                out_names.clear();
                return false;
            }
            if (std::find(out_names.begin(), out_names.end(), tok) == out_names.end()) {
                out_names.push_back(std::move(tok));
            }
        }
        if (comma == std::string::npos) break;
        pos = comma + 1;
    }
    return !out_names.empty();
}

// Exact match to PositionMemoryKVEditor / PositionMemoryControlProjector `_cross_attend_rich_slots` (single query)
inline void cross_attend_rich_slots_single(
        const float * q,          // [D]
        const float * k_s,        // [K, D]
        const float * v_s,        // [K, D]
        const float * scores,     // [K]
        const float * slot_prior, // [max_slots]
        int32_t       max_slots,
        float         score_scale,
        int32_t       k_slots,
        int32_t       ctx_dim,
        float       * out_ctx) {  // [D]
    std::fill(out_ctx, out_ctx + ctx_dim, 0.0f);
    bool any_active = false;
    float peak_conf = 0.0f;
    for (int32_t k = 0; k < k_slots; ++k) {
        if (scores[k] > 0.0f) {
            any_active = true;
            peak_conf = std::max(peak_conf, std::min(1.0f, scores[k]));
        }
    }
    if (!any_active) {
        return;
    }
    const float inv_sqrt_d = 1.0f / std::sqrt((float) ctx_dim);
    std::vector<float> logits((size_t) k_slots, -1e9f);
    float max_l = -1e30f;
    for (int32_t k = 0; k < k_slots; ++k) {
        if (scores[k] <= 0.0f) {
            logits[(size_t) k] = -1e9f;
            continue;
        }
        const float pr = (k < max_slots && slot_prior) ? slot_prior[(size_t) k] : 0.0f;
        const float lg = dot_f32(q, k_s + (size_t) k * (size_t) ctx_dim, ctx_dim) * inv_sqrt_d + pr + score_scale * scores[k];
        logits[(size_t) k] = lg;
        max_l = std::max(max_l, lg);
    }
    std::vector<float> w((size_t) k_slots, 0.0f);
    double w_exp_sum = 0.0;
    for (int32_t k = 0; k < k_slots; ++k) {
        const float e = std::exp(logits[(size_t) k] - max_l);
        w[(size_t) k] = e;
        w_exp_sum += (double) e;
    }
    double weighted_sum = 0.0;
    for (int32_t k = 0; k < k_slots; ++k) {
        const float sm = (float) ((double) w[(size_t) k] / std::max(w_exp_sum, 1e-12));
        const float sc = std::max(0.0f, std::min(1.0f, scores[k]));
        w[(size_t) k] = sm * sc;
        weighted_sum += (double) w[(size_t) k];
    }
    const float denom = (float) std::max(weighted_sum, 1e-6);
    for (int32_t k = 0; k < k_slots; ++k) {
        const float ew = (w[(size_t) k] / denom) * peak_conf;
        if (ew == 0.0f) continue;
        const float * vk = v_s + (size_t) k * (size_t) ctx_dim;
        for (int32_t d = 0; d < ctx_dim; ++d) {
            out_ctx[d] += ew * vk[d];
        }
    }
}

inline std::string trim_scope_token(const std::string & s) {
    size_t b = 0;
    while (b < s.size() && (s[b] == ' ' || s[b] == '\t' || s[b] == '\r' || s[b] == '\n')) {
        ++b;
    }
    size_t e = s.size();
    while (e > b && (s[e - 1] == ' ' || s[e - 1] == '\t' || s[e - 1] == '\r' || s[e - 1] == '\n')) {
        --e;
    }
    return s.substr(b, e - b);
}

bool load_external_kb_bin(
        const std::string & path,
        llama_position_memory & pm) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        return false;
    }
    char magic[4] = {};
    in.read(magic, 4);
    if (!in || std::memcmp(magic, "NLKB", 4) != 0) {
        throw std::runtime_error("kb.bin: invalid magic (expected 'NLKB')");
    }
    uint32_t version = 0, n_rec = 0, kd = 0, vd = 0, flags = 0;
    in.read(reinterpret_cast<char *>(&version), 4);
    in.read(reinterpret_cast<char *>(&n_rec),   4);
    in.read(reinterpret_cast<char *>(&kd),      4);
    in.read(reinterpret_cast<char *>(&vd),      4);
    in.read(reinterpret_cast<char *>(&flags),   4);
    if (!in || version != 1) {
        throw std::runtime_error("kb.bin: unsupported version");
    }
    if ((int32_t) kd != pm.key_dim || (int32_t) vd != pm.value_dim) {
        throw std::runtime_error("kb.bin: key_dim/value_dim mismatch with PositionReader");
    }
    pm.kb_records = (int64_t) n_rec;
    pm.bank_keys.resize((size_t) n_rec * (size_t) kd);
    pm.bank_values.resize((size_t) n_rec * (size_t) vd);
    if (n_rec > 0) {
        in.read(reinterpret_cast<char *>(pm.bank_keys.data()),   (std::streamsize) (pm.bank_keys.size()   * sizeof(float)));
        in.read(reinterpret_cast<char *>(pm.bank_values.data()), (std::streamsize) (pm.bank_values.size() * sizeof(float)));
    }
    pm.has_usefulness = (flags & 1u) != 0;
    if (pm.has_usefulness) {
        pm.bank_usefulness.resize((size_t) n_rec);
        if (n_rec > 0) {
            in.read(reinterpret_cast<char *>(pm.bank_usefulness.data()), (std::streamsize) (pm.bank_usefulness.size() * sizeof(float)));
        }
    } else {
        pm.bank_usefulness.assign((size_t) n_rec, 1.0f);
    }
    if (!in) {
        throw std::runtime_error("kb.bin: truncated file");
    }
    // Ensure bank keys are unit normalized
    for (int64_t r = 0; r < pm.kb_records; ++r) {
        float * krow = pm.bank_keys.data() + (size_t) r * (size_t) pm.key_dim;
        l2_normalize_vec(krow, krow, pm.key_dim, 1e-12f);
    }
    return true;
}

void copy_cstr(char * dst, size_t dst_size, const std::string & src) {
    if (dst_size == 0) return;
    const size_t n = std::min(dst_size - 1, src.size());
    std::memcpy(dst, src.data(), n);
    dst[n] = '\0';
}

} // namespace

float llama_pm_ffn_hyperlora::gate_scale() const {
    if (!active || layers.empty()) {
        return 0.0f;
    }
    double acc = 0.0;
    size_t cnt = 0;
    for (const auto & kv : layers) {
        acc += std::abs(0.25 * std::tanh((double) kv.second.gate_up));
        acc += std::abs(0.25 * std::tanh((double) kv.second.gate_down));
        cnt += 2;
    }
    return cnt > 0 ? (float) (acc / (double) cnt) : 0.0f;
}

float llama_pm_kv_editor::gate_scale() const {
    if (!active || layers.empty()) {
        return 0.0f;
    }
    double acc = 0.0;
    size_t cnt = 0;
    for (const auto & kv : layers) {
        acc += std::abs((double) max_gate_scale * std::tanh((double) kv.second.kv_gate_k));
        acc += std::abs((double) max_gate_scale * std::tanh((double) kv.second.kv_gate_v));
        cnt += 2;
        if (kv.second.has_prefix) {
            acc += std::abs((double) max_gate_scale * std::tanh((double) kv.second.prefix_gate_k));
            acc += std::abs((double) max_gate_scale * std::tanh((double) kv.second.prefix_gate_v));
            cnt += 2;
        }
    }
    return cnt > 0 ? (float) (acc / (double) cnt) : 0.0f;
}

float llama_pm_control_projector::gate_scale() const {
    if (!active || layers.empty()) {
        return 0.0f;
    }
    double acc = 0.0;
    size_t cnt = 0;
    for (const auto & kv : layers) {
        acc += std::abs((double) max_gate_scale * std::tanh((double) kv.second.control_gate));
        cnt += 1;
    }
    return cnt > 0 ? (float) (acc / (double) cnt) : 0.0f;
}

//
// Shared Graded Lattice Memory v4.6 core C++17 implementation
//

void llama_pm_lattice_level_data::build_index() {
    direct_pos.clear();
    if (table_size > 0 && table_size <= 262144) {
        direct_pos.assign((size_t) table_size, -1);
        for (size_t i = 0; i < indices.size(); ++i) {
            const int64_t idx = indices[i];
            if (idx >= 0 && idx < table_size) {
                direct_pos[(size_t) idx] = (int32_t) i;
            }
        }
    }
}

bool llama_pm_lattice_level_data::lookup_row(int64_t slot_idx, float & out_mass, float * out_val_sum) const {
    int64_t pos = -1;
    if (!direct_pos.empty()) {
        if (slot_idx < 0 || slot_idx >= (int64_t) direct_pos.size()) {
            out_mass = 0.0f;
            return false;
        }
        pos = (int64_t) direct_pos[(size_t) slot_idx];
    } else {
        auto it = std::lower_bound(indices.begin(), indices.end(), slot_idx);
        if (it != indices.end() && *it == slot_idx) {
            pos = (int64_t) (it - indices.begin());
        }
    }
    if (pos < 0 || pos >= (int64_t) masses.size()) {
        out_mass = 0.0f;
        return false;
    }
    out_mass = masses[(size_t) pos];
    if (out_mass <= 0.0f) {
        return false;
    }
    if (dtype == LLAMA_PM_LATTICE_F32) {
        const float * src = val_f32.data() + (size_t) pos * (size_t) value_dim;
        std::memcpy(out_val_sum, src, (size_t) value_dim * sizeof(float));
    } else if (dtype == LLAMA_PM_LATTICE_I8) {
        const float sc = val_scales[(size_t) pos];
        const uint8_t * src = val_bytes.data() + (size_t) pos * (size_t) packed_dim;
        for (int32_t d = 0; d < value_dim; ++d) {
            out_val_sum[d] = (float) static_cast<int8_t>(src[d]) * sc;
        }
    } else {
        // Packed int4: lo nibble = even 2*i, hi nibble = odd 2*i + 1, value = (nibble - 7) * scale
        const float sc = val_scales[(size_t) pos];
        const uint8_t * src = val_bytes.data() + (size_t) pos * (size_t) packed_dim;
        for (int32_t d = 0; d < value_dim; ++d) {
            const uint8_t b = src[d >> 1];
            const int32_t q = (d & 1) ? ((b >> 4) & 0x0F) : (b & 0x0F);
            out_val_sum[d] = (float) (q - 7) * sc;
        }
    }
    return true;
}

void llama_pm_lattice::finalize() {
    num_levels = (int32_t) dyadic_depths.size();
    step_deltas.resize((size_t) num_levels);
    depths_f.resize((size_t) num_levels);
    for (int32_t i = 0; i < num_levels; ++i) {
        depths_f[(size_t) i] = (float) dyadic_depths[(size_t) i];
        step_deltas[(size_t) i] = (i == 0)
                ? (float) dyadic_depths[0]
                : (float) (dyadic_depths[(size_t) i] - dyadic_depths[(size_t) i - 1]);
    }
    if (level_value_dims.size() != (size_t) num_levels) {
        level_value_dims.assign((size_t) num_levels, value_dim);
    }
    // Build Pascal's triangle binomial table matching build_binomial_table
    const int32_t max_d = num_levels > 0 ? dyadic_depths.back() : 8;
    const int32_t max_n = std::max(max_d + simplex_dim + 4, 128);
    const int32_t max_k = std::max(simplex_dim + 4, 36);
    binom_stride = max_k + 1;
    binom.assign((size_t) (max_n + 1) * (size_t) binom_stride, 0);
    for (int32_t n = 0; n <= max_n; ++n) {
        binom[(size_t) n * (size_t) binom_stride + 0] = 1;
        const int32_t lim = std::min(n, max_k);
        for (int32_t k = 1; k <= lim; ++k) {
            binom[(size_t) n * (size_t) binom_stride + (size_t) k] =
                    binom[(size_t) (n - 1) * (size_t) binom_stride + (size_t) (k - 1)] +
                    binom[(size_t) (n - 1) * (size_t) binom_stride + (size_t) k];
        }
    }
    has_nonzero_film       = vec_has_nonzero(film_proj_w);
    has_nonzero_facets     = (num_node_facets > 1 && facet_rank > 0) && vec_has_nonzero(facet_up_w);
    has_nonzero_depth_gate = vec_has_nonzero(depth_gate_proj_w);
    has_nonzero_t_down     = vec_has_nonzero(t_down_w);
    has_nonzero_erase      = vec_has_nonzero(erase_proj_w);
    has_nonzero_halt       = vec_has_nonzero(halt_proj_w);
    has_nonzero_nav        = !nav_to_step_w.empty() && nav_logit_bound > 0.0f && vec_has_nonzero(nav_to_step_w);

    for (auto & lv : main_bank.levels) {
        lv.build_index();
    }
    for (auto & kv : scope_banks) {
        for (auto & lv : kv.second.levels) {
            lv.build_index();
        }
    }
}

void llama_pm_lattice::read_bank_single_query(
        const llama_pm_lattice_bank & bank,
        const float * key,
        float * out_value,
        float * out_slots,
        float * out_scores,
        float & out_confidence,
        float & out_occupancy,
        bool  & out_hit) const {
    const int32_t P  = num_paths;
    const int32_t L  = num_levels;
    const int32_t K  = simplex_dim;
    const int32_t H  = router_hidden_dim;
    const int32_t Ds = scratchpad_dim;
    const int32_t Dv = value_dim;

    // 1. Encode key context through SharedSimplexRouter backbone
    std::vector<float> x_norm((size_t) key_dim);
    std::vector<float> x_ln((size_t) key_dim);
    l2_normalize_vec(key, x_norm.data(), key_dim, 1e-6f);
    layer_norm_affine_vec(x_norm.data(), router_norm_w.data(), router_norm_b.data(), x_ln.data(), key_dim, 1e-5f);

    std::vector<float> h((size_t) H);
    linear_f32(router_fc1_w.data(), router_fc1_b.data(), x_ln.data(), h.data(), H, key_dim);
    for (int32_t i = 0; i < H; ++i) {
        h[(size_t) i] = silu_f32(h[(size_t) i]);
    }
    std::vector<float> h_tmp((size_t) H), h_up((size_t) H), h_dn((size_t) H);
    for (const auto & blk : router_res_blocks) {
        layer_norm_affine_vec(h.data(), blk.norm_w.data(), blk.norm_b.data(), h_tmp.data(), H, 1e-5f);
        linear_f32(blk.up_w.data(), blk.up_b.data(), h_tmp.data(), h_up.data(), H, H);
        for (int32_t i = 0; i < H; ++i) {
            h_up[(size_t) i] = silu_f32(h_up[(size_t) i]);
        }
        linear_f32(blk.down_w.data(), blk.down_b.data(), h_up.data(), h_dn.data(), H, H);
        for (int32_t i = 0; i < H; ++i) {
            h[(size_t) i] += h_dn[(size_t) i];
        }
    }
    layer_norm_affine_vec(h.data(), router_out_norm_w.data(), router_out_norm_b.data(), h_tmp.data(), H, 1e-5f);
    h.swap(h_tmp);

    std::vector<float> base_logits((size_t) P * (size_t) L * (size_t) K);
    linear_f32(router_fc2_w.data(), router_fc2_b.data(), h.data(), base_logits.data(), P * L * K, H);

    std::vector<float> q_ctx((size_t) Ds);
    linear_f32(q_proj_w.data(), nullptr, h.data(), q_ctx.data(), Ds, H);

    // 2. Closed-loop state-carrying neural walk across L consecutive levels
    std::vector<float> u_curr((size_t) P * (size_t) K, 0.0f);
    std::vector<float> scratchpad((size_t) P * (size_t) Ds, 0.0f);
    std::vector<float> target_state((size_t) P * (size_t) Dv, 0.0f);
    std::vector<float> rem_budget((size_t) P, 1.0f);
    std::vector<float> total_val((size_t) Dv, 0.0f);
    std::vector<float> path_occ_acc((size_t) P, 0.0f);
    std::vector<float> lvl_vals((size_t) L * (size_t) Dv, 0.0f);
    std::vector<float> lvl_confs((size_t) L, 0.0f);
    float occ_acc  = 0.0f;
    float cons_acc = 0.0f;
    int32_t levels_executed = 0;

    // Reusable per-level scratch buffers
    std::vector<float> logits_l((size_t) K), p_l((size_t) K), p_prev((size_t) K), s_l((size_t) K);
    std::vector<float> pos_delta((size_t) K), nav_delta((size_t) K), s_norm((size_t) Ds);
    std::vector<int64_t> slot_idx((size_t) K);
    std::vector<float> bary_w((size_t) K);
    std::vector<int32_t> y_floor((size_t) std::max(1, K - 1));
    std::vector<float>   y_frac((size_t) std::max(1, K - 1));
    std::vector<int32_t> ord_y((size_t) std::max(1, K - 1));
    std::vector<int64_t> inc_vals((size_t) std::max(1, K - 1));

    int32_t max_dl = Dv;
    for (int32_t d_l : level_value_dims) max_dl = std::max(max_dl, d_l);
    std::vector<float> row_val_sum((size_t) max_dl);
    std::vector<float> pv_raw((size_t) P * (size_t) max_dl);
    std::vector<float> pv_f((size_t) P * (size_t) Dv);
    std::vector<float> pv_cond((size_t) P * (size_t) Dv);
    std::vector<float> path_occ((size_t) P);
    std::vector<float> read_s((size_t) P * (size_t) Ds);
    std::vector<float> q_gated((size_t) P * (size_t) Ds);
    std::vector<float> s_curr((size_t) P * (size_t) Ds);
    std::vector<float> step_delta((size_t) P * (size_t) Dv);

    std::vector<float> q_exp((size_t) Ds), film_in((size_t) Ds), film_raw((size_t) Dv);
    std::vector<float> f_logits((size_t) std::max(1, num_node_facets));
    std::vector<float> f_hidden((size_t) std::max(1, num_node_facets * std::max(1, facet_rank)));
    std::vector<float> f_up_out((size_t) Dv);
    std::vector<float> s_in((size_t) (3 * Ds)), s_gu((size_t) (2 * std::max(1, ffn_h_s))), s_act((size_t) std::max(1, ffn_h_s)), ds((size_t) Ds);
    std::vector<float> s_m((size_t) P * (size_t) Ds), q_p((size_t) P * (size_t) Ds), k_p((size_t) P * (size_t) Ds), v_p((size_t) P * (size_t) Ds);
    std::vector<float> mixed((size_t) Ds), path_out_v((size_t) Ds);
    std::vector<float> t_ctx((size_t) Ds), t_in((size_t) (4 * Ds)), t_gu((size_t) (2 * std::max(1, ffn_h_v))), t_act((size_t) std::max(1, ffn_h_v));
    std::vector<float> dy((size_t) Dv), content_v((size_t) Dv), erase_raw((size_t) Dv), t_norm((size_t) Dv);

    const float eff_temp = std::max(router_temp, 1e-3f);
    const float inv_sqrt_ds = 1.0f / std::sqrt((float) Ds);
    const float default_erase = 1.0f / (1.0f + std::exp(3.0f));
    const float default_halt  = 1.0f / (1.0f + std::exp(4.0f));

    for (int32_t lvl = 0; lvl < L; ++lvl) {
        const int32_t d_depth = dyadic_depths[(size_t) lvl];
        const int32_t d_l     = level_value_dims[(size_t) lvl];
        const float   scale_l = level_scales[(size_t) lvl];
        const llama_pm_lattice_level_data & lv_tbl = bank.levels[(size_t) lvl];

        // 2a. Advance each path p by one curved step, Kuhn-rank, and gather active vertices
        for (int32_t p = 0; p < P; ++p) {
            const float * bl = base_logits.data() + ((size_t) p * (size_t) L + (size_t) lvl) * (size_t) K;
            std::memcpy(logits_l.data(), bl, (size_t) K * sizeof(float));
            if (lvl > 0) {
                if (!pos_to_step_w.empty()) {
                    const float inv_d_prev = 1.0f / depths_f[(size_t) (lvl - 1)];
                    const float * u_p = u_curr.data() + (size_t) p * (size_t) K;
                    for (int32_t c = 0; c < K; ++c) p_prev[(size_t) c] = u_p[(size_t) c] * inv_d_prev;
                    const float * w_pos = pos_to_step_w.data() + (size_t) lvl * (size_t) K * (size_t) K;
                    linear_f32(w_pos, nullptr, p_prev.data(), pos_delta.data(), K, K);
                    for (int32_t c = 0; c < K; ++c) logits_l[(size_t) c] += pos_delta[(size_t) c];
                }
                if (has_nonzero_nav) {
                    const float * sc_p = scratchpad.data() + (size_t) p * (size_t) Ds;
                    rms_norm_zero_safe_vec(sc_p, s_norm.data(), Ds, 1e-6f);
                    const float * w_nav = nav_to_step_w.data() + (size_t) lvl * (size_t) K * (size_t) Ds;
                    linear_f32(w_nav, nullptr, s_norm.data(), nav_delta.data(), K, Ds);
                    const float nav_g = !nav_level_logits.empty() ? sigmoid_f32(nav_level_logits[(size_t) lvl]) : 1.0f;
                    const float bound = nav_g * nav_logit_bound;
                    for (int32_t c = 0; c < K; ++c) logits_l[(size_t) c] += bound * std::tanh(nav_delta[(size_t) c]);
                }
            }
            // Sparse top-k softmax
            std::fill(s_l.begin(), s_l.end(), 0.0f);
            if (step_top_k < K) {
                std::vector<int32_t> top_ids((size_t) K);
                std::iota(top_ids.begin(), top_ids.end(), 0);
                std::partial_sort(top_ids.begin(), top_ids.begin() + step_top_k, top_ids.end(),
                        [&](int32_t a, int32_t b) { return logits_l[(size_t) a] > logits_l[(size_t) b]; });
                float max_v = logits_l[(size_t) top_ids[0]] / eff_temp;
                double esum = 0.0;
                for (int32_t j = 0; j < step_top_k; ++j) {
                    const float v = std::exp(logits_l[(size_t) top_ids[(size_t) j]] / eff_temp - max_v);
                    s_l[(size_t) top_ids[(size_t) j]] = v;
                    esum += (double) v;
                }
                for (int32_t j = 0; j < step_top_k; ++j) {
                    s_l[(size_t) top_ids[(size_t) j]] = (float) ((double) s_l[(size_t) top_ids[(size_t) j]] / std::max(esum, 1e-12));
                }
            } else {
                float max_v = -1e30f;
                for (int32_t c = 0; c < K; ++c) max_v = std::max(max_v, logits_l[(size_t) c] / eff_temp);
                double esum = 0.0;
                for (int32_t c = 0; c < K; ++c) {
                    s_l[(size_t) c] = std::exp(logits_l[(size_t) c] / eff_temp - max_v);
                    esum += (double) s_l[(size_t) c];
                }
                for (int32_t c = 0; c < K; ++c) {
                    s_l[(size_t) c] = (float) ((double) s_l[(size_t) c] / std::max(esum, 1e-12));
                }
            }
            float * u_p = u_curr.data() + (size_t) p * (size_t) K;
            const float delta_l = step_deltas[(size_t) lvl];
            const float inv_d_l = 1.0f / depths_f[(size_t) lvl];
            double p_sum = 0.0;
            for (int32_t c = 0; c < K; ++c) {
                u_p[(size_t) c] += s_l[(size_t) c] * delta_l;
                p_l[(size_t) c]  = u_p[(size_t) c] * inv_d_l;
                p_sum += (double) p_l[(size_t) c];
            }

            // Exact Kuhn barycentric triangulation + Pascal algebraic rank (bit-exact tie-break!)
            const int32_t m_dim = K - 1;
            const float p_scale = (float) d_depth / (float) std::max(p_sum, 1e-7);
            float csum = 0.0f;
            for (int32_t j = 0; j < m_dim; ++j) {
                csum += p_l[(size_t) j] * p_scale;
                const float yj = std::max(0.0f, std::min((float) d_depth, csum));
                const int32_t fl = (int32_t) std::floor(yj);
                y_floor[(size_t) j] = fl;
                y_frac[(size_t) j]  = std::max(0.0f, std::min(1.0f, yj - (float) fl));
                // Reversed index order matches torch.argsort(flip(y_frac), descending=True, stable=True)
                ord_y[(size_t) j] = (m_dim - 1) - j;
            }
            std::stable_sort(ord_y.begin(), ord_y.end(), [&](int32_t a, int32_t b) {
                return y_frac[(size_t) a] > y_frac[(size_t) b];
            });
            for (int32_t v = 0; v < K; ++v) {
                const float prev_g = (v == 0) ? 1.0f : y_frac[(size_t) ord_y[(size_t) (v - 1)]];
                const float next_g = (v == m_dim) ? 0.0f : y_frac[(size_t) ord_y[(size_t) v]];
                bary_w[(size_t) v] = std::max(0.0f, prev_g - next_g);
            }
            int64_t r0 = 0;
            for (int32_t j = 0; j < m_dim; ++j) {
                const int32_t b0 = y_floor[(size_t) j] + j;
                r0 += binom[(size_t) b0 * (size_t) binom_stride + (size_t) (j + 1)];
                inc_vals[(size_t) j] = (y_floor[(size_t) j] < d_depth)
                        ? binom[(size_t) b0 * (size_t) binom_stride + (size_t) j]
                        : 0;
            }
            slot_idx[0] = r0;
            for (int32_t v = 0; v < m_dim; ++v) {
                slot_idx[(size_t) (v + 1)] = slot_idx[(size_t) v] + inc_vals[(size_t) ord_y[(size_t) v]];
            }

            // Gather active vertices from sparse/direct level table
            float * pv_p = pv_raw.data() + (size_t) p * (size_t) d_l;
            std::fill(pv_p, pv_p + d_l, 0.0f);
            float po_p = 0.0f;
            for (int32_t v = 0; v < K; ++v) {
                const float bw = bary_w[(size_t) v];
                if (bw <= 0.0f) continue;
                float m_v = 0.0f;
                if (!lv_tbl.lookup_row(slot_idx[(size_t) v], m_v, row_val_sum.data())) continue;
                const float occ_v = m_v / (m_v + alpha);
                const float w_occ = bw * occ_v;
                po_p += w_occ;
                const float coeff = (w_occ / std::max(m_v, 1e-6f)) * scale_l;
                for (int32_t dd = 0; dd < d_l; ++dd) {
                    pv_p[dd] += coeff * row_val_sum[(size_t) dd];
                }
            }
            path_occ[(size_t) p] = po_p;
        }

        // Compute level occupancy & path consensus
        double po_sum = 0.0, root_sum = 0.0;
        for (int32_t p = 0; p < P; ++p) {
            const float po = path_occ[(size_t) p];
            po_sum += (double) po;
            root_sum += (po > 0.0f) ? std::sqrt((double) std::max(po, 1e-12f)) : 0.0;
        }
        const float lo = (float) (po_sum / (double) P);
        const float mean_root = (float) (root_sum / (double) P);
        const float lc = std::max(0.0f, std::min(1.0f, mean_root * mean_root));

        // 2b. Walker step_level: project_level_read + FiLM + 4-facet micro-experts + scratchpad SwiGLU
        const float * lvl_e = level_emb.data() + (size_t) lvl * (size_t) Ds;
        for (int32_t i = 0; i < Ds; ++i) q_exp[(size_t) i] = q_ctx[(size_t) i] + lvl_e[(size_t) i];
        const float w_s = sigmoid_f32(scratch_level_logits[(size_t) lvl]);

        for (int32_t p = 0; p < P; ++p) {
            const float * pv_raw_p = pv_raw.data() + (size_t) p * (size_t) d_l;
            float * pv_fp = pv_f.data() + (size_t) p * (size_t) Dv;
            if (!level_read_projs_w[(size_t) lvl].empty()) {
                linear_f32(level_read_projs_w[(size_t) lvl].data(), nullptr, pv_raw_p, pv_fp, Dv, d_l);
            } else {
                std::memcpy(pv_fp, pv_raw_p, (size_t) Dv * sizeof(float));
            }
            const float occ_p = std::max(0.0f, path_occ[(size_t) p]);
            const float * s_prev_p = scratchpad.data() + (size_t) p * (size_t) Ds;
            rms_norm_zero_safe_vec(s_prev_p, s_norm.data(), Ds, 1e-6f);
            for (int32_t i = 0; i < Ds; ++i) film_in[(size_t) i] = q_exp[(size_t) i] + s_norm[(size_t) i];

            float * pvc = pv_cond.data() + (size_t) p * (size_t) Dv;
            if (has_nonzero_film) {
                linear_f32(film_proj_w.data(), nullptr, film_in.data(), film_raw.data(), Dv, Ds);
                for (int32_t d = 0; d < Dv; ++d) {
                    pvc[d] = pv_fp[d] * (1.0f + 0.5f * std::tanh(film_raw[(size_t) d]));
                }
            } else {
                std::memcpy(pvc, pv_fp, (size_t) Dv * sizeof(float));
            }
            if (has_nonzero_facets) {
                linear_f32(facet_router_w.data(), nullptr, film_in.data(), f_logits.data(), num_node_facets, Ds);
                float max_fl = -1e30f;
                for (int32_t f = 0; f < num_node_facets; ++f) max_fl = std::max(max_fl, f_logits[(size_t) f]);
                double fsum = 0.0;
                for (int32_t f = 0; f < num_node_facets; ++f) {
                    f_logits[(size_t) f] = std::exp(f_logits[(size_t) f] - max_fl);
                    fsum += (double) f_logits[(size_t) f];
                }
                for (int32_t f = 0; f < num_node_facets; ++f) {
                    f_logits[(size_t) f] = (float) ((double) f_logits[(size_t) f] / std::max(fsum, 1e-12));
                }
                const int32_t fr_tot = num_node_facets * facet_rank;
                linear_f32(facet_down_w.data(), nullptr, pv_fp, f_hidden.data(), fr_tot, Dv);
                for (int32_t f = 0; f < num_node_facets; ++f) {
                    const float fw = f_logits[(size_t) f];
                    for (int32_t r = 0; r < facet_rank; ++r) {
                        f_hidden[(size_t) (f * facet_rank + r)] *= fw;
                    }
                }
                linear_f32(facet_up_w.data(), nullptr, f_hidden.data(), f_up_out.data(), Dv, fr_tot);
                for (int32_t d = 0; d < Dv; ++d) pvc[d] += f_up_out[(size_t) d];
            }

            float * rs_p = read_s.data() + (size_t) p * (size_t) Ds;
            float * qg_p = q_gated.data() + (size_t) p * (size_t) Ds;
            linear_f32(val_to_scratch_w.data(), nullptr, pvc, rs_p, Ds, Dv);
            for (int32_t i = 0; i < Ds; ++i) {
                qg_p[i] = q_exp[(size_t) i] * occ_p;
                s_in[(size_t) i]          = s_norm[(size_t) i];
                s_in[(size_t) (Ds + i)]   = rs_p[i];
                s_in[(size_t) (2*Ds + i)] = qg_p[i];
            }
            linear_f32(s_gate_up_w.data(), nullptr, s_in.data(), s_gu.data(), 2 * ffn_h_s, 3 * Ds);
            for (int32_t i = 0; i < ffn_h_s; ++i) {
                s_act[(size_t) i] = silu_f32(s_gu[(size_t) i]) * s_gu[(size_t) (ffn_h_s + i)];
            }
            linear_f32(s_down_w.data(), nullptr, s_act.data(), ds.data(), Ds, ffn_h_s);
            const float g_s = w_s * occ_p;
            float * sc_p = s_curr.data() + (size_t) p * (size_t) Ds;
            for (int32_t i = 0; i < Ds; ++i) {
                sc_p[i] = s_prev_p[i] + g_s * ds[(size_t) i];
            }
        }

        // 2c. Cross-path P x P occupancy-gated mixing
        if (P > 1) {
            for (int32_t p = 0; p < P; ++p) {
                rms_norm_zero_safe_vec(s_curr.data() + (size_t) p * (size_t) Ds, s_m.data() + (size_t) p * (size_t) Ds, Ds, 1e-6f);
                linear_f32(path_q_w.data(), nullptr, s_m.data() + (size_t) p * (size_t) Ds, q_p.data() + (size_t) p * (size_t) Ds, Ds, Ds);
                linear_f32(path_k_w.data(), nullptr, s_m.data() + (size_t) p * (size_t) Ds, k_p.data() + (size_t) p * (size_t) Ds, Ds, Ds);
                linear_f32(path_v_w.data(), nullptr, s_m.data() + (size_t) p * (size_t) Ds, v_p.data() + (size_t) p * (size_t) Ds, Ds, Ds);
            }
            std::vector<float> al((size_t) P), aw((size_t) P);
            for (int32_t p = 0; p < P; ++p) {
                const float * qp = q_p.data() + (size_t) p * (size_t) Ds;
                float max_a = -1e30f;
                for (int32_t j = 0; j < P; ++j) {
                    const float a = dot_f32(qp, k_p.data() + (size_t) j * (size_t) Ds, Ds) * inv_sqrt_ds;
                    al[(size_t) j] = a;
                    max_a = std::max(max_a, a);
                }
                double esum = 0.0;
                for (int32_t j = 0; j < P; ++j) {
                    aw[(size_t) j] = std::exp(al[(size_t) j] - max_a);
                    esum += (double) aw[(size_t) j];
                }
                double raw_sum = 0.0;
                for (int32_t j = 0; j < P; ++j) {
                    aw[(size_t) j] = (float) ((double) aw[(size_t) j] / std::max(esum, 1e-12)) * std::max(0.0f, path_occ[(size_t) j]);
                    raw_sum += (double) aw[(size_t) j];
                }
                const float inv_rs = 1.0f / (float) std::max(raw_sum, 1e-6);
                std::fill(mixed.begin(), mixed.end(), 0.0f);
                for (int32_t j = 0; j < P; ++j) {
                    const float wj = aw[(size_t) j] * inv_rs;
                    const float * vj = v_p.data() + (size_t) j * (size_t) Ds;
                    for (int32_t i = 0; i < Ds; ++i) mixed[(size_t) i] += wj * vj[i];
                }
                linear_f32(path_out_w.data(), nullptr, mixed.data(), path_out_v.data(), Ds, Ds);
                float * sc_p = s_curr.data() + (size_t) p * (size_t) Ds;
                for (int32_t i = 0; i < Ds; ++i) sc_p[i] += path_out_v[(size_t) i];
            }
        }
        scratchpad.swap(s_curr);

        // 2d. Target SwiGLU + erase gate + ACT rem_budget + occupancy-weighted pool_paths
        const float w_t = sigmoid_f32(target_level_logits[(size_t) lvl]);
        double occ_sum_p = 0.0;
        for (int32_t p = 0; p < P; ++p) occ_sum_p += (double) std::max(0.0f, path_occ[(size_t) p]);
        const float pool_denom = (float) std::max(occ_sum_p, (double) std::max(alpha, 1e-6f));

        float * lv_out = lvl_vals.data() + (size_t) lvl * (size_t) Dv;
        std::fill(lv_out, lv_out + Dv, 0.0f);
        double halted_sum = 0.0;

        for (int32_t p = 0; p < P; ++p) {
            const float occ_p = std::max(0.0f, path_occ[(size_t) p]);
            const float rem_p = rem_budget[(size_t) p];
            rms_norm_zero_safe_vec(scratchpad.data() + (size_t) p * (size_t) Ds, s_norm.data(), Ds, 1e-6f);
            const float dyn_g = has_nonzero_depth_gate
                    ? (2.0f * sigmoid_f32(dot_f32(depth_gate_proj_w.data(), s_norm.data(), Ds)))
                    : 1.0f;
            const float write_g = w_t * dyn_g * rem_p;

            const float * pvc = pv_cond.data() + (size_t) p * (size_t) Dv;
            linear_f32(val_to_target_w.data(), nullptr, pvc, content_v.data(), Dv, Dv);
            float * t_prev_p = target_state.data() + (size_t) p * (size_t) Dv;

            if (has_nonzero_t_down) {
                rms_norm_zero_safe_vec(t_prev_p, t_norm.data(), Dv, 1e-6f);
                linear_f32(target_to_ctx_w.data(), nullptr, t_norm.data(), t_ctx.data(), Ds, Dv);
                const float * rs_p = read_s.data() + (size_t) p * (size_t) Ds;
                const float * qg_p = q_gated.data() + (size_t) p * (size_t) Ds;
                for (int32_t i = 0; i < Ds; ++i) {
                    t_in[(size_t) i]          = t_ctx[(size_t) i];
                    t_in[(size_t) (Ds + i)]   = rs_p[i];
                    t_in[(size_t) (2*Ds + i)] = s_norm[(size_t) i];
                    t_in[(size_t) (3*Ds + i)] = qg_p[i];
                }
                linear_f32(t_gate_up_w.data(), nullptr, t_in.data(), t_gu.data(), 2 * ffn_h_v, 4 * Ds);
                for (int32_t i = 0; i < ffn_h_v; ++i) {
                    t_act[(size_t) i] = silu_f32(t_gu[(size_t) i]) * t_gu[(size_t) (ffn_h_v + i)];
                }
                linear_f32(t_down_w.data(), nullptr, t_act.data(), dy.data(), Dv, ffn_h_v);
                for (int32_t d = 0; d < Dv; ++d) content_v[(size_t) d] += occ_p * dy[(size_t) d];
            }

            const float pool_w = occ_p / pool_denom;
            if (has_nonzero_erase) {
                linear_f32(erase_proj_w.data(), nullptr, s_norm.data(), erase_raw.data(), Dv, Ds);
                for (int32_t d = 0; d < Dv; ++d) {
                    const float eg = occ_p * rem_p * sigmoid_f32(erase_raw[(size_t) d] - 3.0f);
                    const float sd = write_g * content_v[(size_t) d] - eg * t_prev_p[d];
                    t_prev_p[d] += sd;
                    lv_out[d]   += pool_w * sd;
                }
            } else {
                const float eg = occ_p * rem_p * default_erase;
                for (int32_t d = 0; d < Dv; ++d) {
                    const float sd = write_g * content_v[(size_t) d] - eg * t_prev_p[d];
                    t_prev_p[d] += sd;
                    lv_out[d]   += pool_w * sd;
                }
            }

            const float h_step = has_nonzero_halt
                    ? (occ_p * sigmoid_f32(dot_f32(halt_proj_w.data(), s_norm.data(), Ds) - 4.0f))
                    : (occ_p * default_halt);
            rem_budget[(size_t) p] = rem_p * (1.0f - h_step);
            halted_sum += (double) (1.0f - rem_budget[(size_t) p]);
            path_occ_acc[(size_t) p] += occ_p;
        }

        for (int32_t d = 0; d < Dv; ++d) total_val[(size_t) d] += lv_out[d];
        lvl_confs[(size_t) lvl] = lc;
        occ_acc  += lo;
        cons_acc += lc;
        levels_executed += 1;

        if (early_exit_threshold > 0.0f && (lvl + 1) < L && ((float) (halted_sum / (double) P) >= early_exit_threshold)) {
            break;
        }
    }

    const float denom_l = (float) std::max(levels_executed, 1);
    const float mean_occ = occ_acc / denom_l;
    const float conf     = std::max(0.0f, std::min(1.0f, cons_acc / denom_l));
    const bool  hit      = (mean_occ > 0.0f) && (conf >= min_hit_confidence);

    out_hit        = hit;
    out_confidence = hit ? conf : 0.0f;
    out_occupancy  = hit ? mean_occ : 0.0f;
    if (!hit) {
        std::fill(out_value, out_value + Dv, 0.0f);
        if (out_slots)  std::fill(out_slots,  out_slots  + (size_t) (L + P) * (size_t) Dv, 0.0f);
        if (out_scores) std::fill(out_scores, out_scores + (size_t) (L + P), 0.0f);
        return;
    }

    std::memcpy(out_value, total_val.data(), (size_t) Dv * sizeof(float));
    if (out_slots) {
        std::memcpy(out_slots, lvl_vals.data(), (size_t) L * (size_t) Dv * sizeof(float));
        std::memcpy(out_slots + (size_t) L * (size_t) Dv, target_state.data(), (size_t) P * (size_t) Dv * sizeof(float));
    }
    if (out_scores) {
        std::memcpy(out_scores, lvl_confs.data(), (size_t) L * sizeof(float));
        for (int32_t p = 0; p < P; ++p) {
            out_scores[(size_t) (L + p)] = std::max(0.0f, std::min(1.0f, path_occ_acc[(size_t) p] / denom_l));
        }
    }
}

void llama_pm_lattice::read_single(
        const float * key,
        const std::vector<std::string> * scopes,
        float * out_value,
        float * out_rich_slots,
        float * out_rich_scores,
        bool  * out_hit) const {
    const int32_t Q  = std::max(1, num_queries);
    const int32_t Kq = num_levels + num_paths;
    const int32_t Dv = value_dim;

    std::fill(out_value, out_value + Dv, 0.0f);
    if (out_rich_slots)  std::fill(out_rich_slots,  out_rich_slots  + (size_t) Q * (size_t) Kq * (size_t) Dv, 0.0f);
    if (out_rich_scores) std::fill(out_rich_scores, out_rich_scores + (size_t) Q * (size_t) Kq, 0.0f);
    if (out_hit) *out_hit = false;

    // Select banks matching LatticePositionKB._select_banks_for_scope
    std::vector<const llama_pm_lattice_bank *> banks;
    if (scopes == nullptr || scopes->empty() || scope_banks.empty()) {
        banks.push_back(&main_bank);
    } else {
        for (const auto & sc : *scopes) {
            auto it = scope_banks.find(sc);
            if (it != scope_banks.end()) {
                banks.push_back(&it->second);
            }
        }
    }
    if (banks.empty()) {
        return;
    }

    // Build Q facet query vectors (MultiQueryLatticeProjector if Q > 1, else single key)
    std::vector<float> q_vecs((size_t) Q * (size_t) key_dim);
    if (Q > 1 && !mq_proj_w.empty()) {
        linear_f32(mq_proj_w.data(), nullptr, key, q_vecs.data(), Q * key_dim, key_dim);
        for (int32_t q = 0; q < Q; ++q) {
            float * qp = q_vecs.data() + (size_t) q * (size_t) key_dim;
            l2_normalize_vec(qp, qp, key_dim, 1e-6f);
        }
    } else {
        std::memcpy(q_vecs.data(), key, (size_t) key_dim * sizeof(float));
    }

    std::vector<float> tmp_v((size_t) Dv);
    std::vector<float> tmp_s((size_t) Kq * (size_t) Dv);
    std::vector<float> tmp_c((size_t) Kq);
    bool any_hit = false;
    const float inv_q = 1.0f / (float) Q;

    for (int32_t q = 0; q < Q; ++q) {
        const float * qk = q_vecs.data() + (size_t) q * (size_t) key_dim;
        float * q_slots  = out_rich_slots  ? (out_rich_slots  + (size_t) q * (size_t) Kq * (size_t) Dv) : nullptr;
        float * q_scores = out_rich_scores ? (out_rich_scores + (size_t) q * (size_t) Kq) : nullptr;

        for (const auto * bank_ptr : banks) {
            float conf = 0.0f, occ = 0.0f;
            bool b_hit = false;
            read_bank_single_query(
                    *bank_ptr, qk, tmp_v.data(),
                    q_slots  ? tmp_s.data() : nullptr,
                    q_scores ? tmp_c.data() : nullptr,
                    conf, occ, b_hit);
            if (b_hit) any_hit = true;
            for (int32_t d = 0; d < Dv; ++d) {
                out_value[d] += inv_q * tmp_v[(size_t) d];
            }
            if (q_slots) {
                for (size_t i = 0; i < (size_t) Kq * (size_t) Dv; ++i) {
                    q_slots[i] += tmp_s[i];
                }
            }
            if (q_scores) {
                for (int32_t i = 0; i < Kq; ++i) {
                    q_scores[i] = std::max(q_scores[i], tmp_c[(size_t) i]);
                }
            }
        }
    }
    if (out_hit) *out_hit = any_hit;
}

bool llama_position_memory::resolve_scope_mask(
        const std::string & req_scope,
        std::vector<uint8_t> & allowed) const {
    const std::string trimmed = trim_scope_token(req_scope);
    if (trimmed.empty() || trimmed == "*" || trimmed == "all") {
        allowed.clear();
        return false;
    }
    if (scope_table.empty()) {
        allowed.clear();
        return false;
    }
    allowed.assign(scope_table.size(), 0);
    size_t pos = 0;
    bool saw_any = false;
    while (pos <= trimmed.size()) {
        const size_t comma = trimmed.find(',', pos);
        const std::string tok = trim_scope_token(
                comma == std::string::npos ? trimmed.substr(pos) : trimmed.substr(pos, comma - pos));
        if (!tok.empty()) {
            if (tok == "*" || tok == "all") {
                allowed.clear();
                return false;
            }
            saw_any = true;
            auto it = scope_to_id.find(tok);
            if (it != scope_to_id.end() && it->second >= 0 && (size_t) it->second < allowed.size()) {
                allowed[(size_t) it->second] = 1;
            }
        }
        if (comma == std::string::npos) {
            break;
        }
        pos = comma + 1;
    }
    if (!saw_any) {
        allowed.clear();
        return false;
    }
    return true;
}

void llama_position_memory::lookup_single(
        const float * q_norm,
        const float * hidden,
        float       * out_value,
        bool        * out_hit,
        const std::vector<uint8_t> * allowed_scopes,
        const std::vector<std::string> * req_scope_names,
        float       * out_rich_slots,
        float       * out_rich_scores) const {
    if (lattice.active) {
        lattice.read_single(q_norm, req_scope_names, out_value, out_rich_slots, out_rich_scores, out_hit);
        return;
    }
    std::fill(out_value, out_value + value_dim, 0.0f);
    if (out_hit) {
        *out_hit = false;
    }
    if (kb_records <= 0 || top_k <= 0) {
        if (out_rich_slots)  std::fill(out_rich_slots,  out_rich_slots  + value_dim, 0.0f);
        if (out_rich_scores) out_rich_scores[0] = 0.0f;
        return;
    }

    const int32_t k_cap = (int32_t) std::min<int64_t>(top_k, kb_records);
    std::vector<std::pair<float, int64_t>> top;
    top.reserve((size_t) k_cap + 1);

    for (int64_t r = 0; r < kb_records; ++r) {
        if (allowed_scopes != nullptr) {
            const int32_t sid = (r < (int64_t) bank_scope_ids.size()) ? bank_scope_ids[(size_t) r] : 0;
            if (sid < 0 || (size_t) sid >= allowed_scopes->size() || !(*allowed_scopes)[(size_t) sid]) {
                continue;
            }
        }
        const float * krow = bank_keys.data() + (size_t) r * (size_t) key_dim;
        float s = dot_f32(q_norm, krow, key_dim);
        s = std::max(-1.0f, std::min(1.0f, s));

        if ((int32_t) top.size() < k_cap) {
            top.emplace_back(s, r);
            // keep sorted descending
            for (size_t j = top.size() - 1; j > 0 && top[j].first > top[j - 1].first; --j) {
                std::swap(top[j], top[j - 1]);
            }
        } else if (s > top.back().first) {
            top.back() = { s, r };
            for (size_t j = top.size() - 1; j > 0 && top[j].first > top[j - 1].first; --j) {
                std::swap(top[j], top[j - 1]);
            }
        }
    }

    if (top.empty()) {
        return;
    }
    const int32_t k_eff = (int32_t) top.size();

    const bool use_verifier = verifier.enabled && verifier.trained && hidden != nullptr && threshold >= 0.0f;
    if (use_verifier) {
        const float s1 = top[0].first;
        float m12 = 0.0f, m1_rest = 0.0f, s_std = 0.0f, k_sim_12 = 0.0f;
        if (k_eff >= 2) {
            const float s2 = top[1].first;
            m12 = std::max(0.0f, s1 - s2);
            double rest_sum = 0.0;
            for (int32_t j = 1; j < k_eff; ++j) {
                rest_sum += (double) top[j].first;
            }
            const float rest_mean = (float) (rest_sum / (double) (k_eff - 1));
            m1_rest = std::max(0.0f, s1 - rest_mean);
            double all_sum = (double) s1 + rest_sum;
            const double all_mean = all_sum / (double) k_eff;
            double var = 0.0;
            for (int32_t j = 0; j < k_eff; ++j) {
                const double d = (double) top[j].first - all_mean;
                var += d * d;
            }
            s_std = (float) std::sqrt(std::max(0.0, var / (double) k_eff));
            std::vector<float> k0n((size_t) key_dim), k1n((size_t) key_dim);
            l2_normalize_vec(bank_keys.data() + (size_t) top[0].second * (size_t) key_dim, k0n.data(), key_dim, 1e-6f);
            l2_normalize_vec(bank_keys.data() + (size_t) top[1].second * (size_t) key_dim, k1n.data(), key_dim, 1e-6f);
            k_sim_12 = std::max(-1.0f, std::min(1.0f, dot_f32(k0n.data(), k1n.data(), key_dim)));
        }
        float u1 = 1.0f, u_mean = 1.0f;
        if (has_usefulness) {
            u1 = std::max(0.0f, std::min(1.0f, bank_usefulness[(size_t) top[0].second]));
            double usum = 0.0;
            for (int32_t j = 0; j < k_eff; ++j) {
                usum += (double) std::max(0.0f, std::min(1.0f, bank_usefulness[(size_t) top[j].second]));
            }
            u_mean = (float) (usum / (double) k_eff);
        }
        const float geom[7] = { s1, m12, m1_rest, s_std, k_sim_12, u1, u_mean };

        std::vector<float> feats((size_t) verifier.in_dim, 0.0f);
        if (verifier.is_hybrid) {
            std::vector<float> hn((size_t) hidden_dim);
            rms_norm_vec(hidden, hn.data(), hidden_dim, kPyTorchF32Eps);
            std::vector<float> k1((size_t) key_dim);
            l2_normalize_vec(bank_keys.data() + (size_t) top[0].second * (size_t) key_dim, k1.data(), key_dim, 1e-6f);
            std::vector<float> hp_raw((size_t) verifier.proj_dim), kp_raw((size_t) verifier.proj_dim);
            std::vector<float> hp((size_t) verifier.proj_dim), kp((size_t) verifier.proj_dim);
            linear_f32(verifier.h_proj_w.data(), nullptr, hn.data(), hp_raw.data(), verifier.proj_dim, hidden_dim);
            linear_f32(verifier.k_proj_w.data(), nullptr, k1.data(), kp_raw.data(), verifier.proj_dim, key_dim);
            l2_normalize_vec(hp_raw.data(), hp.data(), verifier.proj_dim, 1e-6f);
            l2_normalize_vec(kp_raw.data(), kp.data(), verifier.proj_dim, 1e-6f);
            float cos_hk = 0.0f;
            for (int32_t j = 0; j < verifier.proj_dim; ++j) {
                const float prod = hp[j] * kp[j];
                feats[j] = prod;
                cos_hk  += prod;
            }
            feats[verifier.proj_dim] = cos_hk;
            for (int32_t j = 0; j < 7; ++j) {
                feats[verifier.proj_dim + 1 + j] = geom[j];
            }
        } else {
            for (int32_t j = 0; j < 7; ++j) {
                feats[j] = geom[j];
            }
        }

        std::vector<float> hid((size_t) verifier.hid_dim);
        linear_f32(verifier.head0_w.data(), verifier.head0_b.data(), feats.data(), hid.data(), verifier.hid_dim, verifier.in_dim);
        for (int32_t j = 0; j < verifier.hid_dim; ++j) {
            hid[j] = silu_f32(hid[j]);
        }
        const float logit = dot_f32(verifier.head3_w.data(), hid.data(), verifier.hid_dim) + verifier.head3_b;
        const float prob  = sigmoid_f32(logit);
        const bool  hit   = (s1 > verifier.coarse_threshold) && (prob > threshold);
        if (out_hit) {
            *out_hit = hit;
        }
        if (!hit) {
            return;
        }

        // Sharp cosine softmax candidate mix
        const float temperature = 0.1f;
        float max_l = -1e30f;
        std::vector<float> cand_w((size_t) k_eff);
        for (int32_t j = 0; j < k_eff; ++j) {
            cand_w[j] = top[j].first / temperature;
            max_l = std::max(max_l, cand_w[j]);
        }
        double wsum = 0.0;
        for (int32_t j = 0; j < k_eff; ++j) {
            cand_w[j] = std::exp(cand_w[j] - max_l);
            wsum += (double) cand_w[j];
        }
        for (int32_t j = 0; j < k_eff; ++j) {
            cand_w[j] = (float) ((double) cand_w[j] / std::max(wsum, 1e-12));
        }
        if (has_usefulness) {
            double u_wsum = 0.0;
            for (int32_t j = 0; j < k_eff; ++j) {
                const float uc = std::max(0.1f, std::min(1.0f, bank_usefulness[(size_t) top[j].second]));
                cand_w[j] *= uc;
                u_wsum += (double) cand_w[j];
            }
            const float inv = (float) (1.0 / std::max(u_wsum, 1e-6));
            for (int32_t j = 0; j < k_eff; ++j) {
                cand_w[j] *= inv;
            }
        }
        const float eff_temp = std::min(temperature, std::max(0.02f, 0.25f * std::max(0.0f, 1.0f - threshold)));
        const float ev       = std::max(0.0f, prob - threshold) / eff_temp;
        const float trust    = ev / (1.0f + ev);
        for (int32_t j = 0; j < k_eff; ++j) {
            const float wj = trust * cand_w[j];
            const float * vrow = bank_values.data() + (size_t) top[j].second * (size_t) value_dim;
            for (int32_t d = 0; d < value_dim; ++d) {
                out_value[d] += wj * vrow[d];
            }
        }
        return;
    }

    // Standard cosine threshold mixing (_mix_scores)
    const float temperature = 0.1f;
    const float eff_temp    = std::min(temperature, std::max(0.005f, 0.25f * std::max(0.0f, 1.0f - threshold)));
    std::vector<float> ev((size_t) k_eff, 0.0f);
    double ev_sum = 0.0;
    bool any_hit  = false;
    for (int32_t j = 0; j < k_eff; ++j) {
        if (top[j].first > threshold) {
            any_hit = true;
            ev[j]   = std::max(0.0f, top[j].first - threshold) / eff_temp;
            ev_sum += (double) ev[j];
        }
    }
    if (out_hit) {
        *out_hit = any_hit;
    }
    if (!any_hit) {
        return;
    }
    const float denom = (float) (1.0 + ev_sum);
    for (int32_t j = 0; j < k_eff; ++j) {
        if (ev[j] <= 0.0f) {
            continue;
        }
        const float wj = ev[j] / denom;
        const float * vrow = bank_values.data() + (size_t) top[j].second * (size_t) value_dim;
        for (int32_t d = 0; d < value_dim; ++d) {
            out_value[d] += wj * vrow[d];
        }
    }
}

void llama_position_memory::retrieve_tokens(
        const float * hidden,
        const int32_t * meta,
        int64_t n_tokens,
        int ith,
        int nth,
        llama_position_memory_seq_state * seq_state,
        float * out_retrieved) const {
    const int64_t t0 = (n_tokens * ith) / nth;
    const int64_t t1 = (n_tokens * (ith + 1)) / nth;
    if (t0 >= t1) {
        return;
    }

    const int32_t stride   = retrieve_pack_stride();
    const bool    pack_rich = needs_rich_pack();
    const int32_t k_rich   = rich_slot_count();

    const bool global_on = enabled.load(std::memory_order_relaxed);
    if (!global_on) {
        std::fill(out_retrieved + (size_t) t0 * (size_t) stride,
                  out_retrieved + (size_t) t1 * (size_t) stride, 0.0f);
        return;
    }

    std::vector<float> h_buf((size_t) hidden_dim);
    std::vector<float> q_raw((size_t) key_dim);
    std::vector<float> q_norm((size_t) key_dim);

    int64_t local_hits   = 0;
    int64_t local_tokens = 0;
    std::unordered_map<llama_seq_id, std::pair<int64_t, int64_t>> per_seq;

    for (int64_t t = t0; t < t1; ++t) {
        const llama_seq_id seq_id = meta[4 * t + 0];
        const int32_t tok_enabled = meta[4 * t + 1];
        float * dst = out_retrieved + (size_t) t * (size_t) stride;
        if (!tok_enabled) {
            std::fill(dst, dst + stride, 0.0f);
            continue;
        }
        const float * h_row = hidden + (size_t) t * (size_t) hidden_dim;
        const float * h_in  = h_row;
        if (pre_address_norm) {
            if (!query_hidden_mean.empty()) {
                for (int32_t i = 0; i < hidden_dim; ++i) {
                    h_buf[i] = h_row[i] - query_hidden_mean[i];
                }
                layer_norm_vec(h_buf.data(), h_buf.data(), hidden_dim, 1e-5f);
            } else {
                layer_norm_vec(h_row, h_buf.data(), hidden_dim, 1e-5f);
            }
            h_in = h_buf.data();
        }
        linear_f32(address_w.data(), address_b.empty() ? nullptr : address_b.data(),
                   h_in, q_raw.data(), key_dim, hidden_dim);
        l2_normalize_vec(q_raw.data(), q_norm.data(), key_dim, 1e-6f);

        bool hit = false;
        const std::string seq_scope = seq_state ? seq_state->get_scope(seq_id) : std::string();
        const std::string & eff_scope = seq_scope.empty() ? scope : seq_scope;
        std::vector<uint8_t> allowed_scopes;
        const bool has_scope_filter = !lattice.active && resolve_scope_mask(eff_scope, allowed_scopes);
        std::vector<std::string> req_scope_names;
        const bool has_lattice_scopes = lattice.active && parse_scope_names(eff_scope, req_scope_names);

        float * dst_slots  = pack_rich ? (dst + (size_t) value_dim) : nullptr;
        float * dst_scores = pack_rich ? (dst + (size_t) value_dim * (size_t) (1 + k_rich)) : nullptr;
        lookup_single(
                q_norm.data(), h_row, dst, &hit,
                has_scope_filter ? &allowed_scopes : nullptr,
                has_lattice_scopes ? &req_scope_names : nullptr,
                dst_slots, dst_scores);
        if (pack_rich && !lattice.active) {
            std::memcpy(dst_slots, dst, (size_t) value_dim * sizeof(float));
            dst_scores[0] = hit ? 1.0f : 0.0f;
        }
        local_tokens += 1;
        if (hit) {
            local_hits += 1;
        }
        auto & ps = per_seq[seq_id];
        ps.first  += hit ? 1 : 0;
        ps.second += 1;
    }

    if (local_tokens > 0) {
        const_cast<llama_position_memory *>(this)->total_hits.fetch_add(local_hits, std::memory_order_relaxed);
        const_cast<llama_position_memory *>(this)->total_tokens.fetch_add(local_tokens, std::memory_order_relaxed);
        if (ith == 0) {
            const_cast<llama_position_memory *>(this)->total_queries.fetch_add(1, std::memory_order_relaxed);
        }
        if (seq_state) {
            for (const auto & kv : per_seq) {
                seq_state->add_lookup_stats(kv.first, kv.second.first, kv.second.second);
            }
        }
    }
}

void llama_position_memory::encode_ffn_context(
        const float * retrieved,
        int64_t n_tokens,
        int ith,
        int nth,
        float * out_z) const {
    if (!ffn_hyperlora.active) {
        return;
    }
    const int32_t ctx_dim = ffn_hyperlora.context_dim;
    const int32_t stride  = retrieve_pack_stride();
    const int64_t t0 = (n_tokens * ith) / nth;
    const int64_t t1 = (n_tokens * (ith + 1)) / nth;
    if (t0 >= t1) {
        return;
    }
    if (!enabled.load(std::memory_order_relaxed)) {
        std::fill(out_z + (size_t) t0 * (size_t) ctx_dim,
                  out_z + (size_t) t1 * (size_t) ctx_dim, 0.0f);
        return;
    }

    std::vector<float> v_bound((size_t) value_dim);
    for (int64_t t = t0; t < t1; ++t) {
        const float * v = retrieved + (size_t) t * (size_t) stride;
        float * z       = out_z     + (size_t) t * (size_t) ctx_dim;
        soft_rms_bound_vec(v, v_bound.data(), value_dim);
        linear_f32(ffn_hyperlora.value_proj_w.data(), nullptr, v_bound.data(), z, ctx_dim, value_dim);
    }
}

void llama_position_memory::apply_layer_control(
        int32_t il,
        const float * hidden,
        const float * retrieved,
        const float * query_hidden,
        const int32_t * meta,
        int64_t n_tokens,
        int ith,
        int nth,
        float * out_hidden) const {
    const int64_t t0 = (n_tokens * ith) / nth;
    const int64_t t1 = (n_tokens * (ith + 1)) / nth;
    if (t0 >= t1) {
        return;
    }
    const auto it = control_projector.layers.find(il);
    if (!enabled.load(std::memory_order_relaxed) || !control_projector.active || it == control_projector.layers.end()) {
        std::memcpy(out_hidden + (size_t) t0 * (size_t) hidden_dim,
                    hidden     + (size_t) t0 * (size_t) hidden_dim,
                    (size_t) (t1 - t0) * (size_t) hidden_dim * sizeof(float));
        return;
    }
    const auto & cl = it->second;
    const float eff_g = control_projector.max_gate_scale * std::tanh(cl.control_gate);
    const int32_t stride  = retrieve_pack_stride();
    const int32_t k_rich  = rich_slot_count();
    const int32_t ctx_dim = control_projector.context_dim;

    std::vector<float> qh_norm((size_t) hidden_dim), q_base((size_t) ctx_dim);
    std::vector<float> sb((size_t) value_dim), k_s((size_t) k_rich * (size_t) ctx_dim), v_s((size_t) k_rich * (size_t) ctx_dim);
    std::vector<float> ctx((size_t) ctx_dim), delta((size_t) hidden_dim);

    double norm_sum = 0.0;
    int64_t norm_cnt = 0;

    for (int64_t t = t0; t < t1; ++t) {
        const float * h_row = hidden + (size_t) t * (size_t) hidden_dim;
        float * dst = out_hidden + (size_t) t * (size_t) hidden_dim;
        if (!meta[4 * t + 1] || eff_g == 0.0f) {
            std::memcpy(dst, h_row, (size_t) hidden_dim * sizeof(float));
            continue;
        }
        const float * pack   = retrieved + (size_t) t * (size_t) stride;
        const float * slots  = pack + (size_t) value_dim;
        const float * scores = pack + (size_t) value_dim * (size_t) (1 + k_rich);
        const float * qh_row = query_hidden + (size_t) t * (size_t) hidden_dim;

        rms_norm_zero_safe_vec(qh_row, qh_norm.data(), hidden_dim, 1e-6f);
        linear_f32(control_projector.q_proj_w.data(), nullptr, qh_norm.data(), q_base.data(), ctx_dim, hidden_dim);
        for (int32_t k = 0; k < k_rich; ++k) {
            soft_rms_bound_vec(slots + (size_t) k * (size_t) value_dim, sb.data(), value_dim);
            linear_f32(control_projector.k_proj_w.data(), nullptr, sb.data(), k_s.data() + (size_t) k * (size_t) ctx_dim, ctx_dim, value_dim);
            linear_f32(control_projector.v_proj_w.data(), nullptr, sb.data(), v_s.data() + (size_t) k * (size_t) ctx_dim, ctx_dim, value_dim);
        }
        cross_attend_rich_slots_single(
                q_base.data(), k_s.data(), v_s.data(), scores,
                cl.slot_attn_logits.data(), control_projector.max_slots, control_projector.score_scale,
                k_rich, ctx_dim, ctx.data());
        linear_f32(cl.layer_proj_w.data(), nullptr, ctx.data(), delta.data(), hidden_dim, ctx_dim);
        double sq = 0.0;
        for (int32_t d = 0; d < hidden_dim; ++d) {
            const float dv = delta[(size_t) d] * eff_g;
            dst[d] = h_row[d] + dv;
            sq += (double) dv * (double) dv;
        }
        norm_sum += std::sqrt(sq);
        norm_cnt += 1;
    }
    if (norm_cnt > 0 && ith == 0) {
        const_cast<llama_pm_control_projector &>(control_projector).last_norm.store(
                (float) (norm_sum / (double) norm_cnt), std::memory_order_relaxed);
    }
}

void llama_position_memory::apply_layer_residual(
        int32_t il,
        const float * hidden,
        const float * retrieved,
        const int32_t * meta,
        int64_t n_tokens,
        int ith,
        int nth,
        float * out_hidden) const {
    const int64_t t0 = (n_tokens * ith) / nth;
    const int64_t t1 = (n_tokens * (ith + 1)) / nth;
    if (t0 >= t1) {
        return;
    }
    const auto it = layer_readers.find(il);
    if (!enabled.load(std::memory_order_relaxed) || it == layer_readers.end() || !it->second.is_residual) {
        std::memcpy(out_hidden + (size_t) t0 * (size_t) hidden_dim,
                    hidden     + (size_t) t0 * (size_t) hidden_dim,
                    (size_t) (t1 - t0) * (size_t) hidden_dim * sizeof(float));
        return;
    }

    const auto & lr = it->second;
    const int32_t stride = retrieve_pack_stride();
    const float inv_sqrt_d = 1.0f / std::sqrt((float) hidden_dim);
    const float inv_sqrt_g = 1.0f / std::sqrt((float) lr.gate_dim);

    std::vector<float> hn((size_t) hidden_dim);
    std::vector<float> ctx_g((size_t) lr.gate_dim);
    std::vector<float> mem_g((size_t) lr.gate_dim);
    std::vector<float> v_bound((size_t) value_dim);
    std::vector<float> proj((size_t) hidden_dim);

    for (int64_t t = t0; t < t1; ++t) {
        const float * h_row = hidden    + (size_t) t * (size_t) hidden_dim;
        float * dst         = out_hidden + (size_t) t * (size_t) hidden_dim;
        if (!meta[4 * t + 1]) {
            std::memcpy(dst, h_row, (size_t) hidden_dim * sizeof(float));
            continue;
        }
        const float * v_row = retrieved + (size_t) t * (size_t) stride;

        rms_norm_vec(h_row, hn.data(), hidden_dim, kPyTorchF32Eps);
        linear_f32(lr.gate_w.data(), nullptr, hn.data(), ctx_g.data(), lr.gate_dim, hidden_dim);
        for (int32_t g = 0; g < lr.gate_dim; ++g) {
            ctx_g[g] *= inv_sqrt_d;
        }

        soft_rms_bound_vec(v_row, v_bound.data(), value_dim);
        linear_f32(lr.memory_gate_w.data(), nullptr, v_bound.data(), mem_g.data(), lr.gate_dim, value_dim);
        double wg = 0.0;
        for (int32_t g = 0; g < lr.gate_dim; ++g) {
            wg += (double) ctx_g[g] * (2.0 * (double) sigmoid_f32(mem_g[g]));
        }
        const float weight = std::tanh((float) wg * inv_sqrt_g);

        linear_f32(lr.proj_w.data(), nullptr, v_bound.data(), proj.data(), hidden_dim, value_dim);
        if (embed_rms_target >= 0.0f) {
            match_embedding_rms_vec(proj.data(), hidden_dim, embed_rms_target, 1e-8f);
        }
        for (int32_t d = 0; d < hidden_dim; ++d) {
            dst[d] = h_row[d] + weight * proj[d];
        }
    }
}

void llama_position_memory::apply_layer_kv(
        int32_t il,
        const float * hidden,
        const float * retrieved,
        const float * query_hidden,
        const int32_t * meta,
        int64_t n_tokens,
        int ith,
        int nth,
        float * out_kv_edit) const {
    const int32_t half_kv = kv_heads * head_dim;
    const int32_t kv_dim  = 2 * half_kv;
    const int64_t t0 = (n_tokens * ith) / nth;
    const int64_t t1 = (n_tokens * (ith + 1)) / nth;
    if (t0 >= t1) {
        return;
    }
    const auto it_r  = layer_readers.find(il);
    const bool has_r = (it_r != layer_readers.end() && it_r->second.is_kv);
    const auto it_e  = kv_editor.layers.find(il);
    const bool has_e = (kv_editor.active && it_e != kv_editor.layers.end());

    if (!enabled.load(std::memory_order_relaxed) || (!has_r && !has_e)) {
        std::fill(out_kv_edit + (size_t) t0 * (size_t) kv_dim,
                  out_kv_edit + (size_t) t1 * (size_t) kv_dim, 0.0f);
        return;
    }

    const int32_t stride = retrieve_pack_stride();
    std::vector<float> hn((size_t) hidden_dim), v_bound((size_t) value_dim), proj((size_t) kv_dim);
    std::vector<float> ctx_g, mem_g;
    if (has_r) {
        ctx_g.resize((size_t) it_r->second.gate_dim);
        mem_g.resize((size_t) it_r->second.gate_dim);
    }

    const int32_t k_rich  = rich_slot_count();
    const int32_t ctx_dim = has_e ? kv_editor.context_dim : 0;
    std::vector<float> qh_norm((size_t) (has_e ? hidden_dim : 0));
    std::vector<float> q_base((size_t) ctx_dim), sb((size_t) (has_e ? value_dim : 0));
    std::vector<float> k_s((size_t) k_rich * (size_t) ctx_dim), v_s((size_t) k_rich * (size_t) ctx_dim);
    std::vector<float> ctx((size_t) ctx_dim), ed_kv((size_t) (has_e ? kv_dim : 0));
    double ed_norm_sum = 0.0;
    int64_t ed_norm_cnt = 0;

    for (int64_t t = t0; t < t1; ++t) {
        float * dst = out_kv_edit + (size_t) t * (size_t) kv_dim;
        std::fill(dst, dst + kv_dim, 0.0f);
        if (!meta[4 * t + 1]) {
            continue;
        }
        const float * pack = retrieved + (size_t) t * (size_t) stride;
        if (has_r) {
            const auto & lr = it_r->second;
            const float inv_sqrt_d = 1.0f / std::sqrt((float) hidden_dim);
            const float inv_sqrt_g = 1.0f / std::sqrt((float) lr.gate_dim);
            const float * h_row = hidden + (size_t) t * (size_t) hidden_dim;
            rms_norm_vec(h_row, hn.data(), hidden_dim, kPyTorchF32Eps);
            linear_f32(lr.gate_w.data(), nullptr, hn.data(), ctx_g.data(), lr.gate_dim, hidden_dim);
            for (int32_t g = 0; g < lr.gate_dim; ++g) ctx_g[(size_t) g] *= inv_sqrt_d;
            soft_rms_bound_vec(pack, v_bound.data(), value_dim);
            linear_f32(lr.memory_gate_w.data(), nullptr, v_bound.data(), mem_g.data(), lr.gate_dim, value_dim);
            double wg = 0.0;
            for (int32_t g = 0; g < lr.gate_dim; ++g) {
                wg += (double) ctx_g[(size_t) g] * (2.0 * (double) sigmoid_f32(mem_g[(size_t) g]));
            }
            const float weight = std::tanh((float) wg * inv_sqrt_g);
            linear_f32(lr.proj_w.data(), nullptr, v_bound.data(), proj.data(), kv_dim, value_dim);
            for (int32_t d = 0; d < kv_dim; ++d) dst[d] = weight * proj[(size_t) d];
        }
        if (has_e) {
            const auto & kl = it_e->second;
            const float gk = kv_editor.max_gate_scale * std::tanh(kl.kv_gate_k);
            const float gv = kv_editor.max_gate_scale * std::tanh(kl.kv_gate_v);
            if (gk != 0.0f || gv != 0.0f) {
                const float * slots  = pack + (size_t) value_dim;
                const float * scores = pack + (size_t) value_dim * (size_t) (1 + k_rich);
                const float * qh_row = (query_hidden ? query_hidden : hidden) + (size_t) t * (size_t) hidden_dim;
                rms_norm_zero_safe_vec(qh_row, qh_norm.data(), hidden_dim, 1e-6f);
                linear_f32(kv_editor.q_proj_w.data(), nullptr, qh_norm.data(), q_base.data(), ctx_dim, hidden_dim);
                for (int32_t k = 0; k < k_rich; ++k) {
                    soft_rms_bound_vec(slots + (size_t) k * (size_t) value_dim, sb.data(), value_dim);
                    linear_f32(kv_editor.k_proj_w.data(), nullptr, sb.data(), k_s.data() + (size_t) k * (size_t) ctx_dim, ctx_dim, value_dim);
                    linear_f32(kv_editor.v_proj_w.data(), nullptr, sb.data(), v_s.data() + (size_t) k * (size_t) ctx_dim, ctx_dim, value_dim);
                }
                cross_attend_rich_slots_single(
                        q_base.data(), k_s.data(), v_s.data(), scores,
                        kl.slot_attn_logits.data(), kv_editor.max_slots, kv_editor.score_scale,
                        k_rich, ctx_dim, ctx.data());
                linear_f32(kl.kv_proj_w.data(), nullptr, ctx.data(), ed_kv.data(), kv_dim, ctx_dim);
                double sq_k = 0.0, sq_v = 0.0;
                for (int32_t d = 0; d < half_kv; ++d) {
                    const float dk = ed_kv[(size_t) d] * gk;
                    const float dv = ed_kv[(size_t) (half_kv + d)] * gv;
                    dst[d]           += dk;
                    dst[half_kv + d] += dv;
                    sq_k += (double) dk * (double) dk;
                    sq_v += (double) dv * (double) dv;
                }
                ed_norm_sum += std::sqrt(sq_k) + std::sqrt(sq_v);
                ed_norm_cnt += 1;
            }
        }
    }
    if (ed_norm_cnt > 0 && ith == 0) {
        const_cast<llama_pm_kv_editor &>(kv_editor).last_delta_norm.store(
                (float) (ed_norm_sum / (double) (ed_norm_cnt * std::max(1, kv_heads))), std::memory_order_relaxed);
    }
}

void llama_position_memory::apply_kv_prefix(
        int32_t il,
        float scale,
        const float * attn_out,
        const float * q_rot,
        int32_t n_head_q,
        const float * retrieved,
        const float * query_hidden,
        const int32_t * meta,
        int64_t n_tokens,
        int ith,
        int nth,
        float * out_attn) const {
    const int32_t row_dim = n_head_q * head_dim;
    const int64_t t0 = (n_tokens * ith) / nth;
    const int64_t t1 = (n_tokens * (ith + 1)) / nth;
    if (t0 >= t1) {
        return;
    }
    const auto it = kv_editor.layers.find(il);
    if (!enabled.load(std::memory_order_relaxed) || !kv_editor.active || kv_editor.num_kv_prefix_tokens <= 0 ||
        it == kv_editor.layers.end() || !it->second.has_prefix) {
        std::memcpy(out_attn + (size_t) t0 * (size_t) row_dim,
                    attn_out + (size_t) t0 * (size_t) row_dim,
                    (size_t) (t1 - t0) * (size_t) row_dim * sizeof(float));
        return;
    }

    const auto & kl = it->second;
    const float pgk = kv_editor.max_gate_scale * std::tanh(kl.prefix_gate_k);
    const float pgv = kv_editor.max_gate_scale * std::tanh(kl.prefix_gate_v);
    if (pgv == 0.0f) {
        std::memcpy(out_attn + (size_t) t0 * (size_t) row_dim,
                    attn_out + (size_t) t0 * (size_t) row_dim,
                    (size_t) (t1 - t0) * (size_t) row_dim * sizeof(float));
        return;
    }

    const int32_t M       = kv_editor.num_kv_prefix_tokens;
    const int32_t Hkv     = kv_editor.num_kv_heads;
    const int32_t hd      = kv_editor.head_dim;
    const int32_t groups  = std::max(1, n_head_q / std::max(1, Hkv));
    const int32_t half_kv = Hkv * hd;
    const int32_t kv_dim  = 2 * half_kv;
    const int32_t stride  = retrieve_pack_stride();
    const int32_t k_rich  = rich_slot_count();
    const int32_t ctx_dim = kv_editor.context_dim;

    std::vector<float> qh_norm((size_t) hidden_dim), q_base((size_t) ctx_dim), q_pref_m((size_t) ctx_dim);
    std::vector<float> sb((size_t) value_dim), k_s((size_t) k_rich * (size_t) ctx_dim), v_s((size_t) k_rich * (size_t) ctx_dim);
    std::vector<float> p_ctx((size_t) ctx_dim), raw_pkv((size_t) kv_dim);
    std::vector<float> pk_all((size_t) M * (size_t) half_kv), pv_all((size_t) M * (size_t) half_kv);
    std::vector<float> logits((size_t) M), weights((size_t) M);

    double pref_norm_sum = 0.0;
    int64_t pref_norm_cnt = 0;

    for (int64_t t = t0; t < t1; ++t) {
        const float * ao_row = attn_out + (size_t) t * (size_t) row_dim;
        float * dst = out_attn + (size_t) t * (size_t) row_dim;
        std::memcpy(dst, ao_row, (size_t) row_dim * sizeof(float));
        if (!meta[4 * t + 1]) {
            continue;
        }
        const float * pack   = retrieved + (size_t) t * (size_t) stride;
        const float * slots  = pack + (size_t) value_dim;
        const float * scores = pack + (size_t) value_dim * (size_t) (1 + k_rich);
        const float * qh_row = query_hidden + (size_t) t * (size_t) hidden_dim;

        rms_norm_zero_safe_vec(qh_row, qh_norm.data(), hidden_dim, 1e-6f);
        linear_f32(kv_editor.q_proj_w.data(), nullptr, qh_norm.data(), q_base.data(), ctx_dim, hidden_dim);
        for (int32_t k = 0; k < k_rich; ++k) {
            soft_rms_bound_vec(slots + (size_t) k * (size_t) value_dim, sb.data(), value_dim);
            linear_f32(kv_editor.k_proj_w.data(), nullptr, sb.data(), k_s.data() + (size_t) k * (size_t) ctx_dim, ctx_dim, value_dim);
            linear_f32(kv_editor.v_proj_w.data(), nullptr, sb.data(), v_s.data() + (size_t) k * (size_t) ctx_dim, ctx_dim, value_dim);
        }

        // Project M prefix KV pairs for token t
        double sq_p = 0.0;
        for (int32_t m = 0; m < M; ++m) {
            const float * pq = kv_editor.prefix_queries.data() + (size_t) m * (size_t) ctx_dim;
            for (int32_t d = 0; d < ctx_dim; ++d) q_pref_m[(size_t) d] = q_base[(size_t) d] + pq[d];
            const float * p_prior = kl.prefix_slot_attn_logits.data() + (size_t) m * (size_t) kv_editor.max_slots;
            cross_attend_rich_slots_single(
                    q_pref_m.data(), k_s.data(), v_s.data(), scores,
                    p_prior, kv_editor.max_slots, kv_editor.score_scale,
                    k_rich, ctx_dim, p_ctx.data());
            linear_f32(kl.prefix_kv_proj_w.data(), nullptr, p_ctx.data(), raw_pkv.data(), kv_dim, ctx_dim);
            float * pk_m = pk_all.data() + (size_t) m * (size_t) half_kv;
            float * pv_m = pv_all.data() + (size_t) m * (size_t) half_kv;
            for (int32_t d = 0; d < half_kv; ++d) {
                pk_m[d] = raw_pkv[(size_t) d] * pgk;
                pv_m[d] = raw_pkv[(size_t) (half_kv + d)] * pgv;
                sq_p += (double) pk_m[d] * (double) pk_m[d] + (double) pv_m[d] * (double) pv_m[d];
            }
        }
        pref_norm_sum += std::sqrt(sq_p);
        pref_norm_cnt += 1;

        // Exact GQA attention over the M direct KB KV prefix entries (matching PositionMemoryKVEditor.attend_prefix)
        const float * q_row = q_rot + (size_t) t * (size_t) row_dim;
        for (int32_t hq = 0; hq < n_head_q; ++hq) {
            const int32_t hkv = hq / groups;
            const float * q_h = q_row + (size_t) hq * (size_t) hd;
            float max_l = -1e30f;
            for (int32_t m = 0; m < M; ++m) {
                const float * pk_h = pk_all.data() + (size_t) m * (size_t) half_kv + (size_t) hkv * (size_t) hd;
                const float lg = dot_f32(q_h, pk_h, hd) * scale;
                logits[(size_t) m] = lg;
                max_l = std::max(max_l, lg);
            }
            double esum = 0.0;
            for (int32_t m = 0; m < M; ++m) {
                weights[(size_t) m] = std::exp(logits[(size_t) m] - max_l);
                esum += (double) weights[(size_t) m];
            }
            float * dst_h = dst + (size_t) hq * (size_t) hd;
            for (int32_t m = 0; m < M; ++m) {
                const float wm = (float) ((double) weights[(size_t) m] / std::max(esum, 1e-12));
                const float * pv_h = pv_all.data() + (size_t) m * (size_t) half_kv + (size_t) hkv * (size_t) hd;
                for (int32_t d = 0; d < hd; ++d) {
                    dst_h[d] += wm * pv_h[d];
                }
            }
        }
    }
    if (pref_norm_cnt > 0 && ith == 0) {
        const_cast<llama_pm_kv_editor &>(kv_editor).last_prefix_norm.store(
                (float) (pref_norm_sum / (double) (pref_norm_cnt * std::max(1, M * Hkv))), std::memory_order_relaxed);
    }
}

void llama_position_memory::apply_ffn_delta(
        int32_t il,
        bool is_up,
        const float * x,
        const float * z_ctx,
        const int32_t * meta,
        int64_t n_tokens,
        int ith,
        int nth,
        float * out_delta) const {
    const int32_t d_in  = is_up ? ffn_hyperlora.hidden_dim : ffn_hyperlora.ff_dim;
    const int32_t d_out = is_up ? ffn_hyperlora.ff_dim     : ffn_hyperlora.hidden_dim;
    const int64_t t0 = (n_tokens * ith) / nth;
    const int64_t t1 = (n_tokens * (ith + 1)) / nth;
    if (t0 >= t1) {
        return;
    }

    const auto it = ffn_hyperlora.layers.find(il);
    if (!enabled.load(std::memory_order_relaxed) || !ffn_hyperlora.active || it == ffn_hyperlora.layers.end()) {
        std::fill(out_delta + (size_t) t0 * (size_t) d_out,
                  out_delta + (size_t) t1 * (size_t) d_out, 0.0f);
        return;
    }
    const auto & fl = it->second;
    const float gate = is_up ? fl.gate_up : fl.gate_down;
    if (gate == 0.0f) {
        std::fill(out_delta + (size_t) t0 * (size_t) d_out,
                  out_delta + (size_t) t1 * (size_t) d_out, 0.0f);
        return;
    }

    const int32_t rank    = ffn_hyperlora.rank;
    const int32_t ctx_dim = ffn_hyperlora.context_dim;
    const auto & mod_a    = is_up ? fl.rank_mod_up_a   : fl.rank_mod_down_a;
    const auto & mod_b    = is_up ? fl.rank_mod_up_b   : fl.rank_mod_down_b;
    const auto & proj_a_w = is_up ? fl.up_a_w          : fl.down_a_w;
    const auto & proj_b_w = is_up ? fl.up_b_w          : fl.down_b_w;

    const float eff_gate   = 0.25f * std::tanh(gate);
    const float inv_sqrt_d = 1.0f / std::sqrt((float) d_in);
    const float inv_sqrt_r = 1.0f / std::sqrt((float) rank);

    std::vector<float> h_a((size_t) ctx_dim);
    std::vector<float> v_a((size_t) ctx_dim);
    std::vector<float> v_b((size_t) ctx_dim);
    std::vector<float> s_vec((size_t) ctx_dim);

    double norm_sum = 0.0;
    int64_t norm_cnt = 0;

    for (int64_t t = t0; t < t1; ++t) {
        float * dst = out_delta + (size_t) t * (size_t) d_out;
        if (!meta[4 * t + 1]) {
            std::fill(dst, dst + d_out, 0.0f);
            continue;
        }
        const float * x_row = x     + (size_t) t * (size_t) d_in;
        const float * z_row = z_ctx + (size_t) t * (size_t) ctx_dim;

        // Check if z_row is exact zero (KB miss -> exact 0 delta)
        bool z_nonzero = false;
        for (int32_t c = 0; c < ctx_dim; ++c) {
            if (z_row[c] != 0.0f) {
                z_nonzero = true;
                break;
            }
        }
        if (!z_nonzero) {
            std::fill(dst, dst + d_out, 0.0f);
            continue;
        }

        // h_a = F.linear(x, proj_a.weight.t()) -> [ctx_dim]
        linear_t_f32(proj_a_w.data(), x_row, h_a.data(), d_in, ctx_dim);

        std::fill(s_vec.begin(), s_vec.end(), 0.0f);
        for (int32_t r = 0; r < rank; ++r) {
            const float * ma = mod_a.data() + (size_t) r * (size_t) ctx_dim;
            const float * mb = mod_b.data() + (size_t) r * (size_t) ctx_dim;
            for (int32_t c = 0; c < ctx_dim; ++c) {
                v_a[c] = z_row[c] * ma[c];
                v_b[c] = z_row[c] * mb[c];
            }
            project_rms_ball_vec(v_a.data(), ctx_dim, 1.0f);
            project_rms_ball_vec(v_b.data(), ctx_dim, 1.0f);
            const float alpha = dot_f32(h_a.data(), v_a.data(), ctx_dim) * inv_sqrt_d;
            const float coef  = alpha * inv_sqrt_r;
            for (int32_t c = 0; c < ctx_dim; ++c) {
                s_vec[c] += coef * v_b[c];
            }
        }

        linear_f32(proj_b_w.data(), nullptr, s_vec.data(), dst, d_out, ctx_dim);
        double sq = 0.0;
        for (int32_t o = 0; o < d_out; ++o) {
            dst[o] *= eff_gate;
            sq += (double) dst[o] * (double) dst[o];
        }
        norm_sum += std::sqrt(sq);
        norm_cnt += 1;
    }

    if (norm_cnt > 0 && ith == 0) {
        const_cast<llama_pm_ffn_hyperlora &>(ffn_hyperlora).last_norm.store(
                (float) (norm_sum / (double) norm_cnt), std::memory_order_relaxed);
    }
}

void llama_position_memory::apply_memory_token_reads(
        const float * hidden,
        const int32_t * meta,
        int64_t n_tokens,
        int ith,
        int nth,
        llama_position_memory_seq_state * seq_state,
        float * out_hidden) const {
    const int64_t t0 = (n_tokens * ith) / nth;
    const int64_t t1 = (n_tokens * (ith + 1)) / nth;
    if (t0 >= t1) {
        return;
    }
    if (!enabled.load(std::memory_order_relaxed) || !mtr.active) {
        std::memcpy(out_hidden + (size_t) t0 * (size_t) hidden_dim,
                    hidden     + (size_t) t0 * (size_t) hidden_dim,
                    (size_t) (t1 - t0) * (size_t) hidden_dim * sizeof(float));
        return;
    }

    const float eff_target_rms = mtr.target_embed_rms >= 0.0f
            ? mtr.target_embed_rms
            : (embedding_rms >= 0.0f ? embedding_rms : 1.0f);

    std::vector<float> h_norm((size_t) hidden_dim);
    std::vector<float> q_raw((size_t) key_dim);
    std::vector<float> q_norm((size_t) key_dim);
    std::vector<float> retrieved((size_t) value_dim);
    std::vector<float> v_bound((size_t) value_dim);
    std::vector<float> base((size_t) hidden_dim);
    std::vector<float> mlp_h((size_t) mtr.memory_mlp_dim);
    std::vector<float> resid((size_t) hidden_dim);

    int64_t local_reads = 0;

    for (int64_t t = t0; t < t1; ++t) {
        const float * h_row = hidden    + (size_t) t * (size_t) hidden_dim;
        float * dst         = out_hidden + (size_t) t * (size_t) hidden_dim;
        std::memcpy(dst, h_row, (size_t) hidden_dim * sizeof(float));

        const llama_seq_id seq_id = meta[4 * t + 0];
        const int32_t tok_enabled = meta[4 * t + 1];
        const int32_t token_id    = meta[4 * t + 2];
        const int32_t is_decode   = meta[4 * t + 3];
        if (!tok_enabled || !is_decode) {
            continue;
        }

        bool can_read = true;
        if (seq_state) {
            std::lock_guard<std::mutex> lock(seq_state->mtx);
            auto & e = seq_state->seqs[seq_id];
            can_read = (e.consecutive_reads < mtr.max_consecutive_reads) &&
                       (e.total_reads       < mtr.max_total_reads);
        }
        if (!can_read) {
            // Reset consecutive_reads on non-read decode step (text token emitted instead of memory read).
            if (seq_state) {
                std::lock_guard<std::mutex> lock(seq_state->mtx);
                seq_state->seqs[seq_id].consecutive_reads = 0;
            }
            continue;
        }

        rms_norm_vec(h_row, h_norm.data(), hidden_dim, mtr.eps);
        const float gate_score = dot_f32(mtr.gate_w.data(), h_norm.data(), hidden_dim) + mtr.gate_b;
        const bool trigger_tok = (mtr.memory_trigger_token_id >= 0 && token_id == mtr.memory_trigger_token_id);
        const bool triggered   = trigger_tok || (gate_score > mtr.tau);
        if (!triggered) {
            // Reset consecutive_reads on non-read decode step (text token emitted instead of memory read).
            if (seq_state) {
                std::lock_guard<std::mutex> lock(seq_state->mtx);
                seq_state->seqs[seq_id].consecutive_reads = 0;
            }
            continue;
        }

        linear_f32(mtr.query_proj_w.data(), mtr.query_proj_b.data(), h_norm.data(), q_raw.data(), key_dim, hidden_dim);
        l2_normalize_vec(q_raw.data(), q_norm.data(), key_dim, 1e-6f);

        bool hit = false;
        const std::string seq_scope = seq_state ? seq_state->get_scope(seq_id) : std::string();
        const std::string & eff_scope = seq_scope.empty() ? scope : seq_scope;
        std::vector<uint8_t> allowed_scopes;
        const bool has_scope_filter = !lattice.active && resolve_scope_mask(eff_scope, allowed_scopes);
        std::vector<std::string> req_scope_names;
        const bool has_lattice_scopes = lattice.active && parse_scope_names(eff_scope, req_scope_names);
        // Post-final_norm h_final lives in a different space than query_layer MatchVerifier;
        // pass nullptr for hidden so lookup uses cosine-threshold / lattice matching (exact 4-engine parity).
        lookup_single(
                q_norm.data(), nullptr, retrieved.data(), &hit,
                has_scope_filter ? &allowed_scopes : nullptr,
                has_lattice_scopes ? &req_scope_names : nullptr);
        if (!hit) {
            // Only burn consecutive_reads / total_reads when hit_mask is True; reset consecutive_reads on miss.
            if (seq_state) {
                std::lock_guard<std::mutex> lock(seq_state->mtx);
                seq_state->seqs[seq_id].consecutive_reads = 0;
            }
            continue;
        }

        soft_rms_bound_vec(retrieved.data(), v_bound.data(), value_dim);
        linear_f32(mtr.value_in_w.data(), nullptr, v_bound.data(), base.data(), hidden_dim, value_dim);
        linear_f32(mtr.mem_mlp_in_w.data(), nullptr, base.data(), mlp_h.data(), mtr.memory_mlp_dim, hidden_dim);
        for (int32_t j = 0; j < mtr.memory_mlp_dim; ++j) {
            mlp_h[j] = silu_f32(mlp_h[j]);
        }
        linear_f32(mtr.mem_mlp_out_w.data(), nullptr, mlp_h.data(), resid.data(), hidden_dim, mtr.memory_mlp_dim);
        for (int32_t d = 0; d < hidden_dim; ++d) {
            base[d] += resid[d];
        }
        match_embedding_rms_vec(base.data(), hidden_dim, eff_target_rms, 1e-8f);
        for (int32_t d = 0; d < hidden_dim; ++d) {
            dst[d] += base[d];
        }

        local_reads += 1;
        if (seq_state) {
            std::lock_guard<std::mutex> lock(seq_state->mtx);
            auto & e = seq_state->seqs[seq_id];
            e.consecutive_reads  += 1;
            e.total_reads        += 1;
            e.memory_token_reads += 1;
        }
    }

    if (local_reads > 0) {
        const_cast<llama_position_memory *>(this)->total_memory_token_reads.fetch_add(local_reads, std::memory_order_relaxed);
    }
}

void llama_position_memory::fill_info(llama_position_memory_info * out) const {
    if (!out) return;
    std::memset(out, 0, sizeof(*out));
    out->active                     = true;
    out->enabled                    = enabled.load(std::memory_order_relaxed);
    out->query_layer                = query_layer;
    out->top_k                      = top_k;
    out->threshold                  = threshold;
    out->kb_records                 = kb_records;
    out->total_hits                 = total_hits.load(std::memory_order_relaxed);
    out->total_tokens               = total_tokens.load(std::memory_order_relaxed);
    out->total_queries              = total_queries.load(std::memory_order_relaxed);
    out->total_memory_token_reads   = total_memory_token_reads.load(std::memory_order_relaxed);
    out->ffn_lora_active            = ffn_hyperlora.active && ffn_hyperlora.rank > 0;
    out->ffn_lora_rank              = ffn_hyperlora.rank;
    out->ffn_lora_gate_scale        = ffn_hyperlora.gate_scale();
    out->ffn_lora_norm              = ffn_hyperlora.last_norm.load(std::memory_order_relaxed);
    out->memory_token_reader_active = mtr.active;
    out->embedding_rms              = embedding_rms;
    out->embed_rms_target           = embed_rms_target;
    copy_cstr(out->directory,        sizeof(out->directory),        directory);
    copy_cstr(out->scope,            sizeof(out->scope),            scope);
    copy_cstr(out->decoder_identity, sizeof(out->decoder_identity), decoder_identity);
    copy_cstr(out->cache_identity,   sizeof(out->cache_identity),   cache_identity);
    out->lattice_memory_active        = lattice.active;
    out->lattice_num_queries          = lattice.active ? lattice.num_queries : 0;
    out->kv_editor_active             = kv_editor.active;
    out->kv_prefix_tokens             = kv_editor.active ? kv_editor.num_kv_prefix_tokens : 0;
    out->kv_editor_gate_scale         = kv_editor.gate_scale();
    out->kv_editor_delta_norm         = kv_editor.last_delta_norm.load(std::memory_order_relaxed);
    out->kv_editor_prefix_norm        = kv_editor.last_prefix_norm.load(std::memory_order_relaxed);
    out->control_projector_active     = control_projector.active;
    out->control_projector_gate_scale = control_projector.gate_scale();
    out->control_projector_norm       = control_projector.last_norm.load(std::memory_order_relaxed);
}

//
// GGML custom op trampolines
//

void llama_pm_custom_retrieve(struct ggml_tensor * dst, int ith, int nth, void * userdata) {
    auto * ctx = static_cast<llama_pm_op_ctx *>(userdata);
    const ggml_tensor * hidden = dst->src[0]; // F32 [hidden_dim, n_tokens]
    const ggml_tensor * meta   = dst->src[1]; // I32 [4, n_tokens]
    ctx->pm->retrieve_tokens(
            static_cast<const float *>(hidden->data),
            static_cast<const int32_t *>(meta->data),
            hidden->ne[1],
            ith, nth,
            ctx->seq_state,
            static_cast<float *>(dst->data));
}

void llama_pm_custom_encode_z(struct ggml_tensor * dst, int ith, int nth, void * userdata) {
    auto * ctx = static_cast<llama_pm_op_ctx *>(userdata);
    const ggml_tensor * retrieved = dst->src[0]; // F32 [pack_stride, n_tokens]
    ctx->pm->encode_ffn_context(
            static_cast<const float *>(retrieved->data),
            retrieved->ne[1],
            ith, nth,
            static_cast<float *>(dst->data));
}

void llama_pm_custom_layer_control(struct ggml_tensor * dst, int ith, int nth, void * userdata) {
    auto * ctx = static_cast<llama_pm_op_ctx *>(userdata);
    const ggml_tensor * hidden       = dst->src[0]; // F32 [hidden_dim, n_tokens]
    const ggml_tensor * retrieved    = dst->src[1]; // F32 [pack_stride, n_tokens]
    const ggml_tensor * query_hidden = dst->src[2]; // F32 [hidden_dim, n_tokens]
    const ggml_tensor * meta         = dst->src[3]; // I32 [4, n_tokens]
    ctx->pm->apply_layer_control(
            ctx->il,
            static_cast<const float *>(hidden->data),
            static_cast<const float *>(retrieved->data),
            static_cast<const float *>(query_hidden->data),
            static_cast<const int32_t *>(meta->data),
            hidden->ne[1],
            ith, nth,
            static_cast<float *>(dst->data));
}

void llama_pm_custom_layer_residual(struct ggml_tensor * dst, int ith, int nth, void * userdata) {
    auto * ctx = static_cast<llama_pm_op_ctx *>(userdata);
    const ggml_tensor * hidden    = dst->src[0]; // F32 [hidden_dim, n_tokens]
    const ggml_tensor * retrieved = dst->src[1]; // F32 [pack_stride, n_tokens]
    const ggml_tensor * meta      = dst->src[2]; // I32 [4, n_tokens]
    ctx->pm->apply_layer_residual(
            ctx->il,
            static_cast<const float *>(hidden->data),
            static_cast<const float *>(retrieved->data),
            static_cast<const int32_t *>(meta->data),
            hidden->ne[1],
            ith, nth,
            static_cast<float *>(dst->data));
}

void llama_pm_custom_layer_kv(struct ggml_tensor * dst, int ith, int nth, void * userdata) {
    auto * ctx = static_cast<llama_pm_op_ctx *>(userdata);
    const ggml_tensor * hidden       = dst->src[0]; // F32 [hidden_dim, n_tokens]
    const ggml_tensor * retrieved    = dst->src[1]; // F32 [pack_stride, n_tokens]
    const ggml_tensor * query_hidden = dst->src[2]; // F32 [hidden_dim, n_tokens]
    const ggml_tensor * meta         = dst->src[3]; // I32 [4, n_tokens]
    ctx->pm->apply_layer_kv(
            ctx->il,
            static_cast<const float *>(hidden->data),
            static_cast<const float *>(retrieved->data),
            static_cast<const float *>(query_hidden->data),
            static_cast<const int32_t *>(meta->data),
            hidden->ne[1],
            ith, nth,
            static_cast<float *>(dst->data));
}

void llama_pm_custom_kv_prefix(struct ggml_tensor * dst, int ith, int nth, void * userdata) {
    auto * ctx = static_cast<llama_pm_op_ctx *>(userdata);
    const ggml_tensor * attn_out     = dst->src[0]; // F32 [n_head_q * head_dim, n_tokens]
    const ggml_tensor * q_rot        = dst->src[1]; // F32 [head_dim, n_head_q, n_tokens]
    const ggml_tensor * retrieved    = dst->src[2]; // F32 [pack_stride, n_tokens]
    const ggml_tensor * query_hidden = dst->src[3]; // F32 [hidden_dim, n_tokens]
    const ggml_tensor * meta         = dst->src[4]; // I32 [4, n_tokens]
    const int32_t n_head_q = (int32_t) (attn_out->ne[0] / std::max<int64_t>(1, ctx->pm->head_dim));
    ctx->pm->apply_kv_prefix(
            ctx->il,
            ctx->scale,
            static_cast<const float *>(attn_out->data),
            static_cast<const float *>(q_rot->data),
            n_head_q,
            static_cast<const float *>(retrieved->data),
            static_cast<const float *>(query_hidden->data),
            static_cast<const int32_t *>(meta->data),
            attn_out->ne[1],
            ith, nth,
            static_cast<float *>(dst->data));
}

void llama_pm_custom_ffn_delta(struct ggml_tensor * dst, int ith, int nth, void * userdata) {
    auto * ctx = static_cast<llama_pm_op_ctx *>(userdata);
    const ggml_tensor * x     = dst->src[0]; // F32 [d_in, n_tokens]
    const ggml_tensor * z_ctx = dst->src[1]; // F32 [ctx_dim, n_tokens]
    const ggml_tensor * meta  = dst->src[2]; // I32 [4, n_tokens]
    ctx->pm->apply_ffn_delta(
            ctx->il,
            ctx->is_up,
            static_cast<const float *>(x->data),
            static_cast<const float *>(z_ctx->data),
            static_cast<const int32_t *>(meta->data),
            x->ne[1],
            ith, nth,
            static_cast<float *>(dst->data));
}

void llama_pm_custom_mtr(struct ggml_tensor * dst, int ith, int nth, void * userdata) {
    auto * ctx = static_cast<llama_pm_op_ctx *>(userdata);
    const ggml_tensor * hidden = dst->src[0]; // F32 [hidden_dim, n_tokens]
    const ggml_tensor * meta   = dst->src[1]; // I32 [4, n_tokens]
    ctx->pm->apply_memory_token_reads(
            static_cast<const float *>(hidden->data),
            static_cast<const int32_t *>(meta->data),
            hidden->ne[1],
            ith, nth,
            ctx->seq_state,
            static_cast<float *>(dst->data));
}

//
// Loader & C API
//

static void llama_position_memory_load_impl(
        const llama_model * model,
        const std::string & path_in,
        const char * scope_override,
        int32_t top_k_override,
        float threshold_override,
        llama_position_memory & pm) {
    namespace fs = std::filesystem;
    fs::path p(path_in);
    fs::path gguf_path;
    fs::path dir_path;
    if (fs::is_directory(p)) {
        dir_path  = p;
        gguf_path = p / "position-memory.gguf";
    } else {
        gguf_path = p;
        dir_path  = p.parent_path();
    }
    if (!fs::is_regular_file(gguf_path)) {
        throw std::runtime_error(
                "Position-Memory GGUF bundle not found at '" + gguf_path.string() +
                "' (export a train_position_memory.py directory with convert_position_memory_to_gguf.py)");
    }

    pm.directory       = dir_path.string();
    pm.checkpoint_path = gguf_path.string();

    FILE * fp = ggml_fopen(gguf_path.string().c_str(), "rb");
    if (!fp) {
        throw std::runtime_error("failed to open Position-Memory file: " + gguf_path.string());
    }

    ggml_context * ctx_raw = nullptr;
    gguf_init_params gparams = { /* .no_alloc = */ true, /* .ctx = */ &ctx_raw };
    gguf_context_ptr ctx_gguf { gguf_init_from_file_ptr(fp, gparams) };
    if (!ctx_gguf) {
        fclose(fp);
        throw std::runtime_error("failed to parse Position-Memory GGUF: " + gguf_path.string());
    }
    ggml_context_ptr ctx_meta { ctx_raw };
    llama_file gfile(fp);

    const gguf_context * g = ctx_gguf.get();
    auto get_str = [&](const char * k, const std::string & def = "") -> std::string {
        const int id = gguf_find_key(g, k);
        return id < 0 ? def : std::string(gguf_get_val_str(g, id));
    };
    auto get_i32 = [&](const char * k, int32_t def = 0) -> int32_t {
        const int id = gguf_find_key(g, k);
        if (id < 0) return def;
        switch (gguf_get_kv_type(g, id)) {
            case GGUF_TYPE_INT32:  return gguf_get_val_i32(g, id);
            case GGUF_TYPE_UINT32: return (int32_t) gguf_get_val_u32(g, id);
            case GGUF_TYPE_INT64:  return (int32_t) gguf_get_val_i64(g, id);
            default:               return def;
        }
    };
    auto get_f32 = [&](const char * k, float def = 0.0f) -> float {
        const int id = gguf_find_key(g, k);
        if (id < 0) return def;
        return gguf_get_kv_type(g, id) == GGUF_TYPE_FLOAT64 ? (float) gguf_get_val_f64(g, id) : gguf_get_val_f32(g, id);
    };
    auto get_bool = [&](const char * k, bool def = false) -> bool {
        const int id = gguf_find_key(g, k);
        return id < 0 ? def : gguf_get_val_bool(g, id);
    };

    const std::string gtype = get_str("general.type");
    if (!gtype.empty() && gtype != "position_memory") {
        fclose(fp);
        throw std::runtime_error("Position-Memory GGUF general.type expected 'position_memory', got '" + gtype + "'");
    }

    pm.query_layer      = get_i32("posmem.query_layer", 0);
    pm.top_k            = top_k_override > 0 ? top_k_override : get_i32("posmem.top_k", 4);
    pm.threshold        = std::isfinite(threshold_override) ? threshold_override : get_f32("posmem.threshold", 0.2f);
    pm.sliding          = get_bool("posmem.sliding", false);
    pm.pre_address_norm = get_bool("posmem.pre_address_norm", false);
    pm.scope            = (scope_override && scope_override[0]) ? std::string(scope_override) : get_str("posmem.scope", "default");
    pm.scope_table.clear();
    pm.scope_to_id.clear();
    {
        const int kid = gguf_find_key(g, "posmem.scope_table");
        if (kid >= 0 && gguf_get_kv_type(g, kid) == GGUF_TYPE_ARRAY && gguf_get_arr_type(g, kid) == GGUF_TYPE_STRING) {
            const size_t n = gguf_get_arr_n(g, kid);
            pm.scope_table.reserve(n);
            for (size_t i = 0; i < n; ++i) {
                std::string sc = gguf_get_arr_str(g, kid, i);
                pm.scope_to_id[sc] = (int32_t) pm.scope_table.size();
                pm.scope_table.push_back(std::move(sc));
            }
        }
    }
    if (pm.scope_table.empty()) {
        const std::string fallback_sc = get_str("posmem.scope", pm.scope.empty() ? "default" : pm.scope);
        pm.scope_table.push_back(fallback_sc);
        pm.scope_to_id[fallback_sc] = 0;
    }
    pm.decoder_identity = get_str("posmem.decoder_identity", "");
    pm.cache_identity   = get_str("posmem.cache_identity", "");
    pm.embed_rms_target = get_f32("posmem.embed_rms_target", -1.0f);
    pm.has_usefulness   = get_bool("posmem.has_usefulness", false);

    pm.verifier.enabled          = get_bool("posmem.use_match_verifier", false);
    pm.verifier.trained          = get_bool("posmem.verifier_trained", false);
    pm.verifier.coarse_threshold = get_f32("posmem.verifier_coarse_threshold", 0.35f);
    pm.verifier.proj_dim         = get_i32("posmem.verifier_proj_dim", 16);
    pm.verifier.is_hybrid        = get_str("posmem.verifier_mode", "hybrid") == "hybrid";

    pm.ffn_hyperlora.rank        = get_i32("posmem.ffn_lora_rank", 0);
    pm.ffn_hyperlora.context_dim = get_i32("posmem.ffn_lora_context_dim", 0);
    pm.ffn_hyperlora.active      = pm.ffn_hyperlora.rank > 0;

    std::vector<int32_t> ffn_layer_indices;
    {
        const int kid = gguf_find_key(g, "posmem.ffn_lora_layer_indices");
        if (kid >= 0 && gguf_get_kv_type(g, kid) == GGUF_TYPE_ARRAY) {
            const size_t n = gguf_get_arr_n(g, kid);
            const auto * arr = static_cast<const int32_t *>(gguf_get_arr_data(g, kid));
            ffn_layer_indices.assign(arr, arr + n);
        }
    }

    pm.mtr.active                  = get_bool("posmem.has_memory_token_reader", false);
    pm.mtr.tau                     = get_f32("posmem.mtr.tau", 0.0f);
    pm.mtr.max_consecutive_reads   = get_i32("posmem.mtr.max_consecutive_reads", 16);
    pm.mtr.max_total_reads         = get_i32("posmem.mtr.max_total_reads", 64);
    pm.mtr.memory_trigger_token_id = get_i32("posmem.mtr.memory_trigger_token_id", -1);
    pm.mtr.target_embed_rms        = get_f32("posmem.mtr.target_embed_rms", -1.0f);
    pm.mtr.eps                     = get_f32("posmem.mtr.eps", 1e-6f);

    if (model) {
        pm.hidden_dim = (int32_t) model->hparams.n_embd;
        pm.ff_dim     = (int32_t) model->hparams.n_ff();
        // Find an attention layer for kv_heads / head_dim
        for (uint32_t il = 0; il < model->hparams.n_layer(); ++il) {
            if (model->hparams.n_head_kv(il) > 0) {
                pm.kv_heads = (int32_t) model->hparams.n_head_kv(il);
                pm.head_dim = (int32_t) model->hparams.n_embd_head_k(il);
                break;
            }
        }
        pm.embedding_rms = compute_model_embedding_rms(model);
    }

    // Index all tensors by name
    std::unordered_map<std::string, ggml_tensor *> tensors;
    for (ggml_tensor * cur = ggml_get_first_tensor(ctx_meta.get()); cur; cur = ggml_get_next_tensor(ctx_meta.get(), cur)) {
        tensors[cur->name] = cur;
    }

    auto load_req = [&](const std::string & name, std::vector<float> & dst) -> ggml_tensor * {
        auto it = tensors.find(name);
        if (it == tensors.end()) {
            throw std::runtime_error("Position-Memory GGUF missing required tensor: " + name);
        }
        read_gguf_tensor_f32(g, gfile, it->second, dst);
        return it->second;
    };
    auto load_opt = [&](const std::string & name, std::vector<float> & dst) -> ggml_tensor * {
        auto it = tensors.find(name);
        if (it == tensors.end()) {
            return nullptr;
        }
        read_gguf_tensor_f32(g, gfile, it->second, dst);
        return it->second;
    };

    // Address projection
    ggml_tensor * t_addr = load_req("reader.address.weight", pm.address_w);
    if (pm.hidden_dim <= 0) {
        pm.hidden_dim = (int32_t) t_addr->ne[0];
    }
    pm.key_dim = (int32_t) t_addr->ne[1];
    load_opt("reader.address.bias", pm.address_b);
    load_opt("reader.query_hidden_mean", pm.query_hidden_mean);

    // Layer residual / kv readers
    for (const auto & kv : tensors) {
        const std::string & name = kv.first;
        const bool is_res = name.rfind("reader.residual.", 0) == 0 && name.size() > 23 && name.substr(name.size() - 7) == ".weight";
        const bool is_kv  = name.rfind("reader.kv.", 0)       == 0 && name.size() > 17 && name.substr(name.size() - 7) == ".weight";
        if (!is_res && !is_kv) {
            continue;
        }
        const size_t pfx_len = is_res ? 16 : 10;
        const std::string idx_str = name.substr(pfx_len, name.size() - pfx_len - 7);
        const int32_t il = std::stoi(idx_str);

        llama_pm_layer_reader lr;
        lr.is_residual = is_res;
        lr.is_kv       = is_kv;
        ggml_tensor * tp = kv.second;
        read_gguf_tensor_f32(g, gfile, tp, lr.proj_w);
        if (pm.value_dim <= 0) {
            pm.value_dim = (int32_t) tp->ne[0];
        }
        lr.out_dim = (int32_t) tp->ne[1];
        ggml_tensor * tg = load_req("reader.gates." + idx_str + ".weight", lr.gate_w);
        lr.gate_dim = (int32_t) tg->ne[1];
        load_req("reader.memory_gates." + idx_str + ".weight", lr.memory_gate_w);
        pm.layer_readers[il] = std::move(lr);
    }

    // KB backend: Shared Graded Lattice Memory v4.6 OR legacy flat cosine KB (embedded GGUF / kb.bin)
    const std::string pm_backend = get_str("posmem.backend", "sqlite");
    if (pm_backend == "lattice" || tensors.count("lattice.level_logits")) {
        auto & lat = pm.lattice;
        lat.active               = true;
        lat.key_dim              = get_i32("posmem.lattice.key_dim", pm.key_dim);
        lat.value_dim            = get_i32("posmem.lattice.value_dim", pm.value_dim);
        lat.simplex_dim          = get_i32("posmem.lattice.simplex_dim", 16);
        lat.num_paths            = get_i32("posmem.lattice.num_paths", 8);
        lat.num_levels           = get_i32("posmem.lattice.num_levels", 0);
        lat.router_hidden_dim    = get_i32("posmem.lattice.router_hidden_dim", 0);
        lat.router_num_layers    = get_i32("posmem.lattice.router_num_layers", 1);
        lat.scratchpad_dim       = get_i32("posmem.lattice.scratchpad_dim", 0);
        lat.num_node_facets      = get_i32("posmem.lattice.num_node_facets", 0);
        lat.facet_rank           = get_i32("posmem.lattice.facet_rank", 0);
        lat.num_queries          = std::max(1, get_i32("posmem.lattice.num_queries", 1));
        lat.step_top_k           = get_i32("posmem.lattice.step_top_k", 2);
        lat.alpha                = get_f32("posmem.lattice.alpha", 0.05f);
        lat.router_temp          = get_f32("posmem.lattice.router_temp", 0.5f);
        lat.nav_logit_bound      = get_f32("posmem.lattice.nav_logit_bound", 3.0f);
        lat.early_exit_threshold = get_f32("posmem.lattice.early_exit_threshold", 0.0f);
        lat.min_hit_confidence   = get_f32("posmem.lattice.min_hit_confidence", 1e-4f);
        if (pm.value_dim <= 0) pm.value_dim = lat.value_dim;
        {
            const int kid = gguf_find_key(g, "posmem.lattice.num_records");
            pm.kb_records = (kid >= 0) ? (gguf_get_kv_type(g, kid) == GGUF_TYPE_INT64 ? gguf_get_val_i64(g, kid) : (int64_t) get_i32("posmem.lattice.num_records", 0)) : 0;
        }
        auto read_i32_arr = [&](const char * k, std::vector<int32_t> & out) {
            out.clear();
            const int kid = gguf_find_key(g, k);
            if (kid >= 0 && gguf_get_kv_type(g, kid) == GGUF_TYPE_ARRAY) {
                const size_t n = gguf_get_arr_n(g, kid);
                const auto * arr = static_cast<const int32_t *>(gguf_get_arr_data(g, kid));
                out.assign(arr, arr + n);
            }
        };
        std::vector<int32_t> table_sizes_i32;
        read_i32_arr("posmem.lattice.dyadic_depths", lat.dyadic_depths);
        read_i32_arr("posmem.lattice.level_value_dims", lat.level_value_dims);
        read_i32_arr("posmem.lattice.table_sizes", table_sizes_i32);
        lat.num_levels = (int32_t) lat.dyadic_depths.size();
        if ((int32_t) lat.level_value_dims.size() != lat.num_levels) {
            lat.level_value_dims.assign((size_t) lat.num_levels, lat.value_dim);
        }

        const std::string dt_str = get_str("posmem.lattice.dtype", "float32");
        const llama_pm_lattice_dtype lat_dt =
                (dt_str == "int4") ? LLAMA_PM_LATTICE_I4 :
                (dt_str == "int8") ? LLAMA_PM_LATTICE_I8 : LLAMA_PM_LATTICE_F32;

        // Level scales
        std::vector<float> lvl_logits;
        load_req("lattice.level_logits", lvl_logits);
        lat.level_scales.resize((size_t) lat.num_levels, 1.0f);
        for (int32_t i = 0; i < lat.num_levels && i < (int32_t) lvl_logits.size(); ++i) {
            lat.level_scales[(size_t) i] = 1.0f + 0.5f * std::tanh(lvl_logits[(size_t) i]);
        }

        // Router weights
        load_req("lattice.router.norm.weight", lat.router_norm_w);
        load_req("lattice.router.norm.bias",   lat.router_norm_b);
        ggml_tensor * t_fc1 = load_req("lattice.router.fc1.weight", lat.router_fc1_w);
        if (lat.router_hidden_dim <= 0) lat.router_hidden_dim = (int32_t) t_fc1->ne[1];
        load_req("lattice.router.fc1.bias", lat.router_fc1_b);
        lat.router_res_blocks.clear();
        for (int32_t bi = 0; ; ++bi) {
            const std::string pfx = "lattice.router.res_blocks." + std::to_string(bi) + ".";
            if (!tensors.count(pfx + "norm.weight")) break;
            llama_pm_lattice_resblock blk;
            load_req(pfx + "norm.weight", blk.norm_w);
            load_req(pfx + "norm.bias",   blk.norm_b);
            load_req(pfx + "up.weight",   blk.up_w);
            load_req(pfx + "up.bias",     blk.up_b);
            load_req(pfx + "down.weight", blk.down_w);
            load_req(pfx + "down.bias",   blk.down_b);
            lat.router_res_blocks.push_back(std::move(blk));
        }
        load_req("lattice.router.out_norm.weight", lat.router_out_norm_w);
        load_req("lattice.router.out_norm.bias",   lat.router_out_norm_b);
        load_req("lattice.router.fc2.weight",      lat.router_fc2_w);
        load_req("lattice.router.fc2.bias",        lat.router_fc2_b);
        load_opt("lattice.router.pos_to_step.weight", lat.pos_to_step_w);
        load_opt("lattice.router.nav_to_step.weight", lat.nav_to_step_w);
        load_opt("lattice.router.nav_level_logits",   lat.nav_level_logits);

        // Optional MultiQueryLatticeProjector
        load_opt("lattice.mq.proj.weight", lat.mq_proj_w);

        // Walker weights
        lat.level_read_projs_w.assign((size_t) lat.num_levels, {});
        for (int32_t lvl = 0; lvl < lat.num_levels; ++lvl) {
            load_opt("lattice.walker.level_read_projs." + std::to_string(lvl) + ".weight", lat.level_read_projs_w[(size_t) lvl]);
        }
        ggml_tensor * t_le = load_req("lattice.walker.level_emb", lat.level_emb);
        if (lat.scratchpad_dim <= 0) lat.scratchpad_dim = (int32_t) t_le->ne[0];
        load_req("lattice.walker.q_proj.weight",    lat.q_proj_w);
        load_req("lattice.walker.film_proj.weight", lat.film_proj_w);
        if (tensors.count("lattice.walker.facet_router.weight")) {
            ggml_tensor * t_fr = load_req("lattice.walker.facet_router.weight", lat.facet_router_w);
            ggml_tensor * t_fd = load_req("lattice.walker.facet_down.weight",   lat.facet_down_w);
            load_req("lattice.walker.facet_up.weight", lat.facet_up_w);
            lat.num_node_facets = (int32_t) t_fr->ne[1];
            lat.facet_rank      = (int32_t) (t_fd->ne[1] / std::max(1, lat.num_node_facets));
        }
        load_req("lattice.walker.val_to_scratch.weight", lat.val_to_scratch_w);
        ggml_tensor * t_sgu = load_req("lattice.walker.s_gate_up.weight", lat.s_gate_up_w);
        lat.ffn_h_s = (int32_t) (t_sgu->ne[1] / 2);
        load_req("lattice.walker.s_down.weight",         lat.s_down_w);
        load_req("lattice.walker.scratch_level_logits",  lat.scratch_level_logits);
        load_req("lattice.walker.path_q.weight",         lat.path_q_w);
        load_req("lattice.walker.path_k.weight",         lat.path_k_w);
        load_req("lattice.walker.path_v.weight",         lat.path_v_w);
        load_req("lattice.walker.path_out.weight",       lat.path_out_w);
        load_req("lattice.walker.val_to_target.weight",  lat.val_to_target_w);
        load_req("lattice.walker.target_to_ctx.weight",  lat.target_to_ctx_w);
        ggml_tensor * t_tgu = load_req("lattice.walker.t_gate_up.weight", lat.t_gate_up_w);
        lat.ffn_h_v = (int32_t) (t_tgu->ne[1] / 2);
        load_req("lattice.walker.t_down.weight",         lat.t_down_w);
        load_req("lattice.walker.target_level_logits",   lat.target_level_logits);
        load_req("lattice.walker.depth_gate_proj.weight", lat.depth_gate_proj_w);
        load_req("lattice.walker.erase_proj.weight",      lat.erase_proj_w);
        load_req("lattice.walker.halt_proj.weight",       lat.halt_proj_w);

        auto load_lattice_bank = [&](const std::string & pfx, llama_pm_lattice_bank & bank) {
            bank.levels.resize((size_t) lat.num_levels);
            for (int32_t lvl = 0; lvl < lat.num_levels; ++lvl) {
                auto & ld = bank.levels[(size_t) lvl];
                ld.depth      = lat.dyadic_depths[(size_t) lvl];
                ld.value_dim  = lat.level_value_dims[(size_t) lvl];
                ld.packed_dim = (lat_dt == LLAMA_PM_LATTICE_I4) ? ((ld.value_dim + 1) / 2) : ld.value_dim;
                ld.table_size = (lvl < (int32_t) table_sizes_i32.size()) ? (int64_t) table_sizes_i32[(size_t) lvl] : 0;
                ld.dtype      = lat_dt;

                const std::string lpfx = pfx + ".lvl." + std::to_string(lvl) + ".";
                auto it_idx = tensors.find(lpfx + "indices");
                if (it_idx == tensors.end()) {
                    continue;
                }
                std::vector<int32_t> idx32;
                read_gguf_tensor_i32(g, gfile, it_idx->second, idx32);
                ld.indices.resize(idx32.size());
                for (size_t i = 0; i < idx32.size(); ++i) ld.indices[i] = (int64_t) idx32[i];
                load_req(lpfx + "masses", ld.masses);
                if (lat_dt == LLAMA_PM_LATTICE_F32) {
                    load_req(lpfx + "val_f32", ld.val_f32);
                } else {
                    auto it_vb = tensors.find(lpfx + "val_bytes");
                    if (it_vb == tensors.end()) {
                        throw std::runtime_error("Missing lattice tensor: " + lpfx + "val_bytes");
                    }
                    read_gguf_tensor_u8(g, gfile, it_vb->second, ld.val_bytes);
                    load_req(lpfx + "val_scales", ld.val_scales);
                }
            }
        };

        load_lattice_bank("lattice.main", lat.main_bank);
        {
            const int kid = gguf_find_key(g, "posmem.lattice.scope_bank_names");
            if (kid >= 0 && gguf_get_kv_type(g, kid) == GGUF_TYPE_ARRAY && gguf_get_arr_type(g, kid) == GGUF_TYPE_STRING) {
                const size_t n = gguf_get_arr_n(g, kid);
                for (size_t i = 0; i < n; ++i) {
                    const std::string sc_name = gguf_get_arr_str(g, kid, i);
                    llama_pm_lattice_bank sb;
                    load_lattice_bank("lattice.scope." + std::to_string(i), sb);
                    lat.scope_banks[sc_name] = std::move(sb);
                }
            }
        }
        lat.finalize();
    } else if (tensors.count("kb.keys") && tensors.count("kb.values")) {
        ggml_tensor * tk = load_req("kb.keys", pm.bank_keys);
        ggml_tensor * tv = load_req("kb.values", pm.bank_values);
        pm.kb_records = tk->ne[1];
        if (pm.value_dim <= 0) {
            pm.value_dim = (int32_t) tv->ne[0];
        }
        for (int64_t r = 0; r < pm.kb_records; ++r) {
            float * krow = pm.bank_keys.data() + (size_t) r * (size_t) pm.key_dim;
            l2_normalize_vec(krow, krow, pm.key_dim, 1e-12f);
        }
        if (load_opt("kb.usefulness", pm.bank_usefulness) != nullptr) {
            pm.has_usefulness = true;
        } else {
            pm.bank_usefulness.assign((size_t) pm.kb_records, 1.0f);
            pm.has_usefulness = false;
        }
    } else {
        const fs::path kb_bin_path = dir_path / "kb.bin";
        if (!load_external_kb_bin(kb_bin_path.string(), pm)) {
            fclose(fp);
            throw std::runtime_error("Position-Memory GGUF has no lattice tables, no kb.keys/kb.values, and no kb.bin found at " + kb_bin_path.string());
        }
    }

    // Optional PositionMemoryKVEditor (Channel 2)
    if (get_bool("posmem.has_kv_editor", false) && tensors.count("kv_editor.q_proj.weight")) {
        auto & ke = pm.kv_editor;
        ke.active               = true;
        ke.hidden_dim           = pm.hidden_dim;
        ke.value_dim            = pm.value_dim;
        ke.num_kv_heads         = pm.kv_heads;
        ke.head_dim             = pm.head_dim;
        ke.context_dim          = get_i32("posmem.kv_editor.context_dim", 0);
        ke.num_kv_prefix_tokens = get_i32("posmem.kv_editor.num_kv_prefix_tokens", 0);
        ke.max_slots            = get_i32("posmem.kv_editor.max_slots", 128);
        ke.max_gate_scale       = get_f32("posmem.kv_editor.max_gate_scale", 0.25f);
        ggml_tensor * t_kq = load_req("kv_editor.q_proj.weight", ke.q_proj_w);
        if (ke.context_dim <= 0) ke.context_dim = (int32_t) t_kq->ne[1];
        load_req("kv_editor.k_proj.weight", ke.k_proj_w);
        load_req("kv_editor.v_proj.weight", ke.v_proj_w);
        std::vector<float> sc_v, slot_logits_all, gk_all, gv_all, pslot_all, pgk_all, pgv_all;
        load_req("kv_editor.score_scale", sc_v);
        ke.score_scale = sc_v.empty() ? 1.0f : sc_v[0];
        load_req("kv_editor.slot_attn_logits", slot_logits_all);
        load_req("kv_editor.kv_gate_k", gk_all);
        load_req("kv_editor.kv_gate_v", gv_all);
        const bool has_pref = (ke.num_kv_prefix_tokens > 0) && tensors.count("kv_editor.prefix_queries");
        if (has_pref) {
            load_req("kv_editor.prefix_queries", ke.prefix_queries);
            load_req("kv_editor.prefix_slot_attn_logits", pslot_all);
            load_req("kv_editor.prefix_gate_k", pgk_all);
            load_req("kv_editor.prefix_gate_v", pgv_all);
        }
        std::vector<int32_t> target_layers;
        {
            const int kid = gguf_find_key(g, "posmem.kv_editor.target_layers");
            if (kid >= 0 && gguf_get_kv_type(g, kid) == GGUF_TYPE_ARRAY) {
                const size_t n = gguf_get_arr_n(g, kid);
                const auto * arr = static_cast<const int32_t *>(gguf_get_arr_data(g, kid));
                target_layers.assign(arr, arr + n);
            }
        }
        for (size_t s = 0; s < target_layers.size(); ++s) {
            const int32_t il = target_layers[s];
            llama_pm_kv_editor_layer kl;
            load_req("kv_editor.kv_projs." + std::to_string(il) + ".weight", kl.kv_proj_w);
            kl.slot_attn_logits.assign(
                    slot_logits_all.begin() + (size_t) s * (size_t) ke.max_slots,
                    slot_logits_all.begin() + (size_t) (s + 1) * (size_t) ke.max_slots);
            kl.kv_gate_k = gk_all[s];
            kl.kv_gate_v = gv_all[s];
            if (has_pref && tensors.count("kv_editor.prefix_kv_projs." + std::to_string(il) + ".weight")) {
                kl.has_prefix = true;
                load_req("kv_editor.prefix_kv_projs." + std::to_string(il) + ".weight", kl.prefix_kv_proj_w);
                const size_t p_elems = (size_t) ke.num_kv_prefix_tokens * (size_t) ke.max_slots;
                kl.prefix_slot_attn_logits.assign(
                        pslot_all.begin() + s * p_elems,
                        pslot_all.begin() + (s + 1) * p_elems);
                kl.prefix_gate_k = pgk_all[s];
                kl.prefix_gate_v = pgv_all[s];
            }
            ke.layers[il] = std::move(kl);
        }
    }

    // Optional PositionMemoryControlProjector (Channel 4)
    if (get_bool("posmem.has_control_projector", false) && tensors.count("control_projector.q_proj.weight")) {
        auto & cp = pm.control_projector;
        cp.active         = true;
        cp.hidden_dim     = pm.hidden_dim;
        cp.value_dim      = pm.value_dim;
        cp.context_dim    = get_i32("posmem.control_projector.context_dim", 0);
        cp.max_slots      = get_i32("posmem.control_projector.max_slots", 128);
        cp.max_gate_scale = get_f32("posmem.control_projector.max_gate_scale", 0.25f);
        ggml_tensor * t_cq = load_req("control_projector.q_proj.weight", cp.q_proj_w);
        if (cp.context_dim <= 0) cp.context_dim = (int32_t) t_cq->ne[1];
        load_req("control_projector.k_proj.weight", cp.k_proj_w);
        load_req("control_projector.v_proj.weight", cp.v_proj_w);
        std::vector<float> sc_v, slot_logits_all, cg_all;
        load_req("control_projector.score_scale", sc_v);
        cp.score_scale = sc_v.empty() ? 1.0f : sc_v[0];
        load_req("control_projector.slot_attn_logits", slot_logits_all);
        load_req("control_projector.control_gates", cg_all);
        std::vector<int32_t> target_layers;
        {
            const int kid = gguf_find_key(g, "posmem.control_projector.target_layers");
            if (kid >= 0 && gguf_get_kv_type(g, kid) == GGUF_TYPE_ARRAY) {
                const size_t n = gguf_get_arr_n(g, kid);
                const auto * arr = static_cast<const int32_t *>(gguf_get_arr_data(g, kid));
                target_layers.assign(arr, arr + n);
            }
        }
        for (size_t s = 0; s < target_layers.size(); ++s) {
            const int32_t il = target_layers[s];
            llama_pm_control_projector_layer cl;
            load_req("control_projector.layer_projs." + std::to_string(il) + ".weight", cl.layer_proj_w);
            cl.slot_attn_logits.assign(
                    slot_logits_all.begin() + (size_t) s * (size_t) cp.max_slots,
                    slot_logits_all.begin() + (size_t) (s + 1) * (size_t) cp.max_slots);
            cl.control_gate = cg_all[s];
            cp.layers[il] = std::move(cl);
        }
    }

    // Optional multi-scope per-record scope IDs tensor (legacy single-scope GGUFs default all records to scope 0).
    pm.bank_scope_ids.clear();
    {
        auto it_sc = tensors.find("kb.scope_ids");
        if (it_sc != tensors.end()) {
            read_gguf_tensor_i32(g, gfile, it_sc->second, pm.bank_scope_ids);
        }
        if ((int64_t) pm.bank_scope_ids.size() != pm.kb_records) {
            pm.bank_scope_ids.assign((size_t) pm.kb_records, 0);
        }
    }

    // Optional MatchVerifier
    if (pm.verifier.enabled && tensors.count("reader.match_verifier.head.0.weight")) {
        if (pm.verifier.is_hybrid) {
            ggml_tensor * th = load_req("reader.match_verifier.h_proj.weight", pm.verifier.h_proj_w);
            load_req("reader.match_verifier.k_proj.weight", pm.verifier.k_proj_w);
            pm.verifier.proj_dim = (int32_t) th->ne[1];
        }
        ggml_tensor * t0 = load_req("reader.match_verifier.head.0.weight", pm.verifier.head0_w);
        pm.verifier.in_dim  = (int32_t) t0->ne[0];
        pm.verifier.hid_dim = (int32_t) t0->ne[1];
        load_req("reader.match_verifier.head.0.bias", pm.verifier.head0_b);
        load_req("reader.match_verifier.head.3.weight", pm.verifier.head3_w);
        std::vector<float> b3;
        load_req("reader.match_verifier.head.3.bias", b3);
        pm.verifier.head3_b = b3.empty() ? 0.0f : b3[0];
    } else {
        pm.verifier.enabled = false;
        pm.verifier.trained = false;
    }

    // Optional FFN HyperLoRA
    if (pm.ffn_hyperlora.active && tensors.count("reader.ffn_hyperlora.value_proj.weight")) {
        ggml_tensor * tvp = load_req("reader.ffn_hyperlora.value_proj.weight", pm.ffn_hyperlora.value_proj_w);
        pm.ffn_hyperlora.value_dim   = (int32_t) tvp->ne[0];
        pm.ffn_hyperlora.context_dim = (int32_t) tvp->ne[1];
        pm.ffn_hyperlora.hidden_dim  = pm.hidden_dim;

        std::vector<float> mod_ua, mod_ub, mod_da, mod_db, gate_up, gate_dn;
        ggml_tensor * t_mod = load_req("reader.ffn_hyperlora.rank_mod_up_a", mod_ua);
        load_req("reader.ffn_hyperlora.rank_mod_up_b",   mod_ub);
        load_req("reader.ffn_hyperlora.rank_mod_down_a", mod_da);
        load_req("reader.ffn_hyperlora.rank_mod_down_b", mod_db);
        load_req("reader.ffn_hyperlora.ffn_gate_up",     gate_up);
        load_req("reader.ffn_hyperlora.ffn_gate_down",   gate_dn);

        const int32_t ctx_dim  = (int32_t) t_mod->ne[0];
        const int32_t rank     = (int32_t) t_mod->ne[1];
        const int32_t n_slots  = (int32_t) t_mod->ne[2];
        pm.ffn_hyperlora.rank        = rank;
        pm.ffn_hyperlora.context_dim = ctx_dim;

        if ((int32_t) ffn_layer_indices.size() != n_slots) {
            const int32_t n_layer = model ? (int32_t) model->hparams.n_layer() : (pm.query_layer + n_slots);
            ffn_layer_indices.clear();
            for (int32_t s = 0; s < n_slots; ++s) {
                ffn_layer_indices.push_back(n_layer - n_slots + s);
            }
        }
        const size_t slot_mod_elems = (size_t) rank * (size_t) ctx_dim;
        for (int32_t s = 0; s < n_slots; ++s) {
            const int32_t il = ffn_layer_indices[(size_t) s];
            llama_pm_ffn_hyperlora_layer fl;
            fl.rank_mod_up_a.assign(  mod_ua.begin() + (size_t) s * slot_mod_elems, mod_ua.begin() + (size_t) (s + 1) * slot_mod_elems);
            fl.rank_mod_up_b.assign(  mod_ub.begin() + (size_t) s * slot_mod_elems, mod_ub.begin() + (size_t) (s + 1) * slot_mod_elems);
            fl.rank_mod_down_a.assign(mod_da.begin() + (size_t) s * slot_mod_elems, mod_da.begin() + (size_t) (s + 1) * slot_mod_elems);
            fl.rank_mod_down_b.assign(mod_db.begin() + (size_t) s * slot_mod_elems, mod_db.begin() + (size_t) (s + 1) * slot_mod_elems);
            const std::string sstr = std::to_string(s);
            load_req("reader.ffn_hyperlora.up_a_projs."   + sstr + ".weight", fl.up_a_w);
            ggml_tensor * tub = load_req("reader.ffn_hyperlora.up_b_projs."   + sstr + ".weight", fl.up_b_w);
            load_req("reader.ffn_hyperlora.down_a_projs." + sstr + ".weight", fl.down_a_w);
            load_req("reader.ffn_hyperlora.down_b_projs." + sstr + ".weight", fl.down_b_w);
            pm.ffn_hyperlora.ff_dim = (int32_t) tub->ne[1];
            fl.gate_up   = gate_up[(size_t) s];
            fl.gate_down = gate_dn[(size_t) s];
            pm.ffn_hyperlora.layers[il] = std::move(fl);
        }
    } else {
        pm.ffn_hyperlora.active = false;
        pm.ffn_hyperlora.rank   = 0;
    }

    // Optional FWEM UncertaintyGatedMemoryTokenReader
    if (pm.mtr.active && tensors.count("mtr.uncertainty_gate.weight")) {
        pm.mtr.hidden_dim = pm.hidden_dim;
        pm.mtr.key_dim    = pm.key_dim;
        pm.mtr.value_dim  = pm.value_dim;
        load_req("mtr.uncertainty_gate.weight", pm.mtr.gate_w);
        std::vector<float> gb;
        load_req("mtr.uncertainty_gate.bias", gb);
        pm.mtr.gate_b = gb.empty() ? 0.0f : gb[0];
        load_req("mtr.query_proj.weight", pm.mtr.query_proj_w);
        load_req("mtr.query_proj.bias",   pm.mtr.query_proj_b);
        load_req("mtr.value_in.weight",   pm.mtr.value_in_w);
        ggml_tensor * tmi = load_req("mtr.mem_mlp_in.weight",  pm.mtr.mem_mlp_in_w);
        pm.mtr.memory_mlp_dim = (int32_t) tmi->ne[1];
        load_req("mtr.mem_mlp_out.weight", pm.mtr.mem_mlp_out_w);
    } else {
        pm.mtr.active = false;
    }

    fclose(fp);
    LLAMA_LOG_INFO("%s: loaded Position-Memory '%s' (query_layer=%d, kb_records=%lld, key_dim=%d, value_dim=%d, top_k=%d, threshold=%.4f, ffn_lora_rank=%d, mtr=%s, embd_rms=%.4f)\n",
            __func__, gguf_path.string().c_str(), pm.query_layer, (long long) pm.kb_records,
            pm.key_dim, pm.value_dim, pm.top_k, pm.threshold, pm.ffn_hyperlora.rank,
            pm.mtr.active ? "true" : "false", pm.embedding_rms);
}

llama_position_memory * llama_position_memory_init(
        const llama_model * model,
        const char * path_dir_or_gguf,
        const char * scope,
        int32_t top_k_override,
        float threshold_override) {
    if (!path_dir_or_gguf || !path_dir_or_gguf[0]) {
        return nullptr;
    }
    auto * pm = new llama_position_memory();
    try {
        llama_position_memory_load_impl(model, path_dir_or_gguf, scope, top_k_override, threshold_override, *pm);
        return pm;
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: failed to load Position-Memory from '%s': %s\n", __func__, path_dir_or_gguf, err.what());
        delete pm;
        return nullptr;
    }
}

void llama_position_memory_free(llama_position_memory * pm) {
    delete pm;
}

void llama_position_memory_set_enabled(llama_position_memory * pm, bool enabled) {
    if (pm) {
        pm->enabled.store(enabled, std::memory_order_relaxed);
    }
}

void llama_position_memory_get_info(const llama_position_memory * pm, llama_position_memory_info * out) {
    if (!out) return;
    if (!pm) {
        std::memset(out, 0, sizeof(*out));
        return;
    }
    pm->fill_info(out);
}

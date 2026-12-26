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
        const std::vector<uint8_t> * allowed_scopes) const {
    std::fill(out_value, out_value + value_dim, 0.0f);
    if (out_hit) {
        *out_hit = false;
    }
    if (kb_records <= 0 || top_k <= 0) {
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

    const bool global_on = enabled.load(std::memory_order_relaxed);
    if (!global_on) {
        std::fill(out_retrieved + (size_t) t0 * (size_t) value_dim,
                  out_retrieved + (size_t) t1 * (size_t) value_dim, 0.0f);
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
        float * dst = out_retrieved + (size_t) t * (size_t) value_dim;
        if (!tok_enabled) {
            std::fill(dst, dst + value_dim, 0.0f);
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
        const bool has_scope_filter = resolve_scope_mask(eff_scope, allowed_scopes);
        lookup_single(q_norm.data(), h_row, dst, &hit, has_scope_filter ? &allowed_scopes : nullptr);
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
        const float * v = retrieved + (size_t) t * (size_t) value_dim;
        float * z       = out_z     + (size_t) t * (size_t) ctx_dim;
        soft_rms_bound_vec(v, v_bound.data(), value_dim);
        linear_f32(ffn_hyperlora.value_proj_w.data(), nullptr, v_bound.data(), z, ctx_dim, value_dim);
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
        const float * v_row = retrieved + (size_t) t * (size_t) value_dim;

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
        const int32_t * meta,
        int64_t n_tokens,
        int ith,
        int nth,
        float * out_kv_edit) const {
    const int32_t kv_dim = 2 * kv_heads * head_dim;
    const int64_t t0 = (n_tokens * ith) / nth;
    const int64_t t1 = (n_tokens * (ith + 1)) / nth;
    if (t0 >= t1) {
        return;
    }
    const auto it = layer_readers.find(il);
    if (!enabled.load(std::memory_order_relaxed) || it == layer_readers.end() || !it->second.is_kv) {
        std::fill(out_kv_edit + (size_t) t0 * (size_t) kv_dim,
                  out_kv_edit + (size_t) t1 * (size_t) kv_dim, 0.0f);
        return;
    }

    const auto & lr = it->second;
    const float inv_sqrt_d = 1.0f / std::sqrt((float) hidden_dim);
    const float inv_sqrt_g = 1.0f / std::sqrt((float) lr.gate_dim);

    std::vector<float> hn((size_t) hidden_dim);
    std::vector<float> ctx_g((size_t) lr.gate_dim);
    std::vector<float> mem_g((size_t) lr.gate_dim);
    std::vector<float> v_bound((size_t) value_dim);
    std::vector<float> proj((size_t) kv_dim);

    for (int64_t t = t0; t < t1; ++t) {
        float * dst = out_kv_edit + (size_t) t * (size_t) kv_dim;
        if (!meta[4 * t + 1]) {
            std::fill(dst, dst + kv_dim, 0.0f);
            continue;
        }
        const float * h_row = hidden    + (size_t) t * (size_t) hidden_dim;
        const float * v_row = retrieved + (size_t) t * (size_t) value_dim;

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

        linear_f32(lr.proj_w.data(), nullptr, v_bound.data(), proj.data(), kv_dim, value_dim);
        for (int32_t d = 0; d < kv_dim; ++d) {
            dst[d] = weight * proj[d];
        }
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
        const bool has_scope_filter = resolve_scope_mask(eff_scope, allowed_scopes);
        // Post-final_norm h_final lives in a different space than query_layer MatchVerifier;
        // pass nullptr for hidden so lookup uses cosine-threshold matching (exact 4-engine parity).
        lookup_single(q_norm.data(), nullptr, retrieved.data(), &hit, has_scope_filter ? &allowed_scopes : nullptr);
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
    const ggml_tensor * retrieved = dst->src[0]; // F32 [value_dim, n_tokens]
    ctx->pm->encode_ffn_context(
            static_cast<const float *>(retrieved->data),
            retrieved->ne[1],
            ith, nth,
            static_cast<float *>(dst->data));
}

void llama_pm_custom_layer_residual(struct ggml_tensor * dst, int ith, int nth, void * userdata) {
    auto * ctx = static_cast<llama_pm_op_ctx *>(userdata);
    const ggml_tensor * hidden    = dst->src[0]; // F32 [hidden_dim, n_tokens]
    const ggml_tensor * retrieved = dst->src[1]; // F32 [value_dim, n_tokens]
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
    const ggml_tensor * hidden    = dst->src[0]; // F32 [hidden_dim, n_tokens]
    const ggml_tensor * retrieved = dst->src[1]; // F32 [value_dim, n_tokens]
    const ggml_tensor * meta      = dst->src[2]; // I32 [4, n_tokens]
    ctx->pm->apply_layer_kv(
            ctx->il,
            static_cast<const float *>(hidden->data),
            static_cast<const float *>(retrieved->data),
            static_cast<const int32_t *>(meta->data),
            hidden->ne[1],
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

    // KB tensors (embedded in GGUF or external kb.bin)
    if (tensors.count("kb.keys") && tensors.count("kb.values")) {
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
            throw std::runtime_error("Position-Memory GGUF has no embedded kb.keys/kb.values and no kb.bin found at " + kb_bin_path.string());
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

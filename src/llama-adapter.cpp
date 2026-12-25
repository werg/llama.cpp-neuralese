#include "llama-adapter.h"

#include "llama-impl.h"
#include "llama-mmap.h"
#include "llama-model.h"

#include <algorithm>
#include <cassert>
#include <cerrno>
#include <cctype>
#include <cmath>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>

// vec

ggml_tensor * llama_adapter_cvec::tensor_for(int il) const {
    if (il < 0 || il < layer_start || il > layer_end || (size_t) il >= tensors.size()) {
        return nullptr;
    }

    return tensors[il];
}

ggml_tensor * llama_adapter_cvec::apply_to(ggml_context * ctx, ggml_tensor * cur, int  il) const {
    ggml_tensor * layer_dir = tensor_for(il);
    if (layer_dir != nullptr) {
        cur = ggml_add(ctx, cur, layer_dir);
    }

    return cur;
}

bool llama_adapter_cvec::init(const llama_model & model) {
    const auto & hparams = model.hparams;

    GGML_ASSERT(tensors.empty());
    GGML_ASSERT(ctxs.empty());
    GGML_ASSERT(bufs.empty());

    // create a context for each buffer type
    std::map<ggml_backend_buffer_type_t, ggml_context *> ctx_map;
    auto ctx_for_buft = [&](ggml_backend_buffer_type_t buft) -> ggml_context * {
        auto it = ctx_map.find(buft);
        if (it == ctx_map.end()) {
            ggml_init_params params = {
                /*.mem_size   =*/ hparams.n_layer()*ggml_tensor_overhead(),
                /*.mem_buffer =*/ NULL,
                /*.no_alloc   =*/ true,
            };

            ggml_context * ctx = ggml_init(params);
            if (!ctx) {
                return nullptr;
            }

            ctx_map[buft] = ctx;
            ctxs.emplace_back(ctx);

            return ctx;
        }

        return it->second;
    };

    // make tensors
    tensors.reserve(hparams.n_layer());
    tensors.push_back(nullptr); // there's never a tensor for layer 0
    for (size_t il = 1; il < hparams.n_layer(); il++) {
        ggml_backend_buffer_type_t buft = model.select_buft(il);
        ggml_context * ctx = ctx_for_buft(buft);
        if (!ctx) {
            LLAMA_LOG_ERROR("%s: failed to allocate context for control vector\n", __func__);
            return false;
        }
        ggml_tensor * tensor = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, hparams.n_embd);
        tensors.push_back(tensor);
    }

    // allocate tensors / buffers and zero
    bufs.reserve(ctx_map.size());
    for (auto it : ctx_map) {
        ggml_backend_buffer_type_t buft = it.first;
        ggml_context * ctx = it.second;
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
        if (!buf) {
            LLAMA_LOG_ERROR("%s: failed to allocate buffer for control vector\n", __func__);
            return false;
        }
        ggml_backend_buffer_clear(buf, 0);
        bufs.emplace_back(buf);
    }

    return true;
}

bool llama_adapter_cvec::apply(
        const llama_model & model,
        const float * data,
        size_t len,
        int32_t n_embd,
        int32_t il_start,
        int32_t il_end) {
    const auto & hparams = model.hparams;

    if (data == nullptr) {
        // disable the current control vector (but leave allocated for later)
        layer_start = -1;
        layer_end   = -1;
        return true;
    }

    if (n_embd != (int) hparams.n_embd) {
        LLAMA_LOG_ERROR("%s: control vector n_embd does not match model\n", __func__);
        return false;
    }

    if (tensors.empty()) {
        if (!init(model)) {
            return false;
        }
    }

    layer_start = il_start;
    layer_end   = il_end;

    for (size_t il = 1; il < hparams.n_layer(); il++) {
        assert(tensors[il] != nullptr);

        const size_t off = n_embd * (il - 1); // buffer doesn't have data for layer 0, since it's never present
        if (off + n_embd <= len) {
            ggml_backend_tensor_set(tensors[il], data + off, 0, n_embd * ggml_element_size(tensors[il]));
        }
    }

    return true;
}

// lora

llama_adapter_lora_weight * llama_adapter_lora::get_weight(ggml_tensor * w) {
    const std::string name(w->name);

    const auto pos = ab_map.find(name);
    if (pos != ab_map.end()) {
        return &pos->second;
    }

    return nullptr;
}

const llama_adapter_lora_weight * llama_adapter_lora::get_weight(const std::string & name) const {
    const auto pos = ab_map.find(name);
    if (pos != ab_map.end()) {
        return &pos->second;
    }

    return nullptr;
}

static void llama_adapter_lora_init_impl(llama_model & model, FILE * file, llama_adapter_lora & adapter) {
    ggml_context * ctx_init;
    gguf_init_params meta_gguf_params = {
        /* .no_alloc = */ true,
        /* .ctx      = */ &ctx_init,
    };

    gguf_context_ptr ctx_gguf { gguf_init_from_file_ptr(file, meta_gguf_params) };
    if (!ctx_gguf) {
        throw std::runtime_error("failed to load lora adapter from file");
    }

    ggml_context_ptr ctx { ctx_init };

    // must come after gguf_init_from_file_ptr, the llama_file constructor moves the file position
    llama_file gguf_file(file);

    // check metadata
    {
        const gguf_context * gguf_ctx = ctx_gguf.get();

        LLAMA_LOG_INFO("%s: Dumping metadata keys/values.\n", __func__);

        // get metadata as string
        for (int i = 0; i < gguf_get_n_kv(gguf_ctx); i++) {
            gguf_type type = gguf_get_kv_type(gguf_ctx, i);
            const std::string type_name =
                type == GGUF_TYPE_ARRAY
                ? format("%s[%s,%zu]", gguf_type_name(type), gguf_type_name(gguf_get_arr_type(gguf_ctx, i)), gguf_get_arr_n(gguf_ctx, i))
                : gguf_type_name(type);
            const char * name = gguf_get_key(gguf_ctx, i);
            const size_t MAX_VALUE_LEN = 40;
            const std::string value = gguf_kv_to_str(gguf_ctx, i, MAX_VALUE_LEN);

            if (type != GGUF_TYPE_ARRAY) {
                adapter.gguf_kv.emplace(name, value);
            }

            std::string print_value = value.size() > MAX_VALUE_LEN ? format("%s...", value.substr(0, MAX_VALUE_LEN - 3).c_str()) : value;
            replace_all(print_value, "\n", "\\n");

            LLAMA_LOG_INFO("%s: - kv %3d: %42s %-16s = %s\n", __func__, i, name, type_name.c_str(), print_value.c_str());
        }

        auto get_kv_str = [&](const std::string & key) -> std::string {
            int id = gguf_find_key(gguf_ctx, key.c_str());
            return id < 0 ? "" : std::string(gguf_get_val_str(gguf_ctx, id));
        };
        auto get_kv_f32 = [&](const std::string & key) -> float {
            int id = gguf_find_key(gguf_ctx, key.c_str());
            return id < 0 ? 0.0f : gguf_get_val_f32(gguf_ctx, id);
        };
        LLM_KV llm_kv = LLM_KV(LLM_ARCH_UNKNOWN);

        auto general_type = get_kv_str(llm_kv(LLM_KV_GENERAL_TYPE));
        if (general_type != "adapter") {
            throw std::runtime_error("expect general.type to be 'adapter', but got: " + general_type);
        }

        auto general_arch_str = get_kv_str(llm_kv(LLM_KV_GENERAL_ARCHITECTURE));
        auto general_arch = llm_arch_from_string(general_arch_str);
        if (general_arch != model.arch) {
            throw std::runtime_error("model arch and LoRA arch mismatch");
        }

        auto adapter_type = get_kv_str(llm_kv(LLM_KV_ADAPTER_TYPE));
        if (adapter_type != "lora" && adapter_type != "shared_basis") {
            throw std::runtime_error("expect adapter.type to be 'lora' or 'shared_basis', but got: " + adapter_type);
        }
        adapter.is_shared_basis = (adapter_type == "shared_basis");
        adapter.shared_basis_content_sha256 = get_kv_str("adapter.shared_basis.content_sha256");
        if (adapter.shared_basis_content_sha256.empty()) {
            adapter.shared_basis_content_sha256 = get_kv_str("basis_content_sha256");
        }

        adapter.alpha = get_kv_f32(llm_kv(LLM_KV_ADAPTER_LORA_ALPHA));

        // parse alora invocation sequence vector
        const auto & key = llm_kv(LLM_KV_ADAPTER_ALORA_INVOCATION_TOKENS);
        const int kid = gguf_find_key(ctx_gguf.get(), key.c_str());
        if (kid >= 0) {
            if (gguf_get_kv_type(ctx_gguf.get(), kid) != GGUF_TYPE_ARRAY) {
                throw std::runtime_error("invalid gguf type for " + key);
            }
            const auto arr_type = gguf_get_arr_type(ctx_gguf.get(), kid);
            if (arr_type != GGUF_TYPE_UINT32) {
                throw std::runtime_error("invalid gguf element type for " + key);
            }
            const size_t seq_len = gguf_get_arr_n(ctx_gguf.get(), kid);
            const void * data = gguf_get_arr_data(ctx_gguf.get(), kid);
            adapter.alora_invocation_tokens.resize(seq_len);
            std::copy(
                (const llama_token *)data,
                (const llama_token *)data + seq_len,
                adapter.alora_invocation_tokens.begin());
        }
    }

    int n_tensors = gguf_get_n_tensors(ctx_gguf.get());

    // contexts for each buffer type
    std::map<ggml_backend_buffer_type_t, ggml_context *> ctx_map;
    auto ctx_for_buft = [&](ggml_backend_buffer_type_t buft) -> ggml_context * {
        auto it = ctx_map.find(buft);
        if (it == ctx_map.end()) {
            // add a new context
            ggml_init_params params = {
                /*.mem_size   =*/ n_tensors*ggml_tensor_overhead(),
                /*.mem_buffer =*/ NULL,
                /*.no_alloc   =*/ true,
            };
            ggml_context * buft_ctx = ggml_init(params);
            if (!buft_ctx) {
                return nullptr;
            }
            ctx_map[buft] = buft_ctx;
            adapter.ctxs.emplace_back(buft_ctx);
            return buft_ctx;
        };
        return it->second;
    };

    // bundle lora_a and lora_b into pairs
    std::map<std::string, llama_adapter_lora_weight> ab_map;
    auto str_endswith = [](const std::string & str, const std::string & suffix) {
        return str.size() >= suffix.size() && str.compare(str.size()-suffix.size(), suffix.size(), suffix) == 0;
    };

    for (ggml_tensor * cur = ggml_get_first_tensor(ctx.get()); cur; cur = ggml_get_next_tensor(ctx.get(), cur)) {
        std::string name(cur->name);
        if (str_endswith(name, ".lora_a")) {
            replace_all(name, ".lora_a", "");
            if (ab_map.find(name) == ab_map.end()) {
                ab_map[name] = llama_adapter_lora_weight(cur, nullptr);
            } else {
                ab_map[name].a = cur;
            }
        } else if (str_endswith(name, ".lora_b")) {
            replace_all(name, ".lora_b", "");
            if (ab_map.find(name) == ab_map.end()) {
                ab_map[name] = llama_adapter_lora_weight(nullptr, cur);
            } else {
                ab_map[name].b = cur;
            }
        } else if (str_endswith(name, ".lora_c")) {
            replace_all(name, ".lora_c", "");
            adapter.is_shared_basis = true;
            if (ab_map.find(name) == ab_map.end()) {
                ab_map[name] = llama_adapter_lora_weight(nullptr, nullptr, cur);
            } else {
                ab_map[name].c = cur;
            }
        } else if (str_endswith(name, "_norm.weight")) {
            // TODO: add support for norm vector
            // for now, we don't really care because most adapters still work fine without it
            continue;
        } else {
            throw std::runtime_error("LoRA tensor '" + name + "' has unexpected suffix");
        }
    }

    // get extra buffer types of the CPU
    // TODO: a more general solution for non-CPU extra buft should be implemented in the future
    //       ref: https://github.com/ggml-org/llama.cpp/pull/12593#pullrequestreview-2718659948
    std::vector<ggml_backend_buffer_type_t> buft_extra;
    {
        auto * cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        if (!cpu_dev) {
            throw std::runtime_error(format("%s: no CPU backend found", __func__));
        }
        auto * cpu_reg = ggml_backend_dev_backend_reg(cpu_dev);

        auto ggml_backend_dev_get_extra_bufts_fn = (ggml_backend_dev_get_extra_bufts_t)
            ggml_backend_reg_get_proc_address(cpu_reg, "ggml_backend_dev_get_extra_bufts");

        if (ggml_backend_dev_get_extra_bufts_fn) {
            ggml_backend_buffer_type_t * extra_bufts = ggml_backend_dev_get_extra_bufts_fn(cpu_dev);
            while (extra_bufts && *extra_bufts) {
                buft_extra.emplace_back(*extra_bufts);
                ++extra_bufts;
            }
        }
    }

    // add tensors
    for (auto & it : ab_map) {
        const std::string & name = it.first;
        llama_adapter_lora_weight & w = it.second;
        bool is_token_embd = str_endswith(name, "token_embd.weight");

        if (!w.a || !w.b) {
            throw std::runtime_error("LoRA tensor pair for '" + name + "' is missing one component");
        }

        // device buft and device ctx
        const auto * model_tensor = model.get_tensor(name.c_str());
        if (!model_tensor) {
            throw std::runtime_error("LoRA tensor '" + name + "' does not exist in base model (hint: maybe wrong base model?)");
        }
        // build_lora_mm feeds a folded weight's LoRA delta the primal input, so folded matmul weights are fine;
        // a latent lookup table (token_embd, also the head when the output is tied) stores rotated rows, refuse it
        if (model.hdmd.inverse_blocks.count(name)) {
            throw std::runtime_error("LoRA tensor '" + name + "' targets a prism.hadamard latent lookup table, which is not supported");
        }

        auto * buft = ggml_backend_buffer_get_type(model_tensor->buffer);

        // do not load loras to extra buffer types (i.e. bufts for repacking) -> use the CPU in that case
        for (auto & ex : buft_extra) {
            if (ex == buft) {
                LLAMA_LOG_WARN("%s: lora for '%s' cannot use buft '%s', fallback to CPU\n", __func__, model_tensor->name, ggml_backend_buft_name(buft));

                auto * cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
                if (!cpu_dev) {
                    throw std::runtime_error(format("%s: no CPU backend found", __func__));
                }
                buft = ggml_backend_dev_buffer_type(cpu_dev);

                break;
            }
        }

        LLAMA_LOG_DEBUG("%s: lora for '%s' -> '%s'\n", __func__, model_tensor->name, ggml_backend_buft_name(buft));

        ggml_context * dev_ctx = ctx_for_buft(buft);
        // validate tensor shape
        if (is_token_embd) {
            // expect B to be non-transposed, A and B are flipped; see llm_build_inp_embd()
            if (model_tensor->ne[0] != w.b->ne[1] || model_tensor->ne[1] != w.a->ne[1]) {
                throw std::runtime_error("tensor '" + name + "' has incorrect shape (hint: maybe wrong base model?)");
            }
        } else {
            if (model_tensor->ne[0] != w.a->ne[0] || model_tensor->ne[1] != w.b->ne[1]) {
                throw std::runtime_error("tensor '" + name + "' has incorrect shape (hint: maybe wrong base model?)");
            }
            if (!adapter.is_shared_basis && w.a->ne[1] != w.b->ne[0]) {
                throw std::runtime_error("lora_a tensor is not transposed (hint: adapter from \"finetune\" example is no longer supported)");
            }
            if (w.c != nullptr && (w.c->ne[0] != w.a->ne[1] || w.c->ne[1] != w.b->ne[0])) {
                throw std::runtime_error("lora_c tensor for '" + name + "' has incompatible core shape");
            }
        }

        // save tensor to adapter
        ggml_tensor * tensor_a = ggml_dup_tensor(dev_ctx, w.a);
        ggml_tensor * tensor_b = ggml_dup_tensor(dev_ctx, w.b);
        ggml_tensor * tensor_c = w.c ? ggml_dup_tensor(dev_ctx, w.c) : nullptr;
        ggml_set_name(tensor_a, w.a->name);
        ggml_set_name(tensor_b, w.b->name);
        if (tensor_c) {
            ggml_set_name(tensor_c, w.c->name);
        }
        adapter.ab_map[name] = llama_adapter_lora_weight(tensor_a, tensor_b, tensor_c);
    }

    // allocate tensors / buffers and zero
    {
        adapter.ctxs.reserve(ctx_map.size());
        adapter.bufs.reserve(ctx_map.size());
        for (auto & it : ctx_map) {
            ggml_backend_buffer_type_t buft = it.first;
            ggml_context * ctx_dev = it.second;
            ggml_backend_buffer_ptr buf { ggml_backend_alloc_ctx_tensors_from_buft(ctx_dev, buft) };
            if (!buf) {
                throw std::runtime_error("failed to allocate buffer for lora adapter\n");
            }
            LLAMA_LOG_INFO("%s: %10s LoRA buffer size = %8.2f MiB\n", __func__, ggml_backend_buffer_name(buf.get()), ggml_backend_buffer_get_size(buf.get())/1024.0/1024.0);
            adapter.bufs.emplace_back(std::move(buf));
        }
    }

    // set tensor data
    {
        std::vector<uint8_t> read_buf;
        auto set_tensor = [&](ggml_tensor * orig, ggml_tensor * dev) {
            const size_t offs = gguf_get_data_offset(ctx_gguf.get()) + gguf_get_tensor_offset(ctx_gguf.get(), gguf_find_tensor(ctx_gguf.get(), orig->name));
            const size_t size = ggml_nbytes(orig);
            if (offs + size < offs || offs + size > gguf_file.size()) {
                throw std::runtime_error(format("LoRA tensor '%s' data is not within the file bounds, file is corrupted or incomplete", orig->name));
            }
            read_buf.resize(size);
            gguf_file.seek(offs, SEEK_SET);
            gguf_file.read_raw(read_buf.data(), size);
            ggml_backend_tensor_set(dev, read_buf.data(), 0, size);
        };
        for (auto & it : adapter.ab_map) {
            auto orig = ab_map[it.first];
            auto & dev = it.second;
            set_tensor(orig.a, dev.a);
            set_tensor(orig.b, dev.b);
            if (orig.c && dev.c) {
                set_tensor(orig.c, dev.c);
                const int64_t nelem = ggml_nelements(orig.c);
                dev.c_host.resize((size_t) nelem);
                if (orig.c->type == GGML_TYPE_F32) {
                    std::memcpy(dev.c_host.data(), read_buf.data(), (size_t) nelem * sizeof(float));
                } else {
                    const auto * traits = ggml_get_type_traits(orig.c->type);
                    if (traits && traits->to_float) {
                        traits->to_float(read_buf.data(), dev.c_host.data(), nelem);
                    }
                }
            }
        }
    }

    // register adapter with model
    model.loras.insert(&adapter);

    LLAMA_LOG_INFO("%s: loaded %zu tensors from lora file\n", __func__, adapter.ab_map.size()*2);
}

llama_adapter_lora * llama_adapter_lora_init(llama_model * model, const char * path_lora) {
    LLAMA_LOG_INFO("%s: loading lora adapter from '%s' ...\n", __func__, path_lora);

    FILE * file = ggml_fopen(path_lora, "rb");
    if (!file) {
        LLAMA_LOG_ERROR("%s: failed to open '%s': %s\n", __func__, path_lora, strerror(errno));
        return nullptr;
    }

    llama_adapter_lora * adapter = llama_adapter_lora_init_from_file_ptr(model, file);
    fclose(file);

    return adapter;
}

llama_adapter_lora * llama_adapter_lora_init_from_file_ptr(llama_model * model, FILE * file) {
    if (!file) {
        LLAMA_LOG_ERROR("%s: file is NULL\n", __func__);
        return nullptr;
    }

    llama_adapter_lora * adapter = new llama_adapter_lora(model);

    try {
        llama_adapter_lora_init_impl(*model, file, *adapter);
        return adapter;
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: failed to apply lora adapter: %s\n", __func__, err.what());

        delete adapter;
    }

    return nullptr;
}

int32_t llama_adapter_meta_val_str(const llama_adapter_lora * adapter, const char * key, char * buf, size_t buf_size) {
    const auto & it = adapter->gguf_kv.find(key);
    if (it == adapter->gguf_kv.end()) {
        if (buf_size > 0) {
            buf[0] = '\0';
        }
        return -1;
    }
    return snprintf(buf, buf_size, "%s", it->second.c_str());
}

int32_t llama_adapter_meta_count(const llama_adapter_lora * adapter) {
    return (int)adapter->gguf_kv.size();
}

int32_t llama_adapter_meta_key_by_index(const llama_adapter_lora * adapter, int i, char * buf, size_t buf_size) {
    if (i < 0 || i >= (int)adapter->gguf_kv.size()) {
        if (buf_size > 0) {
            buf[0] = '\0';
        }
        return -1;
    }
    auto it = adapter->gguf_kv.begin();
    std::advance(it, i);
    return snprintf(buf, buf_size, "%s", it->first.c_str());
}

int32_t llama_adapter_meta_val_str_by_index(const llama_adapter_lora * adapter, int32_t i, char * buf, size_t buf_size) {
    if (i < 0 || i >= (int)adapter->gguf_kv.size()) {
        if (buf_size > 0) {
            buf[0] = '\0';
        }
        return -1;
    }
    auto it = adapter->gguf_kv.begin();
    std::advance(it, i);
    return snprintf(buf, buf_size, "%s", it->second.c_str());
}

void llama_adapter_lora_free(llama_adapter_lora * adapter) {
    if (adapter == nullptr) {
        return;
    }

    if (adapter->model != nullptr) {
        adapter->model->loras.erase(adapter);
        adapter->model = nullptr;
    }

    delete adapter;
}

uint64_t llama_adapter_get_alora_n_invocation_tokens(const struct llama_adapter_lora * adapter) {
    if (!adapter) {
        return 0;
    }
    return adapter->alora_invocation_tokens.size();
}

const llama_token * llama_adapter_get_alora_invocation_tokens(const llama_adapter_lora * adapter) {
    GGML_ASSERT(adapter);
    return adapter->alora_invocation_tokens.data();
}

//
// Shared-Basis LoRA core loader (GGUF & safetensors)
//

bool llama_adapter_lora_is_shared_basis(const struct llama_adapter_lora * adapter) {
    return adapter != nullptr && adapter->is_shared_basis;
}

namespace {

struct st_tensor_entry {
    std::string dtype;
    std::vector<int64_t> shape;
    uint64_t off_begin = 0;
    uint64_t off_end   = 0;
};

struct mini_json_reader {
    const char * s;
    size_t n;
    size_t pos = 0;

    void skip_ws() {
        while (pos < n && (s[pos] == ' ' || s[pos] == '\t' || s[pos] == '\r' || s[pos] == '\n')) {
            ++pos;
        }
    }

    char peek() {
        skip_ws();
        return pos < n ? s[pos] : '\0';
    }

    void expect(char c) {
        skip_ws();
        if (pos >= n || s[pos] != c) {
            throw std::runtime_error(std::string("safetensors header: expected '") + c + "'");
        }
        ++pos;
    }

    std::string parse_string() {
        expect('"');
        std::string out;
        while (pos < n && s[pos] != '"') {
            if (s[pos] == '\\') {
                ++pos;
                if (pos >= n) throw std::runtime_error("safetensors header: unterminated escape");
                switch (s[pos]) {
                    case '"':  out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/':  out.push_back('/'); break;
                    case 'n':  out.push_back('\n'); break;
                    case 'r':  out.push_back('\r'); break;
                    case 't':  out.push_back('\t'); break;
                    case 'u':
                        if (pos + 4 >= n) throw std::runtime_error("safetensors header: bad \\u escape");
                        pos += 4;
                        out.push_back('?');
                        break;
                    default: out.push_back(s[pos]); break;
                }
                ++pos;
            } else {
                out.push_back(s[pos++]);
            }
        }
        expect('"');
        return out;
    }

    uint64_t parse_u64() {
        skip_ws();
        if (pos >= n || !std::isdigit((unsigned char) s[pos])) {
            throw std::runtime_error("safetensors header: expected integer");
        }
        uint64_t v = 0;
        while (pos < n && std::isdigit((unsigned char) s[pos])) {
            v = v * 10 + (uint64_t) (s[pos++] - '0');
        }
        return v;
    }

    void skip_value() {
        char c = peek();
        if (c == '"') {
            parse_string();
        } else if (c == '{') {
            expect('{');
            if (peek() != '}') {
                for (;;) {
                    parse_string();
                    expect(':');
                    skip_value();
                    if (peek() == ',') { expect(','); continue; }
                    break;
                }
            }
            expect('}');
        } else if (c == '[') {
            expect('[');
            if (peek() != ']') {
                for (;;) {
                    skip_value();
                    if (peek() == ',') { expect(','); continue; }
                    break;
                }
            }
            expect(']');
        } else {
            while (pos < n && s[pos] != ',' && s[pos] != '}' && s[pos] != ']' && !std::isspace((unsigned char) s[pos])) {
                ++pos;
            }
        }
    }

    std::unordered_map<std::string, st_tensor_entry> parse_header(
            std::unordered_map<std::string, std::string> * out_metadata = nullptr) {
        std::unordered_map<std::string, st_tensor_entry> out;
        expect('{');
        if (peek() == '}') {
            expect('}');
            return out;
        }
        for (;;) {
            std::string key = parse_string();
            expect(':');
            if (key == "__metadata__") {
                if (out_metadata && peek() == '{') {
                    expect('{');
                    if (peek() != '}') {
                        for (;;) {
                            std::string mk = parse_string();
                            expect(':');
                            if (peek() == '"') {
                                (*out_metadata)[mk] = parse_string();
                            } else {
                                skip_value();
                            }
                            if (peek() == ',') { expect(','); continue; }
                            break;
                        }
                    }
                    expect('}');
                } else {
                    skip_value();
                }
            } else {
                st_tensor_entry entry;
                expect('{');
                if (peek() != '}') {
                    for (;;) {
                        std::string f = parse_string();
                        expect(':');
                        if (f == "dtype") {
                            entry.dtype = parse_string();
                        } else if (f == "shape") {
                            expect('[');
                            if (peek() != ']') {
                                for (;;) {
                                    entry.shape.push_back((int64_t) parse_u64());
                                    if (peek() == ',') { expect(','); continue; }
                                    break;
                                }
                            }
                            expect(']');
                        } else if (f == "data_offsets") {
                            expect('[');
                            entry.off_begin = parse_u64();
                            expect(',');
                            entry.off_end = parse_u64();
                            expect(']');
                        } else {
                            skip_value();
                        }
                        if (peek() == ',') { expect(','); continue; }
                        break;
                    }
                }
                expect('}');
                out.emplace(std::move(key), std::move(entry));
            }
            if (peek() == ',') { expect(','); continue; }
            break;
        }
        expect('}');
        return out;
    }
};

static std::vector<float> decode_st_floats(const uint8_t * ptr, size_t nbytes, const std::string & dtype) {
    if (dtype == "F32") {
        if (nbytes % 4 != 0) throw std::runtime_error("safetensors F32 misaligned");
        std::vector<float> out(nbytes / 4);
        std::memcpy(out.data(), ptr, nbytes);
        return out;
    }
    if (dtype == "F16") {
        if (nbytes % 2 != 0) throw std::runtime_error("safetensors F16 misaligned");
        const size_t n = nbytes / 2;
        std::vector<float> out(n);
        const auto * src = reinterpret_cast<const ggml_fp16_t *>(ptr);
        for (size_t i = 0; i < n; ++i) {
            out[i] = ggml_fp16_to_fp32(src[i]);
        }
        return out;
    }
    if (dtype == "BF16") {
        if (nbytes % 2 != 0) throw std::runtime_error("safetensors BF16 misaligned");
        const size_t n = nbytes / 2;
        std::vector<float> out(n);
        for (size_t i = 0; i < n; ++i) {
            uint16_t b16 = 0;
            std::memcpy(&b16, ptr + 2 * i, 2);
            uint32_t u32 = ((uint32_t) b16) << 16;
            std::memcpy(&out[i], &u32, 4);
        }
        return out;
    }
    throw std::runtime_error("shared-basis core: unsupported safetensors dtype '" + dtype + "'");
}

static bool str_ends_with(const std::string & s, const std::string & suf) {
    return s.size() >= suf.size() && s.compare(s.size() - suf.size(), suf.size(), suf) == 0;
}

static std::string strip_core_suffix(std::string name) {
    if (str_ends_with(name, ".lora_c")) {
        name.resize(name.size() - 7);
    } else if (str_ends_with(name, ".C")) {
        name.resize(name.size() - 2);
    }
    return name;
}

static std::string map_hf_to_gguf_target(const std::string & raw) {
    std::string s = raw;
    if (s.rfind("port.hf.", 0) == 0) s = s.substr(8);
    if (s.rfind("model.",   0) == 0) s = s.substr(6);
    if (str_ends_with(s, ".weight")) s.resize(s.size() - 7);
    if (s.rfind("layers.", 0) != 0) {
        return raw;
    }
    const size_t dot1 = s.find('.', 7);
    if (dot1 == std::string::npos) return raw;
    const std::string layer = s.substr(7, dot1 - 7);
    const std::string sub   = s.substr(dot1 + 1);

    std::string gguf_sub;
    if      (sub == "self_attn.q_proj")                                 gguf_sub = "attn_q";
    else if (sub == "self_attn.k_proj")                                 gguf_sub = "attn_k";
    else if (sub == "self_attn.v_proj")                                 gguf_sub = "attn_v";
    else if (sub == "self_attn.out_proj" || sub == "self_attn.o_proj")  gguf_sub = "attn_output";
    else if (sub == "self_attn.gate" || sub == "self_attn.gate_proj")   gguf_sub = "attn_gate";
    else if (sub == "conv.in_proj" || sub == "shortconv.in_proj")       gguf_sub = "shortconv.in_proj";
    else if (sub == "conv.out_proj" || sub == "shortconv.out_proj")     gguf_sub = "shortconv.out_proj";
    else if (sub == "feed_forward.w1" || sub == "mlp.gate_proj")        gguf_sub = "ffn_gate";
    else if (sub == "feed_forward.w3" || sub == "mlp.up_proj")          gguf_sub = "ffn_up";
    else if (sub == "feed_forward.w2" || sub == "mlp.down_proj")        gguf_sub = "ffn_down";
    else return raw;

    return "blk." + layer + "." + gguf_sub + ".weight";
}

static bool insert_core_matrix(
        const llama_adapter_lora * basis,
        const std::string & target_name,
        const float * data,
        int64_t rows,
        int64_t cols,
        llama_adapter_shared_basis_core & out) {
    const llama_adapter_lora_weight * lw = basis->get_weight(target_name);
    if (!lw) {
        return false;
    }
    const int64_t r_l = lw->r_l();
    const int64_t r_r = lw->r_r();
    if (rows <= 0 || cols <= 0 || rows > r_l || cols > r_r) {
        throw std::runtime_error(format(
                "shared-basis core '%s' shape [%lld, %lld] exceeds basis rank [%lld, %lld]",
                target_name.c_str(), (long long) rows, (long long) cols, (long long) r_l, (long long) r_r));
    }
    std::vector<float> buf((size_t) (r_l * r_r), 0.0f);
    for (int64_t i = 0; i < rows; ++i) {
        std::memcpy(buf.data() + (size_t) i * (size_t) r_r,
                    data       + (size_t) i * (size_t) cols,
                    (size_t) cols * sizeof(float));
    }
    out.cores[target_name]  = std::move(buf);
    out.shapes[target_name] = { r_l, r_r };
    return true;
}

static bool try_unpack_fused_core(
        const llama_adapter_lora * basis,
        const std::string & raw_base,
        const float * data,
        int64_t rows,
        int64_t cols,
        llama_adapter_shared_basis_core & out) {
    std::string s = raw_base;
    if (s.rfind("port.hf.", 0) == 0) s = s.substr(8);
    if (s.rfind("model.",   0) == 0) s = s.substr(6);
    if (s.rfind("layers.",  0) != 0) return false;
    const size_t dot1 = s.find('.', 7);
    if (dot1 == std::string::npos) return false;
    const std::string layer = s.substr(7, dot1 - 7);
    const std::string sub   = s.substr(dot1 + 1);

    std::vector<std::string> parts;
    if (sub == "self_attn.qkv_proj") {
        parts = { "blk." + layer + ".attn_q.weight",
                  "blk." + layer + ".attn_k.weight",
                  "blk." + layer + ".attn_v.weight" };
    } else if (sub == "feed_forward.gate_up_proj" || sub == "mlp.gate_up_proj") {
        parts = { "blk." + layer + ".ffn_gate.weight",
                  "blk." + layer + ".ffn_up.weight" };
    } else {
        return false;
    }

    int64_t row_off = 0, col_off = 0;
    bool matched_any = false;
    for (const auto & p : parts) {
        const auto * lw = basis->get_weight(p);
        if (!lw) continue;
        const int64_t rl = lw->r_l();
        const int64_t rr = lw->r_r();
        if (row_off + rl > rows || col_off + rr > cols) {
            throw std::runtime_error("fused shared-basis core '" + raw_base + "' is smaller than basis part ranks");
        }
        std::vector<float> sub_buf((size_t) (rl * rr));
        for (int64_t i = 0; i < rl; ++i) {
            std::memcpy(sub_buf.data() + (size_t) i * (size_t) rr,
                        data + (size_t) (row_off + i) * (size_t) cols + (size_t) col_off,
                        (size_t) rr * sizeof(float));
        }
        out.cores[p]  = std::move(sub_buf);
        out.shapes[p] = { rl, rr };
        row_off += rl;
        col_off += rr;
        matched_any = true;
    }
    return matched_any;
}

static void load_shared_basis_core_safetensors(
        const llama_adapter_lora * basis,
        const uint8_t * bytes,
        size_t nbytes,
        llama_adapter_shared_basis_core & out) {
    if (nbytes < 8) {
        throw std::runtime_error("shared-basis core safetensors buffer too small");
    }
    uint64_t hlen = 0;
    std::memcpy(&hlen, bytes, 8);
    if (hlen == 0 || 8 + hlen > nbytes) {
        throw std::runtime_error("shared-basis core safetensors invalid header length");
    }
    mini_json_reader jr { reinterpret_cast<const char *>(bytes + 8), (size_t) hlen, 0 };
    std::unordered_map<std::string, std::string> st_meta;
    auto entries = jr.parse_header(&st_meta);
    {
        std::string core_sha;
        auto it_sha = st_meta.find("basis_content_sha256");
        if (it_sha != st_meta.end()) {
            core_sha = it_sha->second;
        } else {
            auto it_alt = st_meta.find("adapter.shared_basis.content_sha256");
            if (it_alt != st_meta.end()) {
                core_sha = it_alt->second;
            }
        }
        if (!core_sha.empty() && !basis->shared_basis_content_sha256.empty() &&
                core_sha != basis->shared_basis_content_sha256) {
            throw std::runtime_error(
                    "shared-basis core basis_content_sha256 mismatch: core='" + core_sha +
                    "' != loaded basis='" + basis->shared_basis_content_sha256 + "'");
        }
    }
    const uint8_t * data_base = bytes + 8 + hlen;
    const size_t    data_len  = nbytes - 8 - (size_t) hlen;

    for (const auto & [name, e] : entries) {
        if (e.off_end < e.off_begin || e.off_end > data_len) {
            throw std::runtime_error("shared-basis core tensor '" + name + "' data_offsets out of bounds");
        }
        auto vals = decode_st_floats(data_base + e.off_begin, (size_t) (e.off_end - e.off_begin), e.dtype);
        int64_t rows = 0, cols = 0;
        if (e.shape.size() == 2) {
            rows = e.shape[0];
            cols = e.shape[1];
        } else if (e.shape.size() == 1) {
            int64_t side = (int64_t) std::llround(std::sqrt((double) e.shape[0]));
            if (side * side != e.shape[0]) {
                throw std::runtime_error("shared-basis core 1D tensor '" + name + "' is not square");
            }
            rows = cols = side;
        } else {
            continue;
        }
        if ((int64_t) vals.size() != rows * cols) {
            throw std::runtime_error("shared-basis core tensor '" + name + "' byte count mismatch");
        }

        const std::string base = strip_core_suffix(name);
        if (basis->get_weight(base) != nullptr) {
            insert_core_matrix(basis, base, vals.data(), rows, cols, out);
            continue;
        }
        const std::string mapped = map_hf_to_gguf_target(base);
        if (basis->get_weight(mapped) != nullptr) {
            insert_core_matrix(basis, mapped, vals.data(), rows, cols, out);
            continue;
        }
        try_unpack_fused_core(basis, base, vals.data(), rows, cols, out);
    }
}

static void load_shared_basis_core_gguf(
        const llama_adapter_lora * basis,
        FILE * file,
        llama_adapter_shared_basis_core & out) {
    ggml_context * ctx_init = nullptr;
    gguf_init_params gparams = { /* .no_alloc = */ true, /* .ctx = */ &ctx_init };
    gguf_context_ptr ctx_gguf { gguf_init_from_file_ptr(file, gparams) };
    if (!ctx_gguf) {
        throw std::runtime_error("failed to parse shared-basis core GGUF");
    }
    ggml_context_ptr ctx { ctx_init };
    llama_file gfile(file);

    {
        const gguf_context * g = ctx_gguf.get();
        auto get_core_kv_str = [&](const char * k) -> std::string {
            const int id = gguf_find_key(g, k);
            return id < 0 ? "" : std::string(gguf_get_val_str(g, id));
        };
        std::string core_sha = get_core_kv_str("adapter.shared_basis.content_sha256");
        if (core_sha.empty()) {
            core_sha = get_core_kv_str("basis_content_sha256");
        }
        if (!core_sha.empty() && !basis->shared_basis_content_sha256.empty() &&
                core_sha != basis->shared_basis_content_sha256) {
            throw std::runtime_error(
                    "shared-basis core GGUF basis_content_sha256 mismatch: core='" + core_sha +
                    "' != loaded basis='" + basis->shared_basis_content_sha256 + "'");
        }
    }

    std::vector<uint8_t> raw;
    for (ggml_tensor * cur = ggml_get_first_tensor(ctx.get()); cur; cur = ggml_get_next_tensor(ctx.get(), cur)) {
        const std::string tname(cur->name);
        const int tid = gguf_find_tensor(ctx_gguf.get(), cur->name);
        if (tid < 0) continue;
        const size_t offs = gguf_get_data_offset(ctx_gguf.get()) + gguf_get_tensor_offset(ctx_gguf.get(), tid);
        const size_t nb   = ggml_nbytes(cur);
        if (offs + nb > gfile.size()) {
            throw std::runtime_error("shared-basis core GGUF tensor '" + tname + "' out of bounds");
        }
        raw.resize(nb);
        gfile.seek(offs, SEEK_SET);
        gfile.read_raw(raw.data(), nb);

        const int64_t nelem = ggml_nelements(cur);
        std::vector<float> vals((size_t) nelem);
        if (cur->type == GGML_TYPE_F32) {
            std::memcpy(vals.data(), raw.data(), nb);
        } else {
            const auto * traits = ggml_get_type_traits(cur->type);
            if (!traits || !traits->to_float) {
                throw std::runtime_error("shared-basis core GGUF tensor '" + tname + "' unsupported dtype");
            }
            traits->to_float(raw.data(), vals.data(), nelem);
        }
        const int64_t cols = cur->ne[0];
        const int64_t rows = cur->ne[1];
        const std::string base = strip_core_suffix(tname);
        if (basis->get_weight(base) != nullptr) {
            insert_core_matrix(basis, base, vals.data(), rows, cols, out);
        } else {
            const std::string mapped = map_hf_to_gguf_target(base);
            if (basis->get_weight(mapped) != nullptr) {
                insert_core_matrix(basis, mapped, vals.data(), rows, cols, out);
            } else {
                try_unpack_fused_core(basis, base, vals.data(), rows, cols, out);
            }
        }
    }
}

} // namespace

llama_adapter_shared_basis_core * llama_adapter_shared_basis_core_init(
        const llama_adapter_lora * basis,
        const char * path_cores) {
    if (!basis || !path_cores || !path_cores[0]) {
        return nullptr;
    }
    try {
        FILE * fp = ggml_fopen(path_cores, "rb");
        if (!fp) {
            LLAMA_LOG_ERROR("%s: failed to open '%s': %s\n", __func__, path_cores, strerror(errno));
            return nullptr;
        }
        char magic[4] = {};
        const size_t nread = fread(magic, 1, 4, fp);
        fseek(fp, 0, SEEK_SET);

        auto * core = new llama_adapter_shared_basis_core();
        if (nread == 4 && std::memcmp(magic, "GGUF", 4) == 0) {
            load_shared_basis_core_gguf(basis, fp, *core);
            fclose(fp);
        } else {
            fclose(fp);
            std::ifstream in(path_cores, std::ios::binary | std::ios::ate);
            if (!in) {
                delete core;
                return nullptr;
            }
            const auto sz = (size_t) in.tellg();
            in.seekg(0, std::ios::beg);
            std::vector<uint8_t> bytes(sz);
            if (sz > 0) {
                in.read(reinterpret_cast<char *>(bytes.data()), (std::streamsize) sz);
            }
            load_shared_basis_core_safetensors(basis, bytes.data(), bytes.size(), *core);
        }
        if (core->cores.empty()) {
            LLAMA_LOG_WARN("%s: shared-basis core '%s' matched zero basis targets\n", __func__, path_cores);
        }
        return core;
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: failed to load shared-basis core '%s': %s\n", __func__, path_cores, err.what());
        return nullptr;
    }
}

llama_adapter_shared_basis_core * llama_adapter_shared_basis_core_init_from_memory(
        const llama_adapter_lora * basis,
        const void * data,
        size_t data_size) {
    if (!basis || !data || data_size < 8) {
        return nullptr;
    }
    try {
        const auto * bytes = static_cast<const uint8_t *>(data);
        auto * core = new llama_adapter_shared_basis_core();
        if (std::memcmp(bytes, "GGUF", 4) == 0) {
            FILE * fp = tmpfile();
            if (!fp) {
                delete core;
                return nullptr;
            }
            fwrite(bytes, 1, data_size, fp);
            rewind(fp);
            load_shared_basis_core_gguf(basis, fp, *core);
            fclose(fp);
        } else {
            load_shared_basis_core_safetensors(basis, bytes, data_size, *core);
        }
        return core;
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: failed to load shared-basis core from memory: %s\n", __func__, err.what());
        return nullptr;
    }
}

void llama_adapter_shared_basis_core_free(llama_adapter_shared_basis_core * core) {
    delete core;
}

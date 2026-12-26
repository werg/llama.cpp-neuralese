#include "llama-position-memory.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

static int g_failures = 0;

static void check(bool ok, const char * msg) {
    std::printf("  %s  %s\n", ok ? "PASS" : "FAIL", msg);
    if (!ok) {
        ++g_failures;
    }
}

static std::unique_ptr<llama_position_memory> make_synthetic_multiscope_pm() {
    auto ptr = std::make_unique<llama_position_memory>();
    llama_position_memory & pm = *ptr;
    pm.scope      = "*";
    pm.hidden_dim = 4;
    pm.key_dim    = 4;
    pm.value_dim  = 4;
    pm.top_k      = 2;
    pm.threshold  = 0.5f;
    pm.kb_records = 2;

    pm.scope_table = { "pkg:alpha", "pkg:beta" };
    pm.scope_to_id = { { "pkg:alpha", 0 }, { "pkg:beta", 1 } };
    pm.bank_scope_ids = { 0, 1 };

    // Record 0 (pkg:alpha): key = [1, 0, 0, 0], value = [10, 0, 0, 0]
    // Record 1 (pkg:beta):  key = [0, 1, 0, 0], value = [0, 20, 0, 0]
    pm.bank_keys = {
        1.0f, 0.0f, 0.0f, 0.0f,
        0.0f, 1.0f, 0.0f, 0.0f,
    };
    pm.bank_values = {
        10.0f, 0.0f, 0.0f, 0.0f,
        0.0f, 20.0f, 0.0f, 0.0f,
    };
    pm.bank_usefulness = { 1.0f, 1.0f };

    // Identity address projection [4, 4]
    pm.address_w = {
        1, 0, 0, 0,
        0, 1, 0, 0,
        0, 0, 1, 0,
        0, 0, 0, 1,
    };

    // MTR setup: gate always triggers (gate_b = 1.0 > tau = 0.0), identity query_proj / value_in / mlp
    pm.mtr.active                  = true;
    pm.mtr.hidden_dim              = 4;
    pm.mtr.key_dim                 = 4;
    pm.mtr.value_dim               = 4;
    pm.mtr.memory_mlp_dim          = 4;
    pm.mtr.tau                     = 0.0f;
    pm.mtr.max_consecutive_reads   = 2;
    pm.mtr.max_total_reads         = 3;
    pm.mtr.memory_trigger_token_id = -1;
    pm.mtr.target_embed_rms        = 0.15f;
    pm.mtr.eps                     = 1e-6f;
    pm.mtr.gate_w.assign(4, 0.0f);
    pm.mtr.gate_b = 1.0f;
    pm.mtr.query_proj_w = pm.address_w;
    pm.mtr.query_proj_b.assign(4, 0.0f);
    pm.mtr.value_in_w = pm.address_w;
    pm.mtr.mem_mlp_in_w = pm.address_w;
    pm.mtr.mem_mlp_out_w.assign(16, 0.0f);
    return ptr;
}

static void test_multiscope_filtering() {
    std::printf("[test_multiscope_filtering]\n");
    auto pm_ptr = make_synthetic_multiscope_pm();
    llama_position_memory & pm = *pm_ptr;
    llama_position_memory_seq_state st;

    const float h_alpha[4] = { 1.0f, 0.0f, 0.0f, 0.0f };
    const float h_beta[4]  = { 0.0f, 1.0f, 0.0f, 0.0f };
    const int32_t meta[4]  = { 0, 1, 42, 1 };
    float out[4] = {};

    // 1. Scope = pkg:alpha hits alpha, misses beta
    st.set_scope(0, "pkg:alpha");
    pm.retrieve_tokens(h_alpha, meta, 1, 0, 1, &st, out);
    check(out[0] > 1.0f && std::fabs(out[1]) < 1e-6f, "pkg:alpha hits alpha record");

    pm.retrieve_tokens(h_beta, meta, 1, 0, 1, &st, out);
    check(std::fabs(out[0]) < 1e-6f && std::fabs(out[1]) < 1e-6f, "pkg:alpha misses beta record");

    // 2. Scope = pkg:beta hits beta, misses alpha
    st.set_scope(0, "pkg:beta");
    pm.retrieve_tokens(h_beta, meta, 1, 0, 1, &st, out);
    check(out[1] > 1.0f && std::fabs(out[0]) < 1e-6f, "pkg:beta hits beta record");

    pm.retrieve_tokens(h_alpha, meta, 1, 0, 1, &st, out);
    check(std::fabs(out[0]) < 1e-6f && std::fabs(out[1]) < 1e-6f, "pkg:beta misses alpha record");

    // 3. Scope = "*" or comma-separated "pkg:alpha,pkg:beta" hits both
    st.set_scope(0, "*");
    pm.retrieve_tokens(h_alpha, meta, 1, 0, 1, &st, out);
    check(out[0] > 1.0f, "wildcard scope '*' hits alpha");
    pm.retrieve_tokens(h_beta, meta, 1, 0, 1, &st, out);
    check(out[1] > 1.0f, "wildcard scope '*' hits beta");

    st.set_scope(0, "pkg:alpha,pkg:beta");
    pm.retrieve_tokens(h_beta, meta, 1, 0, 1, &st, out);
    check(out[1] > 1.0f, "comma-separated multi-scope hits beta");

    // 4. Unknown scope cleanly misses everything
    st.set_scope(0, "pkg:does-not-exist");
    pm.retrieve_tokens(h_alpha, meta, 1, 0, 1, &st, out);
    check(std::fabs(out[0]) < 1e-6f && std::fabs(out[1]) < 1e-6f, "unknown scope misses cleanly");
}

static void test_mtr_hit_mask_read_budget() {
    std::printf("[test_mtr_hit_mask_read_budget]\n");
    auto pm_ptr = make_synthetic_multiscope_pm();
    llama_position_memory & pm = *pm_ptr;
    llama_position_memory_seq_state st;

    const float h_miss[4]  = { 0.0f, 0.0f, 1.0f, 0.0f }; // orthogonal to both keys -> hit == false
    const float h_alpha[4] = { 1.0f, 0.0f, 0.0f, 0.0f }; // hits pkg:alpha
    const int32_t meta[4]  = { 7, 1, 100, 1 };
    float out[4] = {};

    st.set_scope(7, "pkg:alpha");

    // 1. Repeated KB misses must NOT burn consecutive_reads / total_reads / memory_token_reads!
    for (int i = 0; i < 5; ++i) {
        pm.apply_memory_token_reads(h_miss, meta, 1, 0, 1, &st, out);
        check(std::fabs(out[2] - h_miss[2]) < 1e-6f && std::fabs(out[0]) < 1e-6f,
              "MTR miss leaves hidden state unchanged");
    }
    {
        std::lock_guard<std::mutex> lock(st.mtx);
        const auto & e = st.seqs[7];
        check(e.consecutive_reads == 0 && e.total_reads == 0 && e.memory_token_reads == 0,
              "MTR misses do not burn consecutive_reads or total_reads");
    }
    check(pm.total_memory_token_reads.load() == 0, "global total_memory_token_reads stays 0 on misses");

    // 2. Scope mismatch in MTR also counts as a miss and does not burn budget
    st.set_scope(7, "pkg:beta");
    pm.apply_memory_token_reads(h_alpha, meta, 1, 0, 1, &st, out);
    {
        std::lock_guard<std::mutex> lock(st.mtx);
        check(st.seqs[7].total_reads == 0, "MTR scope mismatch does not burn read budget");
    }

    // 3. Real KB hits DO burn consecutive_reads and total_reads and respect caps (max_consec=2, max_total=3)
    st.set_scope(7, "pkg:alpha");
    pm.apply_memory_token_reads(h_alpha, meta, 1, 0, 1, &st, out);
    check(out[0] > h_alpha[0] + 0.05f, "MTR hit #1 injects residual memory token");
    pm.apply_memory_token_reads(h_alpha, meta, 1, 0, 1, &st, out);
    check(out[0] > h_alpha[0] + 0.05f, "MTR hit #2 injects residual memory token");
    {
        std::lock_guard<std::mutex> lock(st.mtx);
        check(st.seqs[7].consecutive_reads == 2 && st.seqs[7].total_reads == 2,
              "2 consecutive hits set consecutive_reads=2, total_reads=2");
    }

    // Hit #3 blocked by max_consecutive_reads=2, resetting consecutive_reads=0 while keeping total_reads=2
    pm.apply_memory_token_reads(h_alpha, meta, 1, 0, 1, &st, out);
    check(std::fabs(out[0] - h_alpha[0]) < 1e-6f, "MTR #3 blocked by max_consecutive_reads=2");
    {
        std::lock_guard<std::mutex> lock(st.mtx);
        check(st.seqs[7].consecutive_reads == 0 && st.seqs[7].total_reads == 2,
              "cap block resets consecutive_reads=0 and preserves total_reads=2");
    }

    // Hit #4 succeeds (total_reads becomes 3 == max_total_reads)
    pm.apply_memory_token_reads(h_alpha, meta, 1, 0, 1, &st, out);
    check(out[0] > h_alpha[0] + 0.05f, "MTR #4 succeeds after consecutive_reads reset");
    // Hit #5 blocked by max_total_reads=3
    pm.apply_memory_token_reads(h_alpha, meta, 1, 0, 1, &st, out);
    check(std::fabs(out[0] - h_alpha[0]) < 1e-6f, "MTR #5 blocked by max_total_reads=3");
    check(pm.total_memory_token_reads.load() == 3, "global total_memory_token_reads == 3");
}

static void test_gguf_load_multiscope(const char * gguf_path) {
    std::printf("[test_gguf_load_multiscope] %s\n", gguf_path);
    llama_position_memory * pm = llama_position_memory_init(nullptr, gguf_path, nullptr, 0, NAN);
    check(pm != nullptr, "loaded multi-scope GGUF");
    if (!pm) {
        return;
    }
    check(pm->scope == "*", "multi-scope GGUF has scope='*'");
    check(pm->scope_table.size() == 2, "multi-scope GGUF loaded 2 scopes in scope_table");
    check((int64_t) pm->bank_scope_ids.size() == pm->kb_records && pm->kb_records == 2,
          "multi-scope GGUF loaded bank_scope_ids matching kb_records");

    llama_position_memory_seq_state st;
    const float h0[4] = { 1.0f, 0.0f, 0.0f, 0.0f };
    const float h1[4] = { 0.0f, 1.0f, 0.0f, 0.0f };
    const int32_t meta[4] = { 0, 1, 1, 1 };
    float out[4] = {};

    st.set_scope(0, pm->scope_table[0]);
    pm->retrieve_tokens(h0, meta, 1, 0, 1, &st, out);
    check(out[0] > 0.1f, "GGUF scope 0 hits record 0");
    pm->retrieve_tokens(h1, meta, 1, 0, 1, &st, out);
    check(std::fabs(out[0]) < 1e-5f && std::fabs(out[1]) < 1e-5f, "GGUF scope 0 misses record 1");

    st.set_scope(0, pm->scope_table[1]);
    pm->retrieve_tokens(h1, meta, 1, 0, 1, &st, out);
    check(out[1] > 0.1f, "GGUF scope 1 hits record 1");

    llama_position_memory_free(pm);
}

int main(int argc, char ** argv) {
    test_multiscope_filtering();
    test_mtr_hit_mask_read_budget();
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::strcmp(argv[i], "--gguf") == 0) {
            test_gguf_load_multiscope(argv[i + 1]);
            ++i;
        }
    }
    std::printf("test-position-memory-multiscope: %s (%d failures)\n",
                g_failures == 0 ? "OK" : "FAILED", g_failures);
    return g_failures == 0 ? 0 : 1;
}

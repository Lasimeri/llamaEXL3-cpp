#pragma once

#include "ggml.h"
#include "ggml-backend.h"
#include "llama-impl.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

struct qwen4exp_loop_config {
    std::string ckpt_path;
    int   core_start            = 16;
    int   core_end              = 32;
    int   coda_lora_layers      = 8;
    int   coda_start            = -1;   // -1 = core_end; override via LLAMA_LOOP_CODA_START
    int   num_passes            = 2;
    int   mixer_rank            = 128;
    int   entry_rank            = 128;
    int   query_dim             = 64;   // depth_attnres per-stream query dim
    int   lora_rank             = 16;
    float lora_alpha            = 32.0f;
    bool  per_pass_conditioning = true;
    bool  delta_rms_match       = false;
    bool  vhead_tile            = true; // reorder HF grouped GDN value heads -> GGUF tiled order
    bool  coda_on_t1            = false;
    int   t_max                 = -1;   // -1 = unset (use all checkpoint slots)
    float loop_cd_omega         = 0.0f;
    bool  loop_cd_rms_match     = true;
    float halofx_strength       = -1.0f; // <0 = use checkpoint exit_logit (or 1.0 if absent)
    std::string mode            = "gated_workspace"; // gated_workspace | depth_attnres | halofx | anchor_reset | residual_refine
    std::string s_hat_mode      = "mul_ref_rms";     // mul_ref_rms | rms_match
    std::string loop_cd_mode    = "hidden";          // hidden | logits
    std::string loop_cd_ref     = "prev";            // prev | first
    std::string loop_cd_rms_mode = "per_stream";     // per_stream | global

    // Adaptive PLE-conditioned recurrent bridge (training-free)
    bool        loop_ple           = false;           // LLAMA_LOOP_PLE (0/1)
    std::string loop_ple_mode      = "adaptive_gate"; // LLAMA_LOOP_PLE_MODE: adaptive_gate | off
    float       loop_ple_beta      = 0.10f;           // LLAMA_LOOP_PLE_BETA (beta_0 at p=1 / T=2)
    float       loop_ple_decay     = 0.75f;           // LLAMA_LOOP_PLE_DECAY (d in beta_p = beta_0 * d^(p-1))
    float       loop_ple_alpha     = 0.0f;            // LLAMA_LOOP_PLE_ALPHA (optional direct PLE residual; 0 = gate-only)
    float       loop_ple_max_drift = 0.10f;           // LLAMA_LOOP_PLE_MAX_DRIFT (relative L2 perturbation cap eta)

    // Adaptive PLE-conditioned LoopCD-Hidden
    bool        loop_cd_adaptive   = false;           // LLAMA_LOOP_CD_ADAPTIVE (0/1)
    float       loop_cd_ple_lambda = 0.25f;           // LLAMA_LOOP_CD_PLE_LAMBDA (PLE weight in [0, 1])
    float       loop_cd_max_drift  = 0.15f;           // LLAMA_LOOP_CD_MAX_DRIFT (relative L2 cap on contrastive update)

    int n_core() const { return core_end - core_start; }
    int effective_coda_start() const { return coda_start >= 0 ? coda_start : core_end; }
    bool active() const { return !ckpt_path.empty() && (num_passes > 1 || coda_on_t1); }
    bool ple_bridge_active() const {
        return loop_ple && loop_ple_mode != "off" && loop_ple_mode != "none" &&
               (loop_ple_beta != 0.0f || loop_ple_alpha != 0.0f);
    }
};

struct qwen4exp_lora_pair {
    ggml_tensor * a = nullptr; // [in_dim, rank] F16
    ggml_tensor * b = nullptr; // [rank, out_dim] F16 (scale & per-pass gate pre-folded)
    bool present() const { return a != nullptr && b != nullptr; }
};

struct qwen4exp_layer_loras {
    // GDN linear_attn
    qwen4exp_lora_pair in_proj_qkv;
    qwen4exp_lora_pair in_proj_z;
    qwen4exp_lora_pair in_proj_a;
    qwen4exp_lora_pair in_proj_b;
    qwen4exp_lora_pair out_proj;
    // QSA self_attn
    qwen4exp_lora_pair q_proj;
    qwen4exp_lora_pair k_proj;
    qwen4exp_lora_pair v_proj;
    qwen4exp_lora_pair o_proj;
    // MoE router + shared expert
    qwen4exp_lora_pair mlp_gate;
    qwen4exp_lora_pair shexp_gate;
    qwen4exp_lora_pair shexp_up;
    qwen4exp_lora_pair shexp_down;
};

struct qwen4exp_workspace_entry {
    ggml_tensor * norm_s  = nullptr; // [n_embd, hc] F32
    ggml_tensor * norm_a  = nullptr; // [n_embd, hc] F32
    ggml_tensor * entry_a = nullptr; // [2*hc*n_embd, rank] F16
    ggml_tensor * entry_b = nullptr; // [rank, hc*n_embd] F16
    ggml_tensor * gs_eff  = nullptr; // [n_embd, hc] F32 (tanh applied)
    ggml_tensor * gm_eff  = nullptr; // [n_embd, hc] F32 (tanh applied iff delta_rms_match)
    bool present() const { return entry_a != nullptr && entry_b != nullptr; }
};

struct qwen4exp_cross_pass_mixer {
    ggml_tensor * norm   = nullptr; // [n_embd, hc] F32
    ggml_tensor * mix_a  = nullptr; // [hc*n_embd, rank] BF16
    ggml_tensor * mix_b  = nullptr; // [rank, hc*n_embd] BF16
    ggml_tensor * g_eff  = nullptr; // [n_embd, hc] F32
    ggml_tensor * dk_eff = nullptr; // [n_embd, hc] F32
    bool present() const { return mix_a != nullptr && mix_b != nullptr; }
};

// 0xBakeer Loop4-HC v3.0 Depth-AttnRes workspace entry / cross-pass mixer (per pass p >= 1)
struct qwen4exp_depth_attnres_block {
    ggml_tensor * q_proj     = nullptr; // [n_embd, query_dim, hc] BF16
    ggml_tensor * k_proj     = nullptr; // [n_embd, query_dim, hc] BF16
    ggml_tensor * q_emb_eff  = nullptr; // [query_dim, 1, hc] F32 (q_pass_emb[pi] + q_rem_emb[ri])
    ggml_tensor * bias_eff   = nullptr; // [K, 1, hc] F32 (slot 0 = anchor/self bias, 1..K-1 = slot_bias)
    ggml_tensor * norm_s     = nullptr; // [n_embd, hc] F32 (1 + weight pre-folded)
    ggml_tensor * norm_a     = nullptr; // [n_embd, hc] F32 (entry only; null for mixer)
    ggml_tensor * proj_a     = nullptr; // [2*hc*n_embd or hc*n_embd, rank] BF16
    ggml_tensor * proj_b     = nullptr; // [rank, hc*n_embd] BF16
    ggml_tensor * g_open_eff = nullptr; // [n_embd, hc] F32 (tanh pre-folded)
    ggml_tensor * g_mix_eff  = nullptr; // [n_embd, hc] F32 (tanh pre-folded)
    int           query_dim  = 64;
    bool present() const { return q_proj != nullptr && proj_a != nullptr && proj_b != nullptr; }
};

// halofx Qwen4-35B-A3B-Looping-Adapter per-stream low-rank mixer
struct qwen4exp_halofx_stream_mixer {
    ggml_tensor * down = nullptr; // [n_embd, rank, hc] BF16
    ggml_tensor * up   = nullptr; // [rank, n_embd, hc] BF16
    bool present() const { return down != nullptr && up != nullptr; }
};

struct qwen4exp_loop_state {
    qwen4exp_loop_config cfg;
    int n_phys = 0;

    // Indexed by pass_slot = p - 1 for p in [1 .. T-1]
    std::vector<qwen4exp_workspace_entry>              entries;
    std::vector<std::vector<qwen4exp_cross_pass_mixer>> mixers;      // [T-1][n_core]
    std::vector<std::vector<qwen4exp_layer_loras>>      core_loras;  // [T-1][n_core]
    // Indexed by coda_idx = il - effective_coda_start()
    std::vector<qwen4exp_layer_loras>                   coda_loras;  // [coda_lora_layers]

    // Depth-AttnRes (0xBakeer Loop4-HC v3.0): [T-1] entries, [T-1][n_core] post-layer mixers
    std::vector<qwen4exp_depth_attnres_block>              da_entries;
    std::vector<std::vector<qwen4exp_depth_attnres_block>> da_mixers;

    // halofx (qwen4-loop-v1 / v2): carry [1, hc], entry mixer, post-layer tap mixers [n_core]
    ggml_tensor *                              halofx_carry     = nullptr; // [1, hc] F32 (tanh pre-folded)
    qwen4exp_halofx_stream_mixer               halofx_entry;
    std::vector<qwen4exp_halofx_stream_mixer>  halofx_mixers;              // [n_core]
    float                                      halofx_exit_gate = 1.0f;

    std::vector<ggml_backend_buffer_t> bufs;
    std::vector<ggml_context *>        ctxs;

    ~qwen4exp_loop_state() {
        for (auto * b : bufs) {
            if (b) {
                ggml_backend_buffer_free(b);
            }
        }
        for (auto * c : ctxs) {
            if (c) {
                ggml_free(c);
            }
        }
    }

    // --- GDN value-head permutation (HF grouped -> GGUF tiled order) ---
    // HF groups value head v under key head v / R (R = hv / hk).
    // llama.cpp GGUF tiles them so slot t = (v % R) * hk + v / R holds HF head v.
    static int64_t vhead_slot(int64_t v, int64_t hk, int64_t hv) {
        const int64_t R = hv / hk;
        return (v % R) * hk + v / R;
    }

    static bool vhead_tile(
            std::vector<float> & m,
            int64_t rows, int64_t cols,
            bool by_rows, int64_t row0,
            int64_t hk, int64_t hv, int64_t dv) {
        if (hk <= 0 || hv <= 0 || hv % hk != 0 || dv <= 0 || (int64_t) m.size() != rows * cols) {
            return false;
        }
        if (by_rows ? (rows - row0 != hv * dv) : (cols != hv * dv)) {
            return false;
        }
        if (hv == hk) {
            return true;
        }
        const std::vector<float> src = m;
        for (int64_t v = 0; v < hv; ++v) {
            const int64_t t = vhead_slot(v, hk, hv);
            if (by_rows) {
                for (int64_t d = 0; d < dv; ++d) {
                    std::copy_n(
                        src.begin() + (size_t) (row0 + v * dv + d) * cols,
                        (size_t) cols,
                        m.begin() + (size_t) (row0 + t * dv + d) * cols);
                }
            } else {
                for (int64_t r = 0; r < rows; ++r) {
                    std::copy_n(
                        src.begin() + (size_t) r * cols + (size_t) (v * dv),
                        (size_t) dv,
                        m.begin() + (size_t) r * cols + (size_t) (t * dv));
                }
            }
        }
        return true;
    }

    // --- Minimal JSON & safetensors helpers (zero external deps) ---
    struct st_entry {
        std::string          dtype;
        std::vector<int64_t> shape;
        uint64_t             off_beg = 0;
        uint64_t             off_end = 0;
    };

    static void skip_ws(const std::string & s, size_t & p) {
        while (p < s.size() && (s[p] == ' ' || s[p] == '\t' || s[p] == '\r' || s[p] == '\n')) {
            ++p;
        }
    }

    static std::string parse_json_str(const std::string & s, size_t & p) {
        skip_ws(s, p);
        if (p >= s.size() || s[p] != '"') {
            throw std::runtime_error("qwen4exp-loop: expected '\"' in JSON");
        }
        ++p;
        std::string out;
        while (p < s.size() && s[p] != '"') {
            if (s[p] == '\\' && p + 1 < s.size()) {
                ++p;
            }
            out.push_back(s[p++]);
        }
        if (p >= s.size()) {
            throw std::runtime_error("qwen4exp-loop: unterminated JSON string");
        }
        ++p;
        return out;
    }

    static double parse_json_num(const std::string & s, size_t & p) {
        skip_ws(s, p);
        size_t start = p;
        while (p < s.size() && (std::isdigit((unsigned char) s[p]) || s[p] == '-' || s[p] == '+' || s[p] == '.' || s[p] == 'e' || s[p] == 'E')) {
            ++p;
        }
        if (p == start) {
            throw std::runtime_error("qwen4exp-loop: expected number in JSON");
        }
        return std::strtod(s.c_str() + start, nullptr);
    }

    static void skip_json_val(const std::string & s, size_t & p) {
        skip_ws(s, p);
        if (p >= s.size()) {
            return;
        }
        if (s[p] == '"') {
            (void) parse_json_str(s, p);
        } else if (s[p] == '{') {
            ++p;
            skip_ws(s, p);
            while (p < s.size() && s[p] != '}') {
                (void) parse_json_str(s, p);
                skip_ws(s, p);
                if (p < s.size() && s[p] == ':') ++p;
                skip_json_val(s, p);
                skip_ws(s, p);
                if (p < s.size() && s[p] == ',') ++p;
                skip_ws(s, p);
            }
            if (p < s.size()) ++p;
        } else if (s[p] == '[') {
            ++p;
            skip_ws(s, p);
            while (p < s.size() && s[p] != ']') {
                skip_json_val(s, p);
                skip_ws(s, p);
                if (p < s.size() && s[p] == ',') ++p;
                skip_ws(s, p);
            }
            if (p < s.size()) ++p;
        } else {
            while (p < s.size() && s[p] != ',' && s[p] != '}' && s[p] != ']' && s[p] != ' ' && s[p] != '\n' && s[p] != '\r' && s[p] != '\t') {
                ++p;
            }
        }
    }

    static bool json_find_key(const std::string & js, const std::string & key, size_t & val_pos) {
        const std::string pat = "\"" + key + "\"";
        size_t pos = js.find(pat);
        while (pos != std::string::npos) {
            size_t q = pos + pat.size();
            skip_ws(js, q);
            if (q < js.size() && js[q] == ':') {
                ++q;
                skip_ws(js, q);
                val_pos = q;
                return true;
            }
            pos = js.find(pat, pos + 1);
        }
        return false;
    }

    static void load_config_from_env_and_json(qwen4exp_loop_config & cfg) {
        const char * env_path = std::getenv("LLAMA_LOOP_ADAPTER");
        if (!env_path || env_path[0] == '\0') {
            cfg.ckpt_path.clear();
            cfg.num_passes = 1;
            return;
        }
        cfg.ckpt_path = env_path;

        // Read optional sibling .json (replace .safetensors with .json)
        std::string jpath = cfg.ckpt_path;
        const std::string suf = ".safetensors";
        if (jpath.size() > suf.size() && jpath.compare(jpath.size() - suf.size(), suf.size(), suf) == 0) {
            jpath.replace(jpath.size() - suf.size(), suf.size(), ".json");
        } else {
            jpath += ".json";
        }
        int json_default_passes = -1;
        std::ifstream jf(jpath);
        if (jf.is_open()) {
            std::string js((std::istreambuf_iterator<char>(jf)), std::istreambuf_iterator<char>());
            size_t p = 0;
            if (json_find_key(js, "core_start", p))       cfg.core_start       = (int) parse_json_num(js, p);
            if (json_find_key(js, "core_end", p))         cfg.core_end         = (int) parse_json_num(js, p);
            if (json_find_key(js, "coda_lora_layers", p)) cfg.coda_lora_layers = (int) parse_json_num(js, p);
            if (json_find_key(js, "coda_start", p))       cfg.coda_start       = (int) parse_json_num(js, p);
            if (json_find_key(js, "mixer_rank", p))       cfg.mixer_rank       = (int) parse_json_num(js, p);
            if (json_find_key(js, "entry_rank", p))       cfg.entry_rank       = (int) parse_json_num(js, p);
            if (json_find_key(js, "query_dim", p))        cfg.query_dim        = (int) parse_json_num(js, p);
            if (json_find_key(js, "lora_rank", p))        cfg.lora_rank        = (int) parse_json_num(js, p);
            if (json_find_key(js, "lora_alpha", p))       cfg.lora_alpha       = (float) parse_json_num(js, p);
            if (json_find_key(js, "loop_cd_omega", p))    cfg.loop_cd_omega    = (float) parse_json_num(js, p);
            if (json_find_key(js, "num_passes", p))       json_default_passes  = (int) parse_json_num(js, p);
            if (json_find_key(js, "mode", p) && js[p] == '"')             cfg.mode             = parse_json_str(js, p);
            if (json_find_key(js, "s_hat_mode", p) && js[p] == '"')       cfg.s_hat_mode       = parse_json_str(js, p);
            if (json_find_key(js, "loop_cd_mode", p) && js[p] == '"')     cfg.loop_cd_mode     = parse_json_str(js, p);
            if (json_find_key(js, "loop_cd_ref", p) && js[p] == '"')      cfg.loop_cd_ref      = parse_json_str(js, p);
            if (json_find_key(js, "loop_cd_rms_mode", p) && js[p] == '"') cfg.loop_cd_rms_mode = parse_json_str(js, p);
            if (json_find_key(js, "loop_ple_mode", p) && js[p] == '"')    cfg.loop_ple_mode    = parse_json_str(js, p);
            if (json_find_key(js, "loop_ple_beta", p))      cfg.loop_ple_beta      = (float) parse_json_num(js, p);
            if (json_find_key(js, "loop_ple_decay", p))     cfg.loop_ple_decay     = (float) parse_json_num(js, p);
            if (json_find_key(js, "loop_ple_alpha", p))     cfg.loop_ple_alpha     = (float) parse_json_num(js, p);
            if (json_find_key(js, "loop_ple_max_drift", p)) cfg.loop_ple_max_drift = (float) parse_json_num(js, p);
            if (json_find_key(js, "loop_cd_ple_lambda", p)) cfg.loop_cd_ple_lambda = (float) parse_json_num(js, p);
            if (json_find_key(js, "loop_cd_max_drift", p))  cfg.loop_cd_max_drift  = (float) parse_json_num(js, p);
            if (json_find_key(js, "loop_ple", p)) {
                cfg.loop_ple = (js.compare(p, 4, "true") == 0);
            }
            if (json_find_key(js, "loop_cd_adaptive", p)) {
                cfg.loop_cd_adaptive = (js.compare(p, 4, "true") == 0);
            }
            if (json_find_key(js, "coda_lora_rank", p) && (int) parse_json_num(js, p) == 0) {
                cfg.coda_lora_layers = 0;
            }
            if (json_find_key(js, "per_pass_conditioning", p)) {
                cfg.per_pass_conditioning = (js.compare(p, 4, "true") == 0);
            }
            if (json_find_key(js, "delta_rms_match", p)) {
                cfg.delta_rms_match = (js.compare(p, 4, "true") == 0);
            }
            if (json_find_key(js, "loop_cd_rms_match", p)) {
                cfg.loop_cd_rms_match = (js.compare(p, 4, "true") == 0);
            }
            if (json_find_key(js, "t_max", p) && js.compare(p, 4, "null") != 0) {
                cfg.t_max = (int) parse_json_num(js, p);
            }
            if (json_find_key(js, "T_max", p) && js.compare(p, 4, "null") != 0) {
                cfg.t_max = (int) parse_json_num(js, p);
            }
            if (cfg.t_max < 0 && json_find_key(js, "max_trained_passes", p) && js.compare(p, 4, "null") != 0) {
                cfg.t_max = (int) parse_json_num(js, p);
            }
            if (json_find_key(js, "version", p) && js[p] == '"') {
                const std::string ver = parse_json_str(js, p);
                if (ver.find("loop4-hc") != std::string::npos) {
                    cfg.mode        = "depth_attnres";
                    cfg.loop_cd_ref = "first";
                }
            }
            if (json_find_key(js, "query_dim", p) && cfg.mode == "gated_workspace") {
                cfg.mode        = "depth_attnres";
                cfg.loop_cd_ref = "first";
            }
        }

        // Probe safetensors header for self-describing adapters (halofx qwen4-loop-v1/v2 or depth_attnres without json)
        {
            std::ifstream sf(cfg.ckpt_path, std::ios::binary);
            if (sf.is_open()) {
                uint64_t hlen = 0;
                sf.read(reinterpret_cast<char *>(&hlen), 8);
                if (sf.good() && hlen > 0 && hlen <= (64ULL << 20)) {
                    std::string hdr(hlen, '\0');
                    sf.read(&hdr[0], (std::streamsize) hlen);
                    if (sf.good()) {
                        if (hdr.find("\"qwen4-loop-v1\"") != std::string::npos ||
                            hdr.find("\"qwen4-loop-v2\"") != std::string::npos ||
                            hdr.find("\"entry.down\"") != std::string::npos) {
                            cfg.mode             = "halofx";
                            cfg.coda_lora_layers = 0;
                            cfg.lora_rank        = 0;
                            size_t mp = 0;
                            if (json_find_key(hdr, "config", mp) && hdr[mp] == '"') {
                                std::string cjs = parse_json_str(hdr, mp);
                                size_t cp = 0;
                                if (json_find_key(cjs, "start", cp)) cfg.core_start = (int) parse_json_num(cjs, cp);
                                if (json_find_key(cjs, "stop",  cp)) cfg.core_end   = (int) parse_json_num(cjs, cp);
                                if (json_find_key(cjs, "rank",  cp)) {
                                    cfg.entry_rank = (int) parse_json_num(cjs, cp);
                                    cfg.mixer_rank = cfg.entry_rank;
                                }
                            }
                            if (json_find_key(hdr, "passes", mp) && hdr[mp] == '"') {
                                json_default_passes = std::atoi(parse_json_str(hdr, mp).c_str());
                            }
                        } else if (hdr.find("\"workspace_entry.q_proj\"") != std::string::npos) {
                            cfg.mode        = "depth_attnres";
                            cfg.loop_cd_ref = "first";
                        }
                    }
                }
            }
        }

        // Default passes = JSON num_passes (if set) or 2; env overrides
        cfg.num_passes = (json_default_passes >= 1) ? json_default_passes : 2;
        if (const char * env_p = std::getenv("LLAMA_LOOP_PASSES")) {
            if (env_p[0] != '\0') {
                cfg.num_passes = std::atoi(env_p);
            }
        }
        if (const char * env_w = std::getenv("LLAMA_LOOP_CD_OMEGA")) {
            if (env_w[0] != '\0') {
                cfg.loop_cd_omega = std::strtof(env_w, nullptr);
            }
        }
        if (const char * env_m = std::getenv("LLAMA_LOOP_CD_MODE")) {
            if (env_m[0] != '\0') {
                cfg.loop_cd_mode = env_m;
            }
        }
        if (const char * env_r = std::getenv("LLAMA_LOOP_CD_REF")) {
            if (env_r[0] != '\0') {
                cfg.loop_cd_ref = env_r;
            }
        }
        if (const char * env_rm = std::getenv("LLAMA_LOOP_CD_RMS_MATCH")) {
            if (env_rm[0] != '\0') {
                cfg.loop_cd_rms_match = (std::atoi(env_rm) != 0);
            }
        }
        if (const char * env_rmode = std::getenv("LLAMA_LOOP_CD_RMS_MODE")) {
            if (env_rmode[0] != '\0') {
                cfg.loop_cd_rms_mode = env_rmode;
            }
        }
        if (const char * env_ple = std::getenv("LLAMA_LOOP_PLE")) {
            if (env_ple[0] != '\0') {
                cfg.loop_ple = (std::atoi(env_ple) != 0);
            }
        }
        if (const char * env_pm = std::getenv("LLAMA_LOOP_PLE_MODE")) {
            if (env_pm[0] != '\0') {
                cfg.loop_ple_mode = env_pm;
            }
        }
        if (const char * env_pb = std::getenv("LLAMA_LOOP_PLE_BETA")) {
            if (env_pb[0] != '\0') {
                cfg.loop_ple_beta = std::strtof(env_pb, nullptr);
            }
        }
        if (const char * env_pd = std::getenv("LLAMA_LOOP_PLE_DECAY")) {
            if (env_pd[0] != '\0') {
                cfg.loop_ple_decay = std::max(0.0f, std::strtof(env_pd, nullptr));
            }
        }
        if (const char * env_pa = std::getenv("LLAMA_LOOP_PLE_ALPHA")) {
            if (env_pa[0] != '\0') {
                cfg.loop_ple_alpha = std::strtof(env_pa, nullptr);
            }
        }
        if (const char * env_pmd = std::getenv("LLAMA_LOOP_PLE_MAX_DRIFT")) {
            if (env_pmd[0] != '\0') {
                cfg.loop_ple_max_drift = std::max(0.0f, std::strtof(env_pmd, nullptr));
            }
        }
        if (const char * env_cda = std::getenv("LLAMA_LOOP_CD_ADAPTIVE")) {
            if (env_cda[0] != '\0') {
                cfg.loop_cd_adaptive = (std::atoi(env_cda) != 0);
            }
        }
        if (const char * env_cdl = std::getenv("LLAMA_LOOP_CD_PLE_LAMBDA")) {
            if (env_cdl[0] != '\0') {
                cfg.loop_cd_ple_lambda = std::clamp(std::strtof(env_cdl, nullptr), 0.0f, 1.0f);
            }
        }
        if (const char * env_cdmd = std::getenv("LLAMA_LOOP_CD_MAX_DRIFT")) {
            if (env_cdmd[0] != '\0') {
                cfg.loop_cd_max_drift = std::max(0.0f, std::strtof(env_cdmd, nullptr));
            }
        }
        if (const char * env_cs = std::getenv("LLAMA_LOOP_CODA_START")) {
            if (env_cs[0] != '\0') {
                cfg.coda_start = std::atoi(env_cs);
            }
        }
        if (const char * env_vt = std::getenv("LLAMA_LOOP_VHEAD_TILE")) {
            if (env_vt[0] != '\0') {
                cfg.vhead_tile = (std::atoi(env_vt) != 0);
            }
        }
        if (const char * env_c1 = std::getenv("LLAMA_LOOP_CODA_T1")) {
            if (env_c1[0] != '\0') {
                cfg.coda_on_t1 = (std::atoi(env_c1) != 0);
            }
        }
        if (const char * env_hs = std::getenv("LLAMA_LOOP_HALOFX_STRENGTH")) {
            if (env_hs[0] != '\0') {
                cfg.halofx_strength = std::strtof(env_hs, nullptr);
            }
        }
        if (cfg.num_passes < 1) {
            cfg.num_passes = 1;
        }
        if (cfg.num_passes > 8) {
            throw std::runtime_error("qwen4exp-loop: LLAMA_LOOP_PASSES must be in [1..8]");
        }
    }

    static std::map<std::string, st_entry> parse_safetensors_header(std::ifstream & f, uint64_t & data_base, uint64_t & file_size) {
        f.seekg(0, std::ios::end);
        file_size = (uint64_t) f.tellg();
        f.seekg(0, std::ios::beg);
        if (file_size < 16) {
            throw std::runtime_error("qwen4exp-loop: safetensors file too small");
        }
        uint64_t hlen = 0;
        f.read(reinterpret_cast<char *>(&hlen), 8);
        if (hlen == 0 || 8 + hlen > file_size || hlen > (64ULL << 20)) {
            throw std::runtime_error("qwen4exp-loop: invalid safetensors header length");
        }
        data_base = 8 + hlen;
        std::string hdr(hlen, '\0');
        f.read(&hdr[0], (std::streamsize) hlen);

        std::map<std::string, st_entry> out;
        size_t p = 0;
        skip_ws(hdr, p);
        if (p >= hdr.size() || hdr[p] != '{') {
            throw std::runtime_error("qwen4exp-loop: safetensors header must be JSON object");
        }
        ++p;
        skip_ws(hdr, p);
        while (p < hdr.size() && hdr[p] != '}') {
            std::string key = parse_json_str(hdr, p);
            skip_ws(hdr, p);
            if (p >= hdr.size() || hdr[p] != ':') throw std::runtime_error("qwen4exp-loop: expected ':'");
            ++p;
            skip_ws(hdr, p);
            if (key == "__metadata__") {
                skip_json_val(hdr, p);
            } else {
                if (p >= hdr.size() || hdr[p] != '{') throw std::runtime_error("qwen4exp-loop: expected tensor object");
                ++p;
                st_entry e;
                skip_ws(hdr, p);
                while (p < hdr.size() && hdr[p] != '}') {
                    std::string fkey = parse_json_str(hdr, p);
                    skip_ws(hdr, p);
                    if (p < hdr.size() && hdr[p] == ':') ++p;
                    skip_ws(hdr, p);
                    if (fkey == "dtype") {
                        e.dtype = parse_json_str(hdr, p);
                    } else if (fkey == "shape") {
                        if (hdr[p] != '[') throw std::runtime_error("qwen4exp-loop: expected shape array");
                        ++p;
                        skip_ws(hdr, p);
                        while (p < hdr.size() && hdr[p] != ']') {
                            e.shape.push_back((int64_t) parse_json_num(hdr, p));
                            skip_ws(hdr, p);
                            if (p < hdr.size() && hdr[p] == ',') ++p;
                            skip_ws(hdr, p);
                        }
                        if (p < hdr.size()) ++p;
                    } else if (fkey == "data_offsets") {
                        if (hdr[p] != '[') throw std::runtime_error("qwen4exp-loop: expected offsets array");
                        ++p;
                        e.off_beg = (uint64_t) parse_json_num(hdr, p);
                        skip_ws(hdr, p);
                        if (p < hdr.size() && hdr[p] == ',') ++p;
                        e.off_end = (uint64_t) parse_json_num(hdr, p);
                        skip_ws(hdr, p);
                        if (p < hdr.size() && hdr[p] == ']') ++p;
                    } else {
                        skip_json_val(hdr, p);
                    }
                    skip_ws(hdr, p);
                    if (p < hdr.size() && hdr[p] == ',') ++p;
                    skip_ws(hdr, p);
                }
                if (p < hdr.size()) ++p;
                if (e.off_end < e.off_beg || data_base + e.off_end > file_size) {
                    throw std::runtime_error("qwen4exp-loop: tensor offset out of bounds for " + key);
                }
                out.emplace(std::move(key), std::move(e));
            }
            skip_ws(hdr, p);
            if (p < hdr.size() && hdr[p] == ',') ++p;
            skip_ws(hdr, p);
        }
        return out;
    }

    static std::vector<float> read_f32_tensor(std::ifstream & f, uint64_t data_base, const st_entry & e) {
        const size_t n_bytes = (size_t) (e.off_end - e.off_beg);
        f.seekg((std::streamoff) (data_base + e.off_beg), std::ios::beg);
        if (e.dtype == "F32") {
            std::vector<float> v(n_bytes / sizeof(float));
            f.read(reinterpret_cast<char *>(v.data()), (std::streamsize) n_bytes);
            return v;
        } else if (e.dtype == "BF16") {
            std::vector<uint16_t> raw(n_bytes / 2);
            f.read(reinterpret_cast<char *>(raw.data()), (std::streamsize) n_bytes);
            std::vector<float> v(raw.size());
            for (size_t i = 0; i < raw.size(); ++i) {
                uint32_t u = ((uint32_t) raw[i]) << 16;
                std::memcpy(&v[i], &u, 4);
            }
            return v;
        } else if (e.dtype == "F16") {
            std::vector<ggml_fp16_t> raw(n_bytes / 2);
            f.read(reinterpret_cast<char *>(raw.data()), (std::streamsize) n_bytes);
            std::vector<float> v(raw.size());
            for (size_t i = 0; i < raw.size(); ++i) {
                v[i] = ggml_fp16_to_fp32(raw[i]);
            }
            return v;
        }
        throw std::runtime_error("qwen4exp-loop: unsupported safetensors dtype " + e.dtype);
    }

    static int clamp_slot(int idx, int n_slots, int t_max) {
        int hi = n_slots - 1;
        if (t_max >= 2) {
            hi = std::min(hi, t_max - 2);
        }
        if (idx < 0) return 0;
        if (idx > hi) return hi;
        return idx;
    }

    // Load all pre-folded tensors and allocate on each layer's target backend buffer type.
    void load_weights(
            int64_t n_embd,
            int64_t hc,
            int64_t ssm_hk,
            int64_t ssm_hv,
            int64_t ssm_dv,
            const std::function<ggml_backend_buffer_type_t(int)> & get_buft) {
        std::ifstream f(cfg.ckpt_path, std::ios::binary);
        if (!f.is_open()) {
            throw std::runtime_error("qwen4exp-loop: cannot open adapter file " + cfg.ckpt_path);
        }
        uint64_t data_base = 0, file_size = 0;
        auto st = parse_safetensors_header(f, data_base, file_size);

        auto req = [&](const std::string & name) -> const st_entry & {
            auto it = st.find(name);
            if (it == st.end()) {
                throw std::runtime_error("qwen4exp-loop: missing tensor " + name);
            }
            return it->second;
        };

        struct pending_tensor {
            ggml_tensor **      dst_ptr;
            std::string         name;
            int64_t             ne[3];
            int                 n_dims;
            ggml_type           dtype;
            std::vector<float>  data;
        };
        std::map<ggml_backend_buffer_type_t, std::vector<pending_tensor>> by_buft;

        auto stage_2d = [&](ggml_backend_buffer_type_t buft, ggml_tensor ** dst, const std::string & name,
                            int64_t ne0, int64_t ne1, std::vector<float> && data, ggml_type dtype = GGML_TYPE_F32) {
            if ((int64_t) data.size() != ne0 * ne1) {
                throw std::runtime_error("qwen4exp-loop: size mismatch for " + name);
            }
            by_buft[buft].push_back({ dst, name, { ne0, ne1, 1 }, 2, dtype, std::move(data) });
        };

        auto stage_3d = [&](ggml_backend_buffer_type_t buft, ggml_tensor ** dst, const std::string & name,
                            int64_t ne0, int64_t ne1, int64_t ne2, std::vector<float> && data, ggml_type dtype = GGML_TYPE_F32) {
            if ((int64_t) data.size() != ne0 * ne1 * ne2) {
                throw std::runtime_error("qwen4exp-loop: size mismatch for " + name);
            }
            by_buft[buft].push_back({ dst, name, { ne0, ne1, ne2 }, 3, dtype, std::move(data) });
        };

        // Transpose PyTorch [H, A, B] row-major -> ggml {ne0=A, ne1=B, ne2=H} (column-major in ne0)
        auto transpose_h_ab = [](const std::vector<float> & src, int64_t H, int64_t A, int64_t B) {
            std::vector<float> dst((size_t) (H * A * B));
            for (int64_t h = 0; h < H; ++h) {
                const float * s = src.data() + (size_t) h * A * B;
                float       * d = dst.data() + (size_t) h * B * A;
                for (int64_t a = 0; a < A; ++a) {
                    for (int64_t b = 0; b < B; ++b) {
                        d[(size_t) b * A + a] = s[(size_t) a * B + b];
                    }
                }
            }
            return dst;
        };

        const int T          = cfg.num_passes;
        const int n_core     = cfg.n_core();
        const int coda_start = cfg.effective_coda_start();
        const int64_t hc_dim = hc * n_embd;
        const int64_t val_dim = ssm_hv * ssm_dv;
        const int64_t key_dim = ssm_hk * ssm_dv;
        const int64_t conv_dim = 2 * key_dim + val_dim;

        const size_t n_extra_passes = (size_t) std::max(0, T - 1);
        entries.resize(n_extra_passes);
        mixers.clear();
        mixers.resize(n_extra_passes);
        for (auto & row : mixers) {
            row.resize((size_t) n_core);
        }
        core_loras.clear();
        core_loras.resize(n_extra_passes);
        for (auto & row : core_loras) {
            row.resize((size_t) n_core);
        }
        coda_loras.resize(cfg.coda_lora_layers);

        enum gdn_tile_kind { TILE_NONE = 0, TILE_QKV, TILE_Z, TILE_AB, TILE_OUT };

        auto stage_lora = [&](ggml_backend_buffer_type_t buft, qwen4exp_lora_pair & lp,
                              const std::string & pfx, int p_idx, int rem_idx, bool per_pass,
                              gdn_tile_kind tile_kind) {
            auto ia = st.find(pfx + ".lora_a");
            auto ib = st.find(pfx + ".lora_b");
            if (ia == st.end() || ib == st.end()) {
                return;
            }
            const auto & ea = ia->second; // PyTorch [rank, in_dim] -> ggml {in_dim, rank}
            const auto & eb = ib->second; // PyTorch [out_dim, rank] -> ggml {rank, out_dim}
            const int64_t rank    = ea.shape.at(0);
            const int64_t in_dim  = ea.shape.at(1);
            const int64_t out_dim = eb.shape.at(0);
            if (eb.shape.at(1) != rank) {
                throw std::runtime_error("qwen4exp-loop: lora rank mismatch at " + pfx);
            }
            auto va = read_f32_tensor(f, data_base, ea);
            auto vb = read_f32_tensor(f, data_base, eb);

            const float scale = (rank > 0 && cfg.lora_alpha > 0.0f) ? (cfg.lora_alpha / (float) rank) : 1.0f;
            std::vector<float> gate(rank, 1.0f);
            if (per_pass && p_idx >= 0 && rem_idx >= 0) {
                auto ip = st.find(pfx + ".pass_delta");
                auto ir = st.find(pfx + ".rem_delta");
                if (ip != st.end() && ir != st.end()) {
                    const int n_slots = (int) ip->second.shape.at(0);
                    const int pi = clamp_slot(p_idx,   n_slots, cfg.t_max);
                    const int ri = clamp_slot(rem_idx, n_slots, cfg.t_max);
                    auto vp = read_f32_tensor(f, data_base, ip->second);
                    auto vr = read_f32_tensor(f, data_base, ir->second);
                    for (int64_t r = 0; r < rank; ++r) {
                        gate[r] += vp[(size_t) pi * rank + r] + vr[(size_t) ri * rank + r];
                    }
                }
            }
            // Fold (gate[r] * scale) into each column r of b [out_dim, rank]
            for (int64_t o = 0; o < out_dim; ++o) {
                float * row = vb.data() + (size_t) o * rank;
                for (int64_t r = 0; r < rank; ++r) {
                    row[r] *= gate[r] * scale;
                }
            }
            if (cfg.vhead_tile && tile_kind != TILE_NONE && ssm_hk > 0 && ssm_hv > 0) {
                bool ok = true;
                if (tile_kind == TILE_QKV) {
                    ok = vhead_tile(vb, out_dim, rank, true, conv_dim - val_dim, ssm_hk, ssm_hv, ssm_dv);
                } else if (tile_kind == TILE_Z) {
                    ok = vhead_tile(vb, out_dim, rank, true, 0, ssm_hk, ssm_hv, ssm_dv);
                } else if (tile_kind == TILE_AB) {
                    ok = vhead_tile(vb, out_dim, rank, true, 0, ssm_hk, ssm_hv, 1);
                } else if (tile_kind == TILE_OUT) {
                    ok = vhead_tile(va, rank, in_dim, false, 0, ssm_hk, ssm_hv, ssm_dv);
                }
                if (!ok) {
                    throw std::runtime_error("qwen4exp-loop: GDN vhead_tile shape mismatch at " + pfx);
                }
            }
            stage_2d(buft, &lp.a, pfx + ".a", in_dim, rank, std::move(va), GGML_TYPE_BF16);
            stage_2d(buft, &lp.b, pfx + ".b", rank, out_dim, std::move(vb), GGML_TYPE_BF16);
        };

        auto stage_layer_loras = [&](ggml_backend_buffer_type_t buft, qwen4exp_layer_loras & ll,
                                     const std::string & pfx, int p_idx, int rem_idx, bool per_pass) {
            stage_lora(buft, ll.in_proj_qkv, pfx + ".linear_attn.in_proj_qkv", p_idx, rem_idx, per_pass, TILE_QKV);
            stage_lora(buft, ll.in_proj_z,   pfx + ".linear_attn.in_proj_z",   p_idx, rem_idx, per_pass, TILE_Z);
            stage_lora(buft, ll.in_proj_a,   pfx + ".linear_attn.in_proj_a",   p_idx, rem_idx, per_pass, TILE_AB);
            stage_lora(buft, ll.in_proj_b,   pfx + ".linear_attn.in_proj_b",   p_idx, rem_idx, per_pass, TILE_AB);
            stage_lora(buft, ll.out_proj,    pfx + ".linear_attn.out_proj",    p_idx, rem_idx, per_pass, TILE_OUT);
            stage_lora(buft, ll.q_proj,      pfx + ".self_attn.q_proj",        p_idx, rem_idx, per_pass, TILE_NONE);
            stage_lora(buft, ll.k_proj,      pfx + ".self_attn.k_proj",        p_idx, rem_idx, per_pass, TILE_NONE);
            stage_lora(buft, ll.v_proj,      pfx + ".self_attn.v_proj",        p_idx, rem_idx, per_pass, TILE_NONE);
            stage_lora(buft, ll.o_proj,      pfx + ".self_attn.o_proj",        p_idx, rem_idx, per_pass, TILE_NONE);
            stage_lora(buft, ll.mlp_gate,    pfx + ".mlp.gate",                p_idx, rem_idx, per_pass, TILE_NONE);
            stage_lora(buft, ll.shexp_gate,  pfx + ".mlp.shared_expert.gate_proj", p_idx, rem_idx, per_pass, TILE_NONE);
            stage_lora(buft, ll.shexp_up,    pfx + ".mlp.shared_expert.up_proj",   p_idx, rem_idx, per_pass, TILE_NONE);
            stage_lora(buft, ll.shexp_down,  pfx + ".mlp.shared_expert.down_proj", p_idx, rem_idx, per_pass, TILE_NONE);
        };

        int n_mixers_loaded = 0;

        if (cfg.mode == "depth_attnres") {
            da_entries.resize(n_extra_passes);
            da_mixers.clear();
            da_mixers.resize(n_extra_passes);
            for (auto & row : da_mixers) {
                row.resize((size_t) n_core);
            }

            auto load_da_block = [&](ggml_backend_buffer_type_t buft, qwen4exp_depth_attnres_block & blk,
                                     const std::string & pfx, bool is_entry, int pass_p, int p_idx, int rem_idx) {
                const auto & eq = req(pfx + "q_proj"); // [hc, n_embd, Q]
                const auto & ek = req(pfx + "k_proj"); // [hc, n_embd, Q]
                const int64_t Q = eq.shape.at(2);
                blk.query_dim   = (int) Q;

                auto v_qp = transpose_h_ab(read_f32_tensor(f, data_base, eq), hc, n_embd, Q);
                auto v_kp = transpose_h_ab(read_f32_tensor(f, data_base, ek), hc, n_embd, Q);

                const auto & eqpe = req(pfx + "q_pass_emb"); // [n_slots, hc, Q]
                const int n_slots = (int) eqpe.shape.at(0);
                const int pi = clamp_slot(p_idx,   n_slots, cfg.t_max);
                const int ri = clamp_slot(rem_idx, n_slots, cfg.t_max);
                auto v_qpe = read_f32_tensor(f, data_base, eqpe);
                auto v_qre = read_f32_tensor(f, data_base, req(pfx + "q_rem_emb"));
                std::vector<float> v_qemb((size_t) (hc * Q));
                for (int64_t h = 0; h < hc; ++h) {
                    for (int64_t q = 0; q < Q; ++q) {
                        const size_t off_p = ((size_t) pi * hc + h) * Q + q;
                        const size_t off_r = ((size_t) ri * hc + h) * Q + q;
                        v_qemb[(size_t) h * Q + q] = v_qpe[off_p] + v_qre[off_r];
                    }
                }

                // Slot biases for K = pass_p + 1 candidates -> ggml {K, 1, hc}
                const int64_t K = pass_p + 1;
                auto v_ab = read_f32_tensor(f, data_base, req(pfx + (is_entry ? "anchor_logit_bias" : "self_logit_bias")));
                const auto & esb = req(pfx + "slot_bias"); // [n_slots, hc]
                const int n_sb   = (int) esb.shape.at(0);
                auto v_sb = read_f32_tensor(f, data_base, esb);
                std::vector<float> v_bias((size_t) (hc * K));
                for (int64_t h = 0; h < hc; ++h) {
                    v_bias[(size_t) h * K + 0] = v_ab[(size_t) h];
                    for (int64_t c = 1; c < K; ++c) {
                        const int si = clamp_slot((int) (c - 1), n_sb, -1);
                        v_bias[(size_t) h * K + c] = v_sb[(size_t) si * hc + h];
                    }
                }

                // GroupedOnePlusRMSNorm: pre-fold (1 + weight)
                auto v_ns = read_f32_tensor(f, data_base, req(pfx + (is_entry ? "norm_s.weight" : "norm.weight")));
                for (auto & x : v_ns) x += 1.0f;
                stage_2d(buft, &blk.norm_s, pfx + "norm_s", n_embd, hc, std::move(v_ns));
                if (is_entry) {
                    auto v_na = read_f32_tensor(f, data_base, req(pfx + "norm_a.weight"));
                    for (auto & x : v_na) x += 1.0f;
                    stage_2d(buft, &blk.norm_a, pfx + "norm_a", n_embd, hc, std::move(v_na));
                }

                const auto & epa = req(pfx + (is_entry ? "entry_a" : "mix_a"));
                const auto & epb = req(pfx + (is_entry ? "entry_b" : "mix_b"));
                auto v_pa = read_f32_tensor(f, data_base, epa);
                auto v_pb = read_f32_tensor(f, data_base, epb);

                const std::string g1 = is_entry ? "g_open" : "g_state";
                const std::string g2 = is_entry ? "g_mix"  : "gamma";
                auto v_go  = read_f32_tensor(f, data_base, req(pfx + g1 + "_base"));
                auto v_gop = read_f32_tensor(f, data_base, req(pfx + g1 + "_pass"));
                auto v_gor = read_f32_tensor(f, data_base, req(pfx + g1 + "_rem"));
                auto v_gm  = read_f32_tensor(f, data_base, req(pfx + g2 + "_base"));
                auto v_gmp = read_f32_tensor(f, data_base, req(pfx + g2 + "_pass"));
                auto v_gmr = read_f32_tensor(f, data_base, req(pfx + g2 + "_rem"));
                for (int64_t j = 0; j < hc_dim; ++j) {
                    v_go[j] = std::tanh(v_go[j] + v_gop[(size_t) pi * hc_dim + j] + v_gor[(size_t) ri * hc_dim + j]);
                    v_gm[j] = std::tanh(v_gm[j] + v_gmp[(size_t) pi * hc_dim + j] + v_gmr[(size_t) ri * hc_dim + j]);
                }

                stage_3d(buft, &blk.q_proj,    pfx + "q_proj",    n_embd, Q, hc, std::move(v_qp), GGML_TYPE_BF16);
                stage_3d(buft, &blk.k_proj,    pfx + "k_proj",    n_embd, Q, hc, std::move(v_kp), GGML_TYPE_BF16);
                stage_3d(buft, &blk.q_emb_eff, pfx + "q_emb_eff", Q,      1, hc, std::move(v_qemb));
                stage_3d(buft, &blk.bias_eff,  pfx + "bias_eff",  K,      1, hc, std::move(v_bias));
                stage_2d(buft, &blk.proj_a,    pfx + "proj_a",    epa.shape.at(1), epa.shape.at(0), std::move(v_pa), GGML_TYPE_BF16);
                stage_2d(buft, &blk.proj_b,    pfx + "proj_b",    epb.shape.at(1), epb.shape.at(0), std::move(v_pb), GGML_TYPE_BF16);
                stage_2d(buft, &blk.g_open_eff, pfx + "g_open",   n_embd, hc, std::move(v_go));
                stage_2d(buft, &blk.g_mix_eff,  pfx + "g_mix",    n_embd, hc, std::move(v_gm));
            };

            for (int p = 1; p < T; ++p) {
                const int ps      = p - 1;
                const int p_idx   = p - 1;
                const int rem_idx = (T - 1) - p;
                load_da_block(get_buft(cfg.core_start), da_entries[ps], "workspace_entry.", true, p, p_idx, rem_idx);
                for (int i = 0; i < n_core; ++i) {
                    const int phys_il = cfg.core_start + i;
                    const std::string mpfx = "cross_pass_mixers." + std::to_string(phys_il) + ".";
                    if (st.count(mpfx + "q_proj")) {
                        load_da_block(get_buft(phys_il), da_mixers[ps][i], mpfx, false, p, p_idx, rem_idx);
                        if (ps == 0) n_mixers_loaded++;
                    }
                }
            }
        } else if (cfg.mode == "halofx") {
            auto buft_we = get_buft(cfg.core_start);
            auto v_carry = read_f32_tensor(f, data_base, req("carry"));
            for (auto & x : v_carry) x = std::tanh(x);
            stage_2d(buft_we, &halofx_carry, "loop.halofx.carry", 1, hc, std::move(v_carry));

            const auto & ed = req("entry.down"); // [hc, n_embd, R]
            const auto & eu = req("entry.up");   // [hc, R, n_embd]
            const int64_t R = ed.shape.at(2);
            stage_3d(buft_we, &halofx_entry.down, "loop.halofx.entry.down", n_embd, R, hc,
                     transpose_h_ab(read_f32_tensor(f, data_base, ed), hc, n_embd, R), GGML_TYPE_BF16);
            stage_3d(buft_we, &halofx_entry.up,   "loop.halofx.entry.up",   R, n_embd, hc,
                     transpose_h_ab(read_f32_tensor(f, data_base, eu), hc, R, n_embd), GGML_TYPE_BF16);

            halofx_mixers.resize(n_core);
            for (int i = 0; i < n_core; ++i) {
                if ((i % 4) == 3) {
                    const int tap = i / 4;
                    const std::string mpfx = "mixers." + std::to_string(tap) + ".";
                    if (st.count(mpfx + "down") && st.count(mpfx + "up")) {
                        auto buft = get_buft(cfg.core_start + i);
                        const auto & md = req(mpfx + "down");
                        const auto & mu = req(mpfx + "up");
                        const int64_t mR = md.shape.at(2);
                        stage_3d(buft, &halofx_mixers[i].down, "loop.halofx." + mpfx + "down", n_embd, mR, hc,
                                 transpose_h_ab(read_f32_tensor(f, data_base, md), hc, n_embd, mR), GGML_TYPE_BF16);
                        stage_3d(buft, &halofx_mixers[i].up,   "loop.halofx." + mpfx + "up",   mR, n_embd, hc,
                                 transpose_h_ab(read_f32_tensor(f, data_base, mu), hc, mR, n_embd), GGML_TYPE_BF16);
                        n_mixers_loaded++;
                    }
                }
            }
            if (cfg.halofx_strength >= 0.0f) {
                halofx_exit_gate = cfg.halofx_strength;
            } else if (st.count("exit_logit")) {
                auto v_el = read_f32_tensor(f, data_base, req("exit_logit"));
                halofx_exit_gate = 1.0f / (1.0f + std::exp(-v_el.at(0)));
            } else {
                halofx_exit_gate = 1.0f;
            }
        } else {
        for (int p = 1; p < T; ++p) {
            const int ps      = p - 1;
            const int p_idx   = p - 1;
            const int rem_idx = (T - 1) - p;

            // Workspace entry on core_start's device
            if (cfg.mode == "gated_workspace") {
                auto buft_we = get_buft(cfg.core_start);
                auto & we = entries[ps];
                auto v_ns = read_f32_tensor(f, data_base, req("workspace_entry.norm_s.weight"));
                auto v_na = read_f32_tensor(f, data_base, req("workspace_entry.norm_a.weight"));
                const auto & ea_e = req("workspace_entry.entry_a"); // [rank, 2*hc_dim]
                const auto & eb_e = req("workspace_entry.entry_b"); // [hc_dim, rank]
                auto v_ea = read_f32_tensor(f, data_base, ea_e);
                auto v_eb = read_f32_tensor(f, data_base, eb_e);
                auto v_gs = read_f32_tensor(f, data_base, req("workspace_entry.g_state_base"));
                auto v_gm = read_f32_tensor(f, data_base, req("workspace_entry.g_mix_base"));
                if (cfg.per_pass_conditioning && st.count("workspace_entry.g_state_pass")) {
                    const auto & esp = req("workspace_entry.g_state_pass");
                    const int n_slots = (int) esp.shape.at(0);
                    const int pi = clamp_slot(p_idx,   n_slots, cfg.t_max);
                    const int ri = clamp_slot(rem_idx, n_slots, cfg.t_max);
                    auto v_gsp = read_f32_tensor(f, data_base, esp);
                    auto v_gsr = read_f32_tensor(f, data_base, req("workspace_entry.g_state_rem"));
                    auto v_gmp = read_f32_tensor(f, data_base, req("workspace_entry.g_mix_pass"));
                    auto v_gmr = read_f32_tensor(f, data_base, req("workspace_entry.g_mix_rem"));
                    for (int64_t j = 0; j < hc_dim; ++j) {
                        v_gs[j] += v_gsp[(size_t) pi * hc_dim + j] + v_gsr[(size_t) ri * hc_dim + j];
                        v_gm[j] += v_gmp[(size_t) pi * hc_dim + j] + v_gmr[(size_t) ri * hc_dim + j];
                    }
                }
                for (int64_t j = 0; j < hc_dim; ++j) {
                    v_gs[j] = std::tanh(v_gs[j]);
                    if (cfg.delta_rms_match) {
                        v_gm[j] = std::tanh(v_gm[j]);
                    }
                }
                stage_2d(buft_we, &we.norm_s,  "loop.we.norm_s",  n_embd, hc, std::move(v_ns));
                stage_2d(buft_we, &we.norm_a,  "loop.we.norm_a",  n_embd, hc, std::move(v_na));
                stage_2d(buft_we, &we.entry_a, "loop.we.entry_a", ea_e.shape.at(1), ea_e.shape.at(0), std::move(v_ea), GGML_TYPE_BF16);
                stage_2d(buft_we, &we.entry_b, "loop.we.entry_b", eb_e.shape.at(1), eb_e.shape.at(0), std::move(v_eb), GGML_TYPE_BF16);
                stage_2d(buft_we, &we.gs_eff,  "loop.we.gs_eff",  n_embd, hc, std::move(v_gs));
                stage_2d(buft_we, &we.gm_eff,  "loop.we.gm_eff",  n_embd, hc, std::move(v_gm));
            }

            // Per-step cross-pass mixers (optional per step, supports both 16-mixer v3 and 4-mixer v4) + core LoRAs
            for (int i = 0; i < n_core; ++i) {
                const int phys_il = cfg.core_start + i;
                auto buft = get_buft(phys_il);
                const std::string mpfx = "core_steps." + std::to_string(i) + ".mixer.";
                if (st.count(mpfx + "norm.weight") && st.count(mpfx + "mix_a")) {
                    auto & mx = mixers[ps][i];
                    auto v_nm = read_f32_tensor(f, data_base, req(mpfx + "norm.weight"));
                    const auto & ema = req(mpfx + "mix_a"); // [rank, hc_dim]
                    const auto & emb = req(mpfx + "mix_b"); // [hc_dim, rank]
                    auto v_ma = read_f32_tensor(f, data_base, ema);
                    auto v_mb = read_f32_tensor(f, data_base, emb);
                    auto v_g  = read_f32_tensor(f, data_base, req(mpfx + "gamma"));
                    auto v_dk = read_f32_tensor(f, data_base, req(mpfx + "delta_kappa"));
                    if (cfg.per_pass_conditioning && st.count(mpfx + "gamma_pass")) {
                        const auto & egp = req(mpfx + "gamma_pass");
                        const int n_slots = (int) egp.shape.at(0);
                        const int pi = clamp_slot(p_idx,   n_slots, cfg.t_max);
                        const int ri = clamp_slot(rem_idx, n_slots, cfg.t_max);
                        auto v_gp  = read_f32_tensor(f, data_base, egp);
                        auto v_gr  = read_f32_tensor(f, data_base, req(mpfx + "gamma_rem"));
                        auto v_dkp = read_f32_tensor(f, data_base, req(mpfx + "dkappa_pass"));
                        auto v_dkr = read_f32_tensor(f, data_base, req(mpfx + "dkappa_rem"));
                        for (int64_t j = 0; j < hc_dim; ++j) {
                            v_g[j]  += v_gp[(size_t) pi * hc_dim + j]  + v_gr[(size_t) ri * hc_dim + j];
                            v_dk[j] += v_dkp[(size_t) pi * hc_dim + j] + v_dkr[(size_t) ri * hc_dim + j];
                        }
                    }
                    if (cfg.delta_rms_match) {
                        for (int64_t j = 0; j < hc_dim; ++j) {
                            v_g[j]  = std::tanh(v_g[j]);
                            v_dk[j] = std::tanh(v_dk[j]);
                        }
                    }
                    stage_2d(buft, &mx.norm,   mpfx + "norm",   n_embd, hc, std::move(v_nm));
                    stage_2d(buft, &mx.mix_a,  mpfx + "mix_a",  ema.shape.at(1), ema.shape.at(0), std::move(v_ma), GGML_TYPE_BF16);
                    stage_2d(buft, &mx.mix_b,  mpfx + "mix_b",  emb.shape.at(1), emb.shape.at(0), std::move(v_mb), GGML_TYPE_BF16);
                    stage_2d(buft, &mx.g_eff,  mpfx + "g_eff",  n_embd, hc, std::move(v_g));
                    stage_2d(buft, &mx.dk_eff, mpfx + "dk_eff", n_embd, hc, std::move(v_dk));
                    if (ps == 0) {
                        n_mixers_loaded++;
                    }
                }

                stage_layer_loras(buft, core_loras[ps][i],
                        "core_steps." + std::to_string(i) + ".layer",
                        p_idx, rem_idx, cfg.per_pass_conditioning);
            }
        }

        // Coda LoRAs on layers [coda_start .. coda_start + coda_lora_layers)
        for (int c = 0; c < cfg.coda_lora_layers; ++c) {
            const int phys_il = coda_start + c;
            if (phys_il < 0 || phys_il >= n_phys) break;
            auto buft = get_buft(phys_il);
            stage_layer_loras(buft, coda_loras[c], "coda." + std::to_string(c), -1, -1, false);
        }
        }

        // Allocate one backend buffer per device buffer type and upload
        size_t total_bytes = 0;
        size_t total_tensors = 0;
        for (auto & kv : by_buft) {
            auto buft = kv.first;
            auto & list = kv.second;
            ggml_init_params ip = {
                /* mem_size   */ ggml_tensor_overhead() * (list.size() + 4),
                /* mem_buffer */ nullptr,
                /* no_alloc   */ true,
            };
            ggml_context * ctx = ggml_init(ip);
            if (!ctx) {
                throw std::runtime_error("qwen4exp-loop: ggml_init failed");
            }
            ctxs.push_back(ctx);
            for (auto & pt : list) {
                ggml_tensor * t = (pt.n_dims == 3)
                    ? ggml_new_tensor_3d(ctx, pt.dtype, pt.ne[0], pt.ne[1], pt.ne[2])
                    : ggml_new_tensor_2d(ctx, pt.dtype, pt.ne[0], pt.ne[1]);
                ggml_set_name(t, pt.name.c_str());
                *(pt.dst_ptr) = t;
            }
            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
            if (!buf) {
                throw std::runtime_error("qwen4exp-loop: backend alloc failed");
            }
            bufs.push_back(buf);
            for (auto & pt : list) {
                ggml_tensor * t = *(pt.dst_ptr);
                if (pt.dtype == GGML_TYPE_F16) {
                    std::vector<ggml_fp16_t> h16(pt.data.size());
                    for (size_t k = 0; k < pt.data.size(); ++k) {
                        h16[k] = ggml_fp32_to_fp16(pt.data[k]);
                    }
                    ggml_backend_tensor_set(t, h16.data(), 0, ggml_nbytes(t));
                } else if (pt.dtype == GGML_TYPE_BF16) {
                    static_assert(sizeof(uint16_t) == sizeof(ggml_bf16_t), "bf16 size");
                    std::vector<uint16_t> b16(pt.data.size());
                    for (size_t k = 0; k < pt.data.size(); ++k) {
                        uint32_t u;
                        std::memcpy(&u, &pt.data[k], sizeof(u));
                        const uint32_t is_nan = (u & 0x7FFFFFFFu) > 0x7F800000u;
                        const uint32_t rne    = (u + 0x7FFFu + ((u >> 16) & 1u)) >> 16;
                        b16[k] = (uint16_t) (is_nan ? ((u >> 16) | 0x0040u) : rne);
                    }
                    ggml_backend_tensor_set(t, b16.data(), 0, ggml_nbytes(t));
                } else {
                    ggml_backend_tensor_set(t, pt.data.data(), 0, ggml_nbytes(t));
                }
                total_bytes += ggml_nbytes(t);
                total_tensors++;
            }
        }

        std::fprintf(stderr,
                "qwen4exp-loop: loaded '%s' (mode=%s, T=%d, core=[%d..%d), coda=[%d..%d), mixers=%d, vhead_tile=%d, delta_rms=%d, s_hat=%s, cd_mode=%s, cd_ref=%s, cd_rms=%s(%d), cd_adapt=%d(lam=%.2f,drift=%.2f), ple=%d(%s,beta=%.3f,decay=%.2f,alpha=%.3f,drift=%.2f), alpha=%.1f, omega=%.3f, halofx_gate=%.4f, %zu tensors, %.2f MiB across %zu buffer(s))\n",
                cfg.ckpt_path.c_str(), cfg.mode.c_str(), cfg.num_passes,
                cfg.core_start, cfg.core_end, coda_start, coda_start + cfg.coda_lora_layers,
                n_mixers_loaded, cfg.vhead_tile ? 1 : 0, cfg.delta_rms_match ? 1 : 0,
                cfg.s_hat_mode.c_str(), cfg.loop_cd_mode.c_str(), cfg.loop_cd_ref.c_str(),
                cfg.loop_cd_rms_mode.c_str(), cfg.loop_cd_rms_match ? 1 : 0,
                cfg.loop_cd_adaptive ? 1 : 0, cfg.loop_cd_ple_lambda, cfg.loop_cd_max_drift,
                cfg.ple_bridge_active() ? 1 : 0, cfg.loop_ple_mode.c_str(),
                cfg.loop_ple_beta, cfg.loop_ple_decay, cfg.loop_ple_alpha, cfg.loop_ple_max_drift,
                cfg.lora_alpha, cfg.loop_cd_omega, halofx_exit_gate, total_tensors,
                (double) total_bytes / (1024.0 * 1024.0), by_buft.size());
    }
};

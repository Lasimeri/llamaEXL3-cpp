#include "llama-kv-engram.h"
#include "llama-impl.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#endif

namespace {

// Pure IEEE-754 bit-level FP32 <-> BF16 conversions (zero F16C, zero FP16 truncation)
static inline uint16_t f32_to_bf16_rne(float x) {
    uint32_t u;
    std::memcpy(&u, &x, sizeof(u));
    const uint32_t lsb = (u >> 16) & 1u;
    const uint32_t bias = 0x7FFFu + lsb;
    const uint32_t nan_fix = ((u & 0x7FFFFFFFu) > 0x7F800000u) ? 0x00400000u : 0u;
    return (uint16_t)(((u + bias) | nan_fix) >> 16);
}

static inline float bf16_to_f32(uint16_t b) {
    const uint32_t u = (uint32_t)b << 16;
    float x;
    std::memcpy(&x, &u, sizeof(x));
    return x;
}

static inline uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

static inline uint64_t mix_token(uint64_t h, int32_t tok) {
    return splitmix64(h ^ (uint64_t)(uint32_t)tok * 0x9e3779b185ebca87ULL);
}

static inline uint64_t make_order_key(int32_t ikv, int32_t is_v, int order, uint64_t ngram_hash) {
    const uint64_t tag = ((uint64_t)(uint32_t)ikv << 8) | ((uint64_t)(is_v & 1) << 4) | (uint64_t)(order & 7);
    return splitmix64(ngram_hash ^ splitmix64(tag + 0x517cc1b727220a95ULL));
}

// Pure FP32 AVX2+FMA3 residual computation: r = x - x_q4, returning (sig_sq, err_sq)
static inline void compute_residual_and_energy(
        const float * __restrict__ x_f32,
        const float * __restrict__ x_q4,
        float       * __restrict__ r_out,
        int64_t n,
        double & sig_sq_out,
        double & err_sq_out) {
    float sig_sq = 0.0f;
    float err_sq = 0.0f;
    int64_t i = 0;
#if defined(__AVX2__) && defined(__FMA__)
    __m256 v_sig = _mm256_setzero_ps();
    __m256 v_err = _mm256_setzero_ps();
    for (; i + 8 <= n; i += 8) {
        const __m256 vx = _mm256_loadu_ps(x_f32 + i);
        const __m256 vq = _mm256_loadu_ps(x_q4 + i);
        const __m256 vr = _mm256_sub_ps(vx, vq);
        _mm256_storeu_ps(r_out + i, vr);
        v_sig = _mm256_fmadd_ps(vx, vx, v_sig);
        v_err = _mm256_fmadd_ps(vr, vr, v_err);
    }
    alignas(32) float tmp_s[8], tmp_e[8];
    _mm256_store_ps(tmp_s, v_sig);
    _mm256_store_ps(tmp_e, v_err);
    for (int k = 0; k < 8; ++k) {
        sig_sq += tmp_s[k];
        err_sq += tmp_e[k];
    }
#endif
    for (; i < n; ++i) {
        const float x = x_f32[i];
        const float r = x - x_q4[i];
        r_out[i] = r;
        sig_sq += x * x;
        err_sq += r * r;
    }
    sig_sq_out = (double)sig_sq;
    err_sq_out = (double)err_sq;
}

// Pure FP32 AVX2+FMA3 read-only subtraction of an immutable BF16 engram basis vector:
//   r -= bf16_to_f32(entry_bf16)
// Returns remaining L2 squared energy (guarantees zero retrospective drift on past KV cells!).
static inline double subtract_immutable_bf16(
        const uint16_t * __restrict__ entry_bf16,
        float          * __restrict__ r,
        int64_t                       n) {
    float rem_sq = 0.0f;
    int64_t i = 0;
#if defined(__AVX2__) && defined(__FMA__)
    __m256 v_rem = _mm256_setzero_ps();
    for (; i + 8 <= n; i += 8) {
        const __m256 vr = _mm256_loadu_ps(r + i);
        const __m128i raw16 = _mm_loadu_si128((const __m128i *)(entry_bf16 + i));
        const __m256i raw32 = _mm256_cvtepu16_epi32(raw16);
        const __m256 ve_q = _mm256_castsi256_ps(_mm256_slli_epi32(raw32, 16));
        const __m256 vr_rem = _mm256_sub_ps(vr, ve_q);
        _mm256_storeu_ps(r + i, vr_rem);
        v_rem = _mm256_fmadd_ps(vr_rem, vr_rem, v_rem);
    }
    alignas(32) float tmp_r[8];
    _mm256_store_ps(tmp_r, v_rem);
    for (int k = 0; k < 8; ++k) {
        rem_sq += tmp_r[k];
    }
#endif
    for (; i < n; ++i) {
        const float rem = r[i] - bf16_to_f32(entry_bf16[i]);
        r[i] = rem;
        rem_sq += rem * rem;
    }
    return (double)rem_sq;
}

// Pure FP32 AVX2+FMA3 write of a new BF16 engram entry and in-place residual subtraction:
//   entry_bf16 = bf16_rne(r)
//   r         -= bf16_to_f32(entry_bf16)
static inline double write_and_subtract_bf16(
        uint16_t * __restrict__ entry_bf16,
        float    * __restrict__ r,
        int64_t                 n) {
    float rem_sq = 0.0f;
    int64_t i = 0;
#if defined(__AVX2__) && defined(__FMA__)
    const __m256i v_bias_base = _mm256_set1_epi32(0x7FFF);
    const __m256i v_one = _mm256_set1_epi32(1);
    __m256 v_rem = _mm256_setzero_ps();
    for (; i + 8 <= n; i += 8) {
        const __m256 vr = _mm256_loadu_ps(r + i);
        const __m256i u = _mm256_castps_si256(vr);
        const __m256i lsb = _mm256_and_si256(_mm256_srli_epi32(u, 16), v_one);
        const __m256i rounded = _mm256_add_epi32(u, _mm256_add_epi32(v_bias_base, lsb));
        const __m256i b32 = _mm256_srli_epi32(rounded, 16);
        const __m256 ve_q = _mm256_castsi256_ps(_mm256_slli_epi32(b32, 16));
        alignas(32) uint32_t tmp_b[8];
        _mm256_store_si256((__m256i *)tmp_b, b32);
        for (int k = 0; k < 8; ++k) {
            entry_bf16[i + k] = (uint16_t)tmp_b[k];
        }
        const __m256 vr_rem = _mm256_sub_ps(vr, ve_q);
        _mm256_storeu_ps(r + i, vr_rem);
        v_rem = _mm256_fmadd_ps(vr_rem, vr_rem, v_rem);
    }
    alignas(32) float tmp_r[8];
    _mm256_store_ps(tmp_r, v_rem);
    for (int k = 0; k < 8; ++k) {
        rem_sq += tmp_r[k];
    }
#endif
    for (; i < n; ++i) {
        const float rv = r[i];
        const uint16_t b = f32_to_bf16_rne(rv);
        entry_bf16[i] = b;
        const float rem = rv - bf16_to_f32(b);
        r[i] = rem;
        rem_sq += rem * rem;
    }
    return (double)rem_sq;
}

} // namespace

llama_kv_engram_config llama_kv_engram_config::from_env() {
    llama_kv_engram_config cfg;
    if (const char * e = std::getenv("LLAMA_KV_ENGRAM")) {
        cfg.enabled = (std::atoi(e) != 0);
    }
    if (const char * p = std::getenv("LLAMA_KV_ENGRAM_PATH")) {
        if (p[0] != '\0') {
            cfg.nvme_path = p;
        }
    }
    if (const char * p = std::getenv("LLAMA_KV_ENGRAM_PERSIST")) {
        cfg.persist_file = (std::atoi(p) != 0);
    }
    if (const char * v = std::getenv("LLAMA_KV_ENGRAM_RAM_MB")) {
        const long mb = std::atol(v);
        if (mb >= 16) {
            cfg.ram_mb = (size_t)mb;
        }
    }
    if (const char * v = std::getenv("LLAMA_KV_ENGRAM_NVME_MB")) {
        const long mb = std::atol(v);
        if (mb >= 64) {
            cfg.nvme_mb = (size_t)mb;
        }
    }
    if (const char * v = std::getenv("LLAMA_KV_ENGRAM_TAU")) {
        const float t = std::strtof(v, nullptr);
        if (t >= 0.0f && t <= 1.0f) {
            cfg.tau_base = t;
        }
    }
    if (const char * v = std::getenv("LLAMA_KV_ENGRAM_SCALE_K")) {
        cfg.scale_k = std::strtof(v, nullptr);
    }
    if (const char * v = std::getenv("LLAMA_KV_ENGRAM_SCALE_V")) {
        cfg.scale_v = std::strtof(v, nullptr);
    }
    if (const char * v = std::getenv("LLAMA_KV_ENGRAM_STATS")) {
        cfg.log_stats = (std::atoi(v) != 0);
    }
    return cfg;
}

llama_kv_engram::llama_kv_engram(
        const llama_kv_engram_config & cfg,
        const std::vector<int32_t>   & layer_ids,
        uint32_t                       kv_size,
        uint32_t                       n_stream,
        const std::vector<int32_t>   & d_k_per_layer,
        const std::vector<int32_t>   & d_v_per_layer)
    : cfg_(cfg),
      kv_size_(kv_size),
      n_stream_(n_stream),
      total_cells_(kv_size * n_stream),
      n_kv_layers_((int32_t)layer_ids.size()),
      ikv_to_il_(layer_ids),
      d_k_(d_k_per_layer),
      d_v_(d_v_per_layer) {

    d_max_ = 32;
    kv_elems_per_cell_ = 0;
    for (int32_t ikv = 0; ikv < n_kv_layers_; ++ikv) {
        il_to_ikv_[layer_ids[ikv]] = ikv;
        d_max_ = std::max(d_max_, std::max(d_k_[ikv], d_v_[ikv]));
        kv_elems_per_cell_ += (uint64_t)d_k_[ikv] + (uint64_t)d_v_[ikv];
    }
    // Pad slot width to 32 BF16 elements (64 bytes, cache-line aligned)
    slot_elems_ = (size_t)((d_max_ + 31) & ~31);
    slot_bytes_ = slot_elems_ * sizeof(uint16_t);

    // Compute Tier-2 RAM and Tier-3 NVMe slot budgets
    const size_t ram_bytes  = cfg_.ram_mb * 1024ULL * 1024ULL;
    const size_t nvme_bytes = cfg_.nvme_mb * 1024ULL * 1024ULL;
    ram_cap_slots_  = (uint32_t)std::max<size_t>(1024, ram_bytes / slot_bytes_);
    nvme_max_slots_ = (uint32_t)std::max<size_t>(ram_cap_slots_, nvme_bytes / slot_bytes_);

    // Initial dynamic parameter split across the 5 orders:
    //   0=Unigram (5%), 1=Bigram (10%), 2=Trigram (15%), 3=Quadgram (20%), 4=Infini-gram (50%)
    active_param_budget_ = std::min<uint32_t>(nvme_max_slots_, std::max<uint32_t>(4096u, ram_cap_slots_ / 2u));
    active_order_width_  = GGML_KV_ENGRAM_N_ORDERS;
    static constexpr double init_frac[GGML_KV_ENGRAM_N_ORDERS] = { 0.05, 0.10, 0.15, 0.20, 0.50 };
    for (int o = 0; o < GGML_KV_ENGRAM_N_ORDERS; ++o) {
        order_cap_[o] = std::max<uint32_t>(256, (uint32_t)(active_param_budget_ * init_frac[o]));
    }
    active_refcount_.assign(nvme_max_slots_, 0u);

    // Open Tier-3 NVMe backing arena
    std::string path = cfg_.nvme_path;
    if (!cfg_.persist_file) {
        char pid_buf[64];
        std::snprintf(pid_buf, sizeof(pid_buf), ".pid%d", (int)getpid());
        path += pid_buf;
    }
    nvme_fd_ = ::open(path.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0644);
    if (nvme_fd_ < 0) {
        char fallback[128];
        std::snprintf(fallback, sizeof(fallback), "/tmp/llama-kv-engram.%d.bf16", (int)getpid());
        path = fallback;
        nvme_fd_ = ::open(path.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0644);
    }
    if (nvme_fd_ >= 0 && !cfg_.persist_file) {
        // Unlink immediately so crash/exit never leaves orphaned NVMe files
        ::unlink(path.c_str());
    }

    // Allocate Tier-2 bounded RAM hot cache slab + O(1) direct slot_to_ram lookup table
    ram_slab_.resize((size_t)ram_cap_slots_ * slot_elems_, 0);
    ram_meta_.resize(ram_cap_slots_);
    slot_to_ram_.assign(nvme_max_slots_, INVALID_SLOT);

    // Fixed-address per-layer zero-copy ID tables, live metadata, and decode write-back slots
    // (allocated once for lifetime -> 100% CUDA-graph-capturable with zero realloc or H2D copy!)
    zc_layer_stride_ = (size_t)total_cells_ * GGML_KV_ENGRAM_N_ORDERS;
    zc_k_ids_flat_.assign((size_t)n_kv_layers_ * zc_layer_stride_, -1);
    zc_v_ids_flat_.assign((size_t)n_kv_layers_ * zc_layer_stride_, -1);
    zc_meta_.resize(n_kv_layers_);
    for (int32_t ikv = 0; ikv < n_kv_layers_; ++ikv) {
        std::memset(&zc_meta_[ikv], 0, sizeof(ggml_kv_engram_layer_meta));
        zc_meta_[ikv].n_engram_cells = 0;
        zc_meta_[ikv].d_k_total      = (int32_t)slot_elems_;
        zc_meta_[ikv].d_v_total      = (int32_t)slot_elems_;
        zc_meta_[ikv].scale_k        = cfg_.scale_k;
        zc_meta_[ikv].scale_v        = cfg_.scale_v;
    }
    decode_slots_.resize((size_t)n_kv_layers_ * 2);
    std::memset(decode_slots_.data(), 0, decode_slots_.size() * sizeof(ggml_kv_engram_decode_write_slot));
    vram_sync_ = std::make_unique<ggml_kv_engram_vram_sync>();
    std::memset(vram_sync_.get(), 0, sizeof(ggml_kv_engram_vram_sync));
    zc_valid_cells_.assign(n_kv_layers_, 0);
    zc_epoch_.assign(n_kv_layers_, 0ULL);

    // Lazy chunk arrays for cell token keys and per-layer cell metadata
    const uint32_t n_chunks = (total_cells_ + CHUNK_SIZE - 1) >> CHUNK_SHIFT;
    token_chunks_.resize(n_chunks);
    layer_cell_chunks_.resize(n_kv_layers_);
    for (int32_t ikv = 0; ikv < n_kv_layers_; ++ikv) {
        layer_cell_chunks_[ikv].resize(n_chunks);
    }

    // Prepare stable C-ABI hook descriptors
    hooks_write_k_.resize(n_kv_layers_);
    hooks_write_v_.resize(n_kv_layers_);
    hooks_attn_.resize(n_kv_layers_);
    const size_t zc_ids_bytes   = zc_k_ids_flat_.size() * sizeof(int32_t);
    const size_t ram_slab_bytes = ram_slab_.size() * sizeof(uint16_t);
    const size_t meta_bytes     = zc_meta_.size() * sizeof(ggml_kv_engram_layer_meta);
    const size_t dslots_bytes   = decode_slots_.size() * sizeof(ggml_kv_engram_decode_write_slot);
    for (int32_t ikv = 0; ikv < n_kv_layers_; ++ikv) {
        const int32_t il = layer_ids[ikv];
        hooks_write_k_[ikv] = {
            GGML_KV_ENGRAM_MAGIC_WRITE, il, 0, this, &llama_kv_engram::cb_on_kv_write,
            &decode_slots_[(size_t)ikv * 2 + 0], decode_slots_.data(), dslots_bytes, nullptr
        };
        hooks_write_v_[ikv] = {
            GGML_KV_ENGRAM_MAGIC_WRITE, il, 1, this, &llama_kv_engram::cb_on_kv_write,
            &decode_slots_[(size_t)ikv * 2 + 1], decode_slots_.data(), dslots_bytes, nullptr
        };
        hooks_attn_[ikv]    = {
            GGML_KV_ENGRAM_MAGIC_ATTN, il, this,
            &llama_kv_engram::cb_prepare_layer_tile,
            &llama_kv_engram::cb_release_layer_tile,
            &llama_kv_engram::cb_prefetch_next,
            zc_k_ids_flat_.data() + (size_t)ikv * zc_layer_stride_,
            zc_v_ids_flat_.data() + (size_t)ikv * zc_layer_stride_,
            zc_k_ids_flat_.data(),
            zc_v_ids_flat_.data(),
            zc_ids_bytes,
            ram_slab_.data(),
            ram_slab_bytes,
            &zc_meta_[ikv],
            zc_meta_.data(),
            meta_bytes,
            vram_sync_.get(),
            (ikv == 0) ? 1 : 0,
            nullptr
        };
    }

    // Launch background async NVMe -> RAM prefetch worker thread
    pf_thread_ = std::thread(&llama_kv_engram::prefetch_worker_loop, this);

    LLAMA_LOG_INFO(
        "kv_engram: ENABLED (5-order BF16 residual repair: Unigram/Bigram/Trigram/Quadgram/Infini-gram)\n"
        "kv_engram:   layers=%d, total_cells=%u, d_max=%d, slot_bytes=%zu B\n"
        "kv_engram:   Tier-2 RAM hot cache=%zu MiB (%u slots), Tier-3 NVMe arena=%zu MiB (%u slots, fd=%d)\n"
        "kv_engram:   dynamic controller tau_base=%.4f, scale_k=%.2f, scale_v=%.2f\n",
        n_kv_layers_, total_cells_, d_max_, slot_bytes_,
        cfg_.ram_mb, ram_cap_slots_, cfg_.nvme_mb, nvme_max_slots_, nvme_fd_,
        cfg_.tau_base, cfg_.scale_k, cfg_.scale_v);
}

llama_kv_engram::~llama_kv_engram() {
    drain_pending_decode_writes();
    {
        std::lock_guard<std::mutex> lk(pf_mtx_);
        pf_stop_ = true;
    }
    pf_cv_.notify_all();
    if (pf_thread_.joinable()) {
        pf_thread_.join();
    }
    if (cfg_.log_stats) {
        log_summary("shutdown");
    }
    // Cleanly unregister any CUDA-mapped pinned host buffers before vector destructors free them
    if (!hooks_attn_.empty() && hooks_attn_[0].unregister_host) {
        auto fn = hooks_attn_[0].unregister_host;
        fn(ram_slab_.data());
        fn(zc_k_ids_flat_.data());
        fn(zc_v_ids_flat_.data());
        fn(zc_meta_.data());
        if (vram_sync_) fn(vram_sync_.get());
    }
    if (!hooks_write_k_.empty() && hooks_write_k_[0].unregister_host) {
        hooks_write_k_[0].unregister_host(decode_slots_.data());
    }
    if (nvme_fd_ >= 0) {
        ::close(nvme_fd_);
        nvme_fd_ = -1;
    }
}

void llama_kv_engram::mark_vram_slot_dirty_locked(uint32_t ridx) {
    if (!vram_sync_) return;
    if (ridx + 1u > vram_sync_->max_slot) {
        vram_sync_->max_slot = ridx + 1u;
    }
    if (vram_sync_->full_sync) return;
    const uint32_t c = vram_sync_->count;
    if (c < GGML_KV_ENGRAM_DIRTY_CAP) {
        vram_sync_->slots[c] = ridx;
        __atomic_store_n(&vram_sync_->count, c + 1u, __ATOMIC_RELEASE);
    } else {
        __atomic_store_n(&vram_sync_->full_sync, 1u, __ATOMIC_RELEASE);
    }
}

void llama_kv_engram::drain_pending_decode_writes() {
    for (auto & s : decode_slots_) {
        if (__atomic_load_n(&s.pending, __ATOMIC_ACQUIRE) != 0u) {
            if (s.nc > 0 && s.nc <= GGML_KV_ENGRAM_MAX_DECODE_D && s.cell_idx >= 0) {
                handle_kv_write(s.il, s.is_v, s.cell_idx, s.src_f32, s.q_row, s.nc, (enum ggml_type)s.dst_type);
            }
            __atomic_store_n(&s.pending, 0u, __ATOMIC_RELEASE);
        }
    }
}

void llama_kv_engram::clear_zc_owner_ref(uint32_t owner_ref) {
    if (owner_ref == OWNER_NONE) return;
    const int32_t  is_v     = (int32_t)((owner_ref >> 30) & 1u);
    const int32_t  ikv      = (int32_t)((owner_ref >> 25) & 31u);
    const int32_t  order    = (int32_t)((owner_ref >> 22) & 7u);
    const uint32_t cell_idx = owner_ref & 0x3FFFFFu;
    if (ikv < 0 || ikv >= n_kv_layers_ || order < 0 || order >= GGML_KV_ENGRAM_N_ORDERS || cell_idx >= total_cells_) {
        return;
    }
    int32_t * arr = (is_v ? zc_v_ids_flat_.data() : zc_k_ids_flat_.data()) + (size_t)ikv * zc_layer_stride_;
    __atomic_store_n(&arr[(size_t)cell_idx * GGML_KV_ENGRAM_N_ORDERS + (size_t)order], -1, __ATOMIC_RELEASE);
}

void llama_kv_engram::sync_zc_epochs_if_needed() {
    const uint64_t cur_ep = evict_epoch_.load(std::memory_order_acquire);
    uint32_t cur_slots_max = 0;
    {
        std::lock_guard<std::mutex> slk(store_mtx_);
        cur_slots_max = nvme_next_slot_;
    }
    if (cur_slots_max == 0) return;

    std::lock_guard<std::mutex> stg_lk(stage_mtx_);
    for (int32_t ikv = 0; ikv < n_kv_layers_; ++ikv) {
        const int32_t n_valid = zc_valid_cells_[ikv];
        if (n_valid <= 0 || zc_epoch_[ikv] == cur_ep) continue;
        int32_t * zk = zc_k_ids_flat_.data() + (size_t)ikv * zc_layer_stride_;
        int32_t * zv = zc_v_ids_flat_.data() + (size_t)ikv * zc_layer_stride_;
        std::shared_lock<std::shared_mutex> rlk(meta_mtx_);
        std::lock_guard<std::mutex> clk(cache_mtx_);
        for (int32_t c = 0; c < n_valid; ++c) {
            const cell_engram_meta * cm = get_cell_meta(ikv, (uint32_t)c);
            int32_t * k_dst = zk + (size_t)c * GGML_KV_ENGRAM_N_ORDERS;
            int32_t * v_dst = zv + (size_t)c * GGML_KV_ENGRAM_N_ORDERS;
            for (int o = 0; o < GGML_KV_ENGRAM_N_ORDERS; ++o) {
                if (!cm) { k_dst[o] = -1; v_dst[o] = -1; continue; }
                const uint32_t ks = cm->k_slot[o];
                if (ks != INVALID_SLOT && ks < cur_slots_max) {
                    const uint32_t ridx = slot_to_ram_[ks];
                    if (ridx != INVALID_SLOT) {
                        ram_meta_[ridx].ref_bit = ram_meta_[ridx].shared ? 2 : 1;
                        k_dst[o] = (int32_t)ridx;
                    } else {
                        // NEVER re-hydrate cold NVMe slots during epoch sync (prevents Belady thrashing!)
                        k_dst[o] = -1;
                    }
                } else {
                    k_dst[o] = -1;
                }
                const uint32_t vs = cm->v_slot[o];
                if (vs != INVALID_SLOT && vs < cur_slots_max) {
                    const uint32_t ridx = slot_to_ram_[vs];
                    if (ridx != INVALID_SLOT) {
                        ram_meta_[ridx].ref_bit = ram_meta_[ridx].shared ? 2 : 1;
                        v_dst[o] = (int32_t)ridx;
                    } else {
                        v_dst[o] = -1;
                    }
                } else {
                    v_dst[o] = -1;
                }
            }
        }
        zc_epoch_[ikv] = cur_ep;
    }
}

int32_t llama_kv_engram::layer_to_ikv(int32_t il) const {
    auto it = il_to_ikv_.find(il);
    return it == il_to_ikv_.end() ? -1 : it->second;
}

ggml_kv_engram_write_hook * llama_kv_engram::get_write_hook(int32_t il, bool is_v) {
    const int32_t ikv = layer_to_ikv(il);
    if (ikv < 0) return nullptr;
    return is_v ? &hooks_write_v_[ikv] : &hooks_write_k_[ikv];
}

ggml_kv_engram_attn_hook * llama_kv_engram::get_attn_hook(int32_t il) {
    const int32_t ikv = layer_to_ikv(il);
    if (ikv < 0) return nullptr;
    return &hooks_attn_[ikv];
}

llama_kv_engram::cell_token_keys * llama_kv_engram::ensure_token_keys(uint32_t global_cell) {
    if (global_cell >= total_cells_) return nullptr;
    const uint32_t ci = global_cell >> CHUNK_SHIFT;
    const uint32_t co = global_cell & (CHUNK_SIZE - 1);
    {
        std::shared_lock<std::shared_mutex> rlk(meta_mtx_);
        if (token_chunks_[ci]) {
            return &token_chunks_[ci][co];
        }
    }
    std::unique_lock<std::shared_mutex> wlk(meta_mtx_);
    if (!token_chunks_[ci]) {
        token_chunks_[ci] = std::make_unique<cell_token_keys[]>(CHUNK_SIZE);
    }
    return &token_chunks_[ci][co];
}

const llama_kv_engram::cell_token_keys * llama_kv_engram::get_token_keys(uint32_t global_cell) const {
    if (global_cell >= total_cells_) return nullptr;
    const uint32_t ci = global_cell >> CHUNK_SHIFT;
    const uint32_t co = global_cell & (CHUNK_SIZE - 1);
    if (!token_chunks_[ci]) return nullptr;
    return &token_chunks_[ci][co];
}

llama_kv_engram::cell_engram_meta * llama_kv_engram::ensure_cell_meta(int32_t ikv, uint32_t global_cell) {
    if (ikv < 0 || ikv >= n_kv_layers_ || global_cell >= total_cells_) return nullptr;
    const uint32_t ci = global_cell >> CHUNK_SHIFT;
    const uint32_t co = global_cell & (CHUNK_SIZE - 1);
    {
        std::shared_lock<std::shared_mutex> rlk(meta_mtx_);
        if (layer_cell_chunks_[ikv][ci]) {
            return &layer_cell_chunks_[ikv][ci][co];
        }
    }
    std::unique_lock<std::shared_mutex> wlk(meta_mtx_);
    if (!layer_cell_chunks_[ikv][ci]) {
        layer_cell_chunks_[ikv][ci] = std::make_unique<cell_engram_meta[]>(CHUNK_SIZE);
    }
    return &layer_cell_chunks_[ikv][ci][co];
}

const llama_kv_engram::cell_engram_meta * llama_kv_engram::get_cell_meta(int32_t ikv, uint32_t global_cell) const {
    if (ikv < 0 || ikv >= n_kv_layers_ || global_cell >= total_cells_) return nullptr;
    const uint32_t ci = global_cell >> CHUNK_SHIFT;
    const uint32_t co = global_cell & (CHUNK_SIZE - 1);
    if (!layer_cell_chunks_[ikv][ci]) return nullptr;
    return &layer_cell_chunks_[ikv][ci][co];
}

void llama_kv_engram::on_apply_ubatch(
        const llama_ubatch          & ubatch,
        const std::vector<uint32_t> & cell_indices,
        uint32_t                      stream_idx,
        const llama_kv_cells        & cells) {
    // 1. Ingest any pending GPU-staged single-token decode writes from the previous token FIRST
    //    (while previous token's cell keys are intact and before next CUDA graph replay!)
    drain_pending_decode_writes();

    const uint32_t n_tokens = std::min<uint32_t>(ubatch.n_tokens, (uint32_t)cell_indices.size());
    if (n_tokens == 0) return;

    active_cells_.store(cells.get_used(), std::memory_order_relaxed);

    for (uint32_t i = 0; i < n_tokens; ++i) {
        const uint32_t local_cell  = cell_indices[i];
        const uint32_t global_cell = stream_idx * kv_size_ + local_cell;
        cell_token_keys * tk = ensure_token_keys(global_cell);
        if (!tk) continue;

        const llama_seq_id seq_id = ubatch.seq_id[i][0];
        const llama_pos    pos    = ubatch.pos[i];
        const int32_t      tok0   = (ubatch.token && !(ubatch.is_mixed() && ubatch.type[i]))
            ? (int32_t)ubatch.token[i]
            : (int32_t)(0x7F000000 ^ (uint32_t)pos);

        // Gather up to 3 immediate predecessor tokens + rolling Infini-gram suffix (up to 32 tokens)
        int32_t hist[32];
        int     hist_len = 1;
        hist[0] = tok0;
        const int max_back = (int)std::min<llama_pos>(pos, 31);
        for (int d = 1; d <= max_back; ++d) {
            const llama_token prev = cells.seq_pos_tok_le(seq_id, pos - d);
            if (prev == LLAMA_TOKEN_NULL) break;
            hist[hist_len++] = (int32_t)prev;
        }

        // Order 0: Unigram
        uint64_t h1 = mix_token(0x1111111111111111ULL, hist[0]);
        tk->key[0] = h1;
        tk->valid_mask = 1u;

        // Order 1: Bigram
        if (hist_len >= 2) {
            uint64_t h2 = mix_token(mix_token(0x2222222222222222ULL, hist[1]), hist[0]);
            tk->key[1] = h2;
            tk->valid_mask |= (1u << 1);
        }
        // Order 2: Trigram
        if (hist_len >= 3) {
            uint64_t h3 = mix_token(mix_token(mix_token(0x3333333333333333ULL, hist[2]), hist[1]), hist[0]);
            tk->key[2] = h3;
            tk->valid_mask |= (1u << 2);
        }
        // Order 3: Quadgram
        if (hist_len >= 4) {
            uint64_t h4 = mix_token(mix_token(mix_token(mix_token(0x4444444444444444ULL, hist[3]), hist[2]), hist[1]), hist[0]);
            tk->key[3] = h4;
            tk->valid_mask |= (1u << 3);
        }
        // Order 4: Infini-gram (variable-length suffix hash over up to 32 tokens + position/seq mix)
        uint64_t h_inf = 0x5555555555555555ULL;
        for (int d = hist_len - 1; d >= 0; --d) {
            h_inf = mix_token(h_inf, hist[d]);
        }
        // Incorporate cell_pos bucket so distinct high-distortion occurrences at long distance don't alias
        h_inf = splitmix64(h_inf ^ ((uint64_t)(uint32_t)pos << 32) ^ (uint64_t)(uint32_t)seq_id);
        tk->key[4] = h_inf;
        tk->valid_mask |= (1u << 4);
    }

    // 2. Keep fixed mapped zero-copy ID tables coherent with Tier-2 RAM before next CUDA graph launch
    sync_zc_epochs_if_needed();
}

void llama_kv_engram::on_clear() {
    // Full 1:1 reset mirroring standard KV-cache clear / model reload / full compaction:
    // clears all pending GPU decode write slots, all cell metadata, all 5-order hash maps,
    // Tier-2 RAM hot cache mappings, Tier-3 NVMe slot cursor, and dynamic controller state.
    for (auto & s : decode_slots_) {
        __atomic_store_n(&s.pending, 0u, __ATOMIC_RELEASE);
    }
    {
        std::lock_guard<std::mutex> pflk(pf_mtx_);
        pf_queue_.clear();
    }
    {
        std::unique_lock<std::shared_mutex> wlk(meta_mtx_);
        for (auto & c : token_chunks_) c.reset();
        for (auto & lc : layer_cell_chunks_) {
            for (auto & c : lc) c.reset();
        }
        active_cells_.store(0, std::memory_order_relaxed);
    }
    {
        std::lock_guard<std::mutex> stg_lk(stage_mtx_);
        for (int32_t ikv = 0; ikv < n_kv_layers_; ++ikv) {
            const int32_t nv = zc_valid_cells_[ikv];
            if (nv > 0) {
                const size_t n_clr = (size_t)nv * GGML_KV_ENGRAM_N_ORDERS;
                int32_t * zk = zc_k_ids_flat_.data() + (size_t)ikv * zc_layer_stride_;
                int32_t * zv = zc_v_ids_flat_.data() + (size_t)ikv * zc_layer_stride_;
                std::fill(zk, zk + n_clr, -1);
                std::fill(zv, zv + n_clr, -1);
            }
            zc_valid_cells_[ikv] = 0;
            zc_epoch_[ikv]       = 0ULL;
            __atomic_store_n(&zc_meta_[ikv].n_engram_cells, 0, __ATOMIC_RELEASE);
        }
    }
    {
        std::lock_guard<std::mutex> clk(cache_mtx_);
        std::fill(slot_to_ram_.begin(), slot_to_ram_.end(), INVALID_SLOT);
        for (auto & rm : ram_meta_) {
            rm = ram_cache_slot{};
        }
        clock_hand_ = 0;
        if (vram_sync_) {
            __atomic_store_n(&vram_sync_->count,     0u, __ATOMIC_RELEASE);
            __atomic_store_n(&vram_sync_->full_sync, 0u, __ATOMIC_RELEASE);
            __atomic_store_n(&vram_sync_->max_slot,  0u, __ATOMIC_RELEASE);
        }
        evict_epoch_.fetch_add(1ULL, std::memory_order_release);
    }
    {
        std::lock_guard<std::mutex> slk(store_mtx_);
        for (int o = 0; o < GGML_KV_ENGRAM_N_ORDERS; ++o) {
            order_maps_[o].clear();
        }
        nvme_next_slot_ = 0;
        free_slots_.clear();
        std::fill(active_refcount_.begin(), active_refcount_.end(), 0u);
        ema_rel_err_     = 0.08;
        ema_redundancy_  = 0.0;
        last_ctrl_cells_ = 0;
        last_n_kv_elems_ = 0;
        recalculate_repair_requirements_locked(/*force_contract_sweep=*/false);
    }
    if (cfg_.log_stats) {
        LLAMA_LOG_INFO("kv_engram: RESET complete (all 5 orders, RAM slab index, NVMe cursor, and cell tables cleared)\n");
    }
}

void llama_kv_engram::on_cell_rm(uint32_t global_cell) {
    if (global_cell >= total_cells_) return;
    std::vector<uint32_t> removed_slots;
    removed_slots.reserve((size_t)n_kv_layers_ * GGML_KV_ENGRAM_N_ORDERS * 2);
    bool was_active = false;
    {
        std::shared_lock<std::shared_mutex> rlk(meta_mtx_);
        const uint32_t ci = global_cell >> CHUNK_SHIFT;
        const uint32_t co = global_cell & (CHUNK_SIZE - 1);
        if (token_chunks_[ci]) {
            was_active = (token_chunks_[ci][co].valid_mask != 0);
            token_chunks_[ci][co] = cell_token_keys{};
        }
        for (int32_t ikv = 0; ikv < n_kv_layers_; ++ikv) {
            if (layer_cell_chunks_[ikv][ci]) {
                cell_engram_meta & cm = layer_cell_chunks_[ikv][ci][co];
                for (int o = 0; o < GGML_KV_ENGRAM_N_ORDERS; ++o) {
                    if (cm.k_slot[o] != INVALID_SLOT) removed_slots.push_back(cm.k_slot[o]);
                    if (cm.v_slot[o] != INVALID_SLOT) removed_slots.push_back(cm.v_slot[o]);
                }
                cm = cell_engram_meta{};
            }
        }
    }
    if (was_active) {
        uint32_t cur = active_cells_.load(std::memory_order_relaxed);
        while (cur > 0 && !active_cells_.compare_exchange_weak(cur, cur - 1, std::memory_order_relaxed)) {}
    }
    if (!removed_slots.empty() || was_active) {
        {
            std::lock_guard<std::mutex> stg_lk(stage_mtx_);
            const size_t base = (size_t)global_cell * GGML_KV_ENGRAM_N_ORDERS;
            for (int32_t ikv = 0; ikv < n_kv_layers_; ++ikv) {
                if ((int32_t)global_cell < zc_valid_cells_[ikv]) {
                    int32_t * zk = zc_k_ids_flat_.data() + (size_t)ikv * zc_layer_stride_;
                    int32_t * zv = zc_v_ids_flat_.data() + (size_t)ikv * zc_layer_stride_;
                    for (int o = 0; o < GGML_KV_ENGRAM_N_ORDERS; ++o) {
                        zk[base + o] = -1;
                        zv[base + o] = -1;
                    }
                }
            }
        }
        std::lock_guard<std::mutex> slk(store_mtx_);
        for (uint32_t sid : removed_slots) {
            if (sid < active_refcount_.size() && active_refcount_[sid] > 0) {
                active_refcount_[sid]--;
            }
        }
        const uint32_t cur_cells = active_cells_.load(std::memory_order_relaxed);
        const uint32_t diff = cur_cells > last_ctrl_cells_ ? (cur_cells - last_ctrl_cells_) : (last_ctrl_cells_ - cur_cells);
        if (diff >= 16u) {
            recalculate_repair_requirements_locked(false);
        }
    }
}

void llama_kv_engram::on_cell_cp(uint32_t src_global_cell, uint32_t dst_global_cell) {
    if (src_global_cell >= total_cells_ || dst_global_cell >= total_cells_) return;
    cell_token_keys tk_copy{};
    bool has_tk = false;
    {
        std::shared_lock<std::shared_mutex> rlk(meta_mtx_);
        if (const auto * src_tk = get_token_keys(src_global_cell)) {
            tk_copy = *src_tk;
            has_tk = true;
        }
    }
    if (has_tk) {
        if (auto * dst_tk = ensure_token_keys(dst_global_cell)) {
            *dst_tk = tk_copy;
        }
    }
    std::vector<uint32_t> dec_slots;
    std::vector<uint32_t> inc_slots;
    for (int32_t ikv = 0; ikv < n_kv_layers_; ++ikv) {
        cell_engram_meta cm_copy;
        bool has_cm = false;
        {
            std::shared_lock<std::shared_mutex> rlk(meta_mtx_);
            if (const auto * src_cm = get_cell_meta(ikv, src_global_cell)) {
                cm_copy = *src_cm;
                has_cm = true;
            }
        }
        if (has_cm) {
            if (auto * dst_cm = ensure_cell_meta(ikv, dst_global_cell)) {
                for (int o = 0; o < GGML_KV_ENGRAM_N_ORDERS; ++o) {
                    if (dst_cm->k_slot[o] != INVALID_SLOT) dec_slots.push_back(dst_cm->k_slot[o]);
                    if (dst_cm->v_slot[o] != INVALID_SLOT) dec_slots.push_back(dst_cm->v_slot[o]);
                    if (cm_copy.k_slot[o] != INVALID_SLOT) inc_slots.push_back(cm_copy.k_slot[o]);
                    if (cm_copy.v_slot[o] != INVALID_SLOT) inc_slots.push_back(cm_copy.v_slot[o]);
                }
                *dst_cm = cm_copy;
            }
        }
    }
    if (!dec_slots.empty() || !inc_slots.empty()) {
        {
            std::lock_guard<std::mutex> slk(store_mtx_);
            adjust_refcounts_locked(dec_slots, inc_slots);
        }
        if (!inc_slots.empty()) {
            std::lock_guard<std::mutex> clk(cache_mtx_);
            for (uint32_t sid : inc_slots) {
                if (sid < slot_to_ram_.size()) {
                    const uint32_t ridx = slot_to_ram_[sid];
                    if (ridx != INVALID_SLOT) {
                        ram_meta_[ridx].owner_ref = OWNER_NONE;
                        ram_meta_[ridx].shared    = 1;
                    }
                }
            }
        }
    }
}

void llama_kv_engram::nvme_write_slot(uint32_t slot_id, const uint16_t * data) {
    if (nvme_fd_ < 0) return;
    const off_t off = (off_t)slot_id * (off_t)slot_bytes_;
    const ssize_t n = ::pwrite(nvme_fd_, data, slot_bytes_, off);
    (void)n;
}

void llama_kv_engram::nvme_read_slot(uint32_t slot_id, uint16_t * data) {
    if (nvme_fd_ < 0) {
        std::memset(data, 0, slot_bytes_);
        return;
    }
    const off_t off = (off_t)slot_id * (off_t)slot_bytes_;
    const ssize_t n = ::pread(nvme_fd_, data, slot_bytes_, off);
    if (n < (ssize_t)slot_bytes_) {
        const size_t got = n > 0 ? (size_t)n : 0;
        std::memset((char *)data + got, 0, slot_bytes_ - got);
    }
}

uint16_t * llama_kv_engram::ram_acquire_locked(uint32_t slot_id, bool is_new_write, bool is_prefetch) {
    const uint32_t existing = slot_to_ram_[slot_id];
    if (existing != INVALID_SLOT) {
        ram_meta_[existing].ref_bit = ram_meta_[existing].shared ? 2 : 1;
        if (!is_prefetch) {
            std::lock_guard<std::mutex> slk(stats_mtx_);
            stats_.ram_hits++;
        }
        return ram_slab_.data() + (size_t)existing * slot_elems_;
    }

    // 2-level Clock-LRU victim selection within bounded Tier-2 RAM budget:
    // Shared basis orders (0..3) carry ref_bit=2 so cold unique Order-4 slots evict first.
    uint32_t victim = 0;
    while (true) {
        ram_cache_slot & m = ram_meta_[clock_hand_];
        if (m.slot_id == INVALID_SLOT || m.ref_bit == 0) {
            victim = clock_hand_;
            clock_hand_ = (clock_hand_ + 1) % ram_cap_slots_;
            break;
        }
        m.ref_bit--;
        clock_hand_ = (clock_hand_ + 1) % ram_cap_slots_;
    }

    ram_cache_slot & vm = ram_meta_[victim];
    uint16_t * dst = ram_slab_.data() + (size_t)victim * slot_elems_;
    if (vm.slot_id != INVALID_SLOT) {
        if (vm.dirty) {
            nvme_write_slot(vm.slot_id, dst);
            std::lock_guard<std::mutex> slk(stats_mtx_);
            stats_.nvme_evictions++;
        }
        slot_to_ram_[vm.slot_id] = INVALID_SLOT;
        if (vm.owner_ref != OWNER_NONE) {
            // O(1) lock-free invalidation of the single owning cell in zc_{k,v}_ids_flat_ (zero epoch bump!)
            clear_zc_owner_ref(vm.owner_ref);
        } else {
            evict_epoch_.fetch_add(1, std::memory_order_release);
        }
    }

    vm.slot_id   = slot_id;
    vm.owner_ref = OWNER_NONE;
    vm.ref_bit   = 1;
    vm.dirty     = is_new_write ? 1 : 0;
    vm.shared    = 0;
    slot_to_ram_[slot_id] = victim;

    if (is_new_write) {
        std::memset(dst, 0, slot_bytes_);
    } else {
        nvme_read_slot(slot_id, dst);
        mark_vram_slot_dirty_locked(victim);
        std::lock_guard<std::mutex> slk(stats_mtx_);
        if (is_prefetch) {
            stats_.nvme_async_loads++;
        } else {
            stats_.nvme_sync_misses++;
        }
    }
    return dst;
}

uint32_t llama_kv_engram::alloc_nvme_slot_locked(int order) {
    uint32_t sid = INVALID_SLOT;
    bool recycled = false;
    if (!free_slots_.empty()) {
        sid = free_slots_.back();
        free_slots_.pop_back();
        recycled = true;
    } else {
        if (nvme_next_slot_ >= nvme_max_slots_) {
            return INVALID_SLOT;
        }
        sid = nvme_next_slot_++;
    }
    std::lock_guard<std::mutex> slk(stats_mtx_);
    stats_.order_entries[order]++;
    if (recycled) stats_.slots_recycled++;
    return sid;
}

void llama_kv_engram::adjust_refcounts_locked(const std::vector<uint32_t> & dec_slots, const std::vector<uint32_t> & inc_slots) {
    for (uint32_t sid : dec_slots) {
        if (sid < active_refcount_.size() && active_refcount_[sid] > 0) {
            active_refcount_[sid]--;
        }
    }
    for (uint32_t sid : inc_slots) {
        if (sid < active_refcount_.size()) {
            active_refcount_[sid]++;
        }
    }
}

float llama_kv_engram::compute_dynamic_tau_locked() const {
    // Dynamic sizing controller combining ALL THREE signals:
    //  1. Context occupancy (active_cells / total_cells)
    //  2. Residual distortion baseline (ema_rel_err_)
    //  3. Redundancy + budget pressure (ema_redundancy_ + live slots / active_param_budget_)
    const float occ = total_cells_ > 0
        ? std::min(1.0f, (float)active_cells_.load(std::memory_order_relaxed) / (float)total_cells_)
        : 0.0f;
    const uint32_t live_slots = nvme_next_slot_ > (uint32_t)free_slots_.size()
        ? (nvme_next_slot_ - (uint32_t)free_slots_.size()) : 0u;
    const float fill = nvme_max_slots_ > 0
        ? std::min(1.0f, (float)live_slots / (float)nvme_max_slots_)
        : 1.0f;

    const float occ_factor  = 1.0f + 1.5f * occ * occ;
    const float fill_factor = 1.0f + 4.0f * fill * fill;
    const float base = std::max(cfg_.tau_base, 0.25f * (float)ema_rel_err_);
    return base * occ_factor * fill_factor * ctrl_tau_mult_;
}

void llama_kv_engram::rebalance_order_budgets_locked(uint32_t budget_slots) {
    // Reallocate per-order parameter caps proportional to measured energy reduced per parameter
    double score[GGML_KV_ENGRAM_N_ORDERS];
    double sum_score = 0.0;
    {
        std::lock_guard<std::mutex> slk(stats_mtx_);
        for (int o = 0; o < GGML_KV_ENGRAM_N_ORDERS; ++o) {
            const double e = stats_.order_energy[o];
            const double n = (double)std::max<uint64_t>(1, stats_.order_entries[o]);
            score[o] = std::sqrt(std::max(1e-9, e / n)) * (o == 4 ? 1.5 : 1.0);
            sum_score += score[o];
        }
    }
    if (sum_score <= 0.0) return;
    for (int o = 0; o < GGML_KV_ENGRAM_N_ORDERS; ++o) {
        const double frac = std::clamp(score[o] / sum_score, 0.03, 0.65);
        order_cap_[o] = std::max<uint32_t>(256, (uint32_t)(budget_slots * frac));
    }
}

void llama_kv_engram::recalculate_repair_requirements_locked(bool force_contract_sweep) {
    // Dynamic Parameter Allocation Control Loop (Image 1 + P_E(t) = N_KV(t) * R(t)):
    //   1. Measure active KV-cache elements N_KV(t) = active_cells(t) * sum_l(d_k[l] + d_v[l])
    //   2. Compute residual complexity C(t) from distortion + redundancy -> dynamic ratio R(t)
    //      - Low residual complexity  -> smaller R(t), greater parameter reuse across shared n-grams
    //      - High residual complexity -> larger R(t), wider engrams & more sequence-specific Infini-grams
    //   3. Target engram parameter count P_E(t) = N_KV(t) * R(t) -> Expand / Maintain / Contract
    //   4. Contraction ALWAYS preserves active KV reconstruction info (active_refcount_ > 0)
    //      and demotes cold engrams to NVMe rather than permanently discarding them.
    const uint32_t cur_cells = active_cells_.load(std::memory_order_relaxed);
    last_ctrl_cells_ = cur_cells;

    const uint64_t n_kv_elems = (uint64_t)std::max<uint32_t>(1u, cur_cells) * std::max<uint64_t>(1ULL, kv_elems_per_cell_);
    // Residual complexity C(t) in [0..1]: rises with Q4 distortion, falls with shared n-gram redundancy
    const double d_norm     = std::clamp((ema_rel_err_ - 0.5 * (double)cfg_.tau_base) / std::max(0.04, 2.5 * (double)cfg_.tau_base), 0.0, 1.0);
    const double complexity = std::clamp(0.75 * d_norm + 0.25 * (1.0 - ema_redundancy_), 0.0, 1.0);
    // Continuous dynamic residual parameter ratio R(t) in [0.02 .. 1.80] (no fixed constant!)
    const double r_t        = 0.02 + complexity * 1.78;
    const uint64_t p_e_t    = (uint64_t)((double)n_kv_elems * r_t);

    last_n_kv_elems_  = n_kv_elems;
    dyn_ratio_r_      = r_t;
    target_p_e_elems_ = p_e_t;
    last_complexity_  = complexity;

    const uint32_t min_budget = std::min<uint32_t>(nvme_max_slots_, std::max<uint32_t>(4096u, ram_cap_slots_ / 16u));
    const uint32_t req_budget = force_contract_sweep ? min_budget : (uint32_t)std::clamp<double>(
        (double)p_e_t / (double)std::max<size_t>(1, slot_elems_),
        (double)min_budget,
        (double)nvme_max_slots_);

    const uint32_t hi_thresh = (uint32_t)std::min<double>((double)nvme_max_slots_, (double)active_param_budget_ * 1.15);
    const uint32_t lo_thresh = (uint32_t)((double)active_param_budget_ * 0.80);

    if (!force_contract_sweep && req_budget > hi_thresh) {
        // === EXPAND: Add entries, Increase width ===
        active_param_budget_ = std::min<uint32_t>(nvme_max_slots_, std::max<uint32_t>(req_budget, active_param_budget_ + 16384u));
        active_order_width_  = GGML_KV_ENGRAM_N_ORDERS;
        ctrl_tau_mult_       = std::max(0.85f, ctrl_tau_mult_ * 0.92f);
        rebalance_order_budgets_locked(active_param_budget_);
        last_ctrl_action_    = CTRL_EXPAND;
        std::lock_guard<std::mutex> stlk(stats_mtx_);
        stats_.ctrl_expands++;
    } else if (force_contract_sweep || req_budget < lo_thresh) {
        // === CONTRACT: Merge/recycle inactive entries, Prune/reduce rank, Demote cold to NVMe ===
        // Invariant: NEVER discard reconstruction info for any slot with active_refcount_ > 0.
        uint64_t pruned = 0;
        auto & inf_map = order_maps_[4];
        const size_t max_prune_batch = force_contract_sweep ? inf_map.size() : 4096u;
        for (auto it = inf_map.begin(); it != inf_map.end() && pruned < max_prune_batch; ) {
            const uint32_t sid = it->second.slot_id;
            if (sid < active_refcount_.size() && active_refcount_[sid] == 0u) {
                free_slots_.push_back(sid);
                it = inf_map.erase(it);
                pruned++;
            } else {
                ++it;
            }
        }

        // Demote cold Tier-2 RAM engrams to Tier-3 NVMe (flushing dirty vectors first so NOTHING is lost).
        // Only evict cold entries when Tier-2 RAM occupancy is high (> 70%) or when sweeping dead slots
        // whose KV cells were cleared, preserving hot shared n-gram basis in RAM when headroom exists.
        uint64_t demoted = 0;
        uint64_t demoted_shared = 0;
        {
            std::lock_guard<std::mutex> clk(cache_mtx_);
            uint32_t ram_used = 0;
            for (uint32_t i = 0; i < ram_cap_slots_; ++i) {
                if (ram_meta_[i].slot_id != INVALID_SLOT) ram_used++;
            }
            const bool ram_pressured = (ram_used * 10u >= ram_cap_slots_ * 7u);
            const uint32_t sweep_limit = force_contract_sweep ? ram_cap_slots_ : std::min<uint32_t>(ram_cap_slots_, 2048u);
            for (uint32_t i = 0; i < sweep_limit; ++i) {
                const uint32_t idx = (clock_hand_ + i) % ram_cap_slots_;
                ram_cache_slot & rm = ram_meta_[idx];
                if (rm.slot_id == INVALID_SLOT) continue;
                const bool is_inactive = (rm.slot_id < active_refcount_.size() && active_refcount_[rm.slot_id] == 0u);
                const bool should_demote = (ram_pressured && (rm.ref_bit == 0 || is_inactive)) ||
                                           (force_contract_sweep && is_inactive && ram_used > ram_cap_slots_ / 2u);
                if (should_demote) {
                    if (rm.dirty) {
                        uint16_t * ptr = ram_slab_.data() + (size_t)idx * slot_elems_;
                        nvme_write_slot(rm.slot_id, ptr);
                        rm.dirty = 0;
                    }
                    slot_to_ram_[rm.slot_id] = INVALID_SLOT;
                    if (rm.owner_ref != OWNER_NONE) {
                        clear_zc_owner_ref(rm.owner_ref);
                    } else {
                        demoted_shared++;
                    }
                    rm.slot_id   = INVALID_SLOT;
                    rm.owner_ref = OWNER_NONE;
                    rm.ref_bit   = 0;
                    rm.shared    = 0;
                    if (ram_used > 0) ram_used--;
                    demoted++;
                } else if (ram_pressured && rm.ref_bit > 0) {
                    rm.ref_bit--;
                }
            }
            if (demoted_shared > 0) {
                evict_epoch_.fetch_add(1, std::memory_order_release);
            }
            clock_hand_ = (clock_hand_ + sweep_limit) % ram_cap_slots_;
        }

        active_param_budget_ = std::max<uint32_t>(min_budget, req_budget);
        if (!force_contract_sweep && ema_redundancy_ > 0.45 && active_order_width_ > 3) {
            active_order_width_--;
        }
        ctrl_tau_mult_ = std::min(1.25f, ctrl_tau_mult_ * 1.04f);
        rebalance_order_budgets_locked(active_param_budget_);
        last_ctrl_action_ = CTRL_CONTRACT;
        {
            std::lock_guard<std::mutex> stlk(stats_mtx_);
            stats_.ctrl_contracts++;
            stats_.cold_nvme_demotions += demoted;
            stats_.inactive_pruned     += pruned;
            stats_.nvme_evictions      += demoted;
        }
    } else {
        // === MAINTAIN: Retain current parameter budget ===
        last_ctrl_action_ = CTRL_MAINTAIN;
        std::lock_guard<std::mutex> stlk(stats_mtx_);
        stats_.ctrl_maintains++;
    }
}

void llama_kv_engram::handle_kv_write(
        int32_t        il,
        int32_t        is_v,
        int64_t        cell_idx,
        const float  * src_f32,
        const void   * dst_quant,
        int64_t        n_embd_gqa,
        enum ggml_type dst_type) {
    if (!src_f32 || !dst_quant || cell_idx < 0 || (uint64_t)cell_idx >= total_cells_) return;
    if (dst_type != GGML_TYPE_Q4_0 && dst_type != GGML_TYPE_Q4_1) return;
    const int32_t ikv = layer_to_ikv(il);
    if (ikv < 0 || n_embd_gqa <= 0 || n_embd_gqa > d_max_) return;

    // 1. Exact pre-quantization residual extraction: r_0 = Original F32 - decoded Q4
    thread_local std::vector<float> tl_q4;
    thread_local std::vector<float> tl_res;
    if ((int64_t)tl_q4.size() < n_embd_gqa) {
        tl_q4.resize(n_embd_gqa);
        tl_res.resize(n_embd_gqa);
    }

    ggml_to_float_t const to_float = ggml_get_type_traits(dst_type)->to_float;
    if (!to_float) return;
    to_float(dst_quant, tl_q4.data(), n_embd_gqa);

    double sig_sq = 0.0;
    double q4_err_sq = 0.0;
    compute_residual_and_energy(src_f32, tl_q4.data(), tl_res.data(), n_embd_gqa, sig_sq, q4_err_sq);
    const float rel_err0 = (float)std::sqrt(q4_err_sq / (sig_sq + 1e-12));

    // 2. Fetch cell's 5-order token keys (Unigram..Infini-gram)
    cell_token_keys tk;
    {
        std::shared_lock<std::shared_mutex> rlk(meta_mtx_);
        if (const auto * p = get_token_keys((uint32_t)cell_idx)) {
            tk = *p;
        }
    }
    if (tk.valid_mask == 0) {
        // Fallback deterministic key if ubatch had no token IDs (e.g. raw embedding input)
        tk.key[4] = splitmix64((uint64_t)cell_idx ^ 0x5555555555555555ULL);
        tk.valid_mask = (1u << 4);
    }

    // 3. Dynamic sizing controller + 5-order hierarchical BF16 residual decomposition
    //    Order gates scale admission progressively: shared low-order n-grams absorb recurring
    //    quantization bias first; high-specificity Infini-gram fires only when remaining distortion
    //    exceeds the dynamic threshold tau(occupancy, distortion, budget).
    static constexpr float order_gate[GGML_KV_ENGRAM_N_ORDERS] = { 0.20f, 0.30f, 0.45f, 0.60f, 1.00f };

    uint32_t assigned_slots[GGML_KV_ENGRAM_N_ORDERS];
    for (int o = 0; o < GGML_KV_ENGRAM_N_ORDERS; ++o) assigned_slots[o] = INVALID_SLOT;

    double cur_err_sq = q4_err_sq;
    double shared_absorbed_sq = 0.0;
    int    shared_lookups = 0;
    int    shared_hits    = 0;
    double order_delta[GGML_KV_ENGRAM_N_ORDERS] = {0, 0, 0, 0, 0};

    {
        std::lock_guard<std::mutex> slk(store_mtx_);
        ema_rel_err_ = 0.995 * ema_rel_err_ + 0.005 * (double)rel_err0;
        const uint32_t cur_cells = active_cells_.load(std::memory_order_relaxed);
        const uint32_t cell_diff = cur_cells > last_ctrl_cells_ ? (cur_cells - last_ctrl_cells_) : (last_ctrl_cells_ - cur_cells);
        if (cell_diff >= 32u || ((++ctrl_updates_ & 255ULL) == 0ULL)) {
            recalculate_repair_requirements_locked(false);
        }
        const float tau_eff = compute_dynamic_tau_locked();
        const int   cur_width = active_order_width_;

        for (int o = 0; o < GGML_KV_ENGRAM_N_ORDERS; ++o) {
            if ((tk.valid_mask & (1u << o)) == 0) continue;

            const float cur_rel_err = (float)std::sqrt(cur_err_sq / (sig_sq + 1e-12));
            // Respect contracted order width for routine writes; allow order 4 fallback only on extreme residual spikes
            if (o >= cur_width && !(o == 4 && cur_rel_err >= 2.0f * tau_eff)) continue;

            const uint64_t okey = make_order_key(ikv, is_v, o, tk.key[o]);
            auto & omap = order_maps_[o];
            auto it = omap.find(okey);
            if (o < 4) shared_lookups++;

            uint32_t sid = INVALID_SLOT;
            bool is_new = false;
            bool do_write = false;

            if (it != omap.end()) {
                sid = it->second.slot_id;
                it->second.count++;
                if (o < 4) shared_hits++;
                // Orders 0..3 (Uni..Quad) are immutable once committed so repeat hits NEVER drift
                // earlier KV cells; order 4 (Infini-gram) is position-specific and overwritable.
                do_write = (o == 4);
            } else {
                const uint32_t cap_o = (o == 4) ? std::max<uint32_t>(order_cap_[4], nvme_max_slots_ / 2u) : order_cap_[o];
                const bool admit = (cur_rel_err >= tau_eff * order_gate[o]) &&
                                   (omap.size() < cap_o);
                if (!admit) continue;
                sid = alloc_nvme_slot_locked(o);
                if (sid == INVALID_SLOT) continue;
                omap.emplace(okey, engram_entry_meta{ sid, 1u, (uint8_t)o });
                is_new   = true;
                do_write = true;
            }

            // Acquire BF16 vector in Tier-2 RAM cache: read-only on shared basis hits (zero drift!)
            double next_err_sq = cur_err_sq;
            bool accepted = true;
            {
                std::lock_guard<std::mutex> clk(cache_mtx_);
                if (!do_write && slot_to_ram_[sid] == INVALID_SLOT && nvme_next_slot_ >= ram_cap_slots_) {
                    // Under Tier-2 RAM saturation, do not stall/thrash NVMe for a speculative read-only basis test
                    accepted = false;
                } else {
                    uint16_t * vec = ram_acquire_locked(sid, is_new, false);
                    const uint32_t ridx = slot_to_ram_[sid];
                    if (do_write) {
                        ram_meta_[ridx].dirty     = 1;
                        ram_meta_[ridx].shared    = (o < 4) ? 1 : 0;
                        ram_meta_[ridx].ref_bit   = (o < 4) ? 2 : 1;
                        ram_meta_[ridx].owner_ref = is_new ? pack_owner_ref(ikv, is_v, o, (uint32_t)cell_idx) : OWNER_NONE;
                        next_err_sq = write_and_subtract_bf16(vec, tl_res.data(), n_embd_gqa);
                        mark_vram_slot_dirty_locked(ridx);
                    } else {
                        // Only apply an existing shared n-gram basis if it strictly reduces residual L2!
                        thread_local std::vector<float> tl_trial;
                        if ((int64_t)tl_trial.size() < n_embd_gqa) tl_trial.resize(n_embd_gqa);
                        std::memcpy(tl_trial.data(), tl_res.data(), (size_t)n_embd_gqa * sizeof(float));
                        const double trial_sq = subtract_immutable_bf16(vec, tl_trial.data(), n_embd_gqa);
                        if (trial_sq < cur_err_sq) {
                            std::memcpy(tl_res.data(), tl_trial.data(), (size_t)n_embd_gqa * sizeof(float));
                            next_err_sq = trial_sq;
                            shared_absorbed_sq += (cur_err_sq - trial_sq);
                            ram_meta_[ridx].owner_ref = OWNER_NONE;
                            ram_meta_[ridx].shared    = 1;
                            ram_meta_[ridx].ref_bit   = 2;
                        } else {
                            accepted = false;
                        }
                    }
                }
            }
            if (!accepted) continue;
            if (cur_err_sq > next_err_sq) {
                order_delta[o] = cur_err_sq - next_err_sq;
            }
            cur_err_sq = next_err_sq;
            assigned_slots[o] = sid;
        }
        const double hit_ratio    = shared_lookups > 0 ? (double)shared_hits / (double)shared_lookups : 0.0;
        const double absorb_ratio = q4_err_sq > 1e-12 ? std::clamp(shared_absorbed_sq / q4_err_sq, 0.0, 1.0) : 0.0;
        const double redund_sample = std::clamp(0.5 * hit_ratio + 0.5 * absorb_ratio, 0.0, 1.0);
        ema_redundancy_ = 0.99 * ema_redundancy_ + 0.01 * redund_sample;
    }

    // 4. Record cell's active 5-order slot references for O(1) attention retrieval & exact active refcounting
    uint32_t old_slots[GGML_KV_ENGRAM_N_ORDERS];
    for (int o = 0; o < GGML_KV_ENGRAM_N_ORDERS; ++o) old_slots[o] = INVALID_SLOT;
    if (auto * cm = ensure_cell_meta(ikv, (uint32_t)cell_idx)) {
        if (is_v) {
            for (int o = 0; o < GGML_KV_ENGRAM_N_ORDERS; ++o) {
                old_slots[o] = cm->v_slot[o];
                cm->v_slot[o] = assigned_slots[o];
            }
            cm->v_rel_err = rel_err0;
        } else {
            for (int o = 0; o < GGML_KV_ENGRAM_N_ORDERS; ++o) {
                old_slots[o] = cm->k_slot[o];
                cm->k_slot[o] = assigned_slots[o];
            }
            cm->k_rel_err = rel_err0;
        }
    }
    {
        std::lock_guard<std::mutex> slk(store_mtx_);
        for (int o = 0; o < GGML_KV_ENGRAM_N_ORDERS; ++o) {
            if (old_slots[o] != INVALID_SLOT && old_slots[o] < active_refcount_.size() && active_refcount_[old_slots[o]] > 0) {
                active_refcount_[old_slots[o]]--;
            }
            if (assigned_slots[o] != INVALID_SLOT && assigned_slots[o] < active_refcount_.size()) {
                active_refcount_[assigned_slots[o]]++;
            }
        }
    }

    // 4b. O(1) incremental in-place update of fixed-address zero-copy RAM ID table
    {
        int32_t ram_ids[GGML_KV_ENGRAM_N_ORDERS];
        {
            std::lock_guard<std::mutex> clk(cache_mtx_);
            for (int o = 0; o < GGML_KV_ENGRAM_N_ORDERS; ++o) {
                const uint32_t sid = assigned_slots[o];
                ram_ids[o] = (sid != INVALID_SLOT && sid < slot_to_ram_.size() && slot_to_ram_[sid] != INVALID_SLOT)
                    ? (int32_t)slot_to_ram_[sid] : -1;
            }
        }
        std::lock_guard<std::mutex> stg_lk(stage_mtx_);
        if ((uint32_t)cell_idx < total_cells_) {
            int32_t * dst_ids = (is_v ? zc_v_ids_flat_.data() : zc_k_ids_flat_.data()) + (size_t)ikv * zc_layer_stride_;
            const size_t base = (size_t)cell_idx * GGML_KV_ENGRAM_N_ORDERS;
            for (int o = 0; o < GGML_KV_ENGRAM_N_ORDERS; ++o) {
                dst_ids[base + o] = ram_ids[o];
            }
            if (zc_epoch_[ikv] == 0ULL) {
                zc_epoch_[ikv] = evict_epoch_.load(std::memory_order_acquire);
            }
            const int32_t need_cells = (int32_t)cell_idx + 1;
            if (need_cells > zc_valid_cells_[ikv]) {
                zc_valid_cells_[ikv] = need_cells;
                __atomic_store_n(&zc_meta_[ikv].n_engram_cells, need_cells, __ATOMIC_RELEASE);
            }
        }
    }

    // 5. Exact ground-truth distortion telemetry
    {
        std::lock_guard<std::mutex> stlk(stats_mtx_);
        if (is_v) {
            stats_.writes_v++;
            stats_.sum_sig_sq_v     += sig_sq;
            stats_.sum_q4_err_sq_v  += q4_err_sq;
            stats_.sum_rec_err_sq_v += cur_err_sq;
        } else {
            stats_.writes_k++;
            stats_.sum_sig_sq_k     += sig_sq;
            stats_.sum_q4_err_sq_k  += q4_err_sq;
            stats_.sum_rec_err_sq_k += cur_err_sq;
        }
        for (int o = 0; o < GGML_KV_ENGRAM_N_ORDERS; ++o) {
            stats_.order_energy[o] += order_delta[o];
        }
    }
}

bool llama_kv_engram::handle_prepare_layer_tile(
        int32_t               il,
        int32_t               n_kv,
        const int32_t       * kv_rows,
        int32_t               n_kv_rows,
        ggml_kv_engram_view * out_view) {
    if (!out_view || n_kv <= 0) return false;
    const int32_t ikv = layer_to_ikv(il);
    if (ikv < 0) return false;

    const int32_t d_k = d_k_[ikv];
    const int32_t d_v = d_v_[ikv];

    // Hold stage_mtx_ until release_layer_tile (short lease: covers GPU async memcpy or CPU tile attn)
    stage_mtx_.lock();

    const bool is_decode = (kv_rows == nullptr && n_kv_rows == -1);
    if (n_kv_rows < 0) n_kv_rows = 0;

    // Determine cell range to stage (never larger than active n_kv!)
    int32_t max_cell = n_kv;
    if (kv_rows && n_kv_rows > 0) {
        int32_t mx = 0;
        for (int32_t r = 0; r < n_kv_rows; ++r) {
            if (kv_rows[r] >= mx) mx = kv_rows[r] + 1;
        }
        max_cell = std::max(max_cell, mx);
    }
    if ((uint32_t)max_cell > total_cells_) max_cell = (int32_t)total_cells_;

    uint32_t cur_slots_max = 0;
    {
        std::lock_guard<std::mutex> slk(store_mtx_);
        cur_slots_max = nvme_next_slot_;
    }
    if (cur_slots_max == 0) {
        // No engrams populated yet: return zero-overhead empty view (release immediately)
        stage_mtx_.unlock();
        return false;
    }

    // Adaptive Tier-1 staging:
    //  - Small active sets (<= 8 MiB decode, <= 64 MiB prefill): deduplicated compact BF16 pool in 1,008 GB/s GDDR6X
    //    (avoids one-time 1 GiB cudaHostRegister stall on short prompts!).
    //  - Long-context decode (> 8 MiB, >= ~2,048 cells) OR prefill overflow (> 64 MiB):
    //    O(1) persistent zero-copy mapped Tier-2 RAM slab (ZERO CPU rescan, ZERO bulk PCIe copy!).
    const size_t vram_cap_elems    = (64ULL * 1024ULL * 1024ULL) / sizeof(uint16_t);
    const size_t decode_zc_elems   = (8ULL  * 1024ULL * 1024ULL) / sizeof(uint16_t);
    const size_t est_elems = (size_t)std::min<uint32_t>(cur_slots_max, (uint32_t)max_cell * 2u) * (size_t)(d_k + d_v);
    const bool use_zerocopy = (is_decode && est_elems > decode_zc_elems) || (est_elems > vram_cap_elems);

    const bool ram_saturated = (cur_slots_max > ram_cap_slots_);
    uint64_t local_ram_hits = 0;
    auto fast_ram_idx = [&](uint32_t sid) -> int32_t {
        const uint32_t ridx = slot_to_ram_[sid];
        if (ridx != INVALID_SLOT) {
            ram_meta_[ridx].ref_bit = ram_meta_[ridx].shared ? 2 : 1;
            local_ram_hits++;
            return (int32_t)ridx;
        }
        if (ram_saturated) {
            // Never thrash NVMe inside a full-layer scan when working set > Tier-2 RAM!
            return -1;
        }
        (void)ram_acquire_locked(sid, false, false);
        return (slot_to_ram_[sid] != INVALID_SLOT) ? (int32_t)slot_to_ram_[sid] : -1;
    };

    if (use_zerocopy && (!kv_rows || n_kv_rows == 0)) {
        const uint64_t cur_ep = evict_epoch_.load(std::memory_order_acquire);
        const size_t need_elems = (size_t)max_cell * GGML_KV_ENGRAM_N_ORDERS;
        int32_t * zk = zc_k_ids_flat_.data() + (size_t)ikv * zc_layer_stride_;
        int32_t * zv = zc_v_ids_flat_.data() + (size_t)ikv * zc_layer_stride_;
        if (zc_epoch_[ikv] != cur_ep || zc_valid_cells_[ikv] < max_cell) {
            // Refresh persistent zero-copy IDs once after eviction or context growth (re-hydrating cold NVMe slots)
            const int32_t start_c = (zc_epoch_[ikv] == cur_ep) ? zc_valid_cells_[ikv] : 0;
            if (start_c < max_cell) {
                std::fill(zk + (size_t)start_c * GGML_KV_ENGRAM_N_ORDERS, zk + need_elems, -1);
                std::fill(zv + (size_t)start_c * GGML_KV_ENGRAM_N_ORDERS, zv + need_elems, -1);
                std::shared_lock<std::shared_mutex> rlk(meta_mtx_);
                std::lock_guard<std::mutex> clk(cache_mtx_);
                for (int32_t c = start_c; c < max_cell; ++c) {
                    const cell_engram_meta * cm = get_cell_meta(ikv, (uint32_t)c);
                    if (!cm) continue;
                    int32_t * k_dst = zk + (size_t)c * GGML_KV_ENGRAM_N_ORDERS;
                    int32_t * v_dst = zv + (size_t)c * GGML_KV_ENGRAM_N_ORDERS;
                    for (int o = 0; o < GGML_KV_ENGRAM_N_ORDERS; ++o) {
                        const uint32_t ks = cm->k_slot[o];
                        if (ks != INVALID_SLOT && ks < cur_slots_max) k_dst[o] = (int32_t)fast_ram_idx(ks);
                        const uint32_t vs = cm->v_slot[o];
                        if (vs != INVALID_SLOT && vs < cur_slots_max) v_dst[o] = (int32_t)fast_ram_idx(vs);
                    }
                }
            }
            zc_valid_cells_[ikv] = max_cell;
            zc_epoch_[ikv]       = evict_epoch_.load(std::memory_order_acquire);
            __atomic_store_n(&zc_meta_[ikv].n_engram_cells, max_cell, __ATOMIC_RELEASE);
        }
        out_view->n_cells      = max_cell;
        out_view->d_k          = (int32_t)slot_elems_;
        out_view->d_v          = (int32_t)slot_elems_;
        out_view->n_k_entries  = (int32_t)ram_cap_slots_;
        out_view->n_v_entries  = (int32_t)ram_cap_slots_;
        out_view->k_order_ids  = zk;
        out_view->v_order_ids  = zv;
        out_view->k_bf16_pool  = ram_slab_.data();
        out_view->v_bf16_pool  = ram_slab_.data();
        out_view->slab_bytes   = ram_slab_.size() * sizeof(uint16_t);
        out_view->scale_k      = cfg_.scale_k;
        out_view->scale_v      = cfg_.scale_v;
        out_view->lease_handle = this;
        {
            std::lock_guard<std::mutex> stlk(stats_mtx_);
            stats_.ram_hits += local_ram_hits;
            stats_.tile_prepares++;
            stats_.total_staged_rows += (uint64_t)max_cell;
        }
        return true;
    }

    stage_k_ids_.assign((size_t)max_cell * GGML_KV_ENGRAM_N_ORDERS, -1);
    stage_v_ids_.assign((size_t)max_cell * GGML_KV_ENGRAM_N_ORDERS, -1);
    stage_k_pool_.clear();
    stage_v_pool_.clear();

    // O(1) generation-stamped deduplication (zero hashing, zero clear loop!)
    if (++stage_cur_gen_ == 0) {
        std::fill(stage_k_gen_.begin(), stage_k_gen_.end(), 0u);
        std::fill(stage_v_gen_.begin(), stage_v_gen_.end(), 0u);
        stage_cur_gen_ = 1;
    }
    const uint32_t cur_gen = stage_cur_gen_;

    if (stage_k_gen_.size() < cur_slots_max) {
        const size_t nsz = std::max<size_t>(cur_slots_max, 4096);
        stage_k_gen_.resize(nsz, 0u);
        stage_k_local_.resize(nsz, -1);
        stage_v_gen_.resize(nsz, 0u);
        stage_v_local_.resize(nsz, -1);
    }

    int32_t n_k_unique = 0;
    int32_t n_v_unique = 0;

    if (use_zerocopy) {
        int32_t n_refs = 0;
        auto process_zc = [&](int32_t c) {
            const cell_engram_meta * cm = get_cell_meta(ikv, (uint32_t)c);
            if (!cm) return;
            int32_t * k_dst = stage_k_ids_.data() + (size_t)c * GGML_KV_ENGRAM_N_ORDERS;
            int32_t * v_dst = stage_v_ids_.data() + (size_t)c * GGML_KV_ENGRAM_N_ORDERS;
            for (int o = 0; o < GGML_KV_ENGRAM_N_ORDERS; ++o) {
                const uint32_t ks = cm->k_slot[o];
                if (ks != INVALID_SLOT && ks < cur_slots_max) { k_dst[o] = (int32_t)fast_ram_idx(ks); n_refs++; }
                const uint32_t vs = cm->v_slot[o];
                if (vs != INVALID_SLOT && vs < cur_slots_max) { v_dst[o] = (int32_t)fast_ram_idx(vs); n_refs++; }
            }
        };
        {
            std::shared_lock<std::shared_mutex> rlk(meta_mtx_);
            std::lock_guard<std::mutex> clk(cache_mtx_);
            if (kv_rows && n_kv_rows > 0) {
                for (int32_t r = 0; r < n_kv_rows; ++r) {
                    if (kv_rows[r] >= 0 && kv_rows[r] < max_cell) process_zc(kv_rows[r]);
                }
            } else {
                for (int32_t c = 0; c < max_cell; ++c) process_zc(c);
            }
        }
        if (n_refs == 0) {
            stage_mtx_.unlock();
            return false;
        }
        out_view->n_cells      = max_cell;
        out_view->d_k          = (int32_t)slot_elems_;
        out_view->d_v          = (int32_t)slot_elems_;
        out_view->n_k_entries  = (int32_t)ram_cap_slots_;
        out_view->n_v_entries  = (int32_t)ram_cap_slots_;
        out_view->k_order_ids  = stage_k_ids_.data();
        out_view->v_order_ids  = stage_v_ids_.data();
        out_view->k_bf16_pool  = ram_slab_.data();
        out_view->v_bf16_pool  = ram_slab_.data();
        out_view->slab_bytes   = ram_slab_.size() * sizeof(uint16_t);
        out_view->scale_k      = cfg_.scale_k;
        out_view->scale_v      = cfg_.scale_v;
        out_view->lease_handle = this;
        {
            std::lock_guard<std::mutex> stlk(stats_mtx_);
            stats_.ram_hits += local_ram_hits;
            stats_.tile_prepares++;
            stats_.total_staged_rows += (uint64_t)max_cell;
            stats_.total_unique_rows += (uint64_t)n_refs;
        }
        return true;
    }

    // Fast GDDR6X deduplicated staging path (O(1) slot_to_ram_ + pre-sized memcpy, zero realloc)
    const size_t max_k_elems = (size_t)std::min<uint32_t>(cur_slots_max, (uint32_t)max_cell * GGML_KV_ENGRAM_N_ORDERS) * (size_t)d_k;
    const size_t max_v_elems = (size_t)std::min<uint32_t>(cur_slots_max, (uint32_t)max_cell * GGML_KV_ENGRAM_N_ORDERS) * (size_t)d_v;
    if (stage_k_pool_.capacity() < max_k_elems) stage_k_pool_.reserve(max_k_elems);
    if (stage_v_pool_.capacity() < max_v_elems) stage_v_pool_.reserve(max_v_elems);
    stage_k_pool_.resize(max_k_elems);
    stage_v_pool_.resize(max_v_elems);
    uint16_t * k_pool_ptr = stage_k_pool_.data();
    uint16_t * v_pool_ptr = stage_v_pool_.data();
    const size_t dk_bytes = (size_t)d_k * sizeof(uint16_t);
    const size_t dv_bytes = (size_t)d_v * sizeof(uint16_t);

    auto process_cell = [&](int32_t c) {
        const cell_engram_meta * cm = get_cell_meta(ikv, (uint32_t)c);
        if (!cm) return;
        int32_t * k_dst = stage_k_ids_.data() + (size_t)c * GGML_KV_ENGRAM_N_ORDERS;
        int32_t * v_dst = stage_v_ids_.data() + (size_t)c * GGML_KV_ENGRAM_N_ORDERS;

        for (int o = 0; o < GGML_KV_ENGRAM_N_ORDERS; ++o) {
            const uint32_t ks = cm->k_slot[o];
            if (ks != INVALID_SLOT && ks < cur_slots_max) {
                if (stage_k_gen_[ks] != cur_gen) {
                    const int32_t ridx = fast_ram_idx(ks);
                    if (ridx >= 0) {
                        stage_k_gen_[ks] = cur_gen;
                        const int32_t loc = n_k_unique++;
                        stage_k_local_[ks] = loc;
                        std::memcpy(k_pool_ptr + (size_t)loc * d_k, ram_slab_.data() + (size_t)ridx * slot_elems_, dk_bytes);
                    } else {
                        stage_k_gen_[ks] = cur_gen;
                        stage_k_local_[ks] = -1;
                    }
                }
                k_dst[o] = stage_k_local_[ks];
            }
            const uint32_t vs = cm->v_slot[o];
            if (vs != INVALID_SLOT && vs < cur_slots_max) {
                if (stage_v_gen_[vs] != cur_gen) {
                    const int32_t ridx = fast_ram_idx(vs);
                    if (ridx >= 0) {
                        stage_v_gen_[vs] = cur_gen;
                        const int32_t loc = n_v_unique++;
                        stage_v_local_[vs] = loc;
                        std::memcpy(v_pool_ptr + (size_t)loc * d_v, ram_slab_.data() + (size_t)ridx * slot_elems_, dv_bytes);
                    } else {
                        stage_v_gen_[vs] = cur_gen;
                        stage_v_local_[vs] = -1;
                    }
                }
                v_dst[o] = stage_v_local_[vs];
            }
        }
    };

    {
        std::shared_lock<std::shared_mutex> rlk(meta_mtx_);
        std::lock_guard<std::mutex> clk(cache_mtx_);
        if (kv_rows && n_kv_rows > 0) {
            for (int32_t r = 0; r < n_kv_rows; ++r) {
                const int32_t c = kv_rows[r];
                if (c >= 0 && c < max_cell) {
                    process_cell(c);
                }
            }
        } else {
            for (int32_t c = 0; c < max_cell; ++c) {
                process_cell(c);
            }
        }
    }

    stage_k_pool_.resize((size_t)n_k_unique * (size_t)d_k);
    stage_v_pool_.resize((size_t)n_v_unique * (size_t)d_v);

    if (n_k_unique == 0 && n_v_unique == 0) {
        stage_mtx_.unlock();
        return false;
    }

    out_view->n_cells      = max_cell;
    out_view->d_k          = d_k;
    out_view->d_v          = d_v;
    out_view->n_k_entries  = n_k_unique;
    out_view->n_v_entries  = n_v_unique;
    out_view->k_order_ids  = stage_k_ids_.data();
    out_view->v_order_ids  = stage_v_ids_.data();
    out_view->k_bf16_pool  = stage_k_pool_.data();
    out_view->v_bf16_pool  = stage_v_pool_.data();
    out_view->slab_bytes   = 0;
    out_view->scale_k      = cfg_.scale_k;
    out_view->scale_v      = cfg_.scale_v;
    out_view->lease_handle = this;

    {
        std::lock_guard<std::mutex> stlk(stats_mtx_);
        stats_.ram_hits          += local_ram_hits;
        stats_.tile_prepares++;
        stats_.total_staged_rows += (uint64_t)max_cell;
        stats_.total_unique_rows += (uint64_t)(n_k_unique + n_v_unique);
    }
    return true;
}

void llama_kv_engram::handle_release_layer_tile(ggml_kv_engram_view * view) {
    if (view && view->lease_handle == this) {
        view->lease_handle = nullptr;
        stage_mtx_.unlock();
    }
}

void llama_kv_engram::handle_prefetch_next(int32_t il, int32_t n_kv) {
    if (n_kv_layers_ <= 1 || n_kv <= 0) return;
    const int32_t ikv = layer_to_ikv(il);
    if (ikv < 0) return;
    const int32_t next_ikv = (ikv + 1) % n_kv_layers_;

    std::unique_lock<std::mutex> lk(pf_mtx_, std::try_to_lock);
    if (!lk.owns_lock()) return;
    if (pf_queue_.size() < 64) {
        pf_queue_.push_back({ next_ikv, n_kv });
        lk.unlock();
        pf_cv_.notify_one();
    }
}

void llama_kv_engram::prefetch_worker_loop() {
    std::vector<uint32_t> slots_to_check;
    slots_to_check.reserve(4096);

    while (true) {
        prefetch_req req{ -1, 0 };
        {
            std::unique_lock<std::mutex> lk(pf_mtx_);
            pf_cv_.wait(lk, [&]() { return pf_stop_ || !pf_queue_.empty(); });
            if (pf_stop_) break;
            req = pf_queue_.front();
            pf_queue_.pop_front();
        }
        if (req.ikv < 0 || req.ikv >= n_kv_layers_ || req.n_kv <= 0) continue;

        slots_to_check.clear();
        const int32_t limit = std::min<int32_t>(req.n_kv, (int32_t)total_cells_);
        {
            std::shared_lock<std::shared_mutex> rlk(meta_mtx_);
            for (int32_t c = 0; c < limit; ++c) {
                const cell_engram_meta * cm = get_cell_meta(req.ikv, (uint32_t)c);
                if (!cm) continue;
                for (int o = 0; o < GGML_KV_ENGRAM_N_ORDERS; ++o) {
                    if (cm->k_slot[o] != INVALID_SLOT) slots_to_check.push_back(cm->k_slot[o]);
                    if (cm->v_slot[o] != INVALID_SLOT) slots_to_check.push_back(cm->v_slot[o]);
                }
            }
        }
        if (slots_to_check.empty()) continue;

        // Pull cold NVMe slots into Tier-2 RAM cache asynchronously ONLY when Tier-2 RAM has headroom
        uint32_t cur_slots = 0;
        {
            std::lock_guard<std::mutex> slk(store_mtx_);
            cur_slots = nvme_next_slot_;
        }
        if (cur_slots >= ram_cap_slots_) continue;

        std::lock_guard<std::mutex> clk(cache_mtx_);
        for (uint32_t sid : slots_to_check) {
            if (sid < nvme_max_slots_ && slot_to_ram_[sid] == INVALID_SLOT) {
                ram_acquire_locked(sid, false, true);
            }
        }
    }
}

llama_kv_engram_stats llama_kv_engram::get_stats() const {
    std::lock_guard<std::mutex> lk(stats_mtx_);
    return stats_;
}

void llama_kv_engram::log_summary(const char * tag) const {
    const auto s = get_stats();
    const double q4_rmse_k  = s.sum_sig_sq_k > 0.0 ? std::sqrt(s.sum_q4_err_sq_k / s.sum_sig_sq_k) : 0.0;
    const double rec_rmse_k = s.sum_sig_sq_k > 0.0 ? std::sqrt(s.sum_rec_err_sq_k / s.sum_sig_sq_k) : 0.0;
    const double q4_rmse_v  = s.sum_sig_sq_v > 0.0 ? std::sqrt(s.sum_q4_err_sq_v / s.sum_sig_sq_v) : 0.0;
    const double rec_rmse_v = s.sum_sig_sq_v > 0.0 ? std::sqrt(s.sum_rec_err_sq_v / s.sum_sig_sq_v) : 0.0;
    const double k_mse_red  = s.sum_q4_err_sq_k > 0.0 ? 100.0 * (1.0 - s.sum_rec_err_sq_k / s.sum_q4_err_sq_k) : 0.0;
    const double v_mse_red  = s.sum_q4_err_sq_v > 0.0 ? 100.0 * (1.0 - s.sum_rec_err_sq_v / s.sum_q4_err_sq_v) : 0.0;
    const double hit_rate   = (s.ram_hits + s.nvme_sync_misses) > 0
        ? 100.0 * (double)s.ram_hits / (double)(s.ram_hits + s.nvme_sync_misses)
        : 100.0;

    uint32_t total_slots = 0;
    uint32_t active_budget = 0;
    int      cur_width = 0;
    double   cur_dist = 0.0;
    double   cur_redund = 0.0;
    uint32_t free_pool = 0;
    uint64_t n_kv_e = 0;
    double   r_t    = 0.0;
    uint64_t p_e    = 0;
    double   cmplx  = 0.0;
    {
        std::lock_guard<std::mutex> slk(store_mtx_);
        total_slots   = nvme_next_slot_;
        active_budget = active_param_budget_;
        cur_width     = active_order_width_;
        cur_dist      = ema_rel_err_;
        cur_redund    = ema_redundancy_;
        free_pool     = (uint32_t)free_slots_.size();
        n_kv_e        = last_n_kv_elems_;
        r_t           = dyn_ratio_r_;
        p_e           = target_p_e_elems_;
        cmplx         = last_complexity_;
    }

    std::fprintf(stderr,
        "kv_engram [%s]: writes K=%llu V=%llu | K rel-RMSE Q4=%.5f -> Rec=%.5f (MSE -%.2f%%) | V rel-RMSE Q4=%.5f -> Rec=%.5f (MSE -%.2f%%)\n"
        "kv_engram [%s]: orders [Uni=%llu Bi=%llu Tri=%llu Quad=%llu Inf=%llu] | total_slots=%u (%.2f MiB BF16, free=%u, budget=%u, width=%d)\n"
        "kv_engram [%s]: sizing P_E(t)=N_KV(t)*R(t): N_KV=%llu R(t)=%.4f (cmplx=%.3f) -> P_E=%llu elems\n"
        "kv_engram [%s]: ctrl [expand=%llu maintain=%llu contract=%llu | cold_nvme_demote=%llu pruned_inactive=%llu recycled=%llu | dist=%.4f redund=%.3f]\n"
        "kv_engram [%s]: cache RAM_hits=%llu (%.2f%%) async_nvme_pf=%llu sync_misses=%llu evictions=%llu | tiles=%llu\n",
        tag,
        (unsigned long long)s.writes_k, (unsigned long long)s.writes_v,
        q4_rmse_k, rec_rmse_k, k_mse_red,
        q4_rmse_v, rec_rmse_v, v_mse_red,
        tag,
        (unsigned long long)s.order_entries[0], (unsigned long long)s.order_entries[1],
        (unsigned long long)s.order_entries[2], (unsigned long long)s.order_entries[3],
        (unsigned long long)s.order_entries[4],
        total_slots, (double)total_slots * (double)slot_bytes_ / (1024.0 * 1024.0),
        free_pool, active_budget, cur_width,
        tag,
        (unsigned long long)n_kv_e, r_t, cmplx, (unsigned long long)p_e,
        tag,
        (unsigned long long)s.ctrl_expands, (unsigned long long)s.ctrl_maintains, (unsigned long long)s.ctrl_contracts,
        (unsigned long long)s.cold_nvme_demotions, (unsigned long long)s.inactive_pruned, (unsigned long long)s.slots_recycled,
        cur_dist, cur_redund,
        tag,
        (unsigned long long)s.ram_hits, hit_rate,
        (unsigned long long)s.nvme_async_loads, (unsigned long long)s.nvme_sync_misses,
        (unsigned long long)s.nvme_evictions, (unsigned long long)s.tile_prepares);
}

// Static C-ABI trampolines
void llama_kv_engram::cb_on_kv_write(
        void * ctx, int32_t il, int32_t is_v, int64_t cell_idx,
        const float * src_f32, const void * dst_quant, int64_t n_embd_gqa, enum ggml_type dst_type) {
    static_cast<llama_kv_engram *>(ctx)->handle_kv_write(il, is_v, cell_idx, src_f32, dst_quant, n_embd_gqa, dst_type);
}

bool llama_kv_engram::cb_prepare_layer_tile(
        void * ctx, int32_t il, int32_t n_kv, const int32_t * kv_rows, int32_t n_kv_rows, ggml_kv_engram_view * out_view) {
    return static_cast<llama_kv_engram *>(ctx)->handle_prepare_layer_tile(il, n_kv, kv_rows, n_kv_rows, out_view);
}

void llama_kv_engram::cb_release_layer_tile(void * ctx, ggml_kv_engram_view * view) {
    static_cast<llama_kv_engram *>(ctx)->handle_release_layer_tile(view);
}

void llama_kv_engram::cb_prefetch_next(void * ctx, int32_t il, int32_t n_kv) {
    static_cast<llama_kv_engram *>(ctx)->handle_prefetch_next(il, n_kv);
}

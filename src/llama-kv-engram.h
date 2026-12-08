#pragma once

#include "ggml-kv-engram.h"
#include "llama-batch.h"
#include "llama-kv-cells.h"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

struct llama_kv_engram_config {
    bool        enabled      = false;
    std::string nvme_path    = "/tmp/llama-kv-engram.bf16";
    bool        persist_file = false;
    size_t      ram_mb       = 512;   // Tier-2 bounded RAM hot cache (MiB)
    size_t      nvme_mb      = 4096;  // Tier-3 NVMe backing arena cap (MiB)
    float       tau_base     = 0.035f; // base relative-distortion admission threshold for Infini-gram
    float       scale_k      = 1.0f;  // K residual reconstruction gain
    float       scale_v      = 1.0f;  // V residual reconstruction gain
    bool        log_stats    = true;  // log distortion & parameter telemetry

    static llama_kv_engram_config from_env();
};

struct llama_kv_engram_stats {
    uint64_t writes_k          = 0;
    uint64_t writes_v          = 0;
    double   sum_sig_sq_k      = 0.0;
    double   sum_q4_err_sq_k   = 0.0;
    double   sum_rec_err_sq_k  = 0.0;
    double   sum_sig_sq_v      = 0.0;
    double   sum_q4_err_sq_v   = 0.0;
    double   sum_rec_err_sq_v  = 0.0;
    uint64_t order_entries[GGML_KV_ENGRAM_N_ORDERS]  = {0, 0, 0, 0, 0};
    double   order_energy[GGML_KV_ENGRAM_N_ORDERS]   = {0, 0, 0, 0, 0};
    uint64_t ram_hits          = 0;
    uint64_t nvme_async_loads  = 0;
    uint64_t nvme_sync_misses  = 0;
    uint64_t nvme_evictions    = 0;
    uint64_t tile_prepares     = 0;
    uint64_t total_staged_rows = 0;
    uint64_t total_unique_rows = 0;
    // Dynamic parameter allocation control loop telemetry (Image 1)
    uint64_t ctrl_expands        = 0;
    uint64_t ctrl_maintains      = 0;
    uint64_t ctrl_contracts      = 0;
    uint64_t cold_nvme_demotions = 0;
    uint64_t inactive_pruned     = 0;
    uint64_t slots_recycled      = 0;
};

class llama_kv_engram {
public:
    llama_kv_engram(
        const llama_kv_engram_config & cfg,
        const std::vector<int32_t>   & layer_ids,
        uint32_t                       kv_size,
        uint32_t                       n_stream,
        const std::vector<int32_t>   & d_k_per_layer,
        const std::vector<int32_t>   & d_v_per_layer);

    ~llama_kv_engram();

    llama_kv_engram(const llama_kv_engram &) = delete;
    llama_kv_engram & operator=(const llama_kv_engram &) = delete;

    // Hook pointers stable for lifetime of llama_kv_engram
    ggml_kv_engram_write_hook * get_write_hook(int32_t il, bool is_v);
    ggml_kv_engram_attn_hook  * get_attn_hook(int32_t il);

    // Synchronize per-cell token history (1..4-gram + rolling Infini-gram suffix hashes)
    void on_apply_ubatch(
        const llama_ubatch                & ubatch,
        const std::vector<uint32_t>       & cell_indices,
        uint32_t                            stream_idx,
        const llama_kv_cells              & cells);

    void on_clear();
    void on_cell_rm(uint32_t global_cell);
    void on_cell_cp(uint32_t src_global_cell, uint32_t dst_global_cell);

    // Telemetry snapshot & formatted log
    llama_kv_engram_stats get_stats() const;
    void log_summary(const char * tag) const;

    // C-ABI callback entrypoints
    static void cb_on_kv_write(
        void           * ctx,
        int32_t          il,
        int32_t          is_v,
        int64_t          cell_idx,
        const float    * src_f32,
        const void     * dst_quant,
        int64_t          n_embd_gqa,
        enum ggml_type   dst_type);

    static bool cb_prepare_layer_tile(
        void                * ctx,
        int32_t               il,
        int32_t               n_kv,
        const int32_t       * kv_rows,
        int32_t               n_kv_rows,
        ggml_kv_engram_view * out_view);

    static void cb_release_layer_tile(
        void                * ctx,
        ggml_kv_engram_view * view);

    static void cb_prefetch_next(
        void    * ctx,
        int32_t   il,
        int32_t   n_kv);

private:
    static constexpr uint32_t INVALID_SLOT = 0xFFFFFFFFu;
    static constexpr uint32_t CHUNK_SHIFT  = 12; // 4096 cells per lazy chunk
    static constexpr uint32_t CHUNK_SIZE   = 1u << CHUNK_SHIFT;

    struct cell_token_keys {
        uint64_t key[GGML_KV_ENGRAM_N_ORDERS] = {0, 0, 0, 0, 0};
        uint8_t  valid_mask = 0; // bit o set => order o valid
    };

    struct cell_engram_meta {
        uint32_t k_slot[GGML_KV_ENGRAM_N_ORDERS];
        uint32_t v_slot[GGML_KV_ENGRAM_N_ORDERS];
        float    k_rel_err;
        float    v_rel_err;

        cell_engram_meta() : k_rel_err(0.0f), v_rel_err(0.0f) {
            for (int o = 0; o < GGML_KV_ENGRAM_N_ORDERS; ++o) {
                k_slot[o] = INVALID_SLOT;
                v_slot[o] = INVALID_SLOT;
            }
        }
    };

    struct engram_entry_meta {
        uint32_t slot_id = INVALID_SLOT;
        uint32_t count   = 0;
        uint8_t  order   = 0;
    };

    static constexpr uint32_t OWNER_NONE = 0u;

    // Bit-packed O(1) owner back-pointer for unique single-cell engram slots:
    //   [31]    = valid (1 = unique single-cell owner, 0 = shared multi-cell)
    //   [30]    = is_v  (0 = K, 1 = V)
    //   [29:25] = ikv   (0..31)
    //   [24:22] = order (0..4)
    //   [21:0]  = cell_idx (0..4,194,303)
    static inline uint32_t pack_owner_ref(int32_t ikv, int32_t is_v, int order, uint32_t cell_idx) {
        if (ikv < 0 || ikv >= 32 || order < 0 || order >= 8 || cell_idx >= (1u << 22)) {
            return OWNER_NONE;
        }
        return (1u << 31) | ((uint32_t)(is_v & 1) << 30) | ((uint32_t)(ikv & 31) << 25)
             | ((uint32_t)(order & 7) << 22) | (cell_idx & 0x3FFFFFu);
    }

    struct ram_cache_slot {
        uint32_t slot_id   = INVALID_SLOT;
        uint32_t owner_ref = OWNER_NONE;
        uint8_t  dirty     = 0;
        uint8_t  ref_bit   = 0;
        uint8_t  shared    = 0;
    };

    struct prefetch_req {
        int32_t ikv;
        int32_t n_kv;
    };

    // Internal implementation helpers
    int32_t layer_to_ikv(int32_t il) const;
    cell_token_keys * ensure_token_keys(uint32_t global_cell);
    const cell_token_keys * get_token_keys(uint32_t global_cell) const;
    cell_engram_meta * ensure_cell_meta(int32_t ikv, uint32_t global_cell);
    const cell_engram_meta * get_cell_meta(int32_t ikv, uint32_t global_cell) const;

    // Tier-2 RAM <-> Tier-3 NVMe backing helpers (caller holds cache_mtx_)
    uint16_t * ram_acquire_locked(uint32_t slot_id, bool is_new_write, bool is_prefetch);
    void       nvme_write_slot(uint32_t slot_id, const uint16_t * data);
    void       nvme_read_slot(uint32_t slot_id, uint16_t * data);
    uint32_t   alloc_nvme_slot_locked(int order);

    // Dynamic sizing controller (Occupancy + distortion + redundancy -> Expand / Maintain / Contract)
    enum ctrl_action : uint8_t {
        CTRL_MAINTAIN = 0,
        CTRL_EXPAND   = 1,
        CTRL_CONTRACT = 2,
    };
    float compute_dynamic_tau_locked() const;
    void  rebalance_order_budgets_locked(uint32_t budget_slots);
    void  recalculate_repair_requirements_locked(bool force_contract_sweep);
    void  adjust_refcounts_locked(const std::vector<uint32_t> & dec_slots, const std::vector<uint32_t> & inc_slots);

    void handle_kv_write(
        int32_t        il,
        int32_t        is_v,
        int64_t        cell_idx,
        const float  * src_f32,
        const void   * dst_quant,
        int64_t        n_embd_gqa,
        enum ggml_type dst_type);

    bool handle_prepare_layer_tile(
        int32_t               il,
        int32_t               n_kv,
        const int32_t       * kv_rows,
        int32_t               n_kv_rows,
        ggml_kv_engram_view * out_view);

    void handle_release_layer_tile(ggml_kv_engram_view * view);
    void handle_prefetch_next(int32_t il, int32_t n_kv);
    void prefetch_worker_loop();
    void drain_pending_decode_writes();
    void sync_zc_epochs_if_needed();
    void clear_zc_owner_ref(uint32_t owner_ref);
    void mark_vram_slot_dirty_locked(uint32_t ridx);

    llama_kv_engram_config cfg_;
    uint32_t               kv_size_       = 0;
    uint32_t               n_stream_      = 1;
    uint32_t               total_cells_   = 0;
    int32_t                n_kv_layers_   = 0;
    int32_t                d_max_         = 0;
    size_t                 slot_elems_    = 0; // padded BF16 elements per slot (multiple of 32)
    size_t                 slot_bytes_    = 0; // bytes per slot in RAM & NVMe

    std::unordered_map<int32_t, int32_t> il_to_ikv_;
    std::vector<int32_t>                 ikv_to_il_;
    std::vector<int32_t>                 d_k_;
    std::vector<int32_t>                 d_v_;

    // Stable C-ABI hook objects
    std::vector<ggml_kv_engram_write_hook> hooks_write_k_;
    std::vector<ggml_kv_engram_write_hook> hooks_write_v_;
    std::vector<ggml_kv_engram_attn_hook>  hooks_attn_;

    // Lazy chunked per-cell token keys and per-(layer, cell) engram slot references
    mutable std::shared_mutex                                   meta_mtx_;
    std::vector<std::unique_ptr<cell_token_keys[]>>             token_chunks_;
    std::vector<std::vector<std::unique_ptr<cell_engram_meta[]>>> layer_cell_chunks_;
    std::atomic<uint32_t>                                       active_cells_{0};

    // 5-order hierarchical hash indices: key -> engram_entry_meta
    // Key incorporates (ikv, is_v, order, ngram_hash)
    mutable std::mutex                                          store_mtx_;
    std::unordered_map<uint64_t, engram_entry_meta>             order_maps_[GGML_KV_ENGRAM_N_ORDERS];

    // Dynamic sizing controller state (protected by store_mtx_)
    // Exact sizing law: P_E(t) = N_KV(t) * R(t)
    uint32_t              nvme_max_slots_      = 0;
    uint32_t              nvme_next_slot_      = 0;
    uint32_t              active_param_budget_ = 0;
    int                   active_order_width_  = GGML_KV_ENGRAM_N_ORDERS;
    float                 ctrl_tau_mult_       = 1.0f;
    ctrl_action           last_ctrl_action_    = CTRL_MAINTAIN;
    uint32_t              last_ctrl_cells_     = 0;
    uint64_t              kv_elems_per_cell_   = 0; // sum_l (d_k[l] + d_v[l])
    uint64_t              last_n_kv_elems_     = 0; // N_KV(t)
    double                dyn_ratio_r_         = 0.0; // R(t): continuous dynamic residual parameter ratio
    uint64_t              target_p_e_elems_    = 0; // P_E(t) = N_KV(t) * R(t)
    double                last_complexity_     = 0.0; // C(t) in [0..1]
    uint32_t              order_cap_[GGML_KV_ENGRAM_N_ORDERS] = {0, 0, 0, 0, 0};
    double                ema_rel_err_         = 0.08;
    double                ema_redundancy_      = 0.0;
    uint64_t              ctrl_updates_        = 0;
    std::vector<uint32_t> active_refcount_;    // per-slot active KV cell references (contraction preserves refcount > 0)
    std::vector<uint32_t> free_slots_;         // recycled inactive slots after pruning/merging

    // Tier-2 bounded RAM hot cache + Tier-3 NVMe arena (protected by cache_mtx_)
    mutable std::mutex                cache_mtx_;
    int                               nvme_fd_        = -1;
    uint32_t                          ram_cap_slots_  = 0;
    uint32_t                          clock_hand_     = 0;
    std::atomic<uint64_t>             evict_epoch_{1}; // bumped whenever any slot leaves Tier-2 RAM
    std::vector<uint16_t>             ram_slab_;      // [ram_cap_slots_ * slot_elems_]
    std::vector<ram_cache_slot>       ram_meta_;      // [ram_cap_slots_]
    std::vector<uint32_t>             slot_to_ram_;   // O(1) direct table: slot_id -> ram_idx (INVALID_SLOT if cold)

    // O(1) persistent fixed-address per-layer zero-copy RAM ID cache + live meta + decode write slots
    // Fixed allocation for lifetime of llama_kv_engram -> 100% CUDA-graph-capturable!
    size_t                                        zc_layer_stride_ = 0; // total_cells_ * GGML_KV_ENGRAM_N_ORDERS
    std::vector<int32_t>                          zc_k_ids_flat_;
    std::vector<int32_t>                          zc_v_ids_flat_;
    std::vector<ggml_kv_engram_layer_meta>        zc_meta_;
    std::vector<ggml_kv_engram_decode_write_slot> decode_slots_; // [2 * n_kv_layers_]: 2*ikv = K, 2*ikv+1 = V
    std::unique_ptr<ggml_kv_engram_vram_sync>     vram_sync_;    // fixed mapped dirty list for Tier-1 GDDR6X mirror
    std::vector<int32_t>                          zc_valid_cells_;
    std::vector<uint64_t>                         zc_epoch_;

    // Tier-1 per-layer tile staging buffers (reused across calls, zero full BF16 KV cache)
    std::mutex            stage_mtx_;
    std::vector<int32_t>  stage_k_ids_;
    std::vector<int32_t>  stage_v_ids_;
    std::vector<uint16_t> stage_k_pool_;
    std::vector<uint16_t> stage_v_pool_;
    std::vector<uint32_t> stage_k_gen_;
    std::vector<int32_t>  stage_k_local_;
    std::vector<uint32_t> stage_v_gen_;
    std::vector<int32_t>  stage_v_local_;
    uint32_t              stage_cur_gen_ = 1;

    // Background async NVMe -> RAM prefetch thread
    std::mutex              pf_mtx_;
    std::condition_variable pf_cv_;
    std::deque<prefetch_req> pf_queue_;
    bool                    pf_stop_ = false;
    std::thread             pf_thread_;

    // Telemetry (protected by stats_mtx_ / atomics)
    mutable std::mutex    stats_mtx_;
    llama_kv_engram_stats stats_;
};

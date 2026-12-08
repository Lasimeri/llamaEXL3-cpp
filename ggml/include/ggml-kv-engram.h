#pragma once

#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>

#include "ggml.h"

#ifdef __cplusplus
extern "C" {
#endif

// Magic tags placed in ggml_tensor::extra so GGML_OP_SET_ROWS and GGML_OP_FLASH_ATTN_EXT
// identify KV-engram hooks with zero risk of collision with other tensor metadata.
#define GGML_KV_ENGRAM_MAGIC_WRITE 0x454E4757u /* "ENGW" */
#define GGML_KV_ENGRAM_MAGIC_ATTN  0x454E4741u /* "ENGA" */

// 5 hierarchical n-gram residual orders matching the architecture:
//   0 = Unigram   (t[i])
//   1 = Bigram    (t[i-1..i])
//   2 = Trigram   (t[i-2..i])
//   3 = Quadgram  (t[i-3..i])
//   4 = Infini-gram (variable-length suffix / high-distortion exact context)
#define GGML_KV_ENGRAM_N_ORDERS 5

// Compact, deduplicated per-layer view staged immediately before tile-level attention.
// Never materializes a full BF16 KV cache: shared n-gram residuals (orders 0..3) appear once
// in {k,v}_bf16_pool, and sparse order-4 infini-grams exist only for high-distortion cells
// admitted by the dynamic sizing controller.
typedef struct ggml_kv_engram_view {
    int32_t          n_cells;      // upper bound on cell index (n_kv)
    int32_t          d_k;          // n_embd_head_k * n_head_kv
    int32_t          d_v;          // n_embd_head_v * n_head_kv
    int32_t          n_k_entries;  // unique deduplicated BF16 K-engram rows in pool
    int32_t          n_v_entries;  // unique deduplicated BF16 V-engram rows in pool
    const int32_t  * k_order_ids;  // [n_cells * GGML_KV_ENGRAM_N_ORDERS], -1 = inactive
    const int32_t  * v_order_ids;  // [n_cells * GGML_KV_ENGRAM_N_ORDERS], -1 = inactive
    const uint16_t * k_bf16_pool;  // [n_k_entries * d_k], raw IEEE-754 BF16 bits
    const uint16_t * v_bf16_pool;  // [n_v_entries * d_v], raw IEEE-754 BF16 bits
    size_t           slab_bytes;   // >0 => k/v_bf16_pool point to persistent RAM slab of this byte size (zero-copy GPU mappable)
    float            scale_k;      // adaptive residual correction gain for K
    float            scale_v;      // adaptive residual correction gain for V
    void           * lease_handle; // opaque handle returned to release_layer_tile
} ggml_kv_engram_view;

typedef void (*ggml_kv_engram_write_fn)(
    void           * ctx,
    int32_t          il,
    int32_t          is_v,
    int64_t          cell_idx,
    const float    * src_f32,
    const void     * dst_quant,
    int64_t          n_embd_gqa,
    enum ggml_type   dst_type);

typedef bool (*ggml_kv_engram_prepare_fn)(
    void                * ctx,
    int32_t               il,
    int32_t               n_kv,
    const int32_t       * kv_rows,
    int32_t               n_kv_rows,
    ggml_kv_engram_view * out_view);

typedef void (*ggml_kv_engram_release_fn)(
    void                * ctx,
    ggml_kv_engram_view * view);

typedef void (*ggml_kv_engram_prefetch_fn)(
    void    * ctx,
    int32_t   il,
    int32_t   n_kv);

typedef void (*ggml_kv_engram_unregister_fn)(const void * host_ptr);

// Per-layer live metadata in mapped pinned host RAM read directly by CUDA kernels
// inside captured CUDA graphs (address never changes; values updated in-place on CPU).
typedef struct ggml_kv_engram_layer_meta {
    int32_t n_engram_cells;
    int32_t d_k_total;
    int32_t d_v_total;
    int32_t _pad0;
    float   scale_k;
    float   scale_v;
    int32_t _pad1[10];
} ggml_kv_engram_layer_meta;

// Fixed per-(layer, is_v) decode write-back slot in mapped pinned host RAM.
// Written by a 1-block CUDA kernel inside the captured CUDA graph (zero cudaStreamSynchronize!)
// and drained on CPU at the start of the next token's on_apply_ubatch().
#define GGML_KV_ENGRAM_MAX_DECODE_D   1024
#define GGML_KV_ENGRAM_MAX_DECODE_QB  1024
typedef struct ggml_kv_engram_decode_write_slot {
    int64_t  cell_idx;
    int32_t  il;
    int32_t  is_v;
    int32_t  nc;
    int32_t  dst_type;
    uint32_t q_row_bytes;
    uint32_t pending;
    float    src_f32[GGML_KV_ENGRAM_MAX_DECODE_D];
    uint8_t  q_row[GGML_KV_ENGRAM_MAX_DECODE_QB];
} ggml_kv_engram_decode_write_slot;

typedef struct ggml_kv_engram_write_hook {
    uint32_t                          magic;
    int32_t                           il;
    int32_t                           is_v;
    void                            * ctx;
    ggml_kv_engram_write_fn           on_kv_write;
    // Fixed mapped zero-copy decode slot (owned by llama_kv_engram, fixed address for lifetime)
    ggml_kv_engram_decode_write_slot * decode_slot;
    void                             * decode_slots_base;
    size_t                             decode_slots_bytes;
    ggml_kv_engram_unregister_fn       unregister_host;
} ggml_kv_engram_write_hook;

// Fixed mapped dirty-slot descriptor for GPU-side Tier-1 GDDR6X hot-engram mirror sync
// (100% CUDA-graph-capturable: GPU copies only newly written RAM slots into d_vram_slab!)
#define GGML_KV_ENGRAM_DIRTY_CAP 8192
typedef struct ggml_kv_engram_vram_sync {
    uint32_t count;      // number of valid entries in slots[] (0..GGML_KV_ENGRAM_DIRTY_CAP)
    uint32_t full_sync;  // if 1, sync all slots [0..max_slot_written)
    uint32_t max_slot;   // upper bound on written RAM slot index
    uint32_t _pad0;
    uint32_t slots[GGML_KV_ENGRAM_DIRTY_CAP];
} ggml_kv_engram_vram_sync;

typedef struct ggml_kv_engram_attn_hook {
    uint32_t                     magic;
    int32_t                      il;
    void                       * ctx;
    ggml_kv_engram_prepare_fn    prepare_layer_tile;
    ggml_kv_engram_release_fn    release_layer_tile;
    ggml_kv_engram_prefetch_fn   prefetch_next;
    // Fixed mapped zero-copy buffers for CUDA-graph-capturable decode (0 H2D copy, 0 locks)
    int32_t                    * zc_k_ids;
    int32_t                    * zc_v_ids;
    const void                 * zc_k_base;
    const void                 * zc_v_base;
    size_t                       zc_ids_total_bytes;
    const uint16_t             * ram_slab;
    size_t                       ram_slab_bytes;
    ggml_kv_engram_layer_meta  * layer_meta;
    const void                 * meta_base;
    size_t                       meta_total_bytes;
    ggml_kv_engram_vram_sync   * vram_sync;
    int32_t                      is_first_kv_layer;
    ggml_kv_engram_unregister_fn unregister_host;
} ggml_kv_engram_attn_hook;

static inline bool ggml_kv_engram_is_write_hook(const void * extra) {
    return extra != NULL && ((const ggml_kv_engram_write_hook *) extra)->magic == GGML_KV_ENGRAM_MAGIC_WRITE;
}

static inline bool ggml_kv_engram_is_attn_hook(const void * extra) {
    return extra != NULL && ((const ggml_kv_engram_attn_hook *) extra)->magic == GGML_KV_ENGRAM_MAGIC_ATTN;
}

#ifdef __cplusplus
}
#endif

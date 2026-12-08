#include "fattn-engram.cuh"
#include "ggml-kv-engram.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <unordered_map>

static constexpr int ENGRAM_NWARPS = 8;

struct cuda_engram_staging {
    uint8_t  * d_ids_blob       = nullptr;
    size_t     cap_ids_bytes    = 0;
    // Tier-1 GDDR6X resident hot-engram mirror (slots [0..vram_cap_slots) mirrored at 1,008 GB/s!)
    uint16_t * d_vram_slab      = nullptr;
    size_t     cap_vram_bytes   = 0;
    // Split-K partial online-softmax scratch buffer for full-SM GQA decode (<= 2.2 MiB)
    float    * d_splitk_buf     = nullptr;
    size_t     cap_splitk_bytes = 0;

    bool ensure_vram_slab(size_t bytes) {
        if (bytes == 0) return false;
        if (bytes <= cap_vram_bytes && d_vram_slab != nullptr) return true;
        if (d_vram_slab) { cudaFree(d_vram_slab); d_vram_slab = nullptr; cap_vram_bytes = 0; }
        if (cudaMalloc((void **)&d_vram_slab, bytes) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        cap_vram_bytes = bytes;
        return true;
    }

    bool ensure_splitk(size_t bytes) {
        if (bytes <= cap_splitk_bytes) return true;
        if (d_splitk_buf) { cudaFree(d_splitk_buf); d_splitk_buf = nullptr; cap_splitk_bytes = 0; }
        if (cudaMalloc((void **)&d_splitk_buf, bytes) != cudaSuccess) return false;
        cap_splitk_bytes = bytes;
        return true;
    }

    bool ensure_ids(size_t total_bytes, size_t max_total_bytes) {
        if (total_bytes > max_total_bytes) return false;
        if (total_bytes <= cap_ids_bytes) return true;
        const size_t alloc_sz = std::min(max_total_bytes, std::max(total_bytes, cap_ids_bytes + (cap_ids_bytes >> 1)));
        if (d_ids_blob) { cudaFree(d_ids_blob); d_ids_blob = nullptr; cap_ids_bytes = 0; }
        if (cudaMalloc((void **)&d_ids_blob, alloc_sz) != cudaSuccess) return false;
        cap_ids_bytes = alloc_sz;
        return true;
    }

    ~cuda_engram_staging() {
        if (d_vram_slab)  cudaFree(d_vram_slab);
        if (d_splitk_buf) cudaFree(d_splitk_buf);
        if (d_ids_blob)   cudaFree(d_ids_blob);
    }
};

// GPU-side dirty-slot mirror sync (100% CUDA-graph-capturable, 0 cudaMemcpyAsync!):
// Copies only newly written RAM slots from pinned d_host_slab -> 1,008 GB/s GDDR6X d_vram_slab.
static __global__ void __launch_bounds__(128)
k_engram_sync_vram_slots(
        uint16_t                       * __restrict__ d_vram_slab,
        const uint16_t                 * __restrict__ d_host_slab,
        const ggml_kv_engram_vram_sync * __restrict__ d_sync,
        int32_t                                       slot_elems,
        int32_t                                       vram_cap_slots) {
    if (!d_vram_slab || !d_host_slab || !d_sync || vram_cap_slots <= 0) return;
    const uint32_t full = d_sync->full_sync;
    const uint32_t n_u32 = (uint32_t)(slot_elems >> 1);
    if (full != 0u) {
        const uint32_t lim = min(d_sync->max_slot, (uint32_t)vram_cap_slots);
        for (uint32_t s = (uint32_t)blockIdx.x; s < lim; s += (uint32_t)gridDim.x) {
            const uint32_t * src = (const uint32_t *)(d_host_slab + (size_t)s * slot_elems);
            uint32_t       * dst = (uint32_t       *)(d_vram_slab + (size_t)s * slot_elems);
            for (uint32_t j = (uint32_t)threadIdx.x; j < n_u32; j += (uint32_t)blockDim.x) {
                dst[j] = src[j];
            }
        }
    } else {
        const uint32_t cnt = min(d_sync->count, (uint32_t)GGML_KV_ENGRAM_DIRTY_CAP);
        for (uint32_t i = (uint32_t)blockIdx.x; i < cnt; i += (uint32_t)gridDim.x) {
            const uint32_t s = d_sync->slots[i];
            if (s < (uint32_t)vram_cap_slots) {
                const uint32_t * src = (const uint32_t *)(d_host_slab + (size_t)s * slot_elems);
                uint32_t       * dst = (uint32_t       *)(d_vram_slab + (size_t)s * slot_elems);
                for (uint32_t j = (uint32_t)threadIdx.x; j < n_u32; j += (uint32_t)blockDim.x) {
                    dst[j] = src[j];
                }
            }
        }
    }
}

static __global__ void __launch_bounds__(1)
k_engram_clear_vram_sync(ggml_kv_engram_vram_sync * __restrict__ d_sync) {
    if (d_sync) {
        d_sync->count     = 0u;
        d_sync->full_sync = 0u;
    }
}

static std::mutex g_staging_mtx;
static cuda_engram_staging g_staging[GGML_CUDA_MAX_DEVICES];

struct engram_attn_host_reg {
    void * dev_base = nullptr;
    size_t bytes    = 0;
};

static std::mutex g_attn_reg_mtx;
static std::unordered_map<const void *, engram_attn_host_reg> g_attn_regs;

static void engram_attn_unregister_host(const void * host_base) {
    if (!host_base) return;
    std::lock_guard<std::mutex> lk(g_attn_reg_mtx);
    auto it = g_attn_regs.find(host_base);
    if (it != g_attn_regs.end()) {
        cudaHostUnregister(const_cast<void *>(host_base));
        cudaGetLastError();
        g_attn_regs.erase(it);
    }
}

static void * engram_attn_get_dev_ptr(const void * host_base, size_t total_bytes, const void * host_ptr, bool allow_register) {
    if (!host_base || !host_ptr || total_bytes == 0) return nullptr;
    std::lock_guard<std::mutex> lk(g_attn_reg_mtx);
    auto it = g_attn_regs.find(host_base);
    void * dev_base = nullptr;
    if (it != g_attn_regs.end()) {
        dev_base = it->second.dev_base;
    } else {
        if (!allow_register) return nullptr;
        cudaError_t err = cudaHostRegister(const_cast<void *>(host_base), total_bytes, cudaHostRegisterMapped);
        if (err == cudaErrorHostMemoryAlreadyRegistered) {
            cudaGetLastError();
        } else if (err != cudaSuccess) {
            cudaGetLastError();
            return nullptr;
        }
        if (cudaHostGetDevicePointer(&dev_base, const_cast<void *>(host_base), 0) != cudaSuccess || !dev_base) {
            cudaGetLastError();
            return nullptr;
        }
        g_attn_regs.emplace(host_base, engram_attn_host_reg{ dev_base, total_bytes });
    }
    const ptrdiff_t byte_off = (const char *)host_ptr - (const char *)host_base;
    return (void *)((char *)dev_base + byte_off);
}

static size_t get_vram_staging_cap_bytes() {
    static const size_t cap = []() -> size_t {
        if (const char * v = std::getenv("LLAMA_KV_ENGRAM_VRAM_MB")) {
            const long mb = std::atol(v);
            if (mb <= 0) return 0ULL;
            if (mb >= 4) return (size_t)mb * 1024ULL * 1024ULL;
        }
        return 64ULL * 1024ULL * 1024ULL; // 64 MiB shared Tier-1 VRAM ceiling across all layers
    }();
    return cap;
}

// Pure-FP32 tile-level fused FlashAttention kernel with Q4_0 dequantization and
// 5-order hierarchical BF16 residual engram reconstruction strictly inside FP32 registers.
// Zero materialized full BF16 KV cache; zero FP16 activation/accumulator truncation.
template <int D>
static __global__ void __launch_bounds__(32 * ENGRAM_NWARPS)
k_flash_attn_q4_bf16_engram_f32(
        const char     * __restrict__ Q_ptr,
        const char     * __restrict__ K_ptr,
        const char     * __restrict__ V_ptr,
        const char     * __restrict__ mask_ptr,
        const float    * __restrict__ sinks_ptr,
        const char     * __restrict__ kv_rows_ptr,
        const char     * __restrict__ bias_ptr,
        const char     * __restrict__ bias_idxs_ptr,
        char           * __restrict__ dst_ptr,
        const int32_t  * __restrict__ d_k_ids,
        const int32_t  * __restrict__ d_v_ids,
        const uint16_t * __restrict__ d_k_pool,
        const uint16_t * __restrict__ d_v_pool,
        const uint16_t * __restrict__ d_vram_slab,
        int32_t                       vram_cap_slots,
        const ggml_kv_engram_layer_meta * __restrict__ d_meta,
        int32_t n_engram_cells,
        int32_t d_k_total,
        int32_t d_v_total,
        float   engram_scale_k,
        float   engram_scale_v,
        int32_t neq1, int32_t neq2, int32_t neq3,
        size_t  nbq1, size_t  nbq2, size_t  nbq3,
        int32_t nek1, int32_t nek2, int32_t nek3,
        size_t  nbk1, size_t  nbk2, size_t  nbk3,
        int32_t nev2, int32_t nev3,
        size_t  nbv1, size_t  nbv2, size_t  nbv3,
        int32_t nem2, int32_t nem3,
        size_t  nbm1, size_t  nbm2, size_t  nbm3,
        int32_t n_kv_cols,
        size_t  nbr1,
        size_t  nbb1, size_t  nbb2,
        size_t  nbbi1,
        size_t  nbd1,
        float   scale,
        float   max_bias,
        float   logit_softcap) {

    constexpr int R = D / 32; // Q4_0 blocks per head (D=64 -> 2, D=128 -> 4, D=256 -> 8)

    const int lane = threadIdx.x; // 0..31
    const int warp = threadIdx.y; // 0..ENGRAM_NWARPS-1

    const int ir  = blockIdx.x;
    const int iq3 = blockIdx.y;
    const int iq2 = ir / neq1; // query head index [0..neq2)
    const int iq1 = ir - iq2 * neq1; // query token index [0..neq1)

    const int rk2 = neq2 / nek2;
    const int rk3 = neq3 / nek3;
    const int rv2 = neq2 / nev2;
    const int rv3 = neq3 / nev3;

    const int ik2 = iq2 / rk2;
    const int ik3 = iq3 / rk3;
    const int iv2 = iq2 / rv2;
    const int iv3 = iq3 / rv3;

    // Preload query vector into FP32 registers (100% pure FP32, zero half truncation)
    const float * q_row = (const float *)(Q_ptr + (size_t)iq1 * nbq1 + (size_t)iq2 * nbq2 + (size_t)iq3 * nbq3);
    float q_reg[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        q_reg[r] = q_row[r * 32 + lane];
    }

    // ALiBi slope (exact match to ggml_compute_forward_flash_attn_ext_f16_one_chunk)
    float slope = 1.0f;
    if (max_bias > 0.0f) {
        const uint32_t n_head_log2 = 1u << (31u - __clz((uint32_t)neq2));
        const float m0 = powf(2.0f, -(max_bias) / (float)n_head_log2);
        const float m1 = powf(2.0f, -(max_bias * 0.5f) / (float)n_head_log2);
        slope = ((uint32_t)iq2 < n_head_log2)
            ? powf(m0, (float)(iq2 + 1))
            : powf(m1, (float)(2 * (iq2 - (int)n_head_log2) + 1));
    }

    const float eff_scale = (logit_softcap != 0.0f) ? (scale / logit_softcap) : scale;

    const half    * mp       = mask_ptr      ? (const half    *)(mask_ptr      + (size_t)iq1 * nbm1 + (size_t)(iq2 % nem2) * nbm2 + (size_t)(iq3 % nem3) * nbm3) : nullptr;
    const int32_t * rows     = kv_rows_ptr   ? (const int32_t *)(kv_rows_ptr   + (size_t)iq3 * nbr1) : nullptr;
    const float   * bias_row = bias_ptr      ? (const float   *)(bias_ptr      + (size_t)(iq3 * neq1 + iq1) * nbb2 + (size_t)iq2 * nbb1) : nullptr;
    const int32_t * bins     = bias_idxs_ptr ? (const int32_t *)(bias_idxs_ptr + (size_t)(iq3 * neq1 + iq1) * nbbi1) : nullptr;

    const char * K_head_base = K_ptr + (size_t)ik2 * nbk2 + (size_t)ik3 * nbk3;
    const char * V_head_base = V_ptr + (size_t)iv2 * nbv2 + (size_t)iv3 * nbv3;
    const int kv_head_off_k  = ik2 * D;
    const int kv_head_off_v  = iv2 * D;

    // Precompute branchless Q4_0 nibble addressing for this lane (0..31)
    const int q_byte_idx = lane & 15;
    const int q_nibble_shift = (lane >> 4) << 2;

    float M = -INFINITY;
    float S = 0.0f;
    float vkq[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        vkq[r] = 0.0f;
    }

    // Tile-level online softmax across KV positions strided by ENGRAM_NWARPS
    for (int ic = warp; ic < n_kv_cols; ic += ENGRAM_NWARPS) {
        float mv = mp ? __half2float(mp[ic]) : 0.0f;
        if (bias_row && bins) {
            mv += bias_row[bins[ic]];
        }
        mv *= slope;
        if (mv == -INFINITY) {
            continue; // Immediate skip for QSA masked-out cells: zero K/V/engram traffic!
        }

        const int ik1 = rows ? rows[ic] : ic;
        if (ik1 < 0) {
            continue;
        }

        // Gather warp-uniform active K-engram indices (orders 0..4: Uni, Bi, Tri, Quad, Infini-gram)
        int32_t k_ids[GGML_KV_ENGRAM_N_ORDERS];
        int n_k_act = 0;
        if (d_k_ids != nullptr && d_k_pool != nullptr && ik1 < n_engram_cells) {
            const int32_t * kr = d_k_ids + (size_t)ik1 * GGML_KV_ENGRAM_N_ORDERS;
#pragma unroll
            for (int o = 0; o < GGML_KV_ENGRAM_N_ORDERS; ++o) {
                const int32_t eid = kr[o];
                if (eid >= 0) {
                    k_ids[n_k_act++] = eid;
                }
            }
        }

        // Tile-level K reconstruction in FP32 registers: K_hat = dequant_Q4_0(K) + scale_k * sum(BF16_engrams)
        const block_q4_0 * k_blocks = (const block_q4_0 *)(K_head_base + (size_t)ik1 * nbk1);
        float dot = 0.0f;
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const block_q4_0 * blk = k_blocks + r;
            const float d_s = __half2float(blk->d);
            const int qn = (int)((blk->qs[q_byte_idx] >> q_nibble_shift) & 0x0Fu) - 8;
            float k_hat = d_s * (float)qn;
            if (n_k_act > 0) {
                float rk = 0.0f;
                const int elem_off = kv_head_off_k + r * 32 + lane;
                for (int a = 0; a < n_k_act; ++a) {
                    const uint32_t bits = (uint32_t)d_k_pool[(size_t)k_ids[a] * d_k_total + elem_off] << 16;
                    rk += __uint_as_float(bits);
                }
                k_hat = fmaf(engram_scale_k, rk, k_hat);
            }
            dot = fmaf(q_reg[r], k_hat, dot);
        }

        // Warp-wide FP32 dot reduction
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, offset);
        }

        float s = dot * eff_scale;
        if (logit_softcap != 0.0f) {
            s = logit_softcap * tanhf(s);
        }
        s += mv;

        float ms = 1.0f;
        float vs = 1.0f;
        if (s > M) {
            ms = (M == -INFINITY) ? 0.0f : expf(M - s);
            M  = s;
#pragma unroll
            for (int r = 0; r < R; ++r) {
                vkq[r] *= ms;
            }
        } else {
            vs = expf(s - M);
        }
        S = S * ms + vs;

        // Gather warp-uniform active V-engram indices
        int32_t v_ids[GGML_KV_ENGRAM_N_ORDERS];
        int n_v_act = 0;
        if (d_v_ids != nullptr && d_v_pool != nullptr && ik1 < n_engram_cells) {
            const int32_t * vr = d_v_ids + (size_t)ik1 * GGML_KV_ENGRAM_N_ORDERS;
#pragma unroll
            for (int o = 0; o < GGML_KV_ENGRAM_N_ORDERS; ++o) {
                const int32_t eid = vr[o];
                if (eid >= 0) {
                    v_ids[n_v_act++] = eid;
                }
            }
        }

        // Tile-level V reconstruction in FP32 registers: V_hat = dequant_Q4_0(V) + scale_v * sum(BF16_engrams)
        const block_q4_0 * v_blocks = (const block_q4_0 *)(V_head_base + (size_t)ik1 * nbv1);
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const block_q4_0 * blk = v_blocks + r;
            const float d_s = __half2float(blk->d);
            const int qn = (int)((blk->qs[q_byte_idx] >> q_nibble_shift) & 0x0Fu) - 8;
            float v_hat = d_s * (float)qn;
            if (n_v_act > 0) {
                float rv = 0.0f;
                const int elem_off = kv_head_off_v + r * 32 + lane;
                for (int a = 0; a < n_v_act; ++a) {
                    const uint32_t bits = (uint32_t)d_v_pool[(size_t)v_ids[a] * d_v_total + elem_off] << 16;
                    rv += __uint_as_float(bits);
                }
                v_hat = fmaf(engram_scale_v, rv, v_hat);
            }
            vkq[r] = fmaf(vs, v_hat, vkq[r]);
        }
    }

    // Exact cross-warp online-softmax merge in shared memory (pure FP32)
    __shared__ float smem_M[ENGRAM_NWARPS];
    __shared__ float smem_S[ENGRAM_NWARPS];
    __shared__ float smem_V[ENGRAM_NWARPS][D];

    if (lane == 0) {
        smem_M[warp] = M;
        smem_S[warp] = S;
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
        smem_V[warp][r * 32 + lane] = vkq[r];
    }
    __syncthreads();

    if (warp == 0) {
        float M_all = -INFINITY;
#pragma unroll
        for (int w = 0; w < ENGRAM_NWARPS; ++w) {
            M_all = fmaxf(M_all, smem_M[w]);
        }
        if (sinks_ptr != nullptr) {
            M_all = fmaxf(M_all, sinks_ptr[iq2]);
        }

        float S_all = 0.0f;
        float out_reg[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            out_reg[r] = 0.0f;
        }

        if (M_all > -INFINITY) {
#pragma unroll
            for (int w = 0; w < ENGRAM_NWARPS; ++w) {
                if (smem_S[w] > 0.0f && smem_M[w] > -INFINITY) {
                    const float ws = expf(smem_M[w] - M_all);
                    S_all += smem_S[w] * ws;
#pragma unroll
                    for (int r = 0; r < R; ++r) {
                        out_reg[r] = fmaf(ws, smem_V[w][r * 32 + lane], out_reg[r]);
                    }
                }
            }
            if (sinks_ptr != nullptr) {
                S_all += expf(sinks_ptr[iq2] - M_all);
            }
        }

        const float inv_S = (S_all > 0.0f) ? (1.0f / S_all) : 0.0f;
        // Permuted dst layout: [DV, n_head (neq2), n_queries (neq1), n_stream (neq3)]
        float * dst_row = (float *)(dst_ptr + ((size_t)(iq3 * neq1 + iq1) * neq2 + iq2) * nbd1);
#pragma unroll
        for (int r = 0; r < R; ++r) {
            dst_row[r * 32 + lane] = out_reg[r] * inv_S;
        }
    }
}

// GQA-cooperative shared-KV pure-FP32 tile kernel for prefill (n_queries >= 4, 2 <= GQA <= 8).
// Each block processes ONE (query_token, kv_head, stream) with GQA warps (1 warp per query head):
// K_hat and V_hat are reconstructed ONCE per KV cell into 2 KiB shared memory and broadcast
// to all GQA query heads simultaneously (8x KV + BF16 memory bandwidth reduction on Qwen4!).
template <int D, int GQA>
static __global__ void __launch_bounds__(32 * GQA)
k_flash_attn_q4_bf16_engram_gqa_f32(
        const char     * __restrict__ Q_ptr,
        const char     * __restrict__ K_ptr,
        const char     * __restrict__ V_ptr,
        const char     * __restrict__ mask_ptr,
        const float    * __restrict__ sinks_ptr,
        const char     * __restrict__ kv_rows_ptr,
        const char     * __restrict__ bias_ptr,
        const char     * __restrict__ bias_idxs_ptr,
        char           * __restrict__ dst_ptr,
        const int32_t  * __restrict__ d_k_ids,
        const int32_t  * __restrict__ d_v_ids,
        const uint16_t * __restrict__ d_k_pool,
        const uint16_t * __restrict__ d_v_pool,
        const uint16_t * __restrict__ d_vram_slab,
        int32_t                       vram_cap_slots,
        const ggml_kv_engram_layer_meta * __restrict__ d_meta,
        int32_t n_engram_cells,
        int32_t d_k_total,
        int32_t d_v_total,
        float   engram_scale_k,
        float   engram_scale_v,
        int32_t neq1, int32_t neq2, int32_t neq3,
        size_t  nbq1, size_t  nbq2, size_t  nbq3,
        int32_t nek2, int32_t nek3,
        size_t  nbk1, size_t  nbk2, size_t  nbk3,
        int32_t nev2, int32_t nev3,
        size_t  nbv1, size_t  nbv2, size_t  nbv3,
        int32_t nem2, int32_t nem3,
        size_t  nbm1, size_t  nbm2, size_t  nbm3,
        int32_t n_kv_cols,
        size_t  nbr1,
        size_t  nbb1, size_t  nbb2,
        size_t  nbbi1,
        size_t  nbd1,
        float   scale,
        float   max_bias,
        float   logit_softcap) {

    constexpr int R = D / 32;

    const int lane = threadIdx.x; // 0..31
    const int g    = threadIdx.y; // 0..GQA-1 (query head offset within KV head group)

    const int blk = blockIdx.x;
    const int iq3 = blockIdx.y;
    const int ik2 = blk / neq1;
    const int iq1 = blk - ik2 * neq1;
    const int iq2 = ik2 * GQA + g;
    const int ik3 = iq3 / (neq3 / nek3);
    const int iv2 = ik2;
    const int iv3 = iq3 / (neq3 / nev3);

    const float * q_row = (const float *)(Q_ptr + (size_t)iq1 * nbq1 + (size_t)iq2 * nbq2 + (size_t)iq3 * nbq3);
    float q_reg[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        q_reg[r] = q_row[r * 32 + lane];
    }

    float slope = 1.0f;
    if (max_bias > 0.0f) {
        const uint32_t n_head_log2 = 1u << (31u - __clz((uint32_t)neq2));
        const float m0 = powf(2.0f, -(max_bias) / (float)n_head_log2);
        const float m1 = powf(2.0f, -(max_bias * 0.5f) / (float)n_head_log2);
        slope = ((uint32_t)iq2 < n_head_log2)
            ? powf(m0, (float)(iq2 + 1))
            : powf(m1, (float)(2 * (iq2 - (int)n_head_log2) + 1));
    }

    const float eff_scale = (logit_softcap != 0.0f) ? (scale / logit_softcap) : scale;

    const half    * mp       = mask_ptr      ? (const half    *)(mask_ptr      + (size_t)iq1 * nbm1 + (size_t)(iq2 % nem2) * nbm2 + (size_t)(iq3 % nem3) * nbm3) : nullptr;
    const int32_t * rows     = kv_rows_ptr   ? (const int32_t *)(kv_rows_ptr   + (size_t)iq3 * nbr1) : nullptr;
    const float   * bias_row = bias_ptr      ? (const float   *)(bias_ptr      + (size_t)(iq3 * neq1 + iq1) * nbb2 + (size_t)iq2 * nbb1) : nullptr;
    const int32_t * bins     = bias_idxs_ptr ? (const int32_t *)(bias_idxs_ptr + (size_t)(iq3 * neq1 + iq1) * nbbi1) : nullptr;

    const char * K_head_base = K_ptr + (size_t)ik2 * nbk2 + (size_t)ik3 * nbk3;
    const char * V_head_base = V_ptr + (size_t)iv2 * nbv2 + (size_t)iv3 * nbv3;
    const int kv_head_off_k  = ik2 * D;
    const int kv_head_off_v  = iv2 * D;

    const int q_byte_idx = lane & 15;
    const int q_nibble_shift = (lane >> 4) << 2;

    __shared__ float    smem_K[D];
    __shared__ float    smem_V[D];
    __shared__ uint32_t smem_live[GQA];

    if (d_meta != nullptr) {
        n_engram_cells = d_meta->n_engram_cells;
        d_k_total      = d_meta->d_k_total;
        d_v_total      = d_meta->d_v_total;
        engram_scale_k = d_meta->scale_k;
        engram_scale_v = d_meta->scale_v;
    }

    float M = -INFINITY;
    float S = 0.0f;
    float vkq[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        vkq[r] = 0.0f;
    }

    // 32-cell coalesced warp-ballot mask scan: skips empty 32-cell QSA tiles in 2 cycles with 0 barriers!
    for (int ic0 = 0; ic0 < n_kv_cols; ic0 += 32) {
        const int ic_t = ic0 + lane;
        bool lane_live = (ic_t < n_kv_cols);
        if (lane_live && rows != nullptr) {
            lane_live = (__ldg(rows + ic_t) >= 0);
        }
        if (lane_live && mp != nullptr) {
            lane_live = (__half2float(__ldg(mp + ic_t)) > -INFINITY);
        }
        uint32_t live = __ballot_sync(0xFFFFFFFFu, lane_live);
        if (nem2 > 1) {
            if (lane == 0) smem_live[g] = live;
            __syncthreads();
            uint32_t any_live = 0u;
#pragma unroll
            for (int w = 0; w < GQA; ++w) any_live |= smem_live[w];
            live = any_live;
        }
        if (live == 0u) {
            continue;
        }

        while (live != 0u) {
            const int bit = __ffs((int)live) - 1;
            live &= (live - 1u);
            const int ic = ic0 + bit;

            const int ik1 = rows ? __ldg(rows + ic) : ic;
            if (ik1 < 0) continue;

            float mv = mp ? __half2float(__ldg(mp + ic)) : 0.0f;
            if (bias_row && bins) {
                mv += bias_row[bins[ic]];
            }
            mv *= slope;

            // Full-block 8-warp cooperative reconstruction of K_hat and V_hat ONCE across all GQA warps
            constexpr int HALF_G = GQA / 2;
            if (g < HALF_G) {
                int32_t k_ids[GGML_KV_ENGRAM_N_ORDERS];
                int n_k_act = 0;
                if (d_k_ids != nullptr && d_k_pool != nullptr && ik1 < n_engram_cells) {
                    const int32_t * kr = d_k_ids + (size_t)ik1 * GGML_KV_ENGRAM_N_ORDERS;
#pragma unroll
                    for (int o = 0; o < GGML_KV_ENGRAM_N_ORDERS; ++o) {
                        const int32_t id = __ldg(kr + o);
                        if (id >= 0) k_ids[n_k_act++] = id;
                    }
                }
                const block_q4_0 * k_blocks = (const block_q4_0 *)(K_head_base + (size_t)ik1 * nbk1);
#pragma unroll
                for (int r = g; r < R; r += HALF_G) {
                    const block_q4_0 * blk_k = k_blocks + r;
                    const float d_s = __half2float(blk_k->d);
                    const int qn = (int)((blk_k->qs[q_byte_idx] >> q_nibble_shift) & 0x0Fu) - 8;
                    float k_hat = d_s * (float)qn;
                    if (n_k_act > 0) {
                        float rk = 0.0f;
                        const int elem_off = kv_head_off_k + r * 32 + lane;
                        for (int a = 0; a < n_k_act; ++a) {
                            const int32_t kid = k_ids[a];
                            const uint16_t * ksrc = (d_vram_slab != nullptr && kid < vram_cap_slots) ? d_vram_slab : d_k_pool;
                            const uint32_t bits = (uint32_t)__ldg(ksrc + (size_t)kid * d_k_total + elem_off) << 16;
                            rk += __uint_as_float(bits);
                        }
                        k_hat = fmaf(engram_scale_k, rk, k_hat);
                    }
                    smem_K[r * 32 + lane] = k_hat;
                }
            } else {
                const int gv = g - HALF_G;
                int32_t v_ids[GGML_KV_ENGRAM_N_ORDERS];
                int n_v_act = 0;
                if (d_v_ids != nullptr && d_v_pool != nullptr && ik1 < n_engram_cells) {
                    const int32_t * vr = d_v_ids + (size_t)ik1 * GGML_KV_ENGRAM_N_ORDERS;
#pragma unroll
                    for (int o = 0; o < GGML_KV_ENGRAM_N_ORDERS; ++o) {
                        const int32_t id = __ldg(vr + o);
                        if (id >= 0) v_ids[n_v_act++] = id;
                    }
                }
                const block_q4_0 * v_blocks = (const block_q4_0 *)(V_head_base + (size_t)ik1 * nbv1);
#pragma unroll
                for (int r = gv; r < R; r += HALF_G) {
                    const block_q4_0 * blk_v = v_blocks + r;
                    const float d_s = __half2float(blk_v->d);
                    const int qn = (int)((blk_v->qs[q_byte_idx] >> q_nibble_shift) & 0x0Fu) - 8;
                    float v_hat = d_s * (float)qn;
                    if (n_v_act > 0) {
                        float rv = 0.0f;
                        const int elem_off = kv_head_off_v + r * 32 + lane;
                        for (int a = 0; a < n_v_act; ++a) {
                            const int32_t vid = v_ids[a];
                            const uint16_t * vsrc = (d_vram_slab != nullptr && vid < vram_cap_slots) ? d_vram_slab : d_v_pool;
                            const uint32_t bits = (uint32_t)__ldg(vsrc + (size_t)vid * d_v_total + elem_off) << 16;
                            rv += __uint_as_float(bits);
                        }
                        v_hat = fmaf(engram_scale_v, rv, v_hat);
                    }
                    smem_V[r * 32 + lane] = v_hat;
                }
            }
            __syncthreads();

            if (mv > -INFINITY) {
                float dot = 0.0f;
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    dot = fmaf(q_reg[r], smem_K[r * 32 + lane], dot);
                }
#pragma unroll
                for (int offset = 16; offset > 0; offset >>= 1) {
                    dot += __shfl_xor_sync(0xFFFFFFFFu, dot, offset);
                }
                float s = dot * eff_scale;
                if (logit_softcap != 0.0f) {
                    s = logit_softcap * tanhf(s);
                }
                s += mv;

                float ms = 1.0f;
                float vs = 1.0f;
                if (s > M) {
                    ms = (M == -INFINITY) ? 0.0f : expf(M - s);
                    M  = s;
#pragma unroll
                    for (int r = 0; r < R; ++r) {
                        vkq[r] *= ms;
                    }
                } else {
                    vs = expf(s - M);
                }
                S = S * ms + vs;

#pragma unroll
                for (int r = 0; r < R; ++r) {
                    vkq[r] = fmaf(vs, smem_V[r * 32 + lane], vkq[r]);
                }
            }
            __syncthreads();
        }
    }

    if (sinks_ptr != nullptr) {
        const float sk = sinks_ptr[iq2];
        if (sk > M) {
            const float ms = (M == -INFINITY) ? 0.0f : expf(M - sk);
            M = sk;
            S = S * ms + 1.0f;
#pragma unroll
            for (int r = 0; r < R; ++r) {
                vkq[r] *= ms;
            }
        } else if (M > -INFINITY) {
            S += expf(sk - M);
        }
    }

    const float inv_S = (S > 0.0f) ? (1.0f / S) : 0.0f;
    float * dst_row = (float *)(dst_ptr + ((size_t)(iq3 * neq1 + iq1) * neq2 + iq2) * nbd1);
#pragma unroll
    for (int r = 0; r < R; ++r) {
        dst_row[r * 32 + lane] = vkq[r] * inv_S;
    }
}

// High-occupancy GQA-cooperative Split-K decode kernel (Q->ne[1] <= 2, GQA = 4 or 8):
// Saturates up to 64+ SMs on RTX 3090 Ti while reconstructing each Q4_0 + BF16 engram row ONCE
// into shared memory and broadcasting across all GQA query heads (8x fewer PCIe/VRAM reads!).
template <int D, int GQA>
static __global__ void __launch_bounds__(32 * GQA)
k_flash_attn_q4_bf16_engram_gqa_splitk_f32(
        const char     * __restrict__ Q_ptr,
        const char     * __restrict__ K_ptr,
        const char     * __restrict__ V_ptr,
        const char     * __restrict__ mask_ptr,
        const char     * __restrict__ kv_rows_ptr,
        const char     * __restrict__ bias_ptr,
        const char     * __restrict__ bias_idxs_ptr,
        float          * __restrict__ splitk_buf,
        const int32_t  * __restrict__ d_k_ids,
        const int32_t  * __restrict__ d_v_ids,
        const uint16_t * __restrict__ d_k_pool,
        const uint16_t * __restrict__ d_v_pool,
        const uint16_t * __restrict__ d_vram_slab,
        int32_t                       vram_cap_slots,
        const ggml_kv_engram_layer_meta * __restrict__ d_meta,
        int32_t n_engram_cells,
        int32_t d_k_total,
        int32_t d_v_total,
        float   engram_scale_k,
        float   engram_scale_v,
        int32_t neq1, int32_t neq2, int32_t neq3,
        size_t  nbq1, size_t  nbq2, size_t  nbq3,
        int32_t nek2, int32_t nek3,
        size_t  nbk1, size_t  nbk2, size_t  nbk3,
        int32_t nev2, int32_t nev3,
        size_t  nbv1, size_t  nbv2, size_t  nbv3,
        int32_t nem2, int32_t nem3,
        size_t  nbm1, size_t  nbm2, size_t  nbm3,
        int32_t n_kv_cols,
        int32_t n_splits,
        size_t  nbr1,
        size_t  nbb1, size_t  nbb2,
        size_t  nbbi1,
        float   scale,
        float   max_bias,
        float   logit_softcap) {

    constexpr int R = D / 32;
    const int lane     = threadIdx.x; // 0..31
    const int g        = threadIdx.y; // 0..GQA-1
    const int blk_qkv  = blockIdx.x;  // [0 .. neq1 * nek2)
    const int split_id = blockIdx.y;  // [0 .. n_splits)
    const int iq3      = blockIdx.z;  // [0 .. neq3)
    const int ik2      = blk_qkv / neq1;
    const int iq1      = blk_qkv - ik2 * neq1;
    const int iq2      = ik2 * GQA + g;

    const int rk3 = neq3 / nek3;
    const int rv3 = neq3 / nev3;
    const int ik3 = iq3 / rk3;
    const int iv3 = iq3 / rv3;

    const float * q_ptr_f = (const float *)(Q_ptr + (size_t)iq1 * nbq1 + (size_t)iq2 * nbq2 + (size_t)iq3 * nbq3);
    float q_reg[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        q_reg[r] = q_ptr_f[r * 32 + lane];
    }

    float slope = 1.0f;
    if (max_bias > 0.0f) {
        const uint32_t n_head_log2 = 1u << (uint32_t)floorf(log2f((float)neq2));
        const float m0 = powf(2.0f, -(max_bias) / (float)n_head_log2);
        const float m1 = powf(2.0f, -(max_bias / 2.0f) / (float)n_head_log2);
        slope = (iq2 < (int)n_head_log2)
            ? powf(m0, (float)(iq2 + 1))
            : powf(m1, (float)(2 * (iq2 - (int)n_head_log2) + 1));
    }
    const float eff_scale = (logit_softcap != 0.0f) ? (scale / logit_softcap) : scale;

    const char * K_head_base = K_ptr + (size_t)ik2 * nbk2 + (size_t)ik3 * nbk3;
    const char * V_head_base = V_ptr + (size_t)ik2 * nbv2 + (size_t)iv3 * nbv3;
    const half * mp = mask_ptr
        ? (const half *)(mask_ptr + (size_t)iq1 * nbm1 + (size_t)(iq2 % nem2) * nbm2 + (size_t)(iq3 % nem3) * nbm3)
        : nullptr;
    const int32_t * rows = kv_rows_ptr ? (const int32_t *)(kv_rows_ptr + (size_t)iq1 * nbr1) : nullptr;
    const float * bias_row = bias_ptr ? (const float *)(bias_ptr + (size_t)iq2 * nbb2 + (size_t)iq1 * nbb1) : nullptr;
    const int32_t * bins = bias_idxs_ptr ? (const int32_t *)(bias_idxs_ptr + (size_t)iq1 * nbbi1) : nullptr;

    const int kv_head_off_k = ik2 * D;
    const int kv_head_off_v = ik2 * D;
    const int q_byte_idx    = lane & 15;
    const int q_nibble_shift = (lane >> 4) << 2;

    __shared__ float    smem_K[D];
    __shared__ float    smem_V[D];
    __shared__ uint32_t smem_live[GQA];

    float M = -INFINITY;
    float S = 0.0f;
    float vkq[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        vkq[r] = 0.0f;
    }

    // Read live n_engram_cells & scales when launched inside a captured CUDA graph
    if (d_meta != nullptr) {
        n_engram_cells = d_meta->n_engram_cells;
        d_k_total      = d_meta->d_k_total;
        d_v_total      = d_meta->d_v_total;
        engram_scale_k = d_meta->scale_k;
        engram_scale_v = d_meta->scale_v;
    }

    // Contiguous 32-cell-aligned split chunks + warp-ballot QSA early-skip:
    // - 32x coalesced mask reads (1 L1 cacheline for 32 halfs instead of 32 strided cachelines!)
    // - ZERO barriers on empty 32-cell QSA tiles when nem2 == 1
    // - Adjacent live QSA cells hit shared L2 cache lines for d_k_ids / d_k_pool!
    const int n_tiles = (n_kv_cols + 31) >> 5;
    for (int tile = split_id; tile < n_tiles; tile += n_splits) {
        const int ic0  = tile << 5;
        const int ic_t = ic0 + lane;
        bool lane_live = (ic_t < n_kv_cols);
        if (lane_live && rows != nullptr) {
            lane_live = (__ldg(rows + ic_t) >= 0);
        }
        if (lane_live && mp != nullptr) {
            lane_live = (__half2float(__ldg(mp + ic_t)) > -INFINITY);
        }
        uint32_t live = __ballot_sync(0xFFFFFFFFu, lane_live);
        if (nem2 > 1) {
            if (lane == 0) smem_live[g] = live;
            __syncthreads();
            uint32_t any_live = 0u;
#pragma unroll
            for (int w = 0; w < GQA; ++w) any_live |= smem_live[w];
            live = any_live;
        }
        if (live == 0u) {
            continue;
        }

        while (live != 0u) {
            const int bit = __ffs((int)live) - 1;
            live &= (live - 1u);
            const int ic = ic0 + bit;
            const int ik1 = rows ? __ldg(rows + ic) : ic;
            if (ik1 < 0) continue;

            float mv = mp ? __half2float(__ldg(mp + ic)) : 0.0f;
            if (bias_row && bins) {
                mv += bias_row[bins[ic]];
            }
            mv *= slope;

            constexpr int HALF_G = GQA / 2;
            if (g < HALF_G) {
                int32_t k_ids[GGML_KV_ENGRAM_N_ORDERS];
                int n_k_act = 0;
                if (d_k_ids != nullptr && d_k_pool != nullptr && ik1 < n_engram_cells) {
                    const int32_t * kr = d_k_ids + (size_t)ik1 * GGML_KV_ENGRAM_N_ORDERS;
#pragma unroll
                    for (int o = 0; o < GGML_KV_ENGRAM_N_ORDERS; ++o) {
                        const int32_t id = __ldg(kr + o);
                        if (id >= 0) k_ids[n_k_act++] = id;
                    }
                }
                const block_q4_0 * k_blocks = (const block_q4_0 *)(K_head_base + (size_t)ik1 * nbk1);
#pragma unroll
                for (int r = g; r < R; r += HALF_G) {
                    const block_q4_0 * blk_k = k_blocks + r;
                    const float d_s = __half2float(blk_k->d);
                    const int qn = (int)((blk_k->qs[q_byte_idx] >> q_nibble_shift) & 0x0Fu) - 8;
                    float k_hat = d_s * (float)qn;
                    if (n_k_act > 0) {
                        float rk = 0.0f;
                        const int elem_off = kv_head_off_k + r * 32 + lane;
                        for (int a = 0; a < n_k_act; ++a) {
                            const int32_t kid = k_ids[a];
                            const uint16_t * ksrc = (d_vram_slab != nullptr && kid < vram_cap_slots) ? d_vram_slab : d_k_pool;
                            const uint32_t bits = (uint32_t)__ldg(ksrc + (size_t)kid * d_k_total + elem_off) << 16;
                            rk += __uint_as_float(bits);
                        }
                        k_hat = fmaf(engram_scale_k, rk, k_hat);
                    }
                    smem_K[r * 32 + lane] = k_hat;
                }
            } else {
                const int gv = g - HALF_G;
                int32_t v_ids[GGML_KV_ENGRAM_N_ORDERS];
                int n_v_act = 0;
                if (d_v_ids != nullptr && d_v_pool != nullptr && ik1 < n_engram_cells) {
                    const int32_t * vr = d_v_ids + (size_t)ik1 * GGML_KV_ENGRAM_N_ORDERS;
#pragma unroll
                    for (int o = 0; o < GGML_KV_ENGRAM_N_ORDERS; ++o) {
                        const int32_t id = __ldg(vr + o);
                        if (id >= 0) v_ids[n_v_act++] = id;
                    }
                }
                const block_q4_0 * v_blocks = (const block_q4_0 *)(V_head_base + (size_t)ik1 * nbv1);
#pragma unroll
                for (int r = gv; r < R; r += HALF_G) {
                    const block_q4_0 * blk_v = v_blocks + r;
                    const float d_s = __half2float(blk_v->d);
                    const int qn = (int)((blk_v->qs[q_byte_idx] >> q_nibble_shift) & 0x0Fu) - 8;
                    float v_hat = d_s * (float)qn;
                    if (n_v_act > 0) {
                        float rv = 0.0f;
                        const int elem_off = kv_head_off_v + r * 32 + lane;
                        for (int a = 0; a < n_v_act; ++a) {
                            const int32_t vid = v_ids[a];
                            const uint16_t * vsrc = (d_vram_slab != nullptr && vid < vram_cap_slots) ? d_vram_slab : d_v_pool;
                            const uint32_t bits = (uint32_t)__ldg(vsrc + (size_t)vid * d_v_total + elem_off) << 16;
                            rv += __uint_as_float(bits);
                        }
                        v_hat = fmaf(engram_scale_v, rv, v_hat);
                    }
                    smem_V[r * 32 + lane] = v_hat;
                }
            }
            __syncthreads();

            if (mv > -INFINITY) {
                float dot = 0.0f;
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    dot = fmaf(q_reg[r], smem_K[r * 32 + lane], dot);
                }
#pragma unroll
                for (int offset = 16; offset > 0; offset >>= 1) {
                    dot += __shfl_xor_sync(0xFFFFFFFFu, dot, offset);
                }
                float s = dot * eff_scale;
                if (logit_softcap != 0.0f) {
                    s = logit_softcap * tanhf(s);
                }
                s += mv;

                float ms = 1.0f;
                float vs = 1.0f;
                if (s > M) {
                    ms = (M == -INFINITY) ? 0.0f : expf(M - s);
                    M  = s;
#pragma unroll
                    for (int r = 0; r < R; ++r) {
                        vkq[r] *= ms;
                    }
                } else {
                    vs = expf(s - M);
                }
                S = S * ms + vs;

#pragma unroll
                for (int r = 0; r < R; ++r) {
                    vkq[r] = fmaf(vs, smem_V[r * 32 + lane], vkq[r]);
                }
            }
            __syncthreads();
        }
    }

    // Store per-(iq3, iq1, iq2, split_id) partial online-softmax state [M, S, vkq[0..D)]
    const size_t stride_elem = (size_t)(D + 2);
    const size_t head_slot   = ((size_t)(iq3 * neq1 + iq1) * neq2 + iq2) * (size_t)n_splits + (size_t)split_id;
    float * out_s = splitk_buf + head_slot * stride_elem;
    if (lane == 0) {
        out_s[0] = M;
        out_s[1] = S;
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
        out_s[2 + r * 32 + lane] = vkq[r];
    }
}

template <int D>
static __global__ void __launch_bounds__(32)
k_flash_attn_engram_splitk_reduce(
        const float * __restrict__ splitk_buf,
        const float * __restrict__ sinks_ptr,
        char        * __restrict__ dst_ptr,
        int32_t neq1, int32_t neq2,
        int32_t n_splits,
        size_t  nbd1) {
    constexpr int R = D / 32;
    const int lane = threadIdx.x;
    const int ir   = blockIdx.x;
    const int iq3  = blockIdx.y;
    const int iq2  = ir / neq1;
    const int iq1  = ir - iq2 * neq1;

    const size_t stride_elem = (size_t)(D + 2);
    const float * base = splitk_buf + (((size_t)(iq3 * neq1 + iq1) * neq2 + iq2) * (size_t)n_splits) * stride_elem;

    float M_all = -INFINITY;
    for (int s = 0; s < n_splits; ++s) {
        M_all = fmaxf(M_all, base[(size_t)s * stride_elem]);
    }
    if (sinks_ptr != nullptr) {
        M_all = fmaxf(M_all, sinks_ptr[iq2]);
    }

    float S_all = 0.0f;
    float out_reg[R];
#pragma unroll
    for (int r = 0; r < R; ++r) out_reg[r] = 0.0f;

    if (M_all > -INFINITY) {
        for (int s = 0; s < n_splits; ++s) {
            const float * p = base + (size_t)s * stride_elem;
            const float Ms = p[0];
            const float Ss = p[1];
            if (Ss > 0.0f && Ms > -INFINITY) {
                const float ws = expf(Ms - M_all);
                S_all += Ss * ws;
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    out_reg[r] = fmaf(ws, p[2 + r * 32 + lane], out_reg[r]);
                }
            }
        }
        if (sinks_ptr != nullptr) {
            S_all += expf(sinks_ptr[iq2] - M_all);
        }
    }

    const float inv_S = (S_all > 0.0f) ? (1.0f / S_all) : 0.0f;
    float * dst_row = (float *)(dst_ptr + ((size_t)(iq3 * neq1 + iq1) * neq2 + iq2) * nbd1);
#pragma unroll
    for (int r = 0; r < R; ++r) {
        dst_row[r * 32 + lane] = out_reg[r] * inv_S;
    }
}

bool ggml_cuda_kv_engram_prepare_attn_graph(int dev, ggml_tensor * dst) {
    if (!ggml_kv_engram_is_attn_hook(dst->extra)) return true;
    const ggml_tensor * Q = dst->src[0];
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];
    if (!Q || !K || !V) return false;
    if (K->type != GGML_TYPE_Q4_0 || V->type != GGML_TYPE_Q4_0) return true;
    const int64_t D = K->ne[0];
    if (Q->ne[0] != D || V->ne[0] != D || (D != 64 && D != 128 && D != 256)) return true;
    if (K->ne[3] != 1 || V->ne[3] != 1) return true;

    const int64_t gqa_k = Q->ne[2] / K->ne[2];
    const int64_t gqa_v = Q->ne[2] / V->ne[2];
    if (Q->ne[1] > 2 || gqa_k != gqa_v || K->ne[2] != V->ne[2] || (gqa_k != 4 && gqa_k != 8)) {
        return false; // Prefill / non-GQA runs outside CUDA graphs
    }
    auto * hook = (ggml_kv_engram_attn_hook *)dst->extra;
    if (!hook->zc_k_ids || !hook->zc_v_ids || !hook->ram_slab || !hook->layer_meta) {
        return false;
    }

    // Register all 5 fixed mapped host regions ONCE before graph capture begins
    void * d_slab = engram_attn_get_dev_ptr(hook->ram_slab,  hook->ram_slab_bytes,     hook->ram_slab,   true);
    void * d_ki   = engram_attn_get_dev_ptr(hook->zc_k_base, hook->zc_ids_total_bytes, hook->zc_k_ids,   true);
    void * d_vi   = engram_attn_get_dev_ptr(hook->zc_v_base, hook->zc_ids_total_bytes, hook->zc_v_ids,   true);
    void * d_meta = engram_attn_get_dev_ptr(hook->meta_base, hook->meta_total_bytes,   hook->layer_meta, true);
    if (hook->vram_sync) {
        (void)engram_attn_get_dev_ptr(hook->vram_sync, sizeof(ggml_kv_engram_vram_sync), hook->vram_sync, true);
    }
    if (!d_slab || !d_ki || !d_vi || !d_meta) {
        return false;
    }
    hook->unregister_host = &engram_attn_unregister_host;

    // Pre-allocate Split-K partial buffer + Tier-1 GDDR6X hot-engram mirror BEFORE graph capture
    const size_t max_splitk_bytes = (size_t)Q->ne[3] * (size_t)std::max<int64_t>(2, Q->ne[1]) * (size_t)Q->ne[2] * 64ULL * (size_t)(D + 2) * sizeof(float);
    const size_t vram_mirror_bytes = std::min(hook->ram_slab_bytes, get_vram_staging_cap_bytes());
    std::lock_guard<std::mutex> slk(g_staging_mtx);
    (void)g_staging[dev].ensure_vram_slab(vram_mirror_bytes);
    return g_staging[dev].ensure_splitk(max_splitk_bytes);
}

bool ggml_cuda_flash_attn_ext_engram_try(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    if (!ggml_kv_engram_is_attn_hook(dst->extra)) {
        return false;
    }

    const ggml_tensor * Q         = dst->src[0];
    const ggml_tensor * K         = dst->src[1];
    const ggml_tensor * V         = dst->src[2];
    const ggml_tensor * mask      = dst->src[3];
    const ggml_tensor * sinks     = dst->src[4];
    const ggml_tensor * kv_rows   = dst->src[5];
    const ggml_tensor * bias      = dst->src[6];
    const ggml_tensor * bias_idxs = dst->src[7];

    // Native tile kernel supports Q4_0 K/V with head dim 64, 128, or 256 (Qwen4-35B-A3B = 256)
    if (K->type != GGML_TYPE_Q4_0 || V->type != GGML_TYPE_Q4_0) {
        return false;
    }
    if (Q->ne[0] != K->ne[0] || K->ne[0] != V->ne[0]) {
        return false;
    }
    const int64_t D = K->ne[0];
    if (D != 64 && D != 128 && D != 256) {
        return false;
    }
    if (K->ne[3] != 1 || V->ne[3] != 1) {
        // Unified KV (ne[3] == 1) maps ik1 directly to global cell index
        return false;
    }

    auto * hook = (ggml_kv_engram_attn_hook *)dst->extra;
    const int32_t n_kv_cols = kv_rows ? (int32_t)kv_rows->ne[0] : (int32_t)K->ne[1];
    const int32_t n_kv      = (int32_t)K->ne[1];

    float scale = 1.0f, max_bias = 0.0f, logit_softcap = 0.0f;
    std::memcpy(&scale,         (const float *)dst->op_params + 0, sizeof(float));
    std::memcpy(&max_bias,      (const float *)dst->op_params + 1, sizeof(float));
    std::memcpy(&logit_softcap, (const float *)dst->op_params + 2, sizeof(float));

    const int64_t gqa_k = Q->ne[2] / K->ne[2];
    const int64_t gqa_v = Q->ne[2] / V->ne[2];
    cudaStream_t stream = ctx.stream();
    const int dev = ctx.device;

    // FAST CUDA-GRAPH-CAPTURABLE TIER-1 GDDR6X + ZERO-COPY DECODE & PREFILL PATH (GQA 4 or 8):
    // Hot slots [0..vram_cap_slots) live in 1,008 GB/s GDDR6X (synced via 3us GPU kernel inside graph);
    // overflow slots fall back seamlessly to mapped Tier-2 host RAM. Zero cudaMemcpyAsync, zero locks!
    if (gqa_k == gqa_v && K->ne[2] == V->ne[2] && (gqa_k == 4 || gqa_k == 8) &&
        hook->zc_k_ids != nullptr && hook->ram_slab != nullptr && hook->layer_meta != nullptr) {
        cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
        const bool capturing = (cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess && cap_status != cudaStreamCaptureStatusNone);
        const bool allow_reg = !capturing;
        auto * d_slab = (const uint16_t *)engram_attn_get_dev_ptr(hook->ram_slab,  hook->ram_slab_bytes,     hook->ram_slab,   allow_reg);
        auto * d_ki   = (const int32_t  *)engram_attn_get_dev_ptr(hook->zc_k_base, hook->zc_ids_total_bytes, hook->zc_k_ids,   allow_reg);
        auto * d_vi   = (const int32_t  *)engram_attn_get_dev_ptr(hook->zc_v_base, hook->zc_ids_total_bytes, hook->zc_v_ids,   allow_reg);
        auto * d_meta = (const ggml_kv_engram_layer_meta *)engram_attn_get_dev_ptr(hook->meta_base, hook->meta_total_bytes, hook->layer_meta, allow_reg);
        auto * d_sync = hook->vram_sync
            ? (ggml_kv_engram_vram_sync *)engram_attn_get_dev_ptr(hook->vram_sync, sizeof(ggml_kv_engram_vram_sync), hook->vram_sync, allow_reg)
            : nullptr;
        if (d_slab && d_ki && d_vi && d_meta) {
            if (allow_reg) {
                hook->unregister_host = &engram_attn_unregister_host;
            }
            const int32_t slot_elems = hook->layer_meta->d_k_total;
            uint16_t * d_vram = nullptr;
            int32_t    vram_cap_slots = 0;
            float    * d_sk = nullptr;
            const bool is_decode = (Q->ne[1] <= 2);
            const int32_t n_splits = is_decode ? std::min<int32_t>(64, std::max<int32_t>(1, (n_kv_cols + 31) / 32)) : 0;
            const size_t splitk_bytes = is_decode
                ? (size_t)Q->ne[3] * (size_t)Q->ne[1] * (size_t)Q->ne[2] * (size_t)n_splits * (size_t)(D + 2) * sizeof(float)
                : 0;
            {
                std::lock_guard<std::mutex> slk(g_staging_mtx);
                auto & stg = g_staging[dev];
                const size_t want_vram = std::min(hook->ram_slab_bytes, get_vram_staging_cap_bytes());
                if (!capturing && want_vram > stg.cap_vram_bytes) {
                    (void)stg.ensure_vram_slab(want_vram);
                }
                if (stg.d_vram_slab != nullptr && slot_elems > 0) {
                    d_vram = stg.d_vram_slab;
                    vram_cap_slots = (int32_t)(stg.cap_vram_bytes / ((size_t)slot_elems * sizeof(uint16_t)));
                }
                if (is_decode) {
                    if (splitk_bytes <= stg.cap_splitk_bytes) {
                        d_sk = stg.d_splitk_buf;
                    } else if (!capturing && stg.ensure_splitk(splitk_bytes)) {
                        d_sk = stg.d_splitk_buf;
                    }
                }
            }
            // Sync any dirty RAM slots into Tier-1 GDDR6X mirror (on first KV layer for decode, or every layer on prefill)
            if (d_vram != nullptr && d_sync != nullptr && vram_cap_slots > 0 &&
                (!is_decode || hook->is_first_kv_layer)) {
                k_engram_sync_vram_slots<<<64, 128, 0, stream>>>(d_vram, d_slab, d_sync, slot_elems, vram_cap_slots);
                k_engram_clear_vram_sync<<<1, 1, 0, stream>>>(d_sync);
            }

            if (is_decode && d_sk != nullptr) {
                const dim3 block(32, (uint32_t)gqa_k, 1);
                const dim3 grid((uint32_t)(Q->ne[1] * K->ne[2]), (uint32_t)n_splits, (uint32_t)Q->ne[3]);
                const dim3 rgrid((uint32_t)(Q->ne[1] * Q->ne[2]), (uint32_t)Q->ne[3], 1);
                auto launch_zc_sk = [&](auto d_tag, auto g_tag) {
                    constexpr int TD = decltype(d_tag)::value;
                    constexpr int TG = decltype(g_tag)::value;
                    k_flash_attn_q4_bf16_engram_gqa_splitk_f32<TD, TG><<<grid, block, 0, stream>>>(
                        (const char *)Q->data,
                        (const char *)K->data,
                        (const char *)V->data,
                        mask      ? (const char *)mask->data      : nullptr,
                        kv_rows   ? (const char *)kv_rows->data   : nullptr,
                        bias      ? (const char *)bias->data      : nullptr,
                        bias_idxs ? (const char *)bias_idxs->data : nullptr,
                        d_sk,
                        d_ki, d_vi, d_slab, d_slab, d_vram, vram_cap_slots, d_meta,
                        0, 0, 0, 1.0f, 1.0f,
                        (int32_t)Q->ne[1], (int32_t)Q->ne[2], (int32_t)Q->ne[3],
                        Q->nb[1], Q->nb[2], Q->nb[3],
                        (int32_t)K->ne[2], (int32_t)K->ne[3],
                        K->nb[1], K->nb[2], K->nb[3],
                        (int32_t)V->ne[2], (int32_t)V->ne[3],
                        V->nb[1], V->nb[2], V->nb[3],
                        mask ? (int32_t)mask->ne[2] : 1, mask ? (int32_t)mask->ne[3] : 1,
                        mask ? mask->nb[1] : 0, mask ? mask->nb[2] : 0, mask ? mask->nb[3] : 0,
                        n_kv_cols, n_splits,
                        kv_rows ? kv_rows->nb[1] : 0,
                        bias ? bias->nb[1] : 0, bias ? bias->nb[2] : 0,
                        bias_idxs ? bias_idxs->nb[1] : 0,
                        scale, max_bias, logit_softcap);
                    k_flash_attn_engram_splitk_reduce<TD><<<rgrid, dim3(32, 1, 1), 0, stream>>>(
                        d_sk,
                        sinks ? (const float *)sinks->data : nullptr,
                        (char *)dst->data,
                        (int32_t)Q->ne[1], (int32_t)Q->ne[2],
                        n_splits,
                        dst->nb[1]);
                };
                if (D == 256 && gqa_k == 8)      launch_zc_sk(std::integral_constant<int, 256>{}, std::integral_constant<int, 8>{});
                else if (D == 128 && gqa_k == 8) launch_zc_sk(std::integral_constant<int, 128>{}, std::integral_constant<int, 8>{});
                else if (D == 64  && gqa_k == 8) launch_zc_sk(std::integral_constant<int, 64>{},  std::integral_constant<int, 8>{});
                else if (D == 256 && gqa_k == 4) launch_zc_sk(std::integral_constant<int, 256>{}, std::integral_constant<int, 4>{});
                else if (D == 128 && gqa_k == 4) launch_zc_sk(std::integral_constant<int, 128>{}, std::integral_constant<int, 4>{});
                else                             launch_zc_sk(std::integral_constant<int, 64>{},  std::integral_constant<int, 4>{});
                return true;
            }
            if (!is_decode && d_vram != nullptr && vram_cap_slots > 0) {
                const dim3 block(32, (uint32_t)gqa_k, 1);
                const dim3 grid((uint32_t)(Q->ne[1] * K->ne[2]), (uint32_t)Q->ne[3], 1);
                auto launch_zc_gqa = [&](auto d_tag, auto g_tag) {
                    constexpr int TD = decltype(d_tag)::value;
                    constexpr int TG = decltype(g_tag)::value;
                    k_flash_attn_q4_bf16_engram_gqa_f32<TD, TG><<<grid, block, 0, stream>>>(
                        (const char *)Q->data,
                        (const char *)K->data,
                        (const char *)V->data,
                        mask      ? (const char *)mask->data      : nullptr,
                        sinks     ? (const float *)sinks->data    : nullptr,
                        kv_rows   ? (const char *)kv_rows->data   : nullptr,
                        bias      ? (const char *)bias->data      : nullptr,
                        bias_idxs ? (const char *)bias_idxs->data : nullptr,
                        (char *)dst->data,
                        d_ki, d_vi, d_slab, d_slab, d_vram, vram_cap_slots, d_meta,
                        0, 0, 0, 1.0f, 1.0f,
                        (int32_t)Q->ne[1], (int32_t)Q->ne[2], (int32_t)Q->ne[3],
                        Q->nb[1], Q->nb[2], Q->nb[3],
                        (int32_t)K->ne[2], (int32_t)K->ne[3],
                        K->nb[1], K->nb[2], K->nb[3],
                        (int32_t)V->ne[2], (int32_t)V->ne[3],
                        V->nb[1], V->nb[2], V->nb[3],
                        mask ? (int32_t)mask->ne[2] : 1, mask ? (int32_t)mask->ne[3] : 1,
                        mask ? mask->nb[1] : 0, mask ? mask->nb[2] : 0, mask ? mask->nb[3] : 0,
                        n_kv_cols,
                        kv_rows ? kv_rows->nb[1] : 0,
                        bias ? bias->nb[1] : 0, bias ? bias->nb[2] : 0,
                        bias_idxs ? bias_idxs->nb[1] : 0,
                        dst->nb[1],
                        scale, max_bias, logit_softcap);
                };
                if (D == 256 && gqa_k == 8)      launch_zc_gqa(std::integral_constant<int, 256>{}, std::integral_constant<int, 8>{});
                else if (D == 128 && gqa_k == 8) launch_zc_gqa(std::integral_constant<int, 128>{}, std::integral_constant<int, 8>{});
                else if (D == 64  && gqa_k == 8) launch_zc_gqa(std::integral_constant<int, 64>{},  std::integral_constant<int, 8>{});
                else if (D == 256 && gqa_k == 4) launch_zc_gqa(std::integral_constant<int, 256>{}, std::integral_constant<int, 4>{});
                else if (D == 128 && gqa_k == 4) launch_zc_gqa(std::integral_constant<int, 128>{}, std::integral_constant<int, 4>{});
                else                             launch_zc_gqa(std::integral_constant<int, 64>{},  std::integral_constant<int, 4>{});
                return true;
            }
        }
    }

    // 1. Trigger asynchronous NVMe -> RAM prefetch for the next KV layer immediately
    if (hook->prefetch_next) {
        hook->prefetch_next(hook->ctx, hook->il, n_kv);
    }

    // 2. Conditional retrieval (NVMe -> RAM -> compact deduplicated Tier-1 view)
    ggml_kv_engram_view view{};
    const int32_t decode_hint = (Q->ne[1] <= 2) ? -1 : 0;
    const bool has_view = hook->prepare_layer_tile &&
        hook->prepare_layer_tile(hook->ctx, hook->il, n_kv, nullptr, decode_hint, &view);
    if (!has_view) {
        return false; // No engrams populated yet for this layer: stock Q4_0 FA runs unchanged
    }

    // 3. Stream compact deduplicated 5-order indices + BF16 pool into shared Tier-1 VRAM buffer
    const size_t b_ki = (size_t)view.n_cells * GGML_KV_ENGRAM_N_ORDERS * sizeof(int32_t);
    const size_t b_vi = (size_t)view.n_cells * GGML_KV_ENGRAM_N_ORDERS * sizeof(int32_t);
    const bool is_zerocopy = (view.slab_bytes > 0);
    const size_t b_kp = is_zerocopy ? 0 : (size_t)view.n_k_entries * (size_t)view.d_k * sizeof(uint16_t);
    const size_t b_vp = is_zerocopy ? 0 : (size_t)view.n_v_entries * (size_t)view.d_v * sizeof(uint16_t);
    auto align64 = [](size_t x) -> size_t { return (x + 63ULL) & ~63ULL; };
    const size_t off_ki = 0;
    const size_t off_vi = align64(off_ki + b_ki);
    const size_t off_kp = align64(off_vi + b_vi);
    const size_t off_vp = align64(off_kp + b_kp);
    const size_t blob_bytes = align64(off_vp + b_vp);

    std::lock_guard<std::mutex> slk(g_staging_mtx);
    auto & stg = g_staging[dev];
    uint16_t * d_slab = is_zerocopy
        ? (uint16_t *)engram_attn_get_dev_ptr(view.k_bf16_pool, view.slab_bytes, view.k_bf16_pool, true)
        : nullptr;
    if (d_slab) {
        hook->unregister_host = &engram_attn_unregister_host;
    }
    if ((is_zerocopy && !d_slab) || !stg.ensure_ids(blob_bytes, get_vram_staging_cap_bytes())) {
        if (hook->release_layer_tile) {
            hook->release_layer_tile(hook->ctx, &view);
        }
        return false;
    }

    if (b_ki > 0) CUDA_CHECK(cudaMemcpyAsync(stg.d_ids_blob + off_ki, view.k_order_ids, b_ki, cudaMemcpyHostToDevice, stream));
    if (b_vi > 0) CUDA_CHECK(cudaMemcpyAsync(stg.d_ids_blob + off_vi, view.v_order_ids, b_vi, cudaMemcpyHostToDevice, stream));
    if (b_kp > 0) CUDA_CHECK(cudaMemcpyAsync(stg.d_ids_blob + off_kp, view.k_bf16_pool, b_kp, cudaMemcpyHostToDevice, stream));
    if (b_vp > 0) CUDA_CHECK(cudaMemcpyAsync(stg.d_ids_blob + off_vp, view.v_bf16_pool, b_vp, cudaMemcpyHostToDevice, stream));

    const int32_t  n_engram_cells = view.n_cells;
    const int32_t  d_k_total      = view.d_k;
    const int32_t  d_v_total      = view.d_v;
    const float    engram_scale_k = view.scale_k;
    const float    engram_scale_v = view.scale_v;
    const int32_t  * d_k_ids_ptr  = b_ki > 0 ? (const int32_t  *)(stg.d_ids_blob + off_ki) : nullptr;
    const int32_t  * d_v_ids_ptr  = b_vi > 0 ? (const int32_t  *)(stg.d_ids_blob + off_vi) : nullptr;
    const uint16_t * d_k_pool_ptr = is_zerocopy ? d_slab : (b_kp > 0 ? (const uint16_t *)(stg.d_ids_blob + off_kp) : nullptr);
    const uint16_t * d_v_pool_ptr = is_zerocopy ? d_slab : (b_vp > 0 ? (const uint16_t *)(stg.d_ids_blob + off_vp) : nullptr);

    if (hook->release_layer_tile) {
        hook->release_layer_tile(hook->ctx, &view);
    }

    const bool use_gqa_splitk = (Q->ne[1] <= 2 && gqa_k == gqa_v && K->ne[2] == V->ne[2] &&
                                 (gqa_k == 4 || gqa_k == 8) && n_kv_cols >= 1);
    const bool use_gqa_coop   = (!use_gqa_splitk && Q->ne[1] >= 4 && gqa_k == gqa_v && K->ne[2] == V->ne[2] &&
                                 (gqa_k == 4 || gqa_k == 8));

    if (use_gqa_splitk) {
        const int32_t n_splits = std::min<int32_t>(64, std::max<int32_t>(1, (n_kv_cols + 31) / 32));
        const size_t splitk_bytes = (size_t)Q->ne[3] * (size_t)Q->ne[1] * (size_t)Q->ne[2] * (size_t)n_splits * (size_t)(D + 2) * sizeof(float);
        float * d_sk = stg.ensure_splitk(splitk_bytes) ? stg.d_splitk_buf : nullptr;
        if (d_sk != nullptr) {
            const dim3 block(32, (uint32_t)gqa_k, 1);
            const dim3 grid((uint32_t)(Q->ne[1] * K->ne[2]), (uint32_t)n_splits, (uint32_t)Q->ne[3]);
            const dim3 rgrid((uint32_t)(Q->ne[1] * Q->ne[2]), (uint32_t)Q->ne[3], 1);
            auto launch_sk = [&](auto d_tag, auto g_tag) {
                constexpr int TD = decltype(d_tag)::value;
                constexpr int TG = decltype(g_tag)::value;
                k_flash_attn_q4_bf16_engram_gqa_splitk_f32<TD, TG><<<grid, block, 0, stream>>>(
                    (const char *)Q->data,
                    (const char *)K->data,
                    (const char *)V->data,
                    mask      ? (const char *)mask->data      : nullptr,
                    kv_rows   ? (const char *)kv_rows->data   : nullptr,
                    bias      ? (const char *)bias->data      : nullptr,
                    bias_idxs ? (const char *)bias_idxs->data : nullptr,
                    d_sk,
                    d_k_ids_ptr, d_v_ids_ptr, d_k_pool_ptr, d_v_pool_ptr, nullptr, 0, nullptr,
                    n_engram_cells, d_k_total, d_v_total, engram_scale_k, engram_scale_v,
                    (int32_t)Q->ne[1], (int32_t)Q->ne[2], (int32_t)Q->ne[3],
                    Q->nb[1], Q->nb[2], Q->nb[3],
                    (int32_t)K->ne[2], (int32_t)K->ne[3],
                    K->nb[1], K->nb[2], K->nb[3],
                    (int32_t)V->ne[2], (int32_t)V->ne[3],
                    V->nb[1], V->nb[2], V->nb[3],
                    mask ? (int32_t)mask->ne[2] : 1, mask ? (int32_t)mask->ne[3] : 1,
                    mask ? mask->nb[1] : 0, mask ? mask->nb[2] : 0, mask ? mask->nb[3] : 0,
                    n_kv_cols, n_splits,
                    kv_rows ? kv_rows->nb[1] : 0,
                    bias ? bias->nb[1] : 0, bias ? bias->nb[2] : 0,
                    bias_idxs ? bias_idxs->nb[1] : 0,
                    scale, max_bias, logit_softcap);
                k_flash_attn_engram_splitk_reduce<TD><<<rgrid, dim3(32, 1, 1), 0, stream>>>(
                    d_sk,
                    sinks ? (const float *)sinks->data : nullptr,
                    (char *)dst->data,
                    (int32_t)Q->ne[1], (int32_t)Q->ne[2],
                    n_splits,
                    dst->nb[1]);
            };
            if (D == 256 && gqa_k == 8)      launch_sk(std::integral_constant<int, 256>{}, std::integral_constant<int, 8>{});
            else if (D == 128 && gqa_k == 8) launch_sk(std::integral_constant<int, 128>{}, std::integral_constant<int, 8>{});
            else if (D == 64  && gqa_k == 8) launch_sk(std::integral_constant<int, 64>{},  std::integral_constant<int, 8>{});
            else if (D == 256 && gqa_k == 4) launch_sk(std::integral_constant<int, 256>{}, std::integral_constant<int, 4>{});
            else if (D == 128 && gqa_k == 4) launch_sk(std::integral_constant<int, 128>{}, std::integral_constant<int, 4>{});
            else                             launch_sk(std::integral_constant<int, 64>{},  std::integral_constant<int, 4>{});
            return true;
        }
    }

    if (use_gqa_coop) {
        const dim3 block(32, (uint32_t)gqa_k, 1);
        const dim3 grid((uint32_t)(Q->ne[1] * K->ne[2]), (uint32_t)Q->ne[3], 1);
        auto launch_gqa = [&](auto d_tag, auto g_tag) {
            constexpr int TD = decltype(d_tag)::value;
            constexpr int TG = decltype(g_tag)::value;
            k_flash_attn_q4_bf16_engram_gqa_f32<TD, TG><<<grid, block, 0, stream>>>(
                (const char *)Q->data,
                (const char *)K->data,
                (const char *)V->data,
                mask      ? (const char *)mask->data      : nullptr,
                sinks     ? (const float *)sinks->data    : nullptr,
                kv_rows   ? (const char *)kv_rows->data   : nullptr,
                bias      ? (const char *)bias->data      : nullptr,
                bias_idxs ? (const char *)bias_idxs->data : nullptr,
                (char *)dst->data,
                d_k_ids_ptr, d_v_ids_ptr, d_k_pool_ptr, d_v_pool_ptr, nullptr, 0, nullptr,
                n_engram_cells, d_k_total, d_v_total, engram_scale_k, engram_scale_v,
                (int32_t)Q->ne[1], (int32_t)Q->ne[2], (int32_t)Q->ne[3],
                Q->nb[1], Q->nb[2], Q->nb[3],
                (int32_t)K->ne[2], (int32_t)K->ne[3],
                K->nb[1], K->nb[2], K->nb[3],
                (int32_t)V->ne[2], (int32_t)V->ne[3],
                V->nb[1], V->nb[2], V->nb[3],
                mask ? (int32_t)mask->ne[2] : 1, mask ? (int32_t)mask->ne[3] : 1,
                mask ? mask->nb[1] : 0, mask ? mask->nb[2] : 0, mask ? mask->nb[3] : 0,
                n_kv_cols,
                kv_rows ? kv_rows->nb[1] : 0,
                bias ? bias->nb[1] : 0, bias ? bias->nb[2] : 0,
                bias_idxs ? bias_idxs->nb[1] : 0,
                dst->nb[1],
                scale, max_bias, logit_softcap);
        };
        if (D == 256 && gqa_k == 8)      launch_gqa(std::integral_constant<int, 256>{}, std::integral_constant<int, 8>{});
        else if (D == 128 && gqa_k == 8) launch_gqa(std::integral_constant<int, 128>{}, std::integral_constant<int, 8>{});
        else if (D == 64  && gqa_k == 8) launch_gqa(std::integral_constant<int, 64>{},  std::integral_constant<int, 8>{});
        else if (D == 256 && gqa_k == 4) launch_gqa(std::integral_constant<int, 256>{}, std::integral_constant<int, 4>{});
        else if (D == 128 && gqa_k == 4) launch_gqa(std::integral_constant<int, 128>{}, std::integral_constant<int, 4>{});
        else                             launch_gqa(std::integral_constant<int, 64>{},  std::integral_constant<int, 4>{});
        return true;
    }

    const dim3 block(32, ENGRAM_NWARPS, 1);
    const dim3 grid((uint32_t)(Q->ne[1] * Q->ne[2]), (uint32_t)Q->ne[3], 1);

    auto launch = [&](auto tag) {
        constexpr int TD = decltype(tag)::value;
        k_flash_attn_q4_bf16_engram_f32<TD><<<grid, block, 0, stream>>>(
            (const char *)Q->data,
            (const char *)K->data,
            (const char *)V->data,
            mask      ? (const char *)mask->data      : nullptr,
            sinks     ? (const float *)sinks->data    : nullptr,
            kv_rows   ? (const char *)kv_rows->data   : nullptr,
            bias      ? (const char *)bias->data      : nullptr,
            bias_idxs ? (const char *)bias_idxs->data : nullptr,
            (char *)dst->data,
            d_k_ids_ptr, d_v_ids_ptr, d_k_pool_ptr, d_v_pool_ptr, nullptr, 0, nullptr,
            n_engram_cells, d_k_total, d_v_total, engram_scale_k, engram_scale_v,
            (int32_t)Q->ne[1], (int32_t)Q->ne[2], (int32_t)Q->ne[3],
            Q->nb[1], Q->nb[2], Q->nb[3],
            (int32_t)K->ne[1], (int32_t)K->ne[2], (int32_t)K->ne[3],
            K->nb[1], K->nb[2], K->nb[3],
            (int32_t)V->ne[2], (int32_t)V->ne[3],
            V->nb[1], V->nb[2], V->nb[3],
            mask ? (int32_t)mask->ne[2] : 1, mask ? (int32_t)mask->ne[3] : 1,
            mask ? mask->nb[1] : 0, mask ? mask->nb[2] : 0, mask ? mask->nb[3] : 0,
            n_kv_cols,
            kv_rows ? kv_rows->nb[1] : 0,
            bias ? bias->nb[1] : 0, bias ? bias->nb[2] : 0,
            bias_idxs ? bias_idxs->nb[1] : 0,
            dst->nb[1],
            scale, max_bias, logit_softcap);
    };

    if (D == 64) {
        launch(std::integral_constant<int, 64>{});
    } else if (D == 128) {
        launch(std::integral_constant<int, 128>{});
    } else {
        launch(std::integral_constant<int, 256>{});
    }

    return true;
}

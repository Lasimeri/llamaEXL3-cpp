#include "set-rows.cuh"
#include "ggml-kv-engram.h"
#include <mutex>
#include <unordered_map>
#include <vector>
#include "cpy-utils.cuh"

typedef void (*set_rows_kernel_t)(const char * src, char * dst);

// Generic quantized set_rows kernel template
template <typename src_t, typename idx_t, typename block_type, int qk, void (*quantize_func)(const float *, block_type *)>
static __global__ void k_set_rows_quant(const src_t * __restrict__ src0,
                                        const idx_t * __restrict__ src1,
                                        block_type * __restrict__ dst,
                                        const int64_t ne_total,
                                        const int64_t ne10,
                                        const int64_t ne11,
                                        const int64_t ne12,
                                        const int64_t ne13,
                                        const int64_t s01,
                                        const int64_t s02,
                                        const int64_t s03,
                                        const int64_t s10,
                                        const int64_t s11,
                                        const int64_t s12,
                                        const int64_t s1,
                                        const int64_t s2,
                                        const int64_t s3,
                                        const uint3   ne00,
                                        const uint3   ne01,
                                        const uint3   ne02,
                                        const uint3   ne11_fd,
                                        const uint3   ne12_fd) {
    const int64_t i = int64_t(blockDim.x) * blockIdx.x + threadIdx.x;

    if (i >= ne_total) {
        return;
    }

    const int64_t i_base = i * qk;
    uint32_t      tmp    = (uint32_t) i_base;
    uint2         div_mod;

    div_mod           = fast_div_modulo(tmp, ne00);
    const int64_t i00 = div_mod.y;
    tmp               = div_mod.x;

    div_mod           = fast_div_modulo(tmp, ne01);
    const int64_t i01 = div_mod.y;
    tmp               = div_mod.x;

    div_mod           = fast_div_modulo(tmp, ne02);
    const int64_t i02 = div_mod.y;
    const int64_t i03 = div_mod.x;

    const int64_t i12 = fastmodulo((uint32_t) i03, ne12_fd);
    const int64_t i11 = fastmodulo((uint32_t) i02, ne11_fd);
    const int64_t i10 = i01;

    ggml_cuda_pdl_sync();
    const int64_t dst_row = *(src1 + i10*s10 + i11*s11 + i12*s12);

    const src_t * src0_row = src0 + i01*s01 + i02*s02 + i03*s03;
    block_type * dst_row_ptr = dst + (dst_row*s1 + i02*s2 + i03*s3) / sizeof(block_type);

    const src_t * src_block = src0_row + i00;
    block_type * dst_block = dst_row_ptr + i00 / qk;

    if constexpr (std::is_same_v<src_t, float>) {
        quantize_func(src_block, dst_block);
    } else {
        // the quantize functions take F32 input: widen the block first
        float src_block_f32[qk];
#pragma unroll
        for (int j = 0; j < qk; ++j) {
            src_block_f32[j] = ggml_cuda_cast<float>(src_block[j]);
        }
        quantize_func(src_block_f32, dst_block);
    }

    GGML_UNUSED(ne10);
    GGML_UNUSED(ne11);
    GGML_UNUSED(ne12);
    GGML_UNUSED(ne13);
}

// Template dispatch function for quantized set_rows
template<typename src_t, typename idx_t, typename block_type, int qk, void (*quantize_func)(const float*, block_type*)>
static void set_rows_cuda_quant(
        const src_t * src0_d, const idx_t * src1_d, block_type * dst_d,
        const int64_t ne00, const int64_t ne01, const int64_t ne02, const int64_t ne03,
        const int64_t ne10, const int64_t ne11, const int64_t ne12, const int64_t ne13,
        const size_t nb01, const size_t nb02, const size_t nb03,
        const size_t nb10, const size_t nb11, const size_t nb12,
        const size_t nb1, const size_t nb2, const size_t nb3,
        cudaStream_t stream) {

    GGML_ASSERT(ne00 % qk == 0);
    const int64_t ne_total = (ne00 * ne01 * ne02 * ne03) / qk;
    const int num_blocks = (ne_total + CUDA_SET_ROWS_BLOCK_SIZE - 1) / CUDA_SET_ROWS_BLOCK_SIZE;
    const dim3 block_size(CUDA_SET_ROWS_BLOCK_SIZE);
    const dim3 grid_size(num_blocks);

    const int64_t s01 = nb01/sizeof(src_t);
    const int64_t s02 = nb02/sizeof(src_t);
    const int64_t s03 = nb03/sizeof(src_t);
    const int64_t s10 = nb10/sizeof(idx_t);
    const int64_t s11 = nb11/sizeof(idx_t);
    const int64_t s12 = nb12/sizeof(idx_t);
    const int64_t s1  = nb1;
    const int64_t s2  = nb2;
    const int64_t s3  = nb3;

    if (ne_total > 0 && ne00 > 0 && ne01 > 0 && ne02 > 0 && ne11 > 0 && ne12 > 0) {
        const uint3 ne00_fd = init_fastdiv_values((uint32_t) ne00);
        const uint3 ne01_fd = init_fastdiv_values((uint32_t) ne01);
        const uint3 ne02_fd = init_fastdiv_values((uint32_t) ne02);
        const uint3 ne11_fd = init_fastdiv_values((uint32_t) ne11);
        const uint3 ne12_fd = init_fastdiv_values((uint32_t) ne12);

        k_set_rows_quant<src_t, idx_t, block_type, qk, quantize_func><<<grid_size, block_size, 0, stream>>>(
            src0_d, src1_d, dst_d, ne_total, ne10, ne11, ne12, ne13, s01, s02, s03, s10, s11, s12, s1, s2, s3, ne00_fd,
            ne01_fd, ne02_fd, ne11_fd, ne12_fd);
    }
}

template <typename src_t, typename idx_t, typename dst_t>
static __global__ void k_set_rows(const src_t * src0_ptr,
                                  const idx_t * src1_ptr,
                                  dst_t * dst_ptr,
                                  const int64_t ne_total,
                                  const int64_t ne10,
                                  const int64_t ne11,
                                  const int64_t ne12,
                                  const int64_t ne13,
                                  const int64_t s01,
                                  const int64_t s02,
                                  const int64_t s03,
                                  const int64_t s10,
                                  const int64_t s11,
                                  const int64_t s12,
                                  const int64_t s1,
                                  const int64_t s2,
                                  const int64_t s3,
                                  const uint3   ne00,
                                  const uint3   ne01,
                                  const uint3   ne02,
                                  const uint3   ne11_fd,
                                  const uint3   ne12_fd) {
    const src_t * GGML_CUDA_RESTRICT src0 = src0_ptr;
    const idx_t * GGML_CUDA_RESTRICT src1 = src1_ptr;
    dst_t       * GGML_CUDA_RESTRICT dst  = dst_ptr;
    const int64_t i = int64_t(blockDim.x) * blockIdx.x + threadIdx.x;

    if (i >= ne_total) {
        return;
    }

    uint32_t tmp = (uint32_t) i;
    uint2    div_mod;

    div_mod           = fast_div_modulo(tmp, ne00);
    const int64_t i00 = div_mod.y;
    tmp               = div_mod.x;

    div_mod           = fast_div_modulo(tmp, ne01);
    const int64_t i01 = div_mod.y;
    tmp               = div_mod.x;

    div_mod           = fast_div_modulo(tmp, ne02);
    const int64_t i02 = div_mod.y;
    const int64_t i03 = div_mod.x;

    const int64_t i12 = fastmodulo((uint32_t) i03, ne12_fd);
    const int64_t i11 = fastmodulo((uint32_t) i02, ne11_fd);
    const int64_t i10 = i01;

    ggml_cuda_pdl_sync();
    const int64_t dst_row = *(src1 + i10*s10 + i11*s11 + i12*s12);
    ggml_cuda_pdl_lc();

    const src_t * src0_row = src0 + i01*s01 + i02*s02 + i03*s03;
    dst_t * dst_row_ptr    = dst + dst_row*s1 + i02*s2 + i03*s3;

    dst_row_ptr[i00] = ggml_cuda_cast<dst_t>(src0_row[i00]);

    GGML_UNUSED(ne10);
    GGML_UNUSED(ne11);
    GGML_UNUSED(ne12);
    GGML_UNUSED(ne13);
}

template<typename src_t, typename idx_t, typename dst_t>
static void set_rows_cuda(
        const src_t * src0_d, const idx_t * src1_d, dst_t * dst_d,
        const int64_t ne00, const int64_t ne01, const int64_t ne02, const int64_t ne03,
        const int64_t ne10, const int64_t ne11, const int64_t ne12, const int64_t ne13,
        const size_t nb01, const size_t nb02, const size_t nb03,
        const size_t nb10, const size_t nb11, const size_t nb12,
        const size_t nb1, const size_t nb2, const size_t nb3,
        cudaStream_t stream) {

    const int64_t ne_total = ne00 * ne01 * ne02 * ne03;
    const int num_blocks = (ne_total + CUDA_SET_ROWS_BLOCK_SIZE - 1) / CUDA_SET_ROWS_BLOCK_SIZE;
    const dim3 block_size(CUDA_SET_ROWS_BLOCK_SIZE);
    const dim3 grid_size(num_blocks);


    const int64_t s01 = nb01/sizeof(src_t);
    const int64_t s02 = nb02/sizeof(src_t);
    const int64_t s03 = nb03/sizeof(src_t);
    const int64_t s10 = nb10/sizeof(idx_t);
    const int64_t s11 = nb11/sizeof(idx_t);
    const int64_t s12 = nb12/sizeof(idx_t);
    const int64_t s1  = nb1/sizeof(dst_t);
    const int64_t s2  = nb2/sizeof(dst_t);
    const int64_t s3  = nb3/sizeof(dst_t);

    if (ne_total > 0 && ne00 > 0 && ne01 > 0 && ne02 > 0 && ne11 > 0 && ne12 > 0) {
        const uint3 ne00_fd = init_fastdiv_values((uint32_t) ne00);
        const uint3 ne01_fd = init_fastdiv_values((uint32_t) ne01);
        const uint3 ne02_fd = init_fastdiv_values((uint32_t) ne02);
        const uint3 ne11_fd = init_fastdiv_values((uint32_t) ne11);
        const uint3 ne12_fd = init_fastdiv_values((uint32_t) ne12);

        const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_size, block_size, 0, stream);
        ggml_cuda_kernel_launch(k_set_rows<src_t, idx_t, dst_t>, launch_params,
            src0_d, src1_d, dst_d, ne_total, ne10, ne11, ne12, ne13, s01,
            s02, s03, s10, s11, s12, s1, s2, s3, ne00_fd, ne01_fd, ne02_fd,
            ne11_fd, ne12_fd);
    }
}

template<typename src_t, typename idx_t>
static void set_rows_cuda(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    const src_t * src0_d = (const src_t *)src0->data;
    const idx_t * src1_d = (const idx_t *)src1->data;

    GGML_TENSOR_BINARY_OP_LOCALS

    cudaStream_t stream = ctx.stream();


    if (dst->type == GGML_TYPE_F32) {
        set_rows_cuda(
            src0_d, src1_d, (float*)dst->data,
            ne00, ne01, ne02, ne03,
            ne10, ne11, ne12, ne13,
            nb01, nb02, nb03,
            nb10, nb11, nb12,
            nb1, nb2, nb3,
            stream
        );
    } else if (dst->type == GGML_TYPE_F16) {
        set_rows_cuda(
            src0_d, src1_d, (half*)dst->data,
            ne00, ne01, ne02, ne03,
            ne10, ne11, ne12, ne13,
            nb01, nb02, nb03,
            nb10, nb11, nb12,
            nb1, nb2, nb3,
            stream
        );
    } else if (dst->type == GGML_TYPE_BF16) {
        set_rows_cuda(
            src0_d, src1_d, (nv_bfloat16*)dst->data,
            ne00, ne01, ne02, ne03,
            ne10, ne11, ne12, ne13,
            nb01, nb02, nb03,
            nb10, nb11, nb12,
            nb1, nb2, nb3,
            stream
        );
    } else if (dst->type == GGML_TYPE_F8_E4M3) {
        set_rows_cuda(
            src0_d, src1_d, (ggml_fp8_e4m3_t *) dst->data,
            ne00, ne01, ne02, ne03,
            ne10, ne11, ne12, ne13,
            nb01, nb02, nb03,
            nb10, nb11, nb12,
            nb1, nb2, nb3,
            stream
        );
    } else if (dst->type == GGML_TYPE_Q4_0) {
        set_rows_cuda_quant<src_t, idx_t, block_q4_0, QK4_0, quantize_f32_q4_0_block>(
            src0_d, src1_d, (block_q4_0*)dst->data,
            ne00, ne01, ne02, ne03,
            ne10, ne11, ne12, ne13,
            nb01, nb02, nb03,
            nb10, nb11, nb12,
            nb1, nb2, nb3,
            stream
        );
    } else if (dst->type == GGML_TYPE_Q4_1) {
        set_rows_cuda_quant<src_t, idx_t, block_q4_1, QK4_1, quantize_f32_q4_1_block>(
            src0_d, src1_d, (block_q4_1*)dst->data,
            ne00, ne01, ne02, ne03,
            ne10, ne11, ne12, ne13,
            nb01, nb02, nb03,
            nb10, nb11, nb12,
            nb1, nb2, nb3,
            stream
        );
    } else if (dst->type == GGML_TYPE_Q5_0) {
        set_rows_cuda_quant<src_t, idx_t, block_q5_0, QK5_0, quantize_f32_q5_0_block>(
            src0_d, src1_d, (block_q5_0*)dst->data,
            ne00, ne01, ne02, ne03,
            ne10, ne11, ne12, ne13,
            nb01, nb02, nb03,
            nb10, nb11, nb12,
            nb1, nb2, nb3,
            stream
        );
    } else if (dst->type == GGML_TYPE_Q5_1) {
        set_rows_cuda_quant<src_t, idx_t, block_q5_1, QK5_1, quantize_f32_q5_1_block>(
            src0_d, src1_d, (block_q5_1*)dst->data,
            ne00, ne01, ne02, ne03,
            ne10, ne11, ne12, ne13,
            nb01, nb02, nb03,
            nb10, nb11, nb12,
            nb1, nb2, nb3,
            stream
        );
    } else if (dst->type == GGML_TYPE_Q8_0) {
        set_rows_cuda_quant<src_t, idx_t, block_q8_0, QK8_0, quantize_f32_q8_0_block>(
            src0_d, src1_d, (block_q8_0*)dst->data,
            ne00, ne01, ne02, ne03,
            ne10, ne11, ne12, ne13,
            nb01, nb02, nb03,
            nb10, nb11, nb12,
            nb1, nb2, nb3,
            stream
        );
    } else if (dst->type == GGML_TYPE_IQ4_NL) {
        set_rows_cuda_quant<src_t, idx_t, block_iq4_nl, QK4_NL, quantize_f32_iq4_nl_block>(
            src0_d, src1_d, (block_iq4_nl*)dst->data,
            ne00, ne01, ne02, ne03,
            ne10, ne11, ne12, ne13,
            nb01, nb02, nb03,
            nb10, nb11, nb12,
            nb1, nb2, nb3,
            stream
        );
    } else {
        GGML_ABORT("unsupported type %s", ggml_type_name(dst->type));
    }
}

template<>
void set_rows_cuda<half, int32_t>(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    const half    * src0_d = (const half *)src0->data;
    const int32_t * src1_d = (const int32_t *)src1->data;

    GGML_TENSOR_BINARY_OP_LOCALS

    cudaStream_t stream = ctx.stream();


    if (dst->type == GGML_TYPE_F16) {
        set_rows_cuda(
            src0_d, src1_d, (half*)dst->data,
            ne00, ne01, ne02, ne03,
            ne10, ne11, ne12, ne13,
            nb01, nb02, nb03,
            nb10, nb11, nb12,
            nb1, nb2, nb3,
            stream
        );
    } else {
        GGML_ABORT("unsupported type %s", ggml_type_name(dst->type));
    }
}

template<>
void set_rows_cuda<half, int64_t>(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    const half    * src0_d = (const half *)src0->data;
    const int64_t * src1_d = (const int64_t *)src1->data;

    GGML_TENSOR_BINARY_OP_LOCALS

    cudaStream_t stream = ctx.stream();


    if (dst->type == GGML_TYPE_F16) {
        set_rows_cuda(
            src0_d, src1_d, (half*)dst->data,
            ne00, ne01, ne02, ne03,
            ne10, ne11, ne12, ne13,
            nb01, nb02, nb03,
            nb10, nb11, nb12,
            nb1, nb2, nb3,
            stream
        );
    } else {
        GGML_ABORT("unsupported type %s", ggml_type_name(dst->type));
    }
}

namespace {

struct engram_write_host_reg {
    void * dev_base = nullptr;
    size_t bytes    = 0;
};

static std::mutex g_engram_write_mtx;
static std::unordered_map<const void *, engram_write_host_reg> g_engram_write_regs;

static void engram_write_unregister_host(const void * host_base) {
    if (!host_base) return;
    std::lock_guard<std::mutex> lk(g_engram_write_mtx);
    auto it = g_engram_write_regs.find(host_base);
    if (it != g_engram_write_regs.end()) {
        cudaHostUnregister(const_cast<void *>(host_base));
        cudaGetLastError();
        g_engram_write_regs.erase(it);
    }
}

static ggml_kv_engram_decode_write_slot * engram_write_get_dev_slot(ggml_kv_engram_write_hook * hook, bool allow_register) {
    if (!hook || !hook->decode_slot || !hook->decode_slots_base || hook->decode_slots_bytes == 0) {
        return nullptr;
    }
    std::lock_guard<std::mutex> lk(g_engram_write_mtx);
    auto it = g_engram_write_regs.find(hook->decode_slots_base);
    void * dev_base = nullptr;
    if (it != g_engram_write_regs.end()) {
        dev_base = it->second.dev_base;
    } else {
        if (!allow_register) return nullptr;
        cudaError_t err = cudaHostRegister(hook->decode_slots_base, hook->decode_slots_bytes, cudaHostRegisterMapped);
        if (err == cudaErrorHostMemoryAlreadyRegistered) {
            cudaGetLastError();
        } else if (err != cudaSuccess) {
            cudaGetLastError();
            return nullptr;
        }
        if (cudaHostGetDevicePointer(&dev_base, hook->decode_slots_base, 0) != cudaSuccess || !dev_base) {
            cudaGetLastError();
            return nullptr;
        }
        g_engram_write_regs.emplace(hook->decode_slots_base, engram_write_host_reg{ dev_base, hook->decode_slots_bytes });
        hook->unregister_host = &engram_write_unregister_host;
    }
    const ptrdiff_t byte_off = (const char *)hook->decode_slot - (const char *)hook->decode_slots_base;
    return (ggml_kv_engram_decode_write_slot *)((char *)dev_base + byte_off);
}

// 1-block zero-sync decode write-back kernel (100% CUDA-graph-capturable, 0 host stalls!)
static __global__ void __launch_bounds__(128)
k_engram_stage_write_1row(
        const float * __restrict__ src0_d,
        const void  * __restrict__ src1_d,
        bool                       is_i64,
        const char  * __restrict__ dst_d,
        size_t                     dst_nb1,
        int32_t                    nc,
        uint32_t                   q_row_bytes,
        int32_t                    il,
        int32_t                    is_v,
        int32_t                    dst_type,
        ggml_kv_engram_decode_write_slot * __restrict__ d_slot) {
    const int64_t cell = is_i64 ? ((const int64_t *)src1_d)[0] : (int64_t)((const int32_t *)src1_d)[0];
    const uint8_t * q_src = (const uint8_t *)(dst_d + (size_t)cell * dst_nb1);
    for (int i = threadIdx.x; i < nc; i += blockDim.x) {
        d_slot->src_f32[i] = src0_d[i];
    }
    for (uint32_t i = (uint32_t)threadIdx.x; i < q_row_bytes; i += (uint32_t)blockDim.x) {
        d_slot->q_row[i] = q_src[i];
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        d_slot->cell_idx    = cell;
        d_slot->il          = il;
        d_slot->is_v        = is_v;
        d_slot->nc          = nc;
        d_slot->dst_type    = dst_type;
        d_slot->q_row_bytes = q_row_bytes;
        __threadfence_system();
        d_slot->pending     = 1u;
    }
}

// Batched prefill gather kernel: gathers all nr quantized KV rows into contiguous device scratch
// (replaces nr synchronous per-row cudaMemcpy calls with 1 batched async pinned D2H copy!)
static __global__ void __launch_bounds__(128)
k_engram_gather_qrows(
        const char * __restrict__ dst_d,
        size_t                    dst_nb1,
        const void * __restrict__ src1_d,
        bool                      is_i64,
        uint8_t    * __restrict__ out_qrows,
        uint32_t                  q_row_bytes,
        int64_t                   nr) {
    const int64_t r = (int64_t)blockIdx.x;
    if (r >= nr) return;
    const int64_t cell = is_i64 ? ((const int64_t *)src1_d)[r] : (int64_t)((const int32_t *)src1_d)[r];
    const uint8_t * src = (const uint8_t *)(dst_d + (size_t)cell * dst_nb1);
    uint8_t       * dst = out_qrows + (size_t)r * q_row_bytes;
    for (uint32_t i = (uint32_t)threadIdx.x; i < q_row_bytes; i += (uint32_t)blockDim.x) {
        dst[i] = src[i];
    }
}

struct engram_prefill_bufs {
    float   * h_src   = nullptr; size_t cap_src   = 0;
    int64_t * h_idx   = nullptr; size_t cap_idx   = 0;
    uint8_t * h_qrows = nullptr; size_t cap_qrows = 0;
    uint8_t * d_qrows = nullptr; size_t cap_dq    = 0;

    bool ensure(size_t need_src, size_t need_idx, size_t need_q) {
        if (need_src > cap_src) {
            if (h_src) cudaFreeHost(h_src);
            if (cudaHostAlloc((void **)&h_src, need_src, cudaHostAllocDefault) != cudaSuccess) { h_src = nullptr; cap_src = 0; return false; }
            cap_src = need_src;
        }
        if (need_idx > cap_idx) {
            if (h_idx) cudaFreeHost(h_idx);
            if (cudaHostAlloc((void **)&h_idx, need_idx, cudaHostAllocDefault) != cudaSuccess) { h_idx = nullptr; cap_idx = 0; return false; }
            cap_idx = need_idx;
        }
        if (need_q > cap_qrows) {
            if (h_qrows) cudaFreeHost(h_qrows);
            if (cudaHostAlloc((void **)&h_qrows, need_q, cudaHostAllocDefault) != cudaSuccess) { h_qrows = nullptr; cap_qrows = 0; return false; }
            cap_qrows = need_q;
        }
        if (need_q > cap_dq) {
            if (d_qrows) cudaFree(d_qrows);
            if (cudaMalloc((void **)&d_qrows, need_q) != cudaSuccess) { d_qrows = nullptr; cap_dq = 0; return false; }
            cap_dq = need_q;
        }
        return true;
    }

    ~engram_prefill_bufs() {
        if (h_src)   cudaFreeHost(h_src);
        if (h_idx)   cudaFreeHost(h_idx);
        if (h_qrows) cudaFreeHost(h_qrows);
        if (d_qrows) cudaFree(d_qrows);
    }
};

static std::mutex g_prefill_mtx;
static engram_prefill_bufs g_prefill[GGML_CUDA_MAX_DEVICES];

} // namespace

bool ggml_cuda_kv_engram_prepare_write_graph(ggml_tensor * dst) {
    if (!ggml_kv_engram_is_write_hook(dst->extra)) return true;
    const ggml_tensor * src0 = dst->src[0];
    if (!src0 || src0->type != GGML_TYPE_F32 ||
        (dst->type != GGML_TYPE_Q4_0 && dst->type != GGML_TYPE_Q4_1)) {
        return true;
    }
    const int64_t nc = src0->ne[0];
    const int64_t nr = src0->ne[1];
    if (nr != 1 || src0->ne[2] != 1 || src0->ne[3] != 1) {
        return false; // Prefill (nr > 1) uses batched pinned gather outside CUDA graphs
    }
    const size_t q_row_bytes = ggml_row_size(dst->type, nc);
    if (nc <= 0 || nc > GGML_KV_ENGRAM_MAX_DECODE_D || q_row_bytes > GGML_KV_ENGRAM_MAX_DECODE_QB) {
        return false;
    }
    auto * hook = (ggml_kv_engram_write_hook *)dst->extra;
    return engram_write_get_dev_slot(hook, /*allow_register=*/true) != nullptr;
}

void ggml_cuda_op_set_rows(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_ASSERT(src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_BF16 || (src0->type == GGML_TYPE_F16 && dst->type == GGML_TYPE_F16));
    GGML_ASSERT(src1->type == GGML_TYPE_I64 || src1->type == GGML_TYPE_I32);

    if (src0->type == GGML_TYPE_F32) {
        if (src1->type == GGML_TYPE_I64) {
            set_rows_cuda<float, int64_t>(ctx, src0, src1, dst);
        } else {
            set_rows_cuda<float, int32_t>(ctx, src0, src1, dst);
        }
    } else if (src0->type == GGML_TYPE_F16) {
        if (src1->type == GGML_TYPE_I64) {
            set_rows_cuda<half, int64_t>(ctx, src0, src1, dst);
        } else {
            set_rows_cuda<half, int32_t>(ctx, src0, src1, dst);
        }
    } else if (src0->type == GGML_TYPE_BF16) {
        if (src1->type == GGML_TYPE_I64) {
            set_rows_cuda<nv_bfloat16, int64_t>(ctx, src0, src1, dst);
        } else {
            set_rows_cuda<nv_bfloat16, int32_t>(ctx, src0, src1, dst);
        }
    } else {
        GGML_ABORT("unsupported type %s", ggml_type_name(src0->type));
    }

    // VRAM-KV pre-quantization residual extraction hook
    if (ggml_kv_engram_is_write_hook(dst->extra) &&
        src0->type == GGML_TYPE_F32 &&
        (dst->type == GGML_TYPE_Q4_0 || dst->type == GGML_TYPE_Q4_1)) {
        auto * hook = (ggml_kv_engram_write_hook *)dst->extra;
        const int64_t nc = src0->ne[0];
        const int64_t nr = src0->ne[1];
        if (nr > 0 && nc > 0 && src0->ne[2] == 1 && src0->ne[3] == 1) {
            cudaStream_t stream = ctx.stream();
            const size_t q_row_bytes = ggml_row_size(dst->type, nc);
            const bool is_i64 = (src1->type == GGML_TYPE_I64);

            // FAST ZERO-SYNC DECODE PATH (nr == 1): 1-block GPU kernel writes directly to mapped pinned slot!
            // 0 cudaStreamSynchronize, 0 blocking host stalls, 100% CUDA-graph-capturable!
            if (nr == 1 && nc <= GGML_KV_ENGRAM_MAX_DECODE_D && q_row_bytes <= GGML_KV_ENGRAM_MAX_DECODE_QB) {
                cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
                const bool capturing = (cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess && cap_status != cudaStreamCaptureStatusNone);
                auto * d_slot = engram_write_get_dev_slot(hook, /*allow_register=*/!capturing);
                if (d_slot != nullptr) {
                    k_engram_stage_write_1row<<<1, 128, 0, stream>>>(
                        (const float *)src0->data, src1->data, is_i64,
                        (const char *)dst->data, dst->nb[1],
                        (int32_t)nc, (uint32_t)q_row_bytes,
                        hook->il, hook->is_v, (int32_t)dst->type, d_slot);
                    return;
                }
            }

            // BATCHED PINNED PREFILL PATH (nr > 1): 1 GPU gather kernel + 3 async pinned copies + 1 sync!
            std::lock_guard<std::mutex> plk(g_prefill_mtx);
            auto & pb = g_prefill[ctx.device];
            const size_t need_src = (size_t)nr * (size_t)nc * sizeof(float);
            const size_t need_idx = (size_t)nr * (is_i64 ? sizeof(int64_t) : sizeof(int32_t));
            const size_t need_q   = (size_t)nr * q_row_bytes;
            if (pb.ensure(need_src, need_idx, need_q)) {
                k_engram_gather_qrows<<<(uint32_t)nr, 128, 0, stream>>>(
                    (const char *)dst->data, dst->nb[1], src1->data, is_i64,
                    pb.d_qrows, (uint32_t)q_row_bytes, nr);
                CUDA_CHECK(cudaMemcpy2DAsync(pb.h_src, (size_t)nc * sizeof(float),
                                             src0->data, src0->nb[1],
                                             (size_t)nc * sizeof(float), (size_t)nr,
                                             cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(cudaMemcpyAsync(pb.h_idx, src1->data, need_idx, cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(cudaMemcpyAsync(pb.h_qrows, pb.d_qrows, need_q, cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(cudaStreamSynchronize(stream));
                const int32_t * idx32 = (const int32_t *)pb.h_idx;
                for (int64_t i = 0; i < nr; ++i) {
                    const int64_t cell = is_i64 ? pb.h_idx[i] : (int64_t)idx32[i];
                    hook->on_kv_write(hook->ctx, hook->il, hook->is_v, cell,
                                      pb.h_src + (size_t)i * nc,
                                      pb.h_qrows + (size_t)i * q_row_bytes, nc, dst->type);
                }
            }
        }
    }
}

#include "exl3.cuh"
#include "convert.cuh"

// One block (256 threads) per 16x16 tile, one thread per weight; tile order is native [K/16][N/16][8*bits words].
// Ampere BF16 reconstruction (2 B/elem, half global bandwidth & workspace VRAM, feeds 160 TFLOPS BF16 Tensor Cores).
template <bool MCG>
static __global__ void k_exl3_reconstruct_bf16(const uint32_t * __restrict__ trellis, __nv_bfloat16 * __restrict__ W,
                                               const int kt, const int nt, const int bits) {
    __shared__ uint32_t words[64];
    const int tile = blockIdx.x;
    const int ki = tile / nt;
    const int ni = tile - ki * nt;
    const int nw = 8 * bits;
    const uint32_t * src = trellis + (size_t) tile * nw;
    if (threadIdx.x < (unsigned) nw) {
        words[threadIdx.x] = src[threadIdx.x];
    }
    __syncthreads();
    const int t  = threadIdx.x;
    const int b0 = ((t + 257) * bits - 16) % (256 * bits);
    const int i0 = b0 >> 5;
    const int sh = b0 & 31;
    const uint32_t a = words[i0];
    const uint32_t b = words[(i0 + 1) % nw];
    const uint32_t code = (uint32_t) (((((uint64_t) a) << 32) | (uint64_t) b) >> (48 - sh)) & 0xffffu;
    const int lane = t >> 3;
    const int j    = t & 7;
    const int row  = 2 * (lane & 3) + (j & 1) + 8 * ((j >> 1) & 1);
    const int col  = 2 * (lane >> 3) + ((lane >> 2) & 1) + 8 * (j >> 2);
    const size_t K = (size_t) kt * 16;
    W[((size_t) ni * 16 + col) * K + (size_t) ki * 16 + row] = exl3_decode_bf16<MCG>(code);
}

void ggml_cuda_exl3_reconstruct_bf16(const ggml_tensor * src0, __nv_bfloat16 * dst, cudaStream_t stream) {
    const int bits = ggml_exl3_bits(src0->type);
    GGML_ASSERT(bits != 0);
    GGML_ASSERT(src0->ne[0] % 16 == 0 && src0->ne[1] % 16 == 0 && src0->ne[2] == 1 && src0->ne[3] == 1);
    const int kt = (int) (src0->ne[0] / 16);
    const int nt = (int) (src0->ne[1] / 16);
    if (ggml_exl3_is_mcg(src0->type)) {
        k_exl3_reconstruct_bf16<true><<<kt * nt, 256, 0, stream>>>((const uint32_t *) src0->data, dst, kt, nt, bits);
    } else {
        k_exl3_reconstruct_bf16<false><<<kt * nt, 256, 0, stream>>>((const uint32_t *) src0->data, dst, kt, nt, bits);
    }
}

static __global__ void k_exl3_f16_to_f32(const uint16_t * __restrict__ src, float * __restrict__ dst, const int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const uint32_t h = src[i];
        const uint32_t exp = (h >> 10) & 0x1fu;
        const uint32_t sign = (h & 0x8000u) << 16;
        const uint32_t frac = h & 0x03ffu;
        float val;
        if (exp == 0u) {
            val = ldexpf((float) frac, -24);
            val = sign ? -val : val;
        } else if (exp == 31u) {
            val = __uint_as_float(sign | 0x7f800000u | (frac << 13));
        } else {
            val = __uint_as_float(sign | ((exp + 112u) << 23) | (frac << 13));
        }
        dst[i] = val;
    }
}

static __global__ void k_exl3_bf16_to_f32(const uint16_t * __restrict__ src, float * __restrict__ dst, const int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        dst[i] = __uint_as_float(((uint32_t) src[i]) << 16);
    }
}

// BF16 glue-in: out[T][K] = bf16_rn(scale * H128(suh * x)) (HAD) | bf16_rn(scale * x) (!HAD)
template <bool HAD>
static __global__ void k_exl3_glue_in_bf16(const float * __restrict__ x, const float * __restrict__ suh, __nv_bfloat16 * __restrict__ out,
                                           const int K, const size_t n_chunks, const float scale) {
    const size_t c = (size_t) blockIdx.x * 4 + (threadIdx.x >> 5);
    if (c >= n_chunks) {
        return;
    }
    const int lane = threadIdx.x & 31;
    const size_t base = c * 128;
    const int kc = (int) (base % (size_t) K);
    float v[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        v[j] = x[base + j * 32 + lane];
        if (HAD) {
            v[j] *= suh[kc + j * 32 + lane];
        }
    }
    float s = scale;
    if (HAD) {
        exl3_wht128(v);
        s *= EXL3_WHT128_SCALE;
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        out[base + j * 32 + lane] = __float2bfloat16_rn(v[j] * s);
    }
}

static __global__ void k_exl3_f32_to_bf16_flat(const float * __restrict__ x, __nv_bfloat16 * __restrict__ out, const size_t n) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = __float2bfloat16_rn(x[i]);
    }
}

static __device__ __forceinline__ void exl3_sum_partials(const float * __restrict__ part, const size_t base, const int lane,
                                                         const int ksplit, const size_t ks_stride, float (&v)[4]) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        v[j] = 0.0f;
    }
    int ks = 0;
    for (; ks + 4 <= ksplit; ks += 4) {
        const float * p = part + (size_t) ks * ks_stride + base + lane;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float a0 = p[j * 32];
            const float a1 = p[ks_stride + j * 32];
            const float a2 = p[2 * ks_stride + j * 32];
            const float a3 = p[3 * ks_stride + j * 32];
            v[j] += (a0 + a1) + (a2 + a3);
        }
    }
    for (; ks < ksplit; ++ks) {
        const float * p = part + (size_t) ks * ks_stride + base + lane;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            v[j] += p[j * 32];
        }
    }
}

template <bool HAD>
static __global__ void k_exl3_glue_out(const float * __restrict__ part, const float * __restrict__ svh, float * y,
                                       const int N, const size_t n_chunks, const int ksplit, const size_t ks_stride, const float scale) {
    const size_t c = (size_t) blockIdx.x * 4 + (threadIdx.x >> 5);
    if (c >= n_chunks) {
        return;
    }
    const int lane = threadIdx.x & 31;
    const size_t base = c * 128;
    const int nc = (int) (base % (size_t) N);
    float v[4];
    exl3_sum_partials(part, base, lane, ksplit, ks_stride, v);
    float s = scale;
    if (HAD) {
        exl3_wht128(v);
        s *= EXL3_WHT128_SCALE;
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float m = HAD ? svh[nc + j * 32 + lane] : 1.0f;
        y[base + j * 32 + lane] = v[j] * s * m;
    }
}

static __global__ void k_exl3_glue_out_inplace(float * y, const float * __restrict__ svh, const int N, const size_t n_chunks,
                                               const float scale) {
    const size_t c = (size_t) blockIdx.x * 4 + (threadIdx.x >> 5);
    if (c >= n_chunks) {
        return;
    }
    const int lane = threadIdx.x & 31;
    const size_t base = c * 128;
    const int nc = (int) (base % (size_t) N);
    float v[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        v[j] = y[base + j * 32 + lane];
    }
    exl3_wht128(v);
    const float s = scale * EXL3_WHT128_SCALE;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        y[base + j * 32 + lane] = v[j] * s * svh[nc + j * 32 + lane];
    }
}

static __global__ void k_exl3_glue_out_flat(const float * __restrict__ part, float * __restrict__ y, const size_t n,
                                            const int ksplit, const size_t ks_stride, const float scale) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    const float * p = part + i;
    float v = 0.0f;
    for (int ks = 0; ks < ksplit; ++ks) {
        v += p[(size_t) ks * ks_stride];
    }
    y[i] = v * scale;
}

void ggml_cuda_exl3_glue_in_bf16(const float * x, const float * suh, __nv_bfloat16 * out, const int K, const int64_t T, const float scale, cudaStream_t stream) {
    if (suh == nullptr && (K % 128 != 0)) {
        const size_t n = (size_t) T * K;
        k_exl3_f32_to_bf16_flat<<<(int) ((n + 255) / 256), 256, 0, stream>>>(x, out, n);
        return;
    }
    GGML_ASSERT(K % 128 == 0);
    const size_t n_chunks = (size_t) T * K / 128;
    const int nb = (int) ((n_chunks + 3) / 4);
    if (suh) {
        k_exl3_glue_in_bf16<true><<<nb, 128, 0, stream>>>(x, suh, out, K, n_chunks, scale);
    } else {
        k_exl3_glue_in_bf16<false><<<nb, 128, 0, stream>>>(x, suh, out, K, n_chunks, scale);
    }
}

void ggml_cuda_exl3_glue_out_inplace(float * y, const float * svh, const int N, const int64_t T, const float scale, cudaStream_t stream) {
    GGML_ASSERT(svh != nullptr && N % 128 == 0);
    const size_t n_chunks = (size_t) T * N / 128;
    const int nb = (int) ((n_chunks + 3) / 4);
    k_exl3_glue_out_inplace<<<nb, 128, 0, stream>>>(y, svh, N, n_chunks, scale);
}

void ggml_cuda_exl3_glue_out(const float * part, const float * svh, float * y, const int N, const int64_t T, const int ksplit, const float scale, cudaStream_t stream) {
    const size_t ks_stride = (size_t) T * N;
    if (svh == nullptr && N % 128 != 0) {
        const int nb = (int) ((ks_stride + 255) / 256);
        k_exl3_glue_out_flat<<<nb, 256, 0, stream>>>(part, y, ks_stride, ksplit, ks_stride, scale);
        return;
    }
    GGML_ASSERT(N % 128 == 0);
    const size_t n_chunks = (size_t) T * N / 128;
    const int nb = (int) ((n_chunks + 3) / 4);
    if (svh) {
        k_exl3_glue_out<true><<<nb, 128, 0, stream>>>(part, svh, y, N, n_chunks, ksplit, ks_stride, scale);
    } else {
        k_exl3_glue_out<false><<<nb, 128, 0, stream>>>(part, svh, y, N, n_chunks, ksplit, ks_stride, scale);
    }
}

void ggml_cuda_mul_mat_exl3(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    GGML_ASSERT(ggml_exl3_bits(src0->type) != 0);
    GGML_ASSERT(src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_contiguous(src1) && ggml_is_contiguous(dst));
    GGML_ASSERT(src0->ne[2] == 1 && src0->ne[3] == 1);

    const int64_t K = src0->ne[0];
    const int64_t N = src0->ne[1];
    GGML_ASSERT(src1->ne[0] == K && dst->ne[0] == N);
    const int64_t T = src1->ne[1] * src1->ne[2] * src1->ne[3];
    if (T == 0) {
        return;
    }

    const int id = ctx.device;
    cudaStream_t stream = ctx.stream();

    const ggml_tensor * suh_t = dst->src[2];
    const ggml_tensor * svh_t = dst->src[3];
    const float * suh = nullptr;
    const float * svh = nullptr;
    ggml_cuda_pool_alloc<float> suh_tmp(ctx.pool(id));
    ggml_cuda_pool_alloc<float> svh_tmp(ctx.pool(id));
    if (suh_t != nullptr) {
        GGML_ASSERT(svh_t != nullptr && suh_t->ne[0] == K && svh_t->ne[0] == N && K % 128 == 0 && N % 128 == 0);
        GGML_ASSERT(ggml_is_contiguous(suh_t) && ggml_is_contiguous(svh_t));
        if (suh_t->type == GGML_TYPE_F32) {
            suh = (const float *) suh_t->data;
        } else if (suh_t->type == GGML_TYPE_BF16) {
            suh = suh_tmp.alloc(K);
            k_exl3_bf16_to_f32<<<(int) ((K + 255) / 256), 256, 0, stream>>>((const uint16_t *) suh_t->data, suh_tmp.get(), (int) K);
        } else {
            GGML_ASSERT(suh_t->type == GGML_TYPE_F16);
            suh = suh_tmp.alloc(K);
            k_exl3_f16_to_f32<<<(int) ((K + 255) / 256), 256, 0, stream>>>((const uint16_t *) suh_t->data, suh_tmp.get(), (int) K);
        }
        if (svh_t->type == GGML_TYPE_F32) {
            svh = (const float *) svh_t->data;
        } else if (svh_t->type == GGML_TYPE_BF16) {
            svh = svh_tmp.alloc(N);
            k_exl3_bf16_to_f32<<<(int) ((N + 255) / 256), 256, 0, stream>>>((const uint16_t *) svh_t->data, svh_tmp.get(), (int) N);
        } else {
            GGML_ASSERT(svh_t->type == GGML_TYPE_F16);
            svh = svh_tmp.alloc(N);
            k_exl3_f16_to_f32<<<(int) ((N + 255) / 256), 256, 0, stream>>>((const uint16_t *) svh_t->data, svh_tmp.get(), (int) N);
        }
    }

    if (ggml_cuda_exl3_gemv_supported(T)) {
        ggml_cuda_exl3_gemv(ctx, src0, src1, dst, T, suh, svh);
        return;
    }

    // Ampere sm_86 160 TFLOPS BF16 Tensor Core prefill path (zero FP16 exponent loss, FP32 accumulation):
    // reconstruct [N, K] BF16 + glue-in [T, K] BF16 + cublasGemmEx(CUDA_R_16BF, CUDA_R_16BF, CUDA_R_32F, CUBLAS_COMPUTE_32F, TENSOR_OP).
    ggml_cuda_pool_alloc<__nv_bfloat16> w_bf16(ctx.pool(id), (size_t) K * N);
    ggml_cuda_exl3_reconstruct_bf16(src0, w_bf16.get(), stream);

    ggml_cuda_pool_alloc<__nv_bfloat16> x_bf16(ctx.pool(id), (size_t) K * T);
    ggml_cuda_exl3_glue_in_bf16((const float *) src1->data, suh, x_bf16.get(), (int) K, T, 1.0f, stream);

    float * y = (float *) dst->data;
    const float alpha = 1.0f;
    const float beta  = 0.0f;
    CUBLAS_CHECK(cublasSetStream(ctx.cublas_handle(), stream));
    CUBLAS_CHECK(
        cublasGemmEx(ctx.cublas_handle(), CUBLAS_OP_T, CUBLAS_OP_N,
                (int) N, (int) T, (int) K,
                &alpha, w_bf16.get(), CUDA_R_16BF, (int) K,
                        x_bf16.get(), CUDA_R_16BF, (int) K,
                &beta,  y,            CUDA_R_32F,  (int) N,
                CUBLAS_COMPUTE_32F,
                CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    if (svh != nullptr) {
        ggml_cuda_exl3_glue_out_inplace(y, svh, (int) N, T, 1.0f, stream);
    }
}

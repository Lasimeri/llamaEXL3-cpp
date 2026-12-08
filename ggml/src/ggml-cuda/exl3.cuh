#pragma once

#include "common.cuh"
#include <cuda_bf16.h>

// 128-point Walsh-Hadamard in Sylvester order (== exl3_had128.weight up to 1/sqrt(128) scale).
// One warp per 128-chunk, lane holds indices j*32 + lane (j = 0..3): bits 5,6 in registers, bits 0..4 via shfl.
static __device__ __forceinline__ void exl3_wht128(float (&v)[4]) {
    const float a0 = v[0] + v[1], a1 = v[0] - v[1], a2 = v[2] + v[3], a3 = v[2] - v[3];
    v[0] = a0 + a2; v[1] = a1 + a3; v[2] = a0 - a2; v[3] = a1 - a3;
    const int lane = threadIdx.x & 31;
#pragma unroll
    for (int m = 1; m < 32; m <<= 1) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float o = __shfl_xor_sync(0xffffffffu, v[j], m);
            v[j] = (lane & m) ? (o - v[j]) : (v[j] + o);
        }
    }
}
#define EXL3_WHT128_SCALE 0.08838834764831845f   // 1/sqrt(128)

// Exact IEEE-754 normal FP16 bits -> FP32 via pure 32-bit integer shift (zero FP16/half instructions).
// Valid whenever exponent bits (h & 0x7c00) are in [1..30]: MCG halves have exp in [12..15], mul1 has exp == 25.
static __device__ __forceinline__ float exl3_normal_f16bits_to_f32(uint32_t h) {
    return __uint_as_float(((h & 0x8000u) << 16) | (((h & 0x7fffu) + 0x1c000u) << 13));
}

// EXL3 codebook decoders (zero FP16 half arithmetic):
//   MCG == true : cb1 "mcg"  (code * 0xCBAC1FEDu -> lop3.b32 0x6a -> bit-shift two FP32 values -> add)
//   MCG == false: cb2 "mul1" (code * 0x83DCD12Du -> __dp4a bytesum + 0x6400 -> bit-shift FP32 -> fmaf)
template <bool MCG>
static __device__ __forceinline__ float exl3_decode_float(uint32_t code) {
    if constexpr (MCG) {
        uint32_t x = code * 0xCBAC1FEDu;
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
        x = (x & 0x8fff8fffu) ^ 0x3b603b60u;
#else
        asm("lop3.b32 %0, %0, 0x8fff8fff, 0x3b603b60, 0x6a;" : "+r"(x));
#endif
        return exl3_normal_f16bits_to_f32(x & 0xffffu) + exl3_normal_f16bits_to_f32(x >> 16);
    } else {
        const uint32_t s = __dp4a(code * 0x83DCD12Du, 0x01010101u, 0x6400u);
        return fmaf(exl3_normal_f16bits_to_f32(s & 0xffffu),
                    exl3_normal_f16bits_to_f32(0x1eeeu),
                    exl3_normal_f16bits_to_f32(0xc931u));
    }
}

// Native Ampere sm_80+ BF16 / BF16x2 register decoders (cvt.rn.bf16x2.f32, zero FP16 half)
template <bool MCG>
static __device__ __forceinline__ __nv_bfloat16 exl3_decode_bf16(uint32_t code) {
    return __float2bfloat16_rn(exl3_decode_float<MCG>(code));
}

template <bool MCG>
static __device__ __forceinline__ __nv_bfloat162 exl3_decode_bf162(uint32_t c0, uint32_t c1) {
    return __floats2bfloat162_rn(exl3_decode_float<MCG>(c0), exl3_decode_float<MCG>(c1));
}

void ggml_cuda_exl3_reconstruct_bf16(const ggml_tensor * src0, __nv_bfloat16 * dst, cudaStream_t stream);

void ggml_cuda_exl3_glue_in_bf16(const float * x, const float * suh, __nv_bfloat16 * out, const int K, const int64_t T, const float scale, cudaStream_t stream);
void ggml_cuda_exl3_glue_out(const float * part, const float * svh, float * y, const int N, const int64_t T, const int ksplit, const float scale, cudaStream_t stream);
void ggml_cuda_exl3_glue_out_inplace(float * y, const float * svh, const int N, const int64_t T, const float scale, cudaStream_t stream);

bool ggml_cuda_exl3_gemv_supported(const int64_t T);
void ggml_cuda_exl3_gemv(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst,
                         const int64_t T, const float * suh, const float * svh);

bool ggml_cuda_exl3_mul_mat_id_gemv_supported(const ggml_tensor * dst);
void ggml_cuda_exl3_mul_mat_id_gemv(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_mul_mat_exl3(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);

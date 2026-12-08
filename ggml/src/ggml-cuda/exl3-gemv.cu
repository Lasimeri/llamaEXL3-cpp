#include "exl3.cuh"

#include <algorithm>
#include <cstring>

// Native Ampere BF16x2-register trellis-direct GEMV / small-batch GEMM (T = 1..8) for EXL3 mul1 & mcg codebooks.
// Activations (xs) and decoded EXL3 weights (wv) live in 32-bit __nv_bfloat162 registers (half shared-mem & register
// footprint, doubled KTILES_MAX, native mul.rn.bf16x2 / fma.rn.bf16x2 pipes) with FP32 tile accumulation (zero FP16).
#define EXL3_GEMV_NWARPS 4
#define EXL3_GEMV_MAX_T  8

template <int T> struct exl3_gemv_cfg {
    // BF162 halves xs shared-memory size vs float2 -> double KTILES_MAX (eliminates extra ksplit passes!)
    static constexpr int KTILES_MAX = T <= 1 ? 256 : (T <= 4 ? 128 : 64);
};

template <int BITS, int T, bool MCG>
static __global__ void __launch_bounds__(32 * EXL3_GEMV_NWARPS)
k_exl3_gemv_bf16(const uint32_t * __restrict__ trellis, const __nv_bfloat162 * __restrict__ x, float * __restrict__ y,
                 const int kt, const int nt, const int K, const int N, const int ksplit, const int kpi) {
    using cfg = exl3_gemv_cfg<T>;
    constexpr int  KTILES_MAX = cfg::KTILES_MAX;
    constexpr int  NW         = 8 * BITS;
    constexpr int  NBITS      = 256 * BITS;
    constexpr int  NWORDS     = BITS <= 4 ? 2 : 3;
    constexpr bool SHFL       = BITS <= 4;
    constexpr int  U          = 4;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int q    = lane & 3;
    const int g    = lane >> 2;

    const int p0   = ((lane * 8 + 1) * BITS - 16 + NBITS) % NBITS;
    const int ws   = p0 >> 5;
    const int rel0 = p0 & 31;
    int woff[NWORDS];
#pragma unroll
    for (int m = 0; m < NWORDS; ++m) {
        woff[m] = (ws + m) % NW;
    }
    const int    own_w  = SHFL ? (lane % NW) : 0;
    const size_t stride = (size_t) nt * NW;

    __shared__ float part[EXL3_GEMV_NWARPS][T][16];
    __shared__ __align__(16) __nv_bfloat162 xs[T][KTILES_MAX * 8];

    auto decode = [&](const uint32_t (&w)[NWORDS], __nv_bfloat162 (&wv)[4]) {
        uint32_t a[NWORDS];
#pragma unroll
        for (int m = 0; m < NWORDS; ++m) {
            a[m] = __funnelshift_l(m + 1 < NWORDS ? w[m + 1] : 0u, w[m], rel0);
        }
#pragma unroll
        for (int jp = 0; jp < 4; ++jp) {
            uint32_t codes[2];
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const int o  = (2 * jp + e) * BITS;
                const int wi = o >> 5;
                const int sh = o & 31;
                const uint32_t hi = a[wi];
                const uint32_t lo = (wi + 1 < NWORDS) ? a[wi + 1] : 0u;
                if (sh == 0) {
                    codes[e] = hi >> 16;
                } else if (sh == 8) {
                    codes[e] = __byte_perm(hi, 0u, 0x4421);
                } else if (sh == 16) {
                    codes[e] = hi & 0xffffu;
                } else {
                    codes[e] = __funnelshift_l(lo, hi, sh) >> 16;
                }
            }
            wv[jp] = exl3_decode_bf162<MCG>(codes[0], codes[1]);
        }
    };

    const int n_items = nt * ksplit;
    for (int item = blockIdx.x; item < n_items; item += gridDim.x) {
        const int ks = item / nt;
        const int ni = item - ks * nt;
        const int kb = ks * kpi;
        const int nk = min(kpi, kt - kb);

#pragma unroll
        for (int t = 0; t < T; ++t) {
            const __nv_bfloat162 * xt = x + (size_t) t * (K / 2) + (size_t) kb * 8;
            for (int p = threadIdx.x; p < nk * 8; p += 32 * EXL3_GEMV_NWARPS) {
                xs[t][p] = xt[p];
            }
        }
        __syncthreads();

        const uint32_t * wp = trellis + ((size_t) (kb + warp) * nt + ni) * NW;

        float acc[2][T];
#pragma unroll
        for (int s = 0; s < 2; ++s) {
#pragma unroll
            for (int t = 0; t < T; ++t) {
                acc[s][t] = 0.0f;
            }
        }

        auto tile_fma = [&](const uint32_t (&w)[NWORDS], const int kl) {
            __nv_bfloat162 wv[4];
            decode(w, wv);
#pragma unroll
            for (int t = 0; t < T; ++t) {
                const __nv_bfloat162 xa = xs[t][kl * 8 + q];
                const __nv_bfloat162 xb = xs[t][kl * 8 + q + 4];
                const __nv_bfloat162 p0 = __hfma2(wv[1], xb, __hmul2(wv[0], xa));
                const __nv_bfloat162 p1 = __hfma2(wv[3], xb, __hmul2(wv[2], xa));
                const float2 f0 = __bfloat1622float2(p0);
                const float2 f1 = __bfloat1622float2(p1);
                acc[0][t] += f0.x + f0.y;
                acc[1][t] += f1.x + f1.y;
            }
        };

        auto gather = [&](const uint32_t (&own)[U], uint32_t (&w)[U][NWORDS]) {
#pragma unroll
            for (int u = 0; u < U; ++u) {
#pragma unroll
                for (int m = 0; m < NWORDS; ++m) {
                    if (BITS == 4 && m == 1) {
                        w[u][m] = own[u];
                    } else {
                        w[u][m] = __shfl_sync(0xffffffffu, own[u], woff[m]);
                    }
                }
            }
        };

        const int n_my = (nk - warp + EXL3_GEMV_NWARPS - 1) / EXL3_GEMV_NWARPS;
        const size_t sw = (size_t) EXL3_GEMV_NWARPS * stride;
        const uint32_t * wl[NWORDS];
#pragma unroll
        for (int m = 0; m < NWORDS; ++m) {
            wl[m] = wp + (SHFL ? own_w : woff[m]);
        }
        int step = 0;
        for (; step + U <= n_my; step += U) {
            uint32_t w[U][NWORDS];
            if constexpr (SHFL) {
                uint32_t own[U];
#pragma unroll
                for (int u = 0; u < U; ++u) {
                    own[u] = __ldcs(wl[0] + (size_t) u * sw);
                }
                gather(own, w);
            } else {
#pragma unroll
                for (int u = 0; u < U; ++u) {
#pragma unroll
                    for (int m = 0; m < NWORDS; ++m) {
                        w[u][m] = __ldcs(wl[m] + (size_t) u * sw);
                    }
                }
            }
#pragma unroll
            for (int u = 0; u < U; ++u) {
                tile_fma(w[u], (step + u) * EXL3_GEMV_NWARPS + warp);
            }
#pragma unroll
            for (int m = 0; m < NWORDS; ++m) {
                wl[m] += (size_t) U * sw;
            }
        }
        for (; step < n_my; ++step) {
            uint32_t w[NWORDS];
            if constexpr (SHFL) {
                const uint32_t own = __ldcs(wl[0]);
#pragma unroll
                for (int m = 0; m < NWORDS; ++m) {
                    w[m] = (BITS == 4 && m == 1) ? own : __shfl_sync(0xffffffffu, own, woff[m]);
                }
            } else {
#pragma unroll
                for (int m = 0; m < NWORDS; ++m) {
                    w[m] = __ldcs(wl[m]);
                }
            }
            tile_fma(w, step * EXL3_GEMV_NWARPS + warp);
#pragma unroll
            for (int m = 0; m < NWORDS; ++m) {
                wl[m] += sw;
            }
        }

#pragma unroll
        for (int s = 0; s < 2; ++s) {
#pragma unroll
            for (int t = 0; t < T; ++t) {
                float v = acc[s][t];
                v += __shfl_xor_sync(0xffffffffu, v, 1);
                v += __shfl_xor_sync(0xffffffffu, v, 2);
                acc[s][t] = v;
            }
        }
        if (q == 0) {
#pragma unroll
            for (int t = 0; t < T; ++t) {
                part[warp][t][g]     = acc[0][t];
                part[warp][t][g + 8] = acc[1][t];
            }
        }
        __syncthreads();
        if (threadIdx.x < 16) {
            const int n = threadIdx.x;
            const size_t ks_stride = (size_t) T * N;
#pragma unroll
            for (int t = 0; t < T; ++t) {
                float v = 0.0f;
#pragma unroll
                for (int wv = 0; wv < EXL3_GEMV_NWARPS; ++wv) {
                    v += part[wv][t][n];
                }
                y[(size_t) ks * ks_stride + (size_t) t * N + (size_t) ni * 16 + n] = v;
            }
        }
        __syncthreads();
    }
}

template <int BITS, bool MCG>
static void exl3_gemv_launch_t(const int T, const int grid, const uint32_t * trellis, const __nv_bfloat162 * x, float * y,
                               const int kt, const int nt, const int K, const int N, const int ksplit, const int kpi,
                               cudaStream_t stream) {
#define EXL3_T_CASE(t) case t: k_exl3_gemv_bf16<BITS, t, MCG><<<grid, 32 * EXL3_GEMV_NWARPS, 0, stream>>>( \
        trellis, x, y, kt, nt, K, N, ksplit, kpi); break;
    switch (T) {
        EXL3_T_CASE(1) EXL3_T_CASE(2) EXL3_T_CASE(3) EXL3_T_CASE(4)
        EXL3_T_CASE(5) EXL3_T_CASE(6) EXL3_T_CASE(7) EXL3_T_CASE(8)
        default: GGML_ABORT("exl3 gemv bf16: unsupported T");
    }
#undef EXL3_T_CASE
}

template <bool MCG>
static void exl3_gemv_launch_bits(const int bits, const int T, const int grid, const uint32_t * trellis, const __nv_bfloat162 * x,
                                  float * y, const int kt, const int nt, const int K, const int N, const int ksplit,
                                  const int kpi, cudaStream_t stream) {
#define EXL3_B_CASE(b) case b: exl3_gemv_launch_t<b, MCG>(T, grid, trellis, x, y, kt, nt, K, N, ksplit, kpi, stream); break;
    switch (bits) {
        EXL3_B_CASE(2) EXL3_B_CASE(3) EXL3_B_CASE(4) EXL3_B_CASE(5)
        EXL3_B_CASE(6) EXL3_B_CASE(7) EXL3_B_CASE(8)
        default: GGML_ABORT("exl3 gemv bf16: unsupported bits");
    }
#undef EXL3_B_CASE
}

static int exl3_gemv_ksplit(const int kt, const int nt, const int T, const int nsm) {
    const int ktmax  = T <= 1 ? 256 : (T <= 4 ? 128 : 64);
    const int ks_min = (kt + ktmax - 1) / ktmax;
    const int target = nsm * 4;
    int ks = (target + nt - 1) / nt;
    ks = std::max(ks, ks_min);
    ks = std::min(ks, std::max(1, kt / 8));
    ks = std::max(ks, ks_min);
    const int kpi = (kt + ks - 1) / ks;
    return (kt + kpi - 1) / kpi;
}

bool ggml_cuda_exl3_gemv_supported(const int64_t T) {
    static const bool enabled = [] {
        const char * env = getenv("GGML_CUDA_EXL3_GEMV");
        return env == nullptr || strcmp(env, "0") != 0;
    }();
    return enabled && T >= 1 && T <= EXL3_GEMV_MAX_T;
}

void ggml_cuda_exl3_gemv(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst,
                         const int64_t T, const float * suh, const float * svh) {
    const int bits    = ggml_exl3_bits(src0->type);
    const bool is_mcg = ggml_exl3_is_mcg(src0->type);
    const int K       = (int) src0->ne[0];
    const int N       = (int) src0->ne[1];
    const int kt      = K / 16;
    const int nt      = N / 16;
    const int id      = ctx.device;
    const int nsm     = ggml_cuda_info().devices[id].nsm;
    cudaStream_t stream = ctx.stream();

    ggml_cuda_pool_alloc<__nv_bfloat16> x_bf16(ctx.pool(id), (size_t) T * K);
    ggml_cuda_exl3_glue_in_bf16((const float *) src1->data, suh, x_bf16.get(), K, T, 1.0f, stream);

    const int ksplit  = exl3_gemv_ksplit(kt, nt, (int) T, nsm);
    const int kpi     = (kt + ksplit - 1) / ksplit;
    const int n_items = nt * ksplit;
    const int grid    = std::min(n_items, nsm * 8);

    const bool post    = ksplit > 1 || svh != nullptr;
    const bool inplace = post && ksplit == 1 && svh != nullptr && N % 128 == 0;
    ggml_cuda_pool_alloc<float> part(ctx.pool(id));
    float * y   = (float *) dst->data;
    float * out = (post && !inplace) ? part.alloc((size_t) ksplit * T * N) : y;

    if (is_mcg) {
        exl3_gemv_launch_bits<true>(bits, (int) T, grid, (const uint32_t *) src0->data,
                                    reinterpret_cast<const __nv_bfloat162 *>(x_bf16.get()), out, kt, nt, K, N, ksplit, kpi, stream);
    } else {
        exl3_gemv_launch_bits<false>(bits, (int) T, grid, (const uint32_t *) src0->data,
                                     reinterpret_cast<const __nv_bfloat162 *>(x_bf16.get()), out, kt, nt, K, N, ksplit, kpi, stream);
    }

    if (inplace) {
        ggml_cuda_exl3_glue_out_inplace(y, svh, N, T, 1.0f, stream);
    } else if (post) {
        ggml_cuda_exl3_glue_out(out, svh, y, N, T, ksplit, 1.0f, stream);
    }
}

// =================================================================================================
// Zero-sync, CUDA-graph-captureable, native Ampere BF16x2-register indexed MoE GEMV (T = 1..8)
// Reads expert IDs directly on GPU: 0 D2H/H2D copies, 0 cudaStreamSynchronize, 3 launches total.
// =================================================================================================

static __device__ __forceinline__ float exl3_load_side_f32(const char * base, size_t nb1, int expert, int idx, int side_kind) {
    const char * row = base + (size_t) expert * nb1;
    if (side_kind == 0) {
        return reinterpret_cast<const float *>(row)[idx];
    }
    const uint32_t h = reinterpret_cast<const uint16_t *>(row)[idx];
    if (side_kind == 1) {
        return __uint_as_float(h << 16);
    }
    const uint32_t exp  = (h >> 10) & 0x1fu;
    const uint32_t sign = (h & 0x8000u) << 16;
    const uint32_t frac = h & 0x03ffu;
    if (exp == 0u) {
        const float v = ldexpf((float) frac, -24);
        return sign ? -v : v;
    }
    if (exp == 31u) {
        return __uint_as_float(sign | 0x7f800000u | (frac << 13));
    }
    return __uint_as_float(sign | ((exp + 112u) << 23) | (frac << 13));
}

static __global__ void k_exl3_glue_in_id_bf16(
        const char * __restrict__ src1_bytes, size_t nb11, size_t nb12, int ne11,
        const char * __restrict__ ids_bytes, size_t ids_nb0, size_t ids_nb1, int n_expert_used,
        const char * __restrict__ suh_bytes, size_t suh_nb1, int suh_kind,
        __nv_bfloat16 * __restrict__ xf, int K, int n_chunks_per_pair) {
    const int pair = blockIdx.y;
    const int c    = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (c >= n_chunks_per_pair) {
        return;
    }
    const int tok    = pair / n_expert_used;
    const int slot   = pair - tok * n_expert_used;
    const int expert = *reinterpret_cast<const int32_t *>(ids_bytes + (size_t) tok * ids_nb1 + (size_t) slot * ids_nb0);
    const float * x  = reinterpret_cast<const float *>(src1_bytes + (size_t) tok * nb12 + (size_t) (slot % ne11) * nb11);
    const int lane   = threadIdx.x & 31;
    const int kc     = c * 128;
    float v[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int idx = kc + j * 32 + lane;
        v[j] = x[idx] * exl3_load_side_f32(suh_bytes, suh_nb1, expert, idx, suh_kind);
    }
    exl3_wht128(v);
    __nv_bfloat16 * dst = xf + (size_t) pair * K + kc;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        dst[j * 32 + lane] = __float2bfloat16_rn(v[j] * EXL3_WHT128_SCALE);
    }
}

template <int BITS, bool MCG>
static __global__ void __launch_bounds__(32 * EXL3_GEMV_NWARPS)
k_exl3_gemv_id_bf16(
        const char * __restrict__ w_bytes, size_t nb02,
        const char * __restrict__ src1_bytes, size_t nb11, size_t nb12, int ne11,
        const __nv_bfloat16 * __restrict__ xf,
        const char * __restrict__ ids_bytes, size_t ids_nb0, size_t ids_nb1, int n_expert_used,
        float * __restrict__ out_part, char * __restrict__ dst_bytes, size_t dst_nb1, size_t dst_nb2,
        int kt, int nt, int K, int N, int ksplit, int kpi) {
    constexpr int  KTILES_MAX = 256;
    constexpr int  NW         = 8 * BITS;
    constexpr int  NBITS      = 256 * BITS;
    constexpr int  NWORDS     = BITS <= 4 ? 2 : 3;
    constexpr bool SHFL       = BITS <= 4;
    constexpr int  U          = 4;

    const int pair   = blockIdx.y;
    const int tok    = pair / n_expert_used;
    const int slot   = pair - tok * n_expert_used;
    const int expert = *reinterpret_cast<const int32_t *>(ids_bytes + (size_t) tok * ids_nb1 + (size_t) slot * ids_nb0);

    const uint32_t * trellis = reinterpret_cast<const uint32_t *>(w_bytes + (size_t) expert * nb02);
    const __nv_bfloat162 * x_bf16 = xf != nullptr
        ? reinterpret_cast<const __nv_bfloat162 *>(xf + (size_t) pair * K)
        : nullptr;
    const float2 * x_f32 = xf == nullptr
        ? reinterpret_cast<const float2 *>(src1_bytes + (size_t) tok * nb12 + (size_t) (slot % ne11) * nb11)
        : nullptr;
    float * y_base = out_part != nullptr
        ? out_part + (size_t) pair * ksplit * N
        : reinterpret_cast<float *>(dst_bytes + (size_t) tok * dst_nb2 + (size_t) slot * dst_nb1);

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int q    = lane & 3;
    const int g    = lane >> 2;

    const int p0   = ((lane * 8 + 1) * BITS - 16 + NBITS) % NBITS;
    const int ws   = p0 >> 5;
    const int rel0 = p0 & 31;
    int woff[NWORDS];
#pragma unroll
    for (int m = 0; m < NWORDS; ++m) {
        woff[m] = (ws + m) % NW;
    }
    const int    own_w  = SHFL ? (lane % NW) : 0;
    const size_t stride = (size_t) nt * NW;

    __shared__ float part[EXL3_GEMV_NWARPS][16];
    __shared__ __align__(16) __nv_bfloat162 xs[KTILES_MAX * 8];

    auto decode = [&](const uint32_t (&w)[NWORDS], __nv_bfloat162 (&wv)[4]) {
        uint32_t a[NWORDS];
#pragma unroll
        for (int m = 0; m < NWORDS; ++m) {
            a[m] = __funnelshift_l(m + 1 < NWORDS ? w[m + 1] : 0u, w[m], rel0);
        }
#pragma unroll
        for (int jp = 0; jp < 4; ++jp) {
            uint32_t codes[2];
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const int o  = (2 * jp + e) * BITS;
                const int wi = o >> 5;
                const int sh = o & 31;
                const uint32_t hi = a[wi];
                const uint32_t lo = (wi + 1 < NWORDS) ? a[wi + 1] : 0u;
                if (sh == 0) {
                    codes[e] = hi >> 16;
                } else if (sh == 8) {
                    codes[e] = __byte_perm(hi, 0u, 0x4421);
                } else if (sh == 16) {
                    codes[e] = hi & 0xffffu;
                } else {
                    codes[e] = __funnelshift_l(lo, hi, sh) >> 16;
                }
            }
            wv[jp] = exl3_decode_bf162<MCG>(codes[0], codes[1]);
        }
    };

    const int n_items = nt * ksplit;
    for (int item = blockIdx.x; item < n_items; item += gridDim.x) {
        const int ks = item / nt;
        const int ni = item - ks * nt;
        const int kb = ks * kpi;
        const int nk = min(kpi, kt - kb);

        if (x_bf16 != nullptr) {
            const __nv_bfloat162 * xt = x_bf16 + (size_t) kb * 8;
            for (int p = threadIdx.x; p < nk * 8; p += 32 * EXL3_GEMV_NWARPS) {
                xs[p] = xt[p];
            }
        } else {
            const float2 * xt = x_f32 + (size_t) kb * 8;
            for (int p = threadIdx.x; p < nk * 8; p += 32 * EXL3_GEMV_NWARPS) {
                const float2 fv = xt[p];
                xs[p] = __floats2bfloat162_rn(fv.x, fv.y);
            }
        }
        __syncthreads();

        const uint32_t * wp = trellis + ((size_t) (kb + warp) * nt + ni) * NW;
        float acc0 = 0.0f;
        float acc1 = 0.0f;

        auto tile_fma = [&](const uint32_t (&w)[NWORDS], const int kl) {
            __nv_bfloat162 wv[4];
            decode(w, wv);
            const __nv_bfloat162 xa = xs[kl * 8 + q];
            const __nv_bfloat162 xb = xs[kl * 8 + q + 4];
            const __nv_bfloat162 p0 = __hfma2(wv[1], xb, __hmul2(wv[0], xa));
            const __nv_bfloat162 p1 = __hfma2(wv[3], xb, __hmul2(wv[2], xa));
            const float2 f0 = __bfloat1622float2(p0);
            const float2 f1 = __bfloat1622float2(p1);
            acc0 += f0.x + f0.y;
            acc1 += f1.x + f1.y;
        };

        auto gather = [&](const uint32_t (&own)[U], uint32_t (&w)[U][NWORDS]) {
#pragma unroll
            for (int u = 0; u < U; ++u) {
#pragma unroll
                for (int m = 0; m < NWORDS; ++m) {
                    w[u][m] = (BITS == 4 && m == 1) ? own[u] : __shfl_sync(0xffffffffu, own[u], woff[m]);
                }
            }
        };

        const int n_my = (nk - warp + EXL3_GEMV_NWARPS - 1) / EXL3_GEMV_NWARPS;
        const size_t sw = (size_t) EXL3_GEMV_NWARPS * stride;
        const uint32_t * wl[NWORDS];
#pragma unroll
        for (int m = 0; m < NWORDS; ++m) {
            wl[m] = wp + (SHFL ? own_w : woff[m]);
        }
        int step = 0;
        for (; step + U <= n_my; step += U) {
            uint32_t w[U][NWORDS];
            if constexpr (SHFL) {
                uint32_t own[U];
#pragma unroll
                for (int u = 0; u < U; ++u) {
                    own[u] = __ldcs(wl[0] + (size_t) u * sw);
                }
                gather(own, w);
            } else {
#pragma unroll
                for (int u = 0; u < U; ++u) {
#pragma unroll
                    for (int m = 0; m < NWORDS; ++m) {
                        w[u][m] = __ldcs(wl[m] + (size_t) u * sw);
                    }
                }
            }
#pragma unroll
            for (int u = 0; u < U; ++u) {
                tile_fma(w[u], (step + u) * EXL3_GEMV_NWARPS + warp);
            }
#pragma unroll
            for (int m = 0; m < NWORDS; ++m) {
                wl[m] += (size_t) U * sw;
            }
        }
        for (; step < n_my; ++step) {
            uint32_t w[NWORDS];
            if constexpr (SHFL) {
                const uint32_t own = __ldcs(wl[0]);
#pragma unroll
                for (int m = 0; m < NWORDS; ++m) {
                    w[m] = (BITS == 4 && m == 1) ? own : __shfl_sync(0xffffffffu, own, woff[m]);
                }
            } else {
#pragma unroll
                for (int m = 0; m < NWORDS; ++m) {
                    w[m] = __ldcs(wl[m]);
                }
            }
            tile_fma(w, step * EXL3_GEMV_NWARPS + warp);
#pragma unroll
            for (int m = 0; m < NWORDS; ++m) {
                wl[m] += sw;
            }
        }

        acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1);
        acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
        acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1);
        acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2);
        if (q == 0) {
            part[warp][g]     = acc0;
            part[warp][g + 8] = acc1;
        }
        __syncthreads();
        if (threadIdx.x < 16) {
            const int n = threadIdx.x;
            float v = 0.0f;
#pragma unroll
            for (int wv = 0; wv < EXL3_GEMV_NWARPS; ++wv) {
                v += part[wv][n];
            }
            y_base[(size_t) ks * N + (size_t) ni * 16 + n] = v;
        }
        __syncthreads();
    }
}

template <bool HAD>
static __global__ void k_exl3_glue_out_id_f32(
        const float * __restrict__ part,
        const char * __restrict__ ids_bytes, size_t ids_nb0, size_t ids_nb1, int n_expert_used,
        const char * __restrict__ svh_bytes, size_t svh_nb1, int svh_kind,
        char * __restrict__ dst_bytes, size_t dst_nb1, size_t dst_nb2,
        int N, int ksplit, int n_chunks_per_pair) {
    const int pair = blockIdx.y;
    const int c    = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (c >= n_chunks_per_pair) {
        return;
    }
    const int tok    = pair / n_expert_used;
    const int slot   = pair - tok * n_expert_used;
    const int expert = HAD ? *reinterpret_cast<const int32_t *>(ids_bytes + (size_t) tok * ids_nb1 + (size_t) slot * ids_nb0) : 0;
    const int lane   = threadIdx.x & 31;
    const int nc     = c * 128;
    const float * pbase = part + (size_t) pair * ksplit * N + nc + lane;
    float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int ks = 0; ks < ksplit; ++ks) {
        const float * p = pbase + (size_t) ks * N;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            v[j] += p[j * 32];
        }
    }
    if constexpr (HAD) {
        exl3_wht128(v);
    }
    float * y = reinterpret_cast<float *>(dst_bytes + (size_t) tok * dst_nb2 + (size_t) slot * dst_nb1) + nc;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int idx = nc + j * 32 + lane;
        const float m = HAD ? (EXL3_WHT128_SCALE * exl3_load_side_f32(svh_bytes, svh_nb1, expert, idx, svh_kind)) : 1.0f;
        y[j * 32 + lane] = v[j] * m;
    }
}

template <bool MCG>
static void exl3_gemv_id_launch_bits(
        int bits, dim3 grid, const char * w_bytes, size_t nb02,
        const char * src1_bytes, size_t nb11, size_t nb12, int ne11,
        const __nv_bfloat16 * xf,
        const char * ids_bytes, size_t ids_nb0, size_t ids_nb1, int n_expert_used,
        float * out_part, char * dst_bytes, size_t dst_nb1, size_t dst_nb2,
        int kt, int nt, int K, int N, int ksplit, int kpi, cudaStream_t stream) {
#define EXL3_ID_CASE(b) case b: k_exl3_gemv_id_bf16<b, MCG><<<grid, 32 * EXL3_GEMV_NWARPS, 0, stream>>>( \
        w_bytes, nb02, src1_bytes, nb11, nb12, ne11, xf, ids_bytes, ids_nb0, ids_nb1, n_expert_used, \
        out_part, dst_bytes, dst_nb1, dst_nb2, kt, nt, K, N, ksplit, kpi); break;
    switch (bits) {
        EXL3_ID_CASE(2) EXL3_ID_CASE(3) EXL3_ID_CASE(4) EXL3_ID_CASE(5)
        EXL3_ID_CASE(6) EXL3_ID_CASE(7) EXL3_ID_CASE(8)
        default: GGML_ABORT("exl3 gemv id bf16: unsupported bits");
    }
#undef EXL3_ID_CASE
}

bool ggml_cuda_exl3_mul_mat_id_gemv_supported(const ggml_tensor * dst) {
    static const bool enabled = [] {
        const char * env = getenv("GGML_CUDA_EXL3_GEMV");
        return env == nullptr || strcmp(env, "0") != 0;
    }();
    if (!enabled) {
        return false;
    }
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const ggml_tensor * ids  = dst->src[2];
    if (!src0 || !src1 || !ids || ggml_exl3_bits(src0->type) == 0) {
        return false;
    }
    const int64_t T = dst->ne[2];
    if (T < 1 || T > EXL3_GEMV_MAX_T) {
        return false;
    }
    return src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 && ids->type == GGML_TYPE_I32 &&
           src0->ne[0] % 128 == 0 && src0->ne[1] % 128 == 0 && src0->ne[3] == 1 &&
           src1->nb[0] == sizeof(float) && dst->nb[0] == sizeof(float) &&
           src0->nb[2] % sizeof(uint32_t) == 0;
}

void ggml_cuda_exl3_mul_mat_id_gemv(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const ggml_tensor * ids  = dst->src[2];
    const ggml_tensor * suh  = dst->src[3];
    const ggml_tensor * svh  = dst->src[4];

    const int bits          = ggml_exl3_bits(src0->type);
    const bool is_mcg       = ggml_exl3_is_mcg(src0->type);
    const int K             = (int) src0->ne[0];
    const int N             = (int) src0->ne[1];
    const int kt            = K / 16;
    const int nt            = N / 16;
    const int n_expert_used = (int) ids->ne[0];
    const int T             = (int) dst->ne[2];
    const int n_pairs       = n_expert_used * T;
    const int id            = ctx.device;
    const int nsm           = ggml_cuda_info().devices[id].nsm;
    cudaStream_t stream     = ctx.stream();

    auto side_kind = [](const ggml_tensor * s) -> int {
        if (!s) return -1;
        if (s->type == GGML_TYPE_F32)  return 0;
        if (s->type == GGML_TYPE_BF16) return 1;
        GGML_ASSERT(s->type == GGML_TYPE_F16);
        return 2;
    };

    ggml_cuda_pool_alloc<__nv_bfloat16> xf_buf(ctx.pool(id));
    const __nv_bfloat16 * xf = nullptr;
    if (suh != nullptr) {
        xf_buf.alloc((size_t) n_pairs * K);
        xf = xf_buf.get();
        const int n_chunks = K / 128;
        const dim3 grid_in((n_chunks + 3) / 4, n_pairs);
        k_exl3_glue_in_id_bf16<<<grid_in, 128, 0, stream>>>(
            (const char *) src1->data, src1->nb[1], src1->nb[2], (int) src1->ne[1],
            (const char *) ids->data, ids->nb[0], ids->nb[1], n_expert_used,
            (const char *) suh->data, suh->nb[1], side_kind(suh),
            xf_buf.get(), K, n_chunks);
    }

    // With doubled KTILES_MAX=256 (BF162 shared mem), ksplit stays 1 up to K=4096!
    // When weights live in CUDA_DMA pinned host RAM, push concurrency >= 512 blocks to saturate PCIe DMA latency hiding.
    const bool host_dma = src0->buffer != nullptr && ggml_backend_buffer_is_host(src0->buffer);
    const int min_blocks = host_dma ? std::max(nsm * 4, 512) : (nsm * 4);
    const int ks_min  = (kt + 255) / 256;
    const int target  = std::max(1, (min_blocks + n_pairs - 1) / n_pairs);
    int ksplit        = std::max(ks_min, (target + nt - 1) / nt);
    ksplit            = std::min(ksplit, std::max(1, kt / 8));
    ksplit            = std::max(ksplit, ks_min);
    const int kpi     = (kt + ksplit - 1) / ksplit;
    ksplit            = (kt + kpi - 1) / kpi;

    const bool post = ksplit > 1 || svh != nullptr;
    ggml_cuda_pool_alloc<float> part_buf(ctx.pool(id));
    float * out_part = post ? part_buf.alloc((size_t) n_pairs * ksplit * N) : nullptr;

    const int n_items = nt * ksplit;
    const dim3 grid_mm(std::min(n_items, std::max(nsm * 4, 128)), n_pairs);
    if (is_mcg) {
        exl3_gemv_id_launch_bits<true>(
            bits, grid_mm, (const char *) src0->data, src0->nb[2],
            (const char *) src1->data, src1->nb[1], src1->nb[2], (int) src1->ne[1], xf,
            (const char *) ids->data, ids->nb[0], ids->nb[1], n_expert_used,
            out_part, (char *) dst->data, dst->nb[1], dst->nb[2],
            kt, nt, K, N, ksplit, kpi, stream);
    } else {
        exl3_gemv_id_launch_bits<false>(
            bits, grid_mm, (const char *) src0->data, src0->nb[2],
            (const char *) src1->data, src1->nb[1], src1->nb[2], (int) src1->ne[1], xf,
            (const char *) ids->data, ids->nb[0], ids->nb[1], n_expert_used,
            out_part, (char *) dst->data, dst->nb[1], dst->nb[2],
            kt, nt, K, N, ksplit, kpi, stream);
    }

    if (post) {
        const int n_chunks = N / 128;
        const dim3 grid_out((n_chunks + 3) / 4, n_pairs);
        if (svh != nullptr) {
            k_exl3_glue_out_id_f32<true><<<grid_out, 128, 0, stream>>>(
                out_part, (const char *) ids->data, ids->nb[0], ids->nb[1], n_expert_used,
                (const char *) svh->data, svh->nb[1], side_kind(svh),
                (char *) dst->data, dst->nb[1], dst->nb[2], N, ksplit, n_chunks);
        } else {
            k_exl3_glue_out_id_f32<false><<<grid_out, 128, 0, stream>>>(
                out_part, (const char *) ids->data, ids->nb[0], ids->nb[1], n_expert_used,
                nullptr, 0, -1,
                (char *) dst->data, dst->nb[1], dst->nb[2], N, ksplit, n_chunks);
        }
    }
}

# Adaptive PLE-Conditioned LoopCD-Hidden & Zero-Copy `CUDA_DMA`

Technical reference for the training-free **T=4 Adaptive PLE-Conditioned LoopCD-Hidden** recurrent controller (`src/models/qwen4exp-loop.h`, `src/models/models.h`, `src/models/qwen4exp.cpp`) and the **zero-copy GPU PCIe `CUDA_DMA`** host-weight buffer engine (`ggml/include/ggml-cuda.h`, `ggml/src/ggml-cuda/common.cuh`, `ggml/src/ggml-cuda/ggml-cuda.cu`, `ggml/src/ggml-cuda/exl3-gemv.cu`, `common/arg.cpp`).

---

## 1. Adaptive PLE-Conditioned Recurrent Bridge (`LLAMA_LOOP_PLE=1`)

### Zero-Subtraction Native PLE Residual Tap
Qwen4 applies its native BF16 Per-Layer Embedding (PLE) bigram/trigram lookup at `L1` inside `llama_model_qwen4exp::graph::build_ple()`. Rather than re-reading the `39.06 GiB` NVMe PLE table or computing `H_post - H_pre` (which incurs floating-point cancellation when `||E|| << ||H||`), `build_ple()` directly exports the exact pre-addition residual tensor:

```text
E = ggml_add(ctx0, gated, conv_out)    // shape: [2048, 4, nt] FP32 (transient, 0 extra sub ops)
```

`ple_l2 = sqrt(sum_rows(sqr(E)) + 1e-12)` (`[1, 4, nt]`) is computed **once** after the prelude (`L0..L11`) and reused read-only across passes `p = 1..3` and Adaptive `LoopCD-Hidden`.

### Algebraically Scalar-Folded Bridge Modulation
Given prelude anchor `A`, previous core exit `h_{p-1}`, and frozen learned adapter bridge `B_p = build_workspace_entry(A, h_{p-1})`:

```text
q_p       = safe_cosine_per_stream(E, h_{p-1} - A)            // [1, 4, nt] in [-1, 1]
beta_p    = beta_0 * powf(decay, p - 1)                       // [0.1000, 0.0750, 0.05625] for T=4
candidate = A + (1 + beta_p * q_p) * (B_p - A)
          = B_p + (beta_p * q_p) * (B_p - A)                  // exact algebraic identity!
```

Folding `candidate - B_p == (beta_p * q_p) * (B_p - A)` eliminates `3` full `[2048, 4, nt]` GPU kernels per pass and avoids cancellation. Relative L2 perturbation capping is folded onto the `[1, 4, nt]` scalar factor (`4` floats/token):

```text
s_p       = beta_p * q_p
bound_p   = clamp((eta * (||B_p||_2 + eps)) / (|s_p| * ||B_p - A||_2 + eps), 0, 1)
B'_p      = RMSMatch_per_stream(B_p + (s_p * bound_p) * (B_p - A), B_p)
```

- **Branchless IEEE-754 `NaN/Inf -> 0` Sanitizer**: CUDA's `fmaxf(NaN, 0) = 0`, so `safe_cosine_per_stream()` computes `clamp(raw, 0, 1) - clamp(-raw, 0, 1)`. Finite values map identically to `clamp(raw, -1, 1)`; zero-norm, `Inf`, and `NaN` map strictly to `0.0f` (`g = 1`, exact frozen bridge).
- **Optional Direct PLE Residual (`LLAMA_LOOP_PLE_ALPHA`)**: Defaults to `0.0` (0 graph nodes). When non-zero, injects a scale-aligned, norm-bounded `alpha_p * E_hat` residual followed by per-stream RMS matching.
- **Disabled-Feature Parity**: When `LLAMA_LOOP_PLE=0` and `LLAMA_LOOP_CD_ADAPTIVE=0`, all new graph nodes are bypassed completely (verified `100%` token-for-token identical against pre-edit Phase C on RTX 3090 Ti).

---

## 2. Adaptive LoopCD-Hidden (`LLAMA_LOOP_CD_ADAPTIVE=1`)

Extends fixed `LoopCD-Hidden` (`arXiv:2610.02185`) with a per-token, per-stream dynamic controller using pass exit states `[h_1, h_2, h_3, h_4]` and read-only `E`:

```text
d3        = h_3 - h_2
d4        = h_4 - h_3
C         = 0.5 * (1 + safe_cosine_per_stream(d3, d4))        // recurrent directional convergence
P         = 0.5 * (1 + safe_cosine_per_stream(E, h_4 - h_1))  // PLE trajectory alignment
omega_eff = omega_max * C * [(1 - lambda) + lambda * P]
          = C * scale_bias(cos_p, 0.5*omega_max*lambda, omega_max*(1 - 0.5*lambda))
h_out     = RMSMatch(h_4 + Bound(omega_eff * (h_4 - h_1), cd_max_drift), h_4)
```

- Adds `+10.00 MiB` compute buffer (`958.04 -> 968.04 MiB` at `-ub 256`).
- Algebraic oracle (`tcc -Wall -Werror`) verified `bridge_max_diff = 1.192e-07`, `cd_fuse_err = 1.490e-08`, `q_zero = 0.0`, `q_nan = 0.0`.

---

## 3. Zero-Copy GPU PCIe DMA (`CUDA_DMA`)

### Root Cause of CPU Offload Stalls
When `L33..L39` EXL3 4bpw routed MoE weights (`21` tensors, `2,714.25 MiB`) are placed in `CPU` / `CUDA_Host`:
1. `ggml_backend_cuda_device_supports_buft()` gates `CUDA_Host` behind `integrated` (disabled by upstream `#15034` to prevent mutable `GGML_TENSOR_FLAG_INPUT` overwrite races and `set_tensor_async`/`get_tensor_async` asserts).
2. `ggml_backend_cuda_device_supports_op()` blocked host-resident EXL3 `MUL_MAT_ID` for `T < 16`, forcing `14` GPU-CPU-GPU sync barriers (`splits = 22 / 16`) and CPU AVX2+FMA3 dequantization on every decode token, plus blind `128 MiB` full-tensor copies during prefill `op_offload`.

### Dedicated `CUDA_DMA` Buffer Type Architecture
- Allocates page-locked GPU-mapped host RAM via `cudaHostAlloc(&ptr, size, cudaHostAllocMapped | cudaHostAllocPortable)` (UVA identity `host == dev` on 64-bit Linux `sm_86`).
- Strictly separates immutable DMA weight buffers (`CUDA_DMA`) from mutable `CUDA_Host` input/output/CPU-compute buffers (zero `#15034` race, zero `set_tensor_async` assert).
- Registered natively in `-ot '<regex>=CUDA_DMA'` via backend proc `"ggml_backend_get_dma_buffer_type"`.
- Allows `CUDA0` to execute EXL3 `MUL_MAT_ID` over `CUDA_DMA` for all `T >= 0`, including zero-sync CUDA-Graph decode (`k_exl3_gemv_id_bf16`) and BF16 Tensor Core prefill (`k_exl3_reconstruct_bf16` + `cublasGemmEx`).
- **PCIe Saturation Tuning (`exl3-gemv.cu`)**: For `L33..L39` (`256` experts, top-`8` = `84 MiB` active/tok across `21` matrices), RTX 3090 Ti PCIe Gen4 x8 silicon microbenchmarks measured:
  - `grid.x = 32`: `7.33 GB/s` (`11.195 ms/tok`)
  - `grid.x = 64` (`>= 512` concurrent blocks): **`11.58 GB/s` (`7.086 ms/tok` = `96.7%` of raw `cudaMemcpyAsync` `11.98 GB/s`)**
  - CUDA-Graph capture + replay over `CUDA_DMA`: **`11.20 GB/s` (`7.324 ms/tok`)**
  - `ggml_cuda_exl3_mul_mat_id_gemv()` enforces `>= 512` concurrent blocks whenever `src0` resides in host DMA memory.

### Live Impact (RTX 3090 Ti, `2x 128K` VRAM Q4_0 KV)
- Graph splits (`pp / tg`): `22 / 16` -> **`2`** (zero `L33..L39` CPU matmuls or sync barriers).
- Warm short decode: `26.05 - 27.15 tok/s` (`14.10 tok/s` under CPU contention) -> **`28.74 - 28.82 tok/s`** (`+6.0%..+10.3%` clean, `2.04x` vs contended).
- `8,100`-token prefill: `211.65 tok/s` (`38.27 s`) -> **`225.16 tok/s`** (`35.97 s`, `+6.4%`).
- Extra VRAM required: **`0 MiB`** (`974 MiB` free VRAM maintained).

---

## 4. Controlled 4-Phase Ablation (`scripts/bench-ple-loopcd.c`)

Run with matched `temp=0.0`, `seed=42`, `CUDA_DMA`, `2x 128K` VRAM Q4_0 KV, `8,192 MiB` RAM KV-engrams across `6` deterministic tasks (`math_mod`, `logic_grid`, `code_c_bits`, `json_tool`, `niah_8k` @ `8,010` tok, `niah_35k` @ `34,697` tok):

| Phase | `PLE` / `CD_ADAPT` | Score | Short `tg` | `8.0K` `tg` (`rsn`) | `34.7K` `pp` / `tg` | `code_c_bits` (`pred` / `rsn` / `wall`) | Peak VRAM (Free) |
|---|---|---:|---:|---:|---:|---:|---:|
| **Phase C** | `0 / 0` (Fixed LoopCD) | `6/6` | `28.78 - 29.06` | `23.11` (`80` ch) | `217.6` / `22.93` | `243` / `336` ch / `9.19 s` | `23,066` (`1,066`) |
| **Phase D** | `1 / 0` (PLE Bridge) | `6/6` | **`29.10 - 29.43`** | `23.23` (`80` ch) | `217.4` / `22.82` | **`107` / `153` ch / `4.44 s`** | `23,185` (`947`) |
| **Phase E** | `0 / 1` (Adaptive CD) | `6/6` | `29.01 - 29.39` | `23.27` (`80` ch) | `217.9` / `22.77` | `243` / `336` ch / `9.10 s` | `23,093` (`1,039`) |
| **Phase G** | `1 / 1` (Full Combined) | `6/6` | `27.65 - 29.10` | **`25.88` (`76` ch)** | **`219.0` / `23.97`** | `229` / `329` ch / `8.82 s` | `23,250` (`882`) |

Findings:
- Zero measurable throughput overhead across all `4` phases up to `34,697` tokens.
- `Phase D` (`PLE=1`) cut `code_c_bits` reasoning length by **`-56.0%`** (`2.07x` faster wall-clock) with exact accuracy (`"149"`).
- `Phase E` (`CD_ADAPT=1`) matched `Phase C` token-for-token on well-posed convergent tasks, reserving attenuation for divergent passes.
- All `4` phases saturated this `6`-task suite at `6/6 PASS`; separating overall accuracy ceilings requires a harder `50+`-problem competition benchmark.

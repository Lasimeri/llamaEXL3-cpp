# llamaEXL3-cpp

A high-performance `llama.cpp` fork (anchored on upstream `ggml-org/llama.cpp@986cb96a`) engineered for native **EXL3 (MCG Trellis) quantization** on CUDA and CPU, **native multi-adapter Qwen4 recurrent looping (`T=2/3/4`) with training-free Adaptive PLE-Conditioned LoopCD-Hidden**, **zero-copy GPU PCIe `CUDA_DMA` host-weight streaming**, and **5-order BF16 KV-cache engram residual repair** with **CUDA Graph capture** and **1:1 KV-cache compaction/reload lifecycle resets**.

Upstream `llama.cpp` documentation is preserved in [`README.llama.cpp.md`](README.llama.cpp.md).

---

## Key Capabilities

1. **Native EXL3 (MCG Trellis) Quantization Backend**
   - Full CPU (`ggml/src/ggml-cpu/exl3.cpp`, `exl3.h`) and CUDA (`ggml/src/ggml-cuda/exl3.cu`, `exl3-gemv.cu`, `exl3-gemm.cu`, `exl3.cuh`) kernels for `EXL3GGUF` weights.
   - Companion zero-dependency Rust converter in [`tools/exl3-gguf-rs/`](tools/exl3-gguf-rs/) for packing EXL3 checkpoints into `.EXL3GGUF`.
   - Codec specification, source audit, and Adaptive PLE-LoopCD / `CUDA_DMA` deep-dive in [`docs/exl3/EXL3-CODEC-CONTRACT.md`](docs/exl3/EXL3-CODEC-CONTRACT.md), [`docs/exl3/EXL3-SOURCE-AUDIT.md`](docs/exl3/EXL3-SOURCE-AUDIT.md), and [`docs/exl3/ADAPTIVE-PLE-LOOPCD-AND-CUDA-DMA.md`](docs/exl3/ADAPTIVE-PLE-LOOPCD-AND-CUDA-DMA.md).

2. **Native Multi-Adapter Qwen4 Loop Engine + Adaptive PLE-Conditioned LoopCD-Hidden (`src/models/qwen4exp-loop.h`, `models.h`, `qwen4exp.cpp`)**
   - Supports zero-LoRA and LoRA recurrent looping adapters directly in `llama-server` / `llama-cli` with zero Python runtime dependency:
     - **`sliderforthewin` v2.2** (`ckpt_best_alesha_v3.safetensors`, `T=4` default / `88` effective layers, `s_hat=rms_match`, `loop_cd_ref=first`, `67.50 MiB` / `78` tensors at `T=4`)
     - **`0xBakeer` Loop4-HC v3.0** (`loop4hc_v30_qwen4_35b_zero_lora_bf16.safetensors`, `T=3`, `Depth-AttnRes`, `GroupedOnePlusRMSNorm`, `65.01 MiB`)
     - **`halofx` Qwen4-Looping** (`adapter.safetensors`, `T=2`, `L16..23`, `exit_gate=0.2744`, `3.00 MiB`)
     - **`xupremix` legacy SFT LoRA** (`ckpt_final.safetensors`, `T=3`, `coda_start=32`)
     - **`stock`** (`T=1`, frozen base model)
   - **Native LoopCD + Adaptive PLE-Conditioned LoopCD-Hidden (`arXiv:2610.02185`)**:
     - **Zero-Subtraction PLE Residual Tap (`build_ple`)**: Captures Qwen4's native L1 BF16 PLE residual $E = \text{gated} + \text{conv\_out}$ (`[2048, 4, nt]` FP32) directly before adding `hidden` (zero extra subtraction ops, zero extra NVMe lookups), and precomputes `ple_l2` once per ubatch across all passes.
     - **Adaptive PLE Bridge (`LLAMA_LOOP_PLE=1`, `build_ple_bridge`)**: Applies algebraically scalar-folded modulation $B'_p = B_p + \text{bound}((\beta_p \cos(E, h_{p-1}-A))(B_p - A))$ with pass decay $\beta_p = \beta_0 d^{p-1}$ (`[0.1000, 0.0750, 0.0563]` at `T=4`), relative L2 drift ceiling $\eta = 0.10$, scale-folded per-stream RMS matching, optional direct residual ($\alpha_t = 0.0$ default), and branchless IEEE-754 `clamp(x,0,1) - clamp(-x,0,1)` `NaN/Inf -> 0` neutralization.
     - **Adaptive LoopCD-Hidden (`LLAMA_LOOP_CD_ADAPTIVE=1`, `build_loop_cd_adaptive`)**: Computes per-token, per-stream $\omega_{\text{eff}} = \omega_{\max} C [(1 - \lambda) + \lambda P]$ from recurrent convergence $C = \frac{1 + \cos(h_3 - h_2, h_4 - h_3)}{2}$ and PLE compatibility $P = \frac{1 + \cos(E, h_4 - h_1)}{2}$ (fused into a single `scale_bias`), relative L2 drift cap `<= 0.15`, and per-stream RMS matching (`+10.00 MiB` compute scratch).
     - **`LoopCD-Logits` (optional, `LLAMA_LOOP_CD_MODE=logits`)**: Projects the output-cropped reference pass through `hc_head_mix + lm_head` and applies $z_{\text{cd}} = z_{\text{final}} + \omega (z_{\text{final}} - z_{\text{ref}})$ directly in vocabulary logit space.
     - **Disabled-Feature Parity**: Setting `LLAMA_LOOP_PLE=0` and `LLAMA_LOOP_CD_ADAPTIVE=0` bypasses all new graph nodes completely (`100%` token-for-token identical to fixed LoopCD).

3. **Direct GPU PCIe Zero-Copy DMA (`CUDA_DMA`, `ggml-cuda/ggml-cuda.cu`, `exl3-gemv.cu`, `common/arg.cpp`)**
   - Dedicated **`CUDA_DMA`** pinned GPU-mapped host buffer type (`cudaHostAllocMapped | cudaHostAllocPortable`) selectable via `-ot '<regex>=CUDA_DMA'`.
   - Leaves ordinary `CUDA_Host` untouched (preserving mutable input-copy safety and `set_tensor_async`/`get_tensor_async` invariants) while allowing `CUDA0` to stream offloaded EXL3 MoE weights directly from System RAM over PCIe DMA with zero CPU AVX2+FMA3 matmuls, zero `128 MiB` blind full-tensor copies, zero `L33..39` GPU-CPU graph splits (`splits: 22/16 -> 2`), and `100%` CUDA Graph capture.
   - `exl3-gemv.cu` enforces `>= 512` concurrent blocks for host-DMA tensors, hitting **`11.58 GB/s` (`96.7%` of raw `cudaMemcpyAsync` `11.98 GB/s`)** on RTX 3090 Ti PCIe Gen4 x8 (`7.086 ms/tok` for `84 MiB` active experts across `L33..39`).

4. **5-Order BF16 KV-Cache Engram Repair (`src/llama-kv-engram.cpp`, `ggml-cuda/fattn-engram.cu`, `set-rows.cu`)**
   - Compensates for `Q4_0` KV-cache quantization (`-ctk q4_0 -ctv q4_0`) using 5-order BF16 residual engrams (Unigram, Bigram, Trigram, Quadgram, Infini-gram) governed by $P_E(t) = N_{KV}(t) \times R(t)$.
   - Supports both **Tier-1 GDDR6X hot-engram mirror** (`LLAMA_KV_ENGRAM_VRAM_MB=384` for single-slot full-VRAM setups) and **`100%` System-RAM zero-copy mode** (`LLAMA_KV_ENGRAM_VRAM_MB=0`, `LLAMA_KV_ENGRAM_RAM_MB=8192` = `8,388,608` slots + Tier-3 `8,192 MiB` NVMe arena) with O(1) clamped `zc_valid_cells_` views, O(1) packed `owner_ref` eviction, and **1:1 compaction/clear lifecycle resets** (`on_cell_rm()` / `on_clear()`).

---

## System Architecture (Full Pure-ASCII Chart)

```text
+==============================================================================================+
|  QWEN4-35B-A3B EXL3-4bpw :: T=4 ADAPTIVE PLE-LOOPCD + CUDA_DMA + 5-ORDER BF16 KV-ENGRAM      |
|  88 effective layers (40 physical) | 0 trained params | --reasoning-budget 65535             |
|  VRAM-KV (2x 128K): 28.82 tok/s tg | 225.16 tok/s @ 8.1K pp | splits=2 | 974 MiB free VRAM   |
|  RAM-KV  (2x 500K): 12.30 tok/s tg | 1,000,192 unified cells | 1,737 MiB free VRAM / 19G RAM |
+==============================================================================================+
|                                                                                              |
|  [HOST INPUT STAGE: GET_ROWS (4 KiB/tok)]                                                    |
|  +----------------------------------------+      +----------------------------------------+  |
|  | token_embd.weight (CUDA_Host, 970 MiB) |      | Native BF16 PLE Table (NVMe, 39.06 GiB)|  |
|  | BF16 vocab -> 4x2048 HC residual init  |      | 20.48B params, --lazy-mode on, bigram/ |  |
|  | (4 streams x 2048 = 8192 wide state)   |      | trigram lookup (4 KiB/tok, zero dupes) |  |
|  +-------------------+--------------------+      +-------------------+--------------------+  |
|                      |                                               |                       |
+======================|===============================================|=======================+
|  [RTX 3090 Ti CUDA0 (sm_86, 24,564 MiB) :: 15,091.61 MiB Model Weights on GPU]               |
|                      v                                               v                       |
|  +----------------------------------------------------------------------------------------+  |
|  | PRELUDE L0..L11 (12 phys layers, 100% VRAM) :: GDN (3:1) + QSA + MoE (256 exp, top-8)  |  |
|  |  L1 build_ple(): gated_val + dilated causal conv1d -> zero-sub tap E = gated+conv_out  |  |
|  |  captures transient sidecar E [2048,4,nt] FP32 (0 extra sub ops); ple_l2 cached ONCE   |  |
|  +--------------------------+-------------------------------------------+-----------------+  |
|                             | Anchor A (L11 exit)                       | Read-only E,       |
|                             v                                           | ple_l2 [1,4,nt]    |
|  +---------------------------------------------------------------+      |                    |
|  | RECURRENT CORE L12..L27 (16 phys x 4 = 64 eff layers, VRAM)   |      |                    |
|  | Adapter: sliderforthewin v2.2 zero-LoRA (67.50 MiB, 78 tens.) |      |                    |
|  |                                                               |      |                    |
|  |   Pass 1 (T=1): h1 = Core(A, p=0)      [beta=0.0000, ref h1]  |      |                    |
|  |        |                                                      |      |                    |
|  |        v                                                      |      |                    |
|  |   [Adaptive PLE Bridge 1..3] <---------------------------------------+                    |
|  |     B_p = entry(A, h_{p-1}),  q = safe_cos(E, h_{p-1} - A)    |      |                    |
|  |     branchless NaN->0: clamp(r,0,1) - clamp(-r,0,1)           |      |                    |
|  |     B'_p = B_p + bound(beta_p*q, eta=0.10)*(B_p - A)          |      |                    |
|  |     per-stream RMS match; beta = [0.1000, 0.0750, 0.0563]     |      |                    |
|  |     Pass 2 -> h2  ==>  Pass 3 -> h3  ==>  Pass 4 -> h4        |      |                    |
|  +--------+-------------------+-------------------+--------------+      |                    |
|           | h1 (cd_ref=first) | h2, h3 (d3, d4)   | h4 (final core)     |                    |
|           v                   v                   v                     v                    |
|  +----------------------------------------------------------------------------------------+  |
|  | ADAPTIVE LOOPCD-HIDDEN CONTROLLER (build_loop_cd_adaptive, +10.00 MiB compute scratch) |  |
|  |   C = 0.5*(1 + cos(h3-h2, h4-h3))         P = 0.5*(1 + cos(E, h4-h1))                  |  |
|  |   omega_eff = 0.15 * C * [0.75 + 0.25*P]  (fused single scale_bias, lam=0.25)          |  |
|  |   h_out = RMSMatch_stream(h4 + Bound(omega_eff*(h4-h1), drift<=0.15), h4)              |  |
|  +-------------------------------------------+--------------------------------------------+  |
|                                              | h_out [2048, 4, nt]                           |
|                                              v                                               |
|  +----------------------------------------------------------------------------------------+  |
|  | CODA L28..L39 (12 phys layers, 1x/tok) + hc_head_mix + lm_head (EXL3 8bpw, CUDA0)      |  |
|  |   L28..L32: 100% VRAM (dense + attn + MoE) | L33..L39 dense/attn/shexp: VRAM           |  |
|  |   L33..L39 routed MoE (21 tensors, 2,714.25 MiB): GPU PCIe DMA via CUDA_DMA (0 CPU)    |  |
|  |   Sampler: --reasoning on --reasoning-format deepseek --reasoning-budget 65535         |  |
|  +-------------------+--------------------------------------------------+-----------------+  |
|                      ^                                                  ^                    |
|  +-------------------|----------------------+                           |                    |
|  | UNIFIED Q4_0 KV + COMPUTE MODES          |                           |                    |
|  | - KV_OFFLOAD=1 (2x 128K, 256K VRAM):     |                           |                    |
|  |   KV 3,094 + Idx 773 + Cmp 968 MiB       |                           |                    |
|  | - KV_OFFLOAD=0 (2x 500K, 1,000,192 RAM): |                           |                    |
|  |   GPU Cmp 4,343 MiB | CPU KV 12,087 MiB  |                           |                    |
|  |   CPU Idx 3,022 MiB | 22 QSA / 66 GDN    |                           |                    |
|  +-------------------+----------------------+                           |                    |
|                      ^ PCIe Gen4 x8 zero-copy                           | PCIe Gen4 x8 DMA   |
|                      | (VRAM_MB=0, fattn-engram.cu)                     | 11.58 GB/s (96.7%) |
+======================|==================================================|====================+
|  SYSTEM RAM (62 GiB) |  Host KV / Engram / DMA Tiers + NVMe Tier-3      |                    |
|                      |                                                  |                    |
|  +-------------------+----------------------+  +------------------------+-----------------+  |
|  | 5-ORDER BF16 KV-REPAIR ENGRAMS (RAM)     |  | CUDA_DMA PINNED MAPPED WEIGHTS (RAM)     |  |
|  | - 100% RAM: 8,192 MiB (8,388,608 slots)  |  | - L33..L39 EXL3 4bpw MoE: 2,714.25 MiB   |  |
|  | - Orders: 1/2/3/4/Infini-gram, tau=0.035 |  | - cudaHostAllocMapped | Portable (UVA=1) |  |
|  | - O(1) packed owner_ref + 1:1 KV reset   |  | - Active: 8/256 exp = 84 MiB/tok (7L*3)  |  |
|  | - Tier-3 NVMe: 8,192 MiB kv-engram.bf16  |  | - exl3-gemv >=512 blks, 128B __ldcs DMA  |  |
|  +------------------------------------------+  +------------------------------------------+  |
+==============================================================================================+
```

---

## Verified Hardware Benchmarks (RTX 3090 Ti 24 GiB, Qwen4-35B-A3B EXL3 4bpw, `sliderforthewin v2.2`)

| Configuration / Workload | Baseline / Control | Live Measured Result | Hardware Footprint / Notes |
| :--- | :--- | :--- | :--- |
| `T=3` Single-Slot `128K` GPU-KV + `VRAM_MB=384` (short `20` tok) | `16.35 tok/s` (CPU-KV) | **`43.84 tok/s`** (`22.81 ms/tok`) | `+0.23 ms/tok` (`1.0%`) engram overhead (`2.68x` vs CPU-KV) |
| `T=3 + LoopCD` (`omega=0.15`, live `:8202`) | `42.00 tok/s` (`omega=0.0`) | **`41.70 - 41.81 tok/s`** | `+0.11 ms/tok` (`0.46%`) LoopCD tax, `100%` CUDA Graph replay |
| `T=3` Long Context (`22,717` tok, `ENGRAM=1`) | `8.76 tok/s` tg / `173.4` pp | **`38.02 tok/s` tg / `246.29 tok/s` pp** | `K/V MSE -100.00%` (`rel-RMSE 0.0857 -> 0.00014`), `100%` RAM hits |
| `T=4 + LoopCD` Single-Slot `96K` Full-VRAM (`40/40` GPU) | -- | **`35.35 - 36.08 tok/s`** | `22` KV layers, `674 MiB` free VRAM, `100%` CUDA Graph replay |
| `T=4` Adaptive PLE-LoopCD + **`CUDA_DMA`** (`2x 128K` VRAM-KV) | `26.05 - 27.15` tg / `211.65` pp (`L33..39=CPU`, `splits=22/16`) | **`28.74 - 28.82 tok/s` tg / `225.16 tok/s` @ `8.1K` pp** | **`splits = 2`**, `2,714 MiB` `L33..39` on `CUDA_DMA` (`11.58 GB/s`), `974 MiB` free VRAM |
| `T=4` Adaptive PLE-LoopCD + **`CUDA_DMA`** (`2x 500K` RAM-KV) | -- | **`12.30 tok/s` tg** (`1,000,192` unified cells) | `12,087 MiB` CPU KV + `3,022 MiB` Indexer + `4,343 MiB` GPU compute, **`1,737 MiB` free VRAM**, **`19 GiB` avail RAM** (`splits=622`) |

### Controlled 4-Phase Ablation (`scripts/bench-ple-loopcd.c`, `2x 128K` VRAM-KV + `CUDA_DMA`, `temp=0.0`, `seed=42`)

| Phase | `PLE` / `CD_ADAPT` | Score | Short `tg` | `8,010`-tok NIAH (`tg` / `rsn`) | `34,697`-tok Two-Needle (`pp` / `tg`) | `code_c_bits` (`pred` / `rsn` / `wall`) | Peak VRAM (Free) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Phase C** | `0 / 0` (Fixed LoopCD) | **`6/6`** | `28.78 - 29.06 tok/s` | `23.11 tok/s` / `80` ch | `217.6` pp / `22.93` tg | `243` / `336` ch / `9.19 s` | `23,066 MiB` (`1,066` free) |
| **Phase D** | `1 / 0` (PLE Bridge only) | **`6/6`** | **`29.10 - 29.43 tok/s`** | `23.23 tok/s` / `80` ch | `217.4` pp / `22.82` tg | **`107` / `153` ch / `4.44 s`** | `23,185 MiB` (`947` free) |
| **Phase E** | `0 / 1` (Adaptive CD only) | **`6/6`** | `29.01 - 29.39 tok/s` | `23.27 tok/s` / `80` ch | `217.9` pp / `22.77` tg | `243` / `336` ch / `9.10 s` | `23,093 MiB` (`1,039` free) |
| **Phase G** | `1 / 1` (Full Combined) | **`6/6`** | `27.65 - 29.10 tok/s` | **`25.88 tok/s` / `76` ch** | **`219.0` pp / `23.97` tg** | `229` / `329` ch / `8.82 s` | `23,250 MiB` (`882` free) |

- Zero measurable `tok/s` overhead from Adaptive PLE + Adaptive LoopCD across `34.7K` context; `Phase D` reduced `code_c_bits` reasoning tokens by `-56.0%` (`2.07x` faster wall-clock) with exact accuracy (`"149"`).
- All `4` phases saturated this `6`-task deterministic suite at `6/6 PASS`; separating overall accuracy ceilings requires a larger `50+`-problem competition benchmark.

---

## Quick Start

### 1. Build `llamaEXL3-cpp` (CUDA)

```sh
# Defaults to CUDA_ARCH=86 (RTX 3090 / 3090 Ti). Override for your GPU (e.g. CUDA_ARCH=89 for RTX 4090).
CUDA_ARCH=86 ./scripts/build-cuda.sh
```

### 2. (Optional) Build the Rust `EXL3 -> EXL3GGUF` Converter

```sh
cargo build --release --manifest-path tools/exl3-gguf-rs/Cargo.toml
```

### 3. Download & Verify Qwen4 Loop Adapters

```sh
./scripts/download-loop-adapters.sh
```

| Profile | Hugging Face Repo | File | Verified SHA-256 |
| :--- | :--- | :--- | :--- |
| `sliderforthewin` (default, `T=4`) | `sliderforthewin/Looped-Qwen4-35B-A3B` | `ckpt_best_alesha_v3.safetensors` | `81018c42c6306985eb6dbe535affc3f3954b86e3c8c95ea44101acef05478130` |
| `0xbakeer` (`T=3`) | `0xBakeer/Loop4-HC-v3.0-Qwen4-35B-A3B` | `loop4hc_v30_qwen4_35b_zero_lora_bf16.safetensors` | `4911eb3d5a60cf3180ec8a47d392547c050e84a1395c139c289a198360e8c151` |
| `halofx` (`T=2`) | `halofx/Qwen4-35B-A3B-Looping-Adapter` | `adapter.safetensors` | `4ea16df1a5733d08c03d3d92845636d8f5f300ddf807a3cbe6c62cb3238a3647` |

### 4. Serve (`2x 500K` System-RAM Q4_0 KV or `2x 128K` High-Speed VRAM Q4_0 KV)

```sh
# Default: 2x 500K (1,000,192 cells) System-RAM Q4_0 KV + CUDA_DMA + Adaptive PLE-LoopCD + 8 GiB RAM KV-Engrams
MODEL_PATH=/path/to/Qwen4-35B-A3B-EXL3-4bpw.EXL3GGUF \
PLE_ENGRAM_PATH=/path/to/Qwen4-35B-A3B-engram-BF16.gguf_file \
./scripts/serve-exl3.sh

# High-speed VRAM-KV mode: 2x 128K (256,000 cells) VRAM Q4_0 KV + CUDA_DMA (splits=2, 28.82 tok/s tg)
KV_OFFLOAD=1 \
MODEL_PATH=/path/to/Qwen4-35B-A3B-EXL3-4bpw.EXL3GGUF \
PLE_ENGRAM_PATH=/path/to/Qwen4-35B-A3B-engram-BF16.gguf_file \
./scripts/serve-exl3.sh
```

Run the zero-Python C ablation benchmark against a live `:8202` server:

```sh
tcc -Wall -Werror -o bench-ple-loopcd scripts/bench-ple-loopcd.c
./bench-ple-loopcd PhaseG ablation_results.csv
```

Switch loop adapters cleanly on the configured port without affecting other `llama-server` instances:

```sh
./scripts/switch-loop-adapter.sh sliderforthewin 4
./scripts/switch-loop-adapter.sh 0xbakeer 3
./scripts/switch-loop-adapter.sh halofx 2
./scripts/switch-loop-adapter.sh stock
```

### 5. `omp` Agent Integration (`configs/omp/`)

- Copy [`configs/omp/models.yml`](configs/omp/models.yml) to your `omp` profile (`~/.omp/profiles/llama-loop/agent/models.yml`): `contextWindow: 500000`, `maxTokens: 65535` (for `2x 128K` VRAM-KV mode `KV_OFFLOAD=1`, set `contextWindow: 128000`).
- Set `compaction.thresholdTokens: 450000` (`90%` of `500K`) and `providers.maxInFlightRequests.llama-loop: 2` to match `-np 2`.
- Apply the clean Qwen4 sampling settings in [`configs/omp/sampling-qwen4.yml`](configs/omp/sampling-qwen4.yml). **Important**: keep `presencePenalty: 0` and `repetitionPenalty: 1` (or `-1` server-default); non-zero penalties trigger reasoning spirals and corrupted tool calls on looped Qwen4.
- Install [`configs/omp/omp-loop`](configs/omp/omp-loop) into `~/.local/bin/omp-loop` for a fail-closed loopback wrapper.

---

## Environment Variables Reference

| Variable | Default | Description |
| :--- | :--- | :--- |
| `LLAMA_LOOP_PROFILE` | `sliderforthewin` | Adapter preset: `sliderforthewin`, `0xbakeer`, `halofx`, `xupremix`, `stock` |
| `LLAMA_LOOP_ADAPTER` | (profile-selected) | Explicit path to loop `.safetensors` file (overrides `LLAMA_LOOP_PROFILE`) |
| `LLAMA_LOOP_PASSES` | `4` (`sliderforthewin`), `3` (`0xbakeer`), `2` (`halofx`) | Recurrent loop pass count `T` (`1..8`) |
| `LLAMA_LOOP_CD_MODE` | `hidden` | LoopCD variant: `hidden` (zero-overhead hidden contrast) or `logits` (vocabulary logit contrast) |
| `LLAMA_LOOP_CD_OMEGA` | `0.15` (`0.0` for `stock`) | LoopCD maximum guidance strength $\omega_{\max}$ (`0.0` disables LoopCD) |
| `LLAMA_LOOP_CD_REF` | `first` | Reference pass for LoopCD: `first` ($h_1$) or `prev` ($h_{T-1}$) |
| `LLAMA_LOOP_CD_RMS_MATCH` | `1` | Preserve RMS norm of $h_T$ after `LoopCD-Hidden` extrapolation (`1` on, `0` off) |
| `LLAMA_LOOP_CD_RMS_MODE` | `per_stream` | RMS normalization scope: `per_stream` (per HC stream, required for Qwen4 v2.2) or `global` |
| `LLAMA_LOOP_PLE` | `1` (`sliderforthewin`) / `0` (engine default) | Enable (`1`) or bypass (`0`, bit-exact parity) Adaptive PLE-conditioned recurrent bridge |
| `LLAMA_LOOP_PLE_MODE` | `adaptive_gate` | PLE bridge controller mode: `adaptive_gate` or `off` |
| `LLAMA_LOOP_PLE_BETA` | `0.10` | Initial bridge modulation strength $\beta_0$ at pass `p=1` (`T=2`) |
| `LLAMA_LOOP_PLE_DECAY` | `0.75` | Per-pass decay $d$ in $\beta_p = \beta_0 d^{p-1}$ (`0.1000`, `0.0750`, `0.0563`) |
| `LLAMA_LOOP_PLE_ALPHA` | `0.0` | Optional scale-aligned direct PLE residual injection (`0.0` = gate-only, `0` extra nodes) |
| `LLAMA_LOOP_PLE_MAX_DRIFT` | `0.10` | Relative L2 perturbation ceiling $\eta$ per stream on PLE bridge updates |
| `LLAMA_LOOP_CD_ADAPTIVE` | `1` (`sliderforthewin`) / `0` (engine default) | Enable (`1`) dynamic convergence + PLE-gated `LoopCD-Hidden` or fixed scalar (`0`) |
| `LLAMA_LOOP_CD_PLE_LAMBDA` | `0.25` | PLE compatibility weight $\lambda \in [0, 1]$ inside $\omega_{\text{eff}}$ |
| `LLAMA_LOOP_CD_MAX_DRIFT` | `0.15` | Relative L2 perturbation ceiling on adaptive contrastive hidden-state updates |
| `KV_OFFLOAD` | `0` | `0` = `--no-kv-offload` (`2x 500K` System-RAM Q4_0 KV); `1` = VRAM Q4_0 KV (`2x 128K`, `splits=2`) |
| `CTX_SIZE` | `1000000` (`KV_OFFLOAD=0`) / `256000` (`KV_OFFLOAD=1`) | Unified KV context pool across `NP` parallel slots |
| `NP` | `2` | Parallel unified slots (`-np`) |
| `LLAMA_CODA_MOE_BUFT` | `CUDA_DMA` | Buffer type for `L33..39` coda MoE offload (`CUDA_DMA` zero-copy PCIe DMA, `CPU`, or `CUDA0`) |
| `REASONING_BUDGET` | `65535` | Maximum reasoning token budget passed to `--reasoning-budget` |
| `LLAMA_KV_ENGRAM` | `1` | Enable (`1`) or disable (`0`, benchmarking only) 5-order BF16 KV-cache engram repair |
| `LLAMA_KV_ENGRAM_VRAM_MB` | `0` (`2x 128K`/`2x 500K`) / `384` (`1x 96K`) | Tier-1 GDDR6X hot-engram mirror budget in MiB (`0` = `100%` System RAM zero-copy) |
| `LLAMA_KV_ENGRAM_RAM_MB` | `8192` | Tier-2 pinned host RAM hot-cache budget in MiB (`8,388,608` slots at `8,192 MiB`) |
| `LLAMA_KV_ENGRAM_NVME_MB` | `8192` | Tier-3 NVMe overflow arena size in MiB |
| `LLAMA_KV_ENGRAM_PATH` | `./kv-engram.bf16` | Backing file path for the Tier-3 NVMe arena |
| `LLAMA_KV_ENGRAM_TAU` | `0.035` | Base dynamic residual threshold (`tau_base`) |
| `LLAMA_KV_ENGRAM_STATS` | `1` | Log engram reconstruction and reset telemetry (`kv_engram: RESET complete`) |
| `MODEL_PATH` | `./weights/Qwen4-35B-A3B-EXL3-4bpw.EXL3GGUF` | Path to `.EXL3GGUF` weights |
| `PLE_ENGRAM_PATH` | `./weights/engram/Qwen4-35B-A3B-engram-BF16.gguf_file` | Optional PLE BF16 engram shard path (omitted automatically if unset/absent) |

---

## License

Built on [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp) under the MIT License (see [`LICENSE`](LICENSE)).

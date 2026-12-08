# llamaEXL3-cpp

A high-performance `llama.cpp` fork (anchored on upstream `ggml-org/llama.cpp@986cb96a`) engineered for native **EXL3 (MCG Trellis) quantization** on CUDA and CPU, **native multi-adapter Qwen4 recurrent looping (`T=2/3`)**, and **5-order BF16 KV-cache engram residual repair** with **CUDA Graph capture**, a **Tier-1 GDDR6X hot-engram mirror**, and **1:1 KV-cache compaction/reload lifecycle resets**.

Upstream `llama.cpp` documentation is preserved in [`README.llama.cpp.md`](README.llama.cpp.md).

---

## Key Capabilities

1. **Native EXL3 (MCG Trellis) Quantization Backend**
   - Full CPU (`ggml/src/ggml-cpu/exl3.cpp`, `exl3.h`) and CUDA (`ggml/src/ggml-cuda/exl3.cu`, `exl3-gemv.cu`, `exl3-gemm.cu`, `exl3.cuh`) kernels for `EXL3GGUF` weights.
   - Companion zero-dependency Rust converter in [`tools/exl3-gguf-rs/`](tools/exl3-gguf-rs/) for packing EXL3 checkpoints into `.EXL3GGUF`.
   - Codec specification and source audit in [`docs/exl3/EXL3-CODEC-CONTRACT.md`](docs/exl3/EXL3-CODEC-CONTRACT.md) and [`docs/exl3/EXL3-SOURCE-AUDIT.md`](docs/exl3/EXL3-SOURCE-AUDIT.md).

2. **Native Multi-Adapter Qwen4 Loop Engine + LoopCD (`src/models/qwen4exp-loop.h`, `qwen4exp.cpp`)**
   - Supports zero-LoRA and LoRA recurrent looping adapters directly in `llama-server` / `llama-cli` with zero Python runtime dependency:
     - **`sliderforthewin` v2.2** (`ckpt_best_alesha_v3.safetensors`, `T=3`, `s_hat=rms_match`, `loop_cd_ref=first`, `45.00 MiB`, recommended default)
     - **`0xBakeer` Loop4-HC v3.0** (`loop4hc_v30_qwen4_35b_zero_lora_bf16.safetensors`, `T=3`, `Depth-AttnRes`, `GroupedOnePlusRMSNorm`, `65.01 MiB`)
     - **`halofx` Qwen4-Looping** (`adapter.safetensors`, `T=2`, `L16..23`, `exit_gate=0.2744`, `3.00 MiB`)
     - **`xupremix` legacy SFT LoRA** (`ckpt_final.safetensors`, `T=3`, `coda_start=32`)
     - **`stock`** (`T=1`, frozen base model)
   - **Native LoopCD + Adaptive PLE-Conditioned LoopCD-Hidden (`arXiv:2610.02185`)**:
     - **`LoopCD-Hidden`**: Extrapolates the final core state $m_{T-1}$ against reference pass $m_{\text{ref}}$ (`first` = $s_0$ or `prev` = $m_{T-2}$) with scale-folded `per_stream` or `global` RMS matching (`eps=1e-6`), zero extra output passes, and zero extra KV cache.
     - **Adaptive PLE Bridge (`LLAMA_LOOP_PLE=1`)**: Taps Qwen4's native L1 PLE residual $E = \text{gated} + \text{conv\_out}$ directly inside `build_ple()` (zero extra subtraction ops, zero extra PLE disk lookups), caches `ple_l2` once per ubatch, and applies scalar-folded per-stream modulation $B'_p = B_p + \text{bound}((\beta_p \cos(E, h_{p-1}-A))(B_p - A))$ with pass decay $\beta_p = \beta_0 d^{p-1}$, relative L2 drift cap $\eta$, scale-folded per-stream RMS matching, optional direct PLE residual ($\alpha_t = 0$ default), and branchless IEEE-754 `clamp(x,0,1) - clamp(-x,0,1)` NaN/Inf neutralization.
     - **Adaptive LoopCD-Hidden (`LLAMA_LOOP_CD_ADAPTIVE=1`)**: Modulates $\omega_{\text{eff}} = \omega_{\max} C [(1 - \lambda) + \lambda P]$ per token and per stream from recurrent convergence $C = \frac{1 + \cos(d_3, d_4)}{2}$ and PLE agreement $P = \frac{1 + \cos(E, h_4 - h_1)}{2}$ (fused into a single `scale_bias`), bounded by `LLAMA_LOOP_CD_MAX_DRIFT` and per-stream RMS matched.
     - **`LoopCD-Logits` (optional, `LLAMA_LOOP_CD_MODE=logits`)**: Projects the output-cropped reference pass through `hc_head_mix + lm_head` and applies $z_{\text{cd}} = z_{\text{final}} + \omega (z_{\text{final}} - z_{\text{ref}})$ directly in vocabulary logit space.

4. **Direct GPU PCIe Zero-Copy DMA (`CUDA_DMA`, `ggml-cuda/ggml-cuda.cu`, `exl3-gemv.cu`, `common/arg.cpp`)**
   - Dedicated `CUDA_DMA` pinned GPU-mapped host buffer type (`cudaHostAllocMapped | cudaHostAllocPortable`) selectable via `-ot '<regex>=CUDA_DMA'`.
   - Leaves ordinary `CUDA_Host` untouched (preserving mutable input-copy safety and `set_tensor_async`/`get_tensor_async` invariants) while allowing `CUDA0` to stream offloaded EXL3 MoE weights directly from System RAM over PCIe DMA with zero CPU AVX2+FMA3 execution, zero `128 MiB` blind full-tensor copies, zero `L33..39` GPU-CPU graph splits (`splits: 22/16 -> 2`), and `100%` CUDA Graph capture (`11.58 GB/s` / `96.7%` of PCIe Gen4 x8 `cudaMemcpyAsync` ceiling with `>= 512` concurrent block tuning in `exl3-gemv.cu`).

3. **5-Order BF16 KV-Cache Engram Repair (`src/llama-kv-engram.cpp`, `ggml-cuda/fattn-engram.cu`, `set-rows.cu`)**
   - Compensates for `Q4_0` KV-cache quantization (`-ctk q4_0 -ctv q4_0`) using 5-order BF16 residual engrams (Unigram, Bigram, Trigram, Quadgram, Infini-gram) governed by the dynamic parameter controller:
     $$P_E(t) = N_{KV}(t) \times R(t)$$
   - **Zero-Sync `SET_ROWS` Capture**: Batched pinned D2H gather on prefill (`k_engram_gather_qrows`) and 1-block CUDA-graph-capturable decode staging (`k_engram_stage_write_1row`) drained once per token in `llama_kv_engram::on_apply_ubatch()`.
   - **Fused Q4+BF16 Engram FlashAttention**: 32-cell warp-ballot QSA sparsity skip (`__ballot_sync` + `__ffs` + `live &= live - 1` + `__ldg`), skipping masked KV cells without barrier overhead.
   - **Full CUDA Graph Capture & Replay with `LLAMA_KV_ENGRAM=1`**: Fixed-address pre-registered zero-copy pointers (`zc_k_ids_flat_`, `zc_v_ids_flat_`, `zc_meta_`, `ram_slab_`, `vram_sync_`).
   - **3-Tier Memory Hierarchy**:
     - **Tier-1 GDDR6X Hot-Engram Mirror** (`LLAMA_KV_ENGRAM_VRAM_MB=384`, `393,216` BF16 slots @ `1,008 GB/s`, synced inside the captured CUDA Graph via `k_engram_sync_vram_slots` + `k_engram_clear_vram_sync`)
     - **Tier-2 Host RAM Hot Cache** (`LLAMA_KV_ENGRAM_RAM_MB=4096`, `4,194,304` slots, 2-level Clock-LRU with O(1) packed `owner_ref` eviction and zero Belady NVMe thrashing)
     - **Tier-3 NVMe Overflow Arena** (`LLAMA_KV_ENGRAM_NVME_MB=8192`, `8,388,608` slots, async prefetch)
   - **1:1 KV-Cache Compaction & Reload Reset** (`src/llama-kv-cache.cpp`, `src/llama-kv-engram.cpp`):
     - Partial prefix-preserving compaction (`seq_rm` / `seq_keep` with remaining cells) invokes `engram->on_cell_rm()`, nulling removed GPU zero-copy IDs, releasing `active_refcount_`, and contracting `P_E(t)`.
     - Full slot clear, disjoint session (`LCP=0`), full compaction, or model reload (`total_used == 0`) invokes `engram->on_clear()`, wiping all 5 order maps, RAM slab index, `vram_sync_`, GPU zero-copy cell tables, NVMe cursor, refcounts, and controller EMAs (`kv_engram: RESET complete`).

---

## System Architecture

```text
╔════════════════════════════════════════════════════════════════════════════════════════════════╗
║  RTX 3090 Ti (24,564 MiB GDDR6X @ 1,008 GB/s) :: llama-server :8202 (serve-exl3.sh, -np 1)     ║
║  Model: Qwen4-35B-A3B EXL3 4bpw (17.8 GiB) + sliderforthewin v2.2 T=3 (45 MiB, rms_match)      ║
╠════════════════════════════════════════════════════════════════════════════════════════════════╣
║                                                                                                ║
║  ┌──────────────────────────────────────┐       ┌───────────────────────────────────────────┐  ║
║  │  SET_ROWS (set-rows.cu)              │       │  CUDA Graph Capture & Replay (ENGRAM=1)   │  ║
║  │  - Prefill (nr>1): k_engram_gather   │──────▶│  - Fixed mapped ptrs: zc_{k,v}_ids_flat_, │  ║
║  │    + 1 batched pinned D2H copy       │       │    zc_meta_, ram_slab_, vram_sync_        │  ║
║  │  - Decode (nr=1): 1-blk zero-sync    │       │  - k_engram_sync_vram_slots (dirty-only)  │  ║
║  │    k_engram_stage_write_1row         │       │  - k_engram_clear_vram_sync               │  ║
║  └──────────────────┬───────────────────┘       └─────────────────────┬─────────────────────┘  ║
║                     │ drained once/tok in on_apply_ubatch()           │                        ║
║                     ▼                                                 ▼                        ║
║  ┌──────────────────────────────────────┐       ┌───────────────────────────────────────────┐  ║
║  │  GPU KV + GDN + Indexer (1,742 MiB)  │       │  Tier-1 Hot-Engram Mirror (384 MiB VRAM)  │  ║
║  │  - CUDA0 KV: 1,296 MiB (Q4_0, 128K)  │       │  - d_vram_slab: 393,216 BF16 slots (1 KiB)│  ║
║  │  - CUDA0 Rec/Idx: 324+122 MiB        │       │  - 1,008 GB/s local GDDR6X read path      │  ║
║  └──────────────────┬───────────────────┘       └─────────────────────┬─────────────────────┘  ║
║                     │ Q4_0 K/V + QSA mask                             │ BF16 residuals (5-ord) ║
║                     └────────────────────────┐ ┌──────────────────────┘                        ║
║                                              ▼ ▼                                               ║
║  ┌──────────────────────────────────────────────────────────────────────────────────────────┐  ║
║  │  Fused Q4+BF16 Engram FlashAttention (fattn-engram.cu)                                   │  ║
║  │  - 32-cell warp-ballot QSA mask skip (__ballot_sync + __ffs + live &= live - 1 + __ldg)  │  ║
║  │  - Split-K decode: 43.84 tok/s (20 ctx), 38.02 tok/s (22.7K ctx) | K/V MSE: -100.00%     │  ║
║  └──────────────────────────────────────────────────────────────────────────────────────────┘  ║
╠════════════════════════════════════════════════════════════════════════════════════════════════╣
║  HOST RAM + NVMe CONTROL PLANE (llama-kv-engram.cpp + llama-kv-cache.cpp)                      ║
║                                                                                                ║
║  ┌──────────────────────────────┐  dirty IDs   ┌────────────────────────────────────────────┐  ║
║  │  5-Order Dynamic Controller  │─────────────▶│  Tier-2 RAM Hot Cache: 4,096 MiB (4M slots)│  ║
║  │  P_E(t) = N_KV(t) * R(t)     │              │  Tier-3 NVMe Arena:    8,192 MiB (8M slots)│  ║
║  │  Orders: 1, 2, 3, 4, Infini  │              │  Clock-LRU + async prefetch (100% RAM hit) │  ║
║  └──────────────▲───────────────┘              └────────────────────────────────────────────┘  ║
║                 │ 1:1 Lifecycle Reset Hooks                                                    ║
║  ┌──────────────┴───────────────────────────────────────────────────────────────────────────┐  ║
║  │  seq_rm / seq_keep / clear / model reload -> on_cell_rm() (partial) | on_clear() (used=0)│  ║
║  │  Wipes 5 order_maps, zc_*_ids_flat_, RAM index, vram_sync_, NVMe cursor, refcounts, EMAs │  ║
║  └──────────────────────────────────────────────────────────────────────────────────────────┘  ║
╚════════════════════════════════════════════════════════════════════════════════════════════════╝
```

---

## Verified Benchmarks (RTX 3090 Ti 24 GiB, Qwen4-35B-A3B EXL3 4bpw, `sliderforthewin v2.2`, `T=3`)

| Workload / Metric | Unoptimized CPU-KV Baseline | Optimized (`ENGRAM=0` control) | Optimized (`ENGRAM=1`, `VRAM_MB=384`) | Notes |
| :--- | :--- | :--- | :--- | :--- |
| Short Decode (`20` tok) | `16.35 tok/s` (`61.16 ms/tok`) | `44.29 tok/s` (`22.58 ms/tok`) | **`43.84 tok/s`** (`22.81 ms/tok`) | **`+0.23 ms/tok` (`1.0%`)** engram overhead (`2.68x` vs baseline) |
| Live `:8202` Short Decode | `11.33 tok/s` | -- | **`42.81 - 43.38 tok/s`** | **`3.83x`** live speedup |
| Live `:8202` `T=3 + LoopCD` (`ω=0.15`) | -- | `42.00 tok/s` (`ω=0.0`) | **`41.70 - 41.81 tok/s`** | **`+0.11 ms/tok` (`0.46%`)** LoopCD-Hidden tax, `100%` CUDA Graph replay |
| Live `:8202` `T=4 + LoopCD` (`ω=0.15`) | -- | -- | **`35.35 - 36.08 tok/s`** | `96K` GPU-KV (`22` KV layers), `674 MiB` free VRAM, `100%` CUDA Graph replay |
| Live `:8202` `T=4 + Adaptive PLE-LoopCD + CUDA_DMA` (`2x 128K` VRAM KV) | `26.05 - 27.15 tok/s` (`L33..39=CPU`, `splits=22/16`) | `211.65 tok/s` (`8.1K` pp, CPU split) | **`28.74 - 28.82 tok/s` tg / `225.16 tok/s` pp** | **`splits = 2`**, `2,714 MiB` `L33..39` on `CUDA_DMA`, `8,192 MiB` RAM KV-engrams (`VRAM_MB=0`), `974 MiB` free VRAM |
| Long Decode (`22,717` tok) | `8.76 tok/s` (`114.16 ms/tok`) | `40.93 tok/s` (`24.43 ms/tok`) | **`38.02 tok/s`** (`26.30 ms/tok`) | **`+1.87 ms/tok` (`7.6%`)** engram overhead (`4.34x` vs baseline) |
| Long Prefill (`22,717` tok) | `173.36 tok/s` (`131.04 s`) | -- | **`246.29 tok/s`** (`92.24 s`) | `tiles=0`, zero CPU rescans |
| Q4 KV Reconstruction @ `22.7K` | `rel-RMSE 0.0857 -> 0.00014` | Raw Q4 (`0.08574 / 0.08503`) | **`0.00014 / 0.00014` (`MSE -100.00%`)** | `RAM_hits=3,075,579 (100.00%)`, `P_E=610,111,281 (R=1.4532)` |
| Real `omp-loop` 3-Task Agent Suite | `369 s` (`6m09s`) | -- | **`182 s` (`3m02s`, `3/3 PASS`)** | `36.17 - 39.45 tok/s` @ `11K` ctx, `0` tool errors, `0` XML hallucinations |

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
| `sliderforthewin` (default, `T=3`) | `sliderforthewin/Looped-Qwen4-35B-A3B` | `ckpt_best_alesha_v3.safetensors` | `81018c42c6306985eb6dbe535affc3f3954b86e3c8c95ea44101acef05478130` |
| `0xbakeer` (`T=3`) | `0xBakeer/Loop4-HC-v3.0-Qwen4-35B-A3B` | `loop4hc_v30_qwen4_35b_zero_lora_bf16.safetensors` | `4911eb3d5a60cf3180ec8a47d392547c050e84a1395c139c289a198360e8c151` |
| `halofx` (`T=2`) | `halofx/Qwen4-35B-A3B-Looping-Adapter` | `adapter.safetensors` | `4ea16df1a5733d08c03d3d92845636d8f5f300ddf807a3cbe6c62cb3238a3647` |

### 4. Serve with GPU-KV + Tier-1 GDDR6X Engrams

```sh
MODEL_PATH=/path/to/Qwen4-35B-A3B-EXL3-4bpw.EXL3GGUF \
PLE_ENGRAM_PATH=/path/to/Qwen4-35B-A3B-engram-BF16.gguf_file \
./scripts/serve-exl3.sh
```

Switch loop adapters cleanly on the configured port without affecting other `llama-server` instances:

```sh
./scripts/switch-loop-adapter.sh sliderforthewin 3
./scripts/switch-loop-adapter.sh 0xbakeer 3
./scripts/switch-loop-adapter.sh halofx 2
./scripts/switch-loop-adapter.sh stock
```

### 5. `omp` Agent Integration (`configs/omp/`)

- Copy [`configs/omp/models.yml`](configs/omp/models.yml) to your `omp` profile (`~/.omp/profiles/llama-loop/agent/models.yml`). `contextWindow: 131072` matches `-c 131072` on a 24 GiB GPU.
- Apply the clean Qwen4 sampling settings in [`configs/omp/sampling-qwen4.yml`](configs/omp/sampling-qwen4.yml). **Important**: keep `presencePenalty: 0` and `repetitionPenalty: 1`; non-zero penalties trigger severe reasoning spirals and corrupted `edit` tool calls on looped Qwen4.
- Install [`configs/omp/omp-loop`](configs/omp/omp-loop) into `~/.local/bin/omp-loop` for a fail-closed loopback wrapper.

---

## Environment Variables Reference

| Variable | Default | Description |
| :--- | :--- | :--- |
| `LLAMA_LOOP_PROFILE` | `sliderforthewin` | Adapter preset: `sliderforthewin`, `0xbakeer`, `halofx`, `xupremix`, `stock` |
| `LLAMA_LOOP_ADAPTER` | (profile-selected) | Explicit path to loop `.safetensors` file (overrides `LLAMA_LOOP_PROFILE`) |
| `LLAMA_LOOP_PASSES` | `4` (`sliderforthewin`), `3` (`0xbakeer`), `2` (`halofx`) | Recurrent loop pass count `T` (`1..8`) |
| `LLAMA_LOOP_CD_MODE` | `hidden` | LoopCD variant: `hidden` (zero-overhead hidden contrast) or `logits` (vocabulary logit contrast) |
| `LLAMA_LOOP_CD_OMEGA` | `0.15` (`0.0` for `stock`) | LoopCD guidance strength $\omega$ (`0.0` disables LoopCD) |
| `LLAMA_LOOP_CD_REF` | `first` | Reference pass for LoopCD: `first` ($s_0$, optimal for `T=3`) or `prev` ($m_{T-2}$) |
| `LLAMA_LOOP_CD_RMS_MATCH` | `1` | Preserve RMS norm of $m_{T-1}$ after `LoopCD-Hidden` extrapolation (`1` on, `0` off) |
| `LLAMA_LOOP_CD_RMS_MODE` | `per_stream` | RMS normalization scope: `per_stream` (per HC stream, required for Qwen4 v2.2) or `global` |
| `LLAMA_LOOP_PLE` | `1` (`sliderforthewin`) / `0` (engine default) | Enable (`1`) or bypass (`0`, bit-exact parity) Adaptive PLE-conditioned recurrent bridge |
| `LLAMA_LOOP_PLE_MODE` | `adaptive_gate` | PLE bridge controller mode: `adaptive_gate` or `off` |
| `LLAMA_LOOP_PLE_BETA` | `0.10` | Initial bridge modulation strength $\beta_0$ at pass `p=1` (`T=2`) |
| `LLAMA_LOOP_PLE_DECAY` | `0.75` | Per-pass decay $d$ in $\beta_p = \beta_0 d^{p-1}$ (`0.1000`, `0.0750`, `0.0563`) |
| `LLAMA_LOOP_PLE_ALPHA` | `0.0` | Optional scale-aligned direct PLE residual injection (`0.0` = gate-only, zero extra nodes) |
| `LLAMA_LOOP_PLE_MAX_DRIFT` | `0.10` | Relative L2 perturbation ceiling $\eta$ per stream on PLE bridge updates |
| `LLAMA_LOOP_CD_ADAPTIVE` | `1` (`sliderforthewin`) / `0` (engine default) | Enable (`1`) dynamic convergence + PLE-gated `LoopCD-Hidden` or fixed scalar (`0`) |
| `LLAMA_LOOP_CD_PLE_LAMBDA` | `0.25` | PLE compatibility weight $\lambda \in [0, 1]$ inside $\omega_{\text{eff}}$ |
| `LLAMA_LOOP_CD_MAX_DRIFT` | `0.15` | Relative L2 perturbation ceiling on adaptive contrastive hidden-state updates |
| `LLAMA_CODA_MOE_BUFT` | `CUDA_DMA` | Buffer type for `L33..39` coda MoE offload (`CUDA_DMA` zero-copy PCIe DMA, `CPU`, or `CUDA0`) |
| `REASONING_BUDGET` | `65535` | Maximum reasoning token budget passed to `--reasoning-budget` |
| `LLAMA_KV_ENGRAM` | `1` | Enable (`1`) or disable (`0`, benchmarking only) 5-order BF16 KV-cache engram repair |
| `LLAMA_KV_ENGRAM_VRAM_MB` | `0` (`2x 128K`) / `384` (`1x 96K`) | Tier-1 GDDR6X hot-engram mirror budget in MiB (`0` = `100%` System RAM zero-copy) |
| `LLAMA_KV_ENGRAM_RAM_MB` | `8192` | Tier-2 pinned host RAM hot-cache budget in MiB (`8,388,608` slots at `8,192 MiB`) |
| `LLAMA_KV_ENGRAM_NVME_MB` | `8192` | Tier-3 NVMe overflow arena size in MiB |
| `LLAMA_KV_ENGRAM_PATH` | `./kv-engram.bf16` | Backing file path for the Tier-3 NVMe arena |
| `LLAMA_KV_ENGRAM_TAU` | `0.035` | Base dynamic residual threshold (`tau_base`) |
| `LLAMA_KV_ENGRAM_STATS` | `1` | Log engram reconstruction and reset telemetry (`kv_engram: RESET complete`) |
| `MODEL_PATH` | `./weights/Qwen4-35B-A3B-EXL3-4bpw.EXL3GGUF` | Path to `.EXL3GGUF` weights |
| `PLE_ENGRAM_PATH` | `./weights/engram/Qwen4-35B-A3B-engram-BF16.gguf_file` | Optional PLE BF16 engram shard path (omitted automatically if unset/absent) |
| `CTX_SIZE` | `98304` (`T>=4`) / `131072` (`T<=3`) | Unified GPU KV context window (auto-fits `24 GiB` RTX 3090 Ti while retaining full `384 MiB` Tier-1 mirror) |

---

## License

Built on [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp) under the MIT License (see [`LICENSE`](LICENSE)).

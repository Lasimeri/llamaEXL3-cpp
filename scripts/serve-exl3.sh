#!/bin/sh
set -eu

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
REPO_ROOT=$(CDPATH= cd -- "$SCRIPT_DIR/.." && pwd)

LLAMA_SERVER_BIN="${LLAMA_SERVER_BIN:-$REPO_ROOT/build/bin/llama-server}"
WEIGHTS_DIR="${WEIGHTS_DIR:-$REPO_ROOT/weights}"
ADAPTER_DIR="${ADAPTER_DIR:-$REPO_ROOT/adapters}"
MODEL_PATH="${MODEL_PATH:-$WEIGHTS_DIR/Qwen4-35B-A3B-EXL3-4bpw.EXL3GGUF}"
PLE_ENGRAM_PATH="${PLE_ENGRAM_PATH:-$WEIGHTS_DIR/engram/Qwen4-35B-A3B-engram-BF16.gguf_file}"

HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8202}"
THREADS="${THREADS:-8}"
ALIAS="${ALIAS:-qwen4-35b-a3b-exl3-4bpw}"

# Profile selector for Qwen4 multi-adapter loop engine:
#   LLAMA_LOOP_PROFILE=sliderforthewin  (default: v2.2 zero-LoRA alesha_v3, T=3)
#   LLAMA_LOOP_PROFILE=0xbakeer         (Loop4-HC v3.0 zero-LoRA Depth-AttnRes, T=3)
#   LLAMA_LOOP_PROFILE=halofx           (halofx L16..23 rank-32 exit-gate, T=2)
#   LLAMA_LOOP_PROFILE=xupremix         (legacy xupremix SFT LoRA, T=3, coda_start=32)
#   LLAMA_LOOP_PROFILE=stock            (pure frozen base T=1, no loop adapter)
# Or pass LLAMA_LOOP_ADAPTER=/abs/path/to.safetensors directly to override.
PROFILE="${LLAMA_LOOP_PROFILE:-sliderforthewin}"

if [ -z "${LLAMA_LOOP_ADAPTER+x}" ]; then
    case "$PROFILE" in
        sliderforthewin|slider|v2.2)
            export LLAMA_LOOP_ADAPTER="$ADAPTER_DIR/sliderforthewin-Looped-Qwen4-35B-A3B-v2.2/ckpt_best_alesha_v3.safetensors"
            export LLAMA_LOOP_PASSES="${LLAMA_LOOP_PASSES:-4}"
            export LLAMA_LOOP_CD_MODE="${LLAMA_LOOP_CD_MODE:-hidden}"
            export LLAMA_LOOP_CD_OMEGA="${LLAMA_LOOP_CD_OMEGA:-0.15}"
            export LLAMA_LOOP_CD_REF="${LLAMA_LOOP_CD_REF:-first}"
            export LLAMA_LOOP_CD_RMS_MATCH="${LLAMA_LOOP_CD_RMS_MATCH:-1}"
            export LLAMA_LOOP_CD_RMS_MODE="${LLAMA_LOOP_CD_RMS_MODE:-per_stream}"
            export LLAMA_LOOP_PLE="${LLAMA_LOOP_PLE:-1}"
            export LLAMA_LOOP_PLE_MODE="${LLAMA_LOOP_PLE_MODE:-adaptive_gate}"
            export LLAMA_LOOP_PLE_BETA="${LLAMA_LOOP_PLE_BETA:-0.10}"
            export LLAMA_LOOP_PLE_DECAY="${LLAMA_LOOP_PLE_DECAY:-0.75}"
            export LLAMA_LOOP_PLE_ALPHA="${LLAMA_LOOP_PLE_ALPHA:-0.0}"
            export LLAMA_LOOP_PLE_MAX_DRIFT="${LLAMA_LOOP_PLE_MAX_DRIFT:-0.10}"
            export LLAMA_LOOP_CD_ADAPTIVE="${LLAMA_LOOP_CD_ADAPTIVE:-1}"
            export LLAMA_LOOP_CD_PLE_LAMBDA="${LLAMA_LOOP_CD_PLE_LAMBDA:-0.25}"
            export LLAMA_LOOP_CD_MAX_DRIFT="${LLAMA_LOOP_CD_MAX_DRIFT:-0.15}"
            ;;
        0xbakeer|bakeer|loop4hc|v3.0)
            export LLAMA_LOOP_ADAPTER="$ADAPTER_DIR/0xBakeer-Loop4-HC-v3.0/loop4hc_v30_qwen4_35b_zero_lora_bf16.safetensors"
            export LLAMA_LOOP_PASSES="${LLAMA_LOOP_PASSES:-3}"
            export LLAMA_LOOP_CD_MODE="${LLAMA_LOOP_CD_MODE:-hidden}"
            export LLAMA_LOOP_CD_OMEGA="${LLAMA_LOOP_CD_OMEGA:-0.15}"
            export LLAMA_LOOP_CD_REF="${LLAMA_LOOP_CD_REF:-first}"
            export LLAMA_LOOP_CD_RMS_MATCH="${LLAMA_LOOP_CD_RMS_MATCH:-1}"
            export LLAMA_LOOP_CD_RMS_MODE="${LLAMA_LOOP_CD_RMS_MODE:-per_stream}"
            ;;
        halofx|halo)
            export LLAMA_LOOP_ADAPTER="$ADAPTER_DIR/halofx-Qwen4-Looping/adapter.safetensors"
            export LLAMA_LOOP_PASSES="${LLAMA_LOOP_PASSES:-2}"
            export LLAMA_LOOP_CD_OMEGA="${LLAMA_LOOP_CD_OMEGA:-0.0}"
            ;;
        xupremix|legacy)
            export LLAMA_LOOP_ADAPTER="$ADAPTER_DIR/xupremix-Looped-Qwen4-35B-A3B/ckpt_final.safetensors"
            export LLAMA_LOOP_PASSES="${LLAMA_LOOP_PASSES:-3}"
            export LLAMA_LOOP_CODA_START="${LLAMA_LOOP_CODA_START:-32}"
            export LLAMA_LOOP_CD_OMEGA="${LLAMA_LOOP_CD_OMEGA:-0.0}"
            ;;
        stock|none|off)
            export LLAMA_LOOP_ADAPTER=""
            export LLAMA_LOOP_PASSES="1"
            export LLAMA_LOOP_CD_OMEGA="0.0"
            ;;
        *)
            echo "Unknown LLAMA_LOOP_PROFILE='$PROFILE' (use: sliderforthewin | 0xbakeer | halofx | xupremix | stock)" >&2
            exit 2
            ;;
    esac
else
    export LLAMA_LOOP_ADAPTER
    export LLAMA_LOOP_PASSES="${LLAMA_LOOP_PASSES:-3}"
fi

# Always-on 5-order BF16 KV-cache engram repair:
#   Default 2x 128K VRAM-KV preset uses Tier-2 RAM (8192 MiB) + Tier-3 NVMe (8192 MiB), VRAM_MB=0
#   Set LLAMA_KV_ENGRAM_VRAM_MB=384 for single-slot 96K/128K full-VRAM Tier-1 GDDR6X mirror.
export LLAMA_KV_ENGRAM="${LLAMA_KV_ENGRAM:-1}"
export LLAMA_KV_ENGRAM_PATH="${LLAMA_KV_ENGRAM_PATH:-$REPO_ROOT/kv-engram.bf16}"
export LLAMA_KV_ENGRAM_RAM_MB="${LLAMA_KV_ENGRAM_RAM_MB:-8192}"
export LLAMA_KV_ENGRAM_NVME_MB="${LLAMA_KV_ENGRAM_NVME_MB:-8192}"
export LLAMA_KV_ENGRAM_VRAM_MB="${LLAMA_KV_ENGRAM_VRAM_MB:-0}"
export LLAMA_KV_ENGRAM_TAU="${LLAMA_KV_ENGRAM_TAU:-0.035}"
export LLAMA_KV_ENGRAM_STATS="${LLAMA_KV_ENGRAM_STATS:-1}"
export GGML_CUDA_CUBLAS_COMPUTE_TYPE="${GGML_CUDA_CUBLAS_COMPUTE_TYPE:-bf16}"
export NVIDIA_TF32_OVERRIDE="${NVIDIA_TF32_OVERRIDE:-1}"

if [ ! -x "$LLAMA_SERVER_BIN" ]; then
    echo "llama-server binary not found or not executable: $LLAMA_SERVER_BIN" >&2
    echo "Build first with: $SCRIPT_DIR/build-cuda.sh" >&2
    exit 1
fi

if [ ! -f "$MODEL_PATH" ]; then
    echo "Model file not found: $MODEL_PATH" >&2
    echo "Set MODEL_PATH=/path/to/model.EXL3GGUF or place weights under $WEIGHTS_DIR" >&2
    exit 1
fi

if [ -n "$PLE_ENGRAM_PATH" ] && [ -f "$PLE_ENGRAM_PATH" ]; then
    set -- --ple "$PLE_ENGRAM_PATH" --lazy-mode on --load-mode none "$@"
fi

KV_OFFLOAD="${KV_OFFLOAD:-0}"
if [ -z "${CTX_SIZE+x}" ]; then
    if [ "$KV_OFFLOAD" = "0" ]; then
        CTX_SIZE=1000000
    else
        CTX_SIZE=256000
    fi
fi
NP="${NP:-2}"
REASONING_BUDGET="${REASONING_BUDGET:-65535}"
CODA_MOE_BUFT="${LLAMA_CODA_MOE_BUFT:-CUDA_DMA}"

if [ "$KV_OFFLOAD" = "0" ]; then
    set -- --no-kv-offload "$@"
fi

if [ "$CODA_MOE_BUFT" != "none" ] && [ "$CODA_MOE_BUFT" != "CUDA0" ]; then
    set -- -ot "blk\\.3[3456789]\\.ffn_(gate|up|down|gate_up)_exps\\.(weight|suh|svh)=$CODA_MOE_BUFT" "$@"
fi

# Unified Q4_0 KV (default: KV_OFFLOAD=0 -> 2x 500K System-RAM KV; KV_OFFLOAD=1 -> 2x 128K VRAM KV)
# L33..39 coda MoE routed via zero-copy GPU PCIe DMA (CUDA_DMA)
exec "$LLAMA_SERVER_BIN" \
    -m "$MODEL_PATH" \
    -ngl 999 \
    --kv-unified \
    --fit off \
    -fa on \
    -ctk q4_0 \
    -ctv q4_0 \
    -c "$CTX_SIZE" \
    -np "$NP" \
    -b 1024 \
    -ub 256 \
    -t "$THREADS" \
    -tb "$THREADS" \
    --host "$HOST" \
    --port "$PORT" \
    --alias "$ALIAS" \
    --jinja \
    --reasoning on \
    --reasoning-format deepseek \
    --reasoning-effort low \
    --reasoning-budget "$REASONING_BUDGET" \
    --temp 1.0 \
    --top-p 0.95 \
    --top-k 20 \
    --min-p 0.0 \
    --presence-penalty 0.0 \
    --repeat-penalty 1.0 \
    --metrics \
    "$@"

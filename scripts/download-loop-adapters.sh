#!/bin/sh
set -eu

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
REPO_ROOT=$(CDPATH= cd -- "$SCRIPT_DIR/.." && pwd)
ADAPTER_DIR="${ADAPTER_DIR:-$REPO_ROOT/adapters}"

if ! command -v hf >/dev/null 2>&1; then
    echo "Hugging Face CLI 'hf' is required (pip install -U huggingface_hub)." >&2
    exit 1
fi

verify_sha256() {
    file="$1"
    expected="$2"
    actual=$(sha256sum "$file" | awk '{print $1}')
    if [ "$actual" != "$expected" ]; then
        echo "SHA-256 mismatch for $file: got $actual expected $expected" >&2
        exit 1
    fi
    echo "OK  $file ($actual)"
}

mkdir -p \
    "$ADAPTER_DIR/sliderforthewin-Looped-Qwen4-35B-A3B-v2.2" \
    "$ADAPTER_DIR/0xBakeer-Loop4-HC-v3.0" \
    "$ADAPTER_DIR/halofx-Qwen4-Looping"

hf download sliderforthewin/Looped-Qwen4-35B-A3B ckpt_best_alesha_v3.safetensors \
    --local-dir "$ADAPTER_DIR/sliderforthewin-Looped-Qwen4-35B-A3B-v2.2"
verify_sha256 \
    "$ADAPTER_DIR/sliderforthewin-Looped-Qwen4-35B-A3B-v2.2/ckpt_best_alesha_v3.safetensors" \
    "81018c42c6306985eb6dbe535affc3f3954b86e3c8c95ea44101acef05478130"

hf download 0xBakeer/Loop4-HC-v3.0-Qwen4-35B-A3B loop4hc_v30_qwen4_35b_zero_lora_bf16.safetensors \
    --local-dir "$ADAPTER_DIR/0xBakeer-Loop4-HC-v3.0"
verify_sha256 \
    "$ADAPTER_DIR/0xBakeer-Loop4-HC-v3.0/loop4hc_v30_qwen4_35b_zero_lora_bf16.safetensors" \
    "4911eb3d5a60cf3180ec8a47d392547c050e84a1395c139c289a198360e8c151"

hf download halofx/Qwen4-35B-A3B-Looping-Adapter adapter.safetensors \
    --local-dir "$ADAPTER_DIR/halofx-Qwen4-Looping"
verify_sha256 \
    "$ADAPTER_DIR/halofx-Qwen4-Looping/adapter.safetensors" \
    "4ea16df1a5733d08c03d3d92845636d8f5f300ddf807a3cbe6c62cb3238a3647"

echo "All 3 Qwen4 loop adapters downloaded and SHA-256 verified under $ADAPTER_DIR"

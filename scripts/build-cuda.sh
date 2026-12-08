#!/bin/sh
set -eu

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
REPO_ROOT=$(CDPATH= cd -- "$SCRIPT_DIR/.." && pwd)
BUILD_DIR="${BUILD_DIR:-$REPO_ROOT/build}"
CUDA_ARCH="${CUDA_ARCH:-86}"
JOBS="${JOBS:-$(nproc 2>/dev/null || echo 8)}"

cmake -S "$REPO_ROOT" -B "$BUILD_DIR" \
    -DCMAKE_BUILD_TYPE=Release \
    -DGGML_CUDA=ON \
    -DGGML_NATIVE=ON \
    -DLLAMA_CURL=OFF \
    -DCMAKE_CUDA_ARCHITECTURES="$CUDA_ARCH"

cmake --build "$BUILD_DIR" --target llama-server llama-cli llama-bench llama-completion llama-perplexity -j "$JOBS"
echo "Built llamaEXL3-cpp binaries in $BUILD_DIR/bin"

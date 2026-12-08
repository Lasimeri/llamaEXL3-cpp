#pragma once

#include "common.cuh"

// Returns true if dst has a valid KV-engram hook attached and is handled by the
// pure-FP32 tile-level Q4_0 + 5-order BF16 residual engram attention kernel.
bool ggml_cuda_flash_attn_ext_engram_try(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
bool ggml_cuda_kv_engram_prepare_attn_graph(int dev, ggml_tensor * dst);

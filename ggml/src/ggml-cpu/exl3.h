#pragma once

#include "ggml.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

struct ggml_compute_params;

bool   ggml_cpu_exl3_enabled(void);
bool   ggml_cpu_exl3_supported(const struct ggml_tensor * dst);
size_t ggml_cpu_exl3_work_size(const struct ggml_tensor * dst, int nth);
bool   ggml_cpu_exl3_mul_mat(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void   ggml_cpu_exl3_mul_mat_ref(const struct ggml_compute_params * params, struct ggml_tensor * dst);
bool   ggml_cpu_exl3_decode_tile(const void * data, int bits, bool is_mcg, uint16_t * states, float * weights);

#ifdef __cplusplus
}
#endif

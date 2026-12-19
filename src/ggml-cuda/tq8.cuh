#pragma once
// (tierlm) Q8_0 weights times 1 to 8 f32 columns from the GGUF layout, without quantizing the activations: see tq8.cu
#include "common.cuh"

bool ggml_cuda_tq8_supported(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst, int cc);
void ggml_cuda_tq8_mul_mat(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);

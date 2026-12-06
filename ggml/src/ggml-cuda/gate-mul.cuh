#pragma once

#include "common-context.cuh"

bool ggml_cuda_sigmoid_dot_mul_supported(const ggml_tensor * w, const ggml_tensor * x, const ggml_tensor * y, const ggml_tensor * dst);

void ggml_cuda_op_sigmoid_dot_mul(ggml_backend_cuda_context & ctx, const ggml_tensor * w, const ggml_tensor * x,
                                  const ggml_tensor * y, ggml_tensor * dst);

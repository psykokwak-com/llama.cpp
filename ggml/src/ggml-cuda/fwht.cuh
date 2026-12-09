#pragma once

#include "common-context.cuh"

bool ggml_cuda_op_mul_mat_use_fwht(const struct ggml_tensor * op);

// Returns whether the Fast Walsh-Hadamard transform could be used.
bool ggml_cuda_op_fwht(ggml_backend_cuda_context & ctx, const ggml_tensor * src, ggml_tensor * dst);

void ggml_cuda_op_fwht64_sigmoid_mul(
    ggml_backend_cuda_context & ctx, const ggml_tensor * src, const ggml_tensor * gate, ggml_tensor * dst,
    void * q8, int q8_layout);

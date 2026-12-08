#pragma once

#include "common-context.cuh"

#define CUDA_SET_ROWS_BLOCK_SIZE 256

void ggml_cuda_op_set_rows(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

#define GGML_CUDA_SET_ROWS_MULTI_MAX 16

bool ggml_cuda_set_rows_multi_compatible(const ggml_tensor * a, const ggml_tensor * b);

void ggml_cuda_set_rows_multi(ggml_backend_cuda_context & ctx, ggml_tensor * const * dsts, int n);

bool ggml_cuda_pad_set_rows_supported(ggml_type type);

void ggml_cuda_op_pad_set_rows(ggml_backend_cuda_context & ctx, const ggml_tensor * pad, const ggml_tensor * set_rows);

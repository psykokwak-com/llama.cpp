#include "common-context.cuh"

#define GGML_CUDA_TOP_K_ROWS_MAX 16

void ggml_cuda_op_top_k(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

bool ggml_cuda_top_k_rows_supported(const ggml_tensor * dst);

void ggml_cuda_top_k_rows(ggml_backend_cuda_context & ctx, ggml_tensor * const * dsts, int n);

#include "common-context.cuh"

#define GGML_CUDA_ARGMAX_ROWS_MAX 16

void ggml_cuda_argmax(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

bool ggml_cuda_argmax_rows_supported(const ggml_tensor * dst);

void ggml_cuda_argmax_rows(ggml_backend_cuda_context & ctx, ggml_tensor * const * dsts, int n);

#include "common-context.cuh"

void ggml_cuda_lightning_indexer(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
bool ggml_cuda_lightning_indexer_supported(int device, const ggml_tensor * dst);

bool ggml_cuda_lightning_indexer_gather_supported(const ggml_tensor * dst, const ggml_tensor * get_rows);
void ggml_cuda_lightning_indexer_gather(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_tensor * get_rows);

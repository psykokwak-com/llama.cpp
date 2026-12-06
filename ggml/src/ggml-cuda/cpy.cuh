#include "common-context.cuh"

#define CUDA_CPY_BLOCK_SIZE 64

void ggml_cuda_cpy(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, ggml_tensor * src1);

// a device to device copy of `height` rows of `width` bytes, by a kernel unless GGML_CUDA_CPY_MEMCPY is set:
// in a CUDA graph a memcpy node switches to the copy engine and back, which costs more than the copy
void ggml_cuda_memcpy_2d_d2d(char * dst, size_t dpitch, const char * src, size_t spitch, size_t width, size_t height, cudaStream_t stream);

void ggml_cuda_dup(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

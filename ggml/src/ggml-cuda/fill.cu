#include "common-context.cuh"
#include "common-launch.cuh"
#include "fill.cuh"
#include "convert.cuh"

#define CUDA_FILL_BLOCK_SIZE 256

template <typename T>
static __global__ void fill_kernel(T * dst, const int64_t k, const T value) {
    ggml_cuda_pdl_lc();
    const int64_t i = (int64_t)blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= k) {
        return;
    }
    ggml_cuda_pdl_sync();
    dst[i] = value;
}

void ggml_cuda_op_fill(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    void * dst_d = dst->data;
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(ggml_is_contiguous(dst));

    float value;
    memcpy(&value, dst->op_params, sizeof(float));

    const int64_t k = ggml_nelements(dst);
    const int64_t num_blocks = (k + CUDA_FILL_BLOCK_SIZE - 1) / CUDA_FILL_BLOCK_SIZE;

    switch (dst->type) {
        case GGML_TYPE_F32:
            ggml_cuda_kernel_launch(fill_kernel<float>, {dim3(num_blocks), dim3(CUDA_FILL_BLOCK_SIZE), 0, stream}, (float *)dst_d, k, value);
            break;
        case GGML_TYPE_F16:
            ggml_cuda_kernel_launch(fill_kernel<half>, {dim3(num_blocks), dim3(CUDA_FILL_BLOCK_SIZE), 0, stream}, (half *)dst_d, k, ggml_cuda_cast<half>(value));
            break;
        case GGML_TYPE_BF16:
            fill_kernel<<<num_blocks, CUDA_FILL_BLOCK_SIZE, 0, stream>>>((nv_bfloat16 *)dst_d, k, ggml_cuda_cast<nv_bfloat16>(value));
            break;
        default:
            GGML_ABORT("unsupported type");
    }
}

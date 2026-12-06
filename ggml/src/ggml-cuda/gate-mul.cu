#include "gate-mul.cuh"
#include "common-launch.cuh"
#include "common-reduce.cuh"

static constexpr int gate_mul_threads = 256;

template <int nv>
static __global__ void __launch_bounds__(gate_mul_threads) sigmoid_dot_mul_f32(
        const float4 * __restrict__ w, const float * __restrict__ x, const float * __restrict__ y, float * __restrict__ dst,
        const int64_t sx1, const int64_t sy1, const int64_t sd1) {
    ggml_cuda_pdl_lc();
    const int t   = blockIdx.x;
    const int tid = threadIdx.x;

    float4 wr[nv];
#pragma unroll
    for (int v = 0; v < nv; ++v) {
        wr[v] = w[v*gate_mul_threads + tid];
    }

    ggml_cuda_pdl_sync();

    const float4 * xr = (const float4 *) (x + t*sx1);
    const float4 * yr = (const float4 *) (y + t*sy1);
    float4 xv[nv];
    float4 yv[nv];
#pragma unroll
    for (int v = 0; v < nv; ++v) {
        xv[v] = xr[v*gate_mul_threads + tid];
        yv[v] = yr[v*gate_mul_threads + tid];
    }

    float s = 0.0f;
#pragma unroll
    for (int v = 0; v < nv; ++v) {
        s += wr[v].x*xv[v].x + wr[v].y*xv[v].y + wr[v].z*xv[v].z + wr[v].w*xv[v].w;
    }
    s = warp_reduce_sum(s);

    constexpr int nwarps = gate_mul_threads / WARP_SIZE;
    __shared__ float red[nwarps];
    if (tid % WARP_SIZE == 0) {
        red[tid / WARP_SIZE] = s;
    }
    __syncthreads();
    s = tid % WARP_SIZE < nwarps ? red[tid % WARP_SIZE] : 0.0f;
    s = warp_reduce_sum(s);

    const float g = 1.0f / (1.0f + expf(-s));

    float4 * dr = (float4 *) (dst + t*sd1);
#pragma unroll
    for (int v = 0; v < nv; ++v) {
        dr[v*gate_mul_threads + tid] = make_float4(yv[v].x*g, yv[v].y*g, yv[v].z*g, yv[v].w*g);
    }
}

static bool gate_mul_aligned(const ggml_tensor * t) {
    return t->type == GGML_TYPE_F32 && t->nb[0] == sizeof(float) && t->nb[1] % 16 == 0 && (uintptr_t) t->data % 16 == 0 &&
        t->ne[2] == 1 && t->ne[3] == 1;
}

bool ggml_cuda_sigmoid_dot_mul_supported(const ggml_tensor * w, const ggml_tensor * x, const ggml_tensor * y, const ggml_tensor * dst) {
    const int64_t n  = w->ne[0];
    const int64_t nv = n / (4*gate_mul_threads);
    return n % (4*gate_mul_threads) == 0 && (nv == 1 || nv == 2 || nv == 4) && w->type == GGML_TYPE_F32 &&
        ggml_is_contiguous(w) && ggml_nelements(w) == n && (uintptr_t) w->data % 16 == 0 &&
        gate_mul_aligned(x) && gate_mul_aligned(y) && gate_mul_aligned(dst) &&
        x->ne[0] == n && y->ne[0] == n && dst->ne[0] == n && x->ne[1] == y->ne[1] && dst->ne[1] == y->ne[1];
}

void ggml_cuda_op_sigmoid_dot_mul(ggml_backend_cuda_context & ctx, const ggml_tensor * w, const ggml_tensor * x,
                                  const ggml_tensor * y, ggml_tensor * dst) {
    const int64_t n_cols = y->ne[1];
    const ggml_cuda_kernel_launch_params launch_params =
        ggml_cuda_kernel_launch_params(dim3(n_cols), dim3(gate_mul_threads), 0, ctx.stream());

    const float4 * w_d = (const float4 *) w->data;
    const float *  x_d = (const float *) x->data;
    const float *  y_d = (const float *) y->data;
    float *        d_d = (float *) dst->data;
    const int64_t  sx1 = x->nb[1] / sizeof(float);
    const int64_t  sy1 = y->nb[1] / sizeof(float);
    const int64_t  sd1 = dst->nb[1] / sizeof(float);

    switch (w->ne[0] / (4*gate_mul_threads)) {
        case 1: ggml_cuda_kernel_launch(sigmoid_dot_mul_f32<1>, launch_params, w_d, x_d, y_d, d_d, sx1, sy1, sd1); break;
        case 2: ggml_cuda_kernel_launch(sigmoid_dot_mul_f32<2>, launch_params, w_d, x_d, y_d, d_d, sx1, sy1, sd1); break;
        case 4: ggml_cuda_kernel_launch(sigmoid_dot_mul_f32<4>, launch_params, w_d, x_d, y_d, d_d, sx1, sy1, sd1); break;
        default: GGML_ABORT("unsupported");
    }
}

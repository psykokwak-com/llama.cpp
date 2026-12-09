#include "common-context.cuh"
#include "common-launch.cuh"
#include "common-reduce.cuh"
#include "convert.cuh"
#include "fwht.cuh"
#include "quantize.cuh"

// wide FWHT blocks use one row per thread block with this many threads
#define GGML_CUDA_FWHT_BLOCK_NT 256

template <int N, typename T>
__launch_bounds__(4*ggml_cuda_get_physical_warp_size(), 1)
__global__ void fwht_cuda(const T * src, float * dst, const int64_t n_rows, const float scale) {
    ggml_cuda_pdl_lc();
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();

    const int64_t r = (int64_t) blockIdx.x * blockDim.y + threadIdx.y;

    if (r >= n_rows) {
        return;
    }

    src += r * N;
    dst += r * N;

    static constexpr int el_w = N / warp_size;
    float     reg[el_w];
    const int lane = threadIdx.x;

    ggml_cuda_pdl_sync();
#pragma unroll
    for (int i = 0; i < el_w; ++i) {
        reg[i] = ggml_cuda_cast<float>(src[i * warp_size + lane]) * scale;
    }

#pragma unroll
    for (int h = 1; h < warp_size; h *= 2) {
#pragma unroll
        for (int j = 0; j < el_w; j++) {
            const float val  = reg[j];
            const float val2 = ggml_cuda_shfl_xor(val, h, warp_size);

            reg[j] = (lane & h) == 0 ? val + val2 : val2 - val;
        }
    }

#pragma unroll
    for (int h = warp_size; h < N; h *= 2) {
        const int step = h / warp_size;
#pragma unroll
        for (int j = 0; j < el_w; j += 2 * step) {
#pragma unroll
            for (int k = 0; k < step; k++) {
                const float x = reg[j + k];
                const float y = reg[j + k + step];

                reg[j + k]        = x + y;
                reg[j + k + step] = x - y;
            }
        }
    }

#pragma unroll
    for (int i = 0; i < el_w; ++i) {
        dst[i * warp_size + lane] = reg[i];
    }
}

// Wide blocks: one row per thread block instead of per warp, so each thread keeps N/NT
// values rather than N/32. Stages below the warp width still shuffle, those up to the
// block width go through shared memory, and the rest stay in registers.
template <int N, int NT, typename T>
__launch_bounds__(NT, 1)
__global__ void fwht_cuda_block(const T * src, float * dst, const int64_t n_rows, const float scale) {
    ggml_cuda_pdl_lc();
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int NE        = N / NT;
    static_assert(NE >= 1 && N % NT == 0 && NT % warp_size == 0, "bad FWHT block shape");

    __shared__ float s[N];

    const int64_t r = blockIdx.x;
    if (r >= n_rows) {
        return;
    }

    src += r * N;
    dst += r * N;

    const int tid  = threadIdx.x;
    const int lane = tid % warp_size;

    ggml_cuda_pdl_sync();

    float reg[NE];
#pragma unroll
    for (int i = 0; i < NE; ++i) {
        reg[i] = ggml_cuda_cast<float>(src[i * NT + tid]) * scale;
    }

    // stages within a warp: partner differs in the lane bits
#pragma unroll
    for (int h = 1; h < warp_size; h *= 2) {
#pragma unroll
        for (int j = 0; j < NE; j++) {
            const float val  = reg[j];
            const float val2 = ggml_cuda_shfl_xor(val, h, warp_size);
            reg[j] = (lane & h) == 0 ? val + val2 : val2 - val;
        }
    }

    // stages across warps: partner differs in the thread-index bits above the lane
#pragma unroll
    for (int h = warp_size; h < NT; h *= 2) {
#pragma unroll
        for (int j = 0; j < NE; j++) {
            s[j * NT + tid] = reg[j];
        }
        __syncthreads();
#pragma unroll
        for (int j = 0; j < NE; j++) {
            const float val  = reg[j];
            const float val2 = s[j * NT + (tid ^ h)];
            reg[j] = (tid & h) == 0 ? val + val2 : val2 - val;
        }
        __syncthreads();
    }

    // stages above the block width: partner is another register of the same thread
#pragma unroll
    for (int h = NT; h < N; h *= 2) {
        const int step = h / NT;
#pragma unroll
        for (int j = 0; j < NE; j += 2 * step) {
#pragma unroll
            for (int k = 0; k < step; k++) {
                const float x = reg[j + k];
                const float y = reg[j + k + step];
                reg[j + k]        = x + y;
                reg[j + k + step] = x - y;
            }
        }
    }

#pragma unroll
    for (int i = 0; i < NE; ++i) {
        dst[i * NT + tid] = reg[i];
    }
}

template <typename T>
static bool ggml_cuda_op_fwht_impl(ggml_backend_cuda_context & ctx, const ggml_tensor * src, ggml_tensor * dst) {
    const int     n    = src->ne[0];
    const int64_t rows = ggml_nrows(src);

    const T *     src_d = (const T *) src->data;
    float *       dst_d = (float *) dst->data;

    const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;
    const int rows_per_block = 4;

    const int64_t num_blocks = (rows + rows_per_block - 1) / rows_per_block;

    cudaStream_t                         stream = ctx.stream();
    dim3                                 grid_dims(num_blocks, 1, 1);
    dim3                                 block_dims(warp_size, rows_per_block, 1);
    const ggml_cuda_kernel_launch_params launch_params =
        ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, stream);

    const float scale = 1 / sqrtf(n);

    switch (n) {
        case 64:
            ggml_cuda_kernel_launch(fwht_cuda<64, T>, launch_params, src_d, dst_d, rows, scale);
            return true;
        case 128:
            ggml_cuda_kernel_launch(fwht_cuda<128, T>, launch_params, src_d, dst_d, rows, scale);
            return true;
        case 256:
            ggml_cuda_kernel_launch(fwht_cuda<256, T>, launch_params, src_d, dst_d, rows, scale);
            return true;
        case 512:
            ggml_cuda_kernel_launch(fwht_cuda<512, T>, launch_params, src_d, dst_d, rows, scale);
            return true;
        default:
            break;
    }

    // wide blocks: one row per thread block
    {
        constexpr int nt = GGML_CUDA_FWHT_BLOCK_NT;

        dim3 grid_dims_w(rows, 1, 1);
        dim3 block_dims_w(nt, 1, 1);
        const ggml_cuda_kernel_launch_params launch_params_w =
            ggml_cuda_kernel_launch_params(grid_dims_w, block_dims_w, 0, stream);

        switch (n) {
            case 1024:
                ggml_cuda_kernel_launch(fwht_cuda_block<1024, nt, T>, launch_params_w, src_d, dst_d, rows, scale);
                return true;
            case 2048:
                ggml_cuda_kernel_launch(fwht_cuda_block<2048, nt, T>, launch_params_w, src_d, dst_d, rows, scale);
                return true;
            case 4096:
                ggml_cuda_kernel_launch(fwht_cuda_block<4096, nt, T>, launch_params_w, src_d, dst_d, rows, scale);
                return true;
#if !defined(GGML_USE_MUSA)
            // 32 KB of shared memory, above the MUSA limit; falls back there
            case 8192:
                ggml_cuda_kernel_launch(fwht_cuda_block<8192, nt, T>, launch_params_w, src_d, dst_d, rows, scale);
                return true;
#endif // !defined(GGML_USE_MUSA)
            default:
                return false;
        }
    }
}

bool ggml_cuda_op_mul_mat_use_fwht(const struct ggml_tensor * op) {
    const struct ggml_tensor * a = op->src[0];
    const struct ggml_tensor * b = op->src[1];

    return op->op == GGML_OP_MUL_MAT && ggml_get_op_params_i32(op, 1) == GGML_HINT_SRC0_IS_HADAMARD &&
           a->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
           (b->type == GGML_TYPE_F32 || b->type == GGML_TYPE_F16) && ggml_is_contiguous(b) && ggml_is_contiguous(op) &&
           ggml_are_same_shape(b, op);
}

bool ggml_cuda_op_fwht(ggml_backend_cuda_context & ctx, const ggml_tensor * src, ggml_tensor * dst) {
    GGML_ASSERT(ggml_are_same_shape(src, dst));
    if (!ggml_is_contiguous(src) || !ggml_is_contiguous(dst)) {
        return false;
    }
    if (dst->type != GGML_TYPE_F32) {
        return false;
    }

    switch (src->type) {
        case GGML_TYPE_F32:
            return ggml_cuda_op_fwht_impl<float>(ctx, src, dst);
        case GGML_TYPE_F16:
            return ggml_cuda_op_fwht_impl<half>(ctx, src, dst);
        default:
            return false;
    }
}

template <bool write_q8_mmvq>
__launch_bounds__(4*ggml_cuda_get_physical_warp_size(), 1)
static __global__ void fwht64_sigmoid_mul_cuda(
        const float * __restrict__ src, const float * __restrict__ gate, float * __restrict__ dst,
        block_q8_1 * __restrict__ q8, const int64_t n_rows, const int64_t rows_per_tok,
        const int64_t gate_stride, const float scale) {
    ggml_cuda_pdl_lc();
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int el_w      = 64 / warp_size;

    const int64_t r = (int64_t) blockIdx.x * blockDim.y + threadIdx.y;
    if (r >= n_rows) {
        return;
    }

    const int64_t tok      = r / rows_per_tok;
    const int64_t col_base = (r % rows_per_tok) * 64;

    src  += r * 64;
    dst  += r * 64;
    gate += tok * gate_stride + col_base;

    float     reg[el_w];
    const int lane = threadIdx.x;

    ggml_cuda_pdl_sync();
#pragma unroll
    for (int i = 0; i < el_w; ++i) {
        reg[i] = src[i * warp_size + lane] * scale;
    }

#pragma unroll
    for (int h = 1; h < warp_size; h *= 2) {
#pragma unroll
        for (int j = 0; j < el_w; ++j) {
            const float val  = reg[j];
            const float val2 = ggml_cuda_shfl_xor(val, h, warp_size);
            reg[j] = (lane & h) == 0 ? val + val2 : val2 - val;
        }
    }

#pragma unroll
    for (int h = warp_size; h < 64; h *= 2) {
        const int step = h / warp_size;
#pragma unroll
        for (int j = 0; j < el_w; j += 2 * step) {
#pragma unroll
            for (int k = 0; k < step; ++k) {
                const float x = reg[j + k];
                const float y = reg[j + k + step];
                reg[j + k]        = x + y;
                reg[j + k + step] = x - y;
            }
        }
    }

#pragma unroll
    for (int i = 0; i < el_w; ++i) {
        const float g = gate[i * warp_size + lane];
        const float v = (1.0f / (1.0f + expf(-g))) * reg[i];
        dst[i * warp_size + lane] = v;
        if constexpr (write_q8_mmvq && warp_size == QK8_1) {
            quantize_q8_1_store(v, q8 + r * 2 + i, lane);
        }
    }
}

#if !defined(GGML_USE_HIP)
// One CTA handles one QK_K=256 unit (4 warps x 64-pt FWHT) for one column (or zero-pad column)
// and emits the MMQ_FEW q8_1 fragment layout directly from warp registers without shared memory.
template <mmq_q8_1_ds_layout ds_layout>
__launch_bounds__(4*WARP_SIZE, 1)
static __global__ void fwht64_sigmoid_mul_mmq_few_cuda(
        const float * __restrict__ src, const float * __restrict__ gate, float * __restrict__ dst,
        int4 * __restrict__ vy, const int64_t ne0, const int64_t ne1, const int64_t gate_stride,
        const float scale) {
    ggml_cuda_pdl_lc();

    const int c    = blockIdx.x;
    const int u    = blockIdx.y;
    const int i23  = blockIdx.z;
    const int lane = threadIdx.x;
    const int w    = threadIdx.y;

    const int nunits = gridDim.y;
    const int ncg    = (int(ne1) + MMQ_FEW_NCOLS - 1) / MMQ_FEW_NCOLS;
    const int cg     = c / MMQ_FEW_NCOLS;
    const int g      = c % MMQ_FEW_NCOLS;

    int4 * yg = vy + ((int64_t(i23) * nunits + u) * ncg + cg) * MMQ_FEW_Q8_1_INT4;

    ggml_cuda_pdl_sync();

    const int64_t row      = int64_t(i23) * ne1 + c;
    const int64_t col_base = int64_t(u) * QK_K + w * 64;
    const float * src_p    = src  + row * ne0         + col_base;
    const float * gate_p   = gate + row * gate_stride + col_base;
    float *       dst_p    = dst  + row * ne0         + col_base;

    float reg[2];
    reg[0] = src_p[lane]      * scale;
    reg[1] = src_p[32 + lane] * scale;

#pragma unroll
    for (int h = 1; h < 32; h *= 2) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const float val  = reg[j];
            const float val2 = ggml_cuda_shfl_xor(val, h, 32);
            reg[j] = (lane & h) == 0 ? val + val2 : val2 - val;
        }
    }
    {
        const float x = reg[0];
        const float y = reg[1];
        reg[0] = x + y;
        reg[1] = x - y;
    }

    const float v0 = (1.0f / (1.0f + expf(-gate_p[lane])))      * reg[0];
    const float v1 = (1.0f / (1.0f + expf(-gate_p[32 + lane]))) * reg[1];

    dst_p[lane]      = v0;
    dst_p[32 + lane] = v1;

    const float amax0  = warp_reduce_max<32>(fabsf(v0));
    const float amax1  = warp_reduce_max<32>(fabsf(v1));
    const float d_inv0 = amax0 == 0.0f ? 0.0f : 127.0f / amax0;
    const float d_inv1 = amax1 == 0.0f ? 0.0f : 127.0f / amax1;

    const int8_t q0 = roundf(v0 * d_inv0);
    const int8_t q1 = roundf(v1 * d_inv1);

    const float d0 = amax0 == 0.0f ? 0.0f : 1.0f / d_inv0;
    const float d1 = amax1 == 0.0f ? 0.0f : 1.0f / d_inv1;

    [[maybe_unused]] float sum0 = 0.0f;
    [[maybe_unused]] float sum1 = 0.0f;
    if constexpr (ds_layout != MMQ_Q8_1_DS_LAYOUT_D4) {
        sum0 = d0 * float(warp_reduce_sum<32, true>(int(q0)));
        sum1 = d1 * float(warp_reduce_sum<32, true>(int(q1)));
    }

    auto pack4 = [](const int8_t q) -> int {
        const unsigned int b0 = (uint8_t) q;
        const unsigned int b1 = ggml_cuda_shfl_xor(b0, 1, 32);
        const unsigned int b2 = ggml_cuda_shfl_xor(b0, 2, 32);
        const unsigned int b3 = ggml_cuda_shfl_xor(b0, 3, 32);
        return (int) (b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
    };

    const int p0     = pack4(q0);
    const int p1     = pack4(q1);
    const int src_lo = 4 * (lane & 3);
    const int qx     = ggml_cuda_shfl(p0, src_lo,      32);
    const int qy     = ggml_cuda_shfl(p0, src_lo + 16, 32);
    const int qz     = ggml_cuda_shfl(p1, src_lo,      32);
    const int qw     = ggml_cuda_shfl(p1, src_lo + 16, 32);

    if (lane < 4) {
        yg[w * WARP_SIZE + 4 * g + lane] = make_int4(qx, qy, qz, qw);
    }
    if (lane == 0) {
        int4 * ds = yg + 4 * WARP_SIZE + 4 * (g / 2) + w;
        if constexpr (ds_layout == MMQ_Q8_1_DS_LAYOUT_D4) {
            ((float *) ds)[g % 2]     = d0;
            ((float *) ds)[2 + g % 2] = d1;
        } else {
            ((half2 *) ds)[g % 2]     = make_half2(d0, sum0);
            ((half2 *) ds)[2 + g % 2] = make_half2(d1, sum1);
        }
    }
    if (c == ne1 - 1) {
        for (int gp = g + 1; gp < MMQ_FEW_NCOLS; ++gp) {
            if (lane < 4) {
                yg[w * WARP_SIZE + 4 * gp + lane] = make_int4(0, 0, 0, 0);
            }
            if (lane == 0) {
                int4 * ds = yg + 4 * WARP_SIZE + 4 * (gp / 2) + w;
                if constexpr (ds_layout == MMQ_Q8_1_DS_LAYOUT_D4) {
                    ((float *) ds)[gp % 2]     = 0.0f;
                    ((float *) ds)[2 + gp % 2] = 0.0f;
                } else {
                    ((half2 *) ds)[gp % 2]     = make_half2(0.0f, 0.0f);
                    ((half2 *) ds)[2 + gp % 2] = make_half2(0.0f, 0.0f);
                }
            }
        }
    }
}
#endif // !defined(GGML_USE_HIP)

void ggml_cuda_op_fwht64_sigmoid_mul(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src, const ggml_tensor * gate, ggml_tensor * dst,
        void * q8, const int q8_layout) {
    GGML_ASSERT(src->type == GGML_TYPE_F32 && gate->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_contiguous(src) && ggml_is_contiguous(dst));
    GGML_ASSERT(ggml_is_contiguous_1(gate) && gate->nb[0] == sizeof(float));
    GGML_ASSERT(dst->ne[0] % 64 == 0 && ggml_nelements(src) == ggml_nelements(dst));

    const float * src_d       = (const float *) src->data;
    const float * gate_d      = (const float *) gate->data;
    float *       dst_d       = (float *) dst->data;
    const int64_t ne0         = dst->ne[0];
    const int64_t ne1         = dst->ne[1];
    const int64_t ne23        = dst->ne[2] * dst->ne[3];
    const int64_t gate_stride = gate->nb[1] / sizeof(float);
    const float   scale       = 1 / sqrtf(64);
    cudaStream_t  stream      = ctx.stream();

#if !defined(GGML_USE_HIP)
    if (q8 != nullptr && (q8_layout == GGML_CUDA_Q8_1_MMQ_FEW_D4 || q8_layout == GGML_CUDA_Q8_1_MMQ_FEW_DS4)) {
        GGML_ASSERT(ne0 % QK_K == 0);
        const dim3 grid(ne1, ne0 / QK_K, ne23);
        const dim3 block(WARP_SIZE, 4, 1);
        const ggml_cuda_kernel_launch_params launch_params(grid, block, 0, stream);
        if (q8_layout == GGML_CUDA_Q8_1_MMQ_FEW_DS4) {
            ggml_cuda_kernel_launch(fwht64_sigmoid_mul_mmq_few_cuda<MMQ_Q8_1_DS_LAYOUT_DS4>, launch_params,
                src_d, gate_d, dst_d, (int4 *) q8, ne0, ne1, gate_stride, scale);
        } else {
            ggml_cuda_kernel_launch(fwht64_sigmoid_mul_mmq_few_cuda<MMQ_Q8_1_DS_LAYOUT_D4>, launch_params,
                src_d, gate_d, dst_d, (int4 *) q8, ne0, ne1, gate_stride, scale);
        }
        return;
    }
#endif // !defined(GGML_USE_HIP)

    const int     warp_size    = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;
    const int64_t n_rows       = ggml_nelements(dst) / 64;
    const int64_t rows_per_tok = ne0 / 64;
    const dim3    grid((n_rows + 3) / 4, 1, 1);
    const dim3    block(warp_size, 4, 1);
    const ggml_cuda_kernel_launch_params launch_params(grid, block, 0, stream);

    if (q8 != nullptr && q8_layout == GGML_CUDA_Q8_1_MMVQ && warp_size == QK8_1) {
        ggml_cuda_kernel_launch(fwht64_sigmoid_mul_cuda<true>, launch_params,
            src_d, gate_d, dst_d, (block_q8_1 *) q8, n_rows, rows_per_tok, gate_stride, scale);
    } else {
        ggml_cuda_kernel_launch(fwht64_sigmoid_mul_cuda<false>, launch_params,
            src_d, gate_d, dst_d, nullptr, n_rows, rows_per_tok, gate_stride, scale);
    }
}

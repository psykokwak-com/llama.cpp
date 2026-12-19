#include "common-arch.cuh"
#include "common-context.cuh"
#include "common-launch.cuh"
#include "convert.cuh"
#include "dsv4-hc.cuh"
#include "quantize.cuh"
#include "unary.cuh"
#include "vecdotq.cuh"

#include <cooperative_groups.h>


static constexpr int DSV4_HC = 4;


static __device__ void dsv4_hc_comb_norm_cols(float * comb, float eps) {
    for (int idst = 0; idst < DSV4_HC; ++idst) {
        float sum = eps;
        for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
            sum += comb[idst + DSV4_HC*isrc];
        }

        const float inv_sum = 1.0f / sum;
        for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
            comb[idst + DSV4_HC*isrc] *= inv_sum;
        }
    }
}

static __device__ void dsv4_hc_comb_norm_rows(float * comb, float eps) {
    for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
        float sum = eps;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            sum += comb[idst + DSV4_HC*isrc];
        }

        const float inv_sum = 1.0f / sum;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            comb[idst + DSV4_HC*isrc] *= inv_sum;
        }
    }
}

static __global__ void dsv4_hc_comb_f32(
        const float * mixes,
        const float * scale,
        const float * base,
        float * dst,
        int64_t n_tokens,
        int64_t sm0,
        int64_t sm1,
        int64_t ss0,
        int64_t sb0,
        int64_t sd0,
        int64_t sd1,
        int64_t sd2,
        float eps,
        int32_t n_iter) {
    constexpr int comb_offset = 2*DSV4_HC;

    ggml_cuda_pdl_lc();
    const int64_t it = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;

    if (it >= n_tokens) {
        return;
    }

    ggml_cuda_pdl_sync();

    const float scale_comb = scale[2*ss0];
    float comb[DSV4_HC*DSV4_HC];

    for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
        float max = -INFINITY;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            const int idx = idst + DSV4_HC*isrc;
            const float v = mixes[(comb_offset + idx)*sm0 + it*sm1] * scale_comb + base[(comb_offset + idx)*sb0];
            comb[idx] = v;
            max = fmaxf(max, v);
        }

        float sum = 0.0f;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            const int idx = idst + DSV4_HC*isrc;
            const float v = expf(comb[idx] - max);
            comb[idx] = v;
            sum += v;
        }

        const float inv_sum = 1.0f / sum;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            const int idx = idst + DSV4_HC*isrc;
            comb[idx] = comb[idx] * inv_sum + eps;
        }
    }

    dsv4_hc_comb_norm_cols(comb, eps);
    for (int32_t i = 1; i < n_iter; ++i) {
        dsv4_hc_comb_norm_rows(comb, eps);
        dsv4_hc_comb_norm_cols(comb, eps);
    }

    for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            const int idx = idst + DSV4_HC*isrc;
            dst[idst*sd0 + isrc*sd1 + it*sd2] = comb[idx];
        }
    }
}

// affine: weights = w_scale_out*sigmoid(weights*w_scale_in + w_base) + w_bias_out, the fused MUL -> ADD -> SIGMOID -> SCALE chain
template <bool gated, bool affine, typename T>
static __global__ void dsv4_hc_pre(
        const T * x,
        const T * weights,
        T * dst,
        int64_t n_embd,
        int64_t hc,
        int64_t n_tokens,
        int64_t sx0,
        int64_t sx1,
        int64_t sx2,
        int64_t sw0,
        int64_t sw1,
        int64_t sw2,
        int64_t sd0,
        int64_t sd1,
        float   scale,
        const float * w_scale_in,
        const float * w_base,
        float w_scale_out,
        float w_bias_out) {
    ggml_cuda_pdl_lc();
    const int64_t ir = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t nr = n_embd * n_tokens;

    if (ir >= nr) {
        return;
    }

    ggml_cuda_pdl_sync();

    const int64_t i0 = ir % n_embd;
    const int64_t it = ir / n_embd;

    float sum = 0.0f;
    for (int64_t ih = 0; ih < hc; ++ih) {
        const float xv = ggml_cuda_cast<float>(x[i0*sx0 + ih*sx1 + it*sx2]);
        float wv;
        if constexpr (gated) {
            wv = 1.0f / (1.0f + expf(-ggml_cuda_cast<float>(weights[i0*sw0 + ih*sw1 + it*sw2])));
        } else if constexpr (affine) {
            const float v = ggml_cuda_cast<float>(weights[ih*sw0 + it*sw1]) * w_scale_in[0] + w_base[ih];
            wv = w_scale_out / (1.0f + expf(-v)) + w_bias_out;
        } else {
            wv = ggml_cuda_cast<float>(weights[ih*sw0 + it*sw1]);
        }
        sum += xv * wv;
    }

    dst[i0*sd0 + it*sd1] = ggml_cuda_cast<T>(scale * sum);
}

// gated: post = gate_scale_out*sigmoid(gate_scale_in*post), the fused SCALE -> SIGMOID -> SCALE chain of qwen4exp

template <bool has_comb, bool gated, typename T, bool add = false>
static __global__ void dsv4_hc_post(
        const T * x,
        const T * x_add,
        const T * residual,
        const T * post,
        const T * comb,
        T * dst,
        int64_t n_embd,
        int64_t hc,
        int64_t n_tokens,
        int64_t sx0,
        int64_t sx1,
        int64_t sr0,
        int64_t sr1,
        int64_t sr2,
        int64_t sp0,
        int64_t sp1,
        int64_t sc0,
        int64_t sc1,
        int64_t sc2,
        int64_t sd0,
        int64_t sd1,
        int64_t sd2,
        float gate_scale_in,
        float gate_scale_out) {
    ggml_cuda_pdl_lc();
    const int64_t ir = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t nr = n_embd * hc * n_tokens;

    if (ir >= nr) {
        return;
    }

    ggml_cuda_pdl_sync();

    const int64_t i0   = ir % n_embd;
    const int64_t idst = (ir / n_embd) % hc;
    const int64_t it   = ir / (n_embd * hc);

    float p = ggml_cuda_cast<float>(post[idst*sp0 + it*sp1]);
    if constexpr (gated) {
        p = gate_scale_out * (1.0f / (1.0f + expf(-(gate_scale_in * p))));
    }

    float xv = ggml_cuda_cast<float>(x[i0*sx0 + it*sx1]);
    if constexpr (add) {
        xv = xv + ggml_cuda_cast<float>(x_add[i0*sx0 + it*sx1]);
    }

    float sum = xv * p;
    if constexpr (has_comb) {
        for (int64_t isrc = 0; isrc < hc; ++isrc) {
            sum += ggml_cuda_cast<float>(residual[i0*sr0 + isrc*sr1 + it*sr2]) * ggml_cuda_cast<float>(comb[idst*sc0 + isrc*sc1 + it*sc2]);
        }
    } else {
        sum += ggml_cuda_cast<float>(residual[i0*sr0 + idst*sr1 + it*sr2]);
    }

    dst[i0*sd0 + idst*sd1 + it*sd2] = ggml_cuda_cast<T>(sum);
}

// fused dst = scale_out*sigmoid(x*scale_in + base) + bias_out
static __global__ void dsv4_hc_weights_f32(
        const float * x,
        const float * scale_in,
        const float * base,
        float * dst,
        int64_t hc,
        int64_t n_tokens,
        int64_t sx1,
        int64_t sd1,
        float scale_out,
        float bias_out) {
    ggml_cuda_pdl_lc();
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= hc * n_tokens) {
        return;
    }

    ggml_cuda_pdl_sync();

    const int64_t ih = i % hc;
    const int64_t it = i / hc;

    const float v = x[ih + it*sx1] * scale_in[0] + base[ih];
    dst[ih + it*sd1] = scale_out / (1.0f + expf(-v)) + bias_out;
}

void ggml_cuda_op_dsv4_hc_weights(ggml_backend_cuda_context & ctx, const ggml_tensor * x, const ggml_tensor * scale_in,
        const ggml_tensor * base, ggml_tensor * dst) {
    const int64_t hc       = x->ne[0];
    const int64_t n_tokens = x->ne[1];

    const int block_size = 256;
    const int64_t nr = hc * n_tokens;
    const dim3 block_dims(block_size, 1, 1);
    const dim3 grid_dims((nr + block_size - 1) / block_size, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    ggml_cuda_kernel_launch(dsv4_hc_weights_f32, launch_params,
            (const float *) x->data, (const float *) scale_in->data, (const float *) base->data, (float *) dst->data,
            hc, n_tokens,
            (int64_t) (x->nb[1] / sizeof(float)), (int64_t) (dst->nb[1] / sizeof(float)),
            ggml_get_op_params_f32(dst, 0), ggml_get_op_params_f32(dst, 1));
}

// Fast path for hc == DSV4_HC without comb and contiguous dim0:
// one thread handles all 4 streams for (i0, it), avoiding 4x redundant x/x_add loads,
// 64-bit divisions, and per-thread expf.
template <bool gated, bool add>
static __global__ void dsv4_hc_post_hc4_f32(
        const float * x,
        const float * x_add,
        const float * residual,
        const float * post,
        float * dst,
        int64_t n_embd,
        int64_t sx1,
        int64_t sr1,
        int64_t sr2,
        int64_t sp0,
        int64_t sp1,
        int64_t sd1,
        int64_t sd2,
        float gate_scale_in,
        float gate_scale_out) {
    ggml_cuda_pdl_lc();
    const int64_t i0 = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t it = blockIdx.y;

    ggml_cuda_pdl_sync();

    const int lane = threadIdx.x & (WARP_SIZE - 1);
    float pl = 0.0f;
    if (lane < DSV4_HC) {
        pl = post[lane*sp0 + it*sp1];
        if constexpr (gated) {
            pl = gate_scale_out * (1.0f / (1.0f + expf(-(gate_scale_in * pl))));
        }
    }
    const float p0 = __shfl_sync(0xffffffff, pl, 0);
    const float p1 = __shfl_sync(0xffffffff, pl, 1);
    const float p2 = __shfl_sync(0xffffffff, pl, 2);
    const float p3 = __shfl_sync(0xffffffff, pl, 3);

    if (i0 >= n_embd) {
        return;
    }

    float xv = x[i0 + it*sx1];
    if constexpr (add) {
        xv = xv + x_add[i0 + it*sx1];
    }

    const float * r = residual + i0 + it*sr2;
    const float r0 = r[0*sr1];
    const float r1 = r[1*sr1];
    const float r2 = r[2*sr1];
    const float r3 = r[3*sr1];

    float * d = dst + i0 + it*sd2;
    d[0*sd1] = xv * p0 + r0;
    d[1*sd1] = xv * p1 + r1;
    d[2*sd1] = xv * p2 + r2;
    d[3*sd1] = xv * p3 + r3;
}

template <bool preload_res_post>
static __global__ void dsv4_hc_post_moe_hc4_f32(
        const float * __restrict__ experts,
        const float * __restrict__ expert_scale,
        const float * __restrict__ weights,
        const float *              addend,
        const float *              residual,
        const float * __restrict__ post,
        float *       __restrict__ dst,
        int64_t n_embd,
        int     n_expert_used,
        int64_t sr1,
        int64_t sr2,
        int64_t sp0,
        int64_t sp1,
        int64_t sd1,
        int64_t sd2,
        float   gate_scale_in,
        float   gate_scale_out) {
    ggml_cuda_pdl_lc();
    const int64_t i0 = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t it = blockIdx.y;

    float p0, p1, p2, p3;
    float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
    if constexpr (preload_res_post) {
        const int lane = threadIdx.x & (WARP_SIZE - 1);
        float pl = 0.0f;
        if (lane < DSV4_HC) {
            pl = gate_scale_out * (1.0f / (1.0f + expf(-(gate_scale_in * post[lane*sp0 + it*sp1]))));
        }
        p0 = __shfl_sync(0xffffffff, pl, 0);
        p1 = __shfl_sync(0xffffffff, pl, 1);
        p2 = __shfl_sync(0xffffffff, pl, 2);
        p3 = __shfl_sync(0xffffffff, pl, 3);
        if (i0 < n_embd) {
            const float * r = residual + i0 + it*sr2;
            r0 = r[0*sr1];
            r1 = r[1*sr1];
            r2 = r[2*sr1];
            r3 = r[3*sr1];
        }
    }

    ggml_cuda_pdl_sync();

    if constexpr (!preload_res_post) {
        const int lane = threadIdx.x & (WARP_SIZE - 1);
        float pl = 0.0f;
        if (lane < DSV4_HC) {
            pl = gate_scale_out * (1.0f / (1.0f + expf(-(gate_scale_in * post[lane*sp0 + it*sp1]))));
        }
        p0 = __shfl_sync(0xffffffff, pl, 0);
        p1 = __shfl_sync(0xffffffff, pl, 1);
        p2 = __shfl_sync(0xffffffff, pl, 2);
        p3 = __shfl_sync(0xffffffff, pl, 3);
    }

    if (i0 >= n_embd) {
        return;
    }

    const uint64_t first_row = (uint64_t) it * n_expert_used;
    float sum;
    if (expert_scale == nullptr && n_expert_used == 8) {
        const float * ex = experts + first_row * n_embd + i0;
        const float * wt = weights + first_row;
        const float e0 = ex[0 * n_embd], w0 = wt[0];
        const float e1 = ex[1 * n_embd], w1 = wt[1];
        const float e2 = ex[2 * n_embd], w2 = wt[2];
        const float e3 = ex[3 * n_embd], w3 = wt[3];
        const float e4 = ex[4 * n_embd], w4 = wt[4];
        const float e5 = ex[5 * n_embd], w5 = wt[5];
        const float e6 = ex[6 * n_embd], w6 = wt[6];
        const float e7 = ex[7 * n_embd], w7 = wt[7];
        const float add_v = addend != nullptr ? addend[it * n_embd + i0] : 0.0f;
        sum = e0 * w0;
        sum = fmaf(e1, w1, sum);
        sum = fmaf(e2, w2, sum);
        sum = fmaf(e3, w3, sum);
        sum = fmaf(e4, w4, sum);
        sum = fmaf(e5, w5, sum);
        sum = fmaf(e6, w6, sum);
        sum = fmaf(e7, w7, sum);
        sum = addend != nullptr ? sum + add_v : sum;
    } else {
        const float first_scale = expert_scale != nullptr ? expert_scale[first_row] : 1.0f;
        sum = (experts[first_row * n_embd + i0] * first_scale) * weights[first_row];

        for (int expert = 1; expert < n_expert_used; ++expert) {
            const uint64_t row   = first_row + expert;
            const float    scale = expert_scale != nullptr ? expert_scale[row] : 1.0f;
            sum += (experts[row * n_embd + i0] * scale) * weights[row];
        }
        if (addend != nullptr) {
            sum = sum + addend[it * n_embd + i0];
        }
    }
    const float xv = sum;

    if constexpr (!preload_res_post) {
        const float * r = residual + i0 + it*sr2;
        r0 = r[0*sr1];
        r1 = r[1*sr1];
        r2 = r[2*sr1];
        r3 = r[3*sr1];
    }

    float * d = dst + i0 + it*sd2;
    d[0*sd1] = xv * p0 + r0;
    d[1*sd1] = xv * p1 + r1;
    d[2*sd1] = xv * p2 + r2;
    d[3*sd1] = xv * p3 + r3;
}

void ggml_cuda_op_dsv4_hc_comb(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * mixes = dst->src[0];
    const ggml_tensor * scale = dst->src[1];
    const ggml_tensor * base  = dst->src[2];

    GGML_ASSERT(mixes->type == GGML_TYPE_F32);
    GGML_ASSERT(scale->type == GGML_TYPE_F32);
    GGML_ASSERT(base->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);

    constexpr int64_t hc_mix_dim = (2 + DSV4_HC)*DSV4_HC;

    GGML_ASSERT(mixes->ne[0] == hc_mix_dim);
    GGML_ASSERT(dst->ne[0] == DSV4_HC);
    GGML_ASSERT(dst->ne[1] == DSV4_HC);
    GGML_ASSERT(dst->ne[2] == mixes->ne[1]);
    GGML_ASSERT(scale->ne[0] >= 3);
    GGML_ASSERT(base->ne[0] == hc_mix_dim);

    GGML_TENSOR_LOCALS(size_t, nbm, mixes, nb);
    GGML_TENSOR_LOCALS(size_t, nbs, scale, nb);
    GGML_TENSOR_LOCALS(size_t, nbb, base,  nb);
    GGML_TENSOR_LOCALS(size_t, nbd, dst,   nb);

    const int64_t n_tokens = mixes->ne[1];
    const float eps = ggml_get_op_params_f32(dst, 0);
    const int32_t n_iter = ggml_get_op_params_i32(dst, 1);

    const int block_size = 256;
    const dim3 block_dims(block_size, 1, 1);
    const dim3 grid_dims((n_tokens + block_size - 1) / block_size, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    ggml_cuda_kernel_launch(dsv4_hc_comb_f32, launch_params,
            (const float *) mixes->data, (const float *) scale->data, (const float *) base->data, (float *) dst->data,
            n_tokens,
            nbm0 / sizeof(float), nbm1 / sizeof(float),
            nbs0 / sizeof(float),
            nbb0 / sizeof(float),
            nbd0 / sizeof(float), nbd1 / sizeof(float), nbd2 / sizeof(float),
            eps, n_iter);
}

template <typename T>
static void dsv4_hc_pre_cuda(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_tensor * weights_scale) {
    const ggml_tensor * x = dst->src[0];

    // when fused, read the raw weights from before the MUL -> ADD -> SIGMOID -> SCALE chain
    const bool          affine  = weights_scale != nullptr;
    const ggml_tensor * add     = affine ? weights_scale->src[0]->src[0] : nullptr;
    const ggml_tensor * mul     = affine ? add->src[0] : nullptr;
    const ggml_tensor * weights = affine ? mul->src[0] : dst->src[1];

    GGML_ASSERT(x->type == dst->type);
    GGML_ASSERT(weights->type == dst->type);

    GGML_TENSOR_LOCALS(size_t, nbx, x,       nb);
    GGML_TENSOR_LOCALS(size_t, nbw, weights, nb);
    GGML_TENSOR_LOCALS(size_t, nbd, dst,     nb);

    const int64_t n_embd   = x->ne[0];
    const int64_t hc       = x->ne[1];
    const int64_t n_tokens = x->ne[2];

    const float scale = ggml_get_op_params_f32(dst, 0);
    const bool  gated = ggml_get_op_params_i32(dst, 1) != 0;

    const int block_size = 256;
    const int64_t nr = n_embd * n_tokens;
    const dim3 block_dims(block_size, 1, 1);
    const dim3 grid_dims((nr + block_size - 1) / block_size, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    GGML_ASSERT(!(gated && affine));

    auto kernel = gated ? dsv4_hc_pre<true, false, T> : (affine ? dsv4_hc_pre<false, true, T> : dsv4_hc_pre<false, false, T>);
    ggml_cuda_kernel_launch(kernel, launch_params,
            (const T *) x->data, (const T *) weights->data, (T *) dst->data,
            n_embd, hc, n_tokens,
            nbx0 / sizeof(T), nbx1 / sizeof(T), nbx2 / sizeof(T),
            nbw0 / sizeof(T), nbw1 / sizeof(T), nbw2 / sizeof(T),
            nbd0 / sizeof(T), nbd1 / sizeof(T),
            scale,
            affine ? (const float *) mul->src[1]->data : nullptr, affine ? (const float *) add->src[1]->data : nullptr,
            affine ? ggml_get_op_params_f32(weights_scale, 0) : 1.0f, affine ? ggml_get_op_params_f32(weights_scale, 1) : 0.0f);
}

void ggml_cuda_op_dsv4_hc_pre(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_tensor * weights_scale) {
    // the fused weights chain is F32 only
    GGML_ASSERT(weights_scale == nullptr || dst->type == GGML_TYPE_F32);
    switch (dst->type) {
        case GGML_TYPE_F32:
            dsv4_hc_pre_cuda<float>(ctx, dst, weights_scale);
            break;
        case GGML_TYPE_BF16:
            dsv4_hc_pre_cuda<nv_bfloat16>(ctx, dst, nullptr);
            break;
        default:
            GGML_ABORT("unsupported type: %s", ggml_type_name(dst->type));
    }
}

template <typename T>
static void dsv4_hc_post_cuda(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        const ggml_tensor * gate_scale_in, const ggml_tensor * gate_scale_out, const ggml_tensor * add) {
    GGML_ASSERT(add == nullptr || (add == dst->src[0] && gate_scale_out && dst->src[3] == nullptr));
    const ggml_tensor * x        = add ? add->src[0] : dst->src[0];
    const ggml_tensor * x_add    = add ? add->src[1] : nullptr;
    const ggml_tensor * residual = dst->src[1];
    const ggml_tensor * comb     = dst->src[3];

    // when fused, read the raw post weights from before the [SCALE ->] SIGMOID -> SCALE chain
    const bool          gated = gate_scale_out != nullptr;
    const ggml_tensor * post  = gated
        ? (gate_scale_in != nullptr ? gate_scale_in->src[0] : gate_scale_out->src[0]->src[0])
        : dst->src[2];

    const float gate_in  = (gated && gate_scale_in != nullptr) ? ggml_get_op_params_f32(gate_scale_in,  0) : 1.0f;
    const float gate_out = gated ? ggml_get_op_params_f32(gate_scale_out, 0) : 1.0f;

    GGML_ASSERT(x->type == dst->type);
    GGML_ASSERT(residual->type == dst->type);
    GGML_ASSERT(post->type == dst->type);
    GGML_ASSERT(comb == nullptr || comb->type == dst->type);

    GGML_TENSOR_LOCALS(size_t, nbx, x,        nb);
    GGML_TENSOR_LOCALS(size_t, nbr, residual, nb);
    GGML_TENSOR_LOCALS(size_t, nbp, post,     nb);
    GGML_TENSOR_LOCALS(size_t, nbd, dst,      nb);

    const size_t nbc0 = comb ? comb->nb[0] : 0;
    const size_t nbc1 = comb ? comb->nb[1] : 0;
    const size_t nbc2 = comb ? comb->nb[2] : 0;

    const int64_t n_embd   = x->ne[0];
    const int64_t n_tokens = x->ne[1];
    const int64_t hc       = residual->ne[1];

    if (hc == DSV4_HC && comb == nullptr && n_tokens <= 65535 &&
            nbx0 == sizeof(float) && nbr0 == sizeof(float) && nbd0 == sizeof(float) &&
            (x_add == nullptr || (x_add->nb[0] == nbx0 && x_add->nb[1] == nbx1))) {
        const int block_size = 64;
        const dim3 block_dims(block_size, 1, 1);
        const dim3 grid_dims((unsigned int) ((n_embd + block_size - 1) / block_size), (unsigned int) n_tokens, 1);
        const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

        auto kernel = add ? dsv4_hc_post_hc4_f32<true,  true>
                          : (gated ? dsv4_hc_post_hc4_f32<true, false> : dsv4_hc_post_hc4_f32<false, false>);
        ggml_cuda_kernel_launch(kernel, launch_params,
                (const float *) x->data, x_add ? (const float *) x_add->data : nullptr, (const float *) residual->data,
                (const float *) post->data, (float *) dst->data,
                n_embd,
                nbx1 / sizeof(float),
                nbr1 / sizeof(float), nbr2 / sizeof(float),
                nbp0 / sizeof(float), nbp1 / sizeof(float),
                nbd1 / sizeof(float), nbd2 / sizeof(float),
                gate_in, gate_out);
        return;
    }

    const int block_size = 256;
    const int64_t nr = n_embd * hc * n_tokens;
    const dim3 block_dims(block_size, 1, 1);
    const dim3 grid_dims((nr + block_size - 1) / block_size, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    auto kernel = add  ? dsv4_hc_post<false, true, T, true>
                : comb ? (gated ? dsv4_hc_post<true,  true, T> : dsv4_hc_post<true,  false, T>)
                       : (gated ? dsv4_hc_post<false, true, T> : dsv4_hc_post<false, false, T>);
    ggml_cuda_kernel_launch(kernel, launch_params,
            (const T *) x->data, x_add ? (const T *) x_add->data : nullptr, (const T *) residual->data,
            (const T *) post->data, comb ? (const T *) comb->data : nullptr, (T *) dst->data,
            n_embd, hc, n_tokens,
            nbx0 / sizeof(T), nbx1 / sizeof(T),
            nbr0 / sizeof(T), nbr1 / sizeof(T), nbr2 / sizeof(T),
            nbp0 / sizeof(T), nbp1 / sizeof(T),
            nbc0 / sizeof(T), nbc1 / sizeof(T), nbc2 / sizeof(T),
            nbd0 / sizeof(T), nbd1 / sizeof(T), nbd2 / sizeof(T),
            gate_in, gate_out);
}

void ggml_cuda_op_dsv4_hc_post(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        const ggml_tensor * gate_scale_in, const ggml_tensor * gate_scale_out, const ggml_tensor * add) {
    switch (dst->type) {
        case GGML_TYPE_F32:
            dsv4_hc_post_cuda<float>(ctx, dst, gate_scale_in, gate_scale_out, add);
            break;
        case GGML_TYPE_BF16:
            dsv4_hc_post_cuda<nv_bfloat16>(ctx, dst, gate_scale_in, gate_scale_out, add);
            break;
        default:
            GGML_ABORT("unsupported type: %s", ggml_type_name(dst->type));
    }
}

bool ggml_cuda_dsv4_hc_post_moe_supported(const ggml_tensor * experts, const ggml_tensor * expert_scale,
        const ggml_tensor * weights, const ggml_tensor * addend, const ggml_tensor * dst) {
    const ggml_tensor * residual = dst->src[1];
    const int64_t       n_tokens = experts->ne[2] * experts->ne[3];
    return experts->type == GGML_TYPE_F32 && weights->type == GGML_TYPE_F32 &&
        (expert_scale == nullptr || (expert_scale->type == GGML_TYPE_F32 && ggml_is_contiguous(expert_scale))) &&
        (addend == nullptr || (addend->type == GGML_TYPE_F32 && ggml_is_contiguous(addend))) &&
        residual->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 &&
        dst->src[3] == nullptr && residual->ne[1] == DSV4_HC && n_tokens <= 65535 &&
        ggml_is_contiguous(experts) && ggml_is_contiguous(weights) &&
        residual->nb[0] == sizeof(float) && dst->nb[0] == sizeof(float);
}

void ggml_cuda_op_dsv4_hc_post_moe(ggml_backend_cuda_context & ctx,
        const ggml_tensor * experts, const ggml_tensor * expert_scale, const ggml_tensor * weights,
        const ggml_tensor * addend, ggml_tensor * dst,
        const ggml_tensor * gate_scale_in, const ggml_tensor * gate_scale_out, const bool preload_res_post) {
    GGML_ASSERT(gate_scale_out != nullptr && dst->src[3] == nullptr);
    const ggml_tensor * residual = dst->src[1];
    const ggml_tensor * post     = gate_scale_in != nullptr ? gate_scale_in->src[0] : gate_scale_out->src[0]->src[0];
    const float         gate_in  = gate_scale_in != nullptr ? ggml_get_op_params_f32(gate_scale_in, 0) : 1.0f;
    const float         gate_out = ggml_get_op_params_f32(gate_scale_out, 0);

    GGML_ASSERT(post->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_cuda_dsv4_hc_post_moe_supported(experts, expert_scale, weights, addend, dst));

    const int64_t n_embd        = experts->ne[0];
    const int     n_expert_used = (int) experts->ne[1];
    const int64_t n_tokens      = experts->ne[2] * experts->ne[3];

    GGML_TENSOR_LOCALS(size_t, nbr, residual, nb);
    GGML_TENSOR_LOCALS(size_t, nbp, post,     nb);
    GGML_TENSOR_LOCALS(size_t, nbd, dst,      nb);

    const int  block_size = 64;
    const dim3 block_dims(block_size, 1, 1);
    const dim3 grid_dims((unsigned int) ((n_embd + block_size - 1) / block_size), (unsigned int) n_tokens, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    auto kernel = preload_res_post ? dsv4_hc_post_moe_hc4_f32<true> : dsv4_hc_post_moe_hc4_f32<false>;
    ggml_cuda_kernel_launch(kernel, launch_params,
            (const float *) experts->data,
            expert_scale ? (const float *) expert_scale->data : nullptr,
            (const float *) weights->data,
            addend ? (const float *) addend->data : nullptr,
            (const float *) residual->data,
            (const float *) post->data,
            (float *) dst->data,
            n_embd, n_expert_used,
            nbr1 / sizeof(float), nbr2 / sizeof(float),
            nbp0 / sizeof(float), nbp1 / sizeof(float),
            nbd1 / sizeof(float), nbd2 / sizeof(float),
            gate_in, gate_out);
    CUDA_CHECK(cudaGetLastError());
}

static constexpr int HC_MIX_NWARPS     = 8;
static constexpr int HC_MIX_N_EMBD     = 2048;
static constexpr int HC_MIX_N_LO       = 256;
static constexpr int HC_MIX_UP_E       = 8;
static constexpr int HC_MIX_DOWN_ROWS  = 8;
static constexpr int HC_MIX_LO_COPIES  = 16;
static constexpr int HC_MIX_MAX_TOKENS = 8;

// exact int8 -> f32 without I2F: byte b+128 in the mantissa of 2^23, minus 2^23+128
static __device__ __forceinline__ float hc_mix_dot4(const int q, const float4 v) {
    const int   u  = q ^ 0x80808080;
    const float w0 = __int_as_float(__byte_perm(u, 0x4B000000, 0x7650)) - 8388736.0f;
    const float w1 = __int_as_float(__byte_perm(u, 0x4B000000, 0x7651)) - 8388736.0f;
    const float w2 = __int_as_float(__byte_perm(u, 0x4B000000, 0x7652)) - 8388736.0f;
    const float w3 = __int_as_float(__byte_perm(u, 0x4B000000, 0x7653)) - 8388736.0f;
    return w0*v.x + w1*v.y + w2*v.z + w3*v.w;
}

static __device__ __forceinline__ float hc_mix_reduce_scatter(float (&v)[WARP_SIZE]) {
    const int lane = threadIdx.x % WARP_SIZE;
#pragma unroll
    for (int off = WARP_SIZE/2; off >= 1; off >>= 1) {
        const bool upper = lane & off;
#pragma unroll
        for (int i = 0; i < off; ++i) {
            const float send = upper ? v[i] : v[i + off];
            const float keep = upper ? v[i + off] : v[i];
            v[i] = keep + __shfl_xor_sync(0xffffffff, send, off, WARP_SIZE);
        }
    }
    return v[0];
}

template <int nt>
static __global__ void __launch_bounds__(HC_MIX_NWARPS*WARP_SIZE, 1) dsv4_hc_mix_down_f32(
        const float * x, const float * w_norm, const char * w_down, float * rstd_out, float * lo_inject, float * lo_act,
        const int64_t sx1, const int64_t sx2, const int64_t sw1, const int n_rows, const int n_lo, const int64_t nb_down,
        const int64_t sl1, const float eps, const float scale, const float bias) {
#if !defined(GGML_USE_HIP) && __CUDA_ARCH__ >= GGML_CUDA_CC_HOPPER
    constexpr int n_embd = HC_MIX_N_EMBD;
    constexpr int R      = HC_MIX_DOWN_ROWS;
    constexpr int kw     = n_embd/HC_MIX_NWARPS;
    constexpr int niter  = kw/(4*WARP_SIZE);
    constexpr int nv     = R*nt + nt;
    constexpr int nchunk = (nv + WARP_SIZE - 1)/WARP_SIZE;

    __shared__ float red[HC_MIX_NWARPS][nchunk*WARP_SIZE];
    __shared__ float part[DSV4_HC][R*nt];

    const cooperative_groups::cluster_group cluster = cooperative_groups::this_cluster();

    const int s    = cluster.block_rank();
    const int rg   = blockIdx.x / DSV4_HC;
    const int warp = threadIdx.x / WARP_SIZE;
    const int lane = threadIdx.x % WARP_SIZE;
    const int r0   = rg*R;
    const int e0   = warp*kw + 4*lane;

    int   q[R][niter];
    float d[R][niter];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int row = min(r0 + r, n_rows - 1);
        const block_q8_0 * wr = (const block_q8_0 *) (w_down + row*nb_down) + (s*n_embd + warp*kw)/QK8_0 + lane/8;
#pragma unroll
        for (int k = 0; k < niter; ++k) {
            q[r][k] = get_int_b2(wr[4*k].qs, lane % 8);
            d[r][k] = __half2float(wr[4*k].d);
        }
    }
    float4 wn[niter];
#pragma unroll
    for (int k = 0; k < niter; ++k) {
        wn[k] = *(const float4 *) (w_norm + s*sw1 + e0 + k*4*WARP_SIZE);
    }

    ggml_cuda_pdl_sync();
    ggml_cuda_pdl_lc();

    float4 xw[nt][niter];
#pragma unroll
    for (int t = 0; t < nt; ++t) {
#pragma unroll
        for (int k = 0; k < niter; ++k) {
            xw[t][k] = *(const float4 *) (x + s*sx1 + t*sx2 + e0 + k*4*WARP_SIZE);
        }
    }

    float v[nchunk][WARP_SIZE];
#pragma unroll
    for (int c = 0; c < nchunk; ++c) {
#pragma unroll
        for (int i = 0; i < WARP_SIZE; ++i) {
            v[c][i] = 0.0f;
        }
    }
#pragma unroll
    for (int t = 0; t < nt; ++t) {
#pragma unroll
        for (int k = 0; k < niter; ++k) {
            float4 & a = xw[t][k];
            v[(R*nt + t)/WARP_SIZE][(R*nt + t)%WARP_SIZE] += a.x*a.x + a.y*a.y + a.z*a.z + a.w*a.w;
            a.x *= wn[k].x;
            a.y *= wn[k].y;
            a.z *= wn[k].z;
            a.w *= wn[k].w;
#pragma unroll
            for (int r = 0; r < R; ++r) {
                v[(r*nt + t)/WARP_SIZE][(r*nt + t)%WARP_SIZE] += d[r][k]*hc_mix_dot4(q[r][k], a);
            }
        }
    }
#pragma unroll
    for (int c = 0; c < nchunk; ++c) {
        red[warp][c*WARP_SIZE + lane] = hc_mix_reduce_scatter(v[c]);
    }
    __syncthreads();

    const int j = threadIdx.x;
    if (j < R*nt) {
        const int t = j % nt;
        float sum = 0.0f;
        float ss  = 0.0f;
#pragma unroll
        for (int w = 0; w < HC_MIX_NWARPS; ++w) {
            sum += red[w][j];
            ss  += red[w][R*nt + t];
        }
        const float rstd = rsqrtf(ss/n_embd + eps);
        cluster.map_shared_rank(&part[0][0], 0)[s*R*nt + j] = sum*rstd;
        if (rg == 0 && j < nt) {
            rstd_out[s*nt + j] = rstd;
        }
    }

    cluster.sync();

    if (s == 0 && j < R*nt) {
        const int r   = j / nt;
        const int t   = j % nt;
        const int row = r0 + r;
        if (row < n_rows) {
            float val = 0.0f;
#pragma unroll
            for (int ss = 0; ss < DSV4_HC; ++ss) {
                val += part[ss][j];
            }
            val = val*scale + bias;
            lo_inject[row + t*sl1] = val;
            if (row < n_lo) {
                const float act = ggml_cuda_op_silu_single(val);
#pragma unroll
                for (int c = 0; c < HC_MIX_LO_COPIES; ++c) {
                    lo_act[c*nt*n_lo + row + t*n_lo] = act;
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(x, w_norm, w_down, rstd_out, lo_inject, lo_act, sx1, sx2, sw1, n_rows, n_lo, nb_down, sl1, eps, scale, bias);
    NO_DEVICE_CODE;
#endif // !defined(GGML_USE_HIP) && __CUDA_ARCH__ >= GGML_CUDA_CC_HOPPER
}

static __device__ __forceinline__ void hc_mix_prefetch_l2(const hc_mix_prefetch & pf) {
#if !defined(GGML_USE_HIP) && __CUDA_ARCH__ >= GGML_CUDA_CC_HOPPER
    int64_t total = 0;
#pragma unroll
    for (int r = 0; r < HC_MIX_PREFETCH_MAX; ++r) {
        total += pf.size[r];
    }
    const int64_t chunk = ((total + gridDim.x - 1)/gridDim.x + 15) & ~(int64_t) 15;
    const int64_t lo    = blockIdx.x*chunk;
    const int64_t hi    = min(lo + chunk, total);
    int64_t base = 0;
#pragma unroll
    for (int r = 0; r < HC_MIX_PREFETCH_MAX; ++r) {
        const int64_t s0 = max(lo, base);
        const int64_t s1 = min(hi, base + pf.size[r]);
        if (s1 > s0) {
            asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(pf.ptr[r] + (s0 - base)), "r"((unsigned) (s1 - s0)) : "memory");
        }
        base += pf.size[r];
    }
#else
    GGML_UNUSED(pf);
#endif // !defined(GGML_USE_HIP) && __CUDA_ARCH__ >= GGML_CUDA_CC_HOPPER
}

template <int nt, bool write_q8>
static __global__ void __launch_bounds__(HC_MIX_NWARPS*WARP_SIZE, 1) dsv4_hc_mix_up_f32(
        const float * x, const float * w_norm, const float * rstd, const float * lo_act, const char * w_up, float * dst,
        const int64_t sx1, const int64_t sx2, const int64_t sw1, const int64_t nb_up, const int64_t sd1, const float scale,
        const hc_mix_prefetch pf, void * q8, const int q8_layout) {
    constexpr int n_embd = HC_MIX_N_EMBD;
    constexpr int n_lo   = HC_MIX_N_LO;
    constexpr int E      = HC_MIX_UP_E;
    constexpr int nrows  = DSV4_HC*E;
    constexpr int rpw    = nrows/HC_MIX_NWARPS;
    constexpr int niter  = n_lo/(4*WARP_SIZE);
    constexpr int nthr   = HC_MIX_NWARPS*WARP_SIZE;
    constexpr int nl4    = nt*n_lo/4;
    constexpr int nlv    = (nl4 + nthr - 1)/nthr;
    static_assert(rpw*nt <= WARP_SIZE, "one reduced value per lane");
    static_assert(E*nt <= nthr, "one thread per output");
    static_assert(DSV4_HC*E == QK8_1, "cluster of 4 CTAs covers one QK8_1 sub-block");
    static_assert(n_embd % QK_K == 0 && n_embd % MATRIX_ROW_PADDING == 0, "n_embd aligned for q8_1");
    static_assert(HC_MIX_MAX_TOKENS == MMQ_FEW_NCOLS, "single MMQ_FEW column group");

    __shared__ float4 ls[nl4];
    __shared__ float gs[nrows*nt];
    __shared__ __align__(16) float q8s[write_q8 ? nt : 1][write_q8 ? QK8_1 : 1];

    const int warp = threadIdx.x / WARP_SIZE;
    const int lane = threadIdx.x % WARP_SIZE;
    const int e0   = blockIdx.x*E;
    const int el   = threadIdx.x % E;
    const int to   = threadIdx.x / E;

    ggml_cuda_pdl_lc();

    int   q[rpw][niter];
    float d[rpw][niter];
#pragma unroll
    for (int i = 0; i < rpw; ++i) {
        const int lr  = warp + i*HC_MIX_NWARPS;
        const int row = (lr / E)*n_embd + e0 + lr % E;
        const block_q8_0 * wr = (const block_q8_0 *) (w_up + row*nb_up) + lane/8;
#pragma unroll
        for (int k = 0; k < niter; ++k) {
            q[i][k] = get_int_b2(wr[4*k].qs, lane % 8);
            d[i][k] = __half2float(wr[4*k].d);
        }
    }
    float wn[DSV4_HC];
    if (to < nt) {
#pragma unroll
        for (int s = 0; s < DSV4_HC; ++s) {
            wn[s] = w_norm[s*sw1 + e0 + el];
        }
    }

    ggml_cuda_pdl_sync();

    float4 lv[nlv];
#pragma unroll
    for (int j = 0; j < nlv; ++j) {
        const int idx = threadIdx.x + j*nthr;
        if (idx < nl4) {
            lv[j] = ((const float4 *) (lo_act + (blockIdx.x % HC_MIX_LO_COPIES)*nl4*4))[idx];
        }
    }
    float xr[DSV4_HC];
    if (to < nt) {
#pragma unroll
        for (int s = 0; s < DSV4_HC; ++s) {
            xr[s] = x[s*sx1 + to*sx2 + e0 + el]*wn[s]*rstd[s*nt + to];
        }
    }
#pragma unroll
    for (int j = 0; j < nlv; ++j) {
        const int idx = threadIdx.x + j*nthr;
        if (idx < nl4) {
            ls[idx] = lv[j];
        }
    }
    __syncthreads();

    float v[WARP_SIZE];
#pragma unroll
    for (int i = 0; i < WARP_SIZE; ++i) {
        v[i] = 0.0f;
    }
#pragma unroll
    for (int k = 0; k < niter; ++k) {
#pragma unroll
        for (int t = 0; t < nt; ++t) {
            const float4 a = ls[(t*n_lo + k*4*WARP_SIZE)/4 + lane];
#pragma unroll
            for (int i = 0; i < rpw; ++i) {
                v[i*nt + t] += d[i][k]*hc_mix_dot4(q[i][k], a);
            }
        }
    }
    const float g = hc_mix_reduce_scatter(v);
    if (lane < rpw*nt) {
        gs[(warp + (lane / nt)*HC_MIX_NWARPS)*nt + lane % nt] = g;
    }
    __syncthreads();

    if (to < nt) {
        float sum = 0.0f;
#pragma unroll
        for (int s = 0; s < DSV4_HC; ++s) {
            sum += xr[s] * (1.0f / (1.0f + expf(-gs[(s*E + el)*nt + to])));
        }
        const float val = scale*sum;
        dst[e0 + el + to*sd1] = val;
        if constexpr (write_q8) {
#if !defined(GGML_USE_HIP) && __CUDA_ARCH__ >= GGML_CUDA_CC_HOPPER
            const cooperative_groups::cluster_group cluster = cooperative_groups::this_cluster();
            const unsigned int rank = cluster.block_rank();
            cluster.map_shared_rank(&q8s[0][0], 0)[to*QK8_1 + rank*E + el] = val;
#endif // !defined(GGML_USE_HIP) && __CUDA_ARCH__ >= GGML_CUDA_CC_HOPPER
        }
    }
    if (threadIdx.x == 0) {
        hc_mix_prefetch_l2(pf);
    }

    if constexpr (write_q8) {
#if !defined(GGML_USE_HIP) && __CUDA_ARCH__ >= GGML_CUDA_CC_HOPPER
        const cooperative_groups::cluster_group cluster = cooperative_groups::this_cluster();
        const unsigned int rank = cluster.block_rank();
        cluster.sync();
        if (rank == 0) {
            if (q8_layout == GGML_CUDA_Q8_1_MMVQ) {
                if (warp < nt) {
                    quantize_q8_1_store(q8s[warp][lane], (block_q8_1 *) q8 + warp*(n_embd/QK8_1) + e0/QK8_1, lane);
                }
            } else if (threadIdx.x < 8*MMQ_FEW_NCOLS) {
                const int    col = threadIdx.x / 8;
                const int    k4  = threadIdx.x % 8;
                const float4 xi  = col < nt ? *(const float4 *) &q8s[col][4*k4] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                int4 *       yg  = (int4 *) q8 + (e0/QK_K)*MMQ_FEW_Q8_1_INT4;
                if (q8_layout == GGML_CUDA_Q8_1_MMQ_FEW_DS4) {
                    quantize_mmq_few_store<MMQ_Q8_1_DS_LAYOUT_DS4, false>(xi, yg, e0 % QK_K + 4*k4, col);
                } else {
                    quantize_mmq_few_store<MMQ_Q8_1_DS_LAYOUT_D4, false>(xi, yg, e0 % QK_K + 4*k4, col);
                }
            }
        }
#else
        GGML_UNUSED_VARS(q8, q8_layout);
        NO_DEVICE_CODE;
#endif // !defined(GGML_USE_HIP) && __CUDA_ARCH__ >= GGML_CUDA_CC_HOPPER
    } else {
        GGML_UNUSED_VARS(q8, q8_layout, q8s);
    }
}

bool ggml_cuda_hc_mix_supported(const int device, const int64_t n_embd, const int64_t hc, const int64_t n_lo, const int64_t n_tokens) {
#if defined(GGML_USE_HIP)
    GGML_UNUSED_VARS(device, n_embd, hc, n_lo, n_tokens);
    return false;
#else
    static const bool disabled = getenv("GGML_CUDA_DISABLE_HC_MIX_FUSION") != nullptr && atoi(getenv("GGML_CUDA_DISABLE_HC_MIX_FUSION")) != 0;
    const int cc = ggml_cuda_info().devices[device].cc;
    return !disabled && GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) >= GGML_CUDA_CC_HOPPER &&
        n_embd == HC_MIX_N_EMBD && hc == DSV4_HC && n_lo == HC_MIX_N_LO && n_tokens >= 1 && n_tokens <= HC_MIX_MAX_TOKENS;
#endif // defined(GGML_USE_HIP)
}

#if !defined(GGML_USE_HIP)
template <int nt>
static void hc_mix_launch(ggml_backend_cuda_context & ctx, const float * x, const float * w_norm, const char * w_down, const char * w_up,
        float * rstd, float * lo_inject, float * lo_act, float * dst,
        const int64_t sx1, const int64_t sx2, const int64_t sw1, const int n_rows, const int n_lo, const int64_t nb_down, const int64_t nb_up,
        const int64_t sl1, const int64_t sd1, const float eps, const float scale, const float bias, const float pre_scale,
        const hc_mix_prefetch & pf, void * q8, const int q8_layout) {
    const cudaStream_t stream = ctx.stream();

    auto kdown = dsv4_hc_mix_down_f32<nt>;
    const size_t smem = 0;

    cudaLaunchAttribute attrs[2] = {};
    attrs[0].id               = cudaLaunchAttributeClusterDimension;
    attrs[0].val.clusterDim.x = DSV4_HC;
    attrs[0].val.clusterDim.y = 1;
    attrs[0].val.clusterDim.z = 1;
    unsigned int nattrs = 1;
#if defined(GGML_CUDA_USE_PDL)
    if (ggml_cuda_kernel_can_use_pdl(reinterpret_cast<const void *>(kdown))) {
        attrs[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attrs[1].val.programmaticStreamSerializationAllowed = 1;
        nattrs = 2;
    }
#endif // defined(GGML_CUDA_USE_PDL)

    cudaLaunchConfig_t cfg = {};
    cfg.gridDim          = dim3(DSV4_HC*((n_rows + HC_MIX_DOWN_ROWS - 1)/HC_MIX_DOWN_ROWS), 1, 1);
    cfg.blockDim         = dim3(HC_MIX_NWARPS*WARP_SIZE, 1, 1);
    cfg.dynamicSmemBytes = smem;
    cfg.stream           = stream;
    cfg.attrs            = attrs;
    cfg.numAttrs         = nattrs;
    CUDA_CHECK(cudaLaunchKernelEx(&cfg, kdown, x, w_norm, w_down, rstd, lo_inject, lo_act,
            sx1, sx2, sw1, n_rows, n_lo, nb_down, sl1, eps, scale, bias));

    if (q8 != nullptr) {
        auto kup = dsv4_hc_mix_up_f32<nt, true>;
        cudaLaunchAttribute up_attrs[2] = {};
        up_attrs[0].id               = cudaLaunchAttributeClusterDimension;
        up_attrs[0].val.clusterDim.x = DSV4_HC;
        up_attrs[0].val.clusterDim.y = 1;
        up_attrs[0].val.clusterDim.z = 1;
        unsigned int up_nattrs = 1;
#if defined(GGML_CUDA_USE_PDL)
        if (ggml_cuda_kernel_can_use_pdl(reinterpret_cast<const void *>(kup))) {
            up_attrs[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
            up_attrs[1].val.programmaticStreamSerializationAllowed = 1;
            up_nattrs = 2;
        }
#endif // defined(GGML_CUDA_USE_PDL)
        cudaLaunchConfig_t up_cfg = {};
        up_cfg.gridDim          = dim3(HC_MIX_N_EMBD/HC_MIX_UP_E, 1, 1);
        up_cfg.blockDim         = dim3(HC_MIX_NWARPS*WARP_SIZE, 1, 1);
        up_cfg.dynamicSmemBytes = 0;
        up_cfg.stream           = stream;
        up_cfg.attrs            = up_attrs;
        up_cfg.numAttrs         = up_nattrs;
        CUDA_CHECK(cudaLaunchKernelEx(&up_cfg, kup, x, w_norm, (const float *) rstd, (const float *) lo_act, w_up, dst,
                sx1, sx2, sw1, nb_up, sd1, pre_scale, pf, q8, q8_layout));
    } else {
        const ggml_cuda_kernel_launch_params params(dim3(HC_MIX_N_EMBD/HC_MIX_UP_E, 1, 1), dim3(HC_MIX_NWARPS*WARP_SIZE, 1, 1), 0, stream);
        ggml_cuda_kernel_launch(dsv4_hc_mix_up_f32<nt, false>, params, x, w_norm, (const float *) rstd, (const float *) lo_act, w_up, dst,
                sx1, sx2, sw1, nb_up, sd1, pre_scale, pf, (void *) nullptr, -1);
    }
}
#endif // !defined(GGML_USE_HIP)

void ggml_cuda_op_dsv4_hc_mix(ggml_backend_cuda_context & ctx, const ggml_tensor * rms, const ggml_tensor * mul,
        const ggml_tensor * mm_down, ggml_tensor * scale, const ggml_tensor * mm_up, ggml_tensor * pre,
        const hc_mix_prefetch & pf, void * q8, const int q8_layout) {
#if defined(GGML_USE_HIP)
    GGML_UNUSED_VARS(ctx, rms, mul, mm_down, scale, mm_up, pre, pf, q8, q8_layout);
    GGML_ABORT("hc mix fusion needs clusters");
#else
    const ggml_tensor * x      = rms->src[0];
    const ggml_tensor * w_norm = mul->src[1];
    const ggml_tensor * w_down = mm_down->src[0];
    const ggml_tensor * w_up   = mm_up->src[0];

    const int64_t nt     = x->ne[2];
    const int     n_rows = w_down->ne[1];
    const int     n_lo   = w_up->ne[0];

    const float eps       = ggml_get_op_params_f32(rms, 0);
    const float sc        = ggml_get_op_params_f32(scale, 0);
    const float bias      = ggml_get_op_params_f32(scale, 1);
    const float pre_scale = ggml_get_op_params_f32(pre, 0);

    const int64_t sx1 = x->nb[1] / sizeof(float);
    const int64_t sx2 = x->nb[2] / sizeof(float);
    const int64_t sw1 = w_norm->ne[1] == 1 ? 0 : w_norm->nb[1] / sizeof(float);
    const int64_t sl1 = scale->nb[1] / sizeof(float);
    const int64_t sd1 = pre->nb[1] / sizeof(float);

    ggml_cuda_pool_alloc<float> rstd(ctx.pool(), DSV4_HC*nt);
    ggml_cuda_pool_alloc<float> lo(ctx.pool(), HC_MIX_LO_COPIES*n_lo*nt);

#define HC_MIX_CASE(n) \
    case n: hc_mix_launch<n>(ctx, (const float *) x->data, (const float *) w_norm->data, (const char *) w_down->data, (const char *) w_up->data, \
            rstd.get(), (float *) scale->data, lo.get(), (float *) pre->data, sx1, sx2, sw1, n_rows, n_lo, w_down->nb[1], w_up->nb[1], \
            sl1, sd1, eps, sc, bias, pre_scale, pf, q8, q8_layout); break;

    switch (nt) {
        HC_MIX_CASE(1)
        HC_MIX_CASE(2)
        HC_MIX_CASE(3)
        HC_MIX_CASE(4)
        HC_MIX_CASE(5)
        HC_MIX_CASE(6)
        HC_MIX_CASE(7)
        HC_MIX_CASE(8)
        default: GGML_ABORT("unsupported hc mix batch");
    }
#undef HC_MIX_CASE
#endif // defined(GGML_USE_HIP)
}

#include "ggml-cuda/common-context.cuh"
#include "ggml-cuda/common-launch.cuh"
#include "ggml-cuda/common-reduce.cuh"
#include "ggml.h"
#include "topk-moe.cuh"
#include "fwht.cuh"
#include "mmq-few.cuh"
#include "mmvf.cuh"

#include <cmath>
#include <initializer_list>
#include <unordered_map>
#include <vector>

// Kernel config struct - passed by value to CUDA kernel
struct topk_moe_config {
    bool  use_sigmoid;
    bool  use_sqrt_softplus;
    bool  with_norm;
    bool  delayed_softmax;
    int   n_groups;
    int   n_group_used;
    float norm_bias;
    bool  late_trigger;
};

// Warp-local softmax used for both the pre-top-k logits and the post-top-k delayed path.
template <int experts_per_thread, bool use_limit>
__device__ void softmax_warp_inplace(float (&vals)[experts_per_thread], const int limit, const int lane) {
    float max_val = -INFINITY;

    constexpr int warp_size = ggml_cuda_get_physical_warp_size();

#pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        const int  idx    = lane + i * warp_size;
        const bool active = !use_limit || (idx < limit);
        if (active) {
            max_val = max(max_val, vals[i]);
        }
    }

    max_val = warp_reduce_max<warp_size>(max_val);

    float sum = 0.f;

#pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        const int  idx    = lane + i * warp_size;
        const bool active = !use_limit || (idx < limit);
        if (active) {
            const float val = expf(vals[i] - max_val);
            vals[i]         = val;
            sum += val;
        } else {
            vals[i] = 0.f;
        }
    }

    sum = warp_reduce_sum<warp_size>(sum);

    const float inv_sum = 1.0f / sum;

#pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        const int  idx    = lane + i * warp_size;
        const bool active = !use_limit || (idx < limit);
        if (active) {
            vals[i] *= inv_sum;
        }
    }
}

template <int experts_per_thread, bool use_limit>
__device__ void sigmoid_warp_inplace(float (&vals)[experts_per_thread], const int limit, const int lane) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
#pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        const int  idx    = lane + i * warp_size;
        const bool active = !use_limit || (idx < limit);
        vals[i]           = active ? 1.f / (1.f + expf(-vals[i])) : -INFINITY;
    }
}

template <int experts_per_thread, bool use_limit>
__device__ void sqrt_softplus_warp_inplace(float (&vals)[experts_per_thread], const int limit, const int lane) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
#pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        const int  idx    = lane + i * warp_size;
        const bool active = !use_limit || (idx < limit);
        vals[i]           = active ? sqrtf(vals[i] > 20.0f ? vals[i] : log1pf(expf(vals[i]))) : -INFINITY;
    }
}

// Set -inf for experts outside the top n_group_used groups. Group score is the sum of its top-2 experts (DeepSeek V3).
template <int n_experts, int experts_per_thread>
__device__ void group_mask_warp_inplace(float (&vals)[experts_per_thread], const int n_groups, const int n_group_used, const int lane) {
    const int n_per_group = n_experts / n_groups;

    constexpr int warp_size = ggml_cuda_get_physical_warp_size();

    float score = -INFINITY; // lane g holds the score of group g
    for (int g = 0; g < n_groups; g++) {
        float top1 = -INFINITY;
        float top2 = -INFINITY;
#pragma unroll
        for (int i = 0; i < experts_per_thread; i++) {
            if ((i * warp_size + lane) / n_per_group == g) {
                top2 = fmaxf(top2, fminf(top1, vals[i]));
                top1 = fmaxf(top1, vals[i]);
            }
        }
#pragma unroll
        for (int offset = warp_size / 2; offset > 0; offset >>= 1) {
            const float o1 = ggml_cuda_shfl_xor(top1, offset, warp_size);
            const float o2 = ggml_cuda_shfl_xor(top2, offset, warp_size);
            top2 = fmaxf(fminf(top1, o1), fmaxf(top2, o2));
            top1 = fmaxf(top1, o1);
        }
        if (lane == g) {
            score = top1 + top2;
        }
    }

    // rank of each group, lower index wins ties
    int rank = 0;
    for (int g = 0; g < n_groups; g++) {
        const float other = ggml_cuda_shfl(score, g, warp_size);
        rank += other > score || (other == score && g < lane);
    }
    const auto keep = ggml_cuda_ballot(lane < n_groups && rank < n_group_used);

#pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        const int g = (i * warp_size + lane) / n_per_group;
        if (g >= n_groups || !((keep >> g) & 1)) {
            vals[i] = -INFINITY;
        }
    }
}

static __device__ constexpr int calc_experts_per_thread(int n_experts, int warp_size)
{
    if(n_experts <= warp_size) {
        return 1;
    }
    if(n_experts % warp_size == 0) {
        return n_experts / warp_size;
    }
    return n_experts / warp_size + 1;
}

template <int n_experts, bool has_bias, int experts_per_thread>
static __device__ __forceinline__ void topk_moe_select(float (&wt)[experts_per_thread],
                                                       float *               weights,
                                                       int32_t *             ids,
                                                       const float *         bias,
                                                       const int             n_expert_used,
                                                       const float           clamp_val,
                                                       const float           scale_val,
                                                       const topk_moe_config config) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();

    if (!config.delayed_softmax) {
        if (config.use_sigmoid) {
           sigmoid_warp_inplace<experts_per_thread, false>(wt, n_experts, threadIdx.x);
        } else if (config.use_sqrt_softplus) {
           sqrt_softplus_warp_inplace<experts_per_thread, false>(wt, n_experts, threadIdx.x);
        } else {
           softmax_warp_inplace<experts_per_thread, false>(wt, n_experts, threadIdx.x);
        }
    }

    // Sanitize NaN to -FLT_MAX so the iterative argmax produces unique expert IDs.
    // NaN comparisons always return false, which would cause the same expert to be
    // selected repeatedly. -FLT_MAX compares normally and is still excluded by the
    // -INFINITY sentinel used after each selection round.
    // More relevant for the cuBLAS path. See https://github.com/ggml-org/llama.cpp/issues/19659
#pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        if (__isnanf(wt[i])) {
            wt[i] = -FLT_MAX;
        }
    }

    // selection_wt is only needed when bias is present (selection uses wt + bias)
    // when no bias, we use wt directly for both selection and weight values
    [[maybe_unused]] float selection_wt[has_bias ? experts_per_thread : 1];

    if constexpr (has_bias) {
#pragma unroll
        for (int i = 0; i < experts_per_thread; i++) {
            selection_wt[i] = -INFINITY;
        }
#pragma unroll
        for (int i = 0; i < n_experts; i += warp_size) {
            const int expert = i + threadIdx.x;
            selection_wt[i / warp_size] =
                (n_experts % warp_size == 0 || expert < n_experts) ? wt[i / warp_size] + bias[expert] : -INFINITY;
            if (__isnanf(selection_wt[i / warp_size])) {
                selection_wt[i / warp_size] = -FLT_MAX;
            }
        }
    }

    // without bias, masking wt is safe: the matcher ensures the kept groups hold all used experts
    if (config.n_groups > 0) {
        if constexpr (has_bias) {
            group_mask_warp_inplace<n_experts>(selection_wt, config.n_groups, config.n_group_used, threadIdx.x);
        } else {
            group_mask_warp_inplace<n_experts>(wt, config.n_groups, config.n_group_used, threadIdx.x);
        }
    }

    //at this point, each thread holds either a portion of the softmax distribution
    //or the raw logits. We do the argmax reduce over n_expert_used, each time marking
    //the expert weight as -inf to exclude from the next iteration

    float wt_sum = 0.f;

    float output_weights[experts_per_thread];

#pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        output_weights[i] = 0.f;
    }

    static_assert(experts_per_thread <= 32, "removed holds one bit per slot");
    uint32_t removed = 0;

    if (!config.late_trigger) {
        ggml_cuda_pdl_lc();
    }
    // indexing output_weights by the unrolled kb keeps the arrays in registers
#pragma unroll
    for (int kb = 0; kb < experts_per_thread; kb++) {
        if (kb * warp_size >= n_expert_used) {
            break;
        }
        for (int kk = 0; kk < warp_size && kb * warp_size + kk < n_expert_used; kk++) {
            const int k = kb * warp_size + kk;

            float max_val;
            int   max_expert = threadIdx.x;

            if constexpr (has_bias) {
                max_val         = wt[0];
                float max_val_s = (removed & 1) ? -INFINITY : selection_wt[0];

#pragma unroll
                for (int i = 1; i < experts_per_thread; i++) {
                    const int   expert = threadIdx.x + i * warp_size;
                    const float val_s  = ((removed >> i) & 1) ? -INFINITY : selection_wt[i];
                    if ((n_experts % warp_size == 0 || expert < n_experts) && val_s > max_val_s) {
                        max_val    = wt[i];
                        max_val_s  = val_s;
                        max_expert = expert;
                    }
                }

#pragma unroll
                for (int mask = warp_size / 2; mask > 0; mask /= 2) {
                    const float val    = ggml_cuda_shfl_xor(max_val, mask, warp_size);
                    const float val_s  = ggml_cuda_shfl_xor(max_val_s, mask, warp_size);
                    const int   expert = ggml_cuda_shfl_xor(max_expert, mask, warp_size);
                    if (val_s > max_val_s || (val_s == max_val_s && expert < max_expert)) {
                        max_val    = val;
                        max_val_s  = val_s;
                        max_expert = expert;
                    }
                }
            } else {
                max_val = (removed & 1) ? -INFINITY : wt[0];

#pragma unroll
                for (int i = 1; i < experts_per_thread; i++) {
                    const int   expert = threadIdx.x + i * warp_size;
                    const float val    = ((removed >> i) & 1) ? -INFINITY : wt[i];
                    if ((n_experts % warp_size == 0 || expert < n_experts) && val > max_val) {
                        max_val    = val;
                        max_expert = expert;
                    }
                }

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
                // the largest value, then the lowest expert, as the float comparisons see them (adding 0 makes -0 and, with FTZ, denormals 0)
                const uint32_t bits = __float_as_uint(__fadd_rn(max_val, 0.0f));
                const uint32_t key  = (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
                const uint32_t kmax = __reduce_max_sync(0xFFFFFFFF, key);
                max_expert = (int) __reduce_min_sync(0xFFFFFFFF, key == kmax ? (uint32_t) max_expert : 0xFFFFFFFFu);
                max_val    = __shfl_sync(0xFFFFFFFF, max_val, max_expert & (warp_size - 1), warp_size);
#else
#pragma unroll
                for (int mask = warp_size / 2; mask > 0; mask /= 2) {
                    const float val    = ggml_cuda_shfl_xor(max_val, mask, warp_size);
                    const int   expert = ggml_cuda_shfl_xor(max_expert, mask, warp_size);
                    if (val > max_val || (val == max_val && expert < max_expert)) {
                        max_val    = val;
                        max_expert = expert;
                    }
                }
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
            }

            if (kk == (int) threadIdx.x) {
                output_weights[kb] = max_val;
            }

            if ((max_expert & (warp_size - 1)) == threadIdx.x) {
                removed |= 1u << (max_expert / warp_size);
                ids[k] = max_expert;
                if (config.with_norm) {
                    wt_sum += max_val;
                }
            }
        }
    }

    if (config.with_norm) {
        wt_sum              = warp_reduce_sum<warp_size>(wt_sum);
        wt_sum              = max(wt_sum, clamp_val) + config.norm_bias;
        const float inv_sum = 1.0f / wt_sum;

        for (int i = 0; i < experts_per_thread; i++) {
            output_weights[i] *= inv_sum;
        }
    }

    if (config.delayed_softmax) {
        softmax_warp_inplace<experts_per_thread, true>(output_weights, n_expert_used, threadIdx.x);
    }

#pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        const int idx = i * warp_size + threadIdx.x;
        if (idx < n_expert_used) {
            weights[idx] = output_weights[i] * scale_val;
        }
    }
}

/*
    This kernel does the following:
    1. optionally softmax over the logits per token [n_experts, n_tokens]
    2. argmax reduce over the top-k (n_experts_used) logits
    3. write weights + ids to global memory
    4. optionally normalize the weights or apply softmax over the selected logits

    It is intended as fusion of softmax->top-k->get_rows pipeline for MoE models
*/
template <int n_experts, bool has_bias>
__launch_bounds__(TOPK_MOE_ROWS_PER_BLOCK * ggml_cuda_get_physical_warp_size(), 1)
__global__ void topk_moe_cuda(const float *         logits,
                              float *               weights,
                              int32_t *             ids,
                              float *               bias,
                              const int             n_rows,
                              const int             n_expert_used,
                              const float           clamp_val,
                              const float           scale_val,
                              const topk_moe_config config) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();

#if defined(GGML_USE_MUSA)
    // MUSA: every warp of a partially filled block must reach the barrier below.
    const int row = MIN(blockIdx.x * blockDim.y + threadIdx.y, n_rows - 1);
#else
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
#endif // defined(GGML_USE_MUSA)
    if (row >= n_rows) {
        return;
    }

    logits += n_experts * row;
    weights += n_expert_used * row;
    ids += n_experts * row;

    constexpr int experts_per_thread = calc_experts_per_thread(n_experts, warp_size);

    float wt[experts_per_thread];

    // Initialize all slots to -INFINITY
#pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        wt[i] = -INFINITY;
    }

    ggml_cuda_pdl_sync();
#pragma unroll
    for (int i = 0; i < n_experts; i += warp_size) {
        const int expert  = i + threadIdx.x;
        wt[i / warp_size] = (n_experts % warp_size == 0 || expert < n_experts) ? logits[expert] : -INFINITY;
    }

    // Weights and IDs can alias logits, so wait until every row in the block reads its logits.
    __syncthreads();

    topk_moe_select<n_experts, has_bias>(wt, weights, ids, bias, n_expert_used, clamp_val, scale_val, config);
}

#define MOE_ROUTER_BLOCK_SIZE 256
#define MOE_ROUTER_MAX_ITER   4

static __device__ __forceinline__ float4 moe_router_bf16x4_to_f32(const uint2 u) {
    return make_float4(
        __uint_as_float((u.x & 0xFFFFu) << 16),
        __uint_as_float(u.x & 0xFFFF0000u),
        __uint_as_float((u.y & 0xFFFFu) << 16),
        __uint_as_float(u.y & 0xFFFF0000u));
}

static __global__ void moe_router_check_pack_bf16(const uint32_t * __restrict__ src, uint16_t * __restrict__ dst,
        const size_t n_elems, uint32_t * __restrict__ has_low16) {
    const size_t idx    = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    const size_t stride = (size_t) gridDim.x * blockDim.x;
    uint32_t bad = 0;
    for (size_t i = idx; i < n_elems; i += stride) {
        const uint32_t v = src[i];
        bad |= (v & 0xFFFFu);
        dst[i] = (uint16_t) (v >> 16);
    }
    if (bad != 0) {
        atomicOr(has_low16, 1u);
    }
}

// The router MUL_MAT computes each logit as mul_mat_vec_f does with 256 threads, so the logits match the unfused path bit for bit.
// It launches its dependents only on exit: an early expert MUL_MAT_ID fills every SM and stalls a concurrent shared expert branch.
template <int ncols_dst, int n_experts, bool use_bf16>
__launch_bounds__(MOE_ROUTER_BLOCK_SIZE, 1)
__global__ void moe_router_topk_f32(const void *          x_ptr,
                                    const float *         y_ptr,
                                    float *               logits,
                                    float *               weights,
                                    int32_t *             ids,
                                    block_q8_1 *          y_q8_1,
                                    unsigned int *        counter,
                                    const int             niter,
                                    const int             stride_row4,
                                    const int             stride_col_y4,
                                    const int             n_expert_used,
                                    const float           clamp_val,
                                    const float           scale_val,
                                    const topk_moe_config config) {
    constexpr int warp_size  = ggml_cuda_get_physical_warp_size();
    constexpr int block_size = MOE_ROUTER_BLOCK_SIZE;
    constexpr int nwarps     = block_size / warp_size;
    static_assert(warp_size == 32, "one q8_1 block is 8 threads of one warp");

    const int row = blockIdx.x;
    const int tid = threadIdx.y*warp_size + threadIdx.x;

    [[maybe_unused]] uint2  xbf[use_bf16 ? MOE_ROUTER_MAX_ITER : 1];
    [[maybe_unused]] float4 xf [use_bf16 ? 1 : MOE_ROUTER_MAX_ITER];
    if constexpr (use_bf16) {
        const uint2 * x2 = (const uint2 *) x_ptr + int64_t(row)*stride_row4;
#pragma unroll
        for (int it = 0; it < MOE_ROUTER_MAX_ITER; ++it) {
            if (it < niter) {
                xbf[it] = x2[it*block_size + tid];
            }
        }
    } else {
        const float4 * x4 = (const float4 *) x_ptr + int64_t(row)*stride_row4;
#pragma unroll
        for (int it = 0; it < MOE_ROUTER_MAX_ITER; ++it) {
            if (it < niter) {
                xf[it] = x4[it*block_size + tid];
            }
        }
    }

    ggml_cuda_pdl_sync();

    const float4 * y4 = (const float4 *) y_ptr;
    float sumf[ncols_dst] = {0.0f};
#pragma unroll
    for (int it = 0; it < MOE_ROUTER_MAX_ITER; ++it) {
        if (it < niter) {
            const int    col4 = it*block_size + tid;
            const float4 tmpx = use_bf16 ? moe_router_bf16x4_to_f32(xbf[it]) : xf[it];
#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
                const float4 tmpy = y4[j*stride_col_y4 + col4];
                float s = sumf[j];
                s = fmaf(tmpx.x, tmpy.x, s);
                s = fmaf(tmpx.y, tmpy.y, s);
                s = fmaf(tmpx.z, tmpy.z, s);
                s = fmaf(tmpx.w, tmpy.w, s);
                sumf[j] = s;
            }
        }
    }

    if (y_q8_1 != nullptr && row < ncols_dst*niter) {
        const int    jq   = row / niter;
        const int    col4 = (row % niter)*block_size + tid;
        const float4 v    = y4[jq*stride_col_y4 + col4];

        float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
#pragma unroll
        for (int offset = 4; offset > 0; offset >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFF, amax, offset, warp_size));
        }

        const float  d  = amax / 127.0f;
        const int8_t q0 = amax == 0.0f ? 0 : roundf(v.x / d);
        const int8_t q1 = amax == 0.0f ? 0 : roundf(v.y / d);
        const int8_t q2 = amax == 0.0f ? 0 : roundf(v.z / d);
        const int8_t q3 = amax == 0.0f ? 0 : roundf(v.w / d);

        int sum = (int) q0 + (int) q1 + (int) q2 + (int) q3;
#pragma unroll
        for (int offset = 4; offset > 0; offset >>= 1) {
            sum += __shfl_xor_sync(0xFFFFFFFF, sum, offset, warp_size);
        }

        const int64_t i_cont = int64_t(jq)*niter*block_size*4 + 4*col4;
        block_q8_1 *  yb     = y_q8_1 + i_cont / QK8_1;
        const int     iqs    = i_cont % QK8_1;
        *(char4 *) (yb->qs + iqs) = make_char4(q0, q1, q2, q3);
        if (iqs == 0) {
            yb->ds = make_half2(d, d * sum);
        }
    }

    __shared__ float buf_iw[ncols_dst*nwarps];
#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
        sumf[j] = warp_reduce_sum<warp_size, true>(sumf[j]);
        if (threadIdx.x == 0) {
            buf_iw[j*nwarps + threadIdx.y] = sumf[j];
        }
    }
    __syncthreads();
    if (tid < ncols_dst) {
        float value = 0.0f;
#pragma unroll
        for (int w = 0; w < nwarps; ++w) {
            value += buf_iw[tid*nwarps + w];
        }
        logits[tid*n_experts + row] = value;
    }

    __shared__ bool is_last;
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA
    __syncthreads();
    if (tid == 0) {
        unsigned int old;
        asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;" : "=r"(old) : "l"(counter) : "memory");
        is_last = (old == gridDim.x - 1);
        if (is_last) {
            *counter = 0;
        }
    }
    __syncthreads();
    if (!is_last) {
        return;
    }
#else
    __threadfence();
    __syncthreads();
    if (tid == 0) {
        is_last = atomicAdd(counter, 1u) == gridDim.x - 1;
    }
    __syncthreads();
    if (!is_last) {
        return;
    }
    if (tid == 0) {
        *counter = 0;
    }
    __threadfence();
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA

    constexpr int experts_per_thread = calc_experts_per_thread(n_experts, warp_size);

    const int r = threadIdx.y;
    float wt[experts_per_thread];
#pragma unroll
    for (int i = 0; i < experts_per_thread; i++) {
        wt[i] = -INFINITY;
    }
    if (r < ncols_dst) {
#pragma unroll
        for (int i = 0; i < n_experts; i += warp_size) {
            const int expert  = i + threadIdx.x;
            wt[i / warp_size] = (n_experts % warp_size == 0 || expert < n_experts) ? __ldcg(logits + r*n_experts + expert) : -INFINITY;
        }
    }

    // Weights and IDs can alias logits, so wait until every row in the block reads its logits.
    __syncthreads();

    if (r < ncols_dst) {
        topk_moe_select<n_experts, false>(wt, weights + n_expert_used*r, ids + n_experts*r, nullptr, n_expert_used, clamp_val,
                                          scale_val, config);
    }
}

template<bool has_bias>
static void launch_topk_moe_cuda(ggml_backend_cuda_context & ctx,
                                 const float *               logits,
                                 float *                     weights,
                                 int32_t *                   ids,
                                 float *                     bias,
                                 const int                   n_rows,
                                 const int                   n_expert,
                                 const int                   n_expert_used,
                                 const float                 clamp_val,
                                 const float                 scale_val,
                                 const topk_moe_config       config) {
    GGML_ASSERT(!(config.with_norm && config.delayed_softmax) &&
                "delayed softmax is not supported with weight normalization");
    const int    rows_per_block = TOPK_MOE_ROWS_PER_BLOCK;
    const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;
    dim3         grid_dims((n_rows + rows_per_block - 1) / rows_per_block, 1, 1);
    dim3         block_dims(warp_size, rows_per_block, 1);
    cudaStream_t stream = ctx.stream();
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, stream);

    switch (n_expert) {
        case 1:
            ggml_cuda_kernel_launch(topk_moe_cuda<1, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config);
            break;
        case 2:
            ggml_cuda_kernel_launch(topk_moe_cuda<2, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config);
            break;
        case 4:
            ggml_cuda_kernel_launch(topk_moe_cuda<4, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config);
            break;
        case 8:
            ggml_cuda_kernel_launch(topk_moe_cuda<8, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config);
            break;
        case 16:
            ggml_cuda_kernel_launch(topk_moe_cuda<16, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config);
            break;
        case 32:
            ggml_cuda_kernel_launch(topk_moe_cuda<32, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config);
            break;
        case 64:
            ggml_cuda_kernel_launch(topk_moe_cuda<64, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config);
            break;
        case 128:
            ggml_cuda_kernel_launch(topk_moe_cuda<128, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config);
            break;
        case 256:
            ggml_cuda_kernel_launch(topk_moe_cuda<256, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config);
            break;
        case 288: // StepFun 3.7
            ggml_cuda_kernel_launch(topk_moe_cuda<288, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config);
            break;
        case 384: // DeepSeek V4.1
            ggml_cuda_kernel_launch(topk_moe_cuda<384, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config);
            break;
        case 512:
            ggml_cuda_kernel_launch(topk_moe_cuda<512, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config);
            break;
        case 576:
            ggml_cuda_kernel_launch(topk_moe_cuda<576, has_bias>, launch_params,
                logits, weights, ids, bias, n_rows, n_expert_used, clamp_val, scale_val, config);
            break;
        default:
            GGML_ASSERT(false && "fatal error");
    }
}

void ggml_cuda_op_topk_moe(ggml_backend_cuda_context &     ctx,
                           const ggml_tensor *             logits,
                           ggml_tensor *                   weights,
                           ggml_tensor *                   ids,
                           const ggml_tensor *             denom,
                           const ggml_tensor *             scale,
                           const ggml_tensor *             bias,
                           const ggml_cuda_topk_moe_args & args) {
    GGML_ASSERT(logits->type == GGML_TYPE_F32);
    GGML_ASSERT(weights->type == GGML_TYPE_F32);
    GGML_ASSERT(ids->type == GGML_TYPE_I32);

    const int n_experts = logits->ne[0];
    const int n_rows    = logits->ne[1];

    const float * logits_d  = (const float *) logits->data;
    float *       weights_d = (float *) weights->data;
    int32_t *     ids_d     = (int32_t *) ids->data;
    float *       bias_d    = bias ? (float *) bias->data : nullptr;

    float scale_val = scale ? ggml_get_op_params_f32(scale, 0) : 1.0f;

    GGML_ASSERT(ids->nb[1] / ggml_type_size(ids->type) == (size_t) n_experts);

    const int n_expert_used = weights->ne[1];

    const bool with_norm = denom != nullptr;

    // the sum is clamped from below (CLAMP) or gets an additive bias (SCALE with scale 1)
    float clamp_val = -INFINITY;
    float norm_bias = 0.0f;
    if (denom && denom->op == GGML_OP_SCALE) {
        norm_bias = ggml_get_op_params_f32(denom, 1);
    } else if (denom) {
        clamp_val = ggml_get_op_params_f32(denom, 0);
    }

    topk_moe_config config;
    config.use_sigmoid       = args.sigmoid;
    config.use_sqrt_softplus = args.sqrt_softplus;
    config.with_norm         = with_norm;
    config.delayed_softmax   = args.delayed_softmax;
    config.n_groups          = args.n_groups;
    config.n_group_used      = args.n_group_used;
    config.norm_bias         = norm_bias;
    config.late_trigger      = false;

    if (bias) {
        launch_topk_moe_cuda<true>(ctx, logits_d, weights_d, ids_d, bias_d, n_rows, n_experts, n_expert_used, clamp_val,
                             scale_val, config);
    } else {
        launch_topk_moe_cuda<false>(ctx, logits_d, weights_d, ids_d, bias_d, n_rows, n_experts, n_expert_used, clamp_val,
                             scale_val, config);
    }
}

bool ggml_cuda_should_use_topk_moe(const ggml_tensor * gating_op,
                                   const ggml_tensor * weights,
                                   const ggml_tensor * logits,
                                   const ggml_tensor * ids) {
    // must match an instantiation of launch_topk_moe_cuda: a power of 2 up to 512,
    // or one of the non-power-of-2 expert counts of supported models
    const int n_expert = ids->nb[1] / ids->nb[0];
    if (((n_expert & (n_expert - 1)) != 0 || n_expert > 512) && n_expert != 288 && n_expert != 384 && n_expert != 576) {
        return false;
    }

    if (!ggml_is_contiguous(weights) || !ggml_is_contiguous(logits)) {
        return false;
    }

    // the fused kernel reads and writes F32 only
    if (weights->type != GGML_TYPE_F32 || logits->type != GGML_TYPE_F32) {
        return false;
    }

    if (gating_op->op == GGML_OP_SOFT_MAX) {
        const ggml_tensor * softmax  = gating_op;
        float               scale    = 1.0f;
        float               max_bias = 0.0f;

        memcpy(&scale, (const float *) softmax->op_params + 0, sizeof(float));
        memcpy(&max_bias, (const float *) softmax->op_params + 1, sizeof(float));

        if (!ggml_is_contiguous(softmax->src[0])) {
            return false;
        }

        if (scale != 1.0f || max_bias != 0.0f) {
            return false;
        }

        // don't fuse when masks or sinks are present
        if (softmax->src[1] || softmax->src[2]) {
            return false;
        }
    } else if (gating_op->op == GGML_OP_UNARY) {
        ggml_unary_op op = ggml_get_unary_op(gating_op);

        if (op != GGML_UNARY_OP_SIGMOID && op != GGML_UNARY_OP_SOFTPLUS) {
            return false;
        }
    }

    return true;
}

#define MOE_ROUTER_MAX_NCOLS 4096

struct ggml_cuda_moe_router_bf16_entry {
    const ggml_backend_buffer * buffer = nullptr;
    size_t                      src_nbytes = 0;
    void *                      ptr        = nullptr;
    size_t                      nbytes     = 0;
};

struct ggml_cuda_moe_router_bf16_arena {
    char * base   = nullptr;
    size_t usable = 0;
    size_t used   = 0;
};

struct ggml_cuda_moe_router_state {
    unsigned int * counters    = nullptr; // one per stream, reset to 0 by each last block
    block_q8_1 *   q8_1        = nullptr;
    const void *   src1_data   = nullptr;
    size_t         src1_nbytes = 0;
    int64_t        ne10        = 0;
    int64_t        nrows       = 0;
    cudaStream_t   pack_stream = nullptr;
    uint32_t *     pack_flag   = nullptr;
    std::vector<ggml_cuda_moe_router_bf16_arena> arenas;
    std::unordered_map<const void *, ggml_cuda_moe_router_bf16_entry> bf16_cache;
};

static ggml_cuda_moe_router_state & ggml_cuda_moe_router_get(ggml_backend_cuda_context & ctx) {
    if (ctx.moe_router == nullptr) {
        ggml_cuda_set_device(ctx.device);
        cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
        CUDA_CHECK(cudaThreadExchangeStreamCaptureMode(&mode));
        auto * st = new ggml_cuda_moe_router_state;
        CUDA_CHECK(cudaMalloc(&st->counters, GGML_CUDA_MAX_STREAMS*sizeof(unsigned int)));
        CUDA_CHECK(cudaMemset(st->counters, 0, GGML_CUDA_MAX_STREAMS*sizeof(unsigned int)));
        CUDA_CHECK(cudaMalloc(&st->q8_1, MMVF_MAX_BATCH_SIZE*(MOE_ROUTER_MAX_NCOLS/QK8_1)*sizeof(block_q8_1)));
        CUDA_CHECK(cudaStreamCreateWithFlags(&st->pack_stream, cudaStreamNonBlocking));
        CUDA_CHECK(cudaMalloc(&st->pack_flag, sizeof(uint32_t)));
        CUDA_CHECK(cudaThreadExchangeStreamCaptureMode(&mode));
        ctx.moe_router = st;
    }
    return *ctx.moe_router;
}

static bool moe_router_is_static_f32_weight(const ggml_tensor * w) {
    if (w == nullptr || w->type != GGML_TYPE_F32 || !ggml_is_contiguous(w) || !ggml_is_matrix(w)) {
        return false;
    }
    const ggml_tensor * root = w->view_src ? w->view_src : w;
    if (root->op != GGML_OP_NONE || root->buffer == nullptr || ggml_backend_buffer_is_host(root->buffer) ||
            ggml_backend_buffer_get_usage(root->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS ||
            (root->flags & GGML_TENSOR_FLAG_PARAM)) {
        return false;
    }
    return w->ne[1] == 256 && w->ne[0] % (4*MOE_ROUTER_BLOCK_SIZE) == 0 && w->ne[0] <= MOE_ROUTER_MAX_NCOLS;
}

static const void * moe_router_bf16_cache_get(ggml_backend_cuda_context & ctx, const ggml_tensor * w) {
    if (!moe_router_is_static_f32_weight(w)) {
        return nullptr;
    }
    ggml_cuda_moe_router_state & st = ggml_cuda_moe_router_get(ctx);
    const size_t src_nb = ggml_nbytes(w);
    auto it = st.bf16_cache.find(w->data);
    if (it != st.bf16_cache.end() && it->second.buffer == w->buffer && it->second.src_nbytes == src_nb) {
        return it->second.ptr;
    }

    const size_t n_elems = (size_t) w->ne[0] * (size_t) w->ne[1];
    const size_t dst_nb  = n_elems * sizeof(uint16_t);
    const size_t aligned = (dst_nb + 255) & ~(size_t) 255;

    ggml_cuda_set_device(ctx.device);
    cudaStreamCaptureMode cap_mode = cudaStreamCaptureModeRelaxed;
    CUDA_CHECK(cudaThreadExchangeStreamCaptureMode(&cap_mode));

    constexpr size_t arena_size = 48ull*1024*1024;
    ggml_cuda_moe_router_bf16_arena * arena = nullptr;
    bool new_arena = false;
    for (auto & a : st.arenas) {
        if (a.used + aligned <= a.usable) {
            arena = &a;
            break;
        }
    }
    if (arena == nullptr) {
        const size_t usable = std::max(arena_size, aligned);
        char * base = nullptr;
        if (cudaMalloc(&base, usable) != cudaSuccess) {
            CUDA_CHECK(cudaThreadExchangeStreamCaptureMode(&cap_mode));
            return nullptr;
        }
        st.arenas.push_back({base, usable, 0});
        arena = &st.arenas.back();
        new_arena = true;
    }

    void * dst = arena->base + arena->used;
    CUDA_CHECK(cudaMemsetAsync(st.pack_flag, 0, sizeof(uint32_t), st.pack_stream));
    const int nblocks = (int) std::min<size_t>((n_elems + 255) / 256, 2048);
    moe_router_check_pack_bf16<<<nblocks, 256, 0, st.pack_stream>>>(
        (const uint32_t *) w->data, (uint16_t *) dst, n_elems, st.pack_flag);
    uint32_t has_low16 = 1;
    CUDA_CHECK(cudaMemcpyAsync(&has_low16, st.pack_flag, sizeof(uint32_t), cudaMemcpyDeviceToHost, st.pack_stream));
    CUDA_CHECK(cudaStreamSynchronize(st.pack_stream));

    ggml_cuda_moe_router_bf16_entry ent;
    ent.buffer     = w->buffer;
    ent.src_nbytes = src_nb;
    if (has_low16 == 0) {
        arena->used += aligned;
        ent.ptr      = dst;
        ent.nbytes   = dst_nb;
    } else if (new_arena && arena->used == 0) {
        CUDA_CHECK(cudaFree(arena->base));
        st.arenas.pop_back();
    }
    CUDA_CHECK(cudaThreadExchangeStreamCaptureMode(&cap_mode));
    st.bf16_cache[w->data] = ent;
    return ent.ptr;
}

bool ggml_cuda_should_fuse_moe_router(const ggml_tensor * router, const ggml_tensor * weights, const ggml_cuda_topk_moe_args & args) {
    static const bool disabled = [] {
        const char * env = getenv("GGML_CUDA_DISABLE_MOE_ROUTER_FUSION");
        return env != nullptr && atoi(env) != 0;
    }();
    if (disabled || router->op != GGML_OP_MUL_MAT || args.delayed_softmax || args.prob_bias || args.n_groups > 0) {
        return false;
    }

    const ggml_tensor * src0 = router->src[0];
    const ggml_tensor * src1 = router->src[1];
    if ((src0->type != GGML_TYPE_F32 && src0->type != GGML_TYPE_BF16) || src1->type != GGML_TYPE_F32 || router->type != GGML_TYPE_F32 ||
            ggml_get_src_scale(router, 0) != nullptr || ggml_cuda_op_mul_mat_use_fwht(router)) {
        return false;
    }
    const size_t align0 = src0->type == GGML_TYPE_BF16 ? sizeof(uint2) : sizeof(float4);
    if (!ggml_is_contiguous(src0) || !ggml_is_matrix(src0) || !ggml_is_matrix(src1) || !ggml_is_contiguous(router) ||
            src1->nb[0] != sizeof(float) || src1->nb[1] % sizeof(float4) != 0 ||
            !ggml_cuda_is_aligned(src0, align0) || !ggml_cuda_is_aligned(src1, sizeof(float4))) {
        return false;
    }

    const int64_t ncols     = src0->ne[0];
    const int64_t n_experts = src0->ne[1];
    const int64_t ntok      = src1->ne[1];
    if (ncols % (4*MOE_ROUTER_BLOCK_SIZE) != 0 || ncols > MOE_ROUTER_MAX_NCOLS || n_experts != 256 ||
            ntok < 1 || ntok > MMVF_MAX_BATCH_SIZE || weights->ne[1] > n_experts) {
        return false;
    }

    // the logits must match the unfused mul_mat_vec_f path
    const int cc        = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;
    return warp_size == 32 && !ggml_cuda_should_use_mmq_few(src0, src1, nullptr, router, cc) &&
        ggml_cuda_should_use_mmvf(src0, src1->type, router->type, cc, warp_size, ntok, /*mul_mat_id =*/ false);
}

template <int ncols_dst>
static void launch_moe_router_topk(const ggml_cuda_kernel_launch_params & lp, const void * x, bool is_bf16, const float * y, float * logits,
        float * weights, int32_t * ids, block_q8_1 * y_q8_1, unsigned int * counter, int niter, int stride_row4, int stride_col_y4,
        int n_expert_used, float clamp_val, float scale_val, const topk_moe_config & config) {
    if (is_bf16) {
        ggml_cuda_kernel_launch(moe_router_topk_f32<ncols_dst, 256, true>, lp,
            x, y, logits, weights, ids, y_q8_1, counter, niter, stride_row4, stride_col_y4, n_expert_used, clamp_val, scale_val, config);
    } else {
        ggml_cuda_kernel_launch(moe_router_topk_f32<ncols_dst, 256, false>, lp,
            x, y, logits, weights, ids, y_q8_1, counter, niter, stride_row4, stride_col_y4, n_expert_used, clamp_val, scale_val, config);
    }
}

void ggml_cuda_op_moe_router_topk(ggml_backend_cuda_context &     ctx,
                                  const ggml_tensor *             router,
                                  ggml_tensor *                   weights,
                                  ggml_tensor *                   ids,
                                  const ggml_tensor *             denom,
                                  const ggml_tensor *             scale,
                                  const ggml_cuda_topk_moe_args & args) {
    const ggml_tensor * src0 = router->src[0];
    const ggml_tensor * src1 = router->src[1];

    const int n_experts     = src0->ne[1];
    const int ncols         = src0->ne[0];
    const int ntok          = src1->ne[1];
    const int n_expert_used = weights->ne[1];

    GGML_ASSERT(ids->nb[1] / ggml_type_size(ids->type) == (size_t) n_experts);

    float clamp_val = -INFINITY;
    float norm_bias = 0.0f;
    if (denom && denom->op == GGML_OP_SCALE) {
        norm_bias = ggml_get_op_params_f32(denom, 1);
    } else if (denom) {
        clamp_val = ggml_get_op_params_f32(denom, 0);
    }

    topk_moe_config config;
    config.use_sigmoid       = args.sigmoid;
    config.use_sqrt_softplus = args.sqrt_softplus;
    config.with_norm         = denom != nullptr;
    config.delayed_softmax   = false;
    config.n_groups          = 0;
    config.n_group_used      = 0;
    config.norm_bias         = norm_bias;
    config.late_trigger      = true;

    const float scale_val = scale ? ggml_get_op_params_f32(scale, 0) : 1.0f;

    ggml_cuda_moe_router_state & st = ggml_cuda_moe_router_get(ctx);

    const bool write_q8_1 = ggml_is_contiguous(src1);
    if (write_q8_1) {
        st.src1_data   = src1->data;
        st.src1_nbytes = ggml_nbytes(src1);
        st.ne10        = ncols;
        st.nrows       = ntok;
    }

    const void * x       = src0->data;
    bool         is_bf16 = src0->type == GGML_TYPE_BF16;
    int          stride_row4 = src0->nb[1] / (is_bf16 ? sizeof(uint2) : sizeof(float4));
    if (!is_bf16) {
        if (const void * bf16_ptr = moe_router_bf16_cache_get(ctx, src0)) {
            x           = bf16_ptr;
            is_bf16     = true;
            stride_row4 = ncols / 4;
        }
    }

    const int niter         = ncols / (4*MOE_ROUTER_BLOCK_SIZE);
    const int stride_col_y4 = src1->nb[1] / sizeof(float4);

    const ggml_cuda_kernel_launch_params lp = ggml_cuda_kernel_launch_params(
        dim3(n_experts), dim3(WARP_SIZE, MOE_ROUTER_BLOCK_SIZE/WARP_SIZE), 0, ctx.stream());

    const float *  y       = (const float *) src1->data;
    float *        logits  = (float *) router->data;
    float *        w       = (float *) weights->data;
    int32_t *      ids_d   = (int32_t *) ids->data;
    block_q8_1 *   y_q8_1  = write_q8_1 ? st.q8_1 : nullptr;
    unsigned int * counter = st.counters + ctx.curr_stream_no;

    switch (ntok) {
        case 1: launch_moe_router_topk<1>(lp, x, is_bf16, y, logits, w, ids_d, y_q8_1, counter, niter, stride_row4, stride_col_y4, n_expert_used, clamp_val, scale_val, config); break;
        case 2: launch_moe_router_topk<2>(lp, x, is_bf16, y, logits, w, ids_d, y_q8_1, counter, niter, stride_row4, stride_col_y4, n_expert_used, clamp_val, scale_val, config); break;
        case 3: launch_moe_router_topk<3>(lp, x, is_bf16, y, logits, w, ids_d, y_q8_1, counter, niter, stride_row4, stride_col_y4, n_expert_used, clamp_val, scale_val, config); break;
        case 4: launch_moe_router_topk<4>(lp, x, is_bf16, y, logits, w, ids_d, y_q8_1, counter, niter, stride_row4, stride_col_y4, n_expert_used, clamp_val, scale_val, config); break;
        case 5: launch_moe_router_topk<5>(lp, x, is_bf16, y, logits, w, ids_d, y_q8_1, counter, niter, stride_row4, stride_col_y4, n_expert_used, clamp_val, scale_val, config); break;
        case 6: launch_moe_router_topk<6>(lp, x, is_bf16, y, logits, w, ids_d, y_q8_1, counter, niter, stride_row4, stride_col_y4, n_expert_used, clamp_val, scale_val, config); break;
        case 7: launch_moe_router_topk<7>(lp, x, is_bf16, y, logits, w, ids_d, y_q8_1, counter, niter, stride_row4, stride_col_y4, n_expert_used, clamp_val, scale_val, config); break;
        case 8: launch_moe_router_topk<8>(lp, x, is_bf16, y, logits, w, ids_d, y_q8_1, counter, niter, stride_row4, stride_col_y4, n_expert_used, clamp_val, scale_val, config); break;
        default: GGML_ABORT("fatal error");
    }
}

const void * ggml_cuda_moe_router_q8_1(ggml_backend_cuda_context & ctx, const ggml_tensor * src1) {
    const ggml_cuda_moe_router_state * st = ctx.moe_router;
    if (st == nullptr || st->src1_data == nullptr || st->src1_data != src1->data || src1->type != GGML_TYPE_F32 ||
            !ggml_is_contiguous(src1) || src1->ne[0] != st->ne10 || ggml_nrows(src1) != st->nrows) {
        return nullptr;
    }
    return st->q8_1;
}

void ggml_cuda_moe_router_invalidate(ggml_backend_cuda_context & ctx, const ggml_tensor * node) {
    ggml_cuda_moe_router_state * st = ctx.moe_router;
    if (st == nullptr || st->src1_data == nullptr || node->data == nullptr) {
        return;
    }
    const char * lo  = (const char *) st->src1_data;
    const char * hi  = lo + st->src1_nbytes;
    const char * nlo = (const char *) node->data;
    const char * nhi = nlo + ggml_nbytes(node);
    if (nlo < hi && lo < nhi) {
        st->src1_data = nullptr;
    }
}

void ggml_cuda_moe_router_reset(ggml_backend_cuda_context & ctx) {
    if (ctx.moe_router != nullptr) {
        ctx.moe_router->src1_data = nullptr;
    }
}

void ggml_cuda_moe_router_free(ggml_backend_cuda_context & ctx) {
    ggml_cuda_moe_router_state * st = ctx.moe_router;
    if (st == nullptr) {
        return;
    }
    ggml_cuda_set_device(ctx.device);
    for (auto & a : st->arenas) {
        CUDA_CHECK(cudaFree(a.base));
    }
    CUDA_CHECK(cudaFree(st->pack_flag));
    CUDA_CHECK(cudaStreamDestroy(st->pack_stream));
    CUDA_CHECK(cudaFree(st->counters));
    CUDA_CHECK(cudaFree(st->q8_1));
    delete st;
    ctx.moe_router = nullptr;
}

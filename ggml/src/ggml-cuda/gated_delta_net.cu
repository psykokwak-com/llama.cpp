#include "gated_delta_net.cuh"
#include "gated-delta-net-mma.cuh"
#include "ggml-cuda/common-context.cuh"
#include "ggml-cuda/common-launch.cuh"
#include "ggml-cuda/common-reduce.cuh"
#include "ggml-cuda/common-fastdiv.cuh"
#include "ggml-cuda/convert.cuh"
#include "quantize.cuh"
#include "unary.cuh"

#if !defined(GGML_USE_HIP)
#include <cooperative_groups.h>
#endif

#include <cstdint>

constexpr int gdn_cols_per_warp = 4;

// replay: pending tokens to run before the new ones (see ggml_gated_delta_net_ext)
struct gdn_replay_args {
    const float *   pk;    // [S_v, H_k, n_pend, n_seqs]
    const float *   pv;    // [S_v, H, n_pend, n_seqs]
    const float *   pgb;   // [g0, H, 2*n_pend, n_seqs], gates then betas
    const int32_t * n_rep; // [n_seqs]
    int64_t         sk1, sk2, sk3; // head, token and seq strides in floats
    int64_t         sv1, sv2, sv3;
    int64_t         sg1, sg2, sg3;
    int             n_pend;
    bool            keep;  // write the state after the replay, not the final one

    // optional: store the k, v, g, beta inputs of the new tokens (fused cpys)
    float *         st[4];
    int64_t         st2[4]; // token stride in floats
    int64_t         st3[4]; // seq stride in floats

    // prologue: see ggml_cuda_gated_delta_net_prologue
    float           eps;
    float           qk_scale;
    const float *   dt;
    const float *   a;
};

// the scale of rms_norm_f32<float, 32, 1, true> for a row of 128 values, with the same order of the sums
static __device__ __forceinline__ float gdn_rms_norm_scale(const float * row, const int lane, const float eps) {
    const float4 x = ((const float4 *) row)[lane % 32];
    float tmp = 0.0f;
    tmp += x.x*x.x + x.y*x.y + x.z*x.z + x.w*x.w;
    tmp = warp_reduce_sum<32>(tmp);
    return rsqrtf(tmp / 128 + eps);
}

// T: type of q, k and v
// prologue: q and k are the raw rows, beta the logits and g the alpha of the gate (see ggml_cuda_gated_delta_net_prologue)
template <typename T, int S_v, bool KDA, bool keep_rs_t, bool replay = false, int cols_per_warp = gdn_cols_per_warp, bool prologue = false>
__global__ void __launch_bounds__((ggml_cuda_get_physical_warp_size() < S_v ? ggml_cuda_get_physical_warp_size() : S_v) * 4, 2)
gated_delta_net_cuda(const T *     q,
                                     const T *     k,
                                     const T *     v,
                                     const float * g,
                                     const float * beta,
                                     const float * curr_state,
                                     float *       dst,
                                     float *       state,
                                     int64_t       H,
                                     int64_t       n_tokens,
                                     int64_t       n_seqs,
                                     int64_t       sq1,
                                     int64_t       sq2,
                                     int64_t       sq3,
                                     int64_t       sv1,
                                     int64_t       sv2,
                                     int64_t       sv3,
                                     int64_t       sb1,
                                     int64_t       sb2,
                                     int64_t       sb3,
                                     const uint3   neqk1_magic,
                                     const uint3   rq3_magic,
                                     float         scale,
                                     int64_t       state_slot_stride,
                                     int           K,
                                     const gdn_replay_args rep) {
    static_assert(!prologue || (!KDA && !keep_rs_t && S_v == 128 && std::is_same_v<T, float>), "the prologue is for F32, S_v 128 without KDA");
    const uint32_t h_idx    = blockIdx.x;
    const uint32_t sequence = blockIdx.y;

    constexpr int warp_size = ggml_cuda_get_physical_warp_size() < S_v ? ggml_cuda_get_physical_warp_size() : S_v;
    static_assert(S_v % warp_size == 0, "S_v must be a multiple of warp_size");
    // the warp is split into cols_per_warp segments of lanes_per_col lanes; each segment owns
    // one state column and reduces within itself
    constexpr int lanes_per_col = warp_size / cols_per_warp;
    constexpr int rows_per_lane = S_v / lanes_per_col;
    static_assert(S_v % lanes_per_col == 0, "S_v must be a multiple of lanes_per_col");

    const int lane        = threadIdx.x;
    const int col_in_warp = lane / lanes_per_col;              // column slot within the warp
    const int lane_in_col = lane - col_in_warp * lanes_per_col;  // lane within the column's reduction segment
    const int col = (blockIdx.z * blockDim.y + threadIdx.y) * cols_per_warp + col_in_warp;

    const uint32_t iq1 = fastmodulo(h_idx, neqk1_magic);
    const uint32_t iq3 = fastdiv(sequence, rq3_magic);

    float *       attn_data        = dst;

    // input state holds s0 only: [S_v, S_v, H, n_seqs] — seq stride is D = H * S_v * S_v.
    // output state layout (per-slot D * n_seqs) — same per-(seq,head) offset as before.
    const int64_t state_in_offset      = sequence * H * S_v * S_v + h_idx * S_v * S_v;
    const int64_t state_out_offset     = (sequence * H + h_idx) * S_v * S_v;
    state += state_out_offset;
    curr_state += state_in_offset + col * S_v;
    attn_data += (sequence * n_tokens * H + h_idx) * S_v;

    float         s_shard[rows_per_lane];
    // state is stored transposed: M[col][i] = S[i][col], row col is contiguous

    ggml_cuda_pdl_sync();
#pragma unroll
    for (int r = 0; r < rows_per_lane; r++) {
        const int i = r * lanes_per_col + lane_in_col;
        s_shard[r]  = curr_state[i];
    }

    if constexpr (replay) {
        const int     n_r = rep.n_rep[sequence];
        const float * pk  = rep.pk  + sequence * rep.sk3 + iq1   * rep.sk1;
        const float * pv  = rep.pv  + sequence * rep.sv3 + h_idx * rep.sv1;
        const float * pgb = rep.pgb + sequence * rep.sg3 + h_idx * rep.sg1;

        for (int t = 0; t < n_r; t++) {
            const float * k_t      = pk + t * rep.sk2;
            const float   v_col    = pv[t * rep.sv2 + col];
            const float * g_t      = pgb + t * rep.sg2;
            const float   beta_val = pgb[(rep.n_pend + t) * rep.sg2];

            float k_reg[rows_per_lane];
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                k_reg[r] = k_t[r * lanes_per_col + lane_in_col];
            }

            float g_reg[rows_per_lane];
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                g_reg[r] = expf(KDA ? g_t[r * lanes_per_col + lane_in_col] : g_t[0]);
            }

            // same update as below, without the attention output
            float kv_shard = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                kv_shard += (KDA ? g_reg[r] : 1.0f) * s_shard[r] * k_reg[r];
            }
            const float kv_col    = warp_reduce_sum<lanes_per_col>(kv_shard);
            const float delta_col = (v_col - (KDA ? 1.0f : g_reg[0]) * kv_col) * beta_val;

#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                s_shard[r] = g_reg[r] * s_shard[r] + k_reg[r] * delta_col;
            }
        }

        if (rep.keep) {
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                state[col * S_v + r * lanes_per_col + lane_in_col] = s_shard[r];
            }
        }
    }

    for (int t = 0; t < n_tokens; t++) {
        const T * q_t = q + iq3 * sq3 + t * sq2 + iq1 * sq1;
        const T * k_t = k + iq3 * sq3 + t * sq2 + iq1 * sq1;
        const T * v_t = v + sequence * sv3 + t * sv2 + h_idx * sv1;

        const int64_t gb_offset = sequence * sb3 + t * sb2 + h_idx * sb1;
        const float * beta_t = beta + gb_offset;
        const float * g_t    = g    + gb_offset * (KDA ? S_v : 1);

        float beta_val = *beta_t;

        // Cache k and q in registers
        float k_reg[rows_per_lane];
        float q_reg[rows_per_lane];
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            const int i = r * lanes_per_col + lane_in_col;
            k_reg[r] = ggml_cuda_cast<float>(k_t[i]);
            q_reg[r] = ggml_cuda_cast<float>(q_t[i]);
        }

        [[maybe_unused]] float g_log = 0.0f;
        if constexpr (!KDA) {
            g_log = *g_t;
        }

        if constexpr (prologue) {
            // each step rounds as the op it stands for
            const float scale_k = gdn_rms_norm_scale(k_t, lane, rep.eps);
            const float scale_q = gdn_rms_norm_scale(q_t, lane, rep.eps);
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                k_reg[r]  = scale_k * k_reg[r];
                k_reg[r] *= rep.qk_scale;
                q_reg[r]  = scale_q * q_reg[r];
                q_reg[r] *= rep.qk_scale;
            }

            beta_val = 1.0f / (1.0f + expf(-beta_val));

            const float alpha = g_log + rep.dt[h_idx];
            g_log = ((alpha > 20.0f) ? alpha : log1pf(expf(alpha))) * rep.a[h_idx];
        }

        if constexpr (replay && !KDA) {
            if (rep.st[0] != nullptr) {
                // keep the inputs of this token pending: one CTA per k head writes k, each column its v
                const bool first = blockIdx.z == 0 && threadIdx.y == 0 && col_in_warp == 0;
                if (first && h_idx < neqk1_magic.z) {
                    float * dk = rep.st[0] + sequence * rep.st3[0] + t * rep.st2[0] + h_idx * S_v;
#pragma unroll
                    for (int r = 0; r < rows_per_lane; r++) {
                        dk[r * lanes_per_col + lane_in_col] = k_reg[r];
                    }
                }
                if (lane_in_col == 0) {
                    rep.st[1][sequence * rep.st3[1] + t * rep.st2[1] + h_idx * S_v + col] = ggml_cuda_cast<float>(v_t[col]);
                }
                if (first && lane_in_col == 0) {
                    rep.st[2][sequence * rep.st3[2] + t * rep.st2[2] + h_idx] = g_log;
                    rep.st[3][sequence * rep.st3[3] + t * rep.st2[3] + h_idx] = beta_val;
                }
            }
        }

        if constexpr (!KDA) {
            const float g_val = expf(g_log);

            // kv[col] = (S^T @ k)[col] = sum_i S[i][col] * k[i]
            float kv_shard = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                kv_shard += s_shard[r] * k_reg[r];
            }
            float kv_col = warp_reduce_sum<lanes_per_col>(kv_shard);

            // delta[col] = (v[col] - g * kv[col]) * beta
            float delta_col = (ggml_cuda_cast<float>(v_t[col]) - g_val * kv_col) * beta_val;

            // fused: S[i][col] = g * S[i][col] + k[i] * delta[col]
            // attn[col] = (S^T @ q)[col] = sum_i S[i][col] * q[i]
            float attn_partial = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                s_shard[r]  = g_val * s_shard[r] + k_reg[r] * delta_col;
                attn_partial += s_shard[r] * q_reg[r];
            }

            float attn_col = warp_reduce_sum<lanes_per_col, true>(attn_partial);

            if (lane_in_col == 0) {
                attn_data[col] = attn_col * scale;
            }
        } else {
            // same arithmetic as the replay loop, so that a replayed state matches bit for bit
            float g_reg[rows_per_lane];
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                g_reg[r] = expf(g_t[r * lanes_per_col + lane_in_col]);
            }

            // kv[col] = sum_i g[i] * S[i][col] * k[i]
            float kv_shard = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                kv_shard += g_reg[r] * s_shard[r] * k_reg[r];
            }

            float kv_col = warp_reduce_sum<lanes_per_col>(kv_shard);

            // delta[col] = (v[col] - kv[col]) * beta
            float delta_col = (ggml_cuda_cast<float>(v_t[col]) - kv_col) * beta_val;

            // fused: S[i][col] = g[i] * S[i][col] + k[i] * delta[col]
            // attn[col] = (S^T @ q)[col] = sum_i S[i][col] * q[i]
            float attn_partial = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                s_shard[r]  = g_reg[r] * s_shard[r] + k_reg[r] * delta_col;
                attn_partial += s_shard[r] * q_reg[r];
            }

            float attn_col = warp_reduce_sum<lanes_per_col, true>(attn_partial);

            if (lane_in_col == 0) {
                attn_data[col] = attn_col * scale;
            }
        }

        attn_data += S_v * H;

        if constexpr (keep_rs_t) {
            // snapshot slot mapping: slot 0 = most recent state, slot s = s tokens back.
            // When n_tokens < K only slots 0..n_tokens-1 are written; older slots are caller-owned.
            const int target_slot = (int) n_tokens - 1 - t;
            if (target_slot >= 0 && target_slot < K) {
                float * curr_state = state + target_slot * state_slot_stride;
#pragma unroll
                for (int r = 0; r < rows_per_lane; r++) {
                    const int i = r * lanes_per_col + lane_in_col;
                    curr_state[col * S_v + i] = s_shard[r];
                }
            }
        }
    }

    if constexpr (!keep_rs_t) {
        if (replay && rep.keep) {
            return;
        }
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            const int i          = r * lanes_per_col + lane_in_col;
            state[col * S_v + i] = s_shard[r];
        }
    }
}

template <typename T, bool KDA, bool keep_rs_t, bool replay = false>
static void launch_gated_delta_net(
        const T *     q_d, const T *     k_d, const T *     v_d,
        const float * g_d, const float * b_d, const float * s_d,
        float * dst_d, float * state_d,
        int64_t S_v,   int64_t H, int64_t n_tokens, int64_t n_seqs,
        int64_t sq1,   int64_t sq2, int64_t sq3,
        int64_t sv1,   int64_t sv2, int64_t sv3,
        int64_t sb1,   int64_t sb2, int64_t sb3,
        int64_t neqk1, int64_t rq3,
        float scale, int64_t state_slot_stride, int K, const gdn_replay_args & rep, cudaStream_t stream, bool prologue = false) {
    //TODO: Add chunked kernel for even faster pre-fill
    const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;
    // four columns per warp (see the kernel); shrink the CTA when the wider CTA would leave
    // SMs without a CTA, so small head counts keep the device filled
    const int nsm = ggml_cuda_info().devices[ggml_cuda_get_device()].nsm;
    const int cols_per_warp = gdn_cols_per_warp;
    int num_warps = 4;
    while (num_warps > 1 && H*n_seqs*(S_v / (cols_per_warp * num_warps)) < nsm) {
        num_warps /= 2;
    }
    // one CTA covers cols_per_warp*num_warps columns (see the kernel)
    dim3      grid_dims(H, n_seqs, (S_v + cols_per_warp * num_warps - 1) / (cols_per_warp * num_warps));
    dim3      block_dims(warp_size <= S_v ? warp_size : S_v, num_warps, 1);

    const uint3 neqk1_magic = init_fastdiv_values(neqk1);
    const uint3 rq3_magic   = init_fastdiv_values(rq3);

    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, stream);
    if constexpr (!KDA && !keep_rs_t && std::is_same_v<T, float>) {
        if (prologue) {
            GGML_ASSERT(S_v == 128);
            ggml_cuda_kernel_launch(gated_delta_net_cuda<T, 128, false, false, replay, gdn_cols_per_warp, true>, launch_params,
                q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K, rep);
            return;
        }
    }
    GGML_ASSERT(!prologue);
    switch (S_v) {
        case 16:
            ggml_cuda_kernel_launch(gated_delta_net_cuda<T, 16, KDA, keep_rs_t, replay>, launch_params,
                q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K, rep);
            break;
        case 32:
            ggml_cuda_kernel_launch(gated_delta_net_cuda<T, 32, KDA, keep_rs_t, replay>, launch_params,
                q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K, rep);
            break;
        case 64: {
            ggml_cuda_kernel_launch(gated_delta_net_cuda<T, 64, KDA, keep_rs_t, replay>, launch_params,
                q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K, rep);
            break;
        }
        case 128: {
            ggml_cuda_kernel_launch(gated_delta_net_cuda<T, 128, KDA, keep_rs_t, replay>, launch_params,
                q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K, rep);
            break;
        }
        default:
            GGML_ABORT("fatal error");
    }
}

template <typename T>
static ggml_cuda_gdn_mma_args<T> ggml_cuda_gdn_mma_args_from_tensor(const ggml_tensor * dst) {
    const ggml_tensor * q     = dst->src[0];
    const ggml_tensor * k     = dst->src[1];
    const ggml_tensor * v     = dst->src[2];
    const ggml_tensor * g     = dst->src[3];
    const ggml_tensor * beta  = dst->src[4];
    const ggml_tensor * state = dst->src[5];

    const int64_t S_v = v->ne[0];
    const int64_t H   = v->ne[1];
    return {
        (const T *) q->data,
        (const T *) k->data,
        (const T *) v->data,
        (const float *) g->data,
        (const float *) beta->data,
        (const float *) state->data,
        (float *) dst->data,
        nullptr,
        H,
        q->ne[1],
        v->ne[2],
        v->ne[3],
        v->ne[3] / q->ne[3],
        (int64_t) (q->nb[1] / sizeof(T)),
        (int64_t) (q->nb[2] / sizeof(T)),
        (int64_t) (q->nb[3] / sizeof(T)),
        (int64_t) (v->nb[1] / sizeof(T)),
        (int64_t) (v->nb[2] / sizeof(T)),
        (int64_t) (v->nb[3] / sizeof(T)),
        (int64_t) (beta->nb[1] / sizeof(float)),
        (int64_t) (beta->nb[2] / sizeof(float)),
        (int64_t) (beta->nb[3] / sizeof(float)),
        1.0f / sqrtf((float) S_v),
        g->ne[0] == 1 && ggml_get_op_params_i32(dst, 0) < v->ne[2] && S_v == 128 && q->ne[0] == 128,
    };
}

bool ggml_cuda_gated_delta_net_prologue_supported(int device, const ggml_tensor * dst, const ggml_cuda_gated_delta_net_fused_cache & cache) {
    const ggml_tensor * v = dst->src[2];
    if (v->ne[0] != 128 || dst->src[3]->ne[0] != 1 || ggml_get_op_params_i32(dst, 0) > 1 || dst->src[0]->type != GGML_TYPE_F32) {
        return false;
    }
    if (dst->src[6] != nullptr) {
        // replay: with the stores the kernel runs all the tokens of the ubatch
        return cache.in_dst[0] != nullptr;
    }
    ggml_cuda_gdn_mma_args<float> args = ggml_cuda_gdn_mma_args_from_tensor<float>(dst);
    args.state_out = cache.data;
    return !ggml_cuda_gdn_mma_supported(device, args);
}

static gdn_replay_args gdn_replay_args_from(const ggml_tensor * dst, const ggml_cuda_gated_delta_net_fused_cache * cache) {
    const ggml_tensor * src_pend = dst->src[6];

    gdn_replay_args rep = {};
    if (src_pend) {
        const ggml_tensor * src_pv  = dst->src[7];
        const ggml_tensor * src_pgb = dst->src[8];

        GGML_ASSERT(ggml_get_op_params_i32(dst, 0) == 1);
        rep.pk     = (const float *) src_pend->data;
        rep.pv     = (const float *) src_pv->data;
        rep.pgb    = (const float *) src_pgb->data;
        rep.n_rep  = (const int32_t *) dst->src[9]->data;
        rep.sk1    = src_pend->nb[1] / sizeof(float);
        rep.sk2    = src_pend->nb[2] / sizeof(float);
        rep.sk3    = src_pend->nb[3] / sizeof(float);
        rep.sv1    = src_pv->nb[1] / sizeof(float);
        rep.sv2    = src_pv->nb[2] / sizeof(float);
        rep.sv3    = src_pv->nb[3] / sizeof(float);
        rep.sg1    = src_pgb->nb[1] / sizeof(float);
        rep.sg2    = src_pgb->nb[2] / sizeof(float);
        rep.sg3    = src_pgb->nb[3] / sizeof(float);
        rep.n_pend = ggml_get_op_params_i32(dst, 1);
        rep.keep   = ggml_get_op_params_i32(dst, 2) != 0;
        if (cache != nullptr) {
            for (int i = 0; i < 4; ++i) {
                rep.st[i]  = cache->in_dst[i];
                rep.st2[i] = cache->in_nb2[i];
                rep.st3[i] = cache->in_nb3[i];
            }
        }
    }
    return rep;
}

template <typename T>
static void ggml_cuda_op_gated_delta_net_t(
        ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_cuda_gated_delta_net_fused_cache * cache,
        const ggml_cuda_gated_delta_net_prologue * pro) {
    ggml_tensor * src_q     = dst->src[0];
    ggml_tensor * src_k     = dst->src[1];
    ggml_tensor * src_v     = dst->src[2];
    ggml_tensor * src_g     = dst->src[3];
    ggml_tensor * src_beta  = dst->src[4];
    ggml_tensor * src_state = dst->src[5];

    GGML_TENSOR_LOCALS(int64_t, neq, src_q, ne);
    GGML_TENSOR_LOCALS(size_t , nbq, src_q, nb);
    GGML_TENSOR_LOCALS(int64_t, nek, src_k, ne);
    GGML_TENSOR_LOCALS(size_t , nbk, src_k, nb);
    GGML_TENSOR_LOCALS(int64_t, nev, src_v, ne);
    GGML_TENSOR_LOCALS(size_t,  nbv, src_v, nb);
    GGML_TENSOR_LOCALS(size_t,  nbb, src_beta, nb);

    const int64_t S_v      = nev0;
    const int64_t H        = nev1;
    const int64_t n_tokens = nev2;
    const int64_t n_seqs   = nev3;

    const bool kda = (src_g->ne[0] == S_v);

    GGML_ASSERT(neq1 == nek1);
    const int64_t neqk1 = neq1;

    GGML_ASSERT(neq3 > 0 && nev3 >= neq3 && nev3 % neq3 == 0);
    GGML_ASSERT(nek3 == neq3);
    const int64_t rq3 = nev3 / neq3;

    const T *     q_d = (const T *) src_q->data;
    const T *     k_d = (const T *) src_k->data;
    const T *     v_d = (const T *) src_v->data;
    const float * g_d = (const float *) src_g->data;
    const float * b_d = (const float *) src_beta->data;
    if constexpr (std::is_same_v<T, float>) {
        // with a prologue the kernel reads what the q, k, g and beta nodes read
        if (pro) {
            q_d = pro->q;
            k_d = pro->k;
            g_d = pro->alpha;
            b_d = pro->beta;
        }
    } else {
        GGML_ASSERT(pro == nullptr);
    }

    const float * s_d   = (const float *) src_state->data;
    float *       dst_d = (float *) dst->data;

    GGML_ASSERT(ggml_is_contiguous_rows(src_q));
    GGML_ASSERT(ggml_is_contiguous_rows(src_k));
    GGML_ASSERT(ggml_is_contiguous_rows(src_v));
    GGML_ASSERT(ggml_are_same_stride(src_q, src_k));
    GGML_ASSERT(src_g->ne[0] == 1 || kda);
    GGML_ASSERT(ggml_is_contiguous(src_g));
    GGML_ASSERT(ggml_is_contiguous(src_beta));
    GGML_ASSERT(ggml_is_contiguous(src_state));

    // strides in elements (beta strides used for both g and beta offset computation)
    const int64_t sq1 = pro ? pro->sq1 : nbq1 / sizeof(T);
    const int64_t sq2 = pro ? pro->sq2 : nbq2 / sizeof(T);
    const int64_t sq3 = pro ? pro->sq3 : nbq3 / sizeof(T);
    const int64_t sv1 = nbv1 / sizeof(T);
    const int64_t sv2 = nbv2 / sizeof(T);
    const int64_t sv3 = nbv3 / sizeof(T);
    const int64_t sb1 = pro ? pro->sb1 : nbb1 / sizeof(float);
    const int64_t sb2 = pro ? pro->sb2 : nbb2 / sizeof(float);
    const int64_t sb3 = pro ? pro->sb3 : nbb3 / sizeof(float);

    const float scale = 1.0f / sqrtf((float) S_v);

    cudaStream_t stream = ctx.stream();

    // K (snapshot slot count) is an op param; state holds s0 only [S_v, S_v, H, n_seqs].
    const int K = ggml_get_op_params_i32(dst, 0);
    const bool keep_rs = K > 1;

    // recurrent state -> gdn_out tail (after attention scores), or the cache when fusing
    float * state_d           = dst_d + S_v * H * n_tokens * n_seqs;
    int64_t state_slot_stride = S_v * S_v * H * n_seqs;
    if (cache != nullptr) {
        state_d           = cache->data;
        state_slot_stride = cache->slot_stride;
    }

    const ggml_tensor * src_pend = dst->src[6];
    gdn_replay_args rep = gdn_replay_args_from(dst, cache);

#define GDN_LAUNCH_N(KDA, KEEP, REPLAY, N_TOKENS, REP) \
    launch_gated_delta_net<T, KDA, KEEP, REPLAY>(q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, \
        S_v, H, N_TOKENS, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3, \
        sb1, sb2, sb3, neqk1, rq3, scale, state_slot_stride, K, REP, stream)
#define GDN_LAUNCH(KDA, KEEP, REPLAY) GDN_LAUNCH_N(KDA, KEEP, REPLAY, n_tokens, rep)

    if (pro) {
        GGML_ASSERT(cache && ggml_cuda_gated_delta_net_prologue_supported(ctx.device, dst, *cache));
        rep.eps      = pro->eps;
        rep.qk_scale = pro->qk_scale;
        rep.dt       = pro->dt;
        rep.a        = pro->a;
        if (src_pend) {
            launch_gated_delta_net<T, false, false, true>(q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d,
                S_v, H, n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1, rq3, scale, state_slot_stride, K, rep, stream, /*prologue =*/ true);
        } else {
            launch_gated_delta_net<T, false, false, false>(q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d,
                S_v, H, n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1, rq3, scale, state_slot_stride, K, rep, stream, /*prologue =*/ true);
        }
        return;
    }

    if (!src_pend) {
        ggml_cuda_gdn_mma_args<T> args = ggml_cuda_gdn_mma_args_from_tensor<T>(dst);
        args.state_out = state_d;
        if (ggml_cuda_gdn_mma_launch(ctx.device, args, stream)) {
            return;
        }
    } else if (!rep.keep && rep.st[0] == nullptr) {
        // the chunked kernels (not KDA) do not replay: replay the pending tokens into the state output, then
        // run the new tokens from there in place (each thread reads and writes the same state elements)
        ggml_cuda_gdn_mma_args<T> args = ggml_cuda_gdn_mma_args_from_tensor<T>(dst);
        args.state     = state_d;
        args.state_out = state_d;
        if (ggml_cuda_gdn_mma_supported(ctx.device, args)) {
            gdn_replay_args rep_only = rep;
            rep_only.keep = true;
            GDN_LAUNCH_N(false, false, true, 0, rep_only);
            ggml_cuda_gdn_mma_launch(ctx.device, args, stream);
            return;
        }
    }

    if (kda) {
        if (keep_rs) {
            GDN_LAUNCH(true, true, false);
        } else if (src_pend) {
            GDN_LAUNCH(true, false, true);
        } else {
            GDN_LAUNCH(true, false, false);
        }
    } else {
        if (keep_rs) {
            GDN_LAUNCH(false, true, false);
        } else if (src_pend) {
            GDN_LAUNCH(false, false, true);
        } else {
            GDN_LAUNCH(false, false, false);
        }
    }

#undef GDN_LAUNCH
#undef GDN_LAUNCH_N
}

static void ggml_cuda_op_gated_delta_net_impl(
        ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_cuda_gated_delta_net_fused_cache * cache,
        const ggml_cuda_gated_delta_net_prologue * pro = nullptr) {
    switch (dst->src[0]->type) {
        case GGML_TYPE_F32:
            ggml_cuda_op_gated_delta_net_t<float>(ctx, dst, cache, pro);
            break;
        case GGML_TYPE_BF16:
            ggml_cuda_op_gated_delta_net_t<nv_bfloat16>(ctx, dst, cache, pro);
            break;
        default:
            GGML_ABORT("unsupported type %s", ggml_type_name(dst->src[0]->type));
    }
}

void ggml_cuda_op_gated_delta_net(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_gated_delta_net_impl(ctx, dst, nullptr);
}

void ggml_cuda_op_gated_delta_net_fused_cache(
        ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_cuda_gated_delta_net_fused_cache cache) {
    ggml_cuda_op_gated_delta_net_impl(ctx, dst, &cache);
}

void ggml_cuda_op_gated_delta_net_prologue(
        ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_cuda_gated_delta_net_fused_cache cache,
        ggml_cuda_gated_delta_net_prologue pro) {
    ggml_cuda_op_gated_delta_net_impl(ctx, dst, &cache, &pro);
}

static constexpr int gdnp_s      = 128;
static constexpr int gdnp_nwarps = 4;
static constexpr int gdnp_cpw    = 4;
static constexpr int gdnp_cols   = gdnp_nwarps*gdnp_cpw;
static constexpr int gdnp_nz     = gdnp_s/gdnp_cols;
static constexpr int gdnp_dconv  = 4;
static constexpr int gdnp_max_t  = 8;

struct gdn_prep_args {
    const float * win;    int64_t ws1, ws2;
    const float * xin;    int64_t xs1, xs2;
    float *       hist;   int64_t hs1, hs2;
    int           h0;
    const float * conv_w;
    const float * beta;   int64_t sbh, sb1, sb2;
    const float * alpha;  int64_t sah, sa1, sa2;
    const float * dt;
    const float * a;
    const float * z;      int64_t sz1, sz2, sz3;
    const float * norm_w;
    float *       out;    int64_t so1, so2, so3;
    int4 *        q8;     int     q8_ds;
    int           H_k;
    float         eps_q, scale_q, eps_k, scale_k, eps_o;
};

// one CTA per (v head, seq, gdnp_cols columns), the gdnp_nz CTAs of a head form a cluster for the gated norm
template <bool replay, bool preload_state>
__global__ void __launch_bounds__(gdnp_nwarps*WARP_SIZE, 2)
gated_delta_net_prep_f32(const float * curr_state, float * state, const int H, const int T, const float scale,
                         const gdn_prep_args p, const gdn_replay_args rep) {
#if !defined(GGML_USE_HIP) && __CUDA_ARCH__ >= GGML_CUDA_CC_HOPPER
    namespace cg = cooperative_groups;
    constexpr int S   = gdnp_s;
    constexpr int lpc = WARP_SIZE/gdnp_cpw;
    constexpr int rpl = S/lpc;
    constexpr int nx  = gdnp_max_t + gdnp_dconv - 1;

    __shared__ float qs[gdnp_max_t][S];
    __shared__ float ks[gdnp_max_t][S];
    __shared__ float vs[gdnp_max_t][gdnp_cols];
    __shared__ float att[gdnp_max_t][gdnp_cols];
    __shared__ float gs[gdnp_max_t];
    __shared__ float bs[gdnp_max_t];
    __shared__ float nq[gdnp_max_t];
    __shared__ float nk[gdnp_max_t];
    __shared__ float part[gdnp_max_t];
    __shared__ float no[gdnp_max_t];

    const int lane        = threadIdx.x;
    const int warp        = threadIdx.y;
    const int tid         = warp*WARP_SIZE + lane;
    const int h           = blockIdx.x;
    const int seq         = blockIdx.y;
    const int kh          = h % p.H_k;
    const int col_in_warp = lane / lpc;
    const int lane_in_col = lane % lpc;
    const int cl          = warp*gdnp_cpw + col_in_warp;
    const int col         = blockIdx.z*gdnp_cols + cl;
    const int c16         = tid % gdnp_cols;
    const int t16         = tid / gdnp_cols;

    const int64_t ch_q = (int64_t) kh*S + tid;
    const int64_t ch_k = (int64_t) (p.H_k + kh)*S + tid;
    const int64_t ch_v = (int64_t) (2*p.H_k + h)*S + blockIdx.z*gdnp_cols + c16;

    const float4 wq   = ((const float4 *) p.conv_w)[ch_q];
    const float4 wk   = ((const float4 *) p.conv_w)[ch_k];
    const float4 wv   = ((const float4 *) p.conv_w)[ch_v];
    const float  dt_h = p.dt[h];
    const float  a_h  = p.a[h];
    const float  wn   = p.norm_w[blockIdx.z*gdnp_cols + c16];

    float s_shard[rpl];
    const float * cs = curr_state + ((int64_t) seq*H + h)*S*S + (int64_t) col*S;
    if constexpr (preload_state) {
#pragma unroll
        for (int r = 0; r < rpl; r++) {
            s_shard[r] = cs[r*lpc + lane_in_col];
        }
    }

    ggml_cuda_pdl_sync();

    if constexpr (!preload_state) {
#pragma unroll
        for (int r = 0; r < rpl; r++) {
            s_shard[r] = cs[r*lpc + lane_in_col];
        }
    }

    const float * ws = p.win + seq*p.ws2;
    const float * xn = p.xin + seq*p.xs2;
    float xq[nx];
    float xk[nx];
    float xv[nx];
#pragma unroll
    for (int j = 0; j < nx; ++j) {
        xq[j] = 0.0f;
        xk[j] = 0.0f;
        xv[j] = 0.0f;
        if (j < T + gdnp_dconv - 1) {
            const float * xr = j < gdnp_dconv - 1 ? ws + j*p.ws1 : xn + (j - (gdnp_dconv - 1))*p.xs1;
            xq[j] = xr[ch_q];
            xk[j] = xr[ch_k];
            xv[j] = xr[ch_v];
        }
    }

    float rb = 0.0f;
    float ra = 0.0f;
    if (tid < T) {
        rb = p.beta [seq*p.sb2 + tid*p.sb1 + h*p.sbh];
        ra = p.alpha[seq*p.sa2 + tid*p.sa1 + h*p.sah];
    }
    float zv = 0.0f;
    if (t16 < T) {
        zv = p.z[seq*p.sz3 + t16*p.sz2 + h*p.sz1 + blockIdx.z*gdnp_cols + c16];
    }

#pragma unroll
    for (int t = 0; t < gdnp_max_t; ++t) {
        if (t < T) {
            const float yq = xq[t]*wq.x + xq[t + 1]*wq.y + xq[t + 2]*wq.z + xq[t + 3]*wq.w;
            const float yk = xk[t]*wk.x + xk[t + 1]*wk.y + xk[t + 2]*wk.z + xk[t + 3]*wk.w;
            qs[t][tid] = ggml_cuda_op_silu_single(yq);
            ks[t][tid] = ggml_cuda_op_silu_single(yk);
            if (tid < gdnp_cols) {
                const float yv = xv[t]*wv.x + xv[t + 1]*wv.y + xv[t + 2]*wv.z + xv[t + 3]*wv.w;
                vs[t][tid] = ggml_cuda_op_silu_single(yv);
            }
        }
    }
    if (p.hist != nullptr) {
        float *    hd  = p.hist + seq*p.hs2;
        const bool own = t16 == blockIdx.z;
        const bool sq  = own && h < p.H_k;
        const bool sk  = own && (H >= 2*p.H_k ? h >= p.H_k && h < 2*p.H_k : h < p.H_k);
#pragma unroll
        for (int j = 0; j < nx; ++j) {
            if (j >= p.h0 && j < T + gdnp_dconv - 1) {
                float * hr = hd + (j - p.h0)*p.hs1;
                if (sq) {
                    hr[ch_q] = xq[j];
                }
                if (sk) {
                    hr[ch_k] = xk[j];
                }
                if (tid < gdnp_cols) {
                    hr[ch_v] = xv[j];
                }
            }
        }
    }
    if (tid < T) {
        bs[tid] = 1.0f / (1.0f + expf(-rb));
        const float x = ra + dt_h;
        gs[tid] = ((x > 20.0f) ? x : log1pf(expf(x))) * a_h;
    }
    __syncthreads();

    for (int t = warp; t < T; t += gdnp_nwarps) {
        float sq = 0.0f;
        float sk = 0.0f;
#pragma unroll
        for (int m = 0; m < S/WARP_SIZE; ++m) {
            const float vq = qs[t][m*WARP_SIZE + lane];
            const float vk = ks[t][m*WARP_SIZE + lane];
            sq += vq*vq;
            sk += vk*vk;
        }
        sq = warp_reduce_sum(sq);
        sk = warp_reduce_sum(sk);
        if (lane == 0) {
            nq[t] = rsqrtf(sq/S + p.eps_q);
            nk[t] = rsqrtf(sk/S + p.eps_k);
        }
    }
    __syncthreads();

    state += ((int64_t) seq*H + h)*S*S;

    if constexpr (replay) {
        const int     n_r = rep.n_rep[seq];
        const float * pk  = rep.pk  + seq*rep.sk3 + kh*rep.sk1;
        const float * pv  = rep.pv  + seq*rep.sv3 + h*rep.sv1;
        const float * pgb = rep.pgb + seq*rep.sg3 + h*rep.sg1;

        for (int t = 0; t < n_r; t++) {
            const float * k_t      = pk + t*rep.sk2;
            const float   v_col    = pv[t*rep.sv2 + col];
            const float   g_val    = expf(pgb[t*rep.sg2]);
            const float   beta_val = pgb[(rep.n_pend + t)*rep.sg2];

            float k_reg[rpl];
#pragma unroll
            for (int r = 0; r < rpl; r++) {
                k_reg[r] = k_t[r*lpc + lane_in_col];
            }

            float kv_shard = 0.0f;
#pragma unroll
            for (int r = 0; r < rpl; r++) {
                kv_shard += s_shard[r]*k_reg[r];
            }
            const float kv_col    = warp_reduce_sum<lpc>(kv_shard);
            const float delta_col = (v_col - g_val*kv_col)*beta_val;

#pragma unroll
            for (int r = 0; r < rpl; r++) {
                s_shard[r] = g_val*s_shard[r] + k_reg[r]*delta_col;
            }
        }

        if (rep.keep) {
#pragma unroll
            for (int r = 0; r < rpl; r++) {
                state[col*S + r*lpc + lane_in_col] = s_shard[r];
            }
        }
    }

    // Launch dependents (quantize + ssm_out) after state store so cluster scheduling and state HBM traffic
    // finish uncontended, while still overlapping quantize + ssm_out weight preload with the T loop.
    ggml_cuda_pdl_lc();

    for (int t = 0; t < T; t++) {
        float k_reg[rpl];
        float q_reg[rpl];
        const float fq = nq[t];
        const float fk = nk[t];
#pragma unroll
        for (int r = 0; r < rpl; r++) {
            const int i = r*lpc + lane_in_col;
            k_reg[r] = (ks[t][i]*fk)*p.scale_k;
            q_reg[r] = (qs[t][i]*fq)*p.scale_q;
        }
        const float v_col    = vs[t][cl];
        const float g_log    = gs[t];
        const float beta_val = bs[t];

        if constexpr (replay) {
            if (rep.st[0] != nullptr) {
                const bool first = blockIdx.z == 0 && warp == 0 && col_in_warp == 0;
                if (first && h < p.H_k) {
                    float * dk = rep.st[0] + seq*rep.st3[0] + t*rep.st2[0] + (int64_t) h*S;
#pragma unroll
                    for (int r = 0; r < rpl; r++) {
                        dk[r*lpc + lane_in_col] = k_reg[r];
                    }
                }
                if (lane_in_col == 0) {
                    rep.st[1][seq*rep.st3[1] + t*rep.st2[1] + (int64_t) h*S + col] = v_col;
                }
                if (first && lane_in_col == 0) {
                    rep.st[2][seq*rep.st3[2] + t*rep.st2[2] + h] = g_log;
                    rep.st[3][seq*rep.st3[3] + t*rep.st2[3] + h] = beta_val;
                }
            }
        }

        const float g_val = expf(g_log);

        float kv_shard = 0.0f;
#pragma unroll
        for (int r = 0; r < rpl; r++) {
            kv_shard += s_shard[r]*k_reg[r];
        }
        const float kv_col    = warp_reduce_sum<lpc>(kv_shard);
        const float delta_col = (v_col - g_val*kv_col)*beta_val;

        float attn_partial = 0.0f;
#pragma unroll
        for (int r = 0; r < rpl; r++) {
            s_shard[r]    = g_val*s_shard[r] + k_reg[r]*delta_col;
            attn_partial += s_shard[r]*q_reg[r];
        }
        const float attn_col = warp_reduce_sum<lpc, true>(attn_partial);
        if (lane_in_col == 0) {
            att[t][cl] = attn_col*scale;
        }
    }

    if (!replay || !rep.keep) {
#pragma unroll
        for (int r = 0; r < rpl; r++) {
            state[col*S + r*lpc + lane_in_col] = s_shard[r];
        }
    }

    __syncthreads();
    if (tid < T) {
        float s2 = 0.0f;
#pragma unroll
        for (int c = 0; c < gdnp_cols; ++c) {
            s2 += att[tid][c]*att[tid][c];
        }
        part[tid] = s2;
    }

    const cg::cluster_group cluster = cg::this_cluster();
    cluster.sync();
    if (tid < T) {
        float ss = 0.0f;
#pragma unroll
        for (int r = 0; r < gdnp_nz; ++r) {
            ss += cluster.map_shared_rank(part, r)[tid];
        }
        no[tid] = rsqrtf(ss/S + p.eps_o);
    }

    if (p.q8 == nullptr) {
        cluster.sync();
        if (t16 < T) {
            const float sg = 1.0f / (1.0f + expf(-zv));
            p.out[seq*p.so3 + t16*p.so2 + h*p.so1 + blockIdx.z*gdnp_cols + c16] = ((att[t16][c16]*no[t16])*wn)*sg;
        }
        return;
    }

    // a q8_1 block spans the columns of an even CTA and the next one, which pushes its outputs into the even one
    __shared__ __align__(16) float q8s[gdnp_max_t][2*gdnp_cols];
    const unsigned int rank = cluster.block_rank();
    __syncthreads();
    if (t16 < T) {
        const float sg = 1.0f / (1.0f + expf(-zv));
        const float o  = ((att[t16][c16]*no[t16])*wn)*sg;
        p.out[seq*p.so3 + t16*p.so2 + h*p.so1 + blockIdx.z*gdnp_cols + c16] = o;
        cluster.map_shared_rank(&q8s[0][0], rank & ~1u)[t16*2*gdnp_cols + (rank & 1u)*gdnp_cols + c16] = o;
    }
    cluster.sync();
    if ((rank & 1u) == 0 && tid < 8*MMQ_FEW_NCOLS) {
        const int    g  = tid / 8;
        const int    k4 = tid % 8;
        const float4 xi = g < T ? *(const float4 *) &q8s[g][4*k4] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        const int    i0 = h*S + blockIdx.z*gdnp_cols;
        int4 *       yg = p.q8 + (i0/QK_K)*MMQ_FEW_Q8_1_INT4;
        if (p.q8_ds == MMQ_Q8_1_DS_LAYOUT_DS4) {
            quantize_mmq_few_store<MMQ_Q8_1_DS_LAYOUT_DS4, false>(xi, yg, i0 % QK_K + 4*k4, g);
        } else {
            quantize_mmq_few_store<MMQ_Q8_1_DS_LAYOUT_D4, false>(xi, yg, i0 % QK_K + 4*k4, g);
        }
    }
#else
    GGML_UNUSED_VARS(curr_state, state, H, T, scale, p, rep);
    NO_DEVICE_CODE;
#endif // !defined(GGML_USE_HIP) && __CUDA_ARCH__ >= GGML_CUDA_CC_HOPPER
}

bool ggml_cuda_gdn_prep_supported(const int device, const ggml_cuda_gdn_prep & m) {
#if defined(GGML_USE_HIP)
    GGML_UNUSED_VARS(device, m);
    return false;
#else
    static const bool disabled = getenv("GGML_CUDA_DISABLE_GDN_FUSION") != nullptr && atoi(getenv("GGML_CUDA_DISABLE_GDN_FUSION")) != 0;
    const int cc = ggml_cuda_info().devices[device].cc;
    if (disabled || !GGML_CUDA_CC_IS_NVIDIA(cc) || ggml_cuda_highest_compiled_arch(cc) < GGML_CUDA_CC_HOPPER) {
        return false;
    }

    const ggml_tensor * gdn = m.gdn;
    const ggml_tensor * q   = gdn->src[0];
    const ggml_tensor * k   = gdn->src[1];
    const ggml_tensor * v   = gdn->src[2];
    const int64_t S      = v->ne[0];
    const int64_t H      = v->ne[1];
    const int64_t T      = v->ne[2];
    const int64_t n_seqs = v->ne[3];
    const int64_t H_k    = k->ne[1];
    const int64_t C      = (2*H_k + H)*S;

    const auto f32_rows = [](const ggml_tensor * t) {
        return t->type == GGML_TYPE_F32 && t->nb[0] == sizeof(float) && t->nb[1] % sizeof(float) == 0 &&
            t->nb[2] % sizeof(float) == 0 && t->nb[3] % sizeof(float) == 0;
    };
    const auto f32_vec = [](const ggml_tensor * t, int64_t n) {
        return t->type == GGML_TYPE_F32 && ggml_is_contiguous(t) && ggml_nelements(t) == n;
    };

    return S == gdnp_s && q->ne[0] == S && k->ne[0] == S && q->ne[1] == H_k && H % H_k == 0 &&
        T >= 1 && T <= gdnp_max_t && q->ne[3] == n_seqs && gdn->src[3]->ne[0] == 1 &&
        ggml_get_op_params_i32(gdn, 0) == 1 &&
        f32_rows(m.cols) && m.cols->ne[0] == C && m.cols->ne[1] == T + gdnp_dconv - 1 && m.cols->ne[2] == n_seqs &&
        m.conv_w->type == GGML_TYPE_F32 && ggml_is_contiguous(m.conv_w) && m.conv_w->ne[0] == gdnp_dconv &&
        m.conv_w->ne[1] == C && (uintptr_t) m.conv_w->data % 16 == 0 &&
        f32_rows(m.beta) && f32_rows(m.alpha) && f32_rows(m.z) && f32_rows(m.out) &&
        f32_vec(m.dt, H) && f32_vec(m.a, H) && f32_vec(m.norm_w, S) &&
        f32_rows(gdn->src[5]) && ggml_is_contiguous(gdn->src[5]) &&
        (m.win == nullptr || (f32_rows(m.win) && f32_rows(m.x) && m.win->ne[0] == C && m.win->ne[1] == gdnp_dconv - 1 &&
            m.win->ne[2] == n_seqs && m.x->ne[0] == C && m.x->ne[1] == T && m.x->ne[2] == n_seqs)) &&
        (m.tail == nullptr || (m.win != nullptr && f32_rows(m.tail->src[1]) && m.tail->src[1]->ne[0] == C &&
            m.tail->src[1]->ne[1] >= 1 && m.tail->src[1]->ne[1] <= m.cols->ne[1] && m.tail->src[1]->ne[2] == n_seqs));
#endif // defined(GGML_USE_HIP)
}

#if !defined(GGML_USE_HIP)
template <bool replay, bool preload_state>
static void launch_gated_delta_net_prep(const float * s_d, float * state_d, const int H, const int T, const int n_seqs,
        const float scale, const gdn_prep_args & p, const gdn_replay_args & rep, cudaStream_t stream) {
    auto kernel = gated_delta_net_prep_f32<replay, preload_state>;

    cudaLaunchAttribute attrs[2] = {};
    attrs[0].id               = cudaLaunchAttributeClusterDimension;
    attrs[0].val.clusterDim.x = 1;
    attrs[0].val.clusterDim.y = 1;
    attrs[0].val.clusterDim.z = gdnp_nz;
    unsigned int nattrs = 1;
#if defined(GGML_CUDA_USE_PDL)
    if (ggml_cuda_kernel_can_use_pdl(reinterpret_cast<const void *>(kernel))) {
        attrs[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attrs[1].val.programmaticStreamSerializationAllowed = 1;
        nattrs = 2;
    }
#endif // defined(GGML_CUDA_USE_PDL)

    cudaLaunchConfig_t cfg = {};
    cfg.gridDim          = dim3(H, n_seqs, gdnp_nz);
    cfg.blockDim         = dim3(WARP_SIZE, gdnp_nwarps, 1);
    cfg.dynamicSmemBytes = 0;
    cfg.stream           = stream;
    cfg.attrs            = attrs;
    cfg.numAttrs         = nattrs;
    CUDA_CHECK(cudaLaunchKernelEx(&cfg, kernel, s_d, state_d, H, T, scale, p, rep));
}
#endif // !defined(GGML_USE_HIP)

void ggml_cuda_op_gated_delta_net_prep(ggml_backend_cuda_context & ctx, const ggml_cuda_gdn_prep & m,
                                       ggml_cuda_gated_delta_net_fused_cache cache) {
#if defined(GGML_USE_HIP)
    GGML_UNUSED_VARS(ctx, m, cache);
    GGML_ABORT("gdn prep fusion needs clusters");
#else
    const ggml_tensor * dst = m.gdn;
    const ggml_tensor * v   = dst->src[2];
    const int64_t S      = v->ne[0];
    const int64_t H      = v->ne[1];
    const int64_t T      = v->ne[2];
    const int64_t n_seqs = v->ne[3];

    const auto f = [](size_t nb) { return (int64_t) (nb / sizeof(float)); };

    gdn_prep_args p;
    if (m.win != nullptr) {
        p.win = (const float *) m.win->data;
        p.ws1 = f(m.win->nb[1]);
        p.ws2 = f(m.win->nb[2]);
        p.xin = (const float *) m.x->data;
        p.xs1 = f(m.x->nb[1]);
        p.xs2 = f(m.x->nb[2]);
    } else {
        p.win = (const float *) m.cols->data;
        p.ws1 = f(m.cols->nb[1]);
        p.ws2 = f(m.cols->nb[2]);
        p.xin = p.win + (gdnp_dconv - 1)*p.ws1;
        p.xs1 = p.ws1;
        p.xs2 = p.ws2;
    }
    p.hist = nullptr;
    p.hs1  = 0;
    p.hs2  = 0;
    p.h0   = 0;
    if (m.tail != nullptr) {
        const ggml_tensor * hd = m.tail->src[1];
        p.hist = (float *) hd->data;
        p.hs1  = f(hd->nb[1]);
        p.hs2  = f(hd->nb[2]);
        p.h0   = (int) (m.cols->ne[1] - hd->ne[1]);
    }
    p.conv_w  = (const float *) m.conv_w->data;
    p.beta    = (const float *) m.beta->data;
    p.sbh     = f(m.beta->nb[1]);
    p.sb1     = f(m.beta->nb[2]);
    p.sb2     = f(m.beta->nb[3]);
    p.alpha   = (const float *) m.alpha->data;
    p.sah     = f(m.alpha->nb[0]);
    p.sa1     = f(m.alpha->nb[1]);
    p.sa2     = f(m.alpha->nb[2]);
    p.dt      = (const float *) m.dt->data;
    p.a       = (const float *) m.a->data;
    p.z       = (const float *) m.z->data;
    p.sz1     = f(m.z->nb[1]);
    p.sz2     = f(m.z->nb[2]);
    p.sz3     = f(m.z->nb[3]);
    p.norm_w  = (const float *) m.norm_w->data;
    p.out     = (float *) m.out->data;
    p.so1     = f(m.out->nb[1]);
    p.so2     = f(m.out->nb[2]);
    p.so3     = f(m.out->nb[3]);
    p.q8      = (int4 *) m.q8;
    p.q8_ds   = m.q8_ds;
    GGML_ASSERT(m.q8 == nullptr || (n_seqs == 1 && T <= MMQ_FEW_NCOLS && ggml_is_contiguous(m.out) && (H*S) % QK_K == 0));
    p.H_k     = (int) dst->src[1]->ne[1];
    p.eps_q   = ggml_get_op_params_f32(m.rms_q, 0);
    p.scale_q = ggml_get_op_params_f32(m.scale_q, 0);
    p.eps_k   = ggml_get_op_params_f32(m.rms_k, 0);
    p.scale_k = ggml_get_op_params_f32(m.scale_k, 0);
    p.eps_o   = ggml_get_op_params_f32(m.rms_o, 0);

    const gdn_replay_args rep = gdn_replay_args_from(dst, &cache);
    const float *         s_d = (const float *) dst->src[5]->data;
    const float           scale = 1.0f / sqrtf((float) S);

    if (dst->src[6]) {
        if (m.preload_state) {
            launch_gated_delta_net_prep<true, true>(s_d, cache.data, H, T, n_seqs, scale, p, rep, ctx.stream());
        } else {
            launch_gated_delta_net_prep<true, false>(s_d, cache.data, H, T, n_seqs, scale, p, rep, ctx.stream());
        }
    } else {
        if (m.preload_state) {
            launch_gated_delta_net_prep<false, true>(s_d, cache.data, H, T, n_seqs, scale, p, rep, ctx.stream());
        } else {
            launch_gated_delta_net_prep<false, false>(s_d, cache.data, H, T, n_seqs, scale, p, rep, ctx.stream());
        }
    }
#endif // defined(GGML_USE_HIP)
}

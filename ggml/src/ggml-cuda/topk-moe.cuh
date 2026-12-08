#include "common-context.cuh"
#include "ggml.h"

#include <initializer_list>

// Rows that one CUDA block handles.
#define TOPK_MOE_ROWS_PER_BLOCK 8

struct ggml_cuda_topk_moe_args {
    bool sigmoid{};
    bool sqrt_softplus{};
    bool softmax{};
    bool delayed_softmax{};
    bool prob_bias{};
    bool norm{};
    bool norm_bias{};    // the weight sum gets SCALE (sum + bias) instead of CLAMP
    bool scale{};
    int  n_groups{};     // > 0: pick experts only from the top n_group_used expert groups
    int  n_group_used{};
};

void ggml_cuda_op_topk_moe(ggml_backend_cuda_context &     ctx,
                           const ggml_tensor *             logits,
                           ggml_tensor *                   weights,
                           ggml_tensor *                   ids,
                           const ggml_tensor *             denom,
                           const ggml_tensor *             scale,
                           const ggml_tensor *             bias,
                           const ggml_cuda_topk_moe_args & args);

bool ggml_cuda_should_use_topk_moe(const ggml_tensor * gating_op,
                                   const ggml_tensor * weights,
                                   const ggml_tensor * logits,
                                   const ggml_tensor * ids);

// MUL_MAT of the F32 router weights fused with the top-k selection; it also writes src1 as q8_1 for the expert MUL_MAT_ID
bool ggml_cuda_should_fuse_moe_router(const ggml_tensor * router, const ggml_tensor * weights, const ggml_cuda_topk_moe_args & args);

void ggml_cuda_op_moe_router_topk(ggml_backend_cuda_context &     ctx,
                                  const ggml_tensor *             router,
                                  ggml_tensor *                   weights,
                                  ggml_tensor *                   ids,
                                  const ggml_tensor *             denom,
                                  const ggml_tensor *             scale,
                                  const ggml_cuda_topk_moe_args & args);

// src1 as q8_1 (MMVQ layout) if the fused router wrote it, else nullptr
const void * ggml_cuda_moe_router_q8_1(ggml_backend_cuda_context & ctx, const ggml_tensor * src1);

void ggml_cuda_moe_router_invalidate(ggml_backend_cuda_context & ctx, const ggml_tensor * node);
void ggml_cuda_moe_router_reset(ggml_backend_cuda_context & ctx);
void ggml_cuda_moe_router_free(ggml_backend_cuda_context & ctx);

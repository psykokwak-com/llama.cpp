#include "common-context.cuh"
#include "ggml.h"

// fused-kernel recurrent-state output; strides in elements (per-seq stride is always D, set in-kernel)
struct ggml_cuda_gated_delta_net_fused_cache {
    float * data;        // rollback slot 0
    int64_t slot_stride; // between rollback slots (0 when K==1)

    // rs_replay: the cpys of the k, v, g, beta inputs into the pending rows, null when not fused
    float * in_dst[4] = {};
    int64_t in_nb2[4] = {}; // token stride in elements
    int64_t in_nb3[4] = {}; // seq stride in elements
};

void ggml_cuda_op_gated_delta_net(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// same op, but writes the snapshot(s) into the cache instead of dst (see ggml_cuda_try_gdn_cache_fusion)
void ggml_cuda_op_gated_delta_net_fused_cache(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
                                              ggml_cuda_gated_delta_net_fused_cache cache);

// the inputs that the kernel computes itself: q and k as rms_norm + scale of the raw rows, beta as the sigmoid of
// the logits, the gate as softplus(alpha + dt)*a. alpha has the strides of beta
struct ggml_cuda_gated_delta_net_prologue {
    const float * q;
    const float * k;
    int64_t       sq1, sq2, sq3; // head, token and seq strides of q and k in elements
    float         eps;           // of the rms_norm
    float         qk_scale;      // of the scale after it
    const float * beta;
    int64_t       sb1, sb2, sb3;
    const float * alpha;
    const float * dt;            // [H]
    const float * a;             // [H]
};

// whether dst with these fused stores runs the kernel that takes the tokens one by one, the only one with a prologue
bool ggml_cuda_gated_delta_net_prologue_supported(int device, const ggml_tensor * dst, const ggml_cuda_gated_delta_net_fused_cache & cache);

// the gdn with the fused stores and the prologue (see ggml_cuda_try_fuse_gdn_prologue)
void ggml_cuda_op_gated_delta_net_prologue(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
                                           ggml_cuda_gated_delta_net_fused_cache cache,
                                           ggml_cuda_gated_delta_net_prologue pro);

// the conv, the q/k l2 norms and the gate/beta of a qwen linear-attention layer before its gated delta net,
// and the gated rms norm after it, run by one kernel
struct ggml_cuda_gdn_prep {
    ggml_tensor *       gdn     = nullptr;
    const ggml_tensor * cols    = nullptr; // the conv window then the new inputs, channels first
    const ggml_tensor * win     = nullptr; // when cols is a concat the kernel runs: its conv window
    const ggml_tensor * x       = nullptr; // and its new inputs
    const ggml_tensor * tail    = nullptr; // the cpy of the last rows of cols into the conv state
    const ggml_tensor * conv_w  = nullptr;
    const ggml_tensor * rms_q   = nullptr;
    const ggml_tensor * scale_q = nullptr;
    const ggml_tensor * rms_k   = nullptr;
    const ggml_tensor * scale_k = nullptr;
    const ggml_tensor * beta    = nullptr; // before the sigmoid
    const ggml_tensor * alpha   = nullptr; // before the bias and the softplus
    const ggml_tensor * dt      = nullptr;
    const ggml_tensor * a       = nullptr;
    const ggml_tensor * rms_o   = nullptr;
    const ggml_tensor * norm_w  = nullptr;
    const ggml_tensor * z       = nullptr; // before the sigmoid
    ggml_tensor *       out     = nullptr;
    bool                preload_state = false; // true when no earlier graph node writes gdn->src[5]
    void *              q8      = nullptr; // the q8_1 copy of out as rows of H*S values in the few-row MMQ layout
    int                 q8_ds   = 0;       // its mmq_q8_1_ds_layout
};

bool ggml_cuda_gdn_prep_supported(int device, const ggml_cuda_gdn_prep & m);

void ggml_cuda_op_gated_delta_net_prep(ggml_backend_cuda_context & ctx, const ggml_cuda_gdn_prep & m,
                                       ggml_cuda_gated_delta_net_fused_cache cache);

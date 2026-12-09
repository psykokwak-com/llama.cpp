#include "common-context.cuh"
#include "ggml.h"

void ggml_cuda_op_dsv4_hc_comb(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
// weights_scale: the SCALE node of a fused MUL -> ADD -> SIGMOID -> SCALE chain feeding src[1]
void ggml_cuda_op_dsv4_hc_pre(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_tensor * weights_scale = nullptr);
// gate_scale_in/gate_scale_out: the SCALE nodes of a fused [SCALE ->] SIGMOID -> SCALE chain feeding src[2]
// add: a fused ADD that produces src[0], read as the sum of its two sources (gated and identity comb only)
void ggml_cuda_op_dsv4_hc_post(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        const ggml_tensor * gate_scale_in = nullptr, const ggml_tensor * gate_scale_out = nullptr, const ggml_tensor * add = nullptr);
// fused MUL(x, scale_in) -> ADD(base) -> SIGMOID -> SCALE, dst is the SCALE node
void ggml_cuda_op_dsv4_hc_weights(ggml_backend_cuda_context & ctx, const ggml_tensor * x, const ggml_tensor * scale_in,
        const ggml_tensor * base, ggml_tensor * dst);
bool ggml_cuda_dsv4_hc_post_moe_supported(const ggml_tensor * experts, const ggml_tensor * expert_scale,
        const ggml_tensor * weights, const ggml_tensor * addend, const ggml_tensor * dst);
void ggml_cuda_op_dsv4_hc_post_moe(ggml_backend_cuda_context & ctx,
        const ggml_tensor * experts, const ggml_tensor * expert_scale, const ggml_tensor * weights,
        const ggml_tensor * addend, ggml_tensor * dst,
        const ggml_tensor * gate_scale_in, const ggml_tensor * gate_scale_out, bool preload_res_post = false);

// each up-kernel block prefetches these into L2 once it is done, while DRAM is otherwise idle
static constexpr int HC_MIX_PREFETCH_MAX = 4;
struct hc_mix_prefetch {
    const char * ptr[HC_MIX_PREFETCH_MAX];
    int64_t      size[HC_MIX_PREFETCH_MAX];
};

bool ggml_cuda_hc_mix_supported(int device, int64_t n_embd, int64_t hc, int64_t n_lo, int64_t n_tokens);
void ggml_cuda_op_dsv4_hc_mix(ggml_backend_cuda_context & ctx, const ggml_tensor * rms, const ggml_tensor * mul,
        const ggml_tensor * mm_down, ggml_tensor * scale, const ggml_tensor * mm_up, ggml_tensor * pre,
        const hc_mix_prefetch & pf = {}, void * q8 = nullptr, int q8_layout = -1);

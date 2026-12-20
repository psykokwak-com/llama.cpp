#include "common-arch.cuh"
#include "common-context.cuh"
#include "fusion.cuh"
#include "argmax.cuh"
#include "top-k.cuh"
#include "set-rows.cuh"
#include "graph.cuh"
#include "binbcast.cuh"
#include "dsv4-hc.cuh"
#include "elem-fuse.cuh"
#include "fp8.cuh"
#include "fwht.cuh"
#include "gate-mul.cuh"
#include "gated_delta_net.cuh"
#include "inkling2.cuh"
#include "internal-ops.cuh"
#include "mm.cuh"
#include "mmq-few.cuh"
#include "mmvf.cuh"
#include "mmvq.cuh"
#include "moe-weighted-reduction.cuh"
#include "norm.cuh"
#include "quantize.cuh"
#include "rope.cuh"
#include "snake.cuh"
#include "softcap.cuh"
#include "ssm-conv.cuh"
#include "ssm-scan.cuh"
#include "topk-moe.cuh"
#include "unary.cuh"

#include <algorithm>
#include <cstring>
#include <initializer_list>
#include <unordered_map>
#include <unordered_set>

// the weight scale forms that the fused gate/up/GLU kernels apply: per-tensor or per-expert, NVFP4 (mmvq/mmq) or F8 (mmvf)
static bool ggml_cuda_mm_weight_scale_fusable(const ggml_tensor * mm) {
    const ggml_tensor * s = ggml_get_src_scale(mm, 0);
    return s && s->type == GGML_TYPE_F32 && ggml_is_contiguous(s) &&
        ggml_nelements(s) == (mm->op == GGML_OP_MUL_MAT_ID ? mm->src[0]->ne[2] : 1) &&
        (mm->src[0]->type == GGML_TYPE_NVFP4 || mm->src[0]->type == GGML_TYPE_F8_E4M3);
}

static bool ggml_cuda_should_fuse_mul_mat(const ggml_tensor * ffn_up,
                                          const ggml_tensor * ffn_gate,
                                          const ggml_tensor * glu,
                                          const ggml_tensor * ffn_up_bias = nullptr,
                                          const ggml_tensor * ffn_gate_bias = nullptr) {
    const bool has_bias = ffn_up_bias != nullptr || ffn_gate_bias != nullptr;

    if (has_bias && (!ffn_up_bias || !ffn_gate_bias)) {
        return false;
    }

    const bool is_mul_mat     = ffn_up->op == GGML_OP_MUL_MAT     && ffn_gate->op == GGML_OP_MUL_MAT     && glu->op == GGML_OP_GLU;
    const bool is_mul_mat_id  = ffn_up->op == GGML_OP_MUL_MAT_ID  && ffn_gate->op == GGML_OP_MUL_MAT_ID  && glu->op == GGML_OP_GLU;

    GGML_ASSERT(ffn_up && ffn_gate && glu);

    if (!is_mul_mat && !is_mul_mat_id) {
        return false;
    }

    if (ggml_get_src_scale(ffn_up, 0) || ggml_get_src_scale(ffn_gate, 0)) {
        if (!ggml_cuda_mm_weight_scale_fusable(ffn_up) || !ggml_cuda_mm_weight_scale_fusable(ffn_gate)) {
            return false;
        }
    }

    const ggml_op expected_bias_op = is_mul_mat ? GGML_OP_ADD : GGML_OP_ADD_ID;
    const ggml_tensor * ffn_up_out   = has_bias ? ffn_up_bias   : ffn_up;
    const ggml_tensor * ffn_gate_out = has_bias ? ffn_gate_bias : ffn_gate;

    if (glu->src[0] != ffn_gate_out || glu->src[1] != ffn_up_out) {
        return false;
    }

    if (has_bias) {
        if (ffn_up_bias->op != expected_bias_op || ffn_gate_bias->op != expected_bias_op) {
            return false;
        }

        if (expected_bias_op == GGML_OP_ADD) {
            const bool up_has_mul   = ffn_up_bias->src[0] == ffn_up || ffn_up_bias->src[1] == ffn_up;
            const bool gate_has_mul = ffn_gate_bias->src[0] == ffn_gate || ffn_gate_bias->src[1] == ffn_gate;
            if (!up_has_mul || !gate_has_mul) {
                return false;
            }
        } else { // GGML_OP_ADD_ID
            if (ffn_up_bias->src[0] != ffn_up || ffn_gate_bias->src[0] != ffn_gate) {
                return false;
            }
            if (ffn_up_bias->src[2] != ffn_up->src[2] || ffn_gate_bias->src[2] != ffn_gate->src[2]) {
                return false;
            }
        }
    }

    if (ffn_up->src[0]->type != ffn_gate->src[0]->type || !ggml_are_same_shape(ffn_up->src[0], ffn_gate->src[0]) ||
        !ggml_are_same_stride(ffn_up->src[0], ffn_gate->src[0])) {
        return false;
    }

    if (ffn_up->src[1] != ffn_gate->src[1]) {
        return false;
    }

    if (is_mul_mat_id && ffn_up->src[2] != ffn_gate->src[2]) {
        return false;
    }

    static constexpr std::array<ggml_glu_op, 4> valid_glu_ops = { GGML_GLU_OP_SWIGLU, GGML_GLU_OP_GEGLU, GGML_GLU_OP_SWIGLU_OAI, GGML_GLU_OP_SWIGLU_CLAMP };

    if (std::find(valid_glu_ops.begin(), valid_glu_ops.end(), ggml_get_glu_op(glu)) == valid_glu_ops.end()) {
        return false;
    }

    if (const bool swapped = ggml_get_op_params_i32(glu, 1); swapped) {
        return false;
    }

    return true;
}

static bool ggml_cuda_should_fuse_mul_mat_vec_f(const ggml_tensor * tensor, const ggml_tensor * gate = nullptr) {
    ggml_tensor *       src0 = tensor->src[0];
    ggml_tensor *       src1 = tensor->src[1];
    const ggml_tensor * dst  = tensor;

    const bool is_mul_mat_id = tensor->op == GGML_OP_MUL_MAT_ID;

    bool use_mul_mat_vec_f =
        (src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16 || src0->type == GGML_TYPE_BF16 ||
         src0->type == GGML_TYPE_F8_E4M3) &&
        (src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_BF16) && (dst->type == GGML_TYPE_F32 || dst->type == GGML_TYPE_BF16);

    const int cc        = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;
    const int64_t ne11  = is_mul_mat_id ? src1->ne[2] : src1->ne[1];
    // a MUL_MAT_ID with an F32 src1 keeps the MUL_MAT rule here, with a BF16 src1 it takes MMVF where
    // ggml_cuda_mul_mat_id does, since MMF can not read a BF16 src1
    const bool mul_mat_id_rule = is_mul_mat_id && src1->type == GGML_TYPE_BF16;
    use_mul_mat_vec_f = use_mul_mat_vec_f &&
        ggml_cuda_should_use_mmvf(src0, src1->type, dst->type, cc, warp_size, ne11, mul_mat_id_rule);

    if (gate && !ggml_cuda_should_use_mmvf(gate->src[0], src1->type, dst->type, cc, warp_size, ne11, mul_mat_id_rule)) {
        return false;
    }

    //we only support fusion for ncols_dst = 1
    if (tensor->op == GGML_OP_MUL_MAT && dst->ne[1] != 1) {
        return false;
    }

    if (tensor->op == GGML_OP_MUL_MAT_ID && dst->ne[2] != 1) {
        return false;
    }


    return use_mul_mat_vec_f;
}

bool ggml_cuda_should_fuse_mul_mat_vec_q(const ggml_tensor * tensor) {
    ggml_tensor *       src0 = tensor->src[0];
    ggml_tensor *       src1 = tensor->src[1];
    const ggml_tensor * dst  = tensor;

    const bool bad_padding_clear = ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE &&
                                   ggml_nbytes(src0) != ggml_backend_buffer_get_alloc_size(src0->buffer, src0) &&
                                   src0->view_src;

    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    bool use_mul_mat_vec_q = ggml_cuda_should_use_mmvq(src0->type, cc, src1->ne[1]) && !bad_padding_clear &&
                             (src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_BF16) &&
                             (dst->type  == GGML_TYPE_F32 || dst->type  == GGML_TYPE_BF16);

    // fusion is not universally faster on Pascal
    if (cc < GGML_CUDA_CC_VOLTA) {
        return false;
    }
    //we only support fusion for ncols_dst = 1
    if (tensor->op == GGML_OP_MUL_MAT && dst->ne[1] != 1) {
        return false;
    }

    if (tensor->op == GGML_OP_MUL_MAT_ID && dst->ne[2] > get_mmvq_mmid_max_batch(src0->type, cc)) {
        return false;
    }

    // do not fuse the matmuls that few-row MMQ takes in ggml_cuda_mul_mat_id
    if (tensor->op == GGML_OP_MUL_MAT_ID && ggml_cuda_should_use_mmq_few(src0, src1, tensor->src[2], tensor, cc)) {
        return false;
    }

    return use_mul_mat_vec_q;
}

static bool ggml_cuda_match_shared_expert(const ggml_cgraph * graph, int routed_idx, int shared_idx) {
    if (routed_idx + 2 >= graph->n_nodes || shared_idx + 2 >= graph->n_nodes || shared_idx < routed_idx + 3) {
        return false;
    }
    const int nodes[] = { routed_idx, routed_idx + 1, routed_idx + 2, shared_idx, shared_idx + 1, shared_idx + 2 };
    const ggml_op ops[] = { GGML_OP_MUL_MAT_ID, GGML_OP_MUL_MAT_ID, GGML_OP_GLU,
                           GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_GLU };
    const int outputs[] = { routed_idx + 2, shared_idx + 2 };
    if (!ggml_can_fuse_subgraph_ext(graph, nodes, 6, ops, outputs, 2)) {
        return false;
    }

    const ggml_tensor * routed = graph->nodes[routed_idx + 2];
    const ggml_tensor * shared = graph->nodes[shared_idx + 2];
    const ggml_tensor * gate = routed->src[0];
    const ggml_tensor * up = routed->src[1];
    const ggml_tensor * shared_gate = shared->src[0];
    const ggml_tensor * shared_up = shared->src[1];
    const auto is_pair = [&](const ggml_tensor * a, const ggml_tensor * b, int idx) {
        return (a == graph->nodes[idx] && b == graph->nodes[idx + 1]) ||
               (b == graph->nodes[idx] && a == graph->nodes[idx + 1]);
    };
    // only batch-size independent checks here: graph_optimize must produce the same graph topology for every ubatch
    // size, otherwise ggml-alloc has to re-reserve (and the scheduler to synchronize) at runtime.
    // the MMVQ batch size check is done in ggml_cuda_try_fuse
    if (!is_pair(gate, up, routed_idx) || !is_pair(shared_gate, shared_up, shared_idx) ||
            !ggml_cuda_should_fuse_mul_mat(up, gate, routed) ||
            !ggml_cuda_should_fuse_mul_mat(shared_up, shared_gate, shared) ||
            ggml_get_src_scale(up, 0) || ggml_get_src_scale(shared_up, 0) ||
            !up->src[0]->buffer ||
            !ggml_is_quantized(up->src[0]->type)) {
        return false;
    }
    const ggml_tensor * input = up->src[1];
    const ggml_tensor * weight = up->src[0];
    const ggml_tensor * shared_weight = shared_up->src[0];
    if (input->op != GGML_OP_RESHAPE || input->src[0] != shared_up->src[1] ||
            input->ne[1] != 1 || input->ne[3] != 1 || !ggml_is_contiguous(input) ||
            !ggml_is_contiguous(shared_up->src[1]) || !ggml_is_matrix(shared_up->src[1]) ||
            weight->type != shared_weight->type || weight->ne[0] != shared_weight->ne[0] ||
            weight->ne[1] != shared_weight->ne[1] || weight->nb[1] != shared_weight->nb[1] || weight->ne[3] != 1 ||
            !ggml_is_matrix(shared_weight) || !ggml_is_contiguous(shared_weight) ||
            !ggml_is_contiguous(shared_gate->src[0]) || !ggml_is_contiguous(routed) || !ggml_is_contiguous(shared)) {
        return false;
    }
    if (shared_weight->op != GGML_OP_NONE || shared_gate->src[0]->op != GGML_OP_NONE || routed->type != shared->type ||
            ggml_get_glu_op(routed) != ggml_get_glu_op(shared) ||
            ggml_get_op_params_f32(routed, 3) != ggml_get_op_params_f32(shared, 3)) {
        return false;
    }
    return true;
}

// Buffer- and batch-size independent, so graph_optimize produces the same graph topology for every ubatch size (see #29986).
static bool ggml_cuda_mul_mat_q_fusion_matches(const ggml_tensor * up, const ggml_tensor * gate, const ggml_tensor * glu, const int device) {
    const ggml_tensor * x_up = up->src[0];
    const ggml_tensor * y    = up->src[1];

    if ((up->op != GGML_OP_MUL_MAT && up->op != GGML_OP_MUL_MAT_ID) || !ggml_cuda_mmq_fusion_supported(x_up->type) ||
            (y->type != GGML_TYPE_F32 && y->type != GGML_TYPE_BF16)) {
        return false;
    }

    // The fused kernel is only compiled for weights whose rows fill whole tiles (no fallback).
    if (ggml_cuda_mmq_needs_fallback(x_up->ne[1])) {
        return false;
    }

    if (!ggml_cuda_should_fuse_mul_mat(up, gate, glu)) {
        return false;
    }

    // The fused kernel runs both MUL_MATs at one src1 precision, see ggml_cuda_mul_mat_q.
    if (ggml_prec_get_src(up, 1) != ggml_prec_get_src(gate, 1)) {
        return false;
    }

    // The fused write-back applies SWIGLU_OAI with the default alpha and limit of ggml_cuda_op_swiglu_oai_single.
    if (ggml_get_glu_op(glu) == GGML_GLU_OP_SWIGLU_OAI && (ggml_get_op_params_f32(glu, 2) != 1.702f || ggml_get_op_params_f32(glu, 3) != 7.0f)) {
        return false;
    }

    // NVIDIA only: the fused write-back relies on the MMA accumulator layout.
    return turing_mma_available(ggml_cuda_info().devices[device].cc);
}

static bool ggml_cuda_should_fuse_mul_mat_q(const ggml_tensor * up, const ggml_tensor * gate, const ggml_tensor * glu) {
    // A hinted matmul can be fused, but its unfused path may be faster (e.g. FWHT for GGML_HINT_SRC0_IS_HADAMARD).
    if (ggml_get_op_params_i32(up, 1) != GGML_HINT_NONE || ggml_get_op_params_i32(gate, 1) != GGML_HINT_NONE) {
        return false;
    }

    // The padding of a compute-buffer weight that is a view cannot be cleared, see ggml_cuda_mul_mat.
    const auto bad_padding_clear = [](const ggml_tensor * x) {
        return ggml_backend_buffer_get_usage(x->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE &&
            ggml_nbytes(x) != ggml_backend_buffer_get_alloc_size(x->buffer, x) && x->view_src;
    };
    const int device = ggml_cuda_get_device();
    if (!ggml_cuda_mul_mat_q_fusion_matches(up, gate, glu, device) || bad_padding_clear(up->src[0]) || bad_padding_clear(gate->src[0])) {
        return false;
    }

    // The batch size checks are done here, not in ggml_cuda_mul_mat_q_fusion_matches.
    const ggml_tensor * x_up = up->src[0];
    const ggml_tensor * y    = up->src[1];
    const int           cc   = ggml_cuda_info().devices[device].cc;

    // For MUL_MAT_ID: the MMVQ/MMQ choice of ggml_cuda_mul_mat_id, with the nominal tiles of all experts (the per-expert token counts are only known on the GPU).
    const bool    is_id     = up->op == GGML_OP_MUL_MAT_ID;
    const int64_t ncols     = is_id ? y->ne[2]    : y->ne[1];
    const int64_t nchannels = is_id ? x_up->ne[2] : y->ne[2]*y->ne[3];
    const bool    use_mmvq  = is_id ? ncols <= get_mmvq_mmid_max_batch(x_up->type, cc) : ggml_cuda_should_use_mmvq(x_up->type, cc, ncols);
    // do not fuse the matmuls that few-row MMQ takes in ggml_cuda_mul_mat; for MUL_MAT_ID the fused MMQ keeps the expert gate and up
    if (!is_id && ggml_cuda_should_use_mmq_few(x_up, y, nullptr, up, cc)) {
        return false;
    }
    if (use_mmvq || !ggml_cuda_should_use_mmq(x_up->type, cc, ncols, /*n_experts =*/ is_id ? x_up->ne[2] : 0)) {
        return false;
    }

    // The fused kernel needs one block per tile (no stream-k split), so only fuse if the tiling is efficient.
    return ggml_cuda_mmq_fusion_is_efficient(x_up->type, ggml_prec_get_src(up, 1), x_up->ne[1], ncols, nchannels, device);
}

static bool ggml_cuda_should_fuse_rope_set_rows(const ggml_tensor * rope,
                                                const ggml_tensor * view,
                                                const ggml_tensor * set_rows) {

    if (rope->op != GGML_OP_ROPE || view->op != GGML_OP_VIEW || set_rows->op != GGML_OP_SET_ROWS) {
        return false;
    }
    // ne3 not tested
    if (rope->src[0]->ne[3] != 1) {
        return false;
    }

    if (set_rows->type != GGML_TYPE_F32 && set_rows->type != GGML_TYPE_F16 && set_rows->type != GGML_TYPE_BF16) {
        return false;
    }

    // BF16 rope fuses into an F16 or BF16 cache, other ropes not into a BF16 cache
    if (rope->type == GGML_TYPE_BF16 ? set_rows->type == GGML_TYPE_F32 : set_rows->type == GGML_TYPE_BF16) {
        return false;
    }

    if (set_rows->src[1]->type != GGML_TYPE_I64) {
        return false;
    }

    // The view should flatten two dims of rope into one dim
    if (!ggml_is_contiguous(view) || view->ne[0] != rope->ne[0] * rope->ne[1]) {
        return false;
    }

    // Only norm/neox/multi shaders have the fusion code
    const int mode = ((const int32_t *) rope->op_params)[2];
    if (mode != GGML_ROPE_TYPE_NORMAL && mode != GGML_ROPE_TYPE_NEOX &&
        mode != GGML_ROPE_TYPE_MROPE && mode != GGML_ROPE_TYPE_IMROPE) {
        return false;
    }

    return true;
}

// a BF16 rope written as F32 (flash attention reads Q as F32)
static bool ggml_cuda_should_fuse_rope_cpy(const ggml_tensor * rope, const ggml_tensor * cpy) {
    if (rope->op != GGML_OP_ROPE || cpy->op != GGML_OP_CPY || cpy->src[0] != rope) {
        return false;
    }

    if (rope->src[0]->type != GGML_TYPE_BF16 || rope->type != GGML_TYPE_BF16 || cpy->type != GGML_TYPE_F32) {
        return false;
    }

    // the kernel writes cpy with the strides of rope
    if (!ggml_is_contiguous(rope) || !ggml_is_contiguous(cpy)) {
        return false;
    }

    const int mode = ((const int32_t *) rope->op_params)[2];
    return mode == GGML_ROPE_TYPE_NORMAL || mode == GGML_ROPE_TYPE_NEOX ||
           mode == GGML_ROPE_TYPE_MROPE  || mode == GGML_ROPE_TYPE_IMROPE;
}

static bool ggml_cuda_should_fuse_rms_norm_mul_rope(const ggml_tensor * rms_norm,
                                                    const ggml_tensor * mul,
                                                    const ggml_tensor * rope) {
    if (rms_norm->op != GGML_OP_RMS_NORM || mul->op != GGML_OP_MUL || rope->op != GGML_OP_ROPE) {
        return false;
    }

    // x is F32 or BF16, the norm weight is F32
    const ggml_type     type    = rms_norm->src[0]->type;
    const ggml_tensor * mul_src = mul->src[0] == rms_norm ? mul->src[1] : mul->src[0];
    if ((type != GGML_TYPE_F32 && type != GGML_TYPE_BF16) || rms_norm->type != type ||
        mul_src->type != GGML_TYPE_F32 || mul->type != type || rope->type != type) {
        return false;
    }

    if (rope->src[0] != mul) {
        return false;
    }

    // the fused kernel does not write rms_norm or mul, so they cannot be the weight or the freq factors
    if (mul->src[0] == mul->src[1]) {
        return false;
    }
    for (int i = 1; i < GGML_MAX_SRC; ++i) {
        if (rope->src[i] == rms_norm || rope->src[i] == mul) {
            return false;
        }
    }

    //if rms norm is the B operand, then we don't handle broadcast
    if (rms_norm == mul->src[1] && !ggml_are_same_shape(mul->src[0], rms_norm)) {
        return false;
    }

    if (!ggml_are_same_shape(rms_norm, mul)) {
        return false;
    }

    //rms_norm kernel assumes contiguous rows
    if (!ggml_is_contiguous_rows(rms_norm->src[0]) ||
        !ggml_is_contiguous_rows(mul->src[0]) || !ggml_is_contiguous_rows(mul->src[1])) {
        return false;
    }

    const int mode = ((const int32_t *) rope->op_params)[2];
    if (mode != GGML_ROPE_TYPE_NORMAL && mode != GGML_ROPE_TYPE_NEOX &&
        mode != GGML_ROPE_TYPE_MROPE && mode != GGML_ROPE_TYPE_IMROPE) {
        return false;
    }

    if (mode & GGML_ROPE_TYPE_MROPE) {
        int sections[4];
        memcpy(sections, (const int32_t *) rope->op_params + 11, sizeof(int) * 4);
        const int sect_dims = sections[0] + sections[1] + sections[2] + sections[3];
        if ((sections[0] <= 0 && sections[1] <= 0 && sections[2] <= 0) || sect_dims <= 0) {
            return false;
        }
    }

    const int n_dims = ((const int32_t *) rope->op_params)[1];
    if (n_dims % 2 != 0 || rope->src[0]->ne[0] % 2 != 0) {
        return false;
    }

    // ggml_rope_set_offset is not yet supported in the fused kernel
    const int n_offs = ((const int32_t *) rope->op_params)[15];
    if (n_offs != 0) {
        return false;
    }

    return true;
}

// match gated_delta_net + the strided cpy that scatters its state snapshots into the cache
// (slot i -> rollback group i, slot 0 newest), so the kernel can write them and skip the cpy.
static int ggml_cuda_try_gdn_cache_fusion(
        const ggml_cgraph * cgraph, int node_idx, ggml_cuda_gated_delta_net_fused_cache & fused_state_cpy) {
    const ggml_tensor * gdn = cgraph->nodes[node_idx];
    // the kernel skips the snapshot tail, so the gdn output must not be a graph output
    if (gdn->op != GGML_OP_GATED_DELTA_NET || gdn->type != GGML_TYPE_F32 ||
        (gdn->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return 0;
    }

    const ggml_tensor * src_v     = gdn->src[2];
    const int64_t       S_v       = src_v->ne[0];
    const int64_t       H         = src_v->ne[1];
    const int64_t       n_tokens  = src_v->ne[2];
    const int64_t       n_seqs    = src_v->ne[3];
    const int64_t       D         = S_v * S_v * H;
    const int64_t       K         = ggml_get_op_params_i32(gdn, 0); // snapshot slot count
    const int64_t       n_written = std::min<int64_t>(n_tokens, K); // newest n_written slots are written

    // snapshot tail starts right after the attention scores
    const size_t tail_off = ggml_row_size(GGML_TYPE_F32, S_v * H * n_tokens * n_seqs);

    // snapshot cpy is the first real node after the gdn (skip views/no-ops)
    const ggml_tensor * cpy  = nullptr;
    int                 skip = 0;
    for (int j = node_idx + 1; j < cgraph->n_nodes && cpy == nullptr; ++j) {
        const ggml_tensor * n = cgraph->nodes[j];
        if (ggml_cuda_is_view_or_noop(n)) {
            continue;
        }
        if (n->op != GGML_OP_CPY || (n->flags & GGML_TENSOR_FLAG_OUTPUT)) {
            return 0;
        }
        cpy  = n;
        skip = j - node_idx;
    }
    if (cpy == nullptr) {
        return 0;
    }

    const ggml_tensor * src = cpy->src[0]; // view of the gdn snapshot tail
    const ggml_tensor * dst = cpy->src[1]; // cache view the kernel writes to

    // src must be this gdn's snapshot tail (contiguous, at the tail offset)
    if (src->op != GGML_OP_VIEW || src->view_src != gdn || src->view_offs != tail_off ||
        !ggml_is_contiguous(src)) {
        return 0;
    }

    // dst is the [D, n_seqs, n_written] cache view; require nb[1] == D (the per-seq stride the kernel
    // assumes). ggml_cpy pins src to the same element count.
    const std::array<int64_t, GGML_MAX_DIMS> expected_ne = { D, n_seqs, n_written, 1 };
    if (dst->op != GGML_OP_VIEW || dst->type != GGML_TYPE_F32 || dst->data == nullptr ||
        !std::equal(expected_ne.begin(), expected_ne.end(), dst->ne) ||
        dst->nb[0] != ggml_type_size(GGML_TYPE_F32) || dst->nb[1] != (size_t) ggml_row_size(GGML_TYPE_F32, D)) {
        return 0;
    }

    fused_state_cpy.data        = (float *) dst->data; // rollback group 0 (newest)
    fused_state_cpy.slot_stride = K > 1 ? (int64_t) (dst->nb[2] / sizeof(float)) : 0;

    // rs_replay: the next 4 real nodes may store the k, v, g, beta inputs into the pending rows
    if (gdn->src[6] != nullptr && gdn->src[3]->ne[0] == 1) {
        int    j = node_idx + skip + 1;
        int    skip_in = skip;
        float * in_dst[4];
        int64_t in_nb2[4];
        int64_t in_nb3[4];
        int i = 0;
        for (; i < 4 && j < cgraph->n_nodes; ++j) {
            const ggml_tensor * n = cgraph->nodes[j];
            if (ggml_cuda_is_view_or_noop(n)) {
                continue;
            }
            const ggml_tensor * in = gdn->src[1 + i];
            const ggml_tensor * d  = n->src[1];
            // the cpy reads the whole input, directly or through a view of the same data
            const ggml_tensor * s0 = n->src[0];
            const bool whole_in = s0 == in || (s0 != nullptr && s0->data == in->data && ggml_are_same_shape(s0, in) &&
                                               ggml_are_same_stride(s0, in));
            if (n->op != GGML_OP_CPY || (n->flags & GGML_TENSOR_FLAG_OUTPUT) || !whole_in ||
                d->type != GGML_TYPE_F32 || d->data == nullptr || !ggml_are_same_shape(d, in) ||
                d->nb[0] != sizeof(float) || d->nb[1] != d->ne[0]*sizeof(float) || d->nb[2] != d->ne[0]*d->ne[1]*sizeof(float)) {
                break;
            }
            in_dst[i] = (float *) d->data;
            in_nb2[i] = d->nb[2] / sizeof(float);
            in_nb3[i] = d->nb[3] / sizeof(float);
            skip_in   = j - node_idx;
            ++i;
        }
        if (i == 4) {
            for (int c = 0; c < 4; ++c) {
                fused_state_cpy.in_dst[c] = in_dst[c];
                fused_state_cpy.in_nb2[c] = in_nb2[c];
                fused_state_cpy.in_nb3[c] = in_nb3[c];
            }
            skip = skip_in;
        }
    }

    return skip;
}

// match ssm_scan + the strided cpy that scatters its state snapshots into the cache, so the kernel writes them and skips the cpy
static int ggml_cuda_try_ssm_scan_cache_fusion(
        const ggml_cgraph * cgraph, int node_idx, ggml_cuda_ssm_scan_fused_cache & fused_state_cpy) {
    const ggml_tensor * ssm = cgraph->nodes[node_idx];
    // the kernel skips the snapshot tail, so the scan output must not be a graph output
    if (ssm->op != GGML_OP_SSM_SCAN || ssm->type != GGML_TYPE_F32 || (ssm->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return 0;
    }

    const int64_t K = ggml_get_op_params_i32(ssm, 0); // snapshot slot count

    const ggml_tensor * s = ssm->src[0];
    const ggml_tensor * x = ssm->src[1];
    const ggml_tensor * A = ssm->src[3];

    const int64_t d_state = s->ne[0];
    const int64_t D       = d_state * s->ne[1] * x->ne[1]; // d_state * head_dim * n_head
    const int64_t n_tok   = x->ne[2];
    const int64_t n_seqs  = x->ne[3];

    // only the mamba-2 kernels (group scan and SSD) write to the cache; mamba-1 still uses the cpy
    if (A->nb[1] != sizeof(float) || (d_state != 96 && d_state != 128 && d_state != 256)) {
        return 0;
    }

    // the scan reads its input rows from the cache (picked by ids), so with more than one seq a seq can read a row that another seq writes in the same launch
    if (n_seqs != 1) {
        return 0;
    }

    const int64_t n_written = std::min<int64_t>(n_tok, K);
    const size_t  tail_off  = ggml_row_size(GGML_TYPE_F32, ggml_nelements(x));

    // snapshot cpy is the first real node after the scan (skip views/no-ops)
    const ggml_tensor * cpy  = nullptr;
    int                 skip = 0;
    for (int j = node_idx + 1; j < cgraph->n_nodes && cpy == nullptr; ++j) {
        const ggml_tensor * n = cgraph->nodes[j];
        if (ggml_cuda_is_view_or_noop(n)) {
            continue;
        }
        if (n->op != GGML_OP_CPY || (n->flags & GGML_TENSOR_FLAG_OUTPUT)) {
            return 0;
        }
        cpy  = n;
        skip = j - node_idx;
    }
    if (cpy == nullptr) {
        return 0;
    }

    const ggml_tensor * src = cpy->src[0]; // view of the scan snapshot tail
    const ggml_tensor * dst = cpy->src[1]; // cache view the kernel writes to

    // src must be this scan's snapshot tail (contiguous, at the tail offset)
    if (src->op != GGML_OP_VIEW || src->view_src != ssm || src->view_offs != tail_off ||
        !ggml_is_contiguous(src)) {
        return 0;
    }

    // dst is the [D, n_seqs, n_written] cache view; require nb[1] == D, the per-seq stride the kernel takes from src0->nb[3]
    const std::array<int64_t, GGML_MAX_DIMS> expected_ne = { D, n_seqs, n_written, 1 };
    if (dst->op != GGML_OP_VIEW || dst->type != GGML_TYPE_F32 || dst->data == nullptr ||
        !std::equal(expected_ne.begin(), expected_ne.end(), dst->ne) ||
        dst->nb[0] != ggml_type_size(GGML_TYPE_F32) || dst->nb[1] != (size_t) ggml_row_size(GGML_TYPE_F32, D)) {
        return 0;
    }

    fused_state_cpy.data        = (float *) dst->data; // rollback slot 0 (newest)
    fused_state_cpy.slot_stride = K > 1 ? (int64_t) (dst->nb[2] / sizeof(float)) : 0;
    return skip;
}

// expert group selection from build_moe_ffn (n_expert_groups > 1)
// src0/src1 index into this table, -1 is the (biased) probs, -2 is not checked
static const struct {
    ggml_op op;
    int     src0;
    int     src1;
} topk_moe_group_pattern[] = {
    { GGML_OP_RESHAPE,  -1, -2 }, //  0: [n_exp_per_group, n_expert_groups, n_tokens]
    { GGML_OP_RESHAPE,   0, -2 }, //  1: [1, n_exp_per_group, n_expert_groups, n_tokens]
    { GGML_OP_ARGSORT,   0, -2 }, //  2
    { GGML_OP_VIEW,      2, -2 }, //  3: top-2 per group
    { GGML_OP_GET_ROWS,  1,  3 }, //  4
    { GGML_OP_RESHAPE,   4, -2 }, //  5
    { GGML_OP_SUM_ROWS,  5, -2 }, //  6: group scores
    { GGML_OP_RESHAPE,   6, -2 }, //  7
    { GGML_OP_ARGSORT,   7, -2 }, //  8
    { GGML_OP_VIEW,      8, -2 }, //  9: top n_group_used groups
    { GGML_OP_GET_ROWS,  0,  9 }, // 10
    { GGML_OP_FILL,      0, -2 }, // 11
    { GGML_OP_SET_ROWS, 10,  9 }, // 12: unused groups -> -inf
    { GGML_OP_RESHAPE,  12, -2 }, // 13: [n_expert, n_tokens]
};

static bool ggml_cuda_topk_moe_group_fusion(const struct ggml_cgraph * cgraph, int node_idx, const ggml_tensor * selection, ggml_cuda_topk_moe_args & args) {
    const int n_ops = (int) std::size(topk_moe_group_pattern);
    if (node_idx + n_ops > cgraph->n_nodes) {
        return false;
    }

    ggml_tensor ** nodes = cgraph->nodes + node_idx;
    auto src_ok = [&](const ggml_tensor * src, int idx) {
        return idx == -2 || src == (idx == -1 ? selection : nodes[idx]);
    };

    for (int i = 0; i < n_ops; i++) {
        const auto & p = topk_moe_group_pattern[i];
        if (nodes[i]->op != p.op || !src_ok(nodes[i]->src[0], p.src0) || !src_ok(nodes[i]->src[1], p.src1)) {
            return false;
        }
    }

    const int n_groups     = nodes[0]->ne[1];
    const int n_group_used = nodes[9]->ne[0];

    if (nodes[3]->ne[0] != 2 || nodes[12]->src[2] != nodes[11] || ggml_get_op_params_f32(nodes[11], 0) != -INFINITY ||
            n_groups > WARP_SIZE) {
        return false;
    }

    args.n_groups     = n_groups;
    args.n_group_used = n_group_used;
    return true;
}

static bool ggml_cuda_topk_moe_fusion(const struct ggml_cgraph * cgraph, int node_idx, ggml_cuda_topk_moe_args & args) {
    args.sigmoid         = false;
    args.sqrt_softplus   = false;
    args.softmax         = false;
    args.delayed_softmax = false;
    args.prob_bias       = false;
    args.norm            = false;
    args.norm_bias       = false;
    args.n_groups        = 0;
    args.n_group_used    = 0;

    const int      n_nodes = cgraph->n_nodes;
    ggml_tensor ** nodes   = cgraph->nodes;

    if (nodes[node_idx]->op == GGML_OP_SOFT_MAX) {
        args.softmax = true;
    }

    if (nodes[node_idx]->op == GGML_OP_UNARY) {
        const ggml_unary_op unary_op = ggml_get_unary_op(nodes[node_idx]);
        if (unary_op == GGML_UNARY_OP_SIGMOID) {
            args.sigmoid = true;
        } else if (unary_op == GGML_UNARY_OP_SOFTPLUS && node_idx + 1 < n_nodes &&
                   nodes[node_idx + 1]->op == GGML_OP_SQRT && nodes[node_idx + 1]->src[0] == nodes[node_idx]) {
            // sqrt(softplus(x)) scoring (DeepSeek-V4)
            args.sqrt_softplus = true;
            node_idx++;
        } else {
            return false;
        }
    }

    if (nodes[node_idx]->op == GGML_OP_ARGSORT) {
        args.delayed_softmax = true;
    }

    node_idx++;

    if (args.sigmoid || args.sqrt_softplus || args.softmax) {
        // SOFTMAX -> RESHAPE
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_RESHAPE ||
                nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            return false;
        }
        ggml_tensor * probs_reshaped = nodes[node_idx];
        node_idx++;

        if (node_idx >= n_nodes) {
            return false;
        }

        // src of bias add is the unreshaped probs (-2 instead of -1)
        const ggml_tensor * selection = nodes[node_idx - 2];
        if (nodes[node_idx]->op == GGML_OP_ADD && nodes[node_idx]->src[0] == selection) {
            args.prob_bias = true;
            selection = nodes[node_idx];
            node_idx++;
        }

        if (ggml_cuda_topk_moe_group_fusion(cgraph, node_idx, selection, args)) {
            node_idx += (int) std::size(topk_moe_group_pattern);
            selection = nodes[node_idx - 1];
        }

        // RESHAPE/ADD/group mask -> ARGSORT
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_ARGSORT || nodes[node_idx]->src[0] != selection) {
            return false;
        }

        node_idx++;

        // ARGSORT-> VIEW
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_VIEW ||
                nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            return false;
        }

        // kept groups must hold all used experts
        if (args.n_groups > 0 && nodes[node_idx]->ne[0] > args.n_group_used * (probs_reshaped->ne[1] / args.n_groups)) {
            return false;
        }
        node_idx++;

        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_GET_ROWS) {
            return false;
        }

        // GET_ROWS
        if (nodes[node_idx]->src[0] != probs_reshaped || nodes[node_idx]->src[1] != nodes[node_idx - 1]) {
            return false;
        }
        node_idx++;
    } else if (args.delayed_softmax) {
        if (node_idx - 2 < 0) {
            return false;
        }
        ggml_tensor * probs_reshaped = nodes[node_idx - 2];

        // VIEW->ARGSORT
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_VIEW ||
            nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            return false;
        }
        node_idx++;

        // GET_ROWS
        if (node_idx >= n_nodes || nodes[node_idx]->src[1] != nodes[node_idx - 1] ||
                nodes[node_idx]->src[0] != probs_reshaped) {
            return false;
        }
        node_idx++;

        static const std::vector<ggml_op> remaining_ops = { GGML_OP_RESHAPE, GGML_OP_SOFT_MAX, GGML_OP_RESHAPE };

        for (const ggml_op op : remaining_ops) {
            if (node_idx >= n_nodes || nodes[node_idx]->op != op || nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
                return false;
            }
            node_idx++;
        }
    }

    // At this point we can check for norm + scale. Everything is now at least valid till the norm
    if (node_idx >= n_nodes) {
        return true;
    }

    if (nodes[node_idx]->op == GGML_OP_RESHAPE) {
        //check RESHAPE->SUM_ROWS->CLAMP|SCALE->DIV->RESHAPE
        static const std::vector<ggml_op> norm_ops = { GGML_OP_RESHAPE, GGML_OP_SUM_ROWS };

        args.norm = true;
        for (const ggml_op op : norm_ops) {
            if (nodes[node_idx]->op == op && nodes[node_idx]->src[0] == nodes[node_idx - 1]) {
                node_idx++;
            } else {
                args.norm = false;
                return true;
            }
        }

        // the sum is clamped from below, or a SCALE with scale 1 adds a bias (DeepSeek-V4.1, Inkling 2)
        const ggml_tensor * denom = node_idx < n_nodes ? nodes[node_idx] : nullptr;
        const bool is_clamp = denom && denom->op == GGML_OP_CLAMP;
        const bool is_bias  = denom && denom->op == GGML_OP_SCALE && ggml_get_op_params_f32(denom, 0) == 1.0f;
        if ((!is_clamp && !is_bias) || denom->src[0] != nodes[node_idx - 1]) {
            args.norm = false;
            return true;
        }
        args.norm_bias = is_bias;
        node_idx++;

        // DIV <- CLAMP|SCALE, RESHAPE
        if (nodes[node_idx]->op != GGML_OP_DIV || nodes[node_idx]->src[1] != nodes[node_idx - 1] ||
            nodes[node_idx]->src[0] != nodes[node_idx - 3]) {
            args.norm = false;
            return true;
        }
        node_idx++;

        if (nodes[node_idx]->op != GGML_OP_RESHAPE || nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            args.norm = false;
            return true;
        }

        node_idx++;
    }

    if (nodes[node_idx]->op == GGML_OP_SCALE && nodes[node_idx]->src[0] == nodes[node_idx - 1]) {
        args.scale = true;
    }

    return true;
}

// the fused mat-vec kernels read a bias with the element strides of the result
static bool ggml_cuda_bias_has_dst_strides(const ggml_tensor * bias, const ggml_tensor * dst) {
    const size_t ts_bias = ggml_type_size(bias->type);
    const size_t ts_dst  = ggml_type_size(dst->type);
    if (bias->nb[0] != ts_bias || dst->nb[0] != ts_dst) {
        return false;
    }
    for (int i = 1; i < GGML_MAX_DIMS; ++i) {
        if (bias->nb[i] / ts_bias != dst->nb[i] / ts_dst) {
            return false;
        }
    }
    return true;
}

struct ggml_cuda_topk_moe_plan {
    std::vector<ggml_op> ops;
    int                  out_nodes[2] = { -1, -1 };
    ggml_tensor *        weights      = nullptr;
    ggml_tensor *        ids          = nullptr;
    const ggml_tensor *  bias         = nullptr;
    const ggml_tensor *  denom        = nullptr;
    const ggml_tensor *  scale        = nullptr;
};

static void ggml_cuda_topk_moe_build_plan(const ggml_cgraph * cgraph, int i, const ggml_cuda_topk_moe_args & args, ggml_cuda_topk_moe_plan & plan) {
    std::vector<ggml_op> & ops = plan.ops;
    ops.reserve(15);  // avoids a gcc -Wstringop-overflow false positive
    ops.push_back(GGML_OP_MUL_MAT);
    if (args.sigmoid) {
        ops.insert(ops.end(), { GGML_OP_UNARY });
    } else if (args.sqrt_softplus) {
        ops.insert(ops.end(), { GGML_OP_UNARY, GGML_OP_SQRT });
    } else {
        ops.insert(ops.end(), { GGML_OP_SOFT_MAX });
    }
    ops.push_back(GGML_OP_RESHAPE);
    if (args.prob_bias) {
        ops.push_back(GGML_OP_ADD);
        plan.bias = cgraph->nodes[i + ops.size() - 1]->src[1];
    }
    if (args.n_groups > 0) {
        for (const auto & p : topk_moe_group_pattern) {
            ops.push_back(p.op);
        }
    }
    ops.insert(ops.end(), { GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS });
    plan.out_nodes[0] = i + ops.size() - 2;
    plan.ids          = cgraph->nodes[plan.out_nodes[0]];

    if (args.norm) {
        ops.insert(ops.end(), { GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, args.norm_bias ? GGML_OP_SCALE : GGML_OP_CLAMP,
                                GGML_OP_DIV, GGML_OP_RESHAPE });
        plan.denom = cgraph->nodes[i + ops.size() - 3];
    }
    if (args.scale) {
        ops.insert(ops.end(), { GGML_OP_SCALE });
        plan.scale = cgraph->nodes[i + ops.size() - 1];
    }

    plan.out_nodes[1] = i + ops.size() - 1;
    plan.weights      = cgraph->nodes[plan.out_nodes[1]];
}

bool ggml_cuda_check_fusion_memory_ranges(const ggml_cgraph * cgraph,
                                          const int           node_idx,
                                          const int           node_count,
                                          const int *         out_nodes,
                                          const int           out_count,
                                          const ggml_tensor * may_alias,
                                          const bool          check_inputs) {
    auto nodes_overlap = [&](const ggml_tensor * a, const ggml_tensor * b) {
        const int64_t a_start = (int64_t) a->data;
        const int64_t a_end   = a_start + ggml_backend_buft_get_alloc_size(a->buffer->buft, a);

        const int64_t b_start = (int64_t) b->data;
        const int64_t b_end   = b_start + ggml_backend_buft_get_alloc_size(b->buffer->buft, b);

        if ((b_start <= a_start && a_start < b_end) || (a_start <= b_start && b_start < a_end)) {
            return true;
        }

        return false;
    };

    bool is_ok = true;

    for (int i = 0; i < out_count; ++i) {
        const ggml_tensor * dst = cgraph->nodes[out_nodes[i]];

        for (int j = node_idx; j < node_idx + node_count; ++j) {
            // Loop over all srcs of all nodes in the fusion. If the src overlaps
            // the destination and the src is not an intermediate node that's being
            // elided, then disable fusion.

            for (int src_idx = 0; src_idx < GGML_MAX_SRC; ++src_idx) {
                const ggml_tensor * src = cgraph->nodes[j]->src[src_idx];

                // src[1] of a CPY is the tensor it writes to, not an input
                if (!src || (src->op == GGML_OP_NONE && (!check_inputs || !src->buffer)) || src == may_alias ||
                    (may_alias && src->data == may_alias->data && src->type == may_alias->type &&
                     ggml_nbytes(src) == ggml_nbytes(may_alias) && ggml_is_contiguous(src) && ggml_is_contiguous(may_alias)) ||
                    (cgraph->nodes[j]->op == GGML_OP_CPY && src_idx == 1)) {
                    continue;
                }

                if (nodes_overlap(dst, src)) {
                    bool found = false;

                    for (int k = node_idx; k < j; ++k) {
                        if (cgraph->nodes[k] == src) {
                            found = true;
                            break;
                        }
                    }

                    if (!found) {
                        is_ok = false;
                        break;
                    }
                }
            }
        }
    }

    return is_ok;
}

// The long form spans 2*k + 1 nodes. ggml_can_fuse_subgraph() accepts at most
// 31 nodes, so k <= 15; larger values use the per-operation path.
static constexpr int MOE_WEIGHTED_REDUCTION_MAX_EXPERTS = 15;

struct ggml_cuda_moe_weighted_reduction_match {
    const ggml_tensor * experts      = nullptr;
    const ggml_tensor * expert_scale = nullptr;
    const ggml_tensor * weights      = nullptr;
    ggml_tensor *       dst          = nullptr;
    int                 node_count   = 0;
};

static bool ggml_cuda_match_moe_weighted_reduction(
        const ggml_cgraph * cgraph,
        int node_idx,
        ggml_cuda_moe_weighted_reduction_match & match) {
    // the experts, the products, the views and the sums are all F32 or all BF16, the router weights F32
    const ggml_tensor * first = cgraph->nodes[node_idx];
    if (first->op != GGML_OP_MUL || (first->type != GGML_TYPE_F32 && first->type != GGML_TYPE_BF16) || !ggml_is_contiguous(first)) {
        return false;
    }
    const ggml_type act_type = first->type;

    auto split_mul = [](const ggml_tensor * mul, const ggml_tensor *& full, const ggml_tensor *& broadcast) {
        auto is_weights = [mul](const ggml_tensor * tensor) {
            return tensor && tensor->type == GGML_TYPE_F32 && ggml_is_contiguous(tensor) && tensor->ne[0] == 1 &&
                tensor->ne[1] == mul->ne[1] && tensor->ne[2] == mul->ne[2] && tensor->ne[3] == mul->ne[3];
        };
        auto is_experts = [mul](const ggml_tensor * tensor) {
            return tensor && tensor->type == mul->type && ggml_is_contiguous(tensor) &&
                ggml_are_same_shape(tensor, mul);
        };

        if (is_experts(mul->src[0]) && is_weights(mul->src[1])) {
            full      = mul->src[0];
            broadcast = mul->src[1];
            return true;
        }
        if (is_experts(mul->src[1]) && is_weights(mul->src[0])) {
            full      = mul->src[1];
            broadcast = mul->src[0];
            return true;
        }
        return false;
    };

    const ggml_tensor * weighted     = first;
    const ggml_tensor * experts      = nullptr;
    const ggml_tensor * expert_scale = nullptr;
    const ggml_tensor * weights      = nullptr;
    int                 mul_count    = 1;

    // Match both structural forms:
    //   (experts * expert_scale) * router_weight
    //   experts * router_weight
    // The matcher does not depend on the model or quantization type.
    if (node_idx + 1 < cgraph->n_nodes) {
        const ggml_tensor * second = cgraph->nodes[node_idx + 1];
        const ggml_tensor * scaled = nullptr;
        const ggml_tensor * route  = nullptr;
        const ggml_tensor * raw    = nullptr;
        const ggml_tensor * scale  = nullptr;
        if (second->op == GGML_OP_MUL && second->type == act_type && ggml_is_contiguous(second) &&
                split_mul(second, scaled, route) && scaled == first && split_mul(first, raw, scale)) {
            weighted     = second;
            experts      = raw;
            expert_scale = scale;
            weights      = route;
            mul_count    = 2;
        }
    }

    if (experts == nullptr && !split_mul(first, experts, weights)) {
        return false;
    }

    const int     n_expert_used = (int) weighted->ne[1];
    const int64_t n_tokens      = weighted->ne[2] * weighted->ne[3];
    if (n_expert_used < 2 || n_expert_used > MOE_WEIGHTED_REDUCTION_MAX_EXPERTS) {
        return false;
    }

    const int node_count = 2 * n_expert_used + mul_count - 1;
    if (node_idx + node_count > cgraph->n_nodes) {
        return false;
    }

    std::vector<ggml_op> ops(node_count, GGML_OP_VIEW);
    ops[0] = GGML_OP_MUL;
    if (mul_count == 2) {
        ops[1] = GGML_OP_MUL;
    }
    std::vector<const ggml_tensor *> views;
    views.reserve(n_expert_used);
    const ggml_tensor * previous = nullptr;
    int n_adds = 0;
    for (int offset = mul_count; offset < node_count; ++offset) {
        const ggml_tensor * candidate = cgraph->nodes[node_idx + offset];
        ops[offset] = candidate->op;

        if (candidate->op == GGML_OP_VIEW) {
            const int expert = (int) views.size();
            if (expert >= n_expert_used || candidate->src[0] != weighted || candidate->view_src != weighted ||
                    candidate->type != act_type || candidate->ne[0] != weighted->ne[0] ||
                    candidate->ne[1] != n_tokens || candidate->ne[2] != 1 || candidate->ne[3] != 1 ||
                    candidate->nb[0] != weighted->nb[0] || candidate->nb[1] != weighted->nb[2] ||
                    candidate->view_offs != (size_t) expert * weighted->nb[1]) {
                return false;
            }
            views.push_back(candidate);
            continue;
        }

        if (candidate->op != GGML_OP_ADD || views.size() < 2 || n_adds + 1 >= (int) views.size()) {
            return false;
        }
        const ggml_tensor * lhs = n_adds == 0 ? views[0] : previous;
        const ggml_tensor * rhs = views[n_adds + 1];
        if (candidate->src[0] != lhs || candidate->src[1] != rhs || candidate->type != act_type) {
            return false;
        }
        previous = candidate;
        ++n_adds;
    }

    if ((int) views.size() != n_expert_used || n_adds != n_expert_used - 1 || previous == nullptr) {
        return false;
    }
    if (!ggml_is_contiguous(previous) || previous->ne[0] != weighted->ne[0] ||
            previous->ne[1] != n_tokens || previous->ne[2] != 1 || previous->ne[3] != 1) {
        return false;
    }

    const int output_idx = node_idx + node_count - 1;
    if (!ggml_can_fuse_subgraph(cgraph, node_idx, node_count, ops.data(), &output_idx, 1)) {
        return false;
    }

    match.experts      = experts;
    match.expert_scale = expert_scale;
    match.weights      = weights;
    match.dst          = cgraph->nodes[output_idx];
    match.node_count   = node_count;
    return true;
}


static bool ggml_cuda_can_fuse(const struct ggml_cgraph *                cgraph,
                               int                                       node_idx,
                               std::initializer_list<enum ggml_op>       ops,
                               std::initializer_list<enum ggml_unary_op> unary_ops) {
#ifndef NDEBUG
    const size_t num_unary = std::count(ops.begin(), ops.end(), GGML_OP_UNARY);
    GGML_ASSERT(unary_ops.size() == num_unary);
#endif

    const auto is_equal = [](const std::initializer_list<enum ggml_op> & list1,
                             const std::initializer_list<enum ggml_op> & list2) {
        return std::equal(list1.begin(), list1.end(), list2.begin(), list2.end());
    };

    std::initializer_list<enum ggml_op> mul_mat_bias_glu_ops    = { GGML_OP_MUL_MAT,    GGML_OP_ADD,    GGML_OP_MUL_MAT,    GGML_OP_ADD,    GGML_OP_GLU };
    std::initializer_list<enum ggml_op> mul_mat_id_bias_glu_ops = { GGML_OP_MUL_MAT_ID, GGML_OP_ADD_ID, GGML_OP_MUL_MAT_ID, GGML_OP_ADD_ID, GGML_OP_GLU };

    std::initializer_list<enum ggml_op> mul_mat_id_glu_ops = { GGML_OP_MUL_MAT_ID, GGML_OP_MUL_MAT_ID, GGML_OP_GLU };
    std::initializer_list<enum ggml_op> mul_mat_glu_ops    = { GGML_OP_MUL_MAT,    GGML_OP_MUL_MAT,    GGML_OP_GLU };

    if ((is_equal(mul_mat_bias_glu_ops, ops) || is_equal(mul_mat_id_bias_glu_ops, ops)) &&
        ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 4 })) {
        const ggml_tensor * ffn_gate      = cgraph->nodes[node_idx];
        const ggml_tensor * ffn_gate_bias = cgraph->nodes[node_idx + 1];
        const ggml_tensor * ffn_up        = cgraph->nodes[node_idx + 2];
        const ggml_tensor * ffn_up_bias   = cgraph->nodes[node_idx + 3];
        const ggml_tensor * glu           = cgraph->nodes[node_idx + 4];

        if (ggml_cuda_should_fuse_mul_mat(ffn_up, ffn_gate, glu, ffn_up_bias, ffn_gate_bias)) {
            int out_nodes[] = { node_idx + 4 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
    }

    if ((is_equal(mul_mat_id_glu_ops, ops) || is_equal(mul_mat_glu_ops, ops)) &&
        ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 2 })) {
        const ggml_tensor * ffn_gate = cgraph->nodes[node_idx];
        const ggml_tensor * ffn_up   = cgraph->nodes[node_idx + 1];
        const ggml_tensor * glu      = cgraph->nodes[node_idx + 2];

        if (ggml_cuda_should_fuse_mul_mat(ffn_up, ffn_gate, glu)) {
            // mmvq quantizes src1 into a pool buffer before the matmul writes, so the output may overlap src1
            const bool src1_quantized = !ggml_cuda_should_fuse_mul_mat_vec_f(ffn_up, ffn_gate) && ggml_cuda_should_fuse_mul_mat_vec_q(ffn_up);
            int out_nodes[] = { node_idx + 2 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1, src1_quantized ? ffn_up->src[1] : nullptr);
        }
    }

    std::initializer_list<enum ggml_op> rms_norm_mul_rope_ops          = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE };
    std::initializer_list<enum ggml_op> rms_norm_mul_rope_cpy_ops      = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE, GGML_OP_CPY };
    std::initializer_list<enum ggml_op> rms_norm_mul_rope_set_rows_ops = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS };

    if (is_equal(rms_norm_mul_rope_set_rows_ops, ops) && ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 4 })) {
        const ggml_tensor * rms_norm = cgraph->nodes[node_idx];
        const ggml_tensor * mul      = cgraph->nodes[node_idx + 1];
        const ggml_tensor * rope     = cgraph->nodes[node_idx + 2];
        const ggml_tensor * view     = cgraph->nodes[node_idx + 3];
        const ggml_tensor * set_rows = cgraph->nodes[node_idx + 4];

        if (ggml_check_edges(cgraph, node_idx, {{1, 0, 0}, {2, 0, 1}, {3, 0, 2}, {4, 0, 3}}) &&
            ggml_cuda_should_fuse_rms_norm_mul_rope(rms_norm, mul, rope) &&
            ggml_cuda_should_fuse_rope_set_rows(rope, view, set_rows)) {
            int out_nodes[] = { node_idx + 4 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
    }

    if (is_equal(rms_norm_mul_rope_cpy_ops, ops) && ggml_can_fuse(cgraph, node_idx, ops)) {
        const ggml_tensor * rms_norm = cgraph->nodes[node_idx];
        const ggml_tensor * mul      = cgraph->nodes[node_idx + 1];
        const ggml_tensor * rope     = cgraph->nodes[node_idx + 2];
        const ggml_tensor * cpy      = cgraph->nodes[node_idx + 3];

        if (ggml_cuda_should_fuse_rms_norm_mul_rope(rms_norm, mul, rope) && ggml_cuda_should_fuse_rope_cpy(rope, cpy)) {
            // the cpy is allocated after the rope, it may reuse an input that only the fused nodes read (e.g. pos)
            int out_nodes[] = { node_idx + 3 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1, nullptr, true);
        }
        return false;
    }

    if (is_equal(rms_norm_mul_rope_ops, ops) && ggml_can_fuse(cgraph, node_idx, ops)) {
        const ggml_tensor * rms_norm = cgraph->nodes[node_idx];
        const ggml_tensor * mul      = cgraph->nodes[node_idx + 1];
        const ggml_tensor * rope     = cgraph->nodes[node_idx + 2];

        if (ggml_cuda_should_fuse_rms_norm_mul_rope(rms_norm, mul, rope)) {
            // a block reads its row before it writes it, so the output may be the norm input itself but must not overlap it otherwise
            const ggml_tensor * x = rms_norm->src[0];
            const bool x_in_place = x->data == rope->data && ggml_are_same_stride(x, rope);
            int out_nodes[] = { node_idx + 2 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1, x_in_place ? x : nullptr);
        }
        return false;
    }

    std::initializer_list<enum ggml_op> rope_set_rows_ops = { GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS };

    if (is_equal(rope_set_rows_ops, ops) && ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 2 })) {
        const ggml_tensor * rope     = cgraph->nodes[node_idx];
        const ggml_tensor * view     = cgraph->nodes[node_idx + 1];
        const ggml_tensor * set_rows = cgraph->nodes[node_idx + 2];

        if (ggml_cuda_should_fuse_rope_set_rows(rope, view, set_rows)) {
            int out_nodes[] = { node_idx + 2 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
    }

    std::initializer_list<enum ggml_op> rope_cpy_ops = { GGML_OP_ROPE, GGML_OP_CPY };

    if (is_equal(rope_cpy_ops, ops) && ggml_can_fuse(cgraph, node_idx, ops)) {
        const ggml_tensor * rope = cgraph->nodes[node_idx];
        const ggml_tensor * cpy  = cgraph->nodes[node_idx + 1];

        // normal rope stores a pair of F32 values with one 8-byte store
        const bool aligned = ((const int32_t *) rope->op_params)[2] != GGML_ROPE_TYPE_NORMAL || ggml_cuda_is_aligned(cpy, 2*sizeof(float));

        if (ggml_cuda_should_fuse_rope_cpy(rope, cpy) && aligned) {
            // the cpy is allocated after the rope, it may reuse an input that only the rope reads (e.g. pos)
            int out_nodes[] = { node_idx + 1 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1, nullptr, true);
        }
        return false;
    }

    // scale_out*sigmoid(scale_in*post) as the hc_post weights (qwen4exp hc_combine)
    std::initializer_list<enum ggml_op> hc_post_gate_ops = { GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST };

    if (is_equal(hc_post_gate_ops, ops) && ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 3 })) {
        const ggml_tensor * scale_in  = cgraph->nodes[node_idx];
        const ggml_tensor * sigmoid   = cgraph->nodes[node_idx + 1];
        const ggml_tensor * scale_out = cgraph->nodes[node_idx + 2];

        // the chain must feed hc_post->src[2]; a bias on either scale is not handled
        if (ggml_check_edges(cgraph, node_idx, {{1, 0, 0}, {2, 0, 1}, {3, 2, 2}}) &&
            ggml_get_unary_op(sigmoid) == GGML_UNARY_OP_SIGMOID &&
            ggml_get_op_params_f32(scale_in, 1) == 0.0f && ggml_get_op_params_f32(scale_out, 1) == 0.0f &&
            scale_in->src[0]->type == scale_out->type &&
            ggml_are_same_shape(scale_in->src[0], scale_out)) {
            int out_nodes[] = { node_idx + 3 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
        return false;
    }

    // scale_out*sigmoid(post) as the hc_post weights (qwen4exp hc_combine when inject was already scaled in hc_mix)
    std::initializer_list<enum ggml_op> hc_post_gate_ops_3 = { GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST };

    if (is_equal(hc_post_gate_ops_3, ops) && ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 2 })) {
        const ggml_tensor * sigmoid   = cgraph->nodes[node_idx];
        const ggml_tensor * scale_out = cgraph->nodes[node_idx + 1];

        if (ggml_check_edges(cgraph, node_idx, {{1, 0, 0}, {2, 2, 1}}) &&
            ggml_get_unary_op(sigmoid) == GGML_UNARY_OP_SIGMOID &&
            ggml_get_op_params_f32(scale_out, 1) == 0.0f &&
            sigmoid->src[0]->type == scale_out->type &&
            ggml_are_same_shape(sigmoid->src[0], scale_out)) {
            int out_nodes[] = { node_idx + 2 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
        return false;
    }

    if (!ggml_can_fuse(cgraph, node_idx, ops)) {
        return false;
    }

    if ((ops.size() == 2 || ops.size() == 3) && ops.begin()[0] == GGML_OP_NORM && ops.begin()[1] == GGML_OP_MUL) {
        const ggml_tensor * norm   = cgraph->nodes[node_idx];
        const ggml_tensor * mul    = cgraph->nodes[node_idx + 1];
        const ggml_tensor * weight = mul->src[0] == norm ? mul->src[1] : mul->src[0];
        if (norm->src[0]->type != GGML_TYPE_F32 || norm->type != GGML_TYPE_F32 || mul->type != GGML_TYPE_F32 ||
            weight->type != GGML_TYPE_F32 || !ggml_is_vector(weight) || weight->ne[0] != norm->ne[0] ||
            !ggml_is_contiguous(weight)) {
            return false;
        }
        if (ops.size() == 3) {
            const ggml_tensor * add  = cgraph->nodes[node_idx + 2];
            const ggml_tensor * bias = add->src[0] == mul ? add->src[1] : add->src[0];
            if (ops.begin()[2] != GGML_OP_ADD || add->type != GGML_TYPE_F32 || bias->type != GGML_TYPE_F32 ||
                !ggml_is_vector(bias) || bias->ne[0] != norm->ne[0] || !ggml_is_contiguous(bias)) {
                return false;
            }
        }
        return true;
    }

    if ((ops.size() == 2 || ops.size() == 3) && ops.begin()[0] == GGML_OP_RMS_NORM && ops.begin()[1] == GGML_OP_MUL) {
        const ggml_tensor *rms_norm = cgraph->nodes[node_idx];
        const ggml_tensor *mul      = cgraph->nodes[node_idx+1];
        const ggml_tensor *add      = nullptr;

        if (ops.size() == 3 && ops.begin()[2] == GGML_OP_ADD) {
            add = cgraph->nodes[node_idx+2];
        }

        // the mul operand is a norm weight, which model files store as F32;
        // the add operand is an F32 bias or a residual with the type of x
        const ggml_type type = rms_norm->type;
        if ((type != GGML_TYPE_F32 && type != GGML_TYPE_BF16) || rms_norm->src[0]->type != type) {
            return false;
        }

        const ggml_tensor * mul_src = mul->src[0] == rms_norm ? mul->src[1] : mul->src[0];
        if (mul_src->type != GGML_TYPE_F32 || mul->type != type) {
            return false;
        }

        if (add) {
            const ggml_tensor * add_src = add->src[0] == mul ? add->src[1] : add->src[0];
            if ((add_src->type != GGML_TYPE_F32 && add_src->type != type) || add->type != type) {
                return false;
            }
        }

        //if rms norm is the B operand, then we don't handle broadcast
        if (rms_norm == mul->src[1] && !ggml_are_same_shape(mul->src[0], rms_norm)) {
            return false;
        }

        //rms_norm kernel assumes contiguous rows
        if (!ggml_is_contiguous_rows(mul->src[0]) || !ggml_is_contiguous_rows(mul->src[1])) {
            return false;
        }

        if (add && (!ggml_is_contiguous(add->src[0]) || !ggml_is_contiguous_rows(add->src[1]))) {
            return false;
        }

        return true;
    }

    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_RMS_NORM && ops.begin()[1] == GGML_OP_SCALE) {
        const ggml_tensor * rms_norm = cgraph->nodes[node_idx];
        const ggml_tensor * scale    = cgraph->nodes[node_idx+1];

        if (rms_norm->src[0]->type != GGML_TYPE_F32 || rms_norm->type != GGML_TYPE_F32) {
            return false;
        }

        float bias;
        memcpy(&bias, (const float *) scale->op_params + 1, sizeof(float));

        return bias == 0.0f && scale->type == GGML_TYPE_F32;
    }

    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_SSM_CONV && ops.begin()[1] == GGML_OP_UNARY
     && unary_ops.size() == 1 && unary_ops.begin()[0] == GGML_UNARY_OP_SILU) {
        const ggml_tensor * ssm_conv = cgraph->nodes[node_idx];
        const ggml_tensor * silu     = cgraph->nodes[node_idx+1];
        if (ggml_get_unary_op(silu) != unary_ops.begin()[0]) {
            return false;
        }

        if ((ssm_conv->type != GGML_TYPE_F32 && ssm_conv->type != GGML_TYPE_BF16) || silu->type != ssm_conv->type) {
            return false;
        }

        return true;
    }

    if (ops.size() == 3 && ops.begin()[0] == GGML_OP_SSM_CONV && ops.begin()[1] == GGML_OP_ADD
     && ops.begin()[2] == GGML_OP_UNARY && unary_ops.size() == 1 && unary_ops.begin()[0] == GGML_UNARY_OP_SILU) {
        const ggml_tensor * ssm_conv = cgraph->nodes[node_idx];
        const ggml_tensor * add      = cgraph->nodes[node_idx+1];
        const ggml_tensor * silu     = cgraph->nodes[node_idx+2];
        if (ggml_get_unary_op(silu) != unary_ops.begin()[0]) {
            return false;
        }

        if ((ssm_conv->type != GGML_TYPE_F32 && ssm_conv->type != GGML_TYPE_BF16) || add->type != ssm_conv->type ||
            silu->type != ssm_conv->type) {
            return false;
        }

        // ADD must consume ssm_conv's output and broadcast a 1-D channel-wise bias.
        const ggml_tensor * bias = (add->src[0] == ssm_conv) ? add->src[1] : add->src[0];
        if (bias->type != GGML_TYPE_F32 || !ggml_is_contiguous(bias)) {
            return false;
        }
        if (ggml_nelements(bias) != ssm_conv->ne[0] || bias->ne[0] != ssm_conv->ne[0]) {
            return false;
        }

        return true;
    }

    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_UNARY && ops.begin()[1] == GGML_OP_MUL
     && unary_ops.size() == 1 && (unary_ops.begin()[0] == GGML_UNARY_OP_SILU || unary_ops.begin()[0] == GGML_UNARY_OP_SIGMOID || unary_ops.begin()[0] == GGML_UNARY_OP_SOFTPLUS)) {
        const ggml_tensor * unary = cgraph->nodes[node_idx];
        const ggml_tensor * mul   = cgraph->nodes[node_idx+1];

        if (ggml_get_unary_op(unary) != unary_ops.begin()[0]) {
            return false;
        }

        if (unary->type != GGML_TYPE_F32 && unary->type != GGML_TYPE_F16 && unary->type != GGML_TYPE_BF16) {
            return false;
        }

        if (unary->type != mul->type) {
            return false;
        }

        const ggml_tensor * other = (mul->src[0] == unary) ? mul->src[1] : mul->src[0];
        if (other->type != unary->type) {
            return false;
        }
        if (!ggml_is_contiguous_1(other) || !ggml_is_contiguous_1(unary->src[0]) || !ggml_are_same_shape(other, unary)) {
            return false;
        }

        return true;
    }

    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_UNARY && ops.begin()[1] == GGML_OP_SQR
     && unary_ops.size() == 1 && unary_ops.begin()[0] == GGML_UNARY_OP_RELU) {
        const ggml_tensor * unary = cgraph->nodes[node_idx];
        const ggml_tensor * sqr   = cgraph->nodes[node_idx+1];

        if (ggml_get_unary_op(unary) != GGML_UNARY_OP_RELU) {
            return false;
        }

        if (unary->type != GGML_TYPE_F32 && unary->type != GGML_TYPE_F16) {
            return false;
        }

        if (unary->type != sqr->type) {
            return false;
        }

        if (!ggml_is_contiguous(unary->src[0])) {
            return false;
        }

        return true;
    }

    if (ops.size() == 3 && ops.begin()[0] == GGML_OP_SCALE && ops.begin()[1] == GGML_OP_UNARY && ops.begin()[2] == GGML_OP_SCALE
     && unary_ops.size() == 1 && unary_ops.begin()[0] == GGML_UNARY_OP_TANH) {
        const ggml_tensor *scale  = cgraph->nodes[node_idx];
        const ggml_tensor *tanh   = cgraph->nodes[node_idx+1];
        const ggml_tensor *scale2 = cgraph->nodes[node_idx+2];

        // the fused softcap kernel is F32 only
        if (scale->src[0]->type != GGML_TYPE_F32 || scale->type != GGML_TYPE_F32) {
            return false;
        }

        // TODO: make the fused softcap kernel stride aware, it reads src and writes dst as dense
        if (!ggml_is_contiguous(scale->src[0]) || !ggml_is_contiguous(scale2)) {
            return false;
        }

        if (ggml_get_unary_op(tanh) != GGML_UNARY_OP_TANH) {
            return false;
        }

        // Check for bias
        if (ggml_get_op_params_f32(scale, 1) != 0.0f || ggml_get_op_params_f32(scale2, 1) != 0.0f) {
            return false;
        }

        return true;
    }

    return false;
}

// conv history of a recurrent layer (build_conv_state_replay):
// GET_ROWS(hist, cols) -> CONCAT(win, x) -> the store (VIEW, RESHAPE, VIEW, CPY) -> TRANSPOSE -> CONT -> SSM_CONV -> SILU
static int ggml_cuda_try_fuse_ssm_conv_hist(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    static constexpr ggml_op ops[] = {
        GGML_OP_GET_ROWS, GGML_OP_CONCAT, GGML_OP_VIEW, GGML_OP_RESHAPE, GGML_OP_VIEW, GGML_OP_CPY,
        GGML_OP_TRANSPOSE, GGML_OP_CONT, GGML_OP_SSM_CONV, GGML_OP_UNARY,
    };
    constexpr int n = sizeof(ops)/sizeof(ops[0]);

    if (i + n > cgraph->n_nodes) {
        return 0;
    }
    for (int k = 0; k < n; ++k) {
        if (cgraph->nodes[i + k]->op != ops[k]) {
            return 0;
        }
    }

    ggml_tensor ** nd = cgraph->nodes + i;

    const ggml_tensor * win   = nd[0];
    const ggml_tensor * cat   = nd[1];
    const ggml_tensor * tail  = nd[2];
    const ggml_tensor * store = nd[4];
    const ggml_tensor * conv  = nd[8];
    ggml_tensor *       silu  = nd[9];

    const ggml_tensor * hist = win->src[0];
    const ggml_tensor * cols = win->src[1];
    const ggml_tensor * x    = cat->src[1];
    const ggml_tensor * w    = conv->src[1];

    if (cat->src[0] != win || ggml_get_op_params_i32(cat, 0) != 1 || tail->src[0] != cat || tail->view_src != cat ||
        nd[5]->src[0] != tail || nd[5]->src[1] != store || nd[6]->src[0] != cat || nd[7]->src[0] != nd[6] ||
        conv->src[0] != nd[7] || silu->src[0] != conv || ggml_get_unary_op(silu) != GGML_UNARY_OP_SILU) {
        return 0;
    }

    const int64_t C      = cat->ne[0];
    const int64_t n_conv = win->ne[1];
    const int64_t n_t    = x->ne[1];
    const int64_t S      = cat->ne[2];
    const int64_t n_dst  = tail->ne[1];

    for (const ggml_tensor * t : { hist, win, x, cat, tail, store, w, conv, (const ggml_tensor *) silu }) {
        if (t->type != GGML_TYPE_F32 || t->nb[0] != sizeof(float)) {
            return 0;
        }
    }
    // the kernel takes d_conv 4 and one thread per channel in blocks of 128
    if (n_conv != 3 || w->ne[0] != n_conv + 1 || w->ne[1] != C || C % 128 != 0 || n_t < 1 || n_t > 32 || cat->ne[3] != 1 ||
        hist->ne[0] != C || hist->ne[2] != S || cols->ne[0] != n_conv || cols->ne[1] != S || cols->nb[0] != sizeof(int32_t) ||
        x->ne[0] != C || x->ne[2] != S || !ggml_is_contiguous(cat) || !ggml_is_contiguous(silu) ||
        silu->ne[0] != C || silu->ne[1] != n_t || silu->ne[2] != S) {
        return 0;
    }
    // the store keeps the last n_dst columns
    if (n_dst < 1 || n_dst > n_conv + n_t || tail->ne[0] != C || tail->ne[2] != S || tail->nb[1] != cat->nb[1] ||
        tail->nb[2] != cat->nb[2] || tail->view_offs != (size_t) (n_conv + n_t - n_dst)*cat->nb[1] || !ggml_are_same_shape(tail, store)) {
        return 0;
    }

    // the store views are views of the history outside the group
    const int     idxs[]    = { i, i + 1, i + 2, i + 5, i + 6, i + 7, i + 8, i + 9 };
    const ggml_op ops_ext[] = { ops[0], ops[1], ops[2], ops[5], ops[6], ops[7], ops[8], ops[9] };
    const int     outs[]    = { i + 5, i + 9 };
    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, 8, ops_ext, outs, 2)) {
        return 0;
    }

    // a thread reads the window of its channel before it stores, so the store may be the history itself
    if (hist->data != store->data || hist->nb[1] != store->nb[1] || hist->nb[2] != store->nb[2]) {
        return 0;
    }
    for (const ggml_tensor * src : { hist, cols, x, w }) {
        if (ggml_cuda_tensors_overlap(silu, src) || (src != hist && ggml_cuda_tensors_overlap(store, src))) {
            return 0;
        }
    }

    ggml_cuda_ssm_conv_state args = {};
    args.state    = (const float *) hist->data;
    args.state_sc = 1;
    args.state_sj = hist->nb[1]/sizeof(float);
    args.state_ss = hist->nb[2]/sizeof(float);
    args.cols     = (const int32_t *) cols->data;
    args.cols_ss  = cols->nb[1]/sizeof(int32_t);
    args.x        = (const float *) x->data;
    args.x_st     = x->nb[1]/sizeof(float);
    args.x_ss     = x->nb[2]/sizeof(float);
    args.store    = (float *) store->data;
    args.store_sc = 1;
    args.store_sj = store->nb[1]/sizeof(float);
    args.store_ss = store->nb[2]/sizeof(float);
    args.n_dst    = n_dst;

    ggml_cuda_op_ssm_conv_state(*cuda_ctx, args, w, silu);
    return n - 1;
}

// conv state of a recurrent layer without rollback (build_conv_state):
// CONCAT(state, x^T) -> the store (VIEW, VIEW, CPY) -> SSM_CONV -> SILU
static int ggml_cuda_try_fuse_ssm_conv_state(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    static constexpr ggml_op ops[] = {
        GGML_OP_CONCAT, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_CPY, GGML_OP_SSM_CONV, GGML_OP_UNARY,
    };
    constexpr int n = sizeof(ops)/sizeof(ops[0]);

    if (i + n > cgraph->n_nodes) {
        return 0;
    }
    for (int k = 0; k < n; ++k) {
        if (cgraph->nodes[i + k]->op != ops[k]) {
            return 0;
        }
    }

    ggml_tensor ** nd = cgraph->nodes + i;

    const ggml_tensor * cat   = nd[0];
    const ggml_tensor * tail  = nd[1];
    const ggml_tensor * store = nd[2];
    const ggml_tensor * conv  = nd[4];
    ggml_tensor *       silu  = nd[5];

    const ggml_tensor * state = cat->src[0];
    const ggml_tensor * xt    = cat->src[1];
    const ggml_tensor * w     = conv->src[1];

    if (ggml_get_op_params_i32(cat, 0) != 0 || xt->op != GGML_OP_TRANSPOSE || tail->src[0] != cat || tail->view_src != cat ||
        nd[3]->src[0] != tail || nd[3]->src[1] != store || conv->src[0] != cat || silu->src[0] != conv ||
        ggml_get_unary_op(silu) != GGML_UNARY_OP_SILU) {
        return 0;
    }

    const ggml_tensor * x = xt->src[0];

    const int64_t n_conv = state->ne[0];
    const int64_t C      = cat->ne[1];
    const int64_t S      = cat->ne[2];
    const int64_t n_t    = x->ne[1];

    for (const ggml_tensor * t : { state, x, cat, tail, store, w, conv, (const ggml_tensor *) silu }) {
        if (t->type != GGML_TYPE_F32 || t->nb[0] != sizeof(float)) {
            return 0;
        }
    }
    // the kernel takes d_conv 4 and one thread per channel in blocks of 128
    if (n_conv != 3 || w->ne[0] != n_conv + 1 || w->ne[1] != C || C % 128 != 0 || n_t < 1 || n_t > 32 || cat->ne[3] != 1 ||
        state->ne[1] != C || state->ne[2] != S || x->ne[0] != C || x->ne[2] != S || !ggml_is_contiguous(cat) ||
        !ggml_is_contiguous(silu) || silu->ne[0] != C || silu->ne[1] != n_t || silu->ne[2] != S) {
        return 0;
    }
    // the store keeps the last n_conv columns of each channel, one row of the state per seq
    if (tail->ne[0] != n_conv || tail->ne[1] != C || tail->ne[2] != S || tail->nb[1] != cat->nb[1] || tail->nb[2] != cat->nb[2] ||
        tail->view_offs != (size_t) n_t*sizeof(float) || store->ne[0] != n_conv*C || store->ne[1] != S || store->ne[2] != 1 || store->ne[3] != 1) {
        return 0;
    }

    // the cell is a view of the state outside the group
    const int     idxs[]    = { i, i + 1, i + 3, i + 4, i + 5 };
    const ggml_op ops_ext[] = { ops[0], ops[1], ops[3], ops[4], ops[5] };
    const int     outs[]    = { i + 3, i + 5 };
    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, 5, ops_ext, outs, 2)) {
        return 0;
    }

    // a thread reads the window of its channel before it stores, so the store may be the state itself
    if (state->data != store->data || state->nb[1] != n_conv*sizeof(float) || state->nb[2] != store->nb[1]) {
        return 0;
    }
    for (const ggml_tensor * src : { state, x, w }) {
        if (ggml_cuda_tensors_overlap(silu, src) || (src != state && ggml_cuda_tensors_overlap(store, src))) {
            return 0;
        }
    }

    ggml_cuda_ssm_conv_state args = {};
    args.state    = (const float *) state->data;
    args.state_sc = n_conv;
    args.state_sj = 1;
    args.state_ss = state->nb[2]/sizeof(float);
    args.x        = (const float *) x->data;
    args.x_st     = x->nb[1]/sizeof(float);
    args.x_ss     = x->nb[2]/sizeof(float);
    args.store    = (float *) store->data;
    args.store_sc = n_conv;
    args.store_sj = 1;
    args.store_ss = store->nb[1]/sizeof(float);
    args.n_dst    = n_conv;

    ggml_cuda_op_ssm_conv_state(*cuda_ctx, args, w, silu);
    return n - 1;
}

static const ggml_tensor * ggml_cuda_view_root(const ggml_tensor * t) {
    while (t->view_src) {
        t = t->view_src;
    }
    return t;
}

// index of t in nodes [lo, hi), -1 if none
static int ggml_cuda_node_idx(const ggml_cgraph * cgraph, const ggml_tensor * t, int lo, int hi) {
    for (int j = std::max(lo, 0); j < std::min(hi, cgraph->n_nodes); ++j) {
        if (cgraph->nodes[j] == t) {
            return j;
        }
    }
    return -1;
}

// move the nodes `moved` (sorted) to right before node `end`, the other nodes keep their order
// state is what the moved nodes write in place (or null): no node in between may read or write it
static bool ggml_cuda_gather_nodes(ggml_cgraph * cgraph, const std::vector<int> & moved, int end, const ggml_tensor * state) {
    const int start = moved.front();

    std::vector<ggml_tensor *> run, kept;
    size_t k = 0;
    for (int j = start; j < end; ++j) {
        if (k < moved.size() && moved[k] == j) {
            run.push_back(cgraph->nodes[j]);
            ++k;
        } else {
            kept.push_back(cgraph->nodes[j]);
        }
    }
    if (k != moved.size()) {
        return false;
    }

    const auto is_moved = [&](const ggml_tensor * t) {
        return t && std::find(run.begin(), run.end(), t) != run.end();
    };
    for (const ggml_tensor * t : kept) {
        if (is_moved(t->view_src) || (state && ggml_cuda_view_root(t) == state)) {
            return false;
        }
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            const ggml_tensor * src = t->src[s];
            if (src && (is_moved(src) || is_moved(src->view_src) || (state && ggml_cuda_view_root(src) == state))) {
                return false;
            }
        }
    }

    std::copy(kept.begin(), kept.end(), cgraph->nodes + start);
    std::copy(run.begin(), run.end(), cgraph->nodes + start + kept.size());
    return true;
}

// gather the nodes of ggml_cuda_try_fuse_ssm_conv_hist or ggml_cuda_try_fuse_ssm_conv_state that end at the SILU at
// silu_idx, and keep x until the SILU
// no batch size checks here, graph_optimize must give the same node order for every ubatch size
static void ggml_cuda_gather_ssm_conv_state(ggml_cgraph * cgraph, int silu_idx, ggml_backend_graph_optimize_params * params) {
    if (silu_idx < 5) {
        return;
    }
    ggml_tensor *       silu = cgraph->nodes[silu_idx];
    const ggml_tensor * conv = cgraph->nodes[silu_idx - 1];
    if (silu->op != GGML_OP_UNARY || ggml_get_unary_op(silu) != GGML_UNARY_OP_SILU || silu->src[0] != conv || conv->op != GGML_OP_SSM_CONV) {
        return;
    }

    // with rollback the conv reads CONT(TRANSPOSE(cat)), without it the concat
    const ggml_tensor * cat = conv->src[0];
    int                 end = silu_idx - 1;
    if (cat->op == GGML_OP_CONT && cat->src[0]->op == GGML_OP_TRANSPOSE && cgraph->nodes[silu_idx - 2] == cat &&
        cgraph->nodes[silu_idx - 3] == cat->src[0]) {
        cat = cat->src[0]->src[0];
        end = silu_idx - 3;
    }
    if (cat->op != GGML_OP_CONCAT) {
        return;
    }
    const bool          hist = end == silu_idx - 3;
    const ggml_tensor * win  = cat->src[0];
    const ggml_tensor * x    = hist ? cat->src[1] : cat->src[1]->src[0];
    if (hist ? win->op != GGML_OP_GET_ROWS : cat->src[1]->op != GGML_OP_TRANSPOSE) {
        return;
    }

    const int lo      = end - 128;
    const int cat_idx = ggml_cuda_node_idx(cgraph, cat, lo, end);
    if (cat_idx < 0) {
        return;
    }

    // the store: CPY(VIEW(cat), VIEW(state))
    const ggml_tensor * cpy = nullptr;
    for (int j = cat_idx + 1; j < end && cpy == nullptr; ++j) {
        const ggml_tensor * t = cgraph->nodes[j];
        if (t->op == GGML_OP_CPY && t->src[0]->op == GGML_OP_VIEW && t->src[0]->src[0] == cat) {
            cpy = t;
        }
    }
    if (cpy == nullptr || cpy->src[1]->op != GGML_OP_VIEW) {
        return;
    }

    // the nodes of the run in graph order, the view of the state has a RESHAPE in front with rollback
    std::vector<const ggml_tensor *> run = { cat, cpy->src[0], cpy->src[1], cpy };
    if (hist) {
        run.insert(run.begin(), win);
        run.insert(run.begin() + 3, cpy->src[1]->src[0]);
    }
    std::vector<int> moved;
    for (const ggml_tensor * t : run) {
        const int idx = ggml_cuda_node_idx(cgraph, t, moved.empty() ? lo : moved.back() + 1, end);
        if (idx < 0) {
            return;
        }
        moved.push_back(idx);
    }

    if (ggml_cuda_gather_nodes(cgraph, moved, end, ggml_cuda_view_root(cpy->src[1]))) {
        params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(x), silu);
    }
}

// gated delta net with its inputs (single gate):
// RMS_NORM -> SCALE (q), RMS_NORM -> SCALE (k), ADD(alpha, dt) -> SOFTPLUS -> MUL(a) -> RESHAPE (gate), SIGMOID (beta),
// GATED_DELTA_NET -> the stores of ggml_cuda_try_gdn_cache_fusion
static int ggml_cuda_try_fuse_gdn_prologue(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    static constexpr ggml_op ops[] = {
        GGML_OP_RMS_NORM, GGML_OP_SCALE, GGML_OP_RMS_NORM, GGML_OP_SCALE, GGML_OP_ADD, GGML_OP_UNARY, GGML_OP_MUL,
        GGML_OP_RESHAPE, GGML_OP_UNARY, GGML_OP_GATED_DELTA_NET,
    };
    constexpr int n = sizeof(ops)/sizeof(ops[0]);

    if (i + n > cgraph->n_nodes) {
        return 0;
    }
    for (int k = 0; k < n; ++k) {
        if (cgraph->nodes[i + k]->op != ops[k]) {
            return 0;
        }
    }

    ggml_tensor ** nd  = cgraph->nodes + i;
    ggml_tensor *  gdn = nd[9];

    if (nd[1]->src[0] != nd[0] || nd[3]->src[0] != nd[2] || nd[5]->src[0] != nd[4] || nd[6]->src[0] != nd[5] || nd[7]->src[0] != nd[6] ||
        ggml_get_unary_op(nd[5]) != GGML_UNARY_OP_SOFTPLUS || ggml_get_unary_op(nd[8]) != GGML_UNARY_OP_SIGMOID ||
        gdn->src[0] != nd[1] || gdn->src[1] != nd[3] || gdn->src[3] != nd[7] || gdn->src[4] != nd[8]) {
        return 0;
    }

    const ggml_tensor * q     = nd[0]->src[0];
    const ggml_tensor * k     = nd[2]->src[0];
    const ggml_tensor * v     = gdn->src[2];
    const ggml_tensor * alpha = nd[4]->src[0];
    const ggml_tensor * dt    = nd[4]->src[1];
    const ggml_tensor * a     = nd[6]->src[1];
    const ggml_tensor * beta  = nd[8]->src[0];

    const int64_t S_v      = v->ne[0];
    const int64_t H        = v->ne[1];
    const int64_t n_tokens = v->ne[2];
    const int64_t n_seqs   = v->ne[3];

    for (int j = 0; j < n; ++j) {
        if (nd[j]->type != GGML_TYPE_F32) {
            return 0;
        }
    }
    for (const ggml_tensor * t : { q, k, alpha, dt, a, beta }) {
        if (t->type != GGML_TYPE_F32 || t->nb[0] != sizeof(float)) {
            return 0;
        }
    }

    // the kernel norms a row of 128 values per warp, as the rms_norm kernel does for aligned rows
    if (S_v != 128 || q->ne[0] != S_v ||
        !ggml_are_same_shape(q, nd[1]) || !ggml_are_same_shape(k, nd[3]) || !ggml_are_same_stride(q, k) ||
        !ggml_cuda_is_aligned(q, 16) || !ggml_cuda_is_aligned(k, 16) ||
        (uintptr_t) nd[1]->data % 16 != 0 || (uintptr_t) nd[3]->data % 16 != 0 ||
        ggml_get_op_params_f32(nd[0], 0) != ggml_get_op_params_f32(nd[2], 0) ||
        ggml_get_op_params_f32(nd[1], 0) != ggml_get_op_params_f32(nd[3], 0) ||
        ggml_get_op_params_f32(nd[1], 1) != 0.0f || ggml_get_op_params_f32(nd[3], 1) != 0.0f) {
        return 0;
    }

    // the gate and beta are one value per head, alpha is read with the strides of beta
    if (nd[7]->ne[0] != 1 || nd[7]->ne[1] != H || nd[7]->ne[2] != n_tokens || nd[7]->ne[3] != n_seqs || !ggml_are_same_shape(nd[7], beta) ||
        alpha->ne[0] != H || alpha->ne[1] != n_tokens || alpha->ne[2] != n_seqs || alpha->ne[3] != 1 ||
        !ggml_are_same_shape(alpha, nd[4]) || !ggml_are_same_shape(alpha, nd[6]) ||
        alpha->nb[0] != beta->nb[1] || alpha->nb[1] != beta->nb[2] || alpha->nb[2] != beta->nb[3] ||
        !ggml_is_contiguous(dt) || !ggml_is_contiguous(a) || dt->ne[0] != H || ggml_nelements(dt) != H || a->ne[0] != H || ggml_nelements(a) != H) {
        return 0;
    }

    // only together with the stores, and only where the kernel with the prologue runs
    ggml_cuda_gated_delta_net_fused_cache cache;
    const int skip = ggml_cuda_try_gdn_cache_fusion(cgraph, i + n - 1, cache);
    if (skip == 0 || !ggml_cuda_gated_delta_net_prologue_supported(cuda_ctx->device, gdn, cache)) {
        return 0;
    }

    // the group: the nodes above, the stores and their views of the gdn output, k, the gate and beta
    int     idxs[31];
    ggml_op ops_ext[31];
    int     outs[8];
    int     n_sub = 0;
    int     n_out = 0;
    for (int j = 0; j < n; ++j) {
        idxs[n_sub]      = i + j;
        ops_ext[n_sub++] = ops[j];
    }
    outs[n_out++] = i + n - 1;
    for (int j = i + n; j <= i + n - 1 + skip; ++j) {
        const ggml_tensor * t = cgraph->nodes[j];
        const bool is_store = t->op == GGML_OP_CPY;
        const bool is_view  = t->op == GGML_OP_VIEW && (t->view_src == gdn || t->view_src == nd[3] || t->view_src == nd[6] || t->view_src == nd[8]);
        if (!is_store && !is_view) {
            continue;
        }
        if (n_sub == 31 || n_out == 8) {
            return 0;
        }
        idxs[n_sub]      = j;
        ops_ext[n_sub++] = t->op;
        if (is_store) {
            outs[n_out++] = j;
        }
    }
    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, n_sub, ops_ext, outs, n_out)) {
        return 0;
    }

    for (const ggml_tensor * src : { q, k, alpha, dt, a, beta }) {
        if (ggml_cuda_tensors_overlap(gdn, src)) {
            return 0;
        }
    }

    ggml_cuda_gated_delta_net_prologue pro = {};
    pro.q        = (const float *) q->data;
    pro.k        = (const float *) k->data;
    pro.sq1      = q->nb[1]/sizeof(float);
    pro.sq2      = q->nb[2]/sizeof(float);
    pro.sq3      = q->nb[3]/sizeof(float);
    pro.eps      = ggml_get_op_params_f32(nd[0], 0);
    pro.qk_scale = ggml_get_op_params_f32(nd[1], 0);
    pro.beta     = (const float *) beta->data;
    pro.sb1      = beta->nb[1]/sizeof(float);
    pro.sb2      = beta->nb[2]/sizeof(float);
    pro.sb3      = beta->nb[3]/sizeof(float);
    pro.alpha    = (const float *) alpha->data;
    pro.dt       = (const float *) dt->data;
    pro.a        = (const float *) a->data;

    ggml_cuda_op_gated_delta_net_prologue(*cuda_ctx, gdn, cache, pro);
    return n - 1 + skip;
}

// gather the nodes of ggml_cuda_try_fuse_gdn_prologue in front of the gdn at gdn_idx, and keep what the kernel reads
// in their place until the gdn. no batch size checks here (see ggml_cuda_gather_ssm_conv_state)
static void ggml_cuda_gather_gdn_prologue(ggml_cgraph * cgraph, int gdn_idx, ggml_backend_graph_optimize_params * params) {
    ggml_tensor * gdn = cgraph->nodes[gdn_idx];
    if (gdn->op != GGML_OP_GATED_DELTA_NET) {
        return;
    }

    const ggml_tensor * q    = gdn->src[0];
    const ggml_tensor * k    = gdn->src[1];
    const ggml_tensor * gate = gdn->src[3];
    const ggml_tensor * beta = gdn->src[4];
    if (q->op != GGML_OP_SCALE || q->src[0]->op != GGML_OP_RMS_NORM || k->op != GGML_OP_SCALE || k->src[0]->op != GGML_OP_RMS_NORM ||
        gate->op != GGML_OP_RESHAPE || gate->src[0]->op != GGML_OP_MUL || gate->src[0]->src[0]->op != GGML_OP_UNARY ||
        gate->src[0]->src[0]->src[0]->op != GGML_OP_ADD || beta->op != GGML_OP_UNARY) {
        return;
    }
    const ggml_tensor * mul = gate->src[0];
    const ggml_tensor * add = mul->src[0]->src[0];

    std::vector<int> moved;
    for (const ggml_tensor * t : std::initializer_list<const ggml_tensor *>{ q->src[0], q, k->src[0], k, add, mul->src[0], mul, gate, beta }) {
        const int idx = ggml_cuda_node_idx(cgraph, t, moved.empty() ? gdn_idx - 128 : moved.back() + 1, gdn_idx);
        if (idx < 0) {
            return;
        }
        moved.push_back(idx);
    }

    if (ggml_cuda_gather_nodes(cgraph, moved, gdn_idx, nullptr)) {
        for (ggml_tensor * t : { q->src[0]->src[0], k->src[0]->src[0], add->src[0], beta->src[0] }) {
            params->add_alloc_dep(params->user_data, t, gdn);
        }
    }
}

// MUL -> ADD -> SIGMOID -> SCALE of the hyper-connection pre/post weights (deepseek4, glm5-next)
static int ggml_cuda_try_fuse_hc_weights(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    const ggml_op ops[4] = { GGML_OP_MUL, GGML_OP_ADD, GGML_OP_UNARY, GGML_OP_SCALE };
    int idxs[4];

    // the view of the base weights can be between the MUL and the ADD
    int j = i;
    for (int k = 0; k < 4; ++k, ++j) {
        while (j < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[j])) {
            ++j;
        }
        if (j >= cgraph->n_nodes || cgraph->nodes[j]->op != ops[k]) {
            return 0;
        }
        idxs[k] = j;
    }
    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, 4, ops, &idxs[3], 1)) {
        return 0;
    }

    const ggml_tensor * mul      = cgraph->nodes[idxs[0]];
    const ggml_tensor * add      = cgraph->nodes[idxs[1]];
    const ggml_tensor * sigmoid  = cgraph->nodes[idxs[2]];
    ggml_tensor *       dst      = cgraph->nodes[idxs[3]];
    const ggml_tensor * x        = mul->src[0];
    const ggml_tensor * scale_in = mul->src[1];
    const ggml_tensor * base     = add->src[1];

    // the fused kernel does not write the MUL output, so it cannot be the base
    if (add->src[0] != mul || base == mul || sigmoid->src[0] != add || dst->src[0] != sigmoid ||
        ggml_get_unary_op(sigmoid) != GGML_UNARY_OP_SIGMOID) {
        return 0;
    }
    for (const ggml_tensor * t : { x, scale_in, base, (const ggml_tensor *) dst }) {
        if (t->type != GGML_TYPE_F32 || t->nb[0] != sizeof(float)) {
            return 0;
        }
    }
    if (!ggml_is_matrix(x) || !ggml_are_same_shape(x, dst) || !ggml_is_scalar(scale_in) ||
        !ggml_is_vector(base) || base->ne[0] != x->ne[0]) {
        return 0;
    }

    // if only HC_PRE uses the weights, it computes them
    while (j < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[j])) {
        ++j;
    }
    if (j < cgraph->n_nodes && cgraph->nodes[j]->op == GGML_OP_DSV4_HC_PRE && ggml_node_has_n_uses(cgraph, idxs[3], 1)) {
        ggml_tensor * pre   = cgraph->nodes[j];
        const bool    gated = ggml_get_op_params_i32(pre, 1) != 0;
        if (pre->src[1] == dst && pre->type == GGML_TYPE_F32 && !gated && (pre->flags & GGML_TENSOR_FLAG_COMPUTE) &&
            !ggml_cuda_tensors_overlap(x, pre) && !ggml_cuda_tensors_overlap(scale_in, pre) && !ggml_cuda_tensors_overlap(base, pre)) {
            ggml_cuda_op_dsv4_hc_pre(*cuda_ctx, pre, dst);
            return j - i;
        }
    }

    const bool x_in_place = x->data == dst->data && x->nb[1] == dst->nb[1];
    if ((!x_in_place && ggml_cuda_tensors_overlap(x, dst)) || ggml_cuda_tensors_overlap(scale_in, dst) ||
        ggml_cuda_tensors_overlap(base, dst)) {
        return 0;
    }

    ggml_cuda_op_dsv4_hc_weights(*cuda_ctx, x, scale_in, base, dst);
    return idxs[3] - i;
}

// try and fuse nodes and return the number of nodes to skip
static hc_mix_prefetch ggml_cuda_hc_mix_find_prefetch(const ggml_cgraph * cgraph, int j0) {
    static const int64_t cap = (getenv("GGML_CUDA_HC_MIX_PREFETCH_KB") ? atoll(getenv("GGML_CUDA_HC_MIX_PREFETCH_KB")) : 4096)*1024;
    // cp.async.bulk.prefetch.L2 stalls ~20 us when a range ends within 8 MiB of unmapped VA past a buffer's 2 MiB-aligned end
    constexpr uintptr_t vmm_gran   = 2ull*1024*1024;
    constexpr uintptr_t tail_guard = 8ull*1024*1024;

    hc_mix_prefetch pf = {};
    int64_t total = 0;
    int     n     = 0;
    for (int j = j0; j < cgraph->n_nodes && n < HC_MIX_PREFETCH_MAX && total < cap; ++j) {
        const ggml_tensor * node = cgraph->nodes[j];
        if (node->op == GGML_OP_DSV4_HC_POST || node->op == GGML_OP_DSV4_HC_PRE) {
            break;
        }
        const ggml_tensor * w = node->src[0];
        if (node->op != GGML_OP_MUL_MAT || w->buffer == nullptr || ggml_backend_buffer_is_host(w->buffer) ||
                ggml_backend_buffer_get_usage(w->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
            continue;
        }
        // Fused MoE router preloads its own (possibly BF16-cached) weights via PDL before sync.
        if (j + 1 < cgraph->n_nodes && cgraph->nodes[j + 1]->src[0] == node &&
                (cgraph->nodes[j + 1]->op == GGML_OP_UNARY || cgraph->nodes[j + 1]->op == GGML_OP_SOFT_MAX)) {
            ggml_cuda_topk_moe_args args;
            if (ggml_cuda_topk_moe_fusion(cgraph, j + 1, args) && !args.delayed_softmax) {
                ggml_cuda_topk_moe_plan plan;
                ggml_cuda_topk_moe_build_plan(cgraph, j, args, plan);
                if (ggml_cuda_should_fuse_moe_router(node, plan.weights, args)) {
                    continue;
                }
            }
        }
        const uintptr_t a   = ((uintptr_t) w->data + 15) & ~(uintptr_t) 15;
        uintptr_t       end = (uintptr_t) w->data + ggml_nbytes(w);
        const uintptr_t buf_base = (uintptr_t) ggml_backend_buffer_get_base(w->buffer);
        const size_t    buf_size = ggml_backend_buffer_get_size(w->buffer);
        if (buf_base != 0 && buf_size > 0 && a >= buf_base && a < buf_base + buf_size) {
            const uintptr_t buf_end  = (buf_base + buf_size + vmm_gran - 1) & ~(vmm_gran - 1);
            const uintptr_t safe_end = buf_end > tail_guard ? buf_end - tail_guard : 0;
            if (end > safe_end) {
                end = safe_end;
            }
        }
        if (end <= a) {
            continue;
        }
        const int64_t sz = std::min<int64_t>((int64_t) (end - a), cap - total) & ~(int64_t) 15;
        if (sz <= 0) {
            continue;
        }
        pf.ptr[n]  = (const char *) a;
        pf.size[n] = sz;
        total += sz;
        ++n;
    }
    return pf;
}

static int ggml_cuda_match_hc_mix(int device, const ggml_cgraph * cgraph, int i, bool allocated) {
    static constexpr ggml_op ops[] = {
        GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_RESHAPE, GGML_OP_RESHAPE, GGML_OP_MUL_MAT, GGML_OP_SCALE,
        GGML_OP_VIEW, GGML_OP_UNARY, GGML_OP_MUL_MAT, GGML_OP_RESHAPE, GGML_OP_DSV4_HC_PRE,
    };
    constexpr int n = sizeof(ops)/sizeof(ops[0]);

    if (cgraph->nodes[i]->op != GGML_OP_RMS_NORM || i + n > cgraph->n_nodes) {
        return 0;
    }
    for (int k = 0; k < n; ++k) {
        if (cgraph->nodes[i + k]->op != ops[k]) {
            return 0;
        }
    }

    ggml_tensor * const * nd = cgraph->nodes + i;
    const ggml_tensor * rms = nd[0];
    const ggml_tensor * mul = nd[1];
    const ggml_tensor * xn2 = nd[2];
    const ggml_tensor * xn3 = nd[3];
    const ggml_tensor * mmd = nd[4];
    const ggml_tensor * sc  = nd[5];
    const ggml_tensor * lo  = nd[6];
    const ggml_tensor * act = nd[7];
    const ggml_tensor * mmu = nd[8];
    const ggml_tensor * g3  = nd[9];
    const ggml_tensor * pre = nd[10];

    const ggml_tensor * x      = rms->src[0];
    const ggml_tensor * w_norm = mul->src[1];
    const ggml_tensor * w_down = mmd->src[0];
    const ggml_tensor * w_up   = mmu->src[0];

    const int64_t n_embd = x->ne[0];
    const int64_t hc     = x->ne[1];
    const int64_t nt     = x->ne[2];

    if (x->type != GGML_TYPE_F32 || x->nb[0] != sizeof(float) || x->ne[3] != 1 ||
        !ggml_cuda_hc_mix_supported(device, n_embd, hc, w_up->ne[0], nt)) {
        return 0;
    }
    if (mul->src[0] != rms || w_norm->type != GGML_TYPE_F32 || !ggml_is_contiguous(w_norm) || w_norm->ne[0] != n_embd ||
        (w_norm->ne[1] != 1 && w_norm->ne[1] != hc) || w_norm->ne[2] != 1 || w_norm->ne[3] != 1) {
        return 0;
    }
    if (xn2->src[0] != mul || xn3->src[0] != xn2 || !ggml_is_contiguous(mul) || xn2->ne[0] != n_embd*hc || xn2->ne[1] != nt) {
        return 0;
    }
    if (mmd->src[1] != xn2 || mmd->src[2] || mmd->src[3] || w_down->type != GGML_TYPE_Q8_0 || w_down->ne[0] != n_embd*hc ||
        w_down->ne[2] != 1 || w_down->ne[3] != 1 || w_down->nb[0] != ggml_type_size(GGML_TYPE_Q8_0) || w_down->ne[1] <= w_up->ne[0]) {
        return 0;
    }
    if (sc->src[0] != mmd || sc->type != GGML_TYPE_F32 || sc->ne[0] != w_down->ne[1] || sc->ne[1] != nt || sc->nb[0] != sizeof(float)) {
        return 0;
    }
    if (lo->src[0] != sc || lo->view_offs != 0 || lo->ne[0] != w_up->ne[0] || lo->ne[1] != nt) {
        return 0;
    }
    if (ggml_get_unary_op(act) != GGML_UNARY_OP_SILU || act->src[0] != lo) {
        return 0;
    }
    if (mmu->src[1] != act || mmu->src[2] || mmu->src[3] || w_up->type != GGML_TYPE_Q8_0 || w_up->ne[1] != n_embd*hc ||
        w_up->ne[2] != 1 || w_up->ne[3] != 1 || w_up->nb[0] != ggml_type_size(GGML_TYPE_Q8_0)) {
        return 0;
    }
    if (g3->src[0] != mmu || pre->src[0] != xn3 || pre->src[1] != g3 || ggml_get_op_params_i32(pre, 1) == 0 ||
        pre->type != GGML_TYPE_F32 || pre->ne[0] != n_embd || pre->ne[1] != nt || pre->nb[0] != sizeof(float)) {
        return 0;
    }

    const int outputs[] = { i + 5, i + n - 1 };
    if (!ggml_can_fuse_subgraph(cgraph, i, n, ops, outputs, 2)) {
        return 0;
    }
    if (allocated && !ggml_cuda_check_fusion_memory_ranges(cgraph, i, n, outputs, 2)) {
        return 0;
    }
    return n;
}

int ggml_cuda_hc_mix_len(int device, const ggml_cgraph * cgraph, int i) {
    return ggml_cuda_match_hc_mix(device, cgraph, i, false);
}

static int ggml_cuda_try_fuse_hc_mix(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    const int n = ggml_cuda_match_hc_mix(cuda_ctx->device, cgraph, i, true);
    if (n == 0) {
        return 0;
    }

    ggml_tensor ** nd  = cgraph->nodes + i;
    ggml_tensor *  pre = nd[10];
    int    q8_layout = -1;
    void * q8        = nullptr;
    if (pre->ne[2] == 1 && pre->ne[3] == 1) {
        // Cluster q8_1 prefill only pays off when a quantized MUL_MAT immediately follows on the
        // critical path; when F32/BF16 router or indexer runs first, cluster launch slows up.
        int next = i + n;
        while (next < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[next])) {
            ++next;
        }
        if (next < cgraph->n_nodes) {
            const ggml_tensor * mm = cgraph->nodes[next];
            if (mm->op == GGML_OP_MUL_MAT && mm->src[1] != nullptr && mm->src[1]->data == pre->data &&
                    ggml_is_quantized(mm->src[0]->type)) {
                q8 = ggml_cuda_q8_1_prefill(*cuda_ctx, cgraph, next, pre,
                    ggml_cuda_q8_1_layout_bit(GGML_CUDA_Q8_1_MMQ_FEW_D4) |
                    ggml_cuda_q8_1_layout_bit(GGML_CUDA_Q8_1_MMQ_FEW_DS4) |
                    ggml_cuda_q8_1_layout_bit(GGML_CUDA_Q8_1_MMVQ), &q8_layout);
            }
        }
    }
    ggml_cuda_op_dsv4_hc_mix(*cuda_ctx, nd[0], nd[1], nd[4], nd[5], nd[8], pre,
        ggml_cuda_hc_mix_find_prefetch(cgraph, i + n), q8, q8_layout);
    return n - 1;
}


static int ggml_cuda_match_add_hc_post(const ggml_cgraph * cgraph, int i, bool allocated, int & g0) {
    const ggml_tensor * add = cgraph->nodes[i];
    if (add->op != GGML_OP_ADD || ggml_is_empty(add) || i + 1 >= cgraph->n_nodes) {
        return 0;
    }

    g0 = i + 1;
    if (ggml_cuda_is_view_or_noop(cgraph->nodes[g0])) {
        ++g0;
    }
    if (g0 >= cgraph->n_nodes) {
        return 0;
    }
    const int ng = cgraph->nodes[g0]->op == GGML_OP_SCALE ? 3 : 2;
    if (g0 + ng >= cgraph->n_nodes) {
        return 0;
    }
    if (allocated) {
        const bool ok = ng == 3 ?
            ggml_cuda_can_fuse(cgraph, g0, { GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST }, { GGML_UNARY_OP_SIGMOID }) :
            ggml_cuda_can_fuse(cgraph, g0, { GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST }, { GGML_UNARY_OP_SIGMOID });
        if (!ok) {
            return 0;
        }
    } else if (cgraph->nodes[g0 + ng - 2]->op != GGML_OP_UNARY || ggml_get_unary_op(cgraph->nodes[g0 + ng - 2]) != GGML_UNARY_OP_SIGMOID ||
               cgraph->nodes[g0 + ng - 1]->op != GGML_OP_SCALE || cgraph->nodes[g0 + ng]->op != GGML_OP_DSV4_HC_POST) {
        return 0;
    }

    const ggml_tensor * post = cgraph->nodes[g0 + ng];
    const ggml_tensor * a    = add->src[0];
    const ggml_tensor * b    = add->src[1];
    if (post->src[0] != add || post->src[3] || add->type != GGML_TYPE_F32 || a->type != GGML_TYPE_F32 || b->type != GGML_TYPE_F32 ||
        !ggml_are_same_shape(a, add) || !ggml_are_same_shape(b, add) || !ggml_are_same_stride(a, b) || a->nb[0] != sizeof(float)) {
        return 0;
    }
    return ng;
}

static int ggml_cuda_try_fuse_add_hc_post(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    int       g0 = 0;
    const int ng = ggml_cuda_match_add_hc_post(cgraph, i, true, g0);
    if (ng == 0) {
        return 0;
    }
    const ggml_tensor * add  = cgraph->nodes[i];
    ggml_tensor *       post = cgraph->nodes[g0 + ng];

    int     idxs[5] = { i };
    ggml_op ops[5]  = { GGML_OP_ADD };
    for (int k = 0; k <= ng; ++k) {
        idxs[k + 1] = g0 + k;
        ops[k + 1]  = cgraph->nodes[g0 + k]->op;
    }
    const int n         = ng + 2;
    const int outputs[] = { g0 + ng };
    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, n, ops, outputs, 1) ||
        !ggml_cuda_check_fusion_memory_ranges(cgraph, i, g0 + ng + 1 - i, outputs, 1)) {
        return 0;
    }

    ggml_cuda_op_dsv4_hc_post(*cuda_ctx, post, ng == 3 ? cgraph->nodes[g0] : nullptr, cgraph->nodes[g0 + ng - 1], add);
    return g0 + ng - i;
}

static bool ggml_cuda_match_gdn_prep(const ggml_cgraph * cgraph, int j, ggml_cuda_gdn_prep & m,
                                     std::vector<const ggml_tensor *> & prep, std::vector<const ggml_tensor *> & post,
                                     bool with_concat) {
    ggml_tensor * gdn = cgraph->nodes[j];
    if (gdn->op != GGML_OP_GATED_DELTA_NET || gdn->type != GGML_TYPE_F32 || gdn->src[3]->ne[0] != 1) {
        return false;
    }
    const ggml_tensor * sq = gdn->src[0];
    const ggml_tensor * sk = gdn->src[1];
    const ggml_tensor * vv = gdn->src[2];
    const ggml_tensor * g  = gdn->src[3];
    const ggml_tensor * b  = gdn->src[4];
    if (sq->op != GGML_OP_SCALE || sk->op != GGML_OP_SCALE || ggml_get_op_params_f32(sq, 1) != 0.0f ||
        ggml_get_op_params_f32(sk, 1) != 0.0f) {
        return false;
    }
    const ggml_tensor * rq = sq->src[0];
    const ggml_tensor * rk = sk->src[0];
    if (rq->op != GGML_OP_RMS_NORM || rk->op != GGML_OP_RMS_NORM) {
        return false;
    }
    const ggml_tensor * vq   = rq->src[0];
    const ggml_tensor * vk   = rk->src[0];
    const ggml_tensor * silu = vq->src[0];
    if (vq->op != GGML_OP_VIEW || vk->op != GGML_OP_VIEW || vv->op != GGML_OP_VIEW || vk->src[0] != silu || vv->src[0] != silu ||
        silu->op != GGML_OP_UNARY || ggml_get_unary_op(silu) != GGML_UNARY_OP_SILU) {
        return false;
    }
    const ggml_tensor * conv = silu->src[0];
    if (conv->op != GGML_OP_SSM_CONV || conv->src[0]->op != GGML_OP_CONT || conv->src[0]->src[0]->op != GGML_OP_TRANSPOSE) {
        return false;
    }
    const ggml_tensor * cont = conv->src[0];

    const int64_t S   = vv->ne[0];
    const int64_t H_k = vk->ne[1];
    const size_t  hs  = S*sizeof(float);
    if (silu->type != GGML_TYPE_F32 || !ggml_is_contiguous(silu) || silu->ne[1] != vv->ne[2] || silu->ne[2] != vv->ne[3] ||
        vq->view_offs != 0 || vk->view_offs != H_k*hs || vv->view_offs != 2*H_k*hs ||
        vq->nb[1] != hs || vk->nb[1] != hs || vv->nb[1] != hs || vq->nb[2] != silu->nb[1] || vk->nb[2] != silu->nb[1] ||
        vv->nb[2] != silu->nb[1] || !ggml_are_same_shape(vq, vk)) {
        return false;
    }

    if (g->op != GGML_OP_RESHAPE || g->src[0]->op != GGML_OP_MUL || b->op != GGML_OP_UNARY ||
        ggml_get_unary_op(b) != GGML_UNARY_OP_SIGMOID) {
        return false;
    }
    const ggml_tensor * mul_a = g->src[0];
    const ggml_tensor * sp    = mul_a->src[0];
    if (sp->op != GGML_OP_UNARY || ggml_get_unary_op(sp) != GGML_UNARY_OP_SOFTPLUS || sp->src[0]->op != GGML_OP_ADD) {
        return false;
    }
    const ggml_tensor * add   = sp->src[0];
    const ggml_tensor * alpha = add->src[0];
    const ggml_tensor * beta  = b->src[0];
    if (alpha->op != GGML_OP_VIEW || beta->op != GGML_OP_VIEW || alpha->view_src != beta->view_src ||
        add->src[1]->op != GGML_OP_NONE || mul_a->src[1]->op != GGML_OP_NONE ||
        alpha->ne[0] != vv->ne[1] || alpha->ne[1] != vv->ne[2] || beta->ne[0] != 1 || beta->ne[1] != vv->ne[1] ||
        beta->ne[2] != vv->ne[2] || !ggml_are_same_shape(sp, mul_a) || !ggml_are_same_shape(alpha, add)) {
        return false;
    }

    const ggml_tensor * attn = nullptr;
    const ggml_tensor * rms_o = nullptr;
    const ggml_tensor * mul_w = nullptr;
    ggml_tensor *       mul_z = nullptr;
    for (int k = j + 1; k < cgraph->n_nodes && k <= j + 48 && mul_z == nullptr; ++k) {
        ggml_tensor * n = cgraph->nodes[k];
        if (n->op == GGML_OP_RMS_NORM && n->src[0]->op == GGML_OP_VIEW && n->src[0]->view_src == gdn && rms_o == nullptr) {
            attn  = n->src[0];
            rms_o = n;
        } else if (rms_o && n->op == GGML_OP_MUL && n->src[0] == rms_o && mul_w == nullptr) {
            mul_w = n;
        } else if (mul_w && n->op == GGML_OP_MUL && n->src[0] == mul_w) {
            mul_z = n;
        }
    }
    if (mul_z == nullptr) {
        return false;
    }
    const ggml_tensor * sig_z = mul_z->src[1];
    if (attn->view_offs != 0 || !ggml_are_same_shape(attn, vv) || attn->nb[1] != hs || attn->nb[2] != hs*vv->ne[1] ||
        sig_z->op != GGML_OP_UNARY || ggml_get_unary_op(sig_z) != GGML_UNARY_OP_SIGMOID || sig_z->src[0]->op != GGML_OP_VIEW ||
        !ggml_are_same_shape(sig_z, vv) || !ggml_are_same_shape(mul_z, vv) || !ggml_are_same_shape(mul_w, vv) ||
        mul_w->src[1]->ne[0] != S || mul_w->src[1]->op != GGML_OP_NONE) {
        return false;
    }

    m.gdn     = gdn;
    m.cols    = cont->src[0]->src[0];
    m.conv_w  = conv->src[1];
    m.rms_q   = rq;
    m.scale_q = sq;
    m.rms_k   = rk;
    m.scale_k = sk;
    m.beta    = beta;
    m.alpha   = alpha;
    m.dt      = add->src[1];
    m.a       = mul_a->src[1];
    m.rms_o   = rms_o;
    m.norm_w  = mul_w->src[1];
    m.z       = sig_z->src[0];
    m.out     = mul_z;

    prep = { cont, conv, silu, vq, rq, sq, vk, rk, sk, vv, alpha, add, sp, mul_a, g, beta, b };
    post = { attn, rms_o, mul_w, sig_z, mul_z };

    if (!with_concat) {
        return true;
    }
    const ggml_tensor * cols = m.cols;
    if (cols->op != GGML_OP_CONCAT || ggml_get_op_params_i32(cols, 0) != 1 || cols->type != GGML_TYPE_F32) {
        return false;
    }
    const ggml_tensor * tail_v = nullptr;
    const ggml_tensor * tail   = nullptr;
    for (int k = j - 1; k >= 0 && k >= j - 256 && tail == nullptr; --k) {
        const ggml_tensor * n = cgraph->nodes[k];
        if (n->op == GGML_OP_CPY && n->src[0]->op == GGML_OP_VIEW && n->src[0]->view_src == cols) {
            tail_v = n->src[0];
            tail   = n;
        }
    }
    if (tail == nullptr || !ggml_are_same_shape(tail_v, tail->src[1]) || tail_v->nb[1] != cols->nb[1] ||
        tail_v->nb[2] != cols->nb[2] || tail_v->ne[0] != cols->ne[0] || tail_v->ne[2] != cols->ne[2] ||
        tail_v->view_offs != (cols->ne[1] - tail_v->ne[1])*cols->nb[1] || tail->src[1]->type != GGML_TYPE_F32 ||
        (tail->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return false;
    }
    m.win  = cols->src[0];
    m.x    = cols->src[1];
    m.tail = tail;
    prep.insert(prep.begin(), { cols, tail_v, tail, cont->src[0] });
    return true;
}

static bool ggml_cuda_gdn_prep_enabled(int device) {
    static const bool disabled = getenv("GGML_CUDA_DISABLE_GDN_FUSION") != nullptr && atoi(getenv("GGML_CUDA_DISABLE_GDN_FUSION")) != 0;
    const int cc = ggml_cuda_info().devices[device].cc;
    return !disabled && GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) >= GGML_CUDA_CC_HOPPER;
}

static int ggml_cuda_gdn_prep_first_impl(const ggml_cgraph * cgraph, int j, ggml_cuda_gdn_prep & m, std::vector<const ggml_tensor *> & post,
                                         bool with_concat) {
    std::vector<const ggml_tensor *> prep;
    if (!ggml_cuda_match_gdn_prep(cgraph, j, m, prep, post, with_concat)) {
        return -1;
    }
    const auto in_prep = [&](const ggml_tensor * t) { return std::find(prep.begin(), prep.end(), t) != prep.end(); };
    int found = 0;
    int k     = j - 1;
    for (; k >= 0 && found < (int) prep.size(); --k) {
        const ggml_tensor * n = cgraph->nodes[k];
        if (in_prep(n)) {
            found++;
            continue;
        }
        if (!ggml_cuda_is_view_or_noop(n)) {
            return -1;
        }
        for (const ggml_tensor * t = n; t != nullptr; t = t->view_src) {
            if (in_prep(t)) {
                return -1;
            }
        }
    }
    return found == (int) prep.size() && cgraph->nodes[k + 1] == prep[0] ? k + 1 : -1;
}

static int ggml_cuda_gdn_prep_first_impl(const ggml_cgraph * cgraph, int j, ggml_cuda_gdn_prep & m, std::vector<const ggml_tensor *> & post) {
    const int first = ggml_cuda_gdn_prep_first_impl(cgraph, j, m, post, true);
    if (first >= 0) {
        return first;
    }
    m    = {};
    post = {};
    return ggml_cuda_gdn_prep_first_impl(cgraph, j, m, post, false);
}

int ggml_cuda_gdn_prep_first(int device, const ggml_cgraph * cgraph, int j) {
    if (!ggml_cuda_gdn_prep_enabled(device)) {
        return -1;
    }
    ggml_cuda_gdn_prep m;
    std::vector<const ggml_tensor *> post;
    return ggml_cuda_gdn_prep_first_impl(cgraph, j, m, post);
}

static void ggml_cuda_gdn_prep_group(int device, ggml_cgraph * cgraph, ggml_backend_graph_optimize_params * params) {
    if (!ggml_cuda_gdn_prep_enabled(device)) {
        return;
    }
    const auto base = [](const ggml_tensor * t) { return t->view_src ? t->view_src : t; };
    for (int j = 0; j < cgraph->n_nodes; ++j) {
        ggml_cuda_gdn_prep m;
        std::vector<const ggml_tensor *> prep;
        std::vector<const ggml_tensor *> post;
        const auto in_prep = [&](const ggml_tensor * t) { return std::find(prep.begin(), prep.end(), t) != prep.end(); };

        int  first = j;
        bool ok    = false;
        for (const bool with_concat : { true, false }) {
            m    = {};
            prep = {};
            post = {};
            if (!ggml_cuda_match_gdn_prep(cgraph, j, m, prep, post, with_concat)) {
                continue;
            }
            first     = j;
            int found = 0;
            int tail  = -1;
            for (int k = std::max(0, j - 256); k < j; ++k) {
                if (in_prep(cgraph->nodes[k])) {
                    first = std::min(first, k);
                    found++;
                }
                if (cgraph->nodes[k] == m.tail) {
                    tail = k;
                }
            }
            if (found != (int) prep.size()) {
                continue;
            }
            const ggml_tensor * hist = m.tail ? base(m.tail->src[1]) : nullptr;
            ok = true;
            for (int k = first; k < j && ok; ++k) {
                const ggml_tensor * n = cgraph->nodes[k];
                if (in_prep(n)) {
                    continue;
                }
                ok = !(hist && k > tail && base(n) == hist);
                for (int s = 0; s < GGML_MAX_SRC && ok; ++s) {
                    for (const ggml_tensor * t = n->src[s]; t != nullptr && ok; t = t->view_src) {
                        ok = !in_prep(t) && !(hist && k > tail && t == hist);
                    }
                }
            }
            if (ok) {
                break;
            }
        }
        if (!ok) {
            continue;
        }
        std::stable_partition(cgraph->nodes + first, cgraph->nodes + j, [&](const ggml_tensor * t) { return !in_prep(t); });

        const ggml_tensor * inputs[] = {
            m.cols, m.win, m.x, m.beta, m.alpha, m.z, m.gdn->src[5], m.gdn->src[6], m.gdn->src[7], m.gdn->src[8], m.gdn->src[9],
        };
        for (const ggml_tensor * t : inputs) {
            if (t != nullptr) {
                params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(base(t)), m.out);
            }
        }
    }
}

static int ggml_cuda_try_fuse_gdn_prep(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    if ((cgraph->nodes[i]->op != GGML_OP_CONT && cgraph->nodes[i]->op != GGML_OP_CONCAT) ||
        !ggml_cuda_gdn_prep_enabled(cuda_ctx->device)) {
        return 0;
    }
    int j = i + 1;
    while (j < cgraph->n_nodes && j <= i + 48 && cgraph->nodes[j]->op != GGML_OP_GATED_DELTA_NET) {
        ++j;
    }
    if (j >= cgraph->n_nodes || cgraph->nodes[j]->op != GGML_OP_GATED_DELTA_NET) {
        return 0;
    }

    ggml_cuda_gdn_prep m;
    std::vector<const ggml_tensor *> post;
    const bool with_concat = cgraph->nodes[i]->op == GGML_OP_CONCAT;
    if (ggml_cuda_gdn_prep_first_impl(cgraph, j, m, post, with_concat) != i || !ggml_cuda_gdn_prep_supported(cuda_ctx->device, m)) {
        return 0;
    }

    ggml_cuda_gated_delta_net_fused_cache cache;
    const int n_cache = ggml_cuda_try_gdn_cache_fusion(cgraph, j, cache);
    if (n_cache <= 0 || (m.gdn->src[6] != nullptr && cache.in_dst[0] == nullptr)) {
        return 0;
    }

    int e = j + n_cache + 1;
    while (e < cgraph->n_nodes && cgraph->nodes[e] != m.out) {
        const ggml_tensor * n = cgraph->nodes[e];
        if (!ggml_cuda_is_view_or_noop(n) && std::find(post.begin(), post.end(), n) == post.end()) {
            return 0;
        }
        ++e;
    }
    if (e >= cgraph->n_nodes) {
        return 0;
    }

    const auto in_span = [&](const ggml_tensor * t) {
        while (t->view_src != nullptr) {
            t = t->view_src;
        }
        for (int k = i; k < e; ++k) {
            if (cgraph->nodes[k] == t) {
                return true;
            }
        }
        return false;
    };
    for (int k = i; k < e; ++k) {
        const ggml_tensor * n = cgraph->nodes[k];
        if (!in_span(n)) {
            continue;
        }
        if (n->flags & GGML_TENSOR_FLAG_OUTPUT) {
            return 0;
        }
        int uses = 0;
        for (int u = k + 1; u <= e; ++u) {
            for (int s = 0; s < GGML_MAX_SRC; ++s) {
                uses += cgraph->nodes[u]->src[s] == n;
            }
        }
        if (uses != ggml_node_get_use_count(cgraph, k)) {
            return 0;
        }
    }

    const auto disjoint = [](const ggml_tensor * a, const ggml_tensor * b) {
        const char * a0 = (const char *) a->data;
        const char * b0 = (const char *) b->data;
        return a0 + ggml_nbytes(a) <= b0 || b0 + ggml_nbytes(b) <= a0;
    };
    const ggml_tensor * inputs[] = {
        m.cols, m.win, m.x, m.beta, m.alpha, m.z, m.gdn->src[5], m.gdn->src[6], m.gdn->src[7], m.gdn->src[8],
    };
    for (const ggml_tensor * t : inputs) {
        if (t != nullptr && (!disjoint(m.out, t) || (m.tail && !disjoint(m.tail->src[1], t)))) {
            return 0;
        }
    }
    if (m.tail && !disjoint(m.tail->src[1], m.out)) {
        return 0;
    }

    const ggml_tensor * s_in = m.gdn->src[5];
    const auto base_of = [](const ggml_tensor * t) {
        while (t->view_src != nullptr) {
            t = t->view_src;
        }
        return t;
    };
    const ggml_tensor * s_in_base = base_of(s_in);
    bool preload_state = true;
    for (int k = 0; k < i && preload_state; ++k) {
        const ggml_tensor * n = cgraph->nodes[k];
        if (ggml_is_empty(n) || ggml_cuda_is_view_or_noop(n)) {
            continue;
        }
        if (base_of(n) == s_in_base || !disjoint(n, s_in)) {
            preload_state = false;
        }
    }
    m.preload_state = preload_state;

    const ggml_tensor * v = m.gdn->src[2];
    if (v->ne[2] <= MMQ_FEW_NCOLS && v->ne[3] == 1 && (v->ne[0]*v->ne[1]) % QK_K == 0) {
        int q8_layout = -1;
        m.q8 = ggml_cuda_q8_1_prefill(*cuda_ctx, cgraph, e + 1, m.out,
            ggml_cuda_q8_1_layout_bit(GGML_CUDA_Q8_1_MMQ_FEW_D4) | ggml_cuda_q8_1_layout_bit(GGML_CUDA_Q8_1_MMQ_FEW_DS4), &q8_layout,
            v->ne[0]*v->ne[1]);
        m.q8_ds = q8_layout == GGML_CUDA_Q8_1_MMQ_FEW_DS4 ? MMQ_Q8_1_DS_LAYOUT_DS4 : MMQ_Q8_1_DS_LAYOUT_D4;
    }

    ggml_cuda_op_gated_delta_net_prep(*cuda_ctx, m, cache);
    return e - i;
}

static int ggml_cuda_try_fuse_sigmoid_dot_mul(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    static constexpr ggml_op ops[] = { GGML_OP_MUL_MAT, GGML_OP_UNARY, GGML_OP_MUL };
    if (i + 3 > cgraph->n_nodes || cgraph->nodes[i]->op != GGML_OP_MUL_MAT || cgraph->nodes[i + 1]->op != GGML_OP_UNARY ||
        cgraph->nodes[i + 2]->op != GGML_OP_MUL) {
        return 0;
    }
    const ggml_tensor * mm  = cgraph->nodes[i];
    const ggml_tensor * sig = cgraph->nodes[i + 1];
    ggml_tensor *       mul = cgraph->nodes[i + 2];
    const ggml_tensor * w   = mm->src[0];
    const ggml_tensor * x   = mm->src[1];
    const ggml_tensor * y   = mul->src[0];

    if (mm->src[2] || mm->src[3] || w->ne[1] != 1 || mm->type != GGML_TYPE_F32 || mm->ne[0] != 1 ||
        ggml_get_unary_op(sig) != GGML_UNARY_OP_SIGMOID || sig->src[0] != mm ||
        mul->src[1] != sig || y == sig || !ggml_cuda_sigmoid_dot_mul_supported(w, x, y, mul)) {
        return 0;
    }

    const int outputs[] = { i + 2 };
    if (!ggml_can_fuse_subgraph(cgraph, i, 3, ops, outputs, 1) || !ggml_cuda_elem_overlap_ok(mul, y) ||
        !ggml_cuda_elem_overlap_ok(mul, x) || mul->data == x->data || !ggml_cuda_elem_overlap_ok(mul, w)) {
        return 0;
    }

    ggml_cuda_op_sigmoid_dot_mul(*cuda_ctx, w, x, y, mul);
    return 2;
}

struct ggml_cuda_fwht_sigmoid_mul_match {
    const ggml_tensor * src  = nullptr;
    const ggml_tensor * gate = nullptr;
    ggml_tensor *       dst  = nullptr;
};

static int ggml_cuda_match_fwht_sigmoid_mul(const ggml_cgraph * cgraph, const int i, ggml_cuda_fwht_sigmoid_mul_match & m) {
    const ggml_tensor * fwht = cgraph->nodes[i];
    if (!ggml_cuda_op_mul_mat_use_fwht(fwht) || fwht->src[1]->type != GGML_TYPE_F32 || fwht->src[1]->ne[0] != 64) {
        return 0;
    }
    if (i + 2 >= cgraph->n_nodes) {
        return 0;
    }
    const bool has_reshape = cgraph->nodes[i + 1]->op == GGML_OP_RESHAPE;
    const int  n           = has_reshape ? 4 : 3;
    if (i + n > cgraph->n_nodes) {
        return 0;
    }

    const ggml_tensor * fwht_view = has_reshape ? cgraph->nodes[i + 1] : fwht;
    const ggml_tensor * sig       = cgraph->nodes[i + n - 2];
    ggml_tensor *       mul       = cgraph->nodes[i + n - 1];

    if ((has_reshape && (fwht_view->src[0] != fwht || !ggml_is_contiguous(fwht_view))) ||
            sig->op != GGML_OP_UNARY || ggml_get_unary_op(sig) != GGML_UNARY_OP_SIGMOID || mul->op != GGML_OP_MUL) {
        return 0;
    }
    if (!((mul->src[0] == fwht_view && mul->src[1] == sig) || (mul->src[0] == sig && mul->src[1] == fwht_view))) {
        return 0;
    }

    const ggml_tensor * gate = sig->src[0];
    if (gate == nullptr || gate->type != GGML_TYPE_F32 || sig->type != GGML_TYPE_F32 || mul->type != GGML_TYPE_F32 ||
            !ggml_is_contiguous_1(gate) || gate->nb[0] != sizeof(float) || !ggml_is_contiguous(mul) ||
            !ggml_are_same_shape(gate, mul) || !ggml_are_same_shape(fwht_view, mul) ||
            mul->ne[0] <= 0 || mul->ne[0] % 64 != 0 || ggml_nelements(mul) != ggml_nelements(fwht)) {
        return 0;
    }

    const ggml_op ops_r[4] = { GGML_OP_MUL_MAT, GGML_OP_RESHAPE, GGML_OP_UNARY, GGML_OP_MUL };
    const ggml_op ops_d[3] = { GGML_OP_MUL_MAT, GGML_OP_UNARY, GGML_OP_MUL };
    const int     out      = i + n - 1;
    if (!ggml_can_fuse_subgraph(cgraph, i, n, has_reshape ? ops_r : ops_d, &out, 1)) {
        return 0;
    }

    m.src  = fwht->src[1];
    m.gate = gate;
    m.dst  = mul;
    return n;
}

static int ggml_cuda_try_fuse_fwht_sigmoid_mul(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, const int i) {
    ggml_cuda_fwht_sigmoid_mul_match m;
    const int n = ggml_cuda_match_fwht_sigmoid_mul(cgraph, i, m);
    if (n == 0) {
        return 0;
    }
    const int out = i + n - 1;
    if (!ggml_cuda_check_fusion_memory_ranges(cgraph, i, n, &out, 1)) {
        return 0;
    }

    void *   q8        = nullptr;
    int      q8_layout = -1;
    unsigned layouts   = 0;
    if (ggml_cuda_info().devices[cuda_ctx->device].warp_size == 32) {
#if !defined(GGML_USE_HIP)
        if (m.dst->ne[0] % QK_K == 0) {
            layouts |= ggml_cuda_q8_1_layout_bit(GGML_CUDA_Q8_1_MMQ_FEW_D4) |
                       ggml_cuda_q8_1_layout_bit(GGML_CUDA_Q8_1_MMQ_FEW_DS4);
        }
#endif // !defined(GGML_USE_HIP)
        if (m.dst->ne[0] % MATRIX_ROW_PADDING == 0) {
            layouts |= ggml_cuda_q8_1_layout_bit(GGML_CUDA_Q8_1_MMVQ);
        }
    }
    if (layouts != 0) {
        q8 = ggml_cuda_q8_1_prefill(*cuda_ctx, cgraph, i + n, m.dst, layouts, &q8_layout);
    }

    ggml_cuda_op_fwht64_sigmoid_mul(*cuda_ctx, m.src, m.gate, m.dst, q8, q8_layout);
    return n - 1;
}

static int ggml_cuda_try_fuse_argmax_rows(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    ggml_tensor * node = cgraph->nodes[i];
    if (!ggml_cuda_argmax_rows_supported(node)) {
        return 0;
    }

    ggml_tensor * dsts[GGML_CUDA_ARGMAX_ROWS_MAX];
    int n    = 0;
    int last = i;
    for (int j = i; j < cgraph->n_nodes && n < GGML_CUDA_ARGMAX_ROWS_MAX; ++j) {
        ggml_tensor * t = cgraph->nodes[j];
        if (ggml_cuda_argmax_rows_supported(t) && t->src[0]->ne[0] == node->src[0]->ne[0]) {
            dsts[n++] = t;
            last      = j;
        } else if (!ggml_cuda_is_view_or_noop(t)) {
            break;
        }
    }
    if (n < 2) {
        return 0;
    }

    ggml_cuda_argmax_rows(*cuda_ctx, dsts, n);
    return last - i;
}

static bool ggml_cuda_top_k_rows_can_hoist(const ggml_cgraph * cgraph, int i, int j) {
    const ggml_tensor * t = cgraph->nodes[j];
    for (int x = i + 1; x < j; ++x) {
        const ggml_tensor * m = cgraph->nodes[x];
        if (ggml_cuda_is_view_or_noop(m) || (m->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            continue;
        }
        if (ggml_cuda_tensors_overlap(m, t->src[0]) || ggml_cuda_tensors_overlap(m, t)) {
            return false;
        }
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            if (m->src[s] && ggml_cuda_tensors_overlap(m->src[s], t)) {
                return false;
            }
        }
    }
    return true;
}

static bool ggml_cuda_in_concurrent_region(ggml_backend_cuda_context * cuda_ctx, const ggml_tensor * node) {
    for (const auto & [fork, event] : cuda_ctx->stream_context().events()) {
        if (fork == node || event.join_node == node || event.stream_mapping.count(node)) {
            return true;
        }
    }
    return false;
}

static int ggml_cuda_try_fuse_top_k_rows(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    static const bool disabled = [] { const char * env = getenv("GGML_CUDA_DISABLE_TOP_K_ROWS"); return env != nullptr && atoi(env) != 0; }();
    ggml_tensor * node = cgraph->nodes[i];
    if (disabled || !ggml_cuda_top_k_rows_supported(node) || ggml_cuda_in_concurrent_region(cuda_ctx, node)) {
        return 0;
    }

    ggml_tensor * dsts[GGML_CUDA_TOP_K_ROWS_MAX];
    int n = 0;
    dsts[n++] = node;
    const int j_end = std::min(cgraph->n_nodes, i + 64);
    for (int j = i + 1; j < j_end && n < GGML_CUDA_TOP_K_ROWS_MAX; ++j) {
        ggml_tensor * t = cgraph->nodes[j];
        if (ggml_cuda_in_concurrent_region(cuda_ctx, t)) {
            break;
        }
        if (ggml_cuda_top_k_rows_supported(t) && (t->flags & GGML_TENSOR_FLAG_COMPUTE) &&
                t->src[0]->ne[0] == node->src[0]->ne[0] && t->ne[0] == node->ne[0] &&
                !cuda_ctx->is_hoisted(t) && ggml_cuda_top_k_rows_can_hoist(cgraph, i, j)) {
            dsts[n++] = t;
        }
    }
    if (n < 2) {
        return 0;
    }

    ggml_cuda_top_k_rows(*cuda_ctx, dsts, n);
    for (int r = 0; r < n; ++r) {
        cuda_ctx->hoisted_nodes.push_back(dsts[r]);
        cuda_ctx->src1_cache_invalidate_if_written(dsts[r]);
    }
    return 0;
}

static int ggml_cuda_try_fuse_set_rows_multi(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    static const bool disabled = [] { const char * env = getenv("GGML_CUDA_DISABLE_SET_ROWS_MULTI"); return env != nullptr && atoi(env) != 0; }();
    ggml_tensor * node = cgraph->nodes[i];
    if (disabled || node->op != GGML_OP_SET_ROWS || ggml_cuda_in_concurrent_region(cuda_ctx, node)) {
        return 0;
    }

    ggml_tensor * dsts[GGML_CUDA_SET_ROWS_MULTI_MAX];
    int n    = 0;
    int last = i;
    dsts[n++] = node;
    for (int j = i + 1; j < cgraph->n_nodes && n < GGML_CUDA_SET_ROWS_MULTI_MAX; ++j) {
        ggml_tensor * t = cgraph->nodes[j];
        if (ggml_cuda_is_view_or_noop(t)) {
            continue;
        }
        if (t->op != GGML_OP_SET_ROWS || (t->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 || cuda_ctx->is_hoisted(t) ||
                ggml_cuda_in_concurrent_region(cuda_ctx, t)) {
            break;
        }
        bool ok = !ggml_cuda_tensors_overlap(t, t->src[1]);
        for (int r = 0; r < n && ok; ++r) {
            ok = ggml_cuda_set_rows_multi_compatible(dsts[r], t) && !ggml_cuda_tensors_overlap(dsts[r], t->src[0]) &&
                !ggml_cuda_tensors_overlap(t, dsts[r]->src[0]) && !ggml_cuda_tensors_overlap(dsts[r], dsts[r]->src[1]);
        }
        if (!ok) {
            break;
        }
        dsts[n++] = t;
        last      = j;
    }
    if (n < 2) {
        return 0;
    }

    ggml_cuda_set_rows_multi(*cuda_ctx, dsts, n);
    return last - i;
}

// the routed output only feeds the join ADD, and adding the other branch in the reduction gives the same sum
static bool ggml_cuda_defer_moe_weighted_reduction(ggml_backend_cuda_context * cuda_ctx, const ggml_tensor * first,
        const ggml_cuda_moe_weighted_reduction_match & match) {
    static const bool disabled = [] { const char * env = getenv("GGML_CUDA_DISABLE_MOE_REDUCTION_JOIN_FUSION"); return env != nullptr && atoi(env) != 0; }();
    if (disabled || cuda_ctx->deferred_reduction.dst != nullptr || match.dst->type != GGML_TYPE_F32 || (match.dst->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return false;
    }
    for (const auto & [fork, event] : cuda_ctx->stream_context().events()) {
        if (event.stream_mapping.find(first) == event.stream_mapping.end()) {
            continue;
        }
        const ggml_tensor * join = event.join_node;
        if (join == nullptr || join->op != GGML_OP_ADD || join->type != GGML_TYPE_F32 || !ggml_is_contiguous(join) ||
                !ggml_are_same_shape(join, match.dst)) {
            return false;
        }
        const ggml_tensor * other = join->src[0] == match.dst ? join->src[1] : join->src[1] == match.dst ? join->src[0] : nullptr;
        if (other == nullptr || other == match.dst || other->type != GGML_TYPE_F32 || !ggml_is_contiguous(other) ||
                !ggml_are_same_shape(other, match.dst)) {
            return false;
        }
        for (const auto & [node, stream] : event.stream_mapping) {
            if (node->view_src == match.dst) {
                return false;
            }
            for (int k = 0; k < GGML_MAX_SRC; ++k) {
                if (node->src[k] == match.dst) {
                    return false;
                }
            }
        }
        cuda_ctx->deferred_reduction = { match.experts, match.expert_scale, match.weights, match.dst, join };
        return true;
    }
    return false;
}

static int ggml_cuda_launch_deferred_reduction(ggml_backend_cuda_context * cuda_ctx, const ggml_cgraph * cgraph, int i) {
    const ggml_cuda_deferred_reduction d = cuda_ctx->deferred_reduction;
    cuda_ctx->deferred_reduction = {};
    ggml_tensor * join = cgraph->nodes[i];

    bool only_join = true;
    for (int j = 0; j < cgraph->n_nodes && only_join; ++j) {
        const ggml_tensor * n = cgraph->nodes[j];
        if (n == join) {
            continue;
        }
        only_join = n->view_src != d.dst;
        for (int k = 0; k < GGML_MAX_SRC && only_join; ++k) {
            only_join = n->src[k] != d.dst;
        }
    }

    if (only_join) {
        const ggml_tensor * other = join->src[0] == d.dst ? join->src[1] : join->src[0];
        int g0 = 0;
        const int ng = ggml_cuda_match_add_hc_post(cgraph, i, true, g0);
        if (ng > 0) {
            ggml_tensor * post = cgraph->nodes[g0 + ng];
            int     idxs[5] = { i };
            ggml_op ops[5]  = { GGML_OP_ADD };
            for (int k = 0; k <= ng; ++k) {
                idxs[k + 1] = g0 + k;
                ops[k + 1]  = cgraph->nodes[g0 + k]->op;
            }
            const int n         = ng + 2;
            const int outputs[] = { g0 + ng };
            auto overlaps = [](const ggml_tensor * a, const ggml_tensor * b) {
                if (!a || !b) {
                    return false;
                }
                const int64_t a0 = (int64_t) a->data;
                const int64_t a1 = a0 + (int64_t) ggml_backend_buft_get_alloc_size(a->buffer->buft, a);
                const int64_t b0 = (int64_t) b->data;
                const int64_t b1 = b0 + (int64_t) ggml_backend_buft_get_alloc_size(b->buffer->buft, b);
                return (b0 <= a0 && a0 < b1) || (a0 <= b0 && b0 < a1);
            };
            if (ggml_cuda_dsv4_hc_post_moe_supported(d.experts, d.expert_scale, d.weights, other, post) &&
                    ggml_can_fuse_subgraph_ext(cgraph, idxs, n, ops, outputs, 1) &&
                    ggml_cuda_check_fusion_memory_ranges(cgraph, i, g0 + ng + 1 - i, outputs, 1, d.dst) &&
                    !overlaps(post, d.experts) && !overlaps(post, d.weights) && !overlaps(post, d.expert_scale)) {
                const ggml_tensor * gate_in  = ng == 3 ? cgraph->nodes[g0] : nullptr;
                const ggml_tensor * gate_out = cgraph->nodes[g0 + ng - 1];
                const ggml_tensor * post_raw = gate_in != nullptr ? gate_in->src[0] : gate_out->src[0]->src[0];
                const ggml_tensor * residual = post->src[1];
                bool preload_res_post = true;
                for (const auto & [fork, event] : cuda_ctx->stream_context().events()) {
                    if (event.join_node != join) {
                        continue;
                    }
                    const auto & sm = event.stream_mapping;
                    auto in_fork = [&](const ggml_tensor * t) {
                        return sm.count(t) != 0 ||
                            (t->view_src != nullptr && sm.count(t->view_src) != 0);
                    };
                    if (in_fork(residual) || in_fork(post_raw)) {
                        preload_res_post = false;
                    }
                }
                ggml_cuda_op_dsv4_hc_post_moe(*cuda_ctx, d.experts, d.expert_scale, d.weights, other, post,
                        gate_in, gate_out, preload_res_post);
                return g0 + ng - i;
            }
        }
        ggml_cuda_op_moe_weighted_reduction(*cuda_ctx, d.experts, d.expert_scale, d.weights, join, other);
        cuda_ctx->hoisted_nodes.push_back(join);
        cuda_ctx->src1_cache_invalidate_if_written(join);
        ggml_cuda_moe_router_invalidate(*cuda_ctx, join);
    } else {
        ggml_cuda_op_moe_weighted_reduction(*cuda_ctx, d.experts, d.expert_scale, d.weights, d.dst);
    }
    return 0;
}

static int ggml_cuda_try_fuse_dflash2_conv(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    if (i + 3 >= cgraph->n_nodes) {
        return 0;
    }
    ggml_tensor * conv = cgraph->nodes[i];
    ggml_tensor * add  = cgraph->nodes[i + 1];
    ggml_tensor * rms  = cgraph->nodes[i + 2];
    ggml_tensor * mul  = cgraph->nodes[i + 3];

    if (!ggml_cuda_internal_dflash2_conv_add_rms_norm_mul_supported(conv, add, rms, mul)) {
        return 0;
    }

    static constexpr ggml_op ops[] = { GGML_OP_CUSTOM, GGML_OP_ADD, GGML_OP_RMS_NORM, GGML_OP_MUL };
    const int out1    = i + 3;
    const int outs2[] = { i + 1, i + 3 };
    bool write_add    = false;
    if (!ggml_can_fuse_subgraph(cgraph, i, 4, ops, &out1, 1)) {
        if (!ggml_can_fuse_subgraph(cgraph, i, 4, ops, outs2, 2)) {
            return 0;
        }
        write_add = true;
    }

    const ggml_tensor * hidden  = conv->src[0];
    const ggml_tensor * dynamic = conv->src[1];
    const ggml_tensor * base    = conv->src[2];
    const ggml_tensor * res     = add->src[0] == conv ? add->src[1] : add->src[0];
    const ggml_tensor * w_norm  = mul->src[0] == rms  ? mul->src[1] : mul->src[0];

    const bool small_t = hidden->ne[1] <= 8;
    bool alias_inputs = false;
    auto out_ok = [&](const ggml_tensor * dst) {
        if (ggml_cuda_tensors_overlap(dst, base) || ggml_cuda_tensors_overlap(dst, w_norm)) {
            return false;
        }
        const bool bad_alias = ggml_cuda_tensors_overlap(dst, hidden) || ggml_cuda_tensors_overlap(dst, dynamic) ||
            (ggml_cuda_tensors_overlap(dst, res) && dst->data != res->data);
        if (bad_alias) {
            if (!small_t) {
                return false;
            }
            alias_inputs = true;
        }
        return true;
    };
    if (!out_ok(mul)) {
        return 0;
    }
    if (write_add && (!out_ok(add) || ggml_cuda_tensors_overlap(add, mul))) {
        return 0;
    }

    bool preload_prev = false;
    if (!ggml_cuda_in_concurrent_region(cuda_ctx, conv) && i > 0) {
        int prev_idx = i - 1;
        while (prev_idx >= 0 && ggml_cuda_is_view_or_noop(cgraph->nodes[prev_idx])) {
            --prev_idx;
        }
        if (prev_idx >= 0) {
            const ggml_tensor * prev = cgraph->nodes[prev_idx];
            preload_prev = prev->op == GGML_OP_MUL_MAT &&
                !ggml_cuda_tensors_overlap(prev, dynamic) &&
                !ggml_cuda_tensors_overlap(prev, res);
        }
    }

    void * q8        = nullptr;
    int    q8_layout = -1;
#if !defined(GGML_USE_HIP)
    if (mul->ne[0] % QK_K == 0 && mul->ne[2] == 1 && mul->ne[3] == 1 &&
            ggml_cuda_info().devices[cuda_ctx->device].warp_size == 32) {
        q8 = ggml_cuda_q8_1_prefill(*cuda_ctx, cgraph, i + 4, mul,
            ggml_cuda_q8_1_layout_bit(GGML_CUDA_Q8_1_MMQ_FEW_D4) |
            ggml_cuda_q8_1_layout_bit(GGML_CUDA_Q8_1_MMQ_FEW_DS4), &q8_layout);
    }
#endif // !defined(GGML_USE_HIP)

    ggml_cuda_internal_dflash2_conv_add_rms_norm_mul(*cuda_ctx, conv, add, res, rms, mul, w_norm, write_add, preload_prev, alias_inputs, q8, q8_layout);
    return 3;
}

struct ggml_cuda_ple_gate_norm_match {
    const ggml_tensor * hidden    = nullptr;
    const ggml_tensor * w_query   = nullptr;
    const ggml_tensor * key       = nullptr;
    const ggml_tensor * v3        = nullptr;
    const ggml_tensor * w_conv    = nullptr;
    ggml_tensor       * gated     = nullptr;
    ggml_tensor       * norm_dst  = nullptr;
    float               eps1      = 0.0f;
    float               scale_s   = 0.0f;
    float               clamp_min = 0.0f;
    float               clamp_max = 0.0f;
    float               eps2      = 0.0f;
};

static bool ggml_cuda_match_ple_gate_norm(const ggml_cgraph * cgraph, int i, int device, ggml_cuda_ple_gate_norm_match & m) {
    if (i + 15 >= cgraph->n_nodes || cgraph->nodes[i]->op != GGML_OP_RMS_NORM) {
        return false;
    }

    static constexpr ggml_op ops[16] = {
        GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_MUL, GGML_OP_SUM_ROWS, GGML_OP_SCALE,
        GGML_OP_UNARY, GGML_OP_UNARY, GGML_OP_CLAMP, GGML_OP_SQRT, GGML_OP_MUL,
        GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_RESHAPE, GGML_OP_RESHAPE, GGML_OP_RMS_NORM, GGML_OP_MUL,
    };
    const int outs[2] = { i + 11, i + 15 };
    if (!ggml_can_fuse_subgraph(cgraph, i, 16, ops, outs, 2)) {
        return false;
    }

    ggml_tensor * rms1    = cgraph->nodes[i + 0];
    ggml_tensor * query   = cgraph->nodes[i + 1];
    ggml_tensor * prod    = cgraph->nodes[i + 2];
    ggml_tensor * s0      = cgraph->nodes[i + 3];
    ggml_tensor * s       = cgraph->nodes[i + 4];
    ggml_tensor * sgn_s   = cgraph->nodes[i + 5];
    ggml_tensor * abs_s   = cgraph->nodes[i + 6];
    ggml_tensor * clamped = cgraph->nodes[i + 7];
    ggml_tensor * mag     = cgraph->nodes[i + 8];
    ggml_tensor * mul_ss  = cgraph->nodes[i + 9];
    ggml_tensor * gate    = cgraph->nodes[i + 10];
    ggml_tensor * gated   = cgraph->nodes[i + 11];
    ggml_tensor * r2d     = cgraph->nodes[i + 12];
    ggml_tensor * r3d     = cgraph->nodes[i + 13];
    ggml_tensor * rms2    = cgraph->nodes[i + 14];
    ggml_tensor * mul2    = cgraph->nodes[i + 15];

    if (ggml_get_unary_op(sgn_s) != GGML_UNARY_OP_SGN ||
        ggml_get_unary_op(abs_s) != GGML_UNARY_OP_ABS ||
        ggml_get_unary_op(gate)  != GGML_UNARY_OP_SIGMOID) {
        return false;
    }

    const ggml_tensor * hidden  = rms1->src[0];
    const ggml_tensor * w_query = query->src[0] == rms1 ? query->src[1] : (query->src[1] == rms1 ? query->src[0] : nullptr);
    const ggml_tensor * key     = prod->src[0]  == query ? prod->src[1] : (prod->src[1]  == query ? prod->src[0] : nullptr);
    const ggml_tensor * v3      = gated->src[0] == gate ? gated->src[1] : (gated->src[1] == gate ? gated->src[0] : nullptr);
    const ggml_tensor * w_conv  = mul2->src[0]  == rms2 ? mul2->src[1]  : (mul2->src[1]  == rms2 ? mul2->src[0]  : nullptr);
    if (!hidden || !w_query || !key || !v3 || !w_conv) {
        return false;
    }

    const bool edges_ok =
        s0->src[0]      == prod &&
        s->src[0]       == s0 &&
        sgn_s->src[0]   == s &&
        abs_s->src[0]   == s &&
        clamped->src[0] == abs_s &&
        mag->src[0]     == clamped &&
        ((mul_ss->src[0] == sgn_s && mul_ss->src[1] == mag) || (mul_ss->src[0] == mag && mul_ss->src[1] == sgn_s)) &&
        gate->src[0]    == mul_ss &&
        r2d->src[0]     == gated &&
        r3d->src[0]     == r2d &&
        rms2->src[0]    == r3d;
    if (!edges_ok) {
        return false;
    }

    float scale_s = 0.0f, bias_s = 0.0f;
    memcpy(&scale_s, (const float *) s->op_params + 0, sizeof(float));
    memcpy(&bias_s,  (const float *) s->op_params + 1, sizeof(float));
    if (bias_s != 0.0f) {
        return false;
    }

    const int64_t n_embd = hidden->ne[0];
    const int64_t hc     = hidden->ne[1];
    const int64_t T      = hidden->ne[2];
    const int     nsm    = ggml_cuda_info().devices[device].nsm;
    if (n_embd != 2048 || hc < 1 || T < 1 || hidden->ne[3] != 1 || (hc * T) / nsm >= 2) {
        return false;
    }

    const bool types_contig_ok =
        hidden->type == GGML_TYPE_F32 && w_query->type == GGML_TYPE_F32 && key->type == GGML_TYPE_F32 &&
        v3->type == GGML_TYPE_F32 && w_conv->type == GGML_TYPE_F32 && gated->type == GGML_TYPE_F32 && mul2->type == GGML_TYPE_F32 &&
        ggml_is_contiguous(hidden) && ggml_is_contiguous(w_query) && ggml_is_contiguous(key) &&
        ggml_is_contiguous(v3) && ggml_is_contiguous(w_conv) && ggml_is_contiguous(gated) && ggml_is_contiguous(mul2);
    if (!types_contig_ok) {
        return false;
    }

    const bool shapes_ok =
        w_query->ne[0] == n_embd && w_query->ne[1] == hc && w_query->ne[2] == 1 && w_query->ne[3] == 1 &&
        w_conv->ne[0]  == n_embd && w_conv->ne[1]  == hc && w_conv->ne[2]  == 1 && w_conv->ne[3]  == 1 &&
        ggml_are_same_shape(hidden, key) && ggml_are_same_shape(hidden, v3) &&
        ggml_are_same_shape(hidden, gated) && ggml_are_same_shape(hidden, r3d) &&
        ggml_are_same_shape(hidden, mul2) &&
        gate->ne[0] == 1 && gate->ne[1] == hc && gate->ne[2] == T && gate->ne[3] == 1;
    if (!shapes_ok) {
        return false;
    }

    float eps1 = 0.0f, eps2 = 0.0f, clamp_min = 0.0f, clamp_max = 0.0f;
    memcpy(&eps1,      rms1->op_params,                    sizeof(float));
    memcpy(&eps2,      rms2->op_params,                    sizeof(float));
    memcpy(&clamp_min, (const float *) clamped->op_params, sizeof(float));
    memcpy(&clamp_max, (const float *) clamped->op_params + 1, sizeof(float));

    m = { hidden, w_query, key, v3, w_conv, gated, mul2, eps1, scale_s, clamp_min, clamp_max, eps2 };
    return true;
}

static int ggml_cuda_try_fuse_ple_gate_norm(ggml_backend_cuda_context * cuda_ctx, const ggml_cgraph * cgraph, int i) {
    ggml_cuda_ple_gate_norm_match m;
    if (!ggml_cuda_match_ple_gate_norm(cgraph, i, cuda_ctx->device, m)) {
        return 0;
    }
    if (ggml_cuda_tensors_overlap(m.gated, m.norm_dst) ||
        ggml_cuda_tensors_overlap(m.gated, m.w_query) || ggml_cuda_tensors_overlap(m.gated, m.w_conv) ||
        ggml_cuda_tensors_overlap(m.norm_dst, m.w_query) || ggml_cuda_tensors_overlap(m.norm_dst, m.w_conv)) {
        return 0;
    }
    // exact aliasing is safe: each thread reads its own hidden/key/v3 elements before writing gated/norm_dst
    const ggml_tensor * same_layout_ins[] = { m.hidden, m.key, m.v3 };
    for (const ggml_tensor * in : same_layout_ins) {
        if ((m.gated->data != in->data && ggml_cuda_tensors_overlap(m.gated, in)) ||
            (m.norm_dst->data != in->data && ggml_cuda_tensors_overlap(m.norm_dst, in))) {
            return 0;
        }
    }
    ggml_cuda_op_ple_gate_norm(*cuda_ctx, m.hidden, m.w_query, m.key, m.v3, m.w_conv, m.gated, m.norm_dst,
        m.eps1, m.scale_s, m.clamp_min, m.clamp_max, m.eps2);
    return 15;
}

struct ggml_cuda_ple_conv_match {
    const ggml_tensor * state      = nullptr;
    const ggml_tensor * x_norm     = nullptr;
    const ggml_tensor * w          = nullptr;
    const ggml_tensor * gated      = nullptr;
    const ggml_tensor * hidden     = nullptr;
    ggml_tensor       * hist_dst   = nullptr;
    ggml_tensor       * dst        = nullptr;
    int                 dil        = 0;
    int                 tail_start = 0;
};

static bool ggml_cuda_match_ple_conv(const ggml_cgraph * cgraph, int i, ggml_cuda_ple_conv_match & m) {
    if (i + 17 >= cgraph->n_nodes || cgraph->nodes[i]->op != GGML_OP_CONCAT) {
        return false;
    }

    ggml_tensor * cols       = cgraph->nodes[i + 0];
    ggml_tensor * tail       = cgraph->nodes[i + 1];
    ggml_tensor * hist_all   = cgraph->nodes[i + 2];
    ggml_tensor * hist_dst   = cgraph->nodes[i + 3];
    ggml_tensor * cpy        = cgraph->nodes[i + 4];
    ggml_tensor * tr         = cgraph->nodes[i + 5];
    ggml_tensor * conv_input = cgraph->nodes[i + 6];
    ggml_tensor * padded2    = cgraph->nodes[i + 7];
    ggml_tensor * im         = cgraph->nodes[i + 8];
    ggml_tensor * xr         = cgraph->nodes[i + 9];
    ggml_tensor * y          = cgraph->nodes[i + 10];
    ggml_tensor * yp         = cgraph->nodes[i + 11];
    ggml_tensor * yc         = cgraph->nodes[i + 12];
    ggml_tensor * yr         = cgraph->nodes[i + 13];
    ggml_tensor * silu       = cgraph->nodes[i + 14];
    ggml_tensor * sr         = cgraph->nodes[i + 15];
    ggml_tensor * add1       = cgraph->nodes[i + 16];
    ggml_tensor * add2       = cgraph->nodes[i + 17];

    if (hist_all->op != GGML_OP_RESHAPE || hist_dst->op != GGML_OP_VIEW || hist_dst->src[0] != hist_all) {
        return false;
    }

    const int idxs[16] = {
        i + 0, i + 1, i + 4, i + 5, i + 6, i + 7, i + 8, i + 9,
        i + 10, i + 11, i + 12, i + 13, i + 14, i + 15, i + 16, i + 17,
    };
    static constexpr ggml_op ops[16] = {
        GGML_OP_CONCAT, GGML_OP_VIEW, GGML_OP_CPY, GGML_OP_TRANSPOSE, GGML_OP_CONT, GGML_OP_RESHAPE,
        GGML_OP_IM2COL, GGML_OP_RESHAPE, GGML_OP_MUL_MAT, GGML_OP_PERMUTE, GGML_OP_CONT, GGML_OP_RESHAPE,
        GGML_OP_UNARY, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ADD,
    };
    const int outs[2] = { i + 4, i + 17 };
    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, 16, ops, outs, 2)) {
        return false;
    }

    if (ggml_get_op_params_i32(cols, 0) != 1 || ggml_get_unary_op(silu) != GGML_UNARY_OP_SILU) {
        return false;
    }

    const ggml_tensor * state  = cols->src[0];
    const ggml_tensor * x_norm = cols->src[1];
    const ggml_tensor * kshape = im->src[0];
    const ggml_tensor * w      = y->src[0];
    const ggml_tensor * gated  = add1->src[0] == sr   ? add1->src[1] : (add1->src[1] == sr   ? add1->src[0] : nullptr);
    const ggml_tensor * hidden = add2->src[0] == add1 ? add2->src[1] : (add2->src[1] == add1 ? add2->src[0] : nullptr);
    if (!state || !x_norm || !kshape || !w || !gated || !hidden) {
        return false;
    }

    const bool edges_ok =
        tail->src[0]       == cols &&
        cpy->src[0]        == tail &&
        cpy->src[1]        == hist_dst &&
        tr->src[0]         == cols &&
        conv_input->src[0] == tr &&
        padded2->src[0]    == conv_input &&
        im->src[1]         == padded2 &&
        xr->src[0]         == im &&
        y->src[1]          == xr &&
        yp->src[0]         == y &&
        yc->src[0]         == yp &&
        yr->src[0]         == yc &&
        silu->src[0]       == yr &&
        sr->src[0]         == silu;
    if (!edges_ok) {
        return false;
    }

    const int32_t s0    = ggml_get_op_params_i32(im, 0);
    const int32_t s1    = ggml_get_op_params_i32(im, 1);
    const int32_t p0    = ggml_get_op_params_i32(im, 2);
    const int32_t p1    = ggml_get_op_params_i32(im, 3);
    const int32_t d0    = ggml_get_op_params_i32(im, 4);
    const int32_t d1    = ggml_get_op_params_i32(im, 5);
    const bool    is_2D = ggml_get_op_params_i32(im, 6) == 1;
    if (is_2D || s0 != 1 || s1 != 0 || p0 != 0 || p1 != 0 || d0 <= 0 || d1 != 0 ||
        kshape->ne[0] != 4 || kshape->ne[1] != 1) {
        return false;
    }

    const int64_t C      = state->ne[0];
    const int64_t n_conv = state->ne[1];
    const int64_t n_seqs = state->ne[2];
    const int64_t T      = x_norm->ne[1];
    const int64_t n_dst  = hist_dst->ne[1];
    if (C < 1 || n_seqs < 1 || T < 1 || T > 8 || n_conv != 3 * d0 || n_conv + T > 20 ||
        state->ne[3] != 1 || x_norm->ne[0] != C || x_norm->ne[2] != n_seqs || x_norm->ne[3] != 1 ||
        n_dst < 1 || n_dst > n_conv + T) {
        return false;
    }

    const int64_t tail_start = n_conv + T - n_dst;
    const bool tail_hist_ok =
        tail->ne[0] == C && tail->ne[1] == n_dst && tail->ne[2] == n_seqs && tail->ne[3] == 1 &&
        tail->nb[0] == sizeof(float) && tail->nb[1] == cols->nb[1] && tail->nb[2] == cols->nb[2] &&
        tail->view_offs == (size_t) tail_start * cols->nb[1] &&
        hist_dst->type == GGML_TYPE_F32 &&
        hist_dst->ne[0] == C && hist_dst->ne[1] == n_dst && hist_dst->ne[2] == n_seqs && hist_dst->ne[3] == 1 &&
        hist_dst->nb[0] == sizeof(float) && hist_dst->nb[1] == (size_t) C * sizeof(float) &&
        (hist_dst->nb[2] % sizeof(float)) == 0;
    if (!tail_hist_ok) {
        return false;
    }

    const bool layout_ok =
        tr->ne[0] == n_conv + T && tr->ne[1] == C && tr->ne[2] == n_seqs && tr->ne[3] == 1 &&
        tr->nb[0] == cols->nb[1] && tr->nb[1] == cols->nb[0] && tr->nb[2] == cols->nb[2] &&
        padded2->ne[0] == n_conv + T && padded2->ne[1] == 1 && padded2->ne[2] == C * n_seqs &&
        xr->ne[0] == 4 && xr->ne[1] == T && xr->ne[2] == C && xr->ne[3] == n_seqs &&
        w->ne[0] == 4 && w->ne[1] == 1 && w->ne[2] == C && w->ne[3] == 1 &&
        (w->type == GGML_TYPE_BF16 || w->type == GGML_TYPE_F16 || w->type == GGML_TYPE_F32) &&
        ggml_is_contiguous(w) &&
        yp->ne[0] == C && yp->ne[1] == T && yp->ne[2] == 1 && yp->ne[3] == n_seqs &&
        yp->nb[0] == y->nb[2] && yp->nb[1] == y->nb[1] && yp->nb[2] == y->nb[0] && yp->nb[3] == y->nb[3];
    if (!layout_ok) {
        return false;
    }

    const int64_t n_elems = C * T * n_seqs;
    const bool types_contig_ok =
        state->type == GGML_TYPE_F32 && x_norm->type == GGML_TYPE_F32 && im->type == GGML_TYPE_F32 &&
        gated->type == GGML_TYPE_F32 && hidden->type == GGML_TYPE_F32 && add2->type == GGML_TYPE_F32 &&
        ggml_is_contiguous(state) && ggml_is_contiguous(x_norm) &&
        ggml_is_contiguous(gated) && ggml_is_contiguous(hidden) && ggml_is_contiguous(add2) &&
        ggml_nelements(gated) == n_elems && ggml_nelements(hidden) == n_elems && ggml_nelements(add2) == n_elems &&
        ggml_are_same_shape(gated, sr) && ggml_are_same_shape(hidden, add1) && ggml_are_same_shape(hidden, add2);
    if (!types_contig_ok) {
        return false;
    }

    m = { state, x_norm, w, gated, hidden, hist_dst, add2, (int) d0, (int) tail_start };
    return true;
}

static int ggml_cuda_try_fuse_ple_conv(ggml_backend_cuda_context * cuda_ctx, const ggml_cgraph * cgraph, int i) {
    ggml_cuda_ple_conv_match m;
    if (!ggml_cuda_match_ple_conv(cgraph, i, m)) {
        return 0;
    }
    if (ggml_cuda_tensors_overlap(m.dst, m.hist_dst) ||
        ggml_cuda_tensors_overlap(m.dst, m.state) ||
        ggml_cuda_tensors_overlap(m.dst, m.w) ||
        ggml_cuda_tensors_overlap(m.hist_dst, m.state) ||
        ggml_cuda_tensors_overlap(m.hist_dst, m.x_norm) ||
        ggml_cuda_tensors_overlap(m.hist_dst, m.w) ||
        ggml_cuda_tensors_overlap(m.hist_dst, m.gated) ||
        ggml_cuda_tensors_overlap(m.hist_dst, m.hidden)) {
        return 0;
    }
    // exact aliasing is safe: each thread reads its own x_norm/gated/hidden elements before writing dst
    const ggml_tensor * same_layout_ins[] = { m.x_norm, m.gated, m.hidden };
    for (const ggml_tensor * in : same_layout_ins) {
        if (m.dst->data != in->data && ggml_cuda_tensors_overlap(m.dst, in)) {
            return 0;
        }
    }
    ggml_cuda_op_ple_conv_silu_add(*cuda_ctx, m.state, m.x_norm, m.w, m.gated, m.hidden, m.hist_dst, m.dst,
        m.dil, m.tail_start);
    return 17;
}

int ggml_cuda_try_fuse(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    if (cuda_ctx->deferred_reduction.join == cgraph->nodes[i]) {
        if (int n = ggml_cuda_launch_deferred_reduction(cuda_ctx, cgraph, i)) {
            return n;
        }
        if (cuda_ctx->is_hoisted(cgraph->nodes[i])) {
            return 0;
        }
    }

    if (int n = ggml_cuda_try_fuse_dflash2_conv(cuda_ctx, cgraph, i)) {
        return n;
    }

    if (int n = ggml_cuda_try_fuse_ple_gate_norm(cuda_ctx, cgraph, i)) {
        return n;
    }

    if (int n = ggml_cuda_try_fuse_ple_conv(cuda_ctx, cgraph, i)) {
        return n;
    }

    if (int n = ggml_cuda_try_fuse_argmax_rows(cuda_ctx, cgraph, i)) {
        return n;
    }

    if (int n = ggml_cuda_try_fuse_set_rows_multi(cuda_ctx, cgraph, i)) {
        return n;
    }

    ggml_cuda_try_fuse_top_k_rows(cuda_ctx, cgraph, i);
    if (cuda_ctx->is_hoisted(cgraph->nodes[i])) {
        return 0;
    }

    if (int n = ggml_cuda_try_fuse_inkling2(cuda_ctx, cgraph, i)) {
        return n;
    }

    if (int n = ggml_cuda_try_fuse_hc_mix(cuda_ctx, cgraph, i)) {
        return n;
    }

    if (int n = ggml_cuda_try_fuse_add_hc_post(cuda_ctx, cgraph, i)) {
        return n;
    }

    if (int n = ggml_cuda_try_fuse_sigmoid_dot_mul(cuda_ctx, cgraph, i)) {
        return n;
    }

    if (int n = ggml_cuda_try_fuse_fwht_sigmoid_mul(cuda_ctx, cgraph, i)) {
        return n;
    }

    if (int n = ggml_cuda_try_fuse_gdn_prep(cuda_ctx, cgraph, i)) {
        return n;
    }

    ggml_tensor * node = cgraph->nodes[i];

    if (node->op == GGML_OP_GET_ROWS) {
        if (int n = ggml_cuda_try_fuse_ssm_conv_hist(cuda_ctx, cgraph, i)) {
            return n;
        }
    }

    if (node->op == GGML_OP_CONCAT) {
        if (int n = ggml_cuda_try_fuse_ssm_conv_state(cuda_ctx, cgraph, i)) {
            return n;
        }
    }

    if (node->op == GGML_OP_RMS_NORM) {
        if (int n = ggml_cuda_try_fuse_gdn_prologue(cuda_ctx, cgraph, i)) {
            return n;
        }
    }

    // a scaled matmul only takes part in the gate/up/GLU fusion, which passes its weight scale on
    const bool scaled_mm = (node->op == GGML_OP_MUL_MAT || node->op == GGML_OP_MUL_MAT_ID) && ggml_get_src_scale(node, 0);

    if (node->op == GGML_OP_MUL_MAT_ID && cuda_ctx->stream_context().events().empty() &&
            ggml_cuda_match_shared_expert(cgraph, i, i + 3) &&
            ggml_cuda_should_fuse_mul_mat_vec_q(cgraph->nodes[i + 2]->src[1])) {
        const int outputs[] = { i + 2, i + 5 };
        if (ggml_cuda_check_fusion_memory_ranges(cgraph, i, 6, outputs, 2)) {
            ggml_tensor * routed = cgraph->nodes[i + 2];
            ggml_tensor * shared = cgraph->nodes[i + 5];
            const ggml_tensor * up = routed->src[1];
            ggml_cuda_mm_fusion_args_host fusion{};
            fusion.gate = routed->src[0]->src[0];
            fusion.glu_op = ggml_get_glu_op(routed);
            fusion.glu_limit = ggml_get_op_params_f32(routed, 3);
            fusion.shared_up = shared->src[1]->src[0];
            fusion.shared_gate = shared->src[0]->src[0];
            fusion.shared_dst = shared;
            ggml_cuda_mul_mat_vec_q(*cuda_ctx, up->src[0], up->src[1], up->src[2], routed, &fusion);
            return 5;
        }
    }

    if (node->op == GGML_OP_MUL) {
        ggml_cuda_moe_weighted_reduction_match match;
        if (ggml_cuda_match_moe_weighted_reduction(cgraph, i, match)) {
            const int output_idx = i + match.node_count - 1;
            if (ggml_cuda_check_fusion_memory_ranges(cgraph, i, match.node_count, &output_idx, 1)) {
                if (!ggml_cuda_defer_moe_weighted_reduction(cuda_ctx, node, match)) {
                    ggml_cuda_op_moe_weighted_reduction(
                        *cuda_ctx, match.experts, match.expert_scale, match.weights, match.dst);
                }
                return match.node_count - 1;
            }
        }
    }

    // y = c -/+ tanh(a)*b: UNARY(TANH), MUL, SUB/ADD
    if (node->op == GGML_OP_UNARY) {
        static const bool tanh_mul_disabled = [] { const char * env = getenv("GGML_CUDA_DISABLE_TANH_MUL_ADDSUB_FUSION"); return env != nullptr && atoi(env) != 0; }();
        ggml_cuda_tanh_mul_addsub_match match;
        // the elementwise kernel may run in place: the matcher checks the overlaps
        const int n = tanh_mul_disabled ? 0 : ggml_cuda_match_tanh_mul_addsub(cgraph, i, match);
        if (n > 0) {
            ggml_cuda_op_tanh_mul_addsub(*cuda_ctx, match);
            return n - 1;
        }
    }

    // normalized router weights: SUM_ROWS, SCALE/CLAMP, DIV[, RESHAPE, SCALE]
    if (node->op == GGML_OP_SUM_ROWS) {
        static const bool row_norm_div_disabled = [] { const char * env = getenv("GGML_CUDA_DISABLE_ROW_NORM_DIV_FUSION"); return env != nullptr && atoi(env) != 0; }();
        ggml_cuda_row_norm_div_match match;
        const int n = row_norm_div_disabled ? 0 : ggml_cuda_match_row_norm_div(cgraph, i, match);
        if (n > 0) {
            ggml_cuda_op_row_norm_div(*cuda_ctx, match);
            return n - 1;
        }
    }

    // ADD, [RESHAPE,] RMS_NORM of the sum: one kernel writes the sum and the norm
    // bit-identical to the separate ADD + RMS_NORM only where measured: NVIDIA cc >= 10.0 (B200, RTX PRO 6000); it is
    // 1 ulp off on T4, L4, A100 and HIP, so it stays off there
    if (node->op == GGML_OP_ADD && i + 1 < cgraph->n_nodes &&
            GGML_CUDA_CC_IS_NVIDIA(ggml_cuda_info().devices[cuda_ctx->device].cc) &&
            ggml_cuda_info().devices[cuda_ctx->device].cc >= 1000) {
        static const bool add_rms_norm_disabled = [] { const char * env = getenv("GGML_CUDA_DISABLE_ADD_RMS_NORM_FUSION"); return env != nullptr && atoi(env) != 0; }();
        const bool has_reshape = cgraph->nodes[i + 1]->op == GGML_OP_RESHAPE;
        const int  n           = has_reshape ? 3 : 2;
        if (!add_rms_norm_disabled && i + n - 1 < cgraph->n_nodes) {
            ggml_tensor * rms  = cgraph->nodes[i + n - 1];
            ggml_tensor * next = i + n < cgraph->n_nodes ? cgraph->nodes[i + n] : nullptr;
            const ggml_op ops[3] = { GGML_OP_ADD, has_reshape ? GGML_OP_RESHAPE : GGML_OP_RMS_NORM, GGML_OP_RMS_NORM };
            const int outputs[2] = { i, i + n - 1 };
            // a following MUL or SCALE of the norm is fused with it by the RMS_NORM fusions instead
            const bool norm_fused_later = next && (next->op == GGML_OP_MUL || next->op == GGML_OP_SCALE) &&
                (next->src[0] == rms || next->src[1] == rms);
            if (rms->op == GGML_OP_RMS_NORM && !norm_fused_later &&
                rms->src[0] == (has_reshape ? cgraph->nodes[i + 1] : node) && (!has_reshape || cgraph->nodes[i + 1]->src[0] == node) &&
                ggml_can_fuse_subgraph(cgraph, i, n, ops, outputs, 2) && ggml_cuda_add_rms_norm_supported(node, rms) &&
                // the sum may be written over a or b; each thread reads a and b only at the elements it writes
                ggml_cuda_elem_overlap_ok(node, node->src[0]) && ggml_cuda_elem_overlap_ok(node, node->src[1]) &&
                ggml_cuda_elem_overlap_ok(rms, node->src[0]) && ggml_cuda_elem_overlap_ok(rms, node->src[1]) &&
                ggml_cuda_elem_overlap_ok(rms, node) && rms->data != node->data) {
                ggml_cuda_op_add_rms_norm_fused(*cuda_ctx, node, rms);
                return n - 1;
            }
        }
    }

    // gated_delta_net -> cpy: scatter recurrent-state snapshots into the cache
    if (node->op == GGML_OP_GATED_DELTA_NET) {
        ggml_cuda_gated_delta_net_fused_cache fused_state_cpy;
        const int nodes_to_skip = ggml_cuda_try_gdn_cache_fusion(cgraph, i, fused_state_cpy);
        if (nodes_to_skip > 0) {
#ifdef GGML_CUDA_DEBUG
            GGML_LOG_INFO("%s: fused gated_delta_net snapshot copies for %s (skipped %d nodes)\n",
                          __func__, node->name, nodes_to_skip);
#endif
            ggml_cuda_op_gated_delta_net_fused_cache(*cuda_ctx, node, fused_state_cpy);
            return nodes_to_skip;
        }
    }

    // ssm_scan -> cpy: scatter recurrent-state snapshots into the cache
    if (node->op == GGML_OP_SSM_SCAN) {
        ggml_cuda_ssm_scan_fused_cache fused_state_cpy;
        const int nodes_to_skip = ggml_cuda_try_ssm_scan_cache_fusion(cgraph, i, fused_state_cpy);
        if (nodes_to_skip > 0) {
#ifdef GGML_CUDA_DEBUG
            GGML_LOG_INFO("%s: fused ssm_scan snapshot copies for %s (skipped %d nodes)\n",
                          __func__, node->name, nodes_to_skip);
#endif
            ggml_cuda_op_ssm_scan_fused_cache(*cuda_ctx, node, fused_state_cpy);
            return nodes_to_skip;
        }
    }

    if (node->op == GGML_OP_MUL_MAT && i + 1 < cgraph->n_nodes && cgraph->nodes[i + 1]->src[0] == node &&
            (cgraph->nodes[i + 1]->op == GGML_OP_UNARY || cgraph->nodes[i + 1]->op == GGML_OP_SOFT_MAX)) {
        ggml_cuda_topk_moe_args args;
        if (ggml_cuda_topk_moe_fusion(cgraph, i + 1, args) && !args.delayed_softmax) {
            ggml_cuda_topk_moe_plan plan;
            ggml_cuda_topk_moe_build_plan(cgraph, i, args, plan);
            if (ggml_cuda_should_fuse_moe_router(node, plan.weights, args) &&
                    ggml_can_fuse_subgraph(cgraph, i, plan.ops.size(), plan.ops.data(), plan.out_nodes, 2) &&
                    ggml_cuda_should_use_topk_moe(cgraph->nodes[i + 1], node, plan.weights, plan.ids) &&
                    ggml_cuda_check_fusion_memory_ranges(cgraph, i, plan.ops.size(), plan.out_nodes, 2)) {
                ggml_cuda_op_moe_router_topk(*cuda_ctx, node, plan.weights, plan.ids, plan.denom, plan.scale, args);
                return plan.ops.size() - 1;
            }
        }
    }

    //topk-moe
    if (cgraph->nodes[i]->op == GGML_OP_UNARY || cgraph->nodes[i]->op == GGML_OP_SOFT_MAX ||
            cgraph->nodes[i]->op == GGML_OP_ARGSORT) {
        ggml_cuda_topk_moe_args args;
        const bool              can_fuse = ggml_cuda_topk_moe_fusion(cgraph, i, args);
        std::vector<ggml_op>    ops;
        ops.reserve(13);  // max ops; avoids gcc -Wstringop-overflow false positive

        if (can_fuse) {
            const ggml_tensor * logits  = node->src[0];
            ggml_tensor *       weights = nullptr;
            ggml_tensor *       ids     = nullptr;
            const ggml_tensor * bias    = nullptr;
            const ggml_tensor * denom   = nullptr;
            const ggml_tensor * scale   = nullptr;

            // one block reads all logits before it writes, so logits may alias the out nodes
            const ggml_tensor * logits_may_alias = ggml_nrows(node) <= TOPK_MOE_ROWS_PER_BLOCK ? logits : nullptr;

            if (!args.delayed_softmax) {
                ggml_cuda_topk_moe_plan plan;
                ggml_cuda_topk_moe_build_plan(cgraph, i - 1, args, plan);
                plan.ops.erase(plan.ops.begin());

                if (ggml_can_fuse_subgraph(cgraph, i, plan.ops.size(), plan.ops.data(), plan.out_nodes, 2) &&
                        ggml_cuda_should_use_topk_moe(node, logits, plan.weights, plan.ids) &&
                        ggml_cuda_check_fusion_memory_ranges(cgraph, i, plan.ops.size(), plan.out_nodes, 2, logits_may_alias)) {
                    ggml_cuda_op_topk_moe(*cuda_ctx, logits, plan.weights, plan.ids, plan.denom, plan.scale, plan.bias, args);
                    return plan.ops.size() - 1;
                }
            } else if (!args.norm && !args.prob_bias) {
                //special case gpt-oss, no norm, no bias.
                ops.insert(ops.end(), { GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS, GGML_OP_RESHAPE,
                                        GGML_OP_SOFT_MAX, GGML_OP_RESHAPE });
                weights                     = cgraph->nodes[i + 5];
                ids                         = cgraph->nodes[i + 1];
                const ggml_tensor * softmax = cgraph->nodes[i + 4];

                int out_nodes[2] = { i + 1, i + 5 };
                if (ggml_can_fuse_subgraph(cgraph, i, ops.size(), ops.data(), out_nodes, 2) &&
                        ggml_cuda_should_use_topk_moe(softmax, logits, weights, ids) &&
                        ggml_cuda_check_fusion_memory_ranges(cgraph, i, ops.size(), out_nodes, 2, logits_may_alias)) {
                    ggml_cuda_op_topk_moe(*cuda_ctx, logits, weights, ids, denom, scale, bias, args);
                    return ops.size() - 1;
                }
            }
        }
    }

    //RoPE + view + set-rows
    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS }, {})) {
        ggml_tensor * rope     = cgraph->nodes[i];
        ggml_tensor * set_rows = cgraph->nodes[i + 2];

        ggml_cuda_op_rope_fused(*cuda_ctx, rope, set_rows);
        return 2;
    }

    // RoPE + cast
    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_ROPE, GGML_OP_CPY }, {})) {
        ggml_cuda_op_rope_fused(*cuda_ctx, cgraph->nodes[i], cgraph->nodes[i + 1]);
        return 1;
    }

    // Snake activation: y = x + sin(a*x)^2 * inv_b
    // Naive 5-op decomposition emitted by frontends: mul -> sin -> sqr -> mul -> add
    if (ggml_can_fuse_subgraph(cgraph, i,
            { GGML_OP_MUL, GGML_OP_SIN, GGML_OP_SQR, GGML_OP_MUL, GGML_OP_ADD },
            { i + 4 })) {
        const ggml_tensor * mul0 = cgraph->nodes[i];
        const ggml_tensor * sqr  = cgraph->nodes[i + 2];
        const ggml_tensor * mul1 = cgraph->nodes[i + 3];
        ggml_tensor *       add  = cgraph->nodes[i + 4];

        // x carries the full activation shape, a is the broadcast operand
        const ggml_tensor * x = ggml_are_same_shape(mul0, mul0->src[0]) ? mul0->src[0] : mul0->src[1];
        const ggml_tensor * a = (x == mul0->src[0]) ? mul0->src[1] : mul0->src[0];

        // mul1 reads sqr and inv_b in either operand order
        const ggml_tensor * inv_b = (mul1->src[0] == sqr) ? mul1->src[1] : mul1->src[0];

        // closure check: the trailing add must read the same x as the leading mul
        const ggml_tensor * x_in_add = (add->src[0] == mul1) ? add->src[1] : add->src[0];

        // Kernel iterates over total = T * C, so x and add must be 2D and
        // a / inv_b must collapse to [1, C, 1, 1]. Higher dims are not handled.
        const bool dim_ok   = (x->ne[2]   == 1 && x->ne[3]   == 1) &&
                              (add->ne[2] == 1 && add->ne[3] == 1) &&
                              (a->ne[2]   == 1 && a->ne[3]   == 1);
        const bool shape_ok = ggml_are_same_shape(a, inv_b) && a->ne[0] == 1 && a->ne[1] == x->ne[1];

        // x is in the supported whitelist and every chain intermediate shares
        // x's type. launch_snake reads a and inv_b as const float *, so they
        // stay F32.
        const ggml_tensor * sin1 = cgraph->nodes[i + 1];
        const bool types_ok = (x->type == GGML_TYPE_F32 || x->type == GGML_TYPE_F16 || x->type == GGML_TYPE_BF16) &&
                              (a->type    == GGML_TYPE_F32) && (inv_b->type == GGML_TYPE_F32) &&
                              (mul0->type == x->type) && (sin1->type  == x->type) &&
                              (sqr->type  == x->type) && (mul1->type  == x->type) &&
                              (add->type  == x->type);

        // kernel reads x[idx] and a[c] / inv_b[c] linearly, so every operand is contiguous
        const bool contig_ok = ggml_is_contiguous(x) && ggml_is_contiguous(add) &&
                               ggml_is_contiguous(a) && ggml_is_contiguous(inv_b);

        if (types_ok && shape_ok && dim_ok && contig_ok && x_in_add == x) {
            ggml_cuda_op_snake_fused(*cuda_ctx, x, a, inv_b, add);
            return 4;
        }
    }

    // multi-(add or mul)
    if (node->op == GGML_OP_ADD || node->op == GGML_OP_MUL) {
        int     n_fuse = 0;
        ggml_op ops[8];
        std::fill(ops, ops + 8, node->op);

        for (; n_fuse <= 6; ++n_fuse) {
            if (!ggml_can_fuse(cgraph, i + n_fuse, ops + n_fuse, 2)) {
                break;
            }
            if (cgraph->nodes[i + n_fuse] != cgraph->nodes[i + n_fuse + 1]->src[0]) {
                break;
            }
            if (!ggml_are_same_layout(cgraph->nodes[i + n_fuse]->src[1], cgraph->nodes[i + n_fuse + 1]->src[1])) {
                break;
            }
        }

        n_fuse++;

        if (n_fuse > 1) {
            ggml_tensor fused_node;
            memcpy(&fused_node, node, sizeof(ggml_tensor));
            for (int j = 0; j < n_fuse - 1; ++j) {
                fused_node.src[j + 2] = cgraph->nodes[i + j + 1]->src[1];
            }
            fused_node.data = cgraph->nodes[i + n_fuse - 1]->data;
            if (node->op == GGML_OP_ADD) {
                ggml_cuda_op_fused_add(*cuda_ctx, &fused_node, n_fuse);
            } else {
                ggml_cuda_op_fused_mul(*cuda_ctx, &fused_node, n_fuse);
            }
            return n_fuse - 1;
        }
    }

    bool fused_mul_mat_vec = false;
    int  fused_node_count  = 0;

    // the fused kernels read an F32 bias, a BF16 MUL_MAT result may be added to a tensor of another type
    auto get_bias_tensor = [](const ggml_tensor * bias_node, const ggml_tensor * mul_node, ggml_op op_bias) -> const ggml_tensor * {
        const ggml_tensor * bias = nullptr;
        if (op_bias == GGML_OP_ADD) {
            if (bias_node->src[0] == mul_node) {
                bias = bias_node->src[1];
            } else if (bias_node->src[1] == mul_node) {
                bias = bias_node->src[0];
            }
        } else {
            GGML_ASSERT(op_bias == GGML_OP_ADD_ID);
            GGML_ASSERT(bias_node->src[0] == mul_node);
            bias = bias_node->src[1];
        }
        return bias && bias->type == GGML_TYPE_F32 ? bias : nullptr;
    };

    // gate + glu + up, with optional bias on both lanes.
    for (ggml_op op : { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT_ID }) {
        const ggml_op bias_op = op == GGML_OP_MUL_MAT ? GGML_OP_ADD : GGML_OP_ADD_ID;

        if (ggml_cuda_can_fuse(cgraph, i, { op, bias_op, op, bias_op, GGML_OP_GLU }, {})) {
            ggml_tensor * glu         = cgraph->nodes[i + 4];
            ggml_tensor * gate_bias_n = glu->src[0];
            ggml_tensor * up_bias_n   = glu->src[1];

            //we don't assume the order for {gate, up}. Instead infer it from the bias tensor
            ggml_tensor * gate_n = nullptr;
            ggml_tensor * up_n   = nullptr;

            if (gate_bias_n->src[0] == cgraph->nodes[i] || gate_bias_n->src[1] == cgraph->nodes[i]) {
                gate_n = cgraph->nodes[i];
                up_n   = cgraph->nodes[i + 2];
            } else if (gate_bias_n->src[0] == cgraph->nodes[i + 2] || gate_bias_n->src[1] == cgraph->nodes[i + 2]) {
                gate_n = cgraph->nodes[i + 2];
                up_n   = cgraph->nodes[i];
            } else {
                continue;
            }

            const ggml_tensor * up_bias_tensor   = get_bias_tensor(up_bias_n, up_n, bias_op);
            const ggml_tensor * gate_bias_tensor = get_bias_tensor(gate_bias_n, gate_n, bias_op);

            if (!up_bias_tensor || !gate_bias_tensor) {
                continue;
            }

            // we don't support repeating adds
            if (bias_op == GGML_OP_ADD && (!ggml_are_same_shape(gate_bias_n->src[0], gate_bias_n->src[1]) ||
                                           !ggml_are_same_shape(up_bias_n->src[0], up_bias_n->src[1]))) {
                continue;
            }

            const ggml_tensor * src0 = up_n->src[0];
            const ggml_tensor * src1 = up_n->src[1];
            const ggml_tensor * ids  = op == GGML_OP_MUL_MAT_ID ? up_n->src[2] : nullptr;

            if (ggml_cuda_should_fuse_mul_mat_vec_f(up_n, gate_n)) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate       = gate_n->src[0];
                fusion_data.x_bias     = up_bias_tensor;
                fusion_data.gate_bias  = gate_bias_tensor;
                fusion_data.x_scale    = ggml_get_src_scale(up_n, 0);
                fusion_data.gate_scale = ggml_get_src_scale(gate_n, 0);
                fusion_data.glu_op     = ggml_get_glu_op(glu);
                fusion_data.glu_limit  = ggml_get_op_params_f32(glu, 3);

                ggml_cuda_mul_mat_vec_f(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 5;
                break;
            }

            if (ggml_cuda_should_fuse_mul_mat_vec_q(up_n)) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate       = gate_n->src[0];
                fusion_data.x_bias     = up_bias_tensor;
                fusion_data.gate_bias  = gate_bias_tensor;
                fusion_data.x_scale    = ggml_get_src_scale(up_n, 0);
                fusion_data.gate_scale = ggml_get_src_scale(gate_n, 0);
                fusion_data.glu_op     = ggml_get_glu_op(glu);
                fusion_data.glu_limit  = ggml_get_op_params_f32(glu, 3);

                ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 5;
                break;
            }
        } else if (ggml_cuda_can_fuse(cgraph, i, { op, op, GGML_OP_GLU }, {})) {
            ggml_tensor * glu  = cgraph->nodes[i + 2];
            ggml_tensor * gate = glu->src[0];
            ggml_tensor * up   = glu->src[1];

            bool ok = (gate == cgraph->nodes[i] && up == cgraph->nodes[i + 1]) ||
                      (gate == cgraph->nodes[i + 1] && up == cgraph->nodes[i]);

            if (!ok) {
                continue;
            }

            const ggml_tensor * src0 = up->src[0];
            const ggml_tensor * src1 = up->src[1];
            const ggml_tensor * ids  = op == GGML_OP_MUL_MAT_ID ? up->src[2] : nullptr;

            if (ggml_cuda_should_fuse_mul_mat_vec_f(up, gate)) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate       = gate->src[0];
                fusion_data.x_scale    = ggml_get_src_scale(up, 0);
                fusion_data.gate_scale = ggml_get_src_scale(gate, 0);
                fusion_data.glu_op     = ggml_get_glu_op(glu);
                fusion_data.glu_limit  = ggml_get_op_params_f32(glu, 3);

                ggml_cuda_mul_mat_vec_f(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 3;
                break;
            }

            if (ggml_cuda_should_fuse_mul_mat_vec_q(up)) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate       = gate->src[0];
                fusion_data.x_scale    = ggml_get_src_scale(up, 0);
                fusion_data.gate_scale = ggml_get_src_scale(gate, 0);
                fusion_data.glu_op     = ggml_get_glu_op(glu);
                fusion_data.glu_limit  = ggml_get_op_params_f32(glu, 3);

                ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 3;
                break;
            }

            const int device = ggml_cuda_get_device();
            if (ggml_cuda_mul_mat_q_fusion_matches(up, gate, glu, device) &&
                    ggml_cuda_should_fuse_mul_mat_q_few(up, gate, ggml_cuda_info().devices[device].cc)) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate      = gate->src[0];
                fusion_data.glu_op    = ggml_get_glu_op(glu);
                fusion_data.glu_limit = ggml_get_op_params_f32(glu, 3);
                fusion_data.prec_src1 = ggml_prec_get_src(up, 1);

                ggml_cuda_mul_mat_q_few(*cuda_ctx, src0, src1, nullptr, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 3;
                break;
            }

            if (ggml_cuda_should_fuse_mul_mat_q(up, gate, glu)) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate       = gate->src[0];
                fusion_data.x_scale    = ggml_get_src_scale(up, 0);
                fusion_data.gate_scale = ggml_get_src_scale(gate, 0);
                fusion_data.glu_op     = ggml_get_glu_op(glu);
                fusion_data.glu_limit  = ggml_get_op_params_f32(glu, 3);
                fusion_data.prec_src1  = ggml_prec_get_src(up, 1);

                ggml_cuda_mul_mat_q(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 3;
                break;
            }
        }
    }

    if (fused_mul_mat_vec) {
        return fused_node_count - 1;
    }

    if (scaled_mm) {
        return 0;
    }

    // mul_mat + add
    for (ggml_op op : { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT_ID }) {
        const ggml_op bias_op = op == GGML_OP_MUL_MAT ? GGML_OP_ADD : GGML_OP_ADD_ID;

        if (!ggml_can_fuse(cgraph, i, { op, bias_op })) {
            continue;
        }

        ggml_tensor * mm_node   = cgraph->nodes[i];
        ggml_tensor * bias_node = cgraph->nodes[i + 1];

        ggml_tensor * bias_tensor = nullptr;
        if (bias_op == GGML_OP_ADD) {
            if (bias_node->src[0] == mm_node) {
                bias_tensor = bias_node->src[1];
            } else if (bias_node->src[1] == mm_node) {
                bias_tensor = bias_node->src[0];
            } else {
                continue;
            }
        } else {
            if (bias_node->src[0] != mm_node) {
                continue;
            }
            bias_tensor = bias_node->src[1];
        }

        const ggml_tensor * src0 = mm_node->src[0];
        const ggml_tensor * src1 = mm_node->src[1];
        const ggml_tensor * ids  = mm_node->src[2];

        if (bias_op == GGML_OP_ADD_ID && bias_node->src[2] != ids) {
            continue;
        }

        if (bias_op == GGML_OP_ADD && (!ggml_are_same_shape(bias_node->src[0], bias_node->src[1]) ||
                !ggml_cuda_bias_has_dst_strides(bias_tensor, bias_node))) {
            continue;
        }

        // the fused kernels read an F32 bias; MMVQ and MMVF also read a BF16 bias (e.g. the residual) of a BF16 result
        // the kernels read the bias from memory, so the bias cannot be the matmul result
        const bool bias_bf16 = bias_tensor->type == GGML_TYPE_BF16 && bias_op == GGML_OP_ADD &&
            mm_node->type == GGML_TYPE_BF16 && bias_node->type == GGML_TYPE_BF16;
        if ((bias_tensor->type != GGML_TYPE_F32 && !bias_bf16) || bias_tensor == mm_node) {
            continue;
        }

        ggml_cuda_mm_fusion_args_host fusion_data{};
        fusion_data.x_bias = bias_tensor;

        // MMVF reads all of src1 while it writes the result
        if (ggml_cuda_should_fuse_mul_mat_vec_f(mm_node) && !ggml_cuda_tensors_overlap(bias_node, src1)) {
            ggml_cuda_mul_mat_vec_f(*cuda_ctx, src0, src1, ids, bias_node, &fusion_data);
            fused_mul_mat_vec = true;
            fused_node_count  = 2;
            break;
        }

        if (ggml_cuda_should_fuse_mul_mat_vec_q(mm_node)) {
            ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, bias_node, &fusion_data);
            fused_mul_mat_vec = true;
            fused_node_count  = 2;
            break;
        }
    }

    if (fused_mul_mat_vec) {
        return fused_node_count - 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS }, {})) {
        ggml_cuda_op_rms_norm_mul_rope_fused(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2], cgraph->nodes[i + 4]);
        return 4;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE, GGML_OP_CPY }, {})) {
        ggml_cuda_op_rms_norm_mul_rope_fused(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2], cgraph->nodes[i + 3]);
        return 3;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE }, {})) {
        ggml_cuda_op_rms_norm_mul_rope_fused(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2], nullptr);
        return 2;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_NORM, GGML_OP_MUL, GGML_OP_ADD }, {})) {
        ggml_cuda_op_norm(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2]);
        return 2;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_NORM, GGML_OP_MUL }, {})) {
        ggml_cuda_op_norm(*cuda_ctx, node, cgraph->nodes[i + 1]);
        return 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ADD }, {})) {
        ggml_cuda_op_rms_norm_fused_add(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2]);
        return 2;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL }, {})) {
        ggml_cuda_op_rms_norm_fused(*cuda_ctx, node, cgraph->nodes[i + 1]);
        return 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_SCALE }, {})) {
        ggml_cuda_op_rms_norm_scale_fused(*cuda_ctx, node, cgraph->nodes[i + 1]);
        return 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_SSM_CONV, GGML_OP_ADD, GGML_OP_UNARY }, { GGML_UNARY_OP_SILU })) {
        ggml_cuda_op_ssm_conv(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2]);
        return 2;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_SSM_CONV, GGML_OP_UNARY }, { GGML_UNARY_OP_SILU })) {
        ggml_cuda_op_ssm_conv(*cuda_ctx, node, /*bias_add_node=*/ nullptr, cgraph->nodes[i + 1]);
        return 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_MUL }, { GGML_UNARY_OP_SILU }) ||
        ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_MUL }, { GGML_UNARY_OP_SIGMOID }) ||
        ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_MUL }, { GGML_UNARY_OP_SOFTPLUS })) {
        ggml_cuda_op_unary_mul(*cuda_ctx, node, cgraph->nodes[i + 1]);
        return 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_SQR }, { GGML_UNARY_OP_RELU })) {
        ggml_cuda_op_relu_sqr(*cuda_ctx, node, cgraph->nodes[i + 1]);
        return 1;
    }

    if (node->op == GGML_OP_MUL) {
        if (int n = ggml_cuda_try_fuse_hc_weights(cuda_ctx, cgraph, i)) {
            return n;
        }
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST }, { GGML_UNARY_OP_SIGMOID })) {
        ggml_cuda_op_dsv4_hc_post(*cuda_ctx, cgraph->nodes[i + 3], node, cgraph->nodes[i + 2]);
        return 3;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST }, { GGML_UNARY_OP_SIGMOID })) {
        ggml_cuda_op_dsv4_hc_post(*cuda_ctx, cgraph->nodes[i + 2], nullptr, cgraph->nodes[i + 1]);
        return 2;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE }, { GGML_UNARY_OP_TANH })) {
        ggml_cuda_op_softcap(*cuda_ctx, cgraph->nodes[i + 2], node);
        return 2;
    }

    return 0;
}

void ggml_cuda_fusion_add_alloc_deps(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, ggml_backend_graph_optimize_params * params) {
    auto add_alloc_deps = [&](size_t start, size_t last_node) {

        for (size_t i = start; i < last_node; ++i) {
            params->add_alloc_dep(params->user_data, cgraph->nodes[i], cgraph->nodes[last_node]);

            for (int j = 0; j < GGML_MAX_SRC; ++j) {
                if (cgraph->nodes[i]->src[j]) {
                    params->add_alloc_dep(params->user_data, cgraph->nodes[i]->src[j], cgraph->nodes[last_node]);
                }
            }
        }
    };

    ggml_cuda_set_device(cuda_ctx->device);
    ggml_cuda_gdn_prep_group(cuda_ctx->device, cgraph, params);
    std::unordered_set<const ggml_tensor *> fixed_order_nodes;
    for (int j = 0; j < cgraph->n_nodes; ++j) {
        if (cgraph->nodes[j]->op != GGML_OP_GATED_DELTA_NET) {
            continue;
        }
        const int first = ggml_cuda_gdn_prep_first(cuda_ctx->device, cgraph, j);
        for (int k = first; first >= 0 && k <= j; ++k) {
            fixed_order_nodes.insert(cgraph->nodes[k]);
        }
    }
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        if (fixed_order_nodes.count(cgraph->nodes[i]) != 0) {
            continue;
        }
        ggml_cuda_gather_ssm_conv_state(cgraph, i, params);
        ggml_cuda_gather_gdn_prologue(cgraph, i, params);
    }
    for (int i = 0; i + 5 < cgraph->n_nodes; ++i) {
        if (cgraph->nodes[i]->op != GGML_OP_MUL_MAT_ID) {
            continue;
        }
        for (int j = i + 3; j + 2 < cgraph->n_nodes; ++j) {
            if (cgraph->nodes[j]->op == GGML_OP_MUL_MAT_ID && cgraph->nodes[j + 1]->op == GGML_OP_MUL_MAT_ID) {
                break;
            }
            if (cgraph->nodes[j]->op != GGML_OP_MUL_MAT || !ggml_cuda_match_shared_expert(cgraph, i, j)) {
                continue;
            }
            // Group both outputs before allocation so the shared result cannot alias intervening nodes.
            std::rotate(cgraph->nodes + i + 3, cgraph->nodes + j, cgraph->nodes + j + 3);
            ggml_tensor * up = cgraph->nodes[i + 2]->src[1];
            params->add_alloc_dep(params->user_data, up->src[1], cgraph->nodes[i + 5]);
            params->add_alloc_dep(params->user_data, up->src[2], cgraph->nodes[i + 5]);
            i += 5;
            break;
        }
    }
    std::unordered_map<const ggml_tensor *, ggml_cuda_moe_weighted_reduction_match> mwr_by_dst;
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        ggml_cuda_ple_gate_norm_match ple_gn;
        if (ggml_cuda_match_ple_gate_norm(cgraph, i, cuda_ctx->device, ple_gn)) {
            add_alloc_deps(i, i + 15);
            i += 15;
            continue;
        }

        ggml_cuda_ple_conv_match ple_cv;
        if (ggml_cuda_match_ple_conv(cgraph, i, ple_cv)) {
            add_alloc_deps(i, i + 17);
            i += 17;
            continue;
        }

        int g0 = 0;
        if (const int ng = ggml_cuda_match_add_hc_post(cgraph, i, false, g0)) {
            add_alloc_deps(i, g0 + ng);
            const ggml_tensor * add = cgraph->nodes[i];
            for (int s = 0; s < 2; ++s) {
                const auto it = mwr_by_dst.find(add->src[s]);
                if (it != mwr_by_dst.end()) {
                    ggml_tensor * post = cgraph->nodes[g0 + ng];
                    params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(it->second.experts), post);
                    params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(it->second.weights), post);
                    if (it->second.expert_scale != nullptr) {
                        params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(it->second.expert_scale), post);
                    }
                }
            }
            i = g0 + ng;
            continue;
        }

        ggml_cuda_fwht_sigmoid_mul_match fwht_sm;
        if (const int n = ggml_cuda_match_fwht_sigmoid_mul(cgraph, i, fwht_sm)) {
            add_alloc_deps(i, i + n - 1);
            i += n - 1;
            continue;
        }

        // Keep the inputs of the fused gate/up/GLU MMQ kernel alive until the GLU so that they cannot alias its output (under op offload the weights are buffer copies).
        if (i + 2 < cgraph->n_nodes && cgraph->nodes[i + 2]->op == GGML_OP_GLU) {
            ggml_tensor * glu  = cgraph->nodes[i + 2];
            ggml_tensor * gate = glu->src[0];
            ggml_tensor * up   = glu->src[1];
            const bool ok = (gate == cgraph->nodes[i] && up == cgraph->nodes[i + 1]) || (gate == cgraph->nodes[i + 1] && up == cgraph->nodes[i]);
            if (ok && ggml_cuda_mul_mat_q_fusion_matches(up, gate, glu, cuda_ctx->device)) {
                add_alloc_deps(i, i + 2);
                i += 2;
                continue;
            }
        }

        // Keep the inputs of the fused depth mix alive until its output so that they cannot alias it.
        ggml_cuda_depth_mix_match depth_mix;
        if (const int n = ggml_cuda_match_depth_mix(cgraph, i, depth_mix)) {
            for (const ggml_tensor * t : { depth_mix.stack, depth_mix.cur, depth_mix.query }) {
                params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(t), depth_mix.dst);
            }
            i += n - 1;
            continue;
        }

        ggml_cuda_moe_weighted_reduction_match match;
        if (ggml_cuda_match_moe_weighted_reduction(cgraph, i, match)) {
            mwr_by_dst[match.dst] = match;
            params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(match.experts), match.dst);
            params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(match.weights), match.dst);
            if (match.expert_scale != nullptr) {
                params->add_alloc_dep(
                    params->user_data, const_cast<ggml_tensor *>(match.expert_scale), match.dst);
            }
            i += match.node_count - 1;
        }

        if (cgraph->nodes[i]->op == GGML_OP_UNARY || cgraph->nodes[i]->op == GGML_OP_SOFT_MAX ||
                cgraph->nodes[i]->op == GGML_OP_ARGSORT) {
            ggml_cuda_topk_moe_args args;
            const bool              can_fuse = ggml_cuda_topk_moe_fusion(cgraph, i, args);
            std::vector<ggml_op>    ops;
            ops.reserve(13);  // max ops; avoids gcc -Wstringop-overflow false positive

            const ggml_tensor * node = cgraph->nodes[i];

            if (can_fuse) {
                const ggml_tensor * logits  = node->src[0];
                ggml_tensor *       weights = nullptr;
                ggml_tensor *       ids     = nullptr;

                if (!args.delayed_softmax) {
                    int out_nodes[2];  // nodes which can't be elided

                    if (args.sigmoid) {
                        ops.insert(ops.end(), { GGML_OP_UNARY });
                    } else if (args.sqrt_softplus) {
                        ops.insert(ops.end(), { GGML_OP_UNARY, GGML_OP_SQRT });
                    } else {
                        ops.insert(ops.end(), { GGML_OP_SOFT_MAX });
                    }
                    const int i_probs = i + (int) ops.size() - 1;  // last node of the gating activation

                    if (args.prob_bias) {
                        ops.insert(ops.end(), { GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW,
                                                GGML_OP_GET_ROWS });
                        out_nodes[0] = i_probs + 4;
                    } else {
                        ops.insert(ops.end(), { GGML_OP_RESHAPE, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS });
                        out_nodes[0] = i_probs + 3;
                    }
                    ids = cgraph->nodes[out_nodes[0]];

                    if (args.norm) {
                        ops.insert(ops.end(), { GGML_OP_RESHAPE, GGML_OP_SUM_ROWS,
                                                args.norm_bias ? GGML_OP_SCALE : GGML_OP_CLAMP, GGML_OP_DIV,
                                                GGML_OP_RESHAPE });
                    }
                    if (args.scale) {
                        ops.insert(ops.end(), { GGML_OP_SCALE });
                    }

                    weights      = cgraph->nodes[i + ops.size() - 1];
                    out_nodes[1] = i + ops.size() - 1;

                    if (ggml_can_fuse_subgraph(cgraph, i, ops.size(), ops.data(), out_nodes, 2) &&
                            ggml_cuda_should_use_topk_moe(node, logits, weights, ids)) {

                        add_alloc_deps(i, i + ops.size());
                        i += ops.size() - 1;
                    }
                }
            }
        }
    }
}

// [TAG_CONVERT_SCRATCH]
// the producer of src1: src1 itself or the source of a view/reshape of all of it
static const ggml_tensor * ggml_cuda_convert_producer(const ggml_tensor * src1) {
    if ((src1->op == GGML_OP_VIEW || src1->op == GGML_OP_RESHAPE) && src1->view_src != nullptr && src1->view_offs == 0) {
        return src1->view_src;
    }
    return src1;
}

const void * ggml_cuda_convert_lookup(const ggml_backend_cuda_context & ctx, const ggml_tensor * src1, const ggml_type type) {
    if (ctx.curr_stream_no != 0 || !ggml_is_contiguous(src1)) {
        return nullptr;
    }

    const ggml_tensor * producer = ggml_cuda_convert_producer(src1);
    const ggml_tensor * scratch  = ggml_cuda_convert_scratch(producer);
    if (scratch == nullptr || producer->type != src1->type || producer->data != src1->data ||
            ggml_nelements(producer) != ggml_nelements(src1) || producer->ne[0] != src1->ne[0]) {
        return nullptr;
    }

    // written in the current graph_compute call, for all rows of src1
    if (ggml_get_op_params_i32(scratch, GGML_CUDA_CONVERT_PARAM_NROWS) != ggml_nrows(src1) ||
            ggml_get_op_params_i32(scratch, GGML_CUDA_CONVERT_PARAM_TYPE) != type) {
        return nullptr;
    }

    return scratch->data;
}

// A fused kernel at node j can write the dst of later nodes (bias, GLU, shared expert) while it reads src1.
// Keep the scratch alive over the nodes that depend on j, so those dsts do not overlap it.
static int ggml_cuda_convert_chain_end(const ggml_cgraph * cgraph, int j) {
    constexpr int horizon = 8;

    const ggml_tensor * chain[horizon + 1] = { cgraph->nodes[j] };
    int n_chain = 1;
    int end     = j;

    for (int k = j + 1; k < cgraph->n_nodes && k <= j + horizon; ++k) {
        const ggml_tensor * node = cgraph->nodes[k];
        bool depends = false;
        for (int s = 0; s < GGML_MAX_SRC && !depends; ++s) {
            for (int c = 0; c < n_chain && !depends; ++c) {
                depends = node->src[s] != nullptr && (node->src[s] == chain[c] || node->src[s]->view_src == chain[c]);
            }
        }
        if (depends) {
            chain[n_chain++] = node;
            end = k;
        }
    }

    return end;
}

void ggml_cuda_convert_add_scratch(ggml_cgraph * cgraph, ggml_backend_graph_optimize_params * params) {
    static const bool enabled = [] {
        const char * env = getenv("GGML_CUDA_CONVERT_SCRATCH");
        return env == nullptr || atoi(env) != 0;
    }();

    // producers: the MUL of a fused RMS_NORM -> MUL, it writes q8_1 rows for MMVQ
    struct producer_info {
        int norm; // the RMS_NORM, the MUL is norm + 1
        int last; // the last node that may read the converted rows, -1 if none
    };
    std::unordered_map<const ggml_tensor *, producer_info> producers;

    for (int i = 0; i + 1 < cgraph->n_nodes; ++i) {
        ggml_tensor * node = cgraph->nodes[i];
        ggml_tensor * mul  = cgraph->nodes[i + 1];
        if (node->op != GGML_OP_RMS_NORM || mul->op != GGML_OP_MUL || (mul->src[0] != node && mul->src[1] != node)) {
            continue;
        }
        // a link left from an earlier split of the same graph
        mul->extra = nullptr;

        // only checks that do not depend on the batch size, the norm kernel checks the rest
        const int64_t ne0 = mul->ne[0];
        if (!enabled || (mul->type != GGML_TYPE_F32 && mul->type != GGML_TYPE_BF16) || ne0 % QK8_1 != 0 || ne0 > 4*4096) {
            continue;
        }
        producers[mul] = { i, -1 };
    }

    if (producers.empty()) {
        return;
    }

    for (int j = 0; j < cgraph->n_nodes; ++j) {
        const ggml_tensor * node = cgraph->nodes[j];
        if (node->op != GGML_OP_MUL_MAT && node->op != GGML_OP_MUL_MAT_ID) {
            continue;
        }
        const ggml_tensor * src0 = node->src[0];
        const ggml_tensor * src1 = node->src[1];
        if (!ggml_is_quantized(src0->type) || !ggml_is_contiguous(src1)) {
            continue;
        }
        auto it = producers.find(ggml_cuda_convert_producer(src1));
        if (it != producers.end() && j > it->second.norm + 1 && it->first->ne[0] == src1->ne[0]) {
            it->second.last = std::max(it->second.last, ggml_cuda_convert_chain_end(cgraph, j));
        }
    }

    for (auto & [producer, info] : producers) {
        if (info.last < 0) {
            continue;
        }
        // sized for the largest MMVQ batch, so the size does not depend on the batch size
        const int64_t ne0_padded = GGML_PAD(producer->ne[0], MATRIX_ROW_PADDING);
        const size_t  nbytes     = (size_t) MMVQ_MAX_BATCH_SIZE * ne0_padded/QK8_1 * sizeof(block_q8_1);
        ggml_tensor * scratch = params->add_scratch(params->user_data, nbytes, cgraph->nodes[info.norm], cgraph->nodes[info.last]);
        const_cast<ggml_tensor *>(producer)->extra = scratch;
        scratch->extra = const_cast<ggml_tensor *>(producer);
    }
}

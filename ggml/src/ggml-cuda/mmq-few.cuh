#pragma once

#include "common-context.cuh"

#include "mm.cuh"

// ids != nullptr: MUL_MAT_ID. dst is the MUL_MAT or MUL_MAT_ID node, it holds the src1 precision requested by the graph.
bool ggml_cuda_should_use_mmq_few(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, const ggml_tensor * dst, int cc);

// The src1 cache layout and size of the q8_1 src1 that ggml_cuda_mul_mat_q_few quantizes for a MUL_MAT, -1 if it does not use the cache.
int ggml_cuda_mmq_few_src1_cache_layout(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst, int cc, size_t * nbytes);

// The gate/up MUL_MATs of a GLU that ggml_cuda_mul_mat_q_few computes in one kernel; the caller checks ggml_cuda_mul_mat_q_fusion_matches.
bool ggml_cuda_should_fuse_mul_mat_q_few(const ggml_tensor * up, const ggml_tensor * gate, int cc);

// fusion: the gate src0 and glu of a fused gate/up/GLU, or only the scalar weight scale of an NVFP4 or F8_E4M3 src0 (x_scale) and the requested src1 precision of the MUL_MAT, applied in the write-back.
void ggml_cuda_mul_mat_q_few(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst,
        const ggml_cuda_mm_fusion_args_host * fusion = nullptr);

#pragma once

#include "common-context.cuh"

#include "mm.cuh"

// ids != nullptr: MUL_MAT_ID. dst is the MUL_MAT or MUL_MAT_ID node, it holds the src1 precision requested by the graph.
bool ggml_cuda_should_use_mmq_few(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, const ggml_tensor * dst, int cc);

// -1 if ggml_cuda_mul_mat_q_few does not use the src1 cache for the MUL_MAT.
int ggml_cuda_mmq_few_src1_cache_layout(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst, int cc, size_t * nbytes);

// The caller checks ggml_cuda_mul_mat_q_fusion_matches.
bool ggml_cuda_should_fuse_mul_mat_q_few(const ggml_tensor * up, const ggml_tensor * gate, int cc);

void ggml_cuda_mul_mat_q_few(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst,
        const ggml_cuda_mm_fusion_args_host * fusion = nullptr);

#pragma once

#include "common-context.cuh"
#include "common-math.cuh"
#include "common-reduce.cuh"
#include "quantize-types.cuh"

#include <cstdint>

#define CUDA_QUANTIZE_BLOCK_SIZE     256
#define CUDA_QUANTIZE_BLOCK_SIZE_MMQ 128

static_assert(MATRIX_ROW_PADDING %    CUDA_QUANTIZE_BLOCK_SIZE      == 0, "Risk of out-of-bounds access.");
static_assert(MATRIX_ROW_PADDING % (4*CUDA_QUANTIZE_BLOCK_SIZE_MMQ) == 0, "Risk of out-of-bounds access.");

// x holds the src1 values, type_src1 is GGML_TYPE_F32 or GGML_TYPE_BF16

void quantize_row_q8_1_cuda(
        const void * x, ggml_type type_src1, void * vy,
        int64_t ne00, int64_t s01, int64_t s02, int64_t s03,
        int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3, cudaStream_t stream);

void quantize_mmq_q8_1_cuda(
        const void * x, ggml_type type_src1, const int32_t * ids, void * vy,
        ggml_type type_src0, int64_t ne00, int64_t s01, int64_t s02, int64_t s03,
        int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3, cudaStream_t stream);

// src1 of the few-row MMQ in the layout of the MMA fragments. Per channel, 256 values and group of MMQ_FEW_NCOLS columns:
//   qs: int4[4][32], [j][lane] holds the B fragments of sub-blocks 2j and 2j+1 of lane (g, t): the values [4t, 4t + 4) and [16 + 4t, 16 + 4t + 4) of column g.
//   ds: int4[4][4], [t][j] holds d (D4, float) or (d, sum) (DS4, half2) of the columns 2t and 2t+1 for sub-block 2j, then 2j+1.
// The column groups of a unit are adjacent, columns beyond ne1 are zero.
static constexpr int MMQ_FEW_NCOLS     = 8; // src1 columns per column group
static constexpr int MMQ_FEW_Q8_1_INT4 = 4*WARP_SIZE + 4*4; // int4 per 256 values and column group
static constexpr int MMQ_FEW_WMMA_NCOLS     = 16; // see quantize_mmq_few_wmma_q8_1_cuda
static constexpr int MMQ_FEW_WMMA_Q8_1_INT4 = 8*16*2 + 8*2*2;

// HIP char4 can contain unsigned plain char. Q8_1 codes must be signed.
struct alignas(4) mmq_i8x4 { int8_t x, y, z, w; };
static_assert(sizeof(mmq_i8x4) == 4);

// Stores the 4 values xi of a thread, values [iu, iu + 4) of column g in a unit of 256 values, in the column group yg of the unit, see quantize.cuh for the layouts.
template <mmq_q8_1_ds_layout ds_layout, bool wmma>
static __device__ __forceinline__ void quantize_mmq_few_store(const float4 xi, int4 * yg, const int iu, const int g) {
    // the 32 values of a sub-block are held by 8 threads
    float amax = fmaxf(fmaxf(fabsf(xi.x), fabsf(xi.y)), fmaxf(fabsf(xi.z), fabsf(xi.w)));
    amax = warp_reduce_max<8>(amax);

    const float d_inv = amax == 0.0f ? 0.0f : 127.0f / amax;
    mmq_i8x4 q;
    q.x = roundf(xi.x*d_inv);
    q.y = roundf(xi.y*d_inv);
    q.z = roundf(xi.z*d_inv);
    q.w = roundf(xi.w*d_inv);
    const float d = amax == 0.0f ? 0.0f : 1.0f / d_inv;

    [[maybe_unused]] float sum = 0.0f;
    if constexpr (ds_layout != MMQ_Q8_1_DS_LAYOUT_D4) {
        sum = d*warp_reduce_sum<8, true>(q.x + q.y + q.z + q.w);
    }

    const int s = iu / QK8_1; // sub-block
    const int k = iu % QK8_1; // first value in sub-block

    if constexpr (wmma) {
        ggml_cuda_memcpy_1<4>((int *) yg + (s*MMQ_FEW_WMMA_NCOLS + g)*8 + k/4, &q);
        if (k == 0) {
            int * ds = (int *) (yg + 8*MMQ_FEW_WMMA_NCOLS*2) + (s*2 + g % 2)*8 + g/2;
            if constexpr (ds_layout == MMQ_Q8_1_DS_LAYOUT_D4) {
                *(float *) ds = d;
            } else {
                *(half2 *) ds = make_half2(d, sum);
            }
        }
        return;
    }

    ggml_cuda_memcpy_1<4>((int *) (yg + (s/2)*WARP_SIZE + 4*g + (k % 16)/4) + 2*(s % 2) + k/16, &q);
    if (k == 0) {
        int4 * ds = yg + 4*WARP_SIZE + 4*(g/2) + s/2;
        if constexpr (ds_layout == MMQ_Q8_1_DS_LAYOUT_D4) {
            ((float *) ds)[2*(s % 2) + g % 2] = d;
        } else {
            ((half2 *) ds)[2*(s % 2) + g % 2] = make_half2(d, sum);
        }
    }
}

// nvfp4_order: the value order of block_nvfp4 within 16 values, see quantize_mmq_few_q8_1.
void quantize_mmq_few_q8_1_cuda(
        const void * x, ggml_type type_src1, void * vy, mmq_q8_1_ds_layout ds_layout, bool nvfp4_order, int64_t ne00, int64_t s01, int64_t s02, int64_t s03,
        int64_t ne1, int64_t ne2, int64_t ne3, cudaStream_t stream);

// src1 of the few-row MMQ for NVFP4 src0 with 4-bit src1 (Blackwell), quantized like quantize_mmq_nvfp4: a float scale per column, E2M1 values with a UE4M3 scale per 16 values.
// A 64 value block has the block_nvfp4 layout: 8 ints of packed values and an int of 4 scales. The values of int i are k = 8i .. 8i + 7 of the m16n8k64 MMA.
// Per channel, 256 values and column group:
//   qs: int4[2][32], [h][lane] holds the B fragments of the blocks 2h and 2h+1 of lane (g, t): ints t and t + 4 of column g.
//   sc: int4[8], [g] holds the scales of the 4 blocks of column g.
// The column scales are a float array per channel, ne1 padded to a multiple of MMQ_FEW_NCOLS.
static constexpr int MMQ_FEW_FP4_INT4 = 2*WARP_SIZE + MMQ_FEW_NCOLS; // int4 per 256 values and column group

void quantize_mmq_few_nvfp4_cuda(
        const void * x, ggml_type type_src1, void * vy, float * y_scale, int64_t ne00, int64_t s01, int64_t s02, int64_t s03,
        int64_t ne1, int64_t ne2, int64_t ne3, cudaStream_t stream);

// src1 of the few-row MMQ for F8_E4M3 src0 (FP16 m16n8k16 MMA): FP16 values with a power of 2 scale per 256 values and column.
// In a block of 64 values lane (g, t) takes the values [16t, 16t + 16), so that the src0 bytes of a lane are contiguous.
// Value 16t + 4j + i is k = 2t + i (i < 2) or k = 2t + 8 + i - 2 (i >= 2) of MMA j of the block.
// Per channel, 256 values and column group:
//   h: int4[8][32], [2b + q][lane] holds the values 16t + 8q + [0, 8) of block b of column g, divided by the scale.
//   d: int4[2], the scales of the 8 columns as float.
static constexpr int MMQ_FEW_F16_INT4 = 8*WARP_SIZE + 2; // int4 per 256 values and column group

void quantize_mmq_few_f16_cuda(
        const void * x, ggml_type type_src1, void * vy, int64_t ne00, int64_t s01, int64_t s02, int64_t s03,
        int64_t ne1, int64_t ne2, int64_t ne3, cudaStream_t stream);

// The src1 cache layouts of the q8_1 copies that producers write, see ggml_cuda_src1_cache_get.
enum ggml_cuda_q8_1_layout {
    GGML_CUDA_Q8_1_MMVQ        = 0,  // block_q8_1 rows of GGML_PAD(ne10, MATRIX_ROW_PADDING) values, as quantize_row_q8_1_cuda writes them
    GGML_CUDA_Q8_1_MMQ_FEW_D4  = 16, // few-row MMQ, MMQ_Q8_1_DS_LAYOUT_D4
    GGML_CUDA_Q8_1_MMQ_FEW_DS4 = 18, // few-row MMQ, MMQ_Q8_1_DS_LAYOUT_DS4
};

static constexpr unsigned ggml_cuda_q8_1_layout_bit(const int layout) {
    return layout == GGML_CUDA_Q8_1_MMVQ ? 1u : layout == GGML_CUDA_Q8_1_MMQ_FEW_D4 ? 2u : layout == GGML_CUDA_Q8_1_MMQ_FEW_DS4 ? 4u : 0u;
}

// The q8_1 copy of t that the kernel producing t writes for a MUL_MAT among the nodes of cgraph from i0 on that reads t.
// layouts: the ggml_cuda_q8_1_layout_bit of the layouts the producer can write.
// view_ne0: if > 0, the MUL_MAT may also read t through a contiguous view with rows of view_ne0 values.
// nullptr if there is none, else the buffer, registered for the src1 cache of all streams, and *layout.
void * ggml_cuda_q8_1_prefill(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i0, const ggml_tensor * t, unsigned layouts, int * layout,
    int64_t view_ne0 = 0);

// Lane iqs of a warp holds value iqs of the q8_1 block y, stored as quantize_q8_1 stores it.
static __device__ __forceinline__ void quantize_q8_1_store(const float xi, block_q8_1 * y, const int iqs) {
    float amax = fabsf(xi);
    amax = warp_reduce_max<QK8_1>(amax);

    const float  d = amax / 127.0f;
    const int8_t q = amax == 0.0f ? 0 : roundf(xi / d);

    const int sum = warp_reduce_sum<QK8_1, true>((int) q);

    y->qs[iqs] = q;

    if (iqs > 0) {
        return;
    }

    y->ds = make_half2(d, d * sum);
}

// MUL_MAT_ID: a pair is an expert and one column group of up to MMQ_FEW_NCOLS of its (token, slot) entries. The src1 of pair p is channel p above, its columns past the entries are not written.
// A pair is MMQ_FEW_PAIR_INTS ints: expert, number of entries (0 for an unused pair), then the entries token*n_expert_used + slot.
static constexpr int MMQ_FEW_PAIR_INTS = 2 + MMQ_FEW_NCOLS;

// Up to MMQ_FEW_ID_HASH_MAX_ENTRIES entries the quantize kernel counts the entries per expert in a hash table, a slot holds (expert + 1) << MMQ_FEW_ID_KEY_SHIFT | count.
static constexpr int          MMQ_FEW_ID_HASH_MAX_ENTRIES = 1024;
static constexpr int          MMQ_FEW_ID_KEY_SHIFT        = 12;
static constexpr unsigned int MMQ_FEW_ID_COUNT_MASK       = (1u << MMQ_FEW_ID_KEY_SHIFT) - 1u;
static_assert(MMQ_FEW_ID_HASH_MAX_ENTRIES <= (int) MMQ_FEW_ID_COUNT_MASK, "the entries of an expert must fit in MMQ_FEW_ID_KEY_SHIFT bits");

static inline bool quantize_mmq_few_id_use_hash(const int64_t n_experts, const int64_t n_expert_used, const int64_t n_tokens) {
    return n_tokens > 0 && n_expert_used <= MMQ_FEW_ID_HASH_MAX_ENTRIES / n_tokens &&
        n_experts < (int64_t(1) << (32 - MMQ_FEW_ID_KEY_SHIFT));
}

// The dst rows of the skipped slots (id -1) are zeroed here: dst has the type type_dst, its strides are in units of its values.
void quantize_mmq_few_id_q8_1_cuda(
        const void * x, ggml_type type_src1, const int32_t * ids, void * vy, int * pairs, mmq_q8_1_ds_layout ds_layout, int64_t ne00, int64_t s11, int64_t s12,
        int64_t ne11, int64_t n_experts, int64_t n_expert_used, int64_t n_tokens, int64_t si1, int64_t npairs_max,
        void * dst, int64_t nrows_dst, int64_t stride_channel_dst, int64_t stride_col_dst, ggml_type type_dst, cudaStream_t stream);

// src1 of the few-row MMQ for RDNA3 WMMA, which multiplies 16 src1 columns and needs the same A and B data in both half-warps.
// Per channel, 256 values and group of MMQ_FEW_WMMA_NCOLS columns:
//   qs: int4[8][16][2], [s][m][k] holds the values [16k, 16k + 16) of sub-block s of column m, the A fragments of lanes m and m + 16.
//   ds: int4[8][2][2], [s][h][k] holds d (D4, float) or (d, sum) (DS4, half2) of sub-block s of the columns 2v + h, v = 4k .. 4k + 3.

void quantize_mmq_few_wmma_q8_1_cuda(
        const void * x, ggml_type type_src1, void * vy, mmq_q8_1_ds_layout ds_layout, int64_t ne00, int64_t s01, int64_t s02, int64_t s03,
        int64_t ne1, int64_t ne2, int64_t ne3, cudaStream_t stream);

void quantize_mmq_fp4_cuda(const void *    x,
                             ggml_type       type_src1,
                             const int32_t * ids,
                             void *          vy,
                             float *         scale,
                             ggml_type       type_src0,
                             bool            use_aligned_float8,
                             int64_t         ne00,
                             int64_t         s01,
                             int64_t         s02,
                             int64_t         s03,
                             int64_t         ne0,
                             int64_t         ne1,
                             int64_t         ne2,
                             int64_t         ne3,
                             cudaStream_t    stream);

// quantize each token once and scatter the block to its compact rows (via the inverse map)
void quantize_scatter_mmq_fp4_cuda(const void *    x,
                                   ggml_type       type_src1,
                                   const int32_t * ids_src1_inv,
                                   void *          vy,
                                   float *         scale,
                                   ggml_type       type_src0,
                                   bool            use_aligned_float8,
                                   int64_t         ne00,
                                   int64_t         stride_token,
                                   int64_t         ne0,
                                   int64_t         n_tokens,
                                   int64_t         nrows_dst,
                                   int             n_expert_used,
                                   cudaStream_t    stream);

void quantize_scatter_mmq_q8_1_cuda(const void *    x,
                                    ggml_type       type_src1,
                                    const int32_t * ids_src1_inv,
                                    void *          vy,
                                    ggml_type       type_src0,
                                    int64_t         ne00,
                                    int64_t         stride_token,
                                    int64_t         ne0,
                                    int64_t         n_tokens,
                                    int64_t         nrows_dst,
                                    int             n_expert_used,
                                    cudaStream_t    stream);

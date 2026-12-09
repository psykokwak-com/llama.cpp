#include "common-context.cuh"
#include "common-launch.cuh"
#include "common-reduce.cuh"
#include "top-k-mask.cuh"
#include "convert.cuh"
#include "fattn.cuh"

#define CUDA_TOP_K_MASK_BLOCK_SIZE 512

// one block per row: fill the row with -inf, then copy the mask cells of the live picks and the extra cells
template <typename T>
static __global__ void top_k_mask_kernel(
        const T * mask, const int32_t * top_k, const float * score, const int32_t * blocks, const int32_t * extra, T * dst,
        const int64_t n_kv, const int64_t ne1, const int64_t ne2,
        const int64_t m1, const int64_t m2, const int64_t m3,
        const int64_t n_top, const int64_t n_pick, const int64_t n_blk, const int64_t n_extra,
        const int64_t sm1, const int64_t sm2, const int64_t sm3,
        const int64_t sd1, const int64_t sd2, const int64_t sd3,
        const int64_t sk0, const int64_t sk1, const int64_t sk2, const int64_t sk3,
        const int64_t ss0, const int64_t ss1, const int64_t ss2, const int64_t ss3,
        const int64_t sb0, const int64_t sb1,
        const int64_t se0, const int64_t se1, const int64_t se2, const int64_t se3,
        const bool vec) {
    ggml_cuda_pdl_lc();

    const int64_t ir = blockIdx.x;
    constexpr int64_t nv16 = sizeof(int4)/sizeof(T);
    const int64_t n_unit = vec ? nv16 : 1;
    const int64_t c0 = n_unit*((int64_t) blockIdx.y*(n_kv/n_unit)/gridDim.y);
    const int64_t c1 = blockIdx.y + 1 == gridDim.y ? n_kv : n_unit*((int64_t) (blockIdx.y + 1)*(n_kv/n_unit)/gridDim.y);
    const int64_t i1 = ir % ne1;
    const int64_t i2 = (ir / ne1) % ne2;
    const int64_t i3 = ir / (ne1*ne2);

    const T       * mask_row  = mask  + (i1 % m1)*sm1 + (i2 % m2)*sm2 + (i3 % m3)*sm3;
    T             * dst_row   = dst   + i1*sd1 + i2*sd2 + i3*sd3;
    const int32_t * top_k_row = top_k + i1*sk1 + i2*sk2 + i3*sk3;

    ggml_cuda_pdl_sync();

    const T ninf = ggml_cuda_cast<T>(-INFINITY);
    if (vec) {
        constexpr int nv = sizeof(int4)/sizeof(T);
        T fill[nv];
#pragma unroll
        for (int j = 0; j < nv; ++j) {
            fill[j] = ninf;
        }
        const int4 fill4 = *(const int4 *) fill;
        for (int64_t i = c0/nv + threadIdx.x; i < c1/nv; i += blockDim.x) {
            ((int4 *) dst_row)[i] = fill4;
        }
    } else {
        for (int64_t i = c0 + threadIdx.x; i < c1; i += blockDim.x) {
            dst_row[i] = ninf;
        }
    }

    __syncthreads();

    // one thread per pick or extra cell; cells kept twice get the same value
    for (int64_t i = threadIdx.x; i < n_top + n_extra; i += blockDim.x) {
        if (i >= n_top) {
            const int32_t c = extra[(i - n_top)*se0 + i1*se1 + i2*se2 + i3*se3];
            if (c >= c0 && c < c1) {
                dst_row[c] = mask_row[c];
            }
            continue;
        }

        const int32_t p = top_k_row[i*sk0];
        if (p < 0 || p >= n_pick) {
            continue;
        }
        constexpr int n_blk_max = 8;
        int32_t cells[n_blk_max];
        if (blocks && n_blk <= n_blk_max) {
#pragma unroll
            for (int k = 0; k < n_blk_max; ++k) {
                cells[k] = k < n_blk ? blocks[k*sb0 + p*sb1] : -1;
            }
        }
        if (score && !(score[p*ss0 + i1*ss1 + i2*ss2 + i3*ss3] > -INFINITY)) {
            continue;
        }
        if (!blocks) {
            if (p >= c0 && p < c1) {
                dst_row[p] = mask_row[p];
            }
            continue;
        }
        if (n_blk <= n_blk_max) {
#pragma unroll
            for (int k = 0; k < n_blk_max; ++k) {
                const int32_t c = cells[k];
                if (c >= c0 && c < c1) {
                    dst_row[c] = mask_row[c];
                }
            }
            continue;
        }
        for (int64_t k = 0; k < n_blk; ++k) {
            const int32_t c = blocks[k*sb0 + p*sb1];
            if (c >= c0 && c < c1) {
                dst_row[c] = mask_row[c];
            }
        }
    }
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
static constexpr int top_k_mask_scatter_bs     = 32;
static constexpr int top_k_mask_compact_nwarps = 16; // 16 words (512 KV cols) per CTA, 1 word per warp

template <bool overlap_prev>
static __global__ void top_k_mask_fill_ninf_kernel(
        half * __restrict__ dst,
        uint32_t * __restrict__ bmp_and_cc,
        int32_t * __restrict__ indices,
        const int64_t vec_per_row,
        const int64_t sd1_vec,
        const int64_t n_zero_words,
        const int64_t n_idx_total) {
    if constexpr (!overlap_prev) {
        ggml_cuda_pdl_sync();
    }

    const half ninf = ggml_cuda_cast<half>(-INFINITY);
    half fill[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        fill[j] = ninf;
    }
    const int4 fill4 = *(const int4 *) fill;
    int4 * dst_row = ((int4 *) dst) + (int64_t) blockIdx.y * sd1_vec;
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < vec_per_row; i += (int64_t) gridDim.x * blockDim.x) {
        dst_row[i] = fill4;
    }

    const int64_t flat_tid    = ((int64_t) blockIdx.y * gridDim.x + blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t flat_stride = (int64_t) gridDim.x * gridDim.y * blockDim.x;
    for (int64_t i = flat_tid; i < n_zero_words; i += flat_stride) {
        bmp_and_cc[i] = 0u;
    }
    for (int64_t i = flat_tid; i < n_idx_total; i += flat_stride) {
        indices[i] = -1;
    }

    if constexpr (overlap_prev) {
        ggml_cuda_pdl_sync();
    }
    __syncthreads();
    ggml_cuda_pdl_lc();
}

static __device__ __forceinline__ void top_k_mask_bmp_set(
        uint32_t * bmp, int32_t * chunk_counts, const int32_t w, const uint32_t mask) {
    const uint32_t old   = atomicOr(&bmp[w], mask);
    const uint32_t newly = mask & ~old;
    if (newly != 0u) {
        atomicAdd(&chunk_counts[w >> 4], __popc(newly));
    }
}

static __global__ void top_k_mask_scatter_bmp_kernel(
        const half * __restrict__ mask, const int32_t * __restrict__ top_k, const float * __restrict__ score,
        const int32_t * __restrict__ blocks, const int32_t * __restrict__ extra,
        half * __restrict__ dst, uint32_t * __restrict__ bmp_ptr, int32_t * __restrict__ chunk_counts_ptr,
        const int64_t n_kv, const int32_t n_queries, const int32_t ncols1, const int32_t n_groups,
        const int32_t n_words, const int32_t n_chunks,
        const int64_t m1, const int64_t n_top, const int64_t n_pick, const int64_t n_blk, const int64_t n_extra,
        const int64_t sm1, const int64_t sd1,
        const int64_t sk0, const int64_t sk1,
        const int64_t ss0, const int64_t ss1,
        const int64_t sb0, const int64_t sb1,
        const int64_t se0, const int64_t se1) {
    ggml_cuda_pdl_lc();
    ggml_cuda_pdl_sync();

    const int64_t i  = (int64_t) blockIdx.x * top_k_mask_scatter_bs + threadIdx.x;
    const int64_t ir = blockIdx.y;
    if (i >= n_top + n_extra) {
        return;
    }

    const int32_t seq          = (int32_t) (ir / n_queries);
    const int32_t q            = (int32_t) (ir - (int64_t) seq * n_queries);
    const int32_t group        = q / ncols1;
    const int64_t list_idx     = (int64_t) seq * n_groups + group;
    uint32_t *    bmp          = bmp_ptr + list_idx * n_words;
    int32_t *     chunk_counts = chunk_counts_ptr + list_idx * n_chunks;
    const half *  mask_row     = mask + (ir % m1) * sm1;
    half *        dst_row      = dst  + ir * sd1;

    if (i >= n_top) {
        const int32_t c = extra[(i - n_top) * se0 + ir * se1];
        if (c >= 0 && c < n_kv) {
            const half val = mask_row[c];
            dst_row[c] = val;
            if ((__half_as_ushort(val) & 0x7C00u) != 0x7C00u) {
                top_k_mask_bmp_set(bmp, chunk_counts, c >> 5, 1u << (c & 31));
            }
        }
        return;
    }

    const int32_t p = top_k[i * sk0 + ir * sk1];
    if (p < 0 || p >= n_pick) {
        return;
    }
    if (blocks && n_blk == 4 && sb0 == 1) {
        // Issue the block cell load alongside the score load to hide L2 latency
        const int32_t * bp = blocks + p * sb1;
        int32_t c0, c1, c2, c3;
        if ((((uintptr_t) bp) & 15u) == 0u) {
            const int4 cs = *(const int4 *) bp;
            c0 = cs.x; c1 = cs.y; c2 = cs.z; c3 = cs.w;
        } else {
            c0 = bp[0]; c1 = bp[1]; c2 = bp[2]; c3 = bp[3];
        }
        if (score && !(score[p * ss0 + ir * ss1] > -INFINITY)) {
            return;
        }
        if (c0 >= 0 && c0 + 3 < n_kv && c1 == c0 + 1 && c2 == c0 + 2 && c3 == c0 + 3 &&
                (c0 & 3) == 0 && (((uintptr_t) mask_row) & 7u) == 0u) {
            const uint64_t v4 = *(const uint64_t *) (mask_row + c0);
            *(uint64_t *) (dst_row + c0) = v4;
            const uint32_t m4 =
                ((((uint32_t) (v4 >>  0) & 0x7C00u) != 0x7C00u) ? 1u : 0u) |
                ((((uint32_t) (v4 >> 16) & 0x7C00u) != 0x7C00u) ? 2u : 0u) |
                ((((uint32_t) (v4 >> 32) & 0x7C00u) != 0x7C00u) ? 4u : 0u) |
                ((((uint32_t) (v4 >> 48) & 0x7C00u) != 0x7C00u) ? 8u : 0u);
            if (m4 != 0u) {
                top_k_mask_bmp_set(bmp, chunk_counts, c0 >> 5, m4 << (c0 & 31));
            }
            return;
        }
    } else if (score && !(score[p * ss0 + ir * ss1] > -INFINITY)) {
        return;
    }
    if (!blocks) {
        if (p < n_kv) {
            const half val = mask_row[p];
            dst_row[p] = val;
            if ((__half_as_ushort(val) & 0x7C00u) != 0x7C00u) {
                top_k_mask_bmp_set(bmp, chunk_counts, p >> 5, 1u << (p & 31));
            }
        }
        return;
    }

    int32_t  prev_w   = -1;
    uint32_t acc_mask = 0u;
    for (int64_t k = 0; k < n_blk; ++k) {
        const int32_t c = blocks[k * sb0 + p * sb1];
        if (c >= 0 && c < n_kv) {
            const half val = mask_row[c];
            dst_row[c] = val;
            if ((__half_as_ushort(val) & 0x7C00u) != 0x7C00u) {
                const int32_t  w   = c >> 5;
                const uint32_t bit = 1u << (c & 31);
                if (w == prev_w) {
                    acc_mask |= bit;
                } else {
                    if (prev_w >= 0) {
                        top_k_mask_bmp_set(bmp, chunk_counts, prev_w, acc_mask);
                    }
                    prev_w   = w;
                    acc_mask = bit;
                }
            }
        }
    }
    if (prev_w >= 0) {
        top_k_mask_bmp_set(bmp, chunk_counts, prev_w, acc_mask);
    }
}

static __global__ void __launch_bounds__(top_k_mask_compact_nwarps * 32, 2) top_k_mask_compact_bmp_kernel(
        const uint32_t * __restrict__ bmp_ptr,
        const int32_t  * __restrict__ chunk_counts_ptr,
        int32_t        * __restrict__ indices_ptr,
        int32_t        * __restrict__ counts_ptr,
        const int32_t n_words,
        const int32_t n_chunks,
        const int32_t n_kv_max) {
    constexpr int NW = top_k_mask_compact_nwarps;
    __shared__ int s_base;
    __shared__ int s_warp[NW];

    const int     ch       = blockIdx.x;
    const int64_t list_idx = (int64_t) blockIdx.z * gridDim.y + blockIdx.y;
    const int     tid      = threadIdx.x;
    const int     warp     = tid >> 5;
    const int     lane     = tid & 31;

    ggml_cuda_pdl_sync();

    const int32_t * chunk_counts = chunk_counts_ptr + list_idx * n_chunks;
    if (warp == 0) {
        int my_before = 0;
        int my_tot    = 0;
        for (int i = lane; i < n_chunks; i += 32) {
            const int c = chunk_counts[i];
            my_tot += c;
            if (i < ch) {
                my_before += c;
            }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            my_before += __shfl_xor_sync(0xffffffff, my_before, o);
            my_tot    += __shfl_xor_sync(0xffffffff, my_tot,    o);
        }
        if (lane == 0) {
            s_base = my_before;
            if (ch == 0) {
                counts_ptr[list_idx] = min(my_tot, n_kv_max);
            }
        }
    }

    const int      w = ch * NW + warp;
    const uint32_t m = w < n_words ? bmp_ptr[list_idx * n_words + w] : 0u;
    if (lane == 0) {
        s_warp[warp] = __popc(m);
    }
    __syncthreads();

    const int base = s_base;
    if (base < n_kv_max && m != 0u) {
        int w_off = lane < warp ? s_warp[lane] : 0;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            w_off += __shfl_xor_sync(0xffffffff, w_off, o);
        }
        if ((m >> lane) & 1u) {
            const int out = base + w_off + __popc(m & ((1u << lane) - 1u));
            if (out < n_kv_max) {
                indices_ptr[list_idx * n_kv_max + out] = (w << 5) + lane;
            }
        }
    }

    __syncthreads();
    ggml_cuda_pdl_lc();
}

static bool top_k_mask_try_compact_f16(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const bool vec) {
    if (!ctx.sparse_mask_cache.enabled || !vec || dst->ne[2] != 1 || dst->ne[3] != 1 ||
            dst->ne[0] < 4096 || ctx.q8_1_registry.cgraph == nullptr) {
        return false;
    }
    const int64_t n_kv     = dst->ne[0];
    const size_t  n_words  = (size_t) ((n_kv + 31) >> 5);
    const size_t  n_chunks = (n_words + top_k_mask_compact_nwarps - 1) / top_k_mask_compact_nwarps;

    const ggml_cgraph * cgraph = ctx.q8_1_registry.cgraph;
    const int           i0     = ctx.q8_1_registry.node + 1;
    const int           i1     = std::min(cgraph->n_nodes, i0 + 512);
    const char *        dlo    = (const char *) dst->data;
    const char *        dhi    = dlo + ggml_nbytes(dst);

    const ggml_tensor * fa       = nullptr;
    int32_t             ncols1   = 0;
    int32_t             n_kv_max = 0;
    for (int j = i0; j < i1; ++j) {
        const ggml_tensor * n = cgraph->nodes[j];
        if (n->op == GGML_OP_FLASH_ATTN_EXT && n->src[3] != nullptr && n->src[3]->data == dst->data) {
            if (ggml_cuda_flash_attn_ext_get_sparse_params(ctx.device, n, &ncols1, &n_kv_max)) {
                fa = n;
            }
            break;
        }
        const bool is_view = n->op == GGML_OP_NONE || n->op == GGML_OP_RESHAPE || n->op == GGML_OP_VIEW ||
            n->op == GGML_OP_PERMUTE || n->op == GGML_OP_TRANSPOSE;
        if (!is_view && n->data != nullptr) {
            const char * nlo = (const char *) n->data;
            const char * nhi = nlo + ggml_nbytes(n);
            if (nlo < dhi && dlo < nhi) {
                break;
            }
        }
    }
    if (fa == nullptr) {
        return false;
    }

    const ggml_tensor * fa_mask   = fa->src[3];
    const int32_t       n_queries = (int32_t) fa->src[0]->ne[1];
    const int32_t       n_seq     = (int32_t) fa_mask->ne[3];
    if (fa_mask->type != GGML_TYPE_F16 || fa_mask->ne[0] != n_kv || fa_mask->ne[2] != 1 ||
            fa_mask->ne[1] != n_queries || dst->ne[1] != (int64_t) n_queries * n_seq ||
            fa_mask->nb[0] != sizeof(half) || fa_mask->nb[1] != dst->nb[1] ||
            (n_seq > 1 && fa_mask->nb[3] != dst->nb[1] * n_queries)) {
        return false;
    }

    const int    n_groups     = (n_queries + ncols1 - 1) / ncols1;
    const size_t n_lists      = (size_t) n_groups * (size_t) n_seq;
    const size_t n_zero_words = n_lists * (n_words + n_chunks);
    uint32_t *   bmp_and_cc   = (uint32_t *) ctx.q8_1_registry.alloc(n_zero_words * sizeof(uint32_t));
    if (bmp_and_cc == nullptr) {
        return false;
    }
    uint32_t * bmp_ptr          = bmp_and_cc;
    int32_t *  chunk_counts_ptr = (int32_t *) (bmp_and_cc + n_lists * n_words);

    int32_t * counts_ptr  = nullptr;
    int32_t * indices_ptr = ctx.sparse_mask_cache.add(ctx.q8_1_registry, dst, n_queries, ncols1, n_kv_max, n_seq, &counts_ptr);
    if (indices_ptr == nullptr) {
        return false;
    }

    const ggml_tensor * mask   = dst->src[0];
    const ggml_tensor * top_k  = dst->src[1];
    const ggml_tensor * score  = dst->src[2];
    const ggml_tensor * blocks = dst->src[3];
    const ggml_tensor * extra  = dst->src[4];
    const int64_t n_pick       = blocks ? blocks->ne[1] : score ? score->ne[0] : n_kv;
    const size_t  si           = sizeof(int32_t);
    const size_t  sf           = sizeof(float);

    // Safe to overlap fill with the immediately preceding radix TOP_K (which syncs prior ops before pdl_lc)
    bool overlap_prev = false;
    for (int j = ctx.q8_1_registry.node - 1; j >= 0; --j) {
        const ggml_tensor * prev = cgraph->nodes[j];
        const bool is_view = prev->op == GGML_OP_NONE || prev->op == GGML_OP_RESHAPE || prev->op == GGML_OP_VIEW ||
            prev->op == GGML_OP_PERMUTE || prev->op == GGML_OP_TRANSPOSE;
        if (is_view) {
            continue;
        }
        if (prev == top_k && top_k->op == GGML_OP_TOP_K &&
                top_k->ne[0] > 32 && top_k->src[0] != nullptr && top_k->ne[0] < top_k->src[0]->ne[0]) {
            const char * tlo = (const char *) top_k->data;
            const char * thi = tlo + ggml_nbytes(top_k);
            const char * slo = (const char *) top_k->src[0]->data;
            const char * shi = slo + ggml_nbytes(top_k->src[0]);
            overlap_prev = !(tlo < dhi && dlo < thi) && !(slo < dhi && dlo < shi);
        }
        break;
    }

    const int     nsm         = ggml_cuda_info().devices[ctx.device].nsm;
    const int64_t n_rows      = dst->ne[1];
    const int64_t vec_per_row = n_kv / 8;
    const int64_t sd1_vec     = (int64_t) (dst->nb[1] / sizeof(int4));
    const int64_t max_ctas    = std::max<int64_t>(1, nsm - 16);
    const int64_t gx_fill     = std::max<int64_t>(1, std::min<int64_t>((vec_per_row + 255) / 256, std::max<int64_t>(1, max_ctas / n_rows)));
    const ggml_cuda_kernel_launch_params fill_params(dim3((unsigned) gx_fill, (unsigned) n_rows, 1), dim3(256, 1, 1), 0, ctx.stream());
    const int64_t n_idx_total = (int64_t) (n_lists * (size_t) n_kv_max);
    if (overlap_prev) {
        ggml_cuda_kernel_launch(top_k_mask_fill_ninf_kernel<true>, fill_params,
                (half *) dst->data, bmp_and_cc, indices_ptr, vec_per_row, sd1_vec, (int64_t) n_zero_words, n_idx_total);
    } else {
        ggml_cuda_kernel_launch(top_k_mask_fill_ninf_kernel<false>, fill_params,
                (half *) dst->data, bmp_and_cc, indices_ptr, vec_per_row, sd1_vec, (int64_t) n_zero_words, n_idx_total);
    }

    const int64_t n_per_row      = top_k->ne[0] + (extra ? extra->ne[0] : 0);
    const int64_t blocks_per_row = std::max<int64_t>(1, (n_per_row + top_k_mask_scatter_bs - 1) / top_k_mask_scatter_bs);
    const ggml_cuda_kernel_launch_params sc_params(dim3((unsigned) blocks_per_row, (unsigned) n_rows, 1), dim3(top_k_mask_scatter_bs, 1, 1), 0, ctx.stream());
    ggml_cuda_kernel_launch(top_k_mask_scatter_bmp_kernel, sc_params,
            (const half *) mask->data, (const int32_t *) top_k->data,
            score  ? (const float   *) score->data  : nullptr,
            blocks ? (const int32_t *) blocks->data : nullptr,
            extra  ? (const int32_t *) extra->data  : nullptr,
            (half *) dst->data, bmp_ptr, chunk_counts_ptr,
            n_kv, n_queries, ncols1, n_groups, (int32_t) n_words, (int32_t) n_chunks,
            mask->ne[1], top_k->ne[0], n_pick, blocks ? blocks->ne[0] : 1, extra ? extra->ne[0] : 0,
            mask->nb[1]/sizeof(half), dst->nb[1]/sizeof(half),
            top_k->nb[0]/si, top_k->nb[1]/si,
            score  ? score->nb[0]/sf  : 0, score ? score->nb[1]/sf : 0,
            blocks ? blocks->nb[0]/si : 0, blocks ? blocks->nb[1]/si : 0,
            extra  ? extra->nb[0]/si  : 0, extra ? extra->nb[1]/si : 0);

    const ggml_cuda_kernel_launch_params cmp_params(
            dim3((unsigned) n_chunks, (unsigned) n_groups, (unsigned) n_seq),
            dim3(top_k_mask_compact_nwarps * 32, 1, 1), 0, ctx.stream());
    ggml_cuda_kernel_launch(top_k_mask_compact_bmp_kernel, cmp_params,
            bmp_ptr, chunk_counts_ptr, indices_ptr, counts_ptr, (int32_t) n_words, (int32_t) n_chunks, n_kv_max);
    return true;
}
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

template <typename T>
static void top_k_mask_cuda(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * mask   = dst->src[0];
    const ggml_tensor * top_k  = dst->src[1];
    const ggml_tensor * score  = dst->src[2];
    const ggml_tensor * blocks = dst->src[3];
    const ggml_tensor * extra  = dst->src[4];

    const int64_t n_kv = mask->ne[0];

    GGML_ASSERT(dst->nb[0] == sizeof(T) && mask->nb[0] == sizeof(T));
    GGML_ASSERT(dst->nb[1] % sizeof(T) == 0 && mask->nb[1] % sizeof(T) == 0);

    // 16-byte stores need every dst row aligned
    const bool vec = (n_kv*sizeof(T)) % sizeof(int4) == 0 &&
        dst->nb[1] % sizeof(int4) == 0 && dst->nb[2] % sizeof(int4) == 0 && dst->nb[3] % sizeof(int4) == 0 &&
        (uintptr_t) dst->data % sizeof(int4) == 0;

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    if constexpr (std::is_same_v<T, half>) {
        if (top_k_mask_try_compact_f16(ctx, dst, vec)) {
            return;
        }
    }
#endif

    const int64_t n_pick = blocks ? blocks->ne[1] : score ? score->ne[0] : n_kv;

    const size_t si = sizeof(int32_t);
    const size_t sf = sizeof(float);

    const dim3 block_dims(CUDA_TOP_K_MASK_BLOCK_SIZE, 1, 1);
    const int64_t n_split = vec ? std::max<int64_t>(1, std::min<int64_t>(n_kv/4096, 64)) : 1;
    const dim3 grid_dims(ggml_nrows(dst), n_split, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    ggml_cuda_kernel_launch(top_k_mask_kernel<T>, launch_params,
            (const T *) mask->data, (const int32_t *) top_k->data,
            score  ? (const float   *) score->data  : nullptr,
            blocks ? (const int32_t *) blocks->data : nullptr,
            extra  ? (const int32_t *) extra->data  : nullptr,
            (T *) dst->data,
            n_kv, dst->ne[1], dst->ne[2],
            mask->ne[1], mask->ne[2], mask->ne[3],
            top_k->ne[0], n_pick, blocks ? blocks->ne[0] : 1, extra ? extra->ne[0] : 0,
            mask->nb[1]/sizeof(T), mask->nb[2]/sizeof(T), mask->nb[3]/sizeof(T),
            dst->nb[1]/sizeof(T),  dst->nb[2]/sizeof(T),  dst->nb[3]/sizeof(T),
            top_k->nb[0]/si, top_k->nb[1]/si, top_k->nb[2]/si, top_k->nb[3]/si,
            score  ? score->nb[0]/sf  : 0, score ? score->nb[1]/sf : 0, score ? score->nb[2]/sf : 0, score ? score->nb[3]/sf : 0,
            blocks ? blocks->nb[0]/si : 0, blocks ? blocks->nb[1]/si : 0,
            extra  ? extra->nb[0]/si  : 0, extra ? extra->nb[1]/si : 0, extra ? extra->nb[2]/si : 0, extra ? extra->nb[3]/si : 0,
            vec);
}

void ggml_cuda_op_top_k_mask(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    switch (dst->type) {
        case GGML_TYPE_F16:
            top_k_mask_cuda<half>(ctx, dst);
            break;
        case GGML_TYPE_F32:
            top_k_mask_cuda<float>(ctx, dst);
            break;
        default:
            GGML_ABORT("unsupported type");
    }
}

// one thread per list entry, blockIdx.x is the row: the cell of a live pick or an extra cell, else -1
// the picks are listed in pick order, as in the grouped kernel: the order of top_k is unspecified and the list order
// is the order of the attention sums
template <typename T>
static __global__ void top_k_rows_kernel(
        const int32_t * top_k, const float * score, const int32_t * blocks, const int32_t * extra, T * dst,
        const int64_t n_res, const int64_t ne1, const int64_t ne2, const int32_t n_kv,
        const int64_t n_top, const int64_t n_pick, const int64_t n_blk, const int64_t n_extra,
        const int64_t sd1, const int64_t sd2, const int64_t sd3,
        const int64_t sk0, const int64_t sk1, const int64_t sk2, const int64_t sk3,
        const int64_t ss0, const int64_t ss1, const int64_t ss2, const int64_t ss3,
        const int64_t sb0, const int64_t sb1,
        const int64_t se0, const int64_t se1, const int64_t se2, const int64_t se3) {
    ggml_cuda_pdl_lc();

    const int64_t ir = blockIdx.x;
    const int64_t i1 = ir % ne1;
    const int64_t i2 = (ir / ne1) % ne2;
    const int64_t i3 = ir / (ne1*ne2);

    T             * dst_row   = dst   + i1*sd1 + i2*sd2 + i3*sd3;
    const int32_t * top_k_row = top_k + i1*sk1 + i2*sk2 + i3*sk3;

    ggml_cuda_pdl_sync();

    // the picks of the row, to rank each pick among them
    extern __shared__ int32_t picks[];
    for (int64_t j = threadIdx.x; j < n_top; j += blockDim.x) {
        picks[j] = top_k_row[j*sk0];
    }
    __syncthreads();

    const int64_t e = int64_t(blockIdx.y)*blockDim.x + threadIdx.x;
    if (e < n_res) {
        int32_t c = -1;
        int64_t d = e;
        if (e < n_top*n_blk) {
            const int64_t k = e / n_blk;
            const int32_t p = picks[k];
            int64_t r = 0;
            for (int64_t j = 0; j < n_top; ++j) {
                r += picks[j] < p || (picks[j] == p && j < k);
            }
            d = r*n_blk + e % n_blk;
            bool live = p >= 0 && p < n_pick;
            if (live && score) {
                live = score[p*ss0 + i1*ss1 + i2*ss2 + i3*ss3] > -INFINITY;
            }
            if (live) {
                c = blocks ? blocks[(e % n_blk)*sb0 + p*sb1] : p;
            }
        } else if (e < n_top*n_blk + n_extra) {
            c = extra[(e - n_top*n_blk)*se0 + i1*se1 + i2*se2 + i3*se3];
        }
        if (c < 0 || c >= n_kv) {
            c = -1;
        }

        if constexpr (std::is_same_v<T, int32_t>) {
            dst_row[d] = c;
        } else {
            dst_row[d] = ggml_cuda_cast<T>(c >= 0 ? 0.0f : -INFINITY);
        }
    }
}

// one block per group of n_group rows: mark the rows in which each pick is live, then list the marked picks in pick order
// the rows past ne1 that complete the last group have no picks and no extra cells
template <typename T, int block_size>
static __global__ void top_k_rows_grouped_kernel(
        const int32_t * top_k, const float * score, const int32_t * blocks, const int32_t * extra, T * dst, uint32_t * rows_of_all,
        const int64_t n_res, const int64_t ne1, const int64_t n_grp1, const int64_t ne2, const int32_t n_kv, const int n_group,
        const int64_t n_top, const int64_t n_pick, const int64_t n_blk, const int64_t n_extra,
        const int64_t sd1, const int64_t sd2, const int64_t sd3,
        const int64_t sk0, const int64_t sk1, const int64_t sk2, const int64_t sk3,
        const int64_t ss0, const int64_t ss1, const int64_t ss2, const int64_t ss3,
        const int64_t sb0, const int64_t sb1,
        const int64_t se0, const int64_t se1, const int64_t se2, const int64_t se3) {
    ggml_cuda_pdl_lc();

    const int64_t ig = blockIdx.x;
    const int64_t g  = ig % n_grp1;
    const int64_t i2 = (ig / n_grp1) % ne2;
    const int64_t i3 = ig / (n_grp1*ne2);

    uint32_t * rows_of = rows_of_all + ig*n_pick;

    // the list stores the cell once, the mask stores each row's visibility of it
    auto emit = [&](const int64_t e, int32_t c, const uint32_t rows) {
        c = c >= 0 && c < n_kv ? c : -1;
        if constexpr (std::is_same_v<T, int32_t>) {
            dst[g*sd1 + i2*sd2 + i3*sd3 + e] = c;
        } else {
            for (int j = 0; j < n_group; ++j) {
                dst[(g*n_group + j)*sd1 + i2*sd2 + i3*sd3 + e] = ggml_cuda_cast<T>(c >= 0 && ((rows >> j) & 1) ? 0.0f : -INFINITY);
            }
        }
    };

    ggml_cuda_pdl_sync();

    for (int64_t p = threadIdx.x; p < n_pick; p += block_size) {
        rows_of[p] = 0;
    }
    __syncthreads();

    for (int64_t k = threadIdx.x; k < n_group*n_top; k += block_size) {
        const int     j  = k / n_top;
        const int64_t i1 = g*n_group + j;
        if (i1 >= ne1) {
            break;
        }
        const int32_t p  = top_k[(k % n_top)*sk0 + i1*sk1 + i2*sk2 + i3*sk3];
        if (p < 0 || p >= n_pick) {
            continue;
        }
        if (score && !(score[p*ss0 + i1*ss1 + i2*ss2 + i3*ss3] > -INFINITY)) {
            continue;
        }
        atomicOr(rows_of + p, 1u << j);
    }
    __syncthreads();

    // compact the marked picks: block-wide exclusive count per chunk of block_size picks
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int n_warps   = block_size / warp_size;
    __shared__ int warp_count[n_warps];
    const int lane = threadIdx.x % warp_size;
    const int warp = threadIdx.x / warp_size;

    int64_t n_listed = 0;
    for (int64_t p0 = 0; p0 < n_pick; p0 += block_size) {
        const int64_t  p    = p0 + threadIdx.x;
        const uint32_t rows = p < n_pick ? rows_of[p] : 0;

        const ggml_cuda_thread_mask_t ballot = ggml_cuda_ballot(rows != 0);
        if (lane == 0) {
            warp_count[warp] = ggml_cuda_popc(ballot);
        }
        __syncthreads();
        int before = 0;
        int total  = 0;
        for (int w = 0; w < n_warps; ++w) {
            before += w < warp ? warp_count[w] : 0;
            total  += warp_count[w];
        }
        __syncthreads();

        if (rows != 0) {
            const int64_t e0 = (n_listed + before + ggml_cuda_popc(ballot & (((ggml_cuda_thread_mask_t) 1 << lane) - 1)))*n_blk;
            for (int64_t i = 0; i < n_blk; ++i) {
                emit(e0 + i, blocks ? blocks[i*sb0 + p*sb1] : (int32_t) p, rows);
            }
        }
        n_listed += total;
    }

    // each row's own extra cells, then the padding
    const int64_t e_extra = n_listed*n_blk;
    for (int64_t k = threadIdx.x; k < n_group*n_extra; k += block_size) {
        const int     j  = k / n_extra;
        const int64_t i1 = g*n_group + j;
        emit(e_extra + k, i1 < ne1 ? extra[(k % n_extra)*se0 + i1*se1 + i2*se2 + i3*se3] : -1, 1u << j);
    }
    for (int64_t e = e_extra + n_group*n_extra + threadIdx.x; e < n_res; e += block_size) {
        emit(e, -1, 0);
    }
}

template <typename T>
static void top_k_rows_grouped_cuda(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * top_k  = dst->src[0];
    const ggml_tensor * score  = dst->src[1];
    const ggml_tensor * blocks = dst->src[2];
    const ggml_tensor * extra  = dst->src[3];

    const int32_t n_kv    = ggml_get_op_params_i32(dst, GGML_INTERNAL_OP_PARAMS + 0);
    const int     n_group = ggml_get_op_params_i32(dst, GGML_INTERNAL_OP_PARAMS + 1);
    const int64_t n_res   = dst->ne[0];
    const int64_t n_pick  = blocks ? blocks->ne[1] : score ? score->ne[0] : n_kv;
    const int64_t n_grp1  = (top_k->ne[1] + n_group - 1)/n_group;
    const int64_t n_groups = n_grp1*top_k->ne[2]*top_k->ne[3];

    GGML_ASSERT(dst->nb[0] == sizeof(T));
    GGML_ASSERT(n_groups <= INT_MAX);

    ggml_cuda_pool_alloc<uint32_t> rows_of(ctx.pool(), n_groups*n_pick);

    const size_t si = sizeof(int32_t);
    const size_t sf = sizeof(float);

    const dim3 block_dims(CUDA_TOP_K_MASK_BLOCK_SIZE, 1, 1);
    const dim3 grid_dims(n_groups, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    ggml_cuda_kernel_launch(top_k_rows_grouped_kernel<T, CUDA_TOP_K_MASK_BLOCK_SIZE>, launch_params,
            (const int32_t *) top_k->data,
            score  ? (const float   *) score->data  : nullptr,
            blocks ? (const int32_t *) blocks->data : nullptr,
            extra  ? (const int32_t *) extra->data  : nullptr,
            (T *) dst->data, rows_of.get(),
            n_res, top_k->ne[1], n_grp1, top_k->ne[2], n_kv, n_group,
            top_k->ne[0], n_pick, blocks ? blocks->ne[0] : 1, extra ? extra->ne[0] : 0,
            dst->nb[1]/sizeof(T), dst->nb[2]/sizeof(T), dst->nb[3]/sizeof(T),
            top_k->nb[0]/si, top_k->nb[1]/si, top_k->nb[2]/si, top_k->nb[3]/si,
            score  ? score->nb[0]/sf  : 0, score ? score->nb[1]/sf : 0, score ? score->nb[2]/sf : 0, score ? score->nb[3]/sf : 0,
            blocks ? blocks->nb[0]/si : 0, blocks ? blocks->nb[1]/si : 0,
            extra  ? extra->nb[0]/si  : 0, extra ? extra->nb[1]/si : 0, extra ? extra->nb[2]/si : 0, extra ? extra->nb[3]/si : 0);
}

template <typename T>
static void top_k_rows_cuda(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * top_k  = dst->src[0];
    const ggml_tensor * score  = dst->src[1];
    const ggml_tensor * blocks = dst->src[2];
    const ggml_tensor * extra  = dst->src[3];

    if (ggml_get_op_params_i32(dst, GGML_INTERNAL_OP_PARAMS + 1) > 1) {
        top_k_rows_grouped_cuda<T>(ctx, dst);
        return;
    }

    const int32_t n_kv  = ggml_get_op_params_i32(dst, GGML_INTERNAL_OP_PARAMS + 0);
    const int64_t n_res = dst->ne[0];

    GGML_ASSERT(dst->nb[0] == sizeof(T));

    const int64_t n_pick = blocks ? blocks->ne[1] : score ? score->ne[0] : n_kv;

    const size_t si = sizeof(int32_t);
    const size_t sf = sizeof(float);

    const int block_size = 256;

    GGML_ASSERT((n_res + block_size - 1)/block_size <= 65535);
    const dim3 block_dims(block_size, 1, 1);
    const dim3 grid_dims(ggml_nrows(dst), (n_res + block_size - 1)/block_size, 1);
    const size_t smem = top_k->ne[0]*sizeof(int32_t);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, smem, ctx.stream());

    ggml_cuda_kernel_launch(top_k_rows_kernel<T>, launch_params,
            (const int32_t *) top_k->data,
            score  ? (const float   *) score->data  : nullptr,
            blocks ? (const int32_t *) blocks->data : nullptr,
            extra  ? (const int32_t *) extra->data  : nullptr,
            (T *) dst->data,
            n_res, dst->ne[1], dst->ne[2], n_kv,
            top_k->ne[0], n_pick, blocks ? blocks->ne[0] : 1, extra ? extra->ne[0] : 0,
            dst->nb[1]/sizeof(T), dst->nb[2]/sizeof(T), dst->nb[3]/sizeof(T),
            top_k->nb[0]/si, top_k->nb[1]/si, top_k->nb[2]/si, top_k->nb[3]/si,
            score  ? score->nb[0]/sf  : 0, score ? score->nb[1]/sf : 0, score ? score->nb[2]/sf : 0, score ? score->nb[3]/sf : 0,
            blocks ? blocks->nb[0]/si : 0, blocks ? blocks->nb[1]/si : 0,
            extra  ? extra->nb[0]/si  : 0, extra ? extra->nb[1]/si : 0, extra ? extra->nb[2]/si : 0, extra ? extra->nb[3]/si : 0);
}

void ggml_cuda_op_top_k_rows(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    switch (dst->type) {
        case GGML_TYPE_I32:
            top_k_rows_cuda<int32_t>(ctx, dst);
            break;
        case GGML_TYPE_F16:
            top_k_rows_cuda<half>(ctx, dst);
            break;
        case GGML_TYPE_F32:
            top_k_rows_cuda<float>(ctx, dst);
            break;
        default:
            GGML_ABORT("unsupported type");
    }
}

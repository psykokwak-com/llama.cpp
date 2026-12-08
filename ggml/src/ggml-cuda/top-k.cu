#include "common-context.cuh"
#include "common-reduce.cuh"
#include "argsort.cuh"
#include "top-k.cuh"

// Adjusted implementation thresholds from #28547, can be overridden at build time
#ifndef GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC
#    if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
// not measured on HIP/MUSA, keep the old split
#        define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC 1024
#    else
#        define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC 512
#    endif
#endif // GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC

#ifndef GGML_CUDA_TOP_K_NCOLS_THRESHOLD_ARGSORT
#    define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_ARGSORT 4096
#endif // GGML_CUDA_TOP_K_NCOLS_THRESHOLD_ARGSORT

// bitonic up to this width while nrows fits in one wave of SMs, 0 disables
#ifndef GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS
#    if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
#        define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS 0
#    else
#        define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS 1024
#    endif
#endif // GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS

#ifdef GGML_CUDA_USE_CUB
#    include <cub/cub.cuh>
// DeviceTopK has a race condition before CCCL 3.4.3.
// https://github.com/NVIDIA/cccl/pull/10627
#    if (CCCL_MAJOR_VERSION > 3 || \
         (CCCL_MAJOR_VERSION == 3 && CCCL_MINOR_VERSION > 4) || \
         (CCCL_MAJOR_VERSION == 3 && CCCL_MINOR_VERSION == 4 && CCCL_PATCH_VERSION >= 3))
#        define CUB_TOP_K_AVAILABLE
#        include <cuda/iterator>
using namespace cub;
#    endif  // CCCL >= 3.4.3
#endif      // GGML_CUDA_USE_CUB

// max rows for the per-row DeviceTopK / CUB argsort path before switching to radix / bitonic
#ifndef GGML_CUDA_TOP_K_NROWS_THRESHOLD
#    ifdef CUB_TOP_K_AVAILABLE
#        define GGML_CUDA_TOP_K_NROWS_THRESHOLD 2
#    else
#        define GGML_CUDA_TOP_K_NROWS_THRESHOLD 1
#    endif
#endif // GGML_CUDA_TOP_K_NROWS_THRESHOLD

#ifdef CUB_TOP_K_AVAILABLE

static void top_k_cub(ggml_cuda_pool & pool,
                      const float *    src,
                      int *            dst,
                      const int        ncols,
                      const int        k,
                      cudaStream_t     stream) {
    auto requirements = cuda::execution::require(cuda::execution::determinism::not_guaranteed,
                                                 cuda::execution::output_ordering::unsorted);
    auto stream_env   = cuda::stream_ref{ stream };
    auto env          = cuda::std::execution::env{ stream_env, requirements };

    auto indexes_in = cuda::make_counting_iterator(0);

    size_t temp_storage_bytes = 0;
    CUDA_CHECK(DeviceTopK::MaxPairs(nullptr, temp_storage_bytes, src, cuda::discard_iterator(), indexes_in, dst, ncols, k,
                         env));

    ggml_cuda_pool_alloc<uint8_t> temp_storage_alloc(pool, temp_storage_bytes);
    void *                        d_temp_storage = temp_storage_alloc.get();

    CUDA_CHECK(DeviceTopK::MaxPairs(d_temp_storage, temp_storage_bytes, src, cuda::discard_iterator(), indexes_in, dst,
                         ncols, k, env));
}

#endif                            // CUB_TOP_K_AVAILABLE

static int next_power_of_2(int x) {
    int n = 1;
    while (n < x) {
        n *= 2;
    }
    return n;
}

static __device__ __forceinline__ uint32_t top_k_float_to_ordered(float value) {
    const uint32_t bits = __float_as_uint(value);
    const uint32_t mask = (uint32_t) (-(int32_t) (bits >> 31)) | 0x80000000U;
    return bits ^ mask;
}

// one state per cache line, so the gather atomics of different rows do not compete
struct alignas(128) top_k_radix_state {
    uint32_t prefix;
    uint32_t prefix_mask;
    int rank;
    int greater_count;
};

static constexpr int top_k_radix_max_blocks = 64;

// the digit of the previous pass, every block of the row selects it from the histograms of all blocks of the row
template<int BLOCK_SIZE, int RADIX_BITS>
static __device__ __forceinline__ top_k_radix_state top_k_radix_select_block(
        const int * __restrict__ block_histograms, const top_k_radix_state state, int blocks_per_row, int shift, int row) {
    constexpr int NBINS     = 1 << RADIX_BITS;
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps    = BLOCK_SIZE / warp_size;
    static_assert(BLOCK_SIZE == NBINS && warp_size == 32, "one bin per thread");

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    constexpr int load_batch = 32;
    const int * hist = block_histograms + (size_t) row * blocks_per_row * NBINS + tid;
    int count = 0;
    for (int row_block0 = 0; row_block0 < blocks_per_row; row_block0 += load_batch) {
        int counts[load_batch];
#pragma unroll
        for (int i = 0; i < load_batch; ++i) {
            counts[i] = row_block0 + i < blocks_per_row ? hist[(row_block0 + i) * NBINS] : 0;
        }
#pragma unroll
        for (int i = 0; i < load_batch; ++i) {
            count += counts[i];
        }
    }

    // Inclusive reverse prefix sum within warp (sum of lanes [lane .. 31]).
    int val = count;
#pragma unroll
    for (int offset = 1; offset < 32; offset <<= 1) {
        const int other = __shfl_down_sync(0xffffffff, val, offset);
        if (lane + offset < 32) {
            val += other;
        }
    }
    __shared__ int warp_totals[nwarps];
    __shared__ top_k_radix_state selected;
    if (lane == 0) {
        warp_totals[warp] = val;
    }
    __syncthreads();

    int hi = 0;
#pragma unroll
    for (int ow = 0; ow < nwarps; ++ow) {
        if (ow > warp) {
            hi += warp_totals[ow];
        }
    }
    const int suffix_incl = val + hi;
    const int suffix_excl = suffix_incl - count;

    if (suffix_excl < state.rank && (suffix_incl >= state.rank || tid == 0)) {
        selected = {state.prefix | (uint32_t) tid << shift, state.prefix_mask | (uint32_t) (NBINS - 1) << shift,
            state.rank - suffix_excl, 0};
    }
    __syncthreads();
    return selected;
}

// one radix pass: the select of the previous pass, then the histogram of this one
template<int BLOCK_SIZE, int RADIX_BITS>
static __global__ void top_k_radix_pass(
        const float * __restrict__ src,
        const int * __restrict__ hist_prev,
        int * __restrict__ hist,
        const top_k_radix_state * __restrict__ state_prev,
        top_k_radix_state * __restrict__ state,
        int ncols,
        int block_cols,
        int blocks_per_row,
        int k,
        int shift) {
    constexpr int NBINS = 1 << RADIX_BITS;

    const int row = blockIdx.x / blocks_per_row;
    const int row_block = blockIdx.x % blocks_per_row;
    const int tid = threadIdx.x;
    const float * row_src = src + (size_t) row * ncols;
    const int64_t col_begin = (int64_t) row_block * block_cols;
    const int64_t col_end   = min(col_begin + block_cols, (int64_t) ncols);
    __shared__ int histogram[NBINS];

    top_k_radix_state cur = {0, 0, k, 0};
    if (hist_prev) {
        if (state_prev) {
            cur = {state_prev[row].prefix, state_prev[row].prefix_mask, state_prev[row].rank, 0};
        }
        cur = top_k_radix_select_block<BLOCK_SIZE, RADIX_BITS>(hist_prev, cur, blocks_per_row, shift + RADIX_BITS, row);
        if (row_block == 0 && tid == 0) {
            state[row] = cur;
        }
    }

    histogram[tid] = 0;
    __syncthreads();

    for (int64_t col = col_begin + tid; col < col_end; col += BLOCK_SIZE) {
        const uint32_t key = top_k_float_to_ordered(row_src[col]);
        if ((key & cur.prefix_mask) == cur.prefix) {
            atomicAdd(&histogram[(key >> shift) & (NBINS - 1)], 1);
        }
    }
    __syncthreads();

    hist[((size_t) row * blocks_per_row + row_block) * NBINS + tid] = histogram[tid];
}

static __global__ void top_k_iota_kernel(int * dst_ptr, int ncols, int64_t nrows) {
    int * GGML_CUDA_RESTRICT dst = dst_ptr;
    ggml_cuda_pdl_lc();
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t total = (int64_t) ncols * nrows;
    ggml_cuda_pdl_sync();
    if (idx < total) {
        dst[idx] = (int) (idx % ncols);
    }
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
// Pack (ordered float key, ~col) into uint64_t so higher key wins, lowest col wins ties,
// and 0ULL is strictly smaller than every valid entry (since ~uint32_t(col) >= 0x80000000u).
static __device__ __forceinline__ uint64_t top_k_pack(float v, int col) {
    return ((uint64_t) top_k_float_to_ordered(v) << 32) | (uint32_t) (~col);
}

// Merge 32 candidate packed values across a warp into the warp's descending-sorted
// top-32 register state (lane 0 = best, lane k-1 = k-th best).
static __device__ __forceinline__ void warp_topk_merge(uint64_t & my_val, uint64_t cand, int k, int lane) {
    const uint64_t kth = __shfl_sync(0xffffffff, my_val, k - 1);
    const bool better  = cand > kth;
    if (!__any_sync(0xffffffff, better)) {
        return;
    }
    if (!better) {
        cand = 0ULL;
    }
    // Bitonic sort candidates ASCENDING (lane 0 = worst, lane 31 = best).
#pragma unroll
    for (int size = 2; size <= 32; size <<= 1) {
        const bool dir = ((lane & size) == 0);
#pragma unroll
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            const uint64_t other       = __shfl_xor_sync(0xffffffff, cand, stride);
            const bool     want_better = ((lane & stride) != 0) == dir;
            if ((other > cand) == want_better) {
                cand = other;
            }
        }
    }
    if (cand > my_val) {
        my_val = cand;
    }
    // 5-step bitonic merge back into DESCENDING order (lane 0 = best).
#pragma unroll
    for (int stride = 16; stride > 0; stride >>= 1) {
        const uint64_t other       = __shfl_xor_sync(0xffffffff, my_val, stride);
        const bool     want_better = (lane & stride) == 0;
        if ((other > my_val) == want_better) {
            my_val = other;
        }
    }
}

// pairwise tree over the warps of a block, leaving the block's top k in warp 0
template <int NWARPS>
static __device__ __forceinline__ void warp_topk_reduce_block(uint64_t & my_val, int k, int lane, int warp) {
    __shared__ uint64_t s_val[NWARPS][32];
    if (lane >= k) {
        my_val = 0ULL;
    }
#pragma unroll
    for (int stride = 1; stride < NWARPS; stride <<= 1) {
        if (warp % (2 * stride) == stride) {
            s_val[warp][lane] = my_val;
        }
        __syncthreads();
        if (warp % (2 * stride) == 0) {
            warp_topk_merge(my_val, s_val[warp + stride][lane], k, lane);
        }
        __syncthreads();
    }
}

struct top_k_rows_strided {
    const float * src;
    int *         dst;
    int64_t       ncols;
    int           k;

    __device__ const float * src_row(const int row) const { return src + (size_t) row * ncols; }
    __device__ int *         dst_row(const int row) const { return dst + (size_t) row * k; }
};

struct top_k_rows_list {
    const float * src[GGML_CUDA_TOP_K_ROWS_MAX];
    int *         dst[GGML_CUDA_TOP_K_ROWS_MAX];

    __device__ const float * src_row(const int row) const { return src[row]; }
    __device__ int *         dst_row(const int row) const { return dst[row]; }
};

template <int NWARPS, typename rows_t>
static __global__ void top_k_small_stage1(
        const rows_t rows,
        uint64_t * tmp_packed_ptr,
        int ncols, int k, int blocks_per_row) {
    uint64_t * GGML_CUDA_RESTRICT tmp_packed = tmp_packed_ptr;
    ggml_cuda_pdl_lc();
    constexpr int BLOCK_SIZE = NWARPS * 32;
    const int row       = blockIdx.y;
    const int row_block = blockIdx.x;
    const int tid       = threadIdx.x;
    const int lane      = tid & 31;
    const int warp      = tid >> 5;

    const float * GGML_CUDA_RESTRICT row_src = rows.src_row(row);
    ggml_cuda_pdl_sync();
    // Align chunk boundaries to 4 floats for vectorized float4 loads.
    const int64_t cols_per_blk = (((int64_t) ncols + blocks_per_row - 1) / blocks_per_row + 3) & ~3LL;
    const int64_t col_begin    = (int64_t) row_block * cols_per_blk;
    const int64_t col_end      = min(col_begin + cols_per_blk, (int64_t) ncols);

    const bool aligned4 = (((uintptr_t) row_src) & 15u) == 0;
    const int64_t vec_end = aligned4 ? (col_begin + ((col_end - col_begin) & ~3LL)) : col_begin;

    // seeding the warp with the lane maxima puts its k-th best near the final threshold before the
    // merge pass, so almost every merge is rejected by one vote instead of running a bitonic sort
    uint64_t lane_max = 0ULL;
    auto keep_max = [&](const uint64_t p) {
        lane_max = p > lane_max ? p : lane_max;
    };
    for (int64_t c0 = col_begin + warp * 128 + lane * 4; c0 < vec_end; c0 += BLOCK_SIZE * 4) {
        const float4 v4 = *(const float4 *) (row_src + c0);
        keep_max(top_k_pack(v4.x, (int) (c0 + 0)));
        keep_max(top_k_pack(v4.y, (int) (c0 + 1)));
        keep_max(top_k_pack(v4.z, (int) (c0 + 2)));
        keep_max(top_k_pack(v4.w, (int) (c0 + 3)));
    }
    for (int64_t col = vec_end + warp * 32 + lane; col < col_end; col += BLOCK_SIZE) {
        keep_max(top_k_pack(row_src[col], (int) col));
    }

    uint64_t my_val = 0ULL;
    warp_topk_merge(my_val, lane_max, k, lane);

    auto unseeded = [&](const uint64_t p) {
        return p == lane_max ? 0ULL : p;
    };
    for (int64_t base = col_begin + warp * 128; base < vec_end; base += BLOCK_SIZE * 4) {
        const int64_t c0 = base + lane * 4;
        if (base + 127 < vec_end) {
            const float4 v4 = *(const float4 *) (row_src + c0);
            warp_topk_merge(my_val, unseeded(top_k_pack(v4.x, (int) (c0 + 0))), k, lane);
            warp_topk_merge(my_val, unseeded(top_k_pack(v4.y, (int) (c0 + 1))), k, lane);
            warp_topk_merge(my_val, unseeded(top_k_pack(v4.z, (int) (c0 + 2))), k, lane);
            warp_topk_merge(my_val, unseeded(top_k_pack(v4.w, (int) (c0 + 3))), k, lane);
        } else {
            float4 v4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            const bool valid = (c0 + 3 < vec_end);
            if (valid) {
                v4 = *(const float4 *) (row_src + c0);
            }
            warp_topk_merge(my_val, valid ? unseeded(top_k_pack(v4.x, (int) (c0 + 0))) : 0ULL, k, lane);
            warp_topk_merge(my_val, valid ? unseeded(top_k_pack(v4.y, (int) (c0 + 1))) : 0ULL, k, lane);
            warp_topk_merge(my_val, valid ? unseeded(top_k_pack(v4.z, (int) (c0 + 2))) : 0ULL, k, lane);
            warp_topk_merge(my_val, valid ? unseeded(top_k_pack(v4.w, (int) (c0 + 3))) : 0ULL, k, lane);
        }
    }
    for (int64_t base = vec_end + warp * 32; base < col_end; base += BLOCK_SIZE) {
        const int64_t col = base + lane;
        const uint64_t p  = col < col_end ? unseeded(top_k_pack(row_src[col], (int) col)) : 0ULL;
        warp_topk_merge(my_val, p, k, lane);
    }

    warp_topk_reduce_block<NWARPS>(my_val, k, lane, warp);

    if (warp == 0) {
        if (lane < k) {
            const size_t out_off = ((size_t) row * blocks_per_row + row_block) * k + lane;
            tmp_packed[out_off] = my_val;
        }
    }
}

template <int NWARPS, typename rows_t>
static __global__ void top_k_small_stage2(
        const uint64_t * tmp_packed_ptr,
        const rows_t rows,
        int n_cand, int k) {
    ggml_cuda_pdl_lc();
    constexpr int BLOCK_SIZE = NWARPS * 32;
    const int row  = blockIdx.x;
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const uint64_t * GGML_CUDA_RESTRICT r_packed = tmp_packed_ptr + (size_t) row * n_cand;
    ggml_cuda_pdl_sync();

    uint64_t lane_max = 0ULL;
    for (int pos = warp * 32 + lane; pos < n_cand; pos += BLOCK_SIZE) {
        const uint64_t cand = r_packed[pos];
        lane_max = cand > lane_max ? cand : lane_max;
    }
    uint64_t my_val = 0ULL;
    warp_topk_merge(my_val, lane_max, k, lane);

    for (int base = warp * 32; base < n_cand; base += BLOCK_SIZE) {
        const int pos = base + lane;
        const uint64_t cand = pos < n_cand ? r_packed[pos] : 0ULL;
        warp_topk_merge(my_val, cand == lane_max ? 0ULL : cand, k, lane);
    }

    warp_topk_reduce_block<NWARPS>(my_val, k, lane, warp);

    if (warp == 0) {
        if (lane < k) {
            rows.dst_row(row)[lane] = (int) (~(uint32_t) my_val);
        }
    }
}

template <typename rows_t>
static void top_k_small_warp_cuda(
        ggml_cuda_pool & pool,
        const rows_t & rows, int ncols, int64_t nrows, int k, cudaStream_t stream) {
    constexpr int NWARPS = 8;
    // about two blocks per SM: the seeded merges stay cheap however few columns a warp sees
    const int64_t fill_sms = (2 * ggml_cuda_info().devices[ggml_cuda_get_device()].nsm + nrows - 1) / nrows;
    const int blocks_per_row = (int) std::max<int64_t>(1, std::min<int64_t>((ncols + 1023) / 1024, std::max<int64_t>(32, fill_sms)));
    const int n_cand = blocks_per_row * k;

    ggml_cuda_pool_alloc<uint64_t> tmp_packed(pool, (size_t) nrows * n_cand);

    const dim3 grid1(blocks_per_row, (unsigned int) nrows, 1);
    ggml_cuda_kernel_launch(top_k_small_stage1<NWARPS, rows_t>, {grid1, dim3(NWARPS * 32), 0, stream},
        rows, tmp_packed.get(), ncols, k, blocks_per_row);
    ggml_cuda_kernel_launch(top_k_small_stage2<NWARPS, rows_t>, {dim3((unsigned int) nrows), dim3(NWARPS * 32), 0, stream},
        (const uint64_t *) tmp_packed.get(), rows, n_cand, k);
}
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

template<int BLOCK_SIZE, int RADIX_BITS>
static __global__ void top_k_radix_gather(
        const float * __restrict__ src,
        int * __restrict__ dst,
        const int * __restrict__ block_histograms,
        top_k_radix_state * states,
        int ncols,
        int block_cols,
        int k,
        int blocks_per_row) {
    constexpr int NBINS     = 1 << RADIX_BITS;
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps    = BLOCK_SIZE / warp_size;
    __shared__ int warp_ties[nwarps];

    const int row = blockIdx.x / blocks_per_row;
    const int row_block = blockIdx.x % blocks_per_row;
    const int lane = threadIdx.x % warp_size;
    const int warp = threadIdx.x / warp_size;
    const float * row_src = src + (size_t) row * ncols;
    int * row_dst = dst + (size_t) row * k;
    top_k_radix_state * state = &states[row];
    const top_k_radix_state prev = {state->prefix, state->prefix_mask, state->rank, 0};
    const top_k_radix_state last = top_k_radix_select_block<BLOCK_SIZE, RADIX_BITS>(block_histograms, prev, blocks_per_row, 0, row);
    const uint32_t threshold = last.prefix;
    const int rank = last.rank;

    // each warp reads a contiguous part of the contiguous range of the block
    const int     warp_cols  = block_cols / nwarps;
    const int64_t warp_begin = (int64_t) row_block * block_cols + warp * warp_cols;
    const int64_t warp_end   = min(warp_begin + warp_cols, (int64_t) ncols);

    int nties = 0;
    for (int64_t col = warp_begin + lane; col < warp_end; col += warp_size) {
        const uint32_t key = top_k_float_to_ordered(row_src[col]);
        if (key > threshold) {
            const int pos = atomicAdd(&state->greater_count, 1);
            row_dst[pos] = col;
        } else if (key == threshold) {
            nties++;
        }
    }

    // the ties fill the last rank slots in column order, the lowest columns win.
    // the histograms of the last pass count the ties of each block in the bin of the threshold.
    const int * block_ties = block_histograms + (size_t) row * blocks_per_row * NBINS + (threshold & (NBINS - 1));
    int pos = 0;
    for (int b = lane; b < row_block; b += warp_size) {
        pos += block_ties[b * NBINS];
    }
    pos = warp_reduce_sum<warp_size>(pos);
    if (pos >= rank || block_ties[row_block * NBINS] == 0) {
        return; // the same result in all threads of the block
    }

    nties = warp_reduce_sum<warp_size>(nties);
    if (lane == 0) {
        warp_ties[warp] = nties;
    }
    __syncthreads();
    for (int w = 0; w < warp; ++w) {
        pos += warp_ties[w];
    }

    // pos is the same in all lanes of the warp, so the lanes leave the loop together
    const int pos_end = min(pos + nties, rank);
    for (int64_t tile = warp_begin; tile < warp_end && pos < pos_end; tile += warp_size) {
        const int64_t col    = tile + lane;
        const bool    is_tie = col < warp_end && top_k_float_to_ordered(row_src[col]) == threshold;

        const ggml_cuda_thread_mask_t ties = ggml_cuda_ballot(is_tie);
        const int tie_pos = pos + ggml_cuda_popc(ties & (((ggml_cuda_thread_mask_t) 1 << lane) - 1));
        if (is_tie && tie_pos < pos_end) {
            row_dst[k - rank + tie_pos] = col;
        }
        pos += ggml_cuda_popc(ties);
    }
}

static void top_k_radix_cuda(
        ggml_cuda_pool & pool,
        const float * src, int * dst, int ncols, int64_t nrows, int k, cudaStream_t stream) {
    constexpr int BLOCK_SIZE = 256;
    constexpr int RADIX_BITS = 8;
    constexpr int NBINS = 1 << RADIX_BITS;
    const int blocks_per_row = (int) std::min<int64_t>(((int64_t) ncols + 1023) / 1024, top_k_radix_max_blocks);
    // each block of a row reads a contiguous range of whole tiles
    const int block_cols = (int) (((int64_t) ncols + blocks_per_row * BLOCK_SIZE - 1) / (blocks_per_row * BLOCK_SIZE) * BLOCK_SIZE);

    // chunk the rows to bound the histogram memory to 64 MB
    const int64_t chunk_nrows = ggml_cuda_chunk_nrows((size_t) blocks_per_row * NBINS * sizeof(int), nrows);

    // ping-pong buffers: a pass reads the histograms and the state of the pass before it while it writes its own
    ggml_cuda_pool_alloc<top_k_radix_state> states_alloc(pool, 2 * chunk_nrows);
    ggml_cuda_pool_alloc<int> histograms_alloc(pool, 2 * (size_t) chunk_nrows * blocks_per_row * NBINS);
    top_k_radix_state * states[2] = { states_alloc.get(), states_alloc.get() + chunk_nrows };
    int * histograms[2] = { histograms_alloc.get(), histograms_alloc.get() + (size_t) chunk_nrows * blocks_per_row * NBINS };

    for (int64_t i = 0; i < nrows; i += chunk_nrows) {
        const int iter_nrows = std::min(chunk_nrows, nrows - i);

        const dim3 row_grid(blocks_per_row * iter_nrows);
        int pass = 0;
        for (int shift = 32 - RADIX_BITS; shift >= 0; shift -= RADIX_BITS, ++pass) {
            top_k_radix_pass<BLOCK_SIZE, RADIX_BITS>
                <<<row_grid, BLOCK_SIZE, 0, stream>>>(
                    src, pass > 0 ? histograms[(pass - 1) & 1] : nullptr, histograms[pass & 1],
                    pass > 1 ? states[pass & 1] : nullptr, states[(pass - 1) & 1],
                    ncols, block_cols, blocks_per_row, k, shift);
        }

        // the last pass wrote the state of the pass before it, the gather selects the last digit itself
        top_k_radix_gather<BLOCK_SIZE, RADIX_BITS>
            <<<row_grid, BLOCK_SIZE, 0, stream>>>(
                src, dst, histograms[(pass - 1) & 1], states[pass & 1], ncols, block_cols, k, blocks_per_row);

        src += (size_t) ncols * iter_nrows;
        dst += (size_t) k     * iter_nrows;
    }
}

static void top_k_argsort_cuda(
        ggml_cuda_pool & pool,
        const float * src, int * dst, int ncols, int64_t nrows, int k, bool use_cub, cudaStream_t stream) {
    const int64_t chunk_nrows = ggml_cuda_chunk_nrows((size_t) ncols * sizeof(int), nrows);

    ggml_cuda_pool_alloc<int> tmp_alloc(pool, (size_t) ncols * chunk_nrows);
    int * tmp = tmp_alloc.get();

    for (int64_t i = 0; i < nrows; i += chunk_nrows) {
        const int iter_nrows = std::min(chunk_nrows, nrows - i);

        if (use_cub) {
#ifdef GGML_CUDA_USE_CUB
            argsort_f32_i32_cuda_cub(pool, src, tmp, ncols, iter_nrows, GGML_SORT_ORDER_DESC, stream);
#else
            GGML_ABORT("CUB is not available");
#endif // GGML_CUDA_USE_CUB
        } else {
            argsort_f32_i32_cuda_bitonic(src, tmp, ncols, iter_nrows, GGML_SORT_ORDER_DESC, stream);
        }
        CUDA_CHECK(cudaMemcpy2DAsync(dst, k * sizeof(int), tmp, ncols * sizeof(int), k * sizeof(int), iter_nrows,
                                     cudaMemcpyDeviceToDevice, stream));

        src += (size_t) ncols * iter_nrows;
        dst += (size_t) k     * iter_nrows;
    }
}

bool ggml_cuda_top_k_rows_supported(const ggml_tensor * dst) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    const ggml_tensor * src0 = dst->src[0];
    return dst->op == GGML_OP_TOP_K && src0->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_I32 &&
        ggml_is_contiguous(src0) && ggml_is_contiguous(dst) && ggml_nrows(src0) == 1 &&
        src0->ne[0] > GGML_CUDA_TOP_K_NCOLS_THRESHOLD_ARGSORT && dst->ne[0] <= 32 && dst->ne[0] < src0->ne[0];
#else
    GGML_UNUSED(dst);
    return false;
#endif
}

void ggml_cuda_top_k_rows(ggml_backend_cuda_context & ctx, ggml_tensor * const * dsts, const int n) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    GGML_ASSERT(n > 0 && n <= GGML_CUDA_TOP_K_ROWS_MAX);
    const int64_t ncols = dsts[0]->src[0]->ne[0];
    const int64_t k     = dsts[0]->ne[0];
    top_k_rows_list rows = {};
    for (int r = 0; r < n; ++r) {
        GGML_ASSERT(ggml_cuda_top_k_rows_supported(dsts[r]) && dsts[r]->src[0]->ne[0] == ncols && dsts[r]->ne[0] == k);
        rows.src[r] = (const float *) dsts[r]->src[0]->data;
        rows.dst[r] = (int *) dsts[r]->data;
    }
    top_k_small_warp_cuda(ctx.pool(), rows, (int) ncols, n, (int) k, ctx.stream());
#else
    GGML_UNUSED_VARS(ctx, dsts, n);
    GGML_ABORT("not supported");
#endif
}

void ggml_cuda_op_top_k(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0   = dst->src[0];
    const float *       src0_d = (const float *) src0->data;
    int *               dst_d  = (int *) dst->data;
    cudaStream_t        stream = ctx.stream();

    // are these asserts truly necessary?
    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_I32);
    GGML_ASSERT(ggml_is_contiguous(src0));

    const int64_t    ncols = src0->ne[0];
    const int64_t    nrows = ggml_nrows(src0);
    const int64_t    k     = dst->ne[0];
    ggml_cuda_pool & pool  = ctx.pool();

    const int device = ggml_cuda_get_device();

    // TOP_K output order within each row is unspecified: when selecting all columns, iota is exact.
    if (k >= ncols) {
        const int64_t total = ncols * nrows;
        const int block = 256;
        const int grid  = (int) ((total + block - 1) / block);
        ggml_cuda_kernel_launch(top_k_iota_kernel, {dim3(grid), dim3(block), 0, stream}, dst_d, (int) ncols, (int64_t) nrows);
        return;
    }

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    // Fast 2-kernel warp top-k for small k on large rows (e.g. vocab sampling top-20 on 248k logits).
    if (k <= 32 && ncols > GGML_CUDA_TOP_K_NCOLS_THRESHOLD_ARGSORT && nrows <= 16) {
        top_k_small_warp_cuda(pool, top_k_rows_strided{src0_d, dst_d, ncols, (int) k}, (int) ncols, nrows, (int) k, stream);
        return;
    }
#endif

#ifdef CUB_TOP_K_AVAILABLE
    // a single row always uses DeviceTopK if available
    const bool bitonic_short    = nrows > 1 && ncols <= GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC;
#else
    const bool bitonic_short    = ncols <= GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC;
#endif // CUB_TOP_K_AVAILABLE
    const bool bitonic_few_rows = nrows > GGML_CUDA_TOP_K_NROWS_THRESHOLD &&
                                  ncols <= GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS &&
                                  nrows <= ggml_cuda_info().devices[device].nsm;

    if (bitonic_short || bitonic_few_rows) {
        // the padded row must fit in shared memory
        const int ncols_pad = next_power_of_2(ncols);
        if (ncols_pad * sizeof(int) <= ggml_cuda_info().devices[device].smpb) {
            top_k_argsort_cuda(pool, src0_d, dst_d, ncols, nrows, k, false, stream);
            return;
        }
    }

    if (nrows > GGML_CUDA_TOP_K_NROWS_THRESHOLD) {
        top_k_radix_cuda(pool, src0_d, dst_d, ncols, nrows, k, stream);
        return;
    }

#ifdef CUB_TOP_K_AVAILABLE
    // TODO: Assess perf of `DeviceBatchedTopK` for multi-row TopK & CCCL >= 3.5.0, re-running perf sweep of https://github.com/ggml-org/llama.cpp/pull/28713
    for (int64_t i = 0; i < nrows; i++) {
        top_k_cub(pool, src0_d + i * ncols, dst_d + i * k, ncols, k, stream);
    }
#elif defined(GGML_CUDA_USE_CUB)  // CUB_TOP_K_AVAILABLE
    if (ncols <= GGML_CUDA_TOP_K_NCOLS_THRESHOLD_ARGSORT) {
        top_k_argsort_cuda(pool, src0_d, dst_d, ncols, nrows, k, true, stream);
    } else {
        top_k_radix_cuda(pool, src0_d, dst_d, ncols, nrows, k, stream);
    }
#else                             // GGML_CUDA_USE_CUB
    top_k_radix_cuda(pool, src0_d, dst_d, ncols, nrows, k, stream);
#endif                            // CUB_TOP_K_AVAILABLE
}

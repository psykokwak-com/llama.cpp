#include "common-context.cuh"
#include "common-launch.cuh"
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

    int warp_suffix = count;
#pragma unroll
    for (int offset = 1; offset < 32; offset <<= 1) {
        const int other = __shfl_down_sync(0xffffffff, warp_suffix, offset);
        if (lane + offset < 32) {
            warp_suffix += other;
        }
    }
    __shared__ int warp_totals[nwarps];
    __shared__ top_k_radix_state selected;
    if (lane == 0) {
        warp_totals[warp] = warp_suffix;
    }
    __syncthreads();

    int hi = 0;
#pragma unroll
    for (int ow = 0; ow < nwarps; ++ow) {
        if (ow > warp) {
            hi += warp_totals[ow];
        }
    }
    const int suffix_incl = warp_suffix + hi;
    const int suffix_excl = suffix_incl - count;

    if (suffix_excl < state.rank && (suffix_incl >= state.rank || tid == 0)) {
        selected = {state.prefix | (uint32_t) tid << shift, state.prefix_mask | (uint32_t) (NBINS - 1) << shift,
            state.rank - suffix_excl, 0};
    }
    __syncthreads();
    return selected;
}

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
static __device__ __forceinline__ float top_k_ordered_to_float(uint32_t o) {
    const uint32_t mask = (o & 0x80000000U) ? 0x80000000U : 0xFFFFFFFFU;
    return __uint_as_float(o ^ mask);
}

// ties go to the lowest col, and 0ULL is below every valid entry since ~uint32_t(col) >= 0x80000000u
static __device__ __forceinline__ uint64_t top_k_pack_ord(uint32_t o, int col) {
    return ((uint64_t) o << 32) | (uint32_t) (~col);
}

static __device__ __forceinline__ void warp_sort_desc(uint64_t & v, int lane) {
#pragma unroll
    for (int size = 2; size <= 32; size <<= 1) {
        const bool block_desc = ((lane & size) == 0);
#pragma unroll
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            const uint64_t other       = __shfl_xor_sync(0xffffffff, v, stride);
            const bool     want_bigger = ((lane & stride) == 0) == block_desc;
            if ((other > v) == want_bigger) {
                v = other;
            }
        }
    }
}

static __device__ __forceinline__ void warp_topk_merge_uncond(uint64_t & my_val, uint64_t cand, int lane) {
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
#pragma unroll
    for (int stride = 16; stride > 0; stride >>= 1) {
        const uint64_t other       = __shfl_xor_sync(0xffffffff, my_val, stride);
        const bool     want_better = (lane & stride) == 0;
        if ((other > my_val) == want_better) {
            my_val = other;
        }
    }
}

// my_val holds the warp's top 32 in descending order, lane 0 the best
static __device__ __forceinline__ void warp_topk_merge(uint64_t & my_val, uint64_t cand, int k, int lane) {
    const uint64_t kth = __shfl_sync(0xffffffff, my_val, k - 1);
    const bool better  = cand > kth;
    if (!__any_sync(0xffffffff, better)) {
        return;
    }
    if (!better) {
        cand = 0ULL;
    }
    warp_topk_merge_uncond(my_val, cand, lane);
}

static __device__ __forceinline__ void warp_topk_merge_sorted(uint64_t & my_val, const uint64_t * other_desc, int k, int lane) {
    const uint64_t cand = other_desc[31 - lane];
    if (cand > my_val) {
        my_val = cand;
    }
#pragma unroll
    for (int stride = 16; stride > 0; stride >>= 1) {
        const uint64_t other = __shfl_xor_sync(0xffffffff, my_val, stride);
        if ((other > my_val) == ((lane & stride) == 0)) {
            my_val = other;
        }
    }
    if (lane >= k) {
        my_val = 0ULL;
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

// Cyclic cache-line sub-blocks (32 floats each, stride n_sub) break BPE token-ID clustering.
// Stage 1 finds only each sub-block's maximum; its k-th largest is a lower bound on the global k-th element,
// so Stage 2 only re-scans the k - 1 sub-blocks whose maximum strictly exceeds that bound.
template <int NWARPS, typename rows_t>
static __global__ void top_k_small_stage1(
        const rows_t rows,
        uint64_t * tmp_packed_ptr,
        int ncols, int n_sub) {
    uint64_t * GGML_CUDA_RESTRICT tmp_packed = tmp_packed_ptr;
    ggml_cuda_pdl_lc();
    const int row   = blockIdx.y;
    const int tid   = threadIdx.x;
    const int lane  = tid & 31;
    const int warp  = tid >> 5;
    const int sub   = (blockIdx.x * NWARPS + warp) * 4 + (lane >> 3);
    const int l8    = lane & 7;

    const float * GGML_CUDA_RESTRICT row_src = rows.src_row(row);
    ggml_cuda_pdl_sync();
    if (sub >= n_sub) {
        return;
    }

    const bool aligned4    = (((uintptr_t) row_src) & 15u) == 0;
    const int  n_chunks    = (ncols + 31) >> 5;
    const int  full_chunks = ncols >> 5;

    uint32_t bo = 0;
    int      bc = -1;
    auto upd = [&](const uint32_t o, const int c) {
        if (bc < 0 || o > bo) {
            bo = o;
            bc = c;
        }
    };

    if (aligned4) {
        int ch = sub;
        for (; ch < full_chunks; ch += n_sub) {
            const int    c0 = (ch << 5) + (l8 << 2);
            const float4 v4 = *(const float4 *) (row_src + c0);
            upd(top_k_float_to_ordered(v4.x), c0 + 0);
            upd(top_k_float_to_ordered(v4.y), c0 + 1);
            upd(top_k_float_to_ordered(v4.z), c0 + 2);
            upd(top_k_float_to_ordered(v4.w), c0 + 3);
        }
        if (ch < n_chunks) {
            const int base = ch << 5;
            for (int c = base + l8; c < ncols; c += 8) {
                upd(top_k_float_to_ordered(row_src[c]), c);
            }
        }
    } else {
        for (int ch = sub; ch < n_chunks; ch += n_sub) {
            const int base = ch << 5;
            const int end  = min(base + 32, ncols);
            for (int c = base + l8; c < end; c += 8) {
                upd(top_k_float_to_ordered(row_src[c]), c);
            }
        }
    }

    uint64_t mx = bc >= 0 ? top_k_pack_ord(bo, bc) : 0ULL;
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
        const uint64_t other = __shfl_xor_sync(0xffffffff, mx, off);
        if (other > mx) {
            mx = other;
        }
    }
    if (l8 == 0) {
        tmp_packed[(size_t) row * n_sub + sub] = mx;
    }
}

template <int NWARPS, typename rows_t>
static __global__ void top_k_small_stage2(
        const uint64_t * tmp_packed_ptr,
        const rows_t rows,
        int ncols, int k, int n_sub) {
    ggml_cuda_pdl_lc();
    const int      row     = blockIdx.x;
    const int      tid     = threadIdx.x;
    const int      lane    = tid & 31;
    const int      warp    = tid >> 5;
    const uint32_t lane_lt = (1u << lane) - 1u;

    __shared__ uint64_t s_top_sub[32];
    __shared__ uint64_t s_wbuf[NWARPS][32];
    __shared__ uint64_t s_flat[32];
    __shared__ int      s_tot;

    const float *    GGML_CUDA_RESTRICT row_src = rows.src_row(row);
    const uint64_t * GGML_CUDA_RESTRICT rwmax   = tmp_packed_ptr + (size_t) row * n_sub;
    ggml_cuda_pdl_sync();

    const bool aligned4     = (((uintptr_t) row_src) & 15u) == 0;
    const int  active_warps = min(NWARPS, (n_sub + 31) >> 5);
    uint64_t   bval         = 0ULL;
    if (warp < active_warps) {
        bval = tid < n_sub ? rwmax[tid] : 0ULL;
        warp_sort_desc(bval, lane);
        if (lane >= k) {
            bval = 0ULL;
        }
    }
    if (active_warps > 1) {
#pragma unroll
        for (int stride = 1; stride < NWARPS; stride <<= 1) {
            if (stride < active_warps) {
                if (warp < active_warps && (warp & (2 * stride - 1)) == stride) {
                    s_wbuf[warp][lane] = bval;
                }
                __syncthreads();
                if (warp < active_warps && (warp & (2 * stride - 1)) == 0 && warp + stride < active_warps) {
                    warp_topk_merge_sorted(bval, s_wbuf[warp + stride], k, lane);
                }
                __syncthreads();
            }
        }
    }
    if (warp == 0) {
        if (lane < k) {
            s_top_sub[lane] = bval;
            s_flat[lane]    = bval;
        }
        if (lane == 0) {
            s_tot = k;
        }
    }
    __syncthreads();

    const uint64_t T_k     = s_top_sub[k - 1];
    const uint32_t T_o     = (uint32_t) (T_k >> 32);
    const float    T_f     = top_k_ordered_to_float(T_o);
    const bool     use_flt = !isnan(T_f);

    uint64_t my_val        = 0ULL;
    bool     used_fallback = false;
    int      w_hits        = 0;

    if (warp < k - 1) {
        const uint64_t my_smax = s_top_sub[warp];
        if (my_smax != 0ULL) {
            uint64_t cur_thr   = T_k;
            uint32_t cur_thr_o = T_o;
            float    cur_thr_f = T_f;
            bool     cur_flt   = use_flt;
            int      nbuf      = 0;

            auto emit = [&](const bool valid, const float fv, const int col) {
                const bool maybe = valid && (cur_flt ? !(fv < cur_thr_f) : (top_k_float_to_ordered(fv) >= cur_thr_o));
                if (!__any_sync(0xffffffff, maybe)) {
                    return;
                }
                uint64_t p    = 0ULL;
                bool     pass = false;
                if (maybe) {
                    p    = top_k_pack_ord(top_k_float_to_ordered(fv), col);
                    pass = (p > cur_thr) && (p != my_smax);
                }
                const uint32_t mask = __ballot_sync(0xffffffff, pass);
                if (!mask) {
                    return;
                }
                const int cnt = __popc(mask);
                const int off = __popc(mask & lane_lt);
                if (!used_fallback) {
                    if (w_hits + cnt <= k) {
                        if (pass) {
                            s_wbuf[warp][w_hits + off] = p;
                        }
                        w_hits += cnt;
                        int bp = 0;
                        if (lane == 0) {
                            bp = atomicAdd(&s_tot, cnt);
                        }
                        bp = __shfl_sync(0xffffffff, bp, 0);
                        if (pass && bp + off < 32) {
                            s_flat[bp + off] = p;
                        }
                        return;
                    }
                    used_fallback = true;
                    if (lane == 0) {
                        atomicAdd(&s_tot, 64);
                    }
                    __syncwarp();
                    my_val = (lane == 0) ? my_smax : 0ULL;
                    warp_topk_merge(my_val, lane < w_hits ? s_wbuf[warp][lane] : 0ULL, k, lane);
                    warp_topk_merge(my_val, pass ? p : 0ULL, k, lane);
                    cur_thr   = __shfl_sync(0xffffffff, my_val, k - 1);
                    cur_thr_o = (uint32_t) (cur_thr >> 32);
                    cur_thr_f = top_k_ordered_to_float(cur_thr_o);
                    cur_flt   = !isnan(cur_thr_f);
                    nbuf      = 0;
                    return;
                }
                if (nbuf + cnt <= 32) {
                    if (pass) {
                        s_wbuf[warp][nbuf + off] = p;
                    }
                    nbuf += cnt;
                    if (nbuf == 32) {
                        __syncwarp();
                        warp_topk_merge_uncond(my_val, s_wbuf[warp][lane], lane);
                        cur_thr   = __shfl_sync(0xffffffff, my_val, k - 1);
                        cur_thr_o = (uint32_t) (cur_thr >> 32);
                        cur_thr_f = top_k_ordered_to_float(cur_thr_o);
                        cur_flt   = !isnan(cur_thr_f);
                        nbuf      = 0;
                    }
                } else {
                    const int rem = 32 - nbuf;
                    if (pass && off < rem) {
                        s_wbuf[warp][nbuf + off] = p;
                    }
                    __syncwarp();
                    warp_topk_merge_uncond(my_val, s_wbuf[warp][lane], lane);
                    cur_thr   = __shfl_sync(0xffffffff, my_val, k - 1);
                    cur_thr_o = (uint32_t) (cur_thr >> 32);
                    cur_thr_f = top_k_ordered_to_float(cur_thr_o);
                    cur_flt   = !isnan(cur_thr_f);
                    if (pass && off >= rem) {
                        s_wbuf[warp][off - rem] = p;
                    }
                    nbuf = cnt - rem;
                }
            };

            const int sub         = ((uint32_t) (~my_smax) >> 5) & (n_sub - 1);
            const int n_chunks    = (ncols + 31) >> 5;
            const int full_chunks = ncols >> 5;
            const int l8          = lane & 7;
            const int g4          = lane >> 3;
            if (aligned4) {
                for (int ch_base = sub; ch_base < full_chunks; ch_base += 4 * n_sub) {
                    const int    ch   = ch_base + g4 * n_sub;
                    const bool   ok   = ch < full_chunks;
                    const int    c0   = (ch << 5) + (l8 << 2);
                    const float4 v4   = ok ? *(const float4 *) (row_src + c0) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    const bool   any4 = cur_flt
                        ? (ok && (!(v4.x < cur_thr_f) || !(v4.y < cur_thr_f) || !(v4.z < cur_thr_f) || !(v4.w < cur_thr_f)))
                        : (ok && (max(max(top_k_float_to_ordered(v4.x), top_k_float_to_ordered(v4.y)),
                                      max(top_k_float_to_ordered(v4.z), top_k_float_to_ordered(v4.w))) >= cur_thr_o));
                    if (__any_sync(0xffffffff, any4)) {
                        emit(ok, v4.x, c0 + 0);
                        emit(ok, v4.y, c0 + 1);
                        emit(ok, v4.z, c0 + 2);
                        emit(ok, v4.w, c0 + 3);
                    }
                }
                if (full_chunks < n_chunks && (full_chunks & (n_sub - 1)) == sub) {
                    const int  col = (full_chunks << 5) + lane;
                    const bool ok  = col < ncols;
                    emit(ok, ok ? row_src[col] : 0.0f, col);
                }
            } else {
                for (int ch = sub; ch < n_chunks; ch += n_sub) {
                    const int  col = (ch << 5) + lane;
                    const bool ok  = col < ncols;
                    emit(ok, ok ? row_src[col] : 0.0f, col);
                }
            }
            if (used_fallback && nbuf > 0) {
                __syncwarp();
                warp_topk_merge_uncond(my_val, lane < nbuf ? s_wbuf[warp][lane] : 0ULL, lane);
            }
        }
    }
    __syncthreads();

    const int tot = s_tot;
    if (tot <= 32) {
        if (warp == 0) {
            if (tot == k) {
                if (lane < k) {
                    rows.dst_row(row)[lane] = (int) (~(uint32_t) s_flat[lane]);
                }
            } else {
                uint64_t v = lane < tot ? s_flat[lane] : 0ULL;
                warp_sort_desc(v, lane);
                if (lane < k) {
                    rows.dst_row(row)[lane] = (int) (~(uint32_t) v);
                }
            }
        }
        return;
    }

    if (warp < k && !used_fallback) {
        my_val = (lane == 0) ? s_top_sub[warp] : 0ULL;
        if (w_hits > 0) {
            warp_topk_merge(my_val, lane < w_hits ? s_wbuf[warp][lane] : 0ULL, k, lane);
        }
    } else if (warp >= k) {
        my_val = 0ULL;
    }
    if (lane >= k) {
        my_val = 0ULL;
    }
    __syncthreads();
#pragma unroll
    for (int stride = 1; stride < NWARPS; stride <<= 1) {
        if ((warp & (2 * stride - 1)) == stride) {
            s_wbuf[warp][lane] = my_val;
        }
        __syncthreads();
        if ((warp & (2 * stride - 1)) == 0) {
            warp_topk_merge_sorted(my_val, s_wbuf[warp + stride], k, lane);
        }
        __syncthreads();
    }
    if (warp == 0 && lane < k) {
        rows.dst_row(row)[lane] = (int) (~(uint32_t) my_val);
    }
}

template <typename rows_t>
static void top_k_small_warp_cuda(
        ggml_cuda_pool & pool,
        const rows_t & rows, int ncols, int64_t nrows, int k, cudaStream_t stream) {
    constexpr int NWARPS1 = 4;
    const int n_chunks = (ncols + 31) >> 5;
    int n_sub = 32;
    while (n_sub * 2 <= 512 && n_sub * 2 <= n_chunks) {
        n_sub *= 2;
    }
    const int blocks_per_row = (n_sub + 4 * NWARPS1 - 1) / (4 * NWARPS1);

    ggml_cuda_pool_alloc<uint64_t> tmp_packed(pool, (size_t) nrows * n_sub);

    const dim3 grid1(blocks_per_row, (unsigned int) nrows, 1);
    ggml_cuda_kernel_launch(top_k_small_stage1<NWARPS1, rows_t>, {grid1, dim3(NWARPS1 * 32), 0, stream},
        rows, tmp_packed.get(), ncols, n_sub);
    if (k <= 16) {
        ggml_cuda_kernel_launch(top_k_small_stage2<16, rows_t>, {dim3((unsigned int) nrows), dim3(16 * 32), 0, stream},
            (const uint64_t *) tmp_packed.get(), rows, ncols, k, n_sub);
    } else {
        ggml_cuda_kernel_launch(top_k_small_stage2<32, rows_t>, {dim3((unsigned int) nrows), dim3(32 * 32), 0, stream},
            (const uint64_t *) tmp_packed.get(), rows, ncols, k, n_sub);
    }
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

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
static constexpr int top_k_radix_1blk_bs     = 1024;
static constexpr int top_k_radix_1blk_reg_v4 = 8; // 32 keys/thread = 32768 cols in registers

static __global__ void __launch_bounds__(top_k_radix_1blk_bs, 1) top_k_radix_single_block(
        const float * __restrict__ src,
        int * __restrict__ dst,
        int ncols,
        int k) {
    constexpr int BS     = top_k_radix_1blk_bs;
    constexpr int NBINS  = 2048;
    constexpr int NWARPS = BS / 32;
    constexpr int REG_V4 = top_k_radix_1blk_reg_v4;

    __shared__ int      hist[NBINS];
    __shared__ int      wt[NWARPS];
    __shared__ uint32_t s_sel[4];
    __shared__ int      s_tile_tot;

    const int row  = blockIdx.x;
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const float * row_src = src + (size_t) row * ncols;
    int *         row_dst = dst + (size_t) row * k;

    ggml_cuda_pdl_sync();
    ggml_cuda_pdl_lc();

    const int  nv4      = ncols >> 2;
    const int  ntail    = ncols & 3;
    const bool use_regs = (((uintptr_t) row_src) & 15u) == 0 && nv4 <= REG_V4 * BS;

    uint4    rkey[REG_V4];
    uint32_t tail_key = 0;
    int      n_v4     = 0;

    uint32_t prefix      = 0;
    uint32_t prefix_mask = 0;
    int      rem_rank    = k;
    bool     exact_done  = false;

    constexpr int      shifts[3] = { 21, 10, 0 };
    constexpr uint32_t masks[3]  = { 0x7FFu, 0x7FFu, 0x3FFu };

#pragma unroll
    for (int p = 0; p < 3; ++p) {
        const int      shift    = shifts[p];
        const uint32_t bin_mask = masks[p];
        const int      nbins    = (int) (bin_mask + 1u);

        hist[tid] = 0;
        if (tid + BS < nbins) {
            hist[tid + BS] = 0;
        }
        __syncthreads();

        if (p == 0 && use_regs) {
            const float4 * row_src4 = (const float4 *) row_src;
#pragma unroll
            for (int j = 0; j < REG_V4; ++j) {
                const int idx = j * BS + tid;
                if (idx < nv4) {
                    const float4 v  = row_src4[idx];
                    const uint4  ku = make_uint4(
                        top_k_float_to_ordered(v.x), top_k_float_to_ordered(v.y),
                        top_k_float_to_ordered(v.z), top_k_float_to_ordered(v.w));
                    rkey[j] = ku;
                    n_v4    = j + 1;
                    atomicAdd(&hist[ku.x >> 21], 1);
                    atomicAdd(&hist[ku.y >> 21], 1);
                    atomicAdd(&hist[ku.z >> 21], 1);
                    atomicAdd(&hist[ku.w >> 21], 1);
                }
            }
            if (tid < ntail) {
                tail_key = top_k_float_to_ordered(row_src[(nv4 << 2) + tid]);
                atomicAdd(&hist[tail_key >> 21], 1);
            }
        } else if (use_regs) {
#pragma unroll
            for (int j = 0; j < REG_V4; ++j) {
                if (j < n_v4) {
                    const uint4 ku = rkey[j];
                    if ((ku.x & prefix_mask) == prefix) atomicAdd(&hist[(ku.x >> shift) & bin_mask], 1);
                    if ((ku.y & prefix_mask) == prefix) atomicAdd(&hist[(ku.y >> shift) & bin_mask], 1);
                    if ((ku.z & prefix_mask) == prefix) atomicAdd(&hist[(ku.z >> shift) & bin_mask], 1);
                    if ((ku.w & prefix_mask) == prefix) atomicAdd(&hist[(ku.w >> shift) & bin_mask], 1);
                }
            }
            if (tid < ntail && (tail_key & prefix_mask) == prefix) {
                atomicAdd(&hist[(tail_key >> shift) & bin_mask], 1);
            }
        } else {
            for (int col = tid; col < ncols; col += BS) {
                const uint32_t key = top_k_float_to_ordered(row_src[col]);
                if (p == 0 || (key & prefix_mask) == prefix) {
                    atomicAdd(&hist[(key >> shift) & bin_mask], 1);
                }
            }
        }
        __syncthreads();

        int c0 = 0, c1 = 0;
        if (2 * tid < nbins) {
            c0 = hist[2 * tid];
            c1 = hist[2 * tid + 1];
        }
        const int c_tot = c0 + c1;
        int warp_suffix = c_tot;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const int other = __shfl_down_sync(0xffffffff, warp_suffix, off);
            if (lane + off < 32) {
                warp_suffix += other;
            }
        }
        if (lane == 0) {
            wt[warp] = warp_suffix;
        }
        __syncthreads();

        if (warp == 0) {
            const int wv = wt[lane];
            int wscan    = wv;
#pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const int other = __shfl_down_sync(0xffffffff, wscan, off);
                if (lane + off < 32) {
                    wscan += other;
                }
            }
            wt[lane] = wscan - wv;
        }
        __syncthreads();

        const int incl = warp_suffix + wt[warp];
        const int excl = incl - c_tot;
        if (excl < rem_rank && incl >= rem_rank) {
            const int      sj  = (excl + c1 >= rem_rank) ? 1 : 0;
            const int      sc  = sj ? c1 : c0;
            const int      e   = sj ? excl : (excl + c1);
            const uint32_t bin = (uint32_t) (2 * tid + sj);
            s_sel[0] = prefix | (bin << shift);
            s_sel[1] = prefix_mask | (bin_mask << shift);
            s_sel[2] = (uint32_t) (rem_rank - e);
            s_sel[3] = (uint32_t) sc;
        }
        __syncthreads();

        prefix      = s_sel[0];
        prefix_mask = s_sel[1];
        rem_rank    = (int) s_sel[2];
        if ((int) s_sel[3] == rem_rank) {
            exact_done = true;
            break;
        }
    }

    int my_gt = 0;
    if (use_regs) {
#pragma unroll
        for (int j = 0; j < REG_V4; ++j) {
            if (j < n_v4) {
                const uint4 ku = rkey[j];
                if (exact_done) {
                    my_gt += (ku.x >= prefix) + (ku.y >= prefix) + (ku.z >= prefix) + (ku.w >= prefix);
                } else {
                    my_gt += (ku.x > prefix) + (ku.y > prefix) + (ku.z > prefix) + (ku.w > prefix);
                }
            }
        }
        if (tid < ntail) {
            my_gt += exact_done ? (tail_key >= prefix) : (tail_key > prefix);
        }
    } else {
        for (int col = tid; col < ncols; col += BS) {
            const uint32_t key = top_k_float_to_ordered(row_src[col]);
            my_gt += exact_done ? (key >= prefix) : (key > prefix);
        }
    }

    int warp_gt = my_gt;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const int other = __shfl_up_sync(0xffffffff, warp_gt, off);
        if (lane >= off) {
            warp_gt += other;
        }
    }
    const int lane_gt_excl = warp_gt - my_gt;
    if (lane == 31) {
        wt[warp] = warp_gt;
    }
    __syncthreads();

    if (warp == 0) {
        const int wv = wt[lane];
        int wscan    = wv;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const int other = __shfl_up_sync(0xffffffff, wscan, off);
            if (lane >= off) {
                wscan += other;
            }
        }
        wt[lane] = wscan - wv;
    }
    __syncthreads();

    int dst_pos = wt[warp] + lane_gt_excl;
    if (use_regs) {
#pragma unroll
        for (int j = 0; j < REG_V4; ++j) {
            if (j < n_v4) {
                const int   c0 = (j * BS + tid) << 2;
                const uint4 ku = rkey[j];
                if (exact_done ? (ku.x >= prefix) : (ku.x > prefix)) row_dst[dst_pos++] = c0 + 0;
                if (exact_done ? (ku.y >= prefix) : (ku.y > prefix)) row_dst[dst_pos++] = c0 + 1;
                if (exact_done ? (ku.z >= prefix) : (ku.z > prefix)) row_dst[dst_pos++] = c0 + 2;
                if (exact_done ? (ku.w >= prefix) : (ku.w > prefix)) row_dst[dst_pos++] = c0 + 3;
            }
        }
        if (tid < ntail && (exact_done ? (tail_key >= prefix) : (tail_key > prefix))) {
            row_dst[dst_pos++] = (nv4 << 2) + tid;
        }
    } else {
        for (int col = tid; col < ncols; col += BS) {
            const uint32_t key = top_k_float_to_ordered(row_src[col]);
            if (exact_done ? (key >= prefix) : (key > prefix)) {
                row_dst[dst_pos++] = col;
            }
        }
    }

    // ties fill the last rem_rank slots in ascending column order
    if (!exact_done) {
        int tie_off = 0;
        for (int base = 0; base < ncols && tie_off < rem_rank; base += BS) {
            const int      col    = base + tid;
            const bool     is_tie = (col < ncols) && (top_k_float_to_ordered(row_src[col]) == prefix);
            const uint32_t mask   = __ballot_sync(0xffffffff, is_tie);
            if (lane == 0) {
                wt[warp] = __popc(mask);
            }
            __syncthreads();
            if (warp == 0) {
                const int wv = wt[lane];
                int wscan    = wv;
#pragma unroll
                for (int off = 1; off < 32; off <<= 1) {
                    const int other = __shfl_up_sync(0xffffffff, wscan, off);
                    if (lane >= off) {
                        wscan += other;
                    }
                }
                if (lane == 31) {
                    s_tile_tot = wscan;
                }
                wt[lane] = wscan - wv;
            }
            __syncthreads();
            const int pos = tie_off + wt[warp] + __popc(mask & ((1u << lane) - 1u));
            if (is_tie && pos < rem_rank) {
                row_dst[k - rem_rank + pos] = col;
            }
            tie_off += s_tile_tot;
            __syncthreads();
        }
    }
}
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

static void top_k_radix_cuda(
        ggml_cuda_pool & pool,
        const float * src, int * dst, int ncols, int64_t nrows, int k, cudaStream_t stream) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    const int nsm = ggml_cuda_info().devices[ggml_cuda_get_device()].nsm;
    if (k > 0 && (ncols <= top_k_radix_1blk_reg_v4 * 4 * top_k_radix_1blk_bs || nrows >= nsm / 2)) {
        const ggml_cuda_kernel_launch_params params(dim3((unsigned int) nrows, 1, 1), dim3(top_k_radix_1blk_bs, 1, 1), 0, stream);
        ggml_cuda_kernel_launch(top_k_radix_single_block, params, src, dst, ncols, k);
        return;
    }
#endif
    constexpr int BLOCK_SIZE = 256;
    constexpr int RADIX_BITS = 8;
    constexpr int NBINS = 1 << RADIX_BITS;
    const int blocks_per_row = (int) std::min<int64_t>(((int64_t) ncols + 1023) / 1024, top_k_radix_max_blocks);
    // each block of a row reads a contiguous range of whole tiles
    const int block_cols = (int) (((int64_t) ncols + blocks_per_row * BLOCK_SIZE - 1) / (blocks_per_row * BLOCK_SIZE) * BLOCK_SIZE);

    // chunk the rows to bound the histogram memory to 64 MB
    const int64_t chunk_nrows = ggml_cuda_chunk_nrows((size_t) blocks_per_row * NBINS * sizeof(int), nrows);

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

        // each pass selects the digit of the pass before it, so the gather selects the last digit itself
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

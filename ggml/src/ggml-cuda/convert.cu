#include "common-arch.cuh"
#include "common-context.cuh"
#include "common-launch.cuh"
#include "common-fastdiv.cuh"
#include "common-float.cuh"
#include "common-math.cuh"
#include "convert.cuh"
#include "dequantize.cuh"

#include <cstdint>
#include <mutex>
#include <vector>

#define CUDA_Q8_0_NE_ALIGN 2048

template <int qk, int qr, dequantize_kernel_t dequantize_kernel, typename dst_t>
static __global__ void dequantize_block(const void * __restrict__ vx, dst_t * __restrict__ y,
        const int64_t ne00, const int64_t ne01,
        const int64_t ne0203, const uint3 ne02,
        const int64_t s01, const int64_t s02, const int64_t s03) {
    const int64_t i00 = 2 * (int64_t(blockDim.x)*blockIdx.x + threadIdx.x);

    if (i00 >= ne00) {
        return;
    }

    for (int64_t i01 = blockIdx.y; i01 < ne01; i01 += gridDim.y) {
        for (int64_t i0203 = blockIdx.z; i0203 < ne0203; i0203 += gridDim.z) {
            const uint2 dm = fast_div_modulo((uint32_t)i0203, ne02);
            const int64_t i02 = dm.y;
            const int64_t i03 = dm.x;

            const int64_t ibx0 = i03*s03 + i02*s02 + i01*s01;

            const int64_t ib = ibx0 + i00/qk; // block index
            const int64_t iqs = (i00%qk)/qr; // quant index
            const int64_t iybs = i00 - i00%qk; // y block start index
            const int64_t y_offset = qr == 1 ? 1 : qk/2;

            // dequantize
            float2 v;
            dequantize_kernel(vx, ib, iqs, v);

            const int64_t iy0 = (i0203*ne01 + i01)*ne00 + iybs + iqs;
            y[iy0 + 0]        = ggml_cuda_cast<dst_t>(v.x);
            y[iy0 + y_offset] = ggml_cuda_cast<dst_t>(v.y);
        }
    }
}

// has_rows: rows of k elements, block (x, y) converts part y of row rows[x] (row 0 for x == n_rows, nothing for negative entries)
template <bool need_check, bool has_rows>
static __global__ void dequantize_block_q8_0_f16(const void * __restrict__ vx, half * __restrict__ y, const int64_t k,
        const int32_t * __restrict__ rows, const int64_t n_rows) {
#if __CUDA_ARCH__ >= GGML_CUDA_CC_PASCAL
    constexpr int nint = CUDA_Q8_0_NE_ALIGN/sizeof(int) + WARP_SIZE;

    const int64_t i01   = has_rows && blockIdx.x < n_rows ? rows[blockIdx.x] : 0;
    const int64_t ipart = has_rows ? blockIdx.y : blockIdx.x;

    if (i01 < 0) {
        return; // padding
    }

    const int64_t   i0 = CUDA_Q8_0_NE_ALIGN*ipart;
    const int * x0 = ((const int *) vx) + i01*(k/QK8_0)*sizeof(block_q8_0)/sizeof(int) + ipart * nint;
    half2 * y2 = (half2 *) (y + i01*k + i0);

    __shared__ int vals[nint];

#pragma unroll
    for (int ix0 = 0; ix0 < nint; ix0 += WARP_SIZE) {
        if (need_check && i0*sizeof(block_q8_0)/QK8_0 + sizeof(int)*(ix0 + threadIdx.x) >= k*sizeof(block_q8_0)/QK8_0) {
            break;
        }

        const int ix = ix0 + threadIdx.x;
        vals[ix] = x0[ix];
    }

    __syncthreads();

#pragma unroll
    for (int iy = 0; iy < CUDA_Q8_0_NE_ALIGN; iy += 2*WARP_SIZE) {
        if (need_check && i0 + iy + 2*threadIdx.x >= k) {
            return;
        }

        const half * b0 = ((const half  *) vals) + (sizeof(block_q8_0)/sizeof(half)) * ((iy + 2*threadIdx.x)/QK8_0);
        const half    d = *b0;
        struct alignas(2) i8x2 { int8_t x, y; };
        i8x2 qs;
        ggml_cuda_memcpy_1<2>(&qs, (const int8_t *) (b0 + 1) + 2*(threadIdx.x % (QK8_0/2)));

        y2[iy/2 + threadIdx.x] = __hmul2(make_half2(qs.x, qs.y), __half2half2(d));
    }
#else
    GGML_UNUSED_VARS(vx, y, k, rows, n_rows);
    NO_DEVICE_CODE;
#endif // __CUDA_ARCH__ >= GGML_CUDA_CC_PASCAL
}

template<typename dst_t>
static __global__ void dequantize_block_q4_0(const void * vx_ptr, dst_t * yy_ptr, int nb32) {
    const void * GGML_CUDA_RESTRICT vx = vx_ptr;
    dst_t * GGML_CUDA_RESTRICT yy = yy_ptr;
    ggml_cuda_pdl_lc();

    const int64_t i = blockIdx.x;

    // assume 32 threads
    const int64_t tid = threadIdx.x;
    const int64_t il  = tid/8;
    const int64_t ir  = tid%8;
    const int64_t ib = 8*i + ir;
    if (ib >= nb32) {
        return;
    }
    ggml_cuda_pdl_sync();

    dst_t * y = yy + 256*i + 32*ir + 4*il;

    const block_q4_0 * x = (const block_q4_0 *)vx + ib;
    const float d = __half2float(x->d);
    const float dm = -8*d;

    const uint8_t * q = x->qs + 4*il;

    for (int l = 0; l < 4; ++l) {
        y[l+ 0] = ggml_cuda_cast<dst_t>(d * (q[l] & 0xF) + dm);
        y[l+16] = ggml_cuda_cast<dst_t>(d * (q[l] >>  4) + dm);
    }
}

static __device__ __forceinline__ void dequantize_q4_0_f16_store4(const block_q4_0 * x, half * y, const int64_t il) {
    const float d  = __half2float(x->d);
    const float dm = -8.0f * d;

    const uint16_t * q16 = (const uint16_t *) (x->qs + 4*il);
    const uint32_t q4 = (uint32_t) q16[0] | ((uint32_t) q16[1] << 16);

    const half2 lo0 = __floats2half2_rn(fmaf(d, (float) ((q4 >>  0) & 0xF), dm), fmaf(d, (float) ((q4 >>  8) & 0xF), dm));
    const half2 lo1 = __floats2half2_rn(fmaf(d, (float) ((q4 >> 16) & 0xF), dm), fmaf(d, (float) ((q4 >> 24) & 0xF), dm));
    const half2 hi0 = __floats2half2_rn(fmaf(d, (float) ((q4 >>  4) & 0xF), dm), fmaf(d, (float) ((q4 >> 12) & 0xF), dm));
    const half2 hi1 = __floats2half2_rn(fmaf(d, (float) ((q4 >> 20) & 0xF), dm), fmaf(d, (float) ((q4 >> 28) & 0xF), dm));

    uint2 out_lo;
    out_lo.x = *reinterpret_cast<const uint32_t *>(&lo0);
    out_lo.y = *reinterpret_cast<const uint32_t *>(&lo1);
    uint2 out_hi;
    out_hi.x = *reinterpret_cast<const uint32_t *>(&hi0);
    out_hi.y = *reinterpret_cast<const uint32_t *>(&hi1);

    *reinterpret_cast<uint2 *>(y +  0) = out_lo;
    *reinterpret_cast<uint2 *>(y + 16) = out_hi;
}

// rows of ne00 elements, block (x, y) converts part y of row rows[x] (row 0 for x == n_rows, nothing for negative entries)
static __global__ void dequantize_block_q4_0_f16_rows(
        const void * __restrict__ vx, half * __restrict__ yy,
        const int64_t ne00, const int64_t ne01,
        const int32_t * __restrict__ rows, const int64_t n_rows) {
    const int64_t row = blockIdx.x < n_rows ? rows[blockIdx.x] : 0;
    if (row < 0 || row >= ne01) {
        return; // padding
    }

    const int64_t nb_row = ne00 / QK4_0;
    const int64_t ipart  = blockIdx.y;

    // assume 32 threads: 8 Q4_0 blocks (256 elements) per part
    const int64_t tid = threadIdx.x;
    const int64_t il  = tid / 8;
    const int64_t ir  = tid % 8;
    const int64_t ib  = 8*ipart + ir;
    if (ib >= nb_row) {
        return;
    }

    const block_q4_0 * x = (const block_q4_0 *) vx + row*nb_row + ib;
    half * y = yy + row*ne00 + 256*ipart + 32*ir + 4*il;

    dequantize_q4_0_f16_store4(x, y, il);
}

// Deduplicated row dequantization: one block handles all parts of rows[blockIdx.x], skipping duplicate rows via bitmap.
static __global__ void dequantize_block_q4_0_f16_rows_dedup(
        const void * __restrict__ vx, half * __restrict__ yy,
        const int64_t ne00, const int64_t ne01,
        const int32_t * __restrict__ rows, const int64_t n_rows,
        uint32_t * __restrict__ seen) {
    const int64_t row = blockIdx.x < n_rows ? rows[blockIdx.x] : 0;
    if (row < 0 || row >= ne01) {
        return;
    }

    __shared__ int claimed;
    if (threadIdx.x == 0) {
        const uint32_t bit = 1u << (row & 31);
        claimed = ((atomicOr(&seen[row >> 5], bit) & bit) == 0);
    }
    __syncthreads();
    if (!claimed) {
        return;
    }

    const int64_t nb_row = ne00 / QK4_0;
    const int64_t ipart  = threadIdx.x / 32;
    const int64_t tid    = threadIdx.x % 32;
    const int64_t il     = tid / 8;
    const int64_t ir     = tid % 8;
    const int64_t ib     = 8*ipart + ir;
    if (ib >= nb_row) {
        return;
    }

    const block_q4_0 * x = (const block_q4_0 *) vx + row*nb_row + ib;
    half * y = yy + row*ne00 + 256*ipart + 32*ir + 4*il;

    dequantize_q4_0_f16_store4(x, y, il);
}

template<typename dst_t>
static __global__ void dequantize_block_q4_1(const void * __restrict__ vx, dst_t * __restrict__ yy, int nb32) {

    const int64_t i = blockIdx.x;

    // assume 32 threads
    const int64_t tid = threadIdx.x;
    const int64_t il  = tid/8;
    const int64_t ir  = tid%8;
    const int64_t ib = 8*i + ir;
    if (ib >= nb32) {
        return;
    }

    dst_t * y = yy + 256*i + 32*ir + 4*il;

    const block_q4_1 * x = (const block_q4_1 *)vx + ib;
    const float2 d = __half22float2(x->dm);

    const uint8_t * q = x->qs + 4*il;

    for (int l = 0; l < 4; ++l) {
        y[l+ 0] = ggml_cuda_cast<dst_t>(d.x * (q[l] & 0xF) + d.y);
        y[l+16] = ggml_cuda_cast<dst_t>(d.x * (q[l] >>  4) + d.y);
    }
}

//================================== k-quants

template<typename dst_t>
static __global__ void dequantize_block_q2_K(const void * __restrict__ vx, dst_t * __restrict__ yy) {
    const int64_t i = blockIdx.x;

    dequantize_q2_K(vx, i, yy + i*QK_K, threadIdx.x);
}

template<typename dst_t>
static __global__ void dequantize_block_q3_K(const void * __restrict__ vx, dst_t * __restrict__ yy) {
    const int64_t i = blockIdx.x;

    dequantize_q3_K(vx, i, yy + i*QK_K, threadIdx.x);
}

template<typename dst_t>
static __global__ void dequantize_block_q4_K(const void * __restrict__ vx, dst_t * __restrict__ yy) {
    const int64_t i = blockIdx.x;

    dequantize_q4_K(vx, i, yy + i*QK_K, threadIdx.x);
}

template<typename dst_t>
static __global__ void dequantize_block_q5_K(const void * __restrict__ vx, dst_t * __restrict__ yy) {
    const int64_t i = blockIdx.x;

    dequantize_q5_K(vx, i, yy + i*QK_K, threadIdx.x);
}

template<typename dst_t>
static __global__ void dequantize_block_q6_K(const void * __restrict__ vx, dst_t * __restrict__ yy) {
    const int64_t i = blockIdx.x;

    dequantize_q6_K(vx, i, yy + i*QK_K, threadIdx.x);
}

template<typename dst_t>
static __global__ void dequantize_block_iq2_xxs(const void * __restrict__ vx, dst_t * __restrict__ yy) {
    const int64_t i = blockIdx.x;

    dequantize_iq2_xxs(vx, i, yy + i*QK_K, threadIdx.x);
}

template<typename dst_t>
static __global__ void dequantize_block_iq2_xs(const void * __restrict__ vx, dst_t * __restrict__ yy) {
    const int64_t i = blockIdx.x;

    dequantize_iq2_xs(vx, i, yy + i*QK_K, threadIdx.x);
}

template<typename dst_t>
static __global__ void dequantize_block_iq2_s(const void * __restrict__ vx, dst_t * __restrict__ yy) {
    const int64_t i = blockIdx.x;

    dequantize_iq2_s(vx, i, yy + i*QK_K, threadIdx.x);
}

template<typename dst_t>
static __global__ void dequantize_block_iq3_xxs(const void * __restrict__ vx, dst_t * __restrict__ yy) {
    const int64_t i = blockIdx.x;

    dequantize_iq3_xxs(vx, i, yy + i*QK_K, threadIdx.x);
}

template<typename dst_t>
static __global__ void dequantize_block_iq3_s(const void * __restrict__ vx, dst_t * __restrict__ yy) {
    const int64_t i = blockIdx.x;

    dequantize_iq3_s(vx, i, yy + i*QK_K, threadIdx.x);
}

template<typename dst_t>
static __global__ void dequantize_block_iq1_s(const void * __restrict__ vx, dst_t * __restrict__ yy) {
    const int64_t i = blockIdx.x;

    dequantize_iq1_s(vx, i, yy + i*QK_K, threadIdx.x);
}

template<typename dst_t>
static __global__ void dequantize_block_iq1_m(const void * __restrict__ vx, dst_t * __restrict__ yy) {
    const int64_t i = blockIdx.x;

    dequantize_iq1_m(vx, i, yy + i*QK_K, threadIdx.x);
}

template<typename dst_t>
static __global__ void dequantize_block_iq4_nl(const void * __restrict__ vx, dst_t * __restrict__ yy, int nb32) {
    const int64_t i = blockIdx.x;

    const int64_t ib = 8*i + threadIdx.x%8;
    if (ib >= nb32) {
        return;
    }

    dequantize_iq4_nl(vx, i, yy + i*QK_K, threadIdx.x);
}

template<typename dst_t>
static __global__ void dequantize_block_iq4_xs(const void * __restrict__ vx, dst_t * __restrict__ yy) {
    const int64_t i = blockIdx.x;

    dequantize_iq4_xs(vx, i, yy + i*QK_K, threadIdx.x);
}

template<typename dst_t>
static __global__ void dequantize_block_mxfp4(const void * __restrict__ vx, dst_t * __restrict__ yy) {
    const int64_t i = blockIdx.x;

    dequantize_mxfp4(vx, i, yy + i*QK_K, threadIdx.x);
}

template <int qk, int qr, dequantize_kernel_t dequantize_kernel, typename dst_t>
static void dequantize_block_cuda(const void * vx, dst_t * y,
        const int64_t ne00, const int64_t ne01, const int64_t ne02, const int64_t ne03,
        const int64_t s01, const int64_t s02, const int64_t s03, cudaStream_t stream) {
    const int64_t ne0203 = ne02*ne03;
    const uint3 ne02_fdv = init_fastdiv_values(ne02);
    const dim3 num_blocks((ne00 + 2*CUDA_DEQUANTIZE_BLOCK_SIZE - 1) / (2*CUDA_DEQUANTIZE_BLOCK_SIZE), (int)std::min(ne01, (int64_t)65535), (int)std::min(ne0203, (int64_t)65535));
    dequantize_block<qk, qr, dequantize_kernel><<<num_blocks, CUDA_DEQUANTIZE_BLOCK_SIZE, 0, stream>>>
        (vx, y, ne00, ne01, ne0203, ne02_fdv, s01, s02, s03);
}

template <int qk, int qr, dequantize_kernel_t dequantize_kernel, typename dst_t>
static void dequantize_block_cont_cuda(const void * __restrict__ vx, dst_t * __restrict__ y, const int64_t k, cudaStream_t stream) {
    dequantize_block_cuda<qk, qr, dequantize_kernel, dst_t>(vx, y, k, 1, 1, 1, k/qk, k/qk, k/qk, stream);
}

static void dequantize_block_q8_0_f16_cuda(const void * __restrict__ vx, half * __restrict__ y, const int64_t k, cudaStream_t stream) {
    const int num_blocks = (k + CUDA_Q8_0_NE_ALIGN - 1) / CUDA_Q8_0_NE_ALIGN;
    if (k % CUDA_Q8_0_NE_ALIGN == 0) {
        const bool need_check = false;
        dequantize_block_q8_0_f16<need_check, false><<<num_blocks, WARP_SIZE, 0, stream>>>(vx, y, k, nullptr, 0);
    } else {
        const bool need_check = true;
        dequantize_block_q8_0_f16<need_check, false><<<num_blocks, WARP_SIZE, 0, stream>>>(vx, y, k, nullptr, 0);
    }
}

// for ne01 contiguous rows of ne00 elements, converts only the rows in rows[0..n_rows) and row 0
static void dequantize_block_q8_0_f16_rows_cuda(const void * vx, half * y, const int64_t ne00, const int64_t ne01,
        const int32_t * rows, const int64_t n_rows, cudaStream_t stream) {
    const int64_t nparts     = (ne00 + CUDA_Q8_0_NE_ALIGN - 1) / CUDA_Q8_0_NE_ALIGN;
    const int64_t nparts_all = (ne00*ne01 + CUDA_Q8_0_NE_ALIGN - 1) / CUDA_Q8_0_NE_ALIGN;
    // convert all of the data if that needs fewer blocks (not elements), so this never launches more blocks than the full conversion
    // the kernel reads int so a row has to start at a multiple of sizeof(int)
    if ((n_rows + 1)*nparts >= nparts_all || nparts > 65535 || (ne00/QK8_0*sizeof(block_q8_0)) % sizeof(int) != 0) {
        dequantize_block_q8_0_f16_cuda(vx, y, ne00*ne01, stream);
        return;
    }
    const dim3 num_blocks(n_rows + 1, nparts, 1);
    if (ne00 % CUDA_Q8_0_NE_ALIGN == 0) {
        const bool need_check = false;
        dequantize_block_q8_0_f16<need_check, true><<<num_blocks, WARP_SIZE, 0, stream>>>(vx, y, ne00, rows, n_rows);
    } else {
        const bool need_check = true;
        dequantize_block_q8_0_f16<need_check, true><<<num_blocks, WARP_SIZE, 0, stream>>>(vx, y, ne00, rows, n_rows);
    }
}

template<typename dst_t>
static void dequantize_row_q2_K_cuda(const void * vx, dst_t * y, const int64_t k, cudaStream_t stream) {
    const int nb = k / QK_K;
    dequantize_block_q2_K<<<nb, 64, 0, stream>>>(vx, y);
}

template<typename dst_t>
static void dequantize_row_q3_K_cuda(const void * vx, dst_t * y, const int64_t k, cudaStream_t stream) {
    const int nb = k / QK_K;
    dequantize_block_q3_K<<<nb, 64, 0, stream>>>(vx, y);
}

static __global__ void dequantize_block_q4_0_f16(const void * vx, half * yy, const int64_t nb32) {
    ggml_cuda_pdl_lc();
    const int64_t i  = (int64_t) blockIdx.x*blockDim.x + threadIdx.x;
    const int64_t ib = i / 4;
    if (ib >= nb32) {
        return;
    }
    ggml_cuda_pdl_sync();
    dequantize_q4_0_f16_store4((const block_q4_0 *) vx + ib, yy + 32*ib + 4*(i % 4), i % 4);
}

template<typename dst_t>
static void dequantize_row_q4_0_cuda(const void * vx, dst_t * y, const int64_t k, cudaStream_t stream) {
    const int nb32 = k / 32;
    const int nb = (k + 255) / 256;
    if constexpr (std::is_same_v<dst_t, half>) {
        ggml_cuda_kernel_launch(dequantize_block_q4_0_f16, {dim3((unsigned int) ((4*nb32 + 255) / 256)), dim3(256), 0, stream}, vx, y, (int64_t) nb32);
        return;
    }
    ggml_cuda_kernel_launch(dequantize_block_q4_0<dst_t>, {dim3(nb), dim3(32), 0, stream}, vx, y, nb32);
}

// Per-stream 64 KiB deduplication bitmap (covers up to 524,288 KV rows) for sparse Q4_0 row dequantization.
static uint32_t * dequantize_q4_0_rows_seen_bitmap(const int device, cudaStream_t stream, const int64_t ne01) {
    constexpr int64_t MAX_ROWS = 524288;
    constexpr size_t  NBYTES   = (MAX_ROWS / 32) * sizeof(uint32_t);
    if (ne01 <= 0 || ne01 > MAX_ROWS) {
        return nullptr;
    }
    struct entry {
        int          device = -1;
        cudaStream_t stream = nullptr;
        uint32_t   * ptr    = nullptr;
    };
    static std::mutex mtx;
    static std::vector<entry> cache;

    std::lock_guard<std::mutex> lock(mtx);
    for (const auto & e : cache) {
        if (e.device == device && e.stream == stream) {
            return e.ptr;
        }
    }
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap_status) != cudaSuccess || cap_status != cudaStreamCaptureStatusNone) {
        return nullptr;
    }
    uint32_t * ptr = nullptr;
    if (cudaMalloc(&ptr, NBYTES) != cudaSuccess) {
        return nullptr;
    }
    cache.push_back({device, stream, ptr});
    return ptr;
}

// for ne01 contiguous rows of ne00 elements, converts only the rows in rows[0..n_rows) and row 0
static void dequantize_block_q4_0_f16_rows_cuda(const void * vx, half * y, const int64_t ne00, const int64_t ne01,
        const int32_t * rows, const int64_t n_rows, cudaStream_t stream) {
    const int64_t nb_row     = ne00 / QK4_0;
    const int64_t nparts     = (nb_row + 7) / 8;
    const int64_t nparts_all = (ne00*ne01 + 255) / 256;
    if ((n_rows + 1)*nparts >= nparts_all || nparts > 65535 || ne00 % QK4_0 != 0) {
        dequantize_row_q4_0_cuda<half>(vx, y, ne00*ne01, stream);
        return;
    }
    if (n_rows >= 256 && nparts <= 8) {
        int device = 0;
        if (cudaGetDevice(&device) == cudaSuccess) {
            uint32_t * seen = dequantize_q4_0_rows_seen_bitmap(device, stream, ne01);
            if (seen != nullptr) {
                const size_t nwords = (size_t) ((ne01 + 31) / 32);
                CUDA_CHECK(cudaMemsetAsync(seen, 0, nwords * sizeof(uint32_t), stream));
                const dim3 num_blocks((unsigned int) (n_rows + 1), 1, 1);
                const dim3 block_dims((unsigned int) (32 * nparts), 1, 1);
                dequantize_block_q4_0_f16_rows_dedup<<<num_blocks, block_dims, 0, stream>>>(
                    vx, y, ne00, ne01, rows, n_rows, seen);
                return;
            }
        }
    }
    const dim3 num_blocks(n_rows + 1, nparts, 1);
    dequantize_block_q4_0_f16_rows<<<num_blocks, 32, 0, stream>>>(vx, y, ne00, ne01, rows, n_rows);
}

// the K and V rows of one deduplicated row list in one launch: the first half of a block converts the K row, the second the V row
// a warp per entry of rows, entry n_live is row 0, a row is converted once unless the entries are unique
template <bool unique>
static __global__ void dequantize_q4_0_f16_rows_kv_warp(
        const void * __restrict__ vk, half * __restrict__ yk, const void * __restrict__ vv, half * __restrict__ yv,
        const int64_t ne00, const int64_t ne01,
        const int32_t * __restrict__ rows, const int64_t n_rows,
        uint32_t * __restrict__ seen, const int32_t * __restrict__ n_rows_dev) {
    ggml_cuda_pdl_sync();

    const int     lane   = threadIdx.x % WARP_SIZE;
    const int64_t nwarps = (int64_t) gridDim.x*blockDim.x / WARP_SIZE;
    const int64_t nb_row = ne00 / QK4_0;
    const int64_t nparts = (nb_row + 7) / 8;
    const int     il     = lane / 8;
    const int     ir     = lane % 8;
    const int64_t n_live = n_rows_dev ? min((int64_t) *n_rows_dev, n_rows) : n_rows;

    for (int64_t e = ((int64_t) blockIdx.x*blockDim.x + threadIdx.x) / WARP_SIZE; e <= n_live; e += nwarps) {
        const int64_t row = e < n_live ? rows[e] : 0;
        if (row < 0 || row >= ne01) {
            continue;
        }
        if constexpr (!unique) {
            uint32_t claimed = 0;
            if (lane == 0) {
                const uint32_t bit = 1u << (row & 31);
                claimed = (atomicOr(&seen[row >> 5], bit) & bit) == 0;
            }
            if (!__shfl_sync(0xffffffff, claimed, 0)) {
                continue;
            }
        }
        for (int64_t p = 0; p < 2*nparts; ++p) {
            const bool    is_v  = p >= nparts;
            const int64_t ipart = is_v ? p - nparts : p;
            const int64_t ib    = 8*ipart + ir;
            if (ib < nb_row) {
                const block_q4_0 * x = (const block_q4_0 *) (is_v ? vv : vk) + row*nb_row + ib;
                half * y = (is_v ? yv : yk) + row*ne00 + 256*ipart + 32*ir + 4*il;
                dequantize_q4_0_f16_store4(x, y, il);
            }
        }
    }
    __syncthreads();
    ggml_cuda_pdl_lc();
}

bool ggml_cuda_q4_0_f16_rows_kv(const void * xk, half * yk, const void * xv, half * yv, const int64_t ne00, const int64_t ne01,
        const int32_t * rows, const int64_t n_rows, const bool unique, cudaStream_t stream, const int32_t * n_rows_dev) {
    const int64_t nb_row     = ne00 / QK4_0;
    const int64_t nparts     = (nb_row + 7) / 8;
    const int64_t nparts_all = (ne00*ne01 + 255) / 256;
    if ((n_rows + 1)*nparts >= nparts_all || nparts > 8 || n_rows < 256 || ne00 % QK4_0 != 0) {
        return false;
    }
    int device = 0;
    if (cudaGetDevice(&device) != cudaSuccess) {
        return false;
    }
    constexpr int warps_per_block = 8;
    const int64_t max_blocks = (int64_t) ggml_cuda_info().devices[device].nsm * 4;
    const dim3 num_blocks((unsigned int) std::min((n_rows + warps_per_block) / warps_per_block, max_blocks), 1, 1);
    const dim3 block_dims(warps_per_block*WARP_SIZE, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params(num_blocks, block_dims, 0, stream);
    if (unique) {
        ggml_cuda_kernel_launch(dequantize_q4_0_f16_rows_kv_warp<true>, launch_params,
            xk, yk, xv, yv, ne00, ne01, rows, n_rows, (uint32_t *) nullptr, n_rows_dev);
        return true;
    }
    uint32_t * seen = dequantize_q4_0_rows_seen_bitmap(device, stream, ne01);
    if (seen == nullptr) {
        return false;
    }
    const size_t nwords = (size_t) ((ne01 + 31) / 32);
    CUDA_CHECK(cudaMemsetAsync(seen, 0, nwords * sizeof(uint32_t), stream));
    ggml_cuda_kernel_launch(dequantize_q4_0_f16_rows_kv_warp<false>, launch_params,
        xk, yk, xv, yv, ne00, ne01, rows, n_rows, seen, n_rows_dev);
    return true;
}

template<typename dst_t>
static void dequantize_row_q4_1_cuda(const void * vx, dst_t * y, const int64_t k, cudaStream_t stream) {
    const int nb32 = k / 32;
    const int nb = (k + 255) / 256;
    dequantize_block_q4_1<<<nb, 32, 0, stream>>>(vx, y, nb32);
}

template<typename dst_t>
static void dequantize_row_q4_K_cuda(const void * vx, dst_t * y, const int64_t k, cudaStream_t stream) {
    const int nb = k / QK_K;
    dequantize_block_q4_K<<<nb, 32, 0, stream>>>(vx, y);
}

template<typename dst_t>
static void dequantize_row_q5_K_cuda(const void * vx, dst_t * y, const int64_t k, cudaStream_t stream) {
    const int nb = k / QK_K;
    dequantize_block_q5_K<<<nb, 64, 0, stream>>>(vx, y);
}

template<typename dst_t>
static void dequantize_row_q6_K_cuda(const void * vx, dst_t * y, const int64_t k, cudaStream_t stream) {
    const int nb = k / QK_K;
    dequantize_block_q6_K<<<nb, 64, 0, stream>>>(vx, y);
}

template<typename dst_t>
static void dequantize_row_iq2_xxs_cuda(const void * vx, dst_t * y, const int64_t k, cudaStream_t stream) {
    const int nb = k / QK_K;
    dequantize_block_iq2_xxs<<<nb, 32, 0, stream>>>(vx, y);
}

template<typename dst_t>
static void dequantize_row_iq2_xs_cuda(const void * vx, dst_t * y, const int64_t k, cudaStream_t stream) {
    const int nb = k / QK_K;
    dequantize_block_iq2_xs<<<nb, 32, 0, stream>>>(vx, y);
}

template<typename dst_t>
static void dequantize_row_iq2_s_cuda(const void * vx, dst_t * y, const int64_t k, cudaStream_t stream) {
    const int nb = k / QK_K;
    dequantize_block_iq2_s<<<nb, 32, 0, stream>>>(vx, y);
}

template<typename dst_t>
static void dequantize_row_iq3_xxs_cuda(const void * vx, dst_t * y, const int64_t k, cudaStream_t stream) {
    const int nb = k / QK_K;
    dequantize_block_iq3_xxs<<<nb, 32, 0, stream>>>(vx, y);
}

template<typename dst_t>
static void dequantize_row_iq3_s_cuda(const void * vx, dst_t * y, const int64_t k, cudaStream_t stream) {
    const int nb = k / QK_K;
    dequantize_block_iq3_s<<<nb, 32, 0, stream>>>(vx, y);
}

template<typename dst_t>
static void dequantize_row_iq1_s_cuda(const void * vx, dst_t * y, const int64_t k, cudaStream_t stream) {
    const int nb = k / QK_K;
    dequantize_block_iq1_s<<<nb, 32, 0, stream>>>(vx, y);
}

template<typename dst_t>
static void dequantize_row_iq4_nl_cuda(const void * vx, dst_t * y, const int64_t k, cudaStream_t stream) {
    const int nb32 = k / QK4_NL;
    const int nb = (k + QK_K - 1) / QK_K;
    dequantize_block_iq4_nl<<<nb, 32, 0, stream>>>(vx, y, nb32);
}

template<typename dst_t>
static void dequantize_row_iq1_m_cuda(const void * vx, dst_t * y, const int64_t k, cudaStream_t stream) {
    const int nb = k / QK_K;
    dequantize_block_iq1_m<<<nb, 32, 0, stream>>>(vx, y);
}

template<typename dst_t>
static void dequantize_row_iq4_xs_cuda(const void * vx, dst_t * y, const int64_t k, cudaStream_t stream) {
    const int nb = (k + QK_K - 1) / QK_K;
    dequantize_block_iq4_xs<<<nb, 32, 0, stream>>>(vx, y);
}

template<typename dst_t>
static void dequantize_row_mxfp4_cuda(const void * vx, dst_t * y, const int64_t k, cudaStream_t stream) {
    const int nb = (k + QK_K - 1) / QK_K;
    dequantize_block_mxfp4<<<nb, 32, 0, stream>>>(vx, y);
}

template <typename dst_t>
static __global__ void dequantize_block_nvfp4(
        const void * __restrict__ vx,
        dst_t * __restrict__ yy,
        const int64_t ne) {
    const int64_t i = (int64_t) blockIdx.x*blockDim.y + threadIdx.y;
    const int     tid = threadIdx.x;

    const int64_t base = i * QK_NVFP4;
    if (base >= ne) {
        return;
    }

    const block_nvfp4 * x = (const block_nvfp4 *) vx;
    const block_nvfp4 & xb = x[i];

    const int sub = tid / (QK_NVFP4_SUB / 2);
    const int j = tid % (QK_NVFP4_SUB / 2);

    const float d = ggml_cuda_ue4m3_to_fp32(xb.d[sub]);
    const uint8_t q = xb.qs[sub * (QK_NVFP4_SUB / 2) + j];

    const int64_t y0 = base + sub * QK_NVFP4_SUB + j;
    const int64_t y1 = y0 + QK_NVFP4_SUB / 2;

    yy[y0] = ggml_cuda_cast<dst_t>(d * kvalues_mxfp4[q & 0x0F]);
    yy[y1] = ggml_cuda_cast<dst_t>(d * kvalues_mxfp4[q >> 4]);
}

template <typename dst_t>
static void dequantize_row_nvfp4_cuda(
        const void * vx,
        dst_t * y,
        const int64_t k,
        cudaStream_t stream) {
    GGML_ASSERT(k % QK_NVFP4 == 0);
    const int nb = k / QK_NVFP4;
    dequantize_block_nvfp4<<<(nb + 7)/8, dim3(32, 8), 0, stream>>>(vx, y, k);
}
template <typename src_t, typename dst_t>
static __global__ void convert_unary(
        const void * __restrict__ vx, dst_t * __restrict__ y, const int64_t ne00, const int64_t ne01,
        const int64_t ne0203, const uint3 ne02,
        const int64_t s01, const int64_t s02, const int64_t s03) {
    const int64_t i00 = (int64_t)blockDim.x*blockIdx.x + threadIdx.x;

    if (i00 >= ne00) {
        return;
    }

    const src_t * x = (const src_t *) vx;

    for (int64_t i01 = blockIdx.y; i01 < ne01; i01 += gridDim.y) {
        for (int64_t i0203 = blockIdx.z; i0203 < ne0203; i0203 += gridDim.z) {
            const uint2 dm = fast_div_modulo((uint32_t)i0203, ne02);
            const int64_t i02 = dm.y;
            const int64_t i03 = dm.x;

            const int64_t ix = i03*s03 + i02*s02 + i01*s01 + i00;
            const int64_t iy = (i0203*ne01 + i01)*ne00 + i00;
            y[iy] = ggml_cuda_cast<dst_t>(x[ix]);
        }
    }
}

template <typename T> struct alignas(sizeof(T)*4) cvt_vec4 { T v[4]; };

// four elements per thread, so a warp moves 512B (RDNA) / 1k (CDNA) per load
template <typename src_t, typename dst_t>
static __global__ void convert_unary_cont_vec4(
        const void * __restrict__ vx, dst_t * __restrict__ y, const int64_t k4) {
    const int64_t i = (int64_t)blockDim.x*blockIdx.x + threadIdx.x;

    if (i >= k4) {
        return;
    }

    const cvt_vec4<src_t> xv = ((const cvt_vec4<src_t> *) vx)[i];

    cvt_vec4<dst_t> yv;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        yv.v[j] = ggml_cuda_cast<dst_t>(xv.v[j]);
    }

    ((cvt_vec4<dst_t> *) y)[i] = yv;
}

template <typename src_t, typename dst_t>
static void convert_unary_cuda(const void * vx, dst_t * y,
        const int64_t ne00, const int64_t ne01, const int64_t ne02, const int64_t ne03,
        const int64_t s01, const int64_t s02, const int64_t s03, cudaStream_t stream) {
    const int64_t ne0203 = ne02*ne03;
    const uint3 ne02_fdv = init_fastdiv_values(ne02);
    const dim3 num_blocks((ne00 + CUDA_DEQUANTIZE_BLOCK_SIZE - 1) / CUDA_DEQUANTIZE_BLOCK_SIZE, (int)std::min(ne01, (int64_t)65535), (int)std::min(ne0203, (int64_t)65535));
    convert_unary<src_t><<<num_blocks, CUDA_DEQUANTIZE_BLOCK_SIZE, 0, stream>>>
        (vx, y, ne00, ne01, ne0203, ne02_fdv, s01, s02, s03);
}

template <typename src_t, typename dst_t>
static void convert_unary_cont_cuda(const void * vx, dst_t * y, const int64_t k, cudaStream_t stream) {
    if (k % 4 == 0 &&
        (uintptr_t) vx % alignof(cvt_vec4<src_t>) == 0 &&
        (uintptr_t) y  % alignof(cvt_vec4<dst_t>) == 0) {
        const int64_t k4 = k/4;
        const int64_t num_blocks = (k4 + CUDA_DEQUANTIZE_BLOCK_SIZE - 1) / CUDA_DEQUANTIZE_BLOCK_SIZE;
        convert_unary_cont_vec4<src_t, dst_t><<<num_blocks, CUDA_DEQUANTIZE_BLOCK_SIZE, 0, stream>>>(vx, y, k4);
        return;
    }

    convert_unary_cuda<src_t>(vx, y, k, 1, 1, 1, k, k, k, stream);
}

to_bf16_cuda_t ggml_get_to_bf16_cuda(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q1_0:
            return dequantize_block_cont_cuda<QK1_0, QR1_0, dequantize_q1_0>;
        case GGML_TYPE_Q2_0:
            return dequantize_block_cont_cuda<QK2_0, QR2_0, dequantize_q2_0>;
        case GGML_TYPE_TQ1_0:
            return dequantize_block_cont_cuda<QK_K, QR_TQ1_0, dequantize_tq1_0>;
        case GGML_TYPE_TQ2_0:
            return dequantize_block_cont_cuda<QK_K, QR_TQ2_0, dequantize_tq2_0>;
        case GGML_TYPE_Q4_0:
            return dequantize_row_q4_0_cuda;
        case GGML_TYPE_Q4_1:
            return dequantize_row_q4_1_cuda;
        case GGML_TYPE_Q5_0:
            return dequantize_block_cont_cuda<QK5_0, QR5_0, dequantize_q5_0>;
        case GGML_TYPE_Q5_1:
            return dequantize_block_cont_cuda<QK5_1, QR5_1, dequantize_q5_1>;
        case GGML_TYPE_Q8_0:
            return dequantize_block_cont_cuda<QK8_0, QR8_0, dequantize_q8_0>;
        case GGML_TYPE_Q2_K:
            return dequantize_row_q2_K_cuda;
        case GGML_TYPE_Q3_K:
            return dequantize_row_q3_K_cuda;
        case GGML_TYPE_Q4_K:
            return dequantize_row_q4_K_cuda;
        case GGML_TYPE_Q5_K:
            return dequantize_row_q5_K_cuda;
        case GGML_TYPE_Q6_K:
            return dequantize_row_q6_K_cuda;
        case GGML_TYPE_IQ2_XXS:
            return dequantize_row_iq2_xxs_cuda;
        case GGML_TYPE_IQ2_XS:
            return dequantize_row_iq2_xs_cuda;
        case GGML_TYPE_IQ2_S:
            return dequantize_row_iq2_s_cuda;
        case GGML_TYPE_IQ3_XXS:
            return dequantize_row_iq3_xxs_cuda;
        case GGML_TYPE_IQ1_S:
            return dequantize_row_iq1_s_cuda;
        case GGML_TYPE_IQ1_M:
            return dequantize_row_iq1_m_cuda;
        case GGML_TYPE_IQ4_NL:
            return dequantize_row_iq4_nl_cuda;
        case GGML_TYPE_IQ4_XS:
            return dequantize_row_iq4_xs_cuda;
        case GGML_TYPE_IQ3_S:
            return dequantize_row_iq3_s_cuda;
        case GGML_TYPE_MXFP4:
            return dequantize_row_mxfp4_cuda;
        case GGML_TYPE_NVFP4:
            return dequantize_row_nvfp4_cuda;
        case GGML_TYPE_F8_E4M3:
            return convert_unary_cont_cuda<ggml_fp8_e4m3_t>;
        case GGML_TYPE_F32:
            return convert_unary_cont_cuda<float>;
        case GGML_TYPE_F16:
            return convert_unary_cont_cuda<half>;
        default:
            return nullptr;
    }
}

to_fp16_cuda_t ggml_get_to_fp16_cuda(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q1_0:
            return dequantize_block_cont_cuda<QK1_0, QR1_0, dequantize_q1_0>;
        case GGML_TYPE_Q2_0:
            return dequantize_block_cont_cuda<QK2_0, QR2_0, dequantize_q2_0>;
        case GGML_TYPE_TQ1_0:
            return dequantize_block_cont_cuda<QK_K, QR_TQ1_0, dequantize_tq1_0>;
        case GGML_TYPE_TQ2_0:
            return dequantize_block_cont_cuda<QK_K, QR_TQ2_0, dequantize_tq2_0>;
        case GGML_TYPE_Q4_0:
            return dequantize_row_q4_0_cuda;
        case GGML_TYPE_Q4_1:
            return dequantize_row_q4_1_cuda;
        case GGML_TYPE_Q5_0:
            return dequantize_block_cont_cuda<QK5_0, QR5_0, dequantize_q5_0>;
        case GGML_TYPE_Q5_1:
            return dequantize_block_cont_cuda<QK5_1, QR5_1, dequantize_q5_1>;
        case GGML_TYPE_Q8_0:
            if (fp16_available(ggml_cuda_info().devices[ggml_cuda_get_device()].cc)) {
                return dequantize_block_q8_0_f16_cuda;
            }
            return dequantize_block_cont_cuda<QK8_0, QR8_0, dequantize_q8_0>;
        case GGML_TYPE_Q2_K:
            return dequantize_row_q2_K_cuda;
        case GGML_TYPE_Q3_K:
            return dequantize_row_q3_K_cuda;
        case GGML_TYPE_Q4_K:
            return dequantize_row_q4_K_cuda;
        case GGML_TYPE_Q5_K:
            return dequantize_row_q5_K_cuda;
        case GGML_TYPE_Q6_K:
            return dequantize_row_q6_K_cuda;
        case GGML_TYPE_IQ2_XXS:
            return dequantize_row_iq2_xxs_cuda;
        case GGML_TYPE_IQ2_XS:
            return dequantize_row_iq2_xs_cuda;
        case GGML_TYPE_IQ2_S:
            return dequantize_row_iq2_s_cuda;
        case GGML_TYPE_IQ3_XXS:
            return dequantize_row_iq3_xxs_cuda;
        case GGML_TYPE_IQ1_S:
            return dequantize_row_iq1_s_cuda;
        case GGML_TYPE_IQ1_M:
            return dequantize_row_iq1_m_cuda;
        case GGML_TYPE_IQ4_NL:
            return dequantize_row_iq4_nl_cuda;
        case GGML_TYPE_IQ4_XS:
            return dequantize_row_iq4_xs_cuda;
        case GGML_TYPE_IQ3_S:
            return dequantize_row_iq3_s_cuda;
        case GGML_TYPE_MXFP4:
            return dequantize_row_mxfp4_cuda;
        case GGML_TYPE_NVFP4:
            return dequantize_row_nvfp4_cuda;
        case GGML_TYPE_F8_E4M3:
            return convert_unary_cont_cuda<ggml_fp8_e4m3_t>;
        case GGML_TYPE_F32:
            return convert_unary_cont_cuda<float>;
        case GGML_TYPE_BF16:
            return convert_unary_cont_cuda<nv_bfloat16>;
        default:
            return nullptr;
    }
}

to_fp32_cuda_t ggml_get_to_fp32_cuda(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q1_0:
            return dequantize_block_cont_cuda<QK1_0, QR1_0, dequantize_q1_0>;
        case GGML_TYPE_Q2_0:
            return dequantize_block_cont_cuda<QK2_0, QR2_0, dequantize_q2_0>;
        case GGML_TYPE_TQ1_0:
            return dequantize_block_cont_cuda<QK_K, QR_TQ1_0, dequantize_tq1_0>;
        case GGML_TYPE_TQ2_0:
            return dequantize_block_cont_cuda<QK_K, QR_TQ2_0, dequantize_tq2_0>;
        case GGML_TYPE_Q4_0:
            return dequantize_row_q4_0_cuda;
        case GGML_TYPE_Q4_1:
            return dequantize_row_q4_1_cuda;
        case GGML_TYPE_Q5_0:
            return dequantize_block_cont_cuda<QK5_0, QR5_0, dequantize_q5_0>;
        case GGML_TYPE_Q5_1:
            return dequantize_block_cont_cuda<QK5_1, QR5_1, dequantize_q5_1>;
        case GGML_TYPE_Q8_0:
            return dequantize_block_cont_cuda<QK8_0, QR8_0, dequantize_q8_0>;
        case GGML_TYPE_Q2_K:
            return dequantize_row_q2_K_cuda;
        case GGML_TYPE_Q3_K:
            return dequantize_row_q3_K_cuda;
        case GGML_TYPE_Q4_K:
            return dequantize_row_q4_K_cuda;
        case GGML_TYPE_Q5_K:
            return dequantize_row_q5_K_cuda;
        case GGML_TYPE_Q6_K:
            return dequantize_row_q6_K_cuda;
        case GGML_TYPE_IQ2_XXS:
            return dequantize_row_iq2_xxs_cuda;
        case GGML_TYPE_IQ2_XS:
            return dequantize_row_iq2_xs_cuda;
        case GGML_TYPE_IQ2_S:
            return dequantize_row_iq2_s_cuda;
        case GGML_TYPE_IQ3_XXS:
            return dequantize_row_iq3_xxs_cuda;
        case GGML_TYPE_IQ1_S:
            return dequantize_row_iq1_s_cuda;
        case GGML_TYPE_IQ1_M:
            return dequantize_row_iq1_m_cuda;
        case GGML_TYPE_IQ4_NL:
            return dequantize_row_iq4_nl_cuda;
        case GGML_TYPE_IQ4_XS:
            return dequantize_row_iq4_xs_cuda;
        case GGML_TYPE_IQ3_S:
            return dequantize_row_iq3_s_cuda;
        case GGML_TYPE_MXFP4:
            return dequantize_row_mxfp4_cuda;
        case GGML_TYPE_NVFP4:
            return dequantize_row_nvfp4_cuda;
        case GGML_TYPE_F8_E4M3:
            return convert_unary_cont_cuda<ggml_fp8_e4m3_t>;
        case GGML_TYPE_F16:
            return convert_unary_cont_cuda<half>;
        case GGML_TYPE_BF16:
            return convert_unary_cont_cuda<nv_bfloat16>;
        default:
            return nullptr;
    }
}

to_fp16_rows_cuda_t ggml_get_to_fp16_rows_cuda(ggml_type type) {
    if (type == GGML_TYPE_Q4_0) {
        return dequantize_block_q4_0_f16_rows_cuda;
    }
    if (type == GGML_TYPE_Q8_0 && fp16_available(ggml_cuda_info().devices[ggml_cuda_get_device()].cc)) {
        return dequantize_block_q8_0_f16_rows_cuda;
    }
    return nullptr;
}

to_fp16_nc_cuda_t ggml_get_to_fp16_nc_cuda(ggml_type type) {
    switch (type) {
        case GGML_TYPE_F32:
            return convert_unary_cuda<float>;
        case GGML_TYPE_Q1_0:
            return dequantize_block_cuda<QK1_0, QR1_0, dequantize_q1_0>;
        case GGML_TYPE_Q2_0:
            return dequantize_block_cuda<QK2_0, QR2_0, dequantize_q2_0>;
        case GGML_TYPE_TQ1_0:
            return dequantize_block_cuda<QK_K, QR_TQ1_0, dequantize_tq1_0>;
        case GGML_TYPE_TQ2_0:
            return dequantize_block_cuda<QK_K, QR_TQ2_0, dequantize_tq2_0>;
        case GGML_TYPE_Q4_0:
            return dequantize_block_cuda<QK4_0, QR4_0, dequantize_q4_0>;
        case GGML_TYPE_Q4_1:
            return dequantize_block_cuda<QK4_1, QR4_1, dequantize_q4_1>;
        case GGML_TYPE_Q5_0:
            return dequantize_block_cuda<QK5_0, QR5_0, dequantize_q5_0>;
        case GGML_TYPE_Q5_1:
            return dequantize_block_cuda<QK5_1, QR5_1, dequantize_q5_1>;
        case GGML_TYPE_Q8_0:
            return dequantize_block_cuda<QK8_0, QR8_0, dequantize_q8_0>;
        case GGML_TYPE_F8_E4M3:
            return convert_unary_cuda<ggml_fp8_e4m3_t>;
        case GGML_TYPE_BF16:
            return convert_unary_cuda<nv_bfloat16>;
        default:
            return nullptr;
    }
}

to_bf16_nc_cuda_t ggml_get_to_bf16_nc_cuda(ggml_type type) {
    switch (type) {
        case GGML_TYPE_F32:
            return convert_unary_cuda<float, nv_bfloat16>;
        case GGML_TYPE_Q1_0:
            return dequantize_block_cuda<QK1_0, QR1_0, dequantize_q1_0>;
        case GGML_TYPE_Q2_0:
            return dequantize_block_cuda<QK2_0, QR2_0, dequantize_q2_0>;
        case GGML_TYPE_TQ1_0:
            return dequantize_block_cuda<QK_K, QR_TQ1_0, dequantize_tq1_0>;
        case GGML_TYPE_TQ2_0:
            return dequantize_block_cuda<QK_K, QR_TQ2_0, dequantize_tq2_0>;
        case GGML_TYPE_Q4_0:
            return dequantize_block_cuda<QK4_0, QR4_0, dequantize_q4_0>;
        case GGML_TYPE_Q4_1:
            return dequantize_block_cuda<QK4_1, QR4_1, dequantize_q4_1>;
        case GGML_TYPE_Q5_0:
            return dequantize_block_cuda<QK5_0, QR5_0, dequantize_q5_0>;
        case GGML_TYPE_Q5_1:
            return dequantize_block_cuda<QK5_1, QR5_1, dequantize_q5_1>;
        case GGML_TYPE_Q8_0:
            return dequantize_block_cuda<QK8_0, QR8_0, dequantize_q8_0>;
        case GGML_TYPE_F8_E4M3:
            return convert_unary_cuda<ggml_fp8_e4m3_t>;
        case GGML_TYPE_F16:
            return convert_unary_cuda<half, nv_bfloat16>;
        default:
            return nullptr;
    }
}

to_fp32_nc_cuda_t ggml_get_to_fp32_nc_cuda(ggml_type type) {
    switch (type) {
        case GGML_TYPE_F16:
            return convert_unary_cuda<half, float>;
        case GGML_TYPE_Q1_0:
            return dequantize_block_cuda<QK1_0, QR1_0, dequantize_q1_0>;
        case GGML_TYPE_Q2_0:
            return dequantize_block_cuda<QK2_0, QR2_0, dequantize_q2_0>;
        case GGML_TYPE_TQ1_0:
            return dequantize_block_cuda<QK_K, QR_TQ1_0, dequantize_tq1_0>;
        case GGML_TYPE_TQ2_0:
            return dequantize_block_cuda<QK_K, QR_TQ2_0, dequantize_tq2_0>;
        case GGML_TYPE_Q4_0:
            return dequantize_block_cuda<QK4_0, QR4_0, dequantize_q4_0>;
        case GGML_TYPE_Q4_1:
            return dequantize_block_cuda<QK4_1, QR4_1, dequantize_q4_1>;
        case GGML_TYPE_Q5_0:
            return dequantize_block_cuda<QK5_0, QR5_0, dequantize_q5_0>;
        case GGML_TYPE_Q5_1:
            return dequantize_block_cuda<QK5_1, QR5_1, dequantize_q5_1>;
        case GGML_TYPE_Q8_0:
            return dequantize_block_cuda<QK8_0, QR8_0, dequantize_q8_0>;
        case GGML_TYPE_F8_E4M3:
            return convert_unary_cuda<ggml_fp8_e4m3_t>;
        case GGML_TYPE_BF16:
            return convert_unary_cuda<nv_bfloat16, float>;
        default:
            return nullptr;
    }
}

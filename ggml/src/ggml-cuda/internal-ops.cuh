#pragma once

#include "common-context.cuh"

#include <atomic>
#include <memory>
#include <utility>
#include <vector>

// internal ops (custom ops without a function, see ggml_custom_4d)

bool ggml_cuda_internal_op_supported(const ggml_tensor * op);

// false if the node is not an internal op of this backend
bool ggml_cuda_op_internal(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_cgraph * cgraph = nullptr, int node_idx = -1);

// internal ops that run on side streams next to the nodes after them, per backend context
struct ggml_cuda_internal_async {
    cudaStream_t streams[5] = {};
    cudaEvent_t  event      = nullptr;
    cudaEvent_t  event_call = nullptr; // the arguments of the last host call are in host memory

    std::vector<const ggml_tensor *> fills; // copies that did not join yet, in turn on the first streams
    std::vector<const ggml_tensor *> books; // book ops that did not join yet, on the stream after them
    std::vector<const ggml_tensor *> calls; // host calls that did not join yet, on the last stream

    // a host call waits on a thread of the CUDA runtime until a thread of the application has called its function:
    // the thread that queues the graph, or the one that waits for the backend (see ggml_cuda_internal_async_serve)
    struct host_request {
        ggml_cuda_internal_async * as;
        void (*fn)(void *);
        void * user;
        std::atomic<int64_t> n_served{0};
    };
    std::vector<std::unique_ptr<host_request>>      requests; // of all the host calls of the context, the captured graphs keep them
    std::atomic<host_request *>                     pending{nullptr};
    std::vector<std::pair<host_request *, int64_t>> waits;    // of calls: n_served of the request after the call, -1 if the call is captured

    ~ggml_cuda_internal_async();
};

// true while such an op did not join, a CUDA graph capture cannot end before
bool ggml_cuda_internal_async_open(const ggml_backend_cuda_context & ctx);

// before a node is computed: its stream waits for the side ops that the node depends on, for all of them if node is NULL
void ggml_cuda_internal_async_join(ggml_backend_cuda_context & ctx, const ggml_tensor * node);

// true if the node reads the result of a side op that did not join yet
bool ggml_cuda_internal_async_reads(const ggml_backend_cuda_context & ctx, const ggml_tensor * node);

// before the backend waits for its stream: call the functions of the host calls of the stream, until it is idle
void ggml_cuda_internal_async_serve(ggml_backend_cuda_context & ctx);

bool ggml_cuda_internal_dflash2_conv_add_rms_norm_mul_supported(
        const ggml_tensor * conv,
        const ggml_tensor * add,
        const ggml_tensor * rms,
        const ggml_tensor * mul);

void ggml_cuda_internal_dflash2_conv_add_rms_norm_mul(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * conv,
        ggml_tensor       * add,
        const ggml_tensor * res,
        const ggml_tensor * rms,
        ggml_tensor       * mul,
        const ggml_tensor * w_norm,
        bool                write_add,
        bool                preload_prev,
        bool                alias_inputs);

// Fused Layer-1 PLE gate + norm chain:
//   query = rms_norm(hidden) * w_query
//   s = sum_rows(key * query) * scale_s
//   gate = sigmoid(sgn(s) * sqrt(clamp(|s|, clamp_min, clamp_max)))
//   gated = v3 * gate
//   norm_dst = rms_norm(gated) * w_conv
void ggml_cuda_op_ple_gate_norm(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * hidden,
        const ggml_tensor * w_query,
        const ggml_tensor * key,
        const ggml_tensor * v3,
        const ggml_tensor * w_conv,
        ggml_tensor       * gated_dst,
        ggml_tensor       * norm_dst,
        float               eps1,
        float               scale_s,
        float               clamp_min,
        float               clamp_max,
        float               eps2);

// Fused Layer-1 PLE conv state update + dilated causal conv + silu + residual adds:
//   hist_dst = tail(concat(state, x_norm, dim=1))
//   dst = hidden + (gated + silu(dw_conv_dil(concat(state, x_norm), w)))
void ggml_cuda_op_ple_conv_silu_add(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * state,
        const ggml_tensor * x_norm,
        const ggml_tensor * w,
        const ggml_tensor * gated,
        const ggml_tensor * hidden,
        ggml_tensor       * hist_dst,
        ggml_tensor       * dst,
        int                 dil,
        int                 tail_start);

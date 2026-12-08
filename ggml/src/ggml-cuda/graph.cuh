#pragma once

// CUDA graph capture and concurrent stream state, only needed by ggml-cuda.cu and fusion.cu

#include "common-context.cuh"

#include <algorithm>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#ifdef USE_CUDA_GRAPH
// cudaGraphExecUpdate keeps stale kernel cluster dims (cuBLAS sm90), re-instantiate when they change
// TODO: add a test, fails on H100 (driver 590.48.01, CUDA runtime 12.9.79, cuBLAS 12.9.1.4) for F16 MUL_MAT with
//       ne01 1200 <-> 1040 (k=768, n=1024) between graph updates, see https://github.com/ggml-org/llama.cpp/pull/31284
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && CUDART_VERSION >= 11080
#define USE_CUDA_GRAPH_CLUSTER_CHECK
#endif

#ifdef USE_CUDA_GRAPH_CLUSTER_CHECK
// cluster dims of a clustered kernel node
struct ggml_cuda_graph_cluster {
    size_t   node;
    uint32_t x, y, z;

    bool operator==(const ggml_cuda_graph_cluster & other) const {
        return node == other.node && x == other.x && y == other.y && z == other.z;
    }
};
#endif

struct ggml_cuda_graph_instance {
    cudaGraphExec_t handle = nullptr;
#ifdef USE_CUDA_GRAPH_CLUSTER_CHECK
    std::vector<ggml_cuda_graph_cluster> clusters;
#endif

    operator cudaGraphExec_t() const { return handle; }
};
#endif // USE_CUDA_GRAPH

struct ggml_cuda_graph {
#ifdef USE_CUDA_GRAPH
    ~ggml_cuda_graph() {
        for (cudaGraphExec_t instance : instances) {
            CUDA_CHECK(cudaGraphExecDestroy(instance));
        }
        if (prologue_ring != nullptr) {
            CUDA_CHECK(cudaFreeHost(prologue_ring));
        }
        if (prologue_dev != nullptr) {
            CUDA_CHECK(cudaFree(prologue_dev));
        }
    }
    // the first chunk starts with the gate and the input copies, the host writes them to the mapped ring before each launch
    bool     prologue          = false;
    void *   prologue_ring     = nullptr;
    void *   prologue_ring_dev = nullptr;
    void *   prologue_dev      = nullptr;
    uint64_t prologue_launches = 0;
    // the ggml graph is captured as a series of CUDA graphs, so the GPU can run one chunk while the next is enqueued
    std::vector<ggml_cuda_graph_instance> instances;
    size_t num_nodes = 0;
    std::vector<cudaGraphNode_t> nodes;
    bool disable_due_to_gpu_arch = false;
    bool warmup_complete = false;
    uint64_t uid = 0;
    int64_t last_used_time = 0;
    struct node_properties {
        ggml_tensor node;
        void *   node_src_data_ptrs[GGML_MAX_SRC];
        int64_t  node_src_ne[GGML_MAX_SRC][GGML_MAX_DIMS];
        size_t   node_src_nb[GGML_MAX_SRC][GGML_MAX_DIMS];
        void *   extra_data;
    };
    std::vector<node_properties> node_props;

    bool is_enabled() const {
        static const bool disable_cuda_graphs_due_to_env = (getenv("GGML_CUDA_DISABLE_GRAPHS") != nullptr);
        return !(disable_due_to_gpu_arch || disable_cuda_graphs_due_to_env || ggml_cuda_pool_debug_enabled());
    }
#endif
};

struct ggml_cuda_concurrent_event {
    std::vector<cudaEvent_t> join_events;
    cudaEvent_t              fork_event = nullptr;

    int                                          n_streams = 0;
    std::unordered_map<const ggml_tensor *, int> stream_mapping;

    // Original order of nodes in this concurrent region (before interleaving)
    // Used to restore grouping for fusion within streams
    std::vector<const ggml_tensor *> original_order;

    // the last node of the branch of each node, a fusion must not reach past it
    std::unordered_map<const ggml_tensor *, const ggml_tensor *> branch_last;

    const ggml_tensor * join_node;

    // nodes that no kernel writes or reads, so their memory may overlap anything
    std::unordered_set<const ggml_tensor *> untouched;

    // a chain split off inside a branch: its last node records an event that the branch waits for at the inner join
    std::unordered_map<const ggml_tensor *, std::pair<int, cudaEvent_t>> inner_record;
    std::unordered_map<const ggml_tensor *, std::vector<cudaEvent_t>>    inner_wait;
    std::vector<std::pair<int, int>>                                     inner_pairs; // (waiting stream, recording stream)

    ggml_cuda_concurrent_event() = default;

    ggml_cuda_concurrent_event(const ggml_cuda_concurrent_event &) = delete;
    ggml_cuda_concurrent_event & operator=(const ggml_cuda_concurrent_event &) = delete;

    explicit ggml_cuda_concurrent_event(int n_streams) : n_streams(n_streams) {
        join_events.resize(n_streams);

        for (size_t i = 0; i < join_events.size(); ++i) {
            CUDA_CHECK(cudaEventCreateWithFlags(&join_events[i], cudaEventDisableTiming));
        }

        CUDA_CHECK(cudaEventCreateWithFlags(&fork_event, cudaEventDisableTiming));
    }

    ggml_cuda_concurrent_event(ggml_cuda_concurrent_event && other) noexcept
    : join_events(std::move(other.join_events))
    , fork_event(other.fork_event)
    , n_streams(other.n_streams)
    , stream_mapping(std::move(other.stream_mapping))
    , original_order(std::move(other.original_order))
    , branch_last(std::move(other.branch_last))
    , join_node(other.join_node)
    , inner_record(std::move(other.inner_record))
    , inner_wait(std::move(other.inner_wait))
    , inner_pairs(std::move(other.inner_pairs))
    , untouched(std::move(other.untouched)) {
        other.fork_event = nullptr;
        other.inner_record.clear();
    }

    // 1. check if any branches write to overlapping memory ranges (except the join node)
    // 2. check whether all srcs are either within the branch or outside the nodes covered by ggml_cuda_concurrent_event
    // we assume all nodes have the same buffer
    static bool is_view(const ggml_tensor * t) {
        return ggml_is_empty(t) || t->op == GGML_OP_NONE || t->op == GGML_OP_RESHAPE || t->op == GGML_OP_TRANSPOSE ||
               t->op == GGML_OP_VIEW || t->op == GGML_OP_PERMUTE;
    }

    bool is_valid() const {
        std::vector<std::vector<std::pair<int64_t, int64_t>>> write_ranges;
        write_ranges.resize(n_streams);

        // get join_node's memory range to exclude from overlap checking.
        // multiple nodes can use join_node's buffer; we synchronize on the join node.
        const bool          has_join   = join_node != nullptr;
        const ggml_tensor * join_t     = has_join ? (join_node->view_src ? join_node->view_src : join_node) : nullptr;
        const int64_t       join_start = has_join ? (int64_t) join_t->data : 0;
        const int64_t       join_end   = has_join ? join_start + ggml_nbytes(join_t) : 0;

        for (const auto & [tensor, stream] : stream_mapping) {
            // a view writes nothing
            if (is_view(tensor) || untouched.count(tensor)) {
                continue;
            }
            const ggml_tensor * t = tensor->view_src ? tensor->view_src : tensor;
            const int64_t       t_start = (int64_t) t->data;
            const int64_t       t_end   = t_start + ggml_nbytes(t);

            // skip tensors that overlap with join_node's buffer.
            if (has_join && ((t_start <= join_start && join_start < t_end) || (join_start <= t_start && t_start < join_end))) {
                continue;
            }

            // concurrent streams begin from 1
            write_ranges[stream - 1].emplace_back(t_start, t_end);
        }

        for (int i = 0; i < n_streams; ++i) {
            // sorts first by start then by end of write range
            std::sort(write_ranges[i].begin(), write_ranges[i].end());
        }

        bool writes_overlap = false;
        bool dependent_srcs = false;
        for (const auto & [tensor, stream] : stream_mapping) {
            const ggml_tensor * t = tensor->view_src ? tensor->view_src : tensor;
            const int64_t       t_start = (int64_t) t->data;
            const int64_t       t_end   = t_start + ggml_nbytes(t);

            // skip tensors that overlap with join_node's buffer
            if (is_view(tensor) || untouched.count(tensor)) {
                continue;
            }
            if (has_join && ((t_start <= join_start && join_start < t_end) || (join_start <= t_start && t_start < join_end))) {
                continue;
            }

            // check if this buffer's write data overlaps with another stream's
            std::pair<int64_t, int64_t> data_range = std::make_pair(t_start, t_end);
            for (int i = 0; i < n_streams; ++i) {
                if (i == stream - 1) {
                    continue;
                }
                auto it = std::lower_bound(write_ranges[i].begin(), write_ranges[i].end(), data_range);

                if (it != write_ranges[i].end()) {
                    const std::pair<int64_t, int64_t> & other = *it;

                    // std::lower_bound returns the first element where other >= data_range (lexicographically).
                    // This guarantees other.first >= data_range.first.
                    // Therefore, overlap occurs iff other.first < data_range.second
                    // (i.e., the other range starts before this range ends).
                    if (other.first < data_range.second) {
                        GGML_LOG_DEBUG("Writes overlap for %s", tensor->name);
                        writes_overlap = true;
                        break;
                    }
                }
            }

            //check if all srcs are either in branch or don't have a branch
            for (int i = 0; i < GGML_MAX_SRC; ++i) {
                if (!tensor->src[i]) {
                    continue;
                }

                auto it = stream_mapping.find(tensor->src[i]);

                if (it == stream_mapping.end()) {
                    continue;
                }

                if (it->second != stream &&
                        std::find(inner_pairs.begin(), inner_pairs.end(), std::make_pair(stream, it->second)) == inner_pairs.end()) {
                    dependent_srcs = true;
                    break;
                }
            }

            if (dependent_srcs || writes_overlap) {
                break;
            }
        }

        return !writes_overlap && !dependent_srcs;
    }

    ~ggml_cuda_concurrent_event() {
        if (fork_event != nullptr) {
            CUDA_CHECK(cudaEventDestroy(fork_event));
        }
        for (cudaEvent_t e : join_events) {
            if (e != nullptr) {
                CUDA_CHECK(cudaEventDestroy(e));
            }
        }
        for (const auto & [node, rec] : inner_record) {
            CUDA_CHECK(cudaEventDestroy(rec.second));
        }
    }
};

struct ggml_cuda_stream_context {
    using event_map = std::unordered_map<const ggml_tensor *, ggml_cuda_concurrent_event>;

    std::unordered_map<const void *, event_map> per_graph;
    const void * active_key = nullptr;

    event_map & events(const void * key) {
        active_key = key;
        return per_graph[key];
    }

    event_map & events() {
        return per_graph[active_key];
    }

    void erase(const void * key) {
        per_graph.erase(key);
        if (active_key == key) {
            active_key = nullptr;
        }
    }

    void reset(const void * key) {
        active_key = key;
        per_graph[key].clear();
    }

    void reset() {
        reset(active_key);
    }
};

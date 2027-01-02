#pragma once

#include "node.hpp"
#include <atomic>
#include <condition_variable>
#include <deque>
#include <memory>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <vector>

namespace vulkann
{
namespace autograd
{

struct GraphRoot
{
    std::shared_ptr<CppNode> fn;
    uint32_t output_nr = 0;
    uint64_t leaf_id = 0;
    bool is_leaf = false;
    bool requires_grad = false;
    IntrusivePtr<NativeTensor> tensor;
    IntrusivePtr<NativeTensor> grad_output;
};

struct ExecutionResult
{
    // Accumulated gradients for targeted inputs (indexed by target order)
    std::vector<IntrusivePtr<NativeTensor>> target_grads;
    // Accumulated gradients for leaf_id -> grad tensor
    std::unordered_map<uint64_t, IntrusivePtr<NativeTensor>> leaf_grads;
    // Diagnostics
    size_t nodes_executed = 0;
    uint64_t engine_ns = 0;
};

// Zero-GIL C++20 reverse-mode autograd executor with per-device worker threads.
class Engine
{
  public:
    static Engine &instance();

    ExecutionResult execute(const std::vector<GraphRoot> &roots,
                            const std::vector<uint64_t> &target_leaf_ids, bool retain_graph,
                            bool allow_unused, bool accumulate_untargeted_leaves);

    // Dispatches a zero-stall NaN/Inf check on a GPU tensor if detect_anomaly is active.
    static void maybe_check_gpu_numerics(const IntrusivePtr<NativeTensor> &t, uint32_t op_site_id,
                                         uint16_t kernel_id = 0);

    // Checks all active device sentinel buffers after execution and throws on NaN/Inf.
    static void verify_no_anomalies_or_throw();

    void shutdown();

  private:
    Engine() = default;
    ~Engine();

    struct WorkerQueue
    {
        std::mutex mutex;
        std::condition_variable cv;
        std::deque<std::function<void()>> tasks;
        bool stop = false;
        std::thread thread;
    };

    std::mutex workers_mutex_;
    std::unordered_map<int, std::unique_ptr<WorkerQueue>> workers_;

    WorkerQueue &get_or_create_worker(int device_id);
    void enqueue_on_device(int device_id, std::function<void()> task);
};

} // namespace autograd
} // namespace vulkann

#include "autograd/engine.hpp"
#include "runtime/vk_context.hpp"
#include "runtime/vk_debug.hpp"
#include "runtime/vk_pipeline.hpp"

#include <chrono>
#include <cstring>
#include <sstream>
#include <unordered_set>

namespace vulkann
{
namespace autograd
{

namespace
{

thread_local bool tl_in_worker_thread = false;

struct CheckNumericsPC
{
    uint32_t n;
    uint32_t offset;
    uint32_t op_id;
    uint32_t kernel_id;
};

IntrusivePtr<NativeTensor> add_grads(const IntrusivePtr<NativeTensor> &a,
                                     const IntrusivePtr<NativeTensor> &b)
{
    if (!a)
        return b;
    if (!b)
        return a;
    return a->binary_op(0, b);
}

IntrusivePtr<NativeTensor> make_ones_like(const IntrusivePtr<NativeTensor> &t)
{
    auto out = make_intrusive<NativeTensor>(t->shape, t->device_id, t->dtype);
    out->fill_(1.0f);
    return out;
}

} // namespace

Engine &Engine::instance()
{
    static Engine *eng = new Engine();
    return *eng;
}

Engine::~Engine()
{
    shutdown();
}

void Engine::shutdown()
{
    std::unordered_map<int, std::unique_ptr<WorkerQueue>> local_workers;
    {
        std::lock_guard<std::mutex> lk(workers_mutex_);
        local_workers.swap(workers_);
    }
    for (auto &kv : local_workers)
    {
        auto &wq = *kv.second;
        {
            std::lock_guard<std::mutex> qlk(wq.mutex);
            wq.stop = true;
        }
        wq.cv.notify_all();
        if (wq.thread.joinable())
        {
            wq.thread.join();
        }
    }
}

Engine::WorkerQueue &Engine::get_or_create_worker(int device_id)
{
    std::lock_guard<std::mutex> lk(workers_mutex_);
    auto it = workers_.find(device_id);
    if (it != workers_.end())
    {
        return *it->second;
    }
    auto wq = std::make_unique<WorkerQueue>();
    WorkerQueue *raw = wq.get();
    raw->thread = std::thread(
        [raw]()
        {
            tl_in_worker_thread = true;
            while (true)
            {
                std::function<void()> task;
                {
                    std::unique_lock<std::mutex> qlk(raw->mutex);
                    raw->cv.wait(qlk, [raw]() { return raw->stop || !raw->tasks.empty(); });
                    if (raw->stop && raw->tasks.empty())
                    {
                        return;
                    }
                    task = std::move(raw->tasks.front());
                    raw->tasks.pop_front();
                }
                task();
            }
        });
    workers_.emplace(device_id, std::move(wq));
    return *raw;
}

void Engine::enqueue_on_device(int device_id, std::function<void()> task)
{
    WorkerQueue &wq = get_or_create_worker(device_id);
    {
        std::lock_guard<std::mutex> lk(wq.mutex);
        wq.tasks.push_back(std::move(task));
    }
    wq.cv.notify_one();
}

void Engine::maybe_check_gpu_numerics(const IntrusivePtr<NativeTensor> &t, uint32_t op_site_id,
                                      uint16_t kernel_id)
{
    if (!DebugRuntime::instance().detect_anomaly_enabled())
    {
        return;
    }
    if (!t || t->device_id < 0 || t->dtype != ScalarType::Float32 || t->numel == 0)
    {
        return;
    }
    auto dev = VulkanManager::instance_ref().get_device(static_cast<uint32_t>(t->device_id));
    if (dev->anomaly_buffer == VK_NULL_HANDLE)
    {
        return;
    }

    auto src = t->is_contiguous() ? t : t->contiguous();
    const uint32_t n = static_cast<uint32_t>(src->numel);
    const uint32_t offset = static_cast<uint32_t>(src->storage_offset);
    CheckNumericsPC pc{n, offset, op_site_id, static_cast<uint32_t>(kernel_id)};

    VulkanBuffer *data_buf = src->gpu_buf();
    if (!data_buf)
    {
        return;
    }

    const uint32_t gx = (n + 255u) / 256u;
    VulkanPipelineManager::instance().dispatch_check_numerics(
        static_cast<uint32_t>(src->device_id), data_buf, dev->anomaly_buffer, &pc, sizeof(pc), gx);
}

void Engine::verify_no_anomalies_or_throw()
{
    if (!DebugRuntime::instance().detect_anomaly_enabled())
    {
        return;
    }
    VulkanManager::instance_ref().synchronize_all();
    std::string err_msg;
    VulkanManager::instance_ref().for_each_active_device(
        [&](VulkanDeviceContext &ctx)
        {
            if (ctx.anomaly_mapped != nullptr && ctx.anomaly_mapped[0] != 0u)
            {
                const uint32_t op_id = ctx.anomaly_mapped[1];
                const uint32_t kid = ctx.anomaly_mapped[2];
                const uint32_t tid = ctx.anomaly_mapped[3];
                const uint32_t bad_bits = ctx.anomaly_mapped[4];
                std::memset(ctx.anomaly_mapped, 0, 64);

                if (err_msg.empty())
                {
                    const auto site = DebugRuntime::instance().lookup_op_site(op_id);
                    std::ostringstream oss;
                    oss << "Anomaly detected (NaN/Inf) on vk:" << ctx.device_id
                        << " during backward";
                    if (!site.op_name.empty())
                    {
                        oss << " in op '" << site.op_name << "'";
                    }
                    if (!site.file.empty())
                    {
                        oss << " (forward created at " << site.file << ":" << site.line << ")";
                    }
                    oss << " [kernel_id=" << kid << ", thread_idx=" << tid << ", bits=0x"
                        << std::hex << bad_bits << std::dec << "]";
                    err_msg = oss.str();
                }
            }
        });
    if (!err_msg.empty())
    {
        throw std::runtime_error(err_msg);
    }
}

ExecutionResult Engine::execute(const std::vector<GraphRoot> &roots,
                                const std::vector<uint64_t> &target_leaf_ids, bool retain_graph,
                                bool allow_unused, bool accumulate_untargeted_leaves)
{
    const auto t_start = std::chrono::steady_clock::now();
    ExecutionResult result;
    std::unordered_set<uint64_t> target_set(target_leaf_ids.begin(), target_leaf_ids.end());
    const bool accumulate_leaves = target_leaf_ids.empty();

    struct NodeState
    {
        std::shared_ptr<CppNode> node;
        std::vector<IntrusivePtr<NativeTensor>> input_grads;
        std::atomic<uint32_t> remaining_deps{0};
    };

    std::unordered_map<CppNode *, std::unique_ptr<NodeState>> graph_states;
    std::vector<CppNode *> stack;

    for (const auto &r : roots)
    {
        if (!r.requires_grad)
        {
            continue;
        }
        if (r.fn)
        {
            if (graph_states.find(r.fn.get()) == graph_states.end())
            {
                auto st = std::make_unique<NodeState>();
                st->node = r.fn;
                st->input_grads.resize(r.fn->num_outputs);
                graph_states.emplace(r.fn.get(), std::move(st));
                stack.push_back(r.fn.get());
            }
        }
    }

    while (!stack.empty())
    {
        CppNode *cur = stack.back();
        stack.pop_back();
        for (const auto &edge : cur->inputs)
        {
            if (edge.fn && edge.requires_grad)
            {
                auto it = graph_states.find(edge.fn.get());
                if (it == graph_states.end())
                {
                    auto st = std::make_unique<NodeState>();
                    st->node = edge.fn;
                    st->input_grads.resize(edge.fn->num_outputs);
                    it = graph_states.emplace(edge.fn.get(), std::move(st)).first;
                    stack.push_back(edge.fn.get());
                }
                it->second->remaining_deps.fetch_add(1, std::memory_order_relaxed);
            }
        }
    }

    // Seed root gradients
    for (const auto &r : roots)
    {
        if (!r.requires_grad)
        {
            continue;
        }
        IntrusivePtr<NativeTensor> g = r.grad_output;
        if (!g)
        {
            if (!r.tensor || r.tensor->numel != 1)
            {
                throw std::runtime_error("grad can be implicitly created only for scalar outputs");
            }
            g = make_ones_like(r.tensor);
        }
        if (r.fn)
        {
            auto &st = *graph_states.at(r.fn.get());
            st.input_grads[r.output_nr] = add_grads(st.input_grads[r.output_nr], g);
        }
        else if (r.is_leaf && r.leaf_id != 0)
        {
            result.leaf_grads[r.leaf_id] = add_grads(result.leaf_grads[r.leaf_id], g);
        }
    }

    // Ready-queue parallel execution across per-device C++ worker threads
    std::mutex engine_mutex;
    std::condition_variable done_cv;
    std::atomic<size_t> outstanding{0};
    std::exception_ptr first_exc;
    std::vector<std::function<void()>> post_hooks;

    auto schedule_node = [&](NodeState *st, auto &self_ref) -> void
    {
        outstanding.fetch_add(1, std::memory_order_relaxed);
        const int dev_id = st->node->device_id;
        auto run_fn = [&, st]()
        {
            std::vector<NodeState *> newly_ready;
            try
            {
                std::vector<IntrusivePtr<NativeTensor>> out_grads;
                bool has_any = false;
                for (auto &g : st->input_grads)
                {
                    if (g)
                    {
                        has_any = true;
                        break;
                    }
                }
                if (has_any)
                {
                    for (auto &g : st->input_grads)
                    {
                        if (g)
                        {
                            maybe_check_gpu_numerics(g, st->node->op_site_id);
                        }
                    }
                    out_grads = st->node->apply(std::move(st->input_grads));
                    for (auto &og : out_grads)
                    {
                        if (og)
                        {
                            maybe_check_gpu_numerics(og, st->node->op_site_id);
                        }
                    }
                }

                std::lock_guard<std::mutex> lk(engine_mutex);
                result.nodes_executed += 1;
                if (st->node->post_hook)
                {
                    post_hooks.push_back(st->node->post_hook);
                }
                if (!retain_graph)
                {
                    st->node->post_hook = nullptr;
                }

                const size_t n_in = std::min(st->node->inputs.size(), out_grads.size());
                for (size_t i = 0; i < n_in; ++i)
                {
                    const auto &edge = st->node->inputs[i];
                    auto &g_in = out_grads[i];
                    if (!edge.requires_grad)
                    {
                        continue;
                    }
                    if (g_in && g_in->shape != edge.shape)
                    {
                        g_in = reduce_broadcast_gradient(g_in, edge.shape);
                    }
                    if (edge.fn)
                    {
                        auto &child = *graph_states.at(edge.fn.get());
                        if (g_in)
                        {
                            child.input_grads[edge.output_nr] =
                                add_grads(child.input_grads[edge.output_nr], g_in);
                        }
                        if (child.remaining_deps.fetch_sub(1, std::memory_order_acq_rel) == 1)
                        {
                            newly_ready.push_back(&child);
                        }
                    }
                    else if (edge.is_leaf && edge.leaf_id != 0 && g_in)
                    {
                        if (accumulate_leaves ||
                            (accumulate_untargeted_leaves &&
                             target_set.find(edge.leaf_id) == target_set.end()))
                        {
                            result.leaf_grads[edge.leaf_id] =
                                add_grads(result.leaf_grads[edge.leaf_id], g_in);
                        }
                        else if (target_set.find(edge.leaf_id) != target_set.end())
                        {
                            result.leaf_grads[edge.leaf_id] =
                                add_grads(result.leaf_grads[edge.leaf_id], g_in);
                        }
                    }
                }
            }
            catch (...)
            {
                std::lock_guard<std::mutex> lk(engine_mutex);
                if (!first_exc)
                {
                    first_exc = std::current_exception();
                }
                if (outstanding.fetch_sub(1, std::memory_order_acq_rel) == 1)
                {
                    done_cv.notify_one();
                }
                return;
            }

            for (NodeState *nr : newly_ready)
            {
                self_ref(nr, self_ref);
            }
            if (outstanding.fetch_sub(1, std::memory_order_acq_rel) == 1)
            {
                done_cv.notify_one();
            }
        };

        if (tl_in_worker_thread)
        {
            run_fn();
        }
        else
        {
            enqueue_on_device(dev_id, std::move(run_fn));
        }
    };

    std::vector<NodeState *> initial_ready;
    for (auto &kv : graph_states)
    {
        if (kv.second->remaining_deps.load(std::memory_order_relaxed) == 0)
        {
            initial_ready.push_back(kv.second.get());
        }
    }

    if (!initial_ready.empty())
    {
        for (NodeState *st : initial_ready)
        {
            schedule_node(st, schedule_node);
        }
        std::unique_lock<std::mutex> lk(engine_mutex);
        done_cv.wait(lk, [&]() { return outstanding.load(std::memory_order_acquire) == 0; });
    }

    if (first_exc)
    {
        std::rethrow_exception(first_exc);
    }

    for (auto &hook : post_hooks)
    {
        hook();
    }

    verify_no_anomalies_or_throw();

    if (!target_leaf_ids.empty())
    {
        result.target_grads.reserve(target_leaf_ids.size());
        for (uint64_t tid : target_leaf_ids)
        {
            auto it = result.leaf_grads.find(tid);
            if (it == result.leaf_grads.end() || !it->second)
            {
                if (!allow_unused)
                {
                    throw std::runtime_error("One of the differentiated Tensors appears to not "
                                             "have been used in the graph.");
                }
                result.target_grads.push_back(nullptr);
            }
            else
            {
                result.target_grads.push_back(it->second);
            }
        }
    }

    const auto t_end = std::chrono::steady_clock::now();
    result.engine_ns = static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(t_end - t_start).count());
    return result;
}

} // namespace autograd
} // namespace vulkann

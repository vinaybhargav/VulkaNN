#pragma once

#include <array>
#include <atomic>
#include <cstdint>
#include <functional>
#include <mutex>
#include <string>
#include <vector>
#include <vulkan/vulkan.h>

namespace vulkann
{

enum class SyncWarnMode : uint8_t
{
    Off = 0,
    Warn = 1,
    Raise = 2,
};

struct BreadcrumbEntry
{
    uint32_t seq_id = 0;
    uint16_t kernel_id = 0;
    uint32_t group_x = 0;
    uint32_t group_y = 0;
    uint32_t group_z = 0;
    bool completed = false;
    std::string call_site;
};

struct BreadcrumbRing
{
    static constexpr uint32_t kSlots = 256;

    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    uint32_t *mapped = nullptr;
    uint32_t next_seq = 1;
    std::array<BreadcrumbEntry, kSlots> meta{};
};

class DebugRuntime
{
  public:
    static DebugRuntime &instance()
    {
        static DebugRuntime *inst = new DebugRuntime();
        return *inst;
    }

    bool crash_breadcrumbs_enabled() const noexcept
    {
        return breadcrumbs_enabled_.load(std::memory_order_relaxed);
    }

    void set_crash_breadcrumbs(bool enabled) noexcept
    {
        breadcrumbs_enabled_.store(enabled, std::memory_order_relaxed);
    }

    void set_next_call_site(std::string site)
    {
        tl_call_site() = std::move(site);
    }

    std::string take_next_call_site()
    {
        std::string &s = tl_call_site();
        std::string out = std::move(s);
        s.clear();
        return out;
    }

    // Per-thread sync-stall guard (vulkann.debug.warn_on_sync)
    void push_sync_warn(SyncWarnMode mode) noexcept
    {
        tl_sync_stack().push_back(mode);
    }

    void pop_sync_warn() noexcept
    {
        auto &st = tl_sync_stack();
        if (!st.empty())
        {
            st.pop_back();
        }
    }

    SyncWarnMode current_sync_warn_mode() const noexcept
    {
        const auto &st = tl_sync_stack();
        return st.empty() ? SyncWarnMode::Off : st.back();
    }

    void set_sync_callback(std::function<void(uint32_t, const char *)> cb)
    {
        std::lock_guard<std::mutex> lk(cb_mutex_);
        sync_cb_ = std::move(cb);
    }

    void notify_sync(uint32_t device_id, const char *reason);

    uint64_t sync_event_count() const noexcept
    {
        return sync_events_.load(std::memory_order_relaxed);
    }

    // Zero-stall GPU NaN/Inf anomaly sentinel (vulkann.debug.detect_anomaly)
    bool detect_anomaly_enabled() const noexcept
    {
        return anomaly_depth_.load(std::memory_order_relaxed) > 0;
    }

    void push_detect_anomaly(bool enabled) noexcept
    {
        tl_anomaly_stack().push_back(enabled);
        if (enabled)
        {
            anomaly_depth_.fetch_add(1, std::memory_order_relaxed);
        }
    }

    void pop_detect_anomaly() noexcept
    {
        auto &st = tl_anomaly_stack();
        if (!st.empty())
        {
            if (st.back())
            {
                anomaly_depth_.fetch_sub(1, std::memory_order_relaxed);
            }
            st.pop_back();
        }
    }

    struct OpSite
    {
        std::string op_name;
        std::string file;
        int line = 0;
    };

    uint32_t register_op_site(std::string op_name, std::string file, int line)
    {
        std::lock_guard<std::mutex> lk(op_site_mutex_);
        const uint32_t id = static_cast<uint32_t>(op_sites_.size()) + 1u;
        op_sites_.push_back(OpSite{std::move(op_name), std::move(file), line});
        return id;
    }

    OpSite lookup_op_site(uint32_t op_id) const
    {
        std::lock_guard<std::mutex> lk(op_site_mutex_);
        if (op_id >= 1u && op_id <= op_sites_.size())
        {
            return op_sites_[op_id - 1u];
        }
        return OpSite{};
    }

  private:
    DebugRuntime() = default;

    static std::vector<bool> &tl_anomaly_stack()
    {
        thread_local std::vector<bool> stack;
        return stack;
    }

    std::atomic<int32_t> anomaly_depth_{0};
    mutable std::mutex op_site_mutex_;
    std::vector<OpSite> op_sites_;

    static std::vector<SyncWarnMode> &tl_sync_stack()
    {
        thread_local std::vector<SyncWarnMode> stack;
        return stack;
    }

    static std::string &tl_call_site()
    {
        thread_local std::string site;
        return site;
    }

    std::atomic<bool> breadcrumbs_enabled_{false};
    std::atomic<uint64_t> sync_events_{0};
    std::mutex cb_mutex_;
    std::function<void(uint32_t, const char *)> sync_cb_;
};

class ScopedSyncSuppress
{
  public:
    ScopedSyncSuppress()
    {
        DebugRuntime::instance().push_sync_warn(SyncWarnMode::Off);
    }
    ~ScopedSyncSuppress()
    {
        DebugRuntime::instance().pop_sync_warn();
    }
};

} // namespace vulkann

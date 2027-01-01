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

  private:
    DebugRuntime() = default;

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

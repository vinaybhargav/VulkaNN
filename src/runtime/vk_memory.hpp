#pragma once

#include "core/intrusive_ptr.hpp"
#include "tlsf_arena.hpp"
#include "vk_context.hpp"
#include <atomic>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <vector>
#include <vulkan/vulkan.h>

namespace vulkann
{

class VulkanBuffer;

template <> struct IntrusiveTraits<VulkanBuffer>
{
    static void destroy(VulkanBuffer *ptr) noexcept;
};

class VulkanBuffer : public IntrusiveRefCounted<VulkanBuffer>
{
  public:
    std::shared_ptr<VulkanDeviceContext> device_ctx;
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkDeviceAddress base_device_address = 0;
    VkDeviceSize size = 0;
    VkDeviceSize arena_offset = 0;
    VkDeviceSize arena_block_size = 0;
    uint32_t arena_index = 0;
    uint32_t tlsf_node_idx = TlsfArenaSlab::kInvalid;
    uint32_t site_id = 0;
    bool from_arena = false;
    uint64_t allocation_id = 0;
    void *mapped_data = nullptr;
    bool is_host_visible = false;
    // Recorded so the pool only hands a recycled buffer to a request with
    // identical usage and memory requirements.
    VkBufferUsageFlags usage = 0;
    VkMemoryPropertyFlags memory_properties = 0;

    // Standalone buffer owning its VkBuffer + VkDeviceMemory.
    VulkanBuffer(std::shared_ptr<VulkanDeviceContext> ctx, VkDeviceSize size_bytes,
                 VkBufferUsageFlags buffer_usage, VkMemoryPropertyFlags memory_flags);

    // Arena sub-allocation borrowing a slice [offset_bytes, offset_bytes + block_size_bytes).
    VulkanBuffer(std::shared_ptr<VulkanDeviceContext> ctx, VkBuffer shared_buffer,
                 VkDeviceAddress shared_base_addr, VkDeviceSize logical_size,
                 VkDeviceSize offset_bytes, VkDeviceSize block_size_bytes, uint32_t arena_idx,
                 uint32_t node_idx, uint32_t alloc_site_id, VkBufferUsageFlags buffer_usage,
                 VkMemoryPropertyFlags memory_flags, uint64_t alloc_id);

    ~VulkanBuffer();

    VulkanBuffer(const VulkanBuffer &) = delete;
    VulkanBuffer &operator=(const VulkanBuffer &) = delete;

    void reset_for_arena(std::shared_ptr<VulkanDeviceContext> ctx, VkBuffer shared_buffer,
                         VkDeviceAddress shared_base_addr, VkDeviceSize logical_size,
                         VkDeviceSize offset_bytes, VkDeviceSize block_size_bytes,
                         uint32_t arena_idx, uint32_t node_idx, uint32_t alloc_site_id,
                         VkBufferUsageFlags buffer_usage, VkMemoryPropertyFlags memory_flags,
                         uint64_t alloc_id) noexcept
    {
        device_ctx = std::move(ctx);
        buffer = shared_buffer;
        memory = VK_NULL_HANDLE;
        base_device_address = shared_base_addr;
        size = logical_size;
        arena_offset = offset_bytes;
        arena_block_size = block_size_bytes;
        arena_index = arena_idx;
        tlsf_node_idx = node_idx;
        site_id = alloc_site_id;
        from_arena = true;
        allocation_id = alloc_id;
        mapped_data = nullptr;
        is_host_visible = (memory_flags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) != 0;
        usage = buffer_usage;
        memory_properties = memory_flags;
    }

    uint64_t device_address() const noexcept
    {
        return base_device_address != 0ULL ? (base_device_address + arena_offset) : 0ULL;
    }

    void *map();
    void unmap();
    void flush(VkDeviceSize byte_offset = 0, VkDeviceSize byte_size = VK_WHOLE_SIZE);
    void invalidate(VkDeviceSize byte_offset = 0, VkDeviceSize byte_size = VK_WHOLE_SIZE);
};

struct AllocSiteInfo
{
    std::string scope;
    std::string file;
    int line = 0;
};

struct MemorySiteSummary
{
    std::string scope;
    std::string file;
    int line = 0;
    size_t bytes = 0;
    size_t count = 0;
};

struct MemorySummary
{
    int device_id = -1;
    size_t allocated_bytes = 0;
    size_t reserved_bytes = 0;
    size_t free_bytes = 0;
    size_t largest_free_block = 0;
    double fragmentation_ratio = 0.0;
    size_t driver_allocations = 0;
    size_t live_allocations = 0;
    size_t slab_count = 0;
    size_t preferred_slab_bytes = 0;
    bool has_bda = false;
    std::vector<MemorySiteSummary> sites;
};

struct MemoryBlockSnapshot
{
    int device_id = 0;
    uint32_t slab_index = 0;
    VkDeviceSize offset = 0;
    VkDeviceSize size = 0;
    bool is_free = false;
    uint64_t alloc_id = 0;
    std::string scope;
    std::string file;
    int line = 0;
};

struct DeviceMemoryPool
{
    struct PoolKey
    {
        VkDeviceSize bucket = 0;
        VkBufferUsageFlags usage = 0;
        VkMemoryPropertyFlags properties = 0;

        bool operator<(const PoolKey &other) const
        {
            if (bucket != other.bucket)
                return bucket < other.bucket;
            if (usage != other.usage)
                return usage < other.usage;
            return properties < other.properties;
        }
    };

    struct StagingRing
    {
        VkBuffer buffer = VK_NULL_HANDLE;
        VkDeviceMemory memory = VK_NULL_HANDLE;
        VkDeviceSize capacity = 0;
        VkDeviceSize head = 0;
        void *mapped = nullptr;
        std::shared_ptr<VulkanDeviceContext> device_ctx;

        StagingRing() = default;
        ~StagingRing();
        StagingRing(const StagingRing &) = delete;
        StagingRing &operator=(const StagingRing &) = delete;
    };

    std::mutex alloc_mutex;
    std::map<PoolKey, std::vector<std::unique_ptr<VulkanBuffer>>> free_lists;
    VkDeviceSize free_bytes = 0;
    std::vector<std::unique_ptr<TlsfArenaSlab>> arenas;
    std::vector<std::unique_ptr<VulkanBuffer>> recycled_shells;
    std::unique_ptr<StagingRing> staging_ring;
    std::mutex staging_mutex;
    size_t driver_alloc_count = 0;
};

// Per-Device O(1) TLSF Arena Sub-Allocator + Caching Pool + Persistent Mapped Staging Ring.
class VulkanMemoryManager
{
  public:
    static VulkanMemoryManager &instance();

    IntrusivePtr<VulkanBuffer>
    allocate(uint32_t device_id, VkDeviceSize size_bytes,
             VkBufferUsageFlags usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                                        VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                                        VK_BUFFER_USAGE_TRANSFER_DST_BIT,
             VkMemoryPropertyFlags properties = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);

    IntrusivePtr<VulkanBuffer> create_staging_buffer(uint32_t device_id, VkDeviceSize size_bytes);

    void copy_host_to_device(uint32_t device_id, const void *host_ptr, VulkanBuffer *dst_buffer,
                             VkDeviceSize size_bytes);

    void copy_device_to_host(uint32_t device_id, VulkanBuffer *src_buffer, void *host_ptr,
                             VkDeviceSize size_bytes);

    void copy_buffer_to_buffer(uint32_t device_id, VulkanBuffer *src, VulkanBuffer *dst,
                               VkDeviceSize size_bytes, VkDeviceSize src_offset = 0,
                               VkDeviceSize dst_offset = 0);

    // Cross-GPU copy between e.g. vk:0 and vk:1 (staged through the host).
    void copy_cross_device(uint32_t src_device_id, VulkanBuffer *src_buffer, uint32_t dst_device_id,
                           VulkanBuffer *dst_buffer, VkDeviceSize size_bytes,
                           VkDeviceSize src_offset = 0, VkDeviceSize dst_offset = 0);

    // Call-site VRAM provenance & TLSF diagnostics.
    static uint32_t register_alloc_site(const char *scope, const char *file, int line);
    static void set_current_alloc_site(uint32_t site_id) noexcept;
    static uint32_t current_alloc_site() noexcept;
    static AllocSiteInfo get_alloc_site(uint32_t site_id);

    MemorySummary memory_summary(int device_id = -1) const;
    std::vector<MemoryBlockSnapshot> memory_snapshot(int device_id = -1) const;

    // Diagnostics and tests.
    size_t pooled_buffer_count() const;
    size_t live_allocation_count() const
    {
        return live_allocations.load();
    }
    size_t driver_allocation_count(int device_id = -1) const;
    size_t active_arena_bytes(int device_id = -1) const;
    size_t reserved_arena_bytes(int device_id = -1) const;

    // Destroys pooled buffers, arenas, and staging rings on all devices.
    void shutdown();

  private:
    friend struct IntrusiveTraits<VulkanBuffer>;

    std::atomic<size_t> live_allocations{0};
    std::atomic<uint64_t> next_alloc_id{1};
    std::atomic<bool> shutting_down{false};

    VulkanMemoryManager() = default;
    ~VulkanMemoryManager() = default;

    static DeviceMemoryPool &ensure_pool(VulkanDeviceContext &ctx);
    static DeviceMemoryPool::StagingRing &ensure_staging_ring(VulkanDeviceContext &ctx,
                                                              DeviceMemoryPool &pool);
    static std::unique_ptr<TlsfArenaSlab>
    create_arena_slab(std::shared_ptr<VulkanDeviceContext> ctx, VkDeviceSize requested_bytes,
                      VkBufferUsageFlags usage, VkMemoryPropertyFlags properties);
    void recycle(VulkanBuffer *buffer) noexcept;
    static VkDeviceSize bucket_size(VkDeviceSize size_bytes);
};

} // namespace vulkann

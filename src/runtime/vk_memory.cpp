#include "vk_memory.hpp"
#include <algorithm>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <unordered_map>

namespace vulkann
{

namespace
{

constexpr VkDeviceSize kStagingRingBytes = 16ULL * 1024ULL * 1024ULL;
constexpr VkDeviceSize kDefaultArenaSlabSmall = 64ULL * 1024ULL * 1024ULL;
constexpr VkDeviceSize kArenaMinAlign = TlsfArenaSlab::kMinAlign;

bool has_memory_type(const VulkanDeviceContext &ctx, uint32_t type_filter,
                     VkMemoryPropertyFlags required_flags, uint32_t &out_index)
{
    for (uint32_t i = 0; i < ctx.memory_properties.memoryTypeCount; ++i)
    {
        if ((type_filter & (1u << i)) != 0u &&
            (ctx.memory_properties.memoryTypes[i].propertyFlags & required_flags) == required_flags)
        {
            out_index = i;
            return true;
        }
    }
    return false;
}

VkDeviceSize align_up(VkDeviceSize value, VkDeviceSize alignment)
{
    return (value + alignment - 1ULL) & ~(alignment - 1ULL);
}

VkDeviceAddress query_buffer_device_address(const VulkanDeviceContext &ctx, VkBuffer buf) noexcept
{
    if (!ctx.has_buffer_device_address || ctx.get_buffer_device_address == nullptr ||
        buf == VK_NULL_HANDLE)
    {
        return 0ULL;
    }
    VkBufferDeviceAddressInfo info{};
    info.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO;
    info.buffer = buf;
    return ctx.get_buffer_device_address(ctx.device, &info);
}

struct SiteRegistry
{
    std::mutex mutex;
    std::vector<AllocSiteInfo> sites;
    std::unordered_map<std::string, uint32_t> index_by_key;

    SiteRegistry()
    {
        sites.push_back(AllocSiteInfo{"", "", 0});
    }

    uint32_t intern(const char *scope, const char *file, int line)
    {
        const std::string s_scope = scope ? scope : "";
        const std::string s_file = file ? file : "";
        if (s_scope.empty() && s_file.empty() && line == 0)
        {
            return 0u;
        }

        // Thread-local small cache avoids mutex on repeated calls from hot Python lines.
        struct CacheEntry
        {
            const char *file_ptr = nullptr;
            int line = -1;
            const char *scope_ptr = nullptr;
            uint32_t id = 0;
        };
        static thread_local std::array<CacheEntry, 16> tls_cache{};
        static thread_local size_t tls_cursor = 0;
        for (const auto &e : tls_cache)
        {
            if (e.file_ptr == file && e.line == line && e.scope_ptr == scope && e.id != 0)
            {
                return e.id;
            }
        }

        std::string key = s_scope + "|" + s_file + ":" + std::to_string(line);
        std::lock_guard<std::mutex> lock(mutex);
        auto it = index_by_key.find(key);
        uint32_t id = 0;
        if (it != index_by_key.end())
        {
            id = it->second;
        }
        else
        {
            id = static_cast<uint32_t>(sites.size());
            sites.push_back(AllocSiteInfo{s_scope, s_file, line});
            index_by_key.emplace(std::move(key), id);
        }
        tls_cache[tls_cursor % tls_cache.size()] = CacheEntry{file, line, scope, id};
        ++tls_cursor;
        return id;
    }

    AllocSiteInfo lookup(uint32_t id)
    {
        std::lock_guard<std::mutex> lock(mutex);
        if (id < sites.size())
        {
            return sites[id];
        }
        return AllocSiteInfo{"", "", 0};
    }
};

SiteRegistry &site_registry()
{
    static SiteRegistry *reg = new SiteRegistry();
    return *reg;
}

thread_local uint32_t tls_current_site_id = 0u;

} // namespace

void DeviceMemoryPoolDeleter::operator()(DeviceMemoryPool *ptr) const noexcept
{
    delete ptr;
}

// ---------------------------------------------------------------------------
// VulkanBuffer
// ---------------------------------------------------------------------------

VulkanBuffer::VulkanBuffer(std::shared_ptr<VulkanDeviceContext> ctx, VkDeviceSize size_bytes,
                           VkBufferUsageFlags buffer_usage, VkMemoryPropertyFlags memory_flags)
    : device_ctx(std::move(ctx)), size(size_bytes), arena_offset(0), arena_block_size(size_bytes),
      arena_index(0), tlsf_node_idx(TlsfArenaSlab::kInvalid),
      site_id(VulkanMemoryManager::current_alloc_site()), from_arena(false), usage(buffer_usage),
      memory_properties(memory_flags)
{
    is_host_visible = (memory_flags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) != 0;

    const bool use_bda = device_ctx->has_buffer_device_address &&
                         ((buffer_usage & VK_BUFFER_USAGE_STORAGE_BUFFER_BIT) != 0);

    VkBufferCreateInfo buffer_info{};
    buffer_info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    buffer_info.size = size_bytes;
    buffer_info.usage =
        use_bda ? (buffer_usage | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT) : buffer_usage;
    buffer_info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

    if (vkCreateBuffer(device_ctx->device, &buffer_info, nullptr, &buffer) != VK_SUCCESS)
    {
        throw std::runtime_error("Failed to create Vulkan buffer of size " +
                                 std::to_string(size_bytes));
    }

    VkMemoryRequirements mem_reqs;
    vkGetBufferMemoryRequirements(device_ctx->device, buffer, &mem_reqs);

    VkMemoryAllocateFlagsInfo alloc_flags{};
    alloc_flags.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO;
    alloc_flags.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;

    VkMemoryAllocateInfo alloc_info{};
    alloc_info.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    alloc_info.pNext = use_bda ? &alloc_flags : nullptr;
    alloc_info.allocationSize = mem_reqs.size;
    alloc_info.memoryTypeIndex =
        device_ctx->find_memory_type(mem_reqs.memoryTypeBits, memory_flags);

    if (vkAllocateMemory(device_ctx->device, &alloc_info, nullptr, &memory) != VK_SUCCESS)
    {
        vkDestroyBuffer(device_ctx->device, buffer, nullptr);
        buffer = VK_NULL_HANDLE;
        throw std::runtime_error("Failed to allocate Vulkan buffer memory of size " +
                                 std::to_string(mem_reqs.size));
    }

    if (vkBindBufferMemory(device_ctx->device, buffer, memory, 0) != VK_SUCCESS)
    {
        vkDestroyBuffer(device_ctx->device, buffer, nullptr);
        vkFreeMemory(device_ctx->device, memory, nullptr);
        buffer = VK_NULL_HANDLE;
        memory = VK_NULL_HANDLE;
        throw std::runtime_error("Failed to bind Vulkan buffer memory!");
    }

    if (use_bda)
    {
        base_device_address = query_buffer_device_address(*device_ctx, buffer);
    }
}

VulkanBuffer::VulkanBuffer(std::shared_ptr<VulkanDeviceContext> ctx, VkBuffer shared_buffer,
                           VkDeviceAddress shared_base_addr, VkDeviceSize logical_size,
                           VkDeviceSize offset_bytes, VkDeviceSize block_size_bytes,
                           uint32_t arena_idx, uint32_t node_idx, uint32_t alloc_site_id,
                           VkBufferUsageFlags buffer_usage, VkMemoryPropertyFlags memory_flags,
                           uint64_t alloc_id)
    : device_ctx(std::move(ctx)), buffer(shared_buffer), memory(VK_NULL_HANDLE),
      base_device_address(shared_base_addr), size(logical_size), arena_offset(offset_bytes),
      arena_block_size(block_size_bytes), arena_index(arena_idx), tlsf_node_idx(node_idx),
      site_id(alloc_site_id), from_arena(true), allocation_id(alloc_id), usage(buffer_usage),
      memory_properties(memory_flags)
{
    is_host_visible = (memory_flags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) != 0;
}

VulkanBuffer::~VulkanBuffer()
{
    if (from_arena)
    {
        buffer = VK_NULL_HANDLE;
        memory = VK_NULL_HANDLE;
        return;
    }
    if (device_ctx && device_ctx->device != VK_NULL_HANDLE)
    {
        if (mapped_data != nullptr && memory != VK_NULL_HANDLE)
        {
            unmap();
        }
        if (buffer != VK_NULL_HANDLE)
        {
            vkDestroyBuffer(device_ctx->device, buffer, nullptr);
            buffer = VK_NULL_HANDLE;
        }
        if (memory != VK_NULL_HANDLE)
        {
            vkFreeMemory(device_ctx->device, memory, nullptr);
            memory = VK_NULL_HANDLE;
        }
    }
}

void *VulkanBuffer::map()
{
    if (from_arena)
    {
        throw std::runtime_error("Cannot map device-local arena sub-allocation directly!");
    }
    if (!is_host_visible)
    {
        throw std::runtime_error("Cannot map a non-host-visible buffer!");
    }
    if (!mapped_data)
    {
        if (vkMapMemory(device_ctx->device, memory, 0, size, 0, &mapped_data) != VK_SUCCESS)
        {
            throw std::runtime_error("Failed to map Vulkan buffer memory!");
        }
    }
    return mapped_data;
}

void VulkanBuffer::unmap()
{
    if (mapped_data && memory != VK_NULL_HANDLE)
    {
        vkUnmapMemory(device_ctx->device, memory);
        mapped_data = nullptr;
    }
}

void VulkanBuffer::flush(VkDeviceSize byte_offset, VkDeviceSize byte_size)
{
    if (!is_host_visible || from_arena)
        return;
    if ((memory_properties & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0)
        return;
    VkMappedMemoryRange range{};
    range.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
    range.memory = memory;
    range.offset = byte_offset;
    range.size = byte_size;
    vkFlushMappedMemoryRanges(device_ctx->device, 1, &range);
}

void VulkanBuffer::invalidate(VkDeviceSize byte_offset, VkDeviceSize byte_size)
{
    if (!is_host_visible || from_arena)
        return;
    if ((memory_properties & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0)
        return;
    VkMappedMemoryRange range{};
    range.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
    range.memory = memory;
    range.offset = byte_offset;
    range.size = byte_size;
    vkInvalidateMappedMemoryRanges(device_ctx->device, 1, &range);
}

// ---------------------------------------------------------------------------
// TlsfArenaSlab destructor
// ---------------------------------------------------------------------------

TlsfArenaSlab::~TlsfArenaSlab()
{
    if (device_ctx && device_ctx->device != VK_NULL_HANDLE)
    {
        if (buffer != VK_NULL_HANDLE)
        {
            vkDestroyBuffer(device_ctx->device, buffer, nullptr);
            buffer = VK_NULL_HANDLE;
        }
        if (memory != VK_NULL_HANDLE)
        {
            vkFreeMemory(device_ctx->device, memory, nullptr);
            memory = VK_NULL_HANDLE;
        }
    }
}

// ---------------------------------------------------------------------------
// StagingRing: Persistent host-mapped ring buffer
// ---------------------------------------------------------------------------

DeviceMemoryPool::StagingRing::~StagingRing()
{
    if (device_ctx && device_ctx->device != VK_NULL_HANDLE)
    {
        if (mapped != nullptr && memory != VK_NULL_HANDLE)
        {
            vkUnmapMemory(device_ctx->device, memory);
            mapped = nullptr;
        }
        if (buffer != VK_NULL_HANDLE)
        {
            vkDestroyBuffer(device_ctx->device, buffer, nullptr);
            buffer = VK_NULL_HANDLE;
        }
        if (memory != VK_NULL_HANDLE)
        {
            vkFreeMemory(device_ctx->device, memory, nullptr);
            memory = VK_NULL_HANDLE;
        }
    }
}

// ---------------------------------------------------------------------------
// VulkanMemoryManager
// ---------------------------------------------------------------------------

VulkanMemoryManager &VulkanMemoryManager::instance()
{
    static VulkanMemoryManager *mgr = new VulkanMemoryManager();
    return *mgr;
}

void IntrusiveTraits<VulkanBuffer>::destroy(VulkanBuffer *ptr) noexcept
{
    VulkanMemoryManager::instance().recycle(ptr);
}

VkDeviceSize VulkanMemoryManager::bucket_size(VkDeviceSize size_bytes)
{
    if (size_bytes < 4096)
        return 4096;
    return align_up(size_bytes, 4096);
}

uint32_t VulkanMemoryManager::register_alloc_site(const char *scope, const char *file, int line)
{
    return site_registry().intern(scope, file, line);
}

void VulkanMemoryManager::set_current_alloc_site(uint32_t site_id) noexcept
{
    tls_current_site_id = site_id;
}

uint32_t VulkanMemoryManager::current_alloc_site() noexcept
{
    return tls_current_site_id;
}

AllocSiteInfo VulkanMemoryManager::get_alloc_site(uint32_t site_id)
{
    return site_registry().lookup(site_id);
}

DeviceMemoryPool &VulkanMemoryManager::ensure_pool(VulkanDeviceContext &ctx)
{
    if (ctx.memory_pool)
    {
        return *ctx.memory_pool;
    }
    static std::mutex init_mutex;
    std::lock_guard<std::mutex> lock(init_mutex);
    if (!ctx.memory_pool)
    {
        ctx.memory_pool =
            std::unique_ptr<DeviceMemoryPool, DeviceMemoryPoolDeleter>(new DeviceMemoryPool());
    }
    return *ctx.memory_pool;
}

std::unique_ptr<TlsfArenaSlab>
VulkanMemoryManager::create_arena_slab(std::shared_ptr<VulkanDeviceContext> ctx,
                                       VkDeviceSize requested_bytes, VkBufferUsageFlags usage,
                                       VkMemoryPropertyFlags properties)
{
    auto slab = std::make_unique<TlsfArenaSlab>();
    slab->device_ctx = std::move(ctx);
    slab->usage = usage;
    slab->properties = properties;

    const bool use_bda = slab->device_ctx->has_buffer_device_address &&
                         ((usage & VK_BUFFER_USAGE_STORAGE_BUFFER_BIT) != 0);

    VkBufferCreateInfo buffer_info{};
    buffer_info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    buffer_info.size = requested_bytes;
    buffer_info.usage = use_bda ? (usage | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT) : usage;
    buffer_info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

    if (vkCreateBuffer(slab->device_ctx->device, &buffer_info, nullptr, &slab->buffer) !=
        VK_SUCCESS)
    {
        return nullptr;
    }

    VkMemoryRequirements mem_reqs;
    vkGetBufferMemoryRequirements(slab->device_ctx->device, slab->buffer, &mem_reqs);

    VkMemoryAllocateFlagsInfo alloc_flags{};
    alloc_flags.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO;
    alloc_flags.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;

    VkMemoryAllocateInfo alloc_info{};
    alloc_info.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    alloc_info.pNext = use_bda ? &alloc_flags : nullptr;
    alloc_info.allocationSize = mem_reqs.size;
    alloc_info.memoryTypeIndex =
        slab->device_ctx->find_memory_type(mem_reqs.memoryTypeBits, properties);

    if (vkAllocateMemory(slab->device_ctx->device, &alloc_info, nullptr, &slab->memory) !=
        VK_SUCCESS)
    {
        vkDestroyBuffer(slab->device_ctx->device, slab->buffer, nullptr);
        slab->buffer = VK_NULL_HANDLE;
        return nullptr;
    }

    if (vkBindBufferMemory(slab->device_ctx->device, slab->buffer, slab->memory, 0) != VK_SUCCESS)
    {
        vkDestroyBuffer(slab->device_ctx->device, slab->buffer, nullptr);
        vkFreeMemory(slab->device_ctx->device, slab->memory, nullptr);
        slab->buffer = VK_NULL_HANDLE;
        slab->memory = VK_NULL_HANDLE;
        return nullptr;
    }

    if (use_bda)
    {
        slab->base_device_address = query_buffer_device_address(*slab->device_ctx, slab->buffer);
    }

    slab->init(requested_bytes);
    return slab;
}

DeviceMemoryPool::StagingRing &VulkanMemoryManager::ensure_staging_ring(VulkanDeviceContext &ctx,
                                                                        DeviceMemoryPool &pool)
{
    if (pool.staging_ring)
    {
        return *pool.staging_ring;
    }

    auto ring = std::make_unique<DeviceMemoryPool::StagingRing>();
    ring->device_ctx = VulkanManager::instance_ref().get_device(ctx.device_id);
    ring->capacity = kStagingRingBytes;
    ring->head = 0;

    VkBufferCreateInfo buffer_info{};
    buffer_info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    buffer_info.size = ring->capacity;
    buffer_info.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    buffer_info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

    if (vkCreateBuffer(ctx.device, &buffer_info, nullptr, &ring->buffer) != VK_SUCCESS)
    {
        throw std::runtime_error("Failed to create persistent staging ring buffer!");
    }

    VkMemoryRequirements mem_reqs;
    vkGetBufferMemoryRequirements(ctx.device, ring->buffer, &mem_reqs);

    uint32_t mem_type_idx = 0;
    VkMemoryPropertyFlags cached_flags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                         VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
                                         VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
    if (!has_memory_type(ctx, mem_reqs.memoryTypeBits, cached_flags, mem_type_idx))
    {
        mem_type_idx =
            ctx.find_memory_type(mem_reqs.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                                              VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    }

    VkMemoryAllocateInfo alloc_info{};
    alloc_info.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    alloc_info.allocationSize = mem_reqs.size;
    alloc_info.memoryTypeIndex = mem_type_idx;

    if (vkAllocateMemory(ctx.device, &alloc_info, nullptr, &ring->memory) != VK_SUCCESS)
    {
        vkDestroyBuffer(ctx.device, ring->buffer, nullptr);
        ring->buffer = VK_NULL_HANDLE;
        throw std::runtime_error("Failed to allocate persistent staging ring memory!");
    }

    if (vkBindBufferMemory(ctx.device, ring->buffer, ring->memory, 0) != VK_SUCCESS)
    {
        vkDestroyBuffer(ctx.device, ring->buffer, nullptr);
        vkFreeMemory(ctx.device, ring->memory, nullptr);
        ring->buffer = VK_NULL_HANDLE;
        ring->memory = VK_NULL_HANDLE;
        throw std::runtime_error("Failed to bind staging ring memory!");
    }

    if (vkMapMemory(ctx.device, ring->memory, 0, ring->capacity, 0, &ring->mapped) != VK_SUCCESS)
    {
        vkDestroyBuffer(ctx.device, ring->buffer, nullptr);
        vkFreeMemory(ctx.device, ring->memory, nullptr);
        ring->buffer = VK_NULL_HANDLE;
        ring->memory = VK_NULL_HANDLE;
        throw std::runtime_error("Failed to map persistent staging ring memory!");
    }

    {
        std::lock_guard<std::mutex> lock(pool.alloc_mutex);
        pool.driver_alloc_count += 1;
    }
    pool.staging_ring = std::move(ring);
    return *pool.staging_ring;
}

IntrusivePtr<VulkanBuffer> VulkanMemoryManager::allocate(uint32_t device_id,
                                                         VkDeviceSize size_bytes,
                                                         VkBufferUsageFlags usage,
                                                         VkMemoryPropertyFlags properties)
{
    if (size_bytes == 0)
    {
        size_bytes = 4;
    }

    auto ctx = VulkanManager::instance_ref().get_device(device_id);
    DeviceMemoryPool &pool = ensure_pool(*ctx);

    const VkDeviceSize alignment = std::max<VkDeviceSize>(
        kArenaMinAlign, ctx->properties.limits.minStorageBufferOffsetAlignment);
    const VkDeviceSize aligned_size = align_up(size_bytes, alignment);
    const VkDeviceSize preferred_slab = ctx->preferred_arena_slab_bytes();
    const uint32_t alloc_site = current_alloc_site();

    const bool arena_eligible = ((properties & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0) &&
                                ((properties & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) == 0) &&
                                (aligned_size <= preferred_slab / 2);

    VulkanBuffer *raw = nullptr;
    {
        std::lock_guard<std::mutex> lock(pool.alloc_mutex);
        const bool is_shutting_down = shutting_down.load(std::memory_order_relaxed);
        if (!is_shutting_down && arena_eligible)
        {
            for (size_t idx = 0; idx < pool.arenas.size(); ++idx)
            {
                TlsfArenaSlab &slab = *pool.arenas[idx];
                if (slab.usage == usage && slab.properties == properties)
                {
                    const uint64_t alloc_id = next_alloc_id.fetch_add(1, std::memory_order_relaxed);
                    VkDeviceSize slice_offset = 0;
                    uint32_t node_idx = TlsfArenaSlab::kInvalid;
                    if (slab.allocate_slice(aligned_size, alloc_id, alloc_site, slice_offset,
                                            node_idx))
                    {
                        if (!pool.recycled_shells.empty())
                        {
                            raw = pool.recycled_shells.back().release();
                            pool.recycled_shells.pop_back();
                            raw->reset_for_arena(ctx, slab.buffer, slab.base_device_address,
                                                 size_bytes, slice_offset, aligned_size,
                                                 static_cast<uint32_t>(idx), node_idx, alloc_site,
                                                 usage, properties, alloc_id);
                        }
                        else
                        {
                            raw = new VulkanBuffer(ctx, slab.buffer, slab.base_device_address,
                                                   size_bytes, slice_offset, aligned_size,
                                                   static_cast<uint32_t>(idx), node_idx, alloc_site,
                                                   usage, properties, alloc_id);
                        }
                        break;
                    }
                }
            }

            if (!raw)
            {
                std::unique_ptr<TlsfArenaSlab> new_slab;
                const VkDeviceSize candidates[] = {
                    preferred_slab, kDefaultArenaSlabSmall, 16ULL * 1024ULL * 1024ULL,
                    std::max(aligned_size * 2ULL, 4ULL * 1024ULL * 1024ULL)};
                for (VkDeviceSize cand : candidates)
                {
                    if (cand < aligned_size)
                        continue;
                    new_slab = create_arena_slab(ctx, cand, usage, properties);
                    if (new_slab)
                        break;
                }
                if (new_slab)
                {
                    pool.driver_alloc_count += 1;
                    const uint64_t alloc_id = next_alloc_id.fetch_add(1, std::memory_order_relaxed);
                    VkDeviceSize slice_offset = 0;
                    uint32_t node_idx = TlsfArenaSlab::kInvalid;
                    if (!new_slab->allocate_slice(aligned_size, alloc_id, alloc_site, slice_offset,
                                                  node_idx))
                    {
                        throw std::runtime_error(
                            "TlsfArenaSlab allocation failed immediately after creation!");
                    }
                    const uint32_t arena_idx = static_cast<uint32_t>(pool.arenas.size());
                    const VkBuffer shared_buf = new_slab->buffer;
                    const VkDeviceAddress shared_addr = new_slab->base_device_address;
                    pool.arenas.push_back(std::move(new_slab));
                    raw = new VulkanBuffer(ctx, shared_buf, shared_addr, size_bytes, slice_offset,
                                           aligned_size, arena_idx, node_idx, alloc_site, usage,
                                           properties, alloc_id);
                }
            }
        }

        if (!raw)
        {
            const VkDeviceSize bucket = bucket_size(size_bytes);
            if (!is_shutting_down)
            {
                DeviceMemoryPool::PoolKey key{bucket, usage, properties};
                auto list_it = pool.free_lists.find(key);
                if (list_it != pool.free_lists.end() && !list_it->second.empty())
                {
                    std::unique_ptr<VulkanBuffer> recycled = std::move(list_it->second.back());
                    list_it->second.pop_back();
                    if (list_it->second.empty())
                    {
                        pool.free_lists.erase(list_it);
                    }
                    pool.free_bytes -= bucket;
                    raw = recycled.release();
                    raw->size = size_bytes;
                    raw->site_id = alloc_site;
                    raw->allocation_id = next_alloc_id.fetch_add(1, std::memory_order_relaxed);
                }
            }

            if (!raw)
            {
                try
                {
                    raw = new VulkanBuffer(ctx, bucket, usage, properties);
                }
                catch (const std::runtime_error &)
                {
                    if (!is_shutting_down)
                    {
                        pool.free_lists.clear();
                        pool.free_bytes = 0;
                    }
                    raw = new VulkanBuffer(ctx, bucket, usage, properties);
                }
                raw->size = size_bytes;
                raw->site_id = alloc_site;
                raw->allocation_id = next_alloc_id.fetch_add(1, std::memory_order_relaxed);
                if (!is_shutting_down)
                {
                    pool.driver_alloc_count += 1;
                }
            }
        }
    }

    live_allocations.fetch_add(1, std::memory_order_relaxed);
    return IntrusivePtr<VulkanBuffer>(raw);
}

void VulkanMemoryManager::recycle(VulkanBuffer *buffer) noexcept
{
    live_allocations.fetch_sub(1, std::memory_order_relaxed);

    std::unique_ptr<VulkanBuffer> owned(buffer);
    if (shutting_down.load(std::memory_order_relaxed) || !owned->device_ctx ||
        !owned->device_ctx->memory_pool)
    {
        return;
    }

    DeviceMemoryPool &pool = *owned->device_ctx->memory_pool;
    std::lock_guard<std::mutex> lock(pool.alloc_mutex);
    if (shutting_down.load(std::memory_order_relaxed))
    {
        return;
    }

    if (owned->from_arena)
    {
        if (owned->arena_index < pool.arenas.size())
        {
            pool.arenas[owned->arena_index]->free_slice(owned->tlsf_node_idx);
        }
        if (pool.recycled_shells.size() < 4096u)
        {
            owned->device_ctx.reset();
            owned->buffer = VK_NULL_HANDLE;
            owned->memory = VK_NULL_HANDLE;
            pool.recycled_shells.push_back(std::move(owned));
        }
        return;
    }

    const VkDeviceSize bucket = bucket_size(owned->arena_block_size);
    if (pool.free_bytes + bucket > owned->device_ctx->pool_byte_budget())
    {
        return;
    }
    try
    {
        DeviceMemoryPool::PoolKey key{bucket, owned->usage, owned->memory_properties};
        pool.free_bytes += bucket;
        pool.free_lists[key].push_back(std::move(owned));
    }
    catch (...)
    {
    }
}

MemorySummary VulkanMemoryManager::memory_summary(int device_id) const
{
    MemorySummary summary;
    summary.device_id = device_id;
    summary.live_allocations = live_allocations.load(std::memory_order_relaxed);

    std::unordered_map<uint32_t, std::pair<size_t, size_t>> site_totals;

    VulkanManager::instance_ref().for_each_active_device(
        [&](VulkanDeviceContext &ctx)
        {
            if (device_id >= 0 && static_cast<uint32_t>(device_id) != ctx.device_id)
            {
                return;
            }
            summary.has_bda = summary.has_bda || ctx.has_buffer_device_address;
            summary.preferred_slab_bytes = static_cast<size_t>(ctx.preferred_arena_slab_bytes());
            if (!ctx.memory_pool)
            {
                return;
            }
            DeviceMemoryPool &pool = *ctx.memory_pool;
            std::lock_guard<std::mutex> lock(pool.alloc_mutex);
            summary.driver_allocations += pool.driver_alloc_count;
            summary.slab_count += pool.arenas.size();
            for (const auto &slab : pool.arenas)
            {
                summary.allocated_bytes += static_cast<size_t>(slab->used_bytes);
                summary.reserved_bytes += static_cast<size_t>(slab->total_size);
                for (const auto &blk : slab->snapshot_blocks())
                {
                    if (blk.is_free)
                    {
                        summary.largest_free_block =
                            std::max(summary.largest_free_block, static_cast<size_t>(blk.size));
                    }
                    else
                    {
                        auto &entry = site_totals[blk.site_id];
                        entry.first += static_cast<size_t>(blk.size);
                        entry.second += 1u;
                    }
                }
            }
        });

    summary.free_bytes = (summary.reserved_bytes > summary.allocated_bytes)
                             ? (summary.reserved_bytes - summary.allocated_bytes)
                             : 0u;
    if (summary.free_bytes > 0u)
    {
        summary.fragmentation_ratio = 1.0 - (static_cast<double>(summary.largest_free_block) /
                                             static_cast<double>(summary.free_bytes));
    }

    for (const auto &kv : site_totals)
    {
        AllocSiteInfo info = get_alloc_site(kv.first);
        summary.sites.push_back(
            MemorySiteSummary{info.scope, info.file, info.line, kv.second.first, kv.second.second});
    }
    std::sort(summary.sites.begin(), summary.sites.end(),
              [](const MemorySiteSummary &a, const MemorySiteSummary &b)
              { return a.bytes > b.bytes; });

    return summary;
}

std::vector<MemoryBlockSnapshot> VulkanMemoryManager::memory_snapshot(int device_id) const
{
    std::vector<MemoryBlockSnapshot> out;
    VulkanManager::instance_ref().for_each_active_device(
        [&](VulkanDeviceContext &ctx)
        {
            if (device_id >= 0 && static_cast<uint32_t>(device_id) != ctx.device_id)
            {
                return;
            }
            if (!ctx.memory_pool)
            {
                return;
            }
            DeviceMemoryPool &pool = *ctx.memory_pool;
            std::lock_guard<std::mutex> lock(pool.alloc_mutex);
            for (uint32_t sidx = 0; sidx < static_cast<uint32_t>(pool.arenas.size()); ++sidx)
            {
                for (const auto &blk : pool.arenas[sidx]->snapshot_blocks())
                {
                    AllocSiteInfo info =
                        blk.is_free ? AllocSiteInfo{} : get_alloc_site(blk.site_id);
                    out.push_back(MemoryBlockSnapshot{
                        static_cast<int>(ctx.device_id), sidx, blk.offset, blk.size, blk.is_free,
                        blk.alloc_id, info.scope, info.file, info.line});
                }
            }
        });
    return out;
}

size_t VulkanMemoryManager::pooled_buffer_count() const
{
    size_t n = 0;
    VulkanManager::instance_ref().for_each_active_device(
        [&](VulkanDeviceContext &ctx)
        {
            if (!ctx.memory_pool)
                return;
            std::lock_guard<std::mutex> lock(ctx.memory_pool->alloc_mutex);
            for (const auto &entry : ctx.memory_pool->free_lists)
            {
                n += entry.second.size();
            }
        });
    return n;
}

size_t VulkanMemoryManager::driver_allocation_count(int device_id) const
{
    size_t total = 0;
    VulkanManager::instance_ref().for_each_active_device(
        [&](VulkanDeviceContext &ctx)
        {
            if (device_id >= 0 && static_cast<uint32_t>(device_id) != ctx.device_id)
                return;
            if (!ctx.memory_pool)
                return;
            std::lock_guard<std::mutex> lock(ctx.memory_pool->alloc_mutex);
            total += ctx.memory_pool->driver_alloc_count;
        });
    return total;
}

size_t VulkanMemoryManager::active_arena_bytes(int device_id) const
{
    size_t total = 0;
    VulkanManager::instance_ref().for_each_active_device(
        [&](VulkanDeviceContext &ctx)
        {
            if (device_id >= 0 && static_cast<uint32_t>(device_id) != ctx.device_id)
                return;
            if (!ctx.memory_pool)
                return;
            std::lock_guard<std::mutex> lock(ctx.memory_pool->alloc_mutex);
            for (const auto &arena : ctx.memory_pool->arenas)
            {
                total += static_cast<size_t>(arena->used_bytes);
            }
        });
    return total;
}

size_t VulkanMemoryManager::reserved_arena_bytes(int device_id) const
{
    size_t total = 0;
    VulkanManager::instance_ref().for_each_active_device(
        [&](VulkanDeviceContext &ctx)
        {
            if (device_id >= 0 && static_cast<uint32_t>(device_id) != ctx.device_id)
                return;
            if (!ctx.memory_pool)
                return;
            std::lock_guard<std::mutex> lock(ctx.memory_pool->alloc_mutex);
            for (const auto &arena : ctx.memory_pool->arenas)
            {
                total += static_cast<size_t>(arena->total_size);
            }
        });
    return total;
}

void VulkanMemoryManager::shutdown()
{
    shutting_down.store(true, std::memory_order_relaxed);
    VulkanManager::instance_ref().for_each_active_device(
        [&](VulkanDeviceContext &ctx)
        {
            if (!ctx.memory_pool)
                return;
            ctx.synchronize();
            std::lock_guard<std::mutex> lock(ctx.memory_pool->alloc_mutex);
            ctx.memory_pool->arenas.clear();
            ctx.memory_pool->recycled_shells.clear();
            ctx.memory_pool->free_lists.clear();
            ctx.memory_pool->staging_ring.reset();
            ctx.memory_pool->free_bytes = 0;
        });
}

IntrusivePtr<VulkanBuffer> VulkanMemoryManager::create_staging_buffer(uint32_t device_id,
                                                                      VkDeviceSize size_bytes)
{
    return allocate(device_id, size_bytes,
                    VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
}

void VulkanMemoryManager::copy_host_to_device(uint32_t device_id, const void *host_ptr,
                                              VulkanBuffer *dst_buffer, VkDeviceSize size_bytes)
{
    if (size_bytes == 0)
        return;

    auto ctx = VulkanManager::instance_ref().get_device(device_id);
    if (dst_buffer->is_host_visible && !dst_buffer->from_arena)
    {
        ctx->synchronize();
        void *mapped = dst_buffer->map();
        std::memcpy(mapped, host_ptr, static_cast<size_t>(size_bytes));
        dst_buffer->flush(0, size_bytes);
        return;
    }

    if (shutting_down.load(std::memory_order_relaxed))
    {
        return;
    }
    DeviceMemoryPool &pool = ensure_pool(*ctx);
    std::lock_guard<std::mutex> staging_lock(pool.staging_mutex);
    DeviceMemoryPool::StagingRing &ring = ensure_staging_ring(*ctx, pool);

    const VkDeviceSize max_chunk = ring.capacity / 2;
    const auto *src_bytes = static_cast<const uint8_t *>(host_ptr);
    VkDeviceSize copied = 0;
    while (copied < size_bytes)
    {
        VkDeviceSize chunk = std::min(size_bytes - copied, max_chunk);
        VkDeviceSize aligned_chunk = align_up(chunk, 64ULL);

        if (ring.head + aligned_chunk > ring.capacity)
        {
            ctx->synchronize();
            ring.head = 0;
        }

        VkDeviceSize ring_offset = ring.head;
        ring.head += aligned_chunk;

        std::memcpy(static_cast<uint8_t *>(ring.mapped) + ring_offset, src_bytes + copied,
                    static_cast<size_t>(chunk));

        ctx->record_copy(ring.buffer, dst_buffer->buffer, chunk, ring_offset,
                         dst_buffer->arena_offset + copied);
        copied += chunk;
    }
}

void VulkanMemoryManager::copy_device_to_host(uint32_t device_id, VulkanBuffer *src_buffer,
                                              void *host_ptr, VkDeviceSize size_bytes)
{
    if (size_bytes == 0)
        return;

    auto ctx = VulkanManager::instance_ref().get_device(device_id);
    if (src_buffer->is_host_visible && !src_buffer->from_arena)
    {
        ctx->synchronize();
        void *mapped = src_buffer->map();
        src_buffer->invalidate(0, size_bytes);
        std::memcpy(host_ptr, mapped, static_cast<size_t>(size_bytes));
        return;
    }

    if (shutting_down.load(std::memory_order_relaxed))
    {
        return;
    }
    DeviceMemoryPool &pool = ensure_pool(*ctx);
    std::lock_guard<std::mutex> staging_lock(pool.staging_mutex);
    DeviceMemoryPool::StagingRing &ring = ensure_staging_ring(*ctx, pool);

    auto *dst_bytes = static_cast<uint8_t *>(host_ptr);
    VkDeviceSize copied = 0;
    while (copied < size_bytes)
    {
        VkDeviceSize chunk = std::min(size_bytes - copied, ring.capacity);
        VkDeviceSize aligned_chunk = align_up(chunk, 64ULL);

        if (ring.head + aligned_chunk > ring.capacity)
        {
            ctx->synchronize();
            ring.head = 0;
        }

        VkDeviceSize ring_offset = ring.head;
        ring.head += aligned_chunk;

        ctx->submit_transfer(
            [&](VkCommandBuffer cmd)
            {
                VkBufferCopy copy_region{};
                copy_region.srcOffset = src_buffer->arena_offset + copied;
                copy_region.dstOffset = ring_offset;
                copy_region.size = chunk;
                vkCmdCopyBuffer(cmd, src_buffer->buffer, ring.buffer, 1, &copy_region);
            });
        std::memcpy(dst_bytes + copied, static_cast<const uint8_t *>(ring.mapped) + ring_offset,
                    static_cast<size_t>(chunk));
        copied += chunk;
    }
}

void VulkanMemoryManager::copy_buffer_to_buffer(uint32_t device_id, VulkanBuffer *src,
                                                VulkanBuffer *dst, VkDeviceSize size_bytes,
                                                VkDeviceSize src_offset, VkDeviceSize dst_offset)
{
    if (size_bytes == 0)
        return;
    auto ctx = VulkanManager::instance_ref().get_device(device_id);
    ctx->record_copy(src->buffer, dst->buffer, size_bytes, src->arena_offset + src_offset,
                     dst->arena_offset + dst_offset, IntrusivePtr<VulkanBuffer>(src),
                     IntrusivePtr<VulkanBuffer>(dst));
}

void VulkanMemoryManager::copy_cross_device(uint32_t src_device_id, VulkanBuffer *src_buffer,
                                            uint32_t dst_device_id, VulkanBuffer *dst_buffer,
                                            VkDeviceSize size_bytes, VkDeviceSize src_offset,
                                            VkDeviceSize dst_offset)
{
    if (size_bytes == 0)
        return;

    if (src_device_id == dst_device_id)
    {
        copy_buffer_to_buffer(src_device_id, src_buffer, dst_buffer, size_bytes, src_offset,
                              dst_offset);
        return;
    }

    std::vector<uint8_t> host_tmp(static_cast<size_t>(size_bytes));
    {
        auto src_ctx = VulkanManager::instance_ref().get_device(src_device_id);
        DeviceMemoryPool &src_pool = ensure_pool(*src_ctx);
        std::lock_guard<std::mutex> staging_lock(src_pool.staging_mutex);
        DeviceMemoryPool::StagingRing &ring = ensure_staging_ring(*src_ctx, src_pool);
        VkDeviceSize copied = 0;
        while (copied < size_bytes)
        {
            VkDeviceSize chunk = std::min(size_bytes - copied, ring.capacity);
            VkDeviceSize aligned_chunk = align_up(chunk, 64ULL);
            if (ring.head + aligned_chunk > ring.capacity)
            {
                src_ctx->synchronize();
                ring.head = 0;
            }
            VkDeviceSize ring_off = ring.head;
            ring.head += aligned_chunk;
            src_ctx->submit_transfer(
                [&](VkCommandBuffer cmd)
                {
                    VkBufferCopy copy_region{};
                    copy_region.srcOffset = src_buffer->arena_offset + src_offset + copied;
                    copy_region.dstOffset = ring_off;
                    copy_region.size = chunk;
                    vkCmdCopyBuffer(cmd, src_buffer->buffer, ring.buffer, 1, &copy_region);
                });
            std::memcpy(host_tmp.data() + copied,
                        static_cast<const uint8_t *>(ring.mapped) + ring_off,
                        static_cast<size_t>(chunk));
            copied += chunk;
        }
    }

    {
        auto dst_ctx = VulkanManager::instance_ref().get_device(dst_device_id);
        DeviceMemoryPool &dst_pool = ensure_pool(*dst_ctx);
        std::lock_guard<std::mutex> staging_lock(dst_pool.staging_mutex);
        DeviceMemoryPool::StagingRing &ring = ensure_staging_ring(*dst_ctx, dst_pool);
        const VkDeviceSize max_chunk = ring.capacity / 2;
        VkDeviceSize copied = 0;
        while (copied < size_bytes)
        {
            VkDeviceSize chunk = std::min(size_bytes - copied, max_chunk);
            VkDeviceSize aligned_chunk = align_up(chunk, 64ULL);
            if (ring.head + aligned_chunk > ring.capacity)
            {
                dst_ctx->synchronize();
                ring.head = 0;
            }
            VkDeviceSize ring_off = ring.head;
            ring.head += aligned_chunk;
            std::memcpy(static_cast<uint8_t *>(ring.mapped) + ring_off, host_tmp.data() + copied,
                        static_cast<size_t>(chunk));
            dst_ctx->record_copy(ring.buffer, dst_buffer->buffer, chunk, ring_off,
                                 dst_buffer->arena_offset + dst_offset + copied);
            copied += chunk;
        }
    }
}

} // namespace vulkann

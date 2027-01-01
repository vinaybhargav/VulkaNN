#pragma once

#include <array>
#include <bit>
#include <cstdint>
#include <limits>
#include <memory>
#include <vector>
#include <vulkan/vulkan.h>

namespace vulkann
{

class VulkanDeviceContext;

// O(1) Two-Level Segregated Fit (TLSF) GPU arena slab sub-allocator using C++20
// <bit> intrinsics (std::bit_width, std::countr_zero) and a pre-reserved flat
// BlockNode pool for zero-malloc allocation and coalescing after warmup.
class TlsfArenaSlab
{
  public:
    static constexpr uint32_t kInvalid = std::numeric_limits<uint32_t>::max();
    static constexpr VkDeviceSize kMinAlign = 256ULL;
    static constexpr uint32_t kFlMin = 8u;  // 2^8 = 256 bytes
    static constexpr uint32_t kFlMax = 32u; // 2^32 = 4 GiB
    static constexpr uint32_t kFlCount = kFlMax - kFlMin + 1u;
    static constexpr uint32_t kSlLog2 = 4u; // 16 second-level bins per first-level class
    static constexpr uint32_t kSlCount = 1u << kSlLog2;
    static constexpr size_t kInitialNodeCapacity = 4096u;

    struct BlockNode
    {
        VkDeviceSize offset = 0;
        VkDeviceSize size = 0;
        uint32_t prev_phys = kInvalid;
        uint32_t next_phys = kInvalid;
        uint32_t prev_free = kInvalid;
        uint32_t next_free = kInvalid;
        uint64_t alloc_id = 0;
        uint32_t site_id = 0;
        bool is_free = false;
        bool in_use = false;
    };

    struct BlockSnapshot
    {
        VkDeviceSize offset = 0;
        VkDeviceSize size = 0;
        uint64_t alloc_id = 0;
        uint32_t site_id = 0;
        bool is_free = false;
    };

    std::shared_ptr<VulkanDeviceContext> device_ctx;
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkDeviceAddress base_device_address = 0;
    VkDeviceSize total_size = 0;
    VkDeviceSize used_bytes = 0;
    VkBufferUsageFlags usage = 0;
    VkMemoryPropertyFlags properties = 0;

    TlsfArenaSlab() = default;
    ~TlsfArenaSlab();
    TlsfArenaSlab(const TlsfArenaSlab &) = delete;
    TlsfArenaSlab &operator=(const TlsfArenaSlab &) = delete;

    void init(VkDeviceSize size_bytes)
    {
        total_size = size_bytes;
        used_bytes = 0;
        fl_bitmap = 0;
        sl_bitmap.fill(0);
        for (auto &row : free_heads)
        {
            row.fill(kInvalid);
        }

        nodes.reserve(kInitialNodeCapacity);
        free_node_stack.reserve(kInitialNodeCapacity);

        const uint32_t root = alloc_node();
        nodes[root].offset = 0;
        nodes[root].size = size_bytes;
        nodes[root].prev_phys = kInvalid;
        nodes[root].next_phys = kInvalid;
        nodes[root].is_free = true;
        nodes[root].alloc_id = 0;
        nodes[root].site_id = 0;
        insert_free_block(root);
    }

    bool allocate_slice(VkDeviceSize aligned_size, uint64_t alloc_id, uint32_t site_id,
                        VkDeviceSize &out_offset, uint32_t &out_node_idx) noexcept
    {
        if (aligned_size == 0)
        {
            aligned_size = kMinAlign;
        }
        uint32_t fl_idx = 0;
        uint32_t sl_idx = 0;
        mapping_search(aligned_size, fl_idx, sl_idx);
        const uint32_t block_idx = find_suitable_block(fl_idx, sl_idx);
        if (block_idx == kInvalid)
        {
            return false;
        }

        remove_free_block(block_idx);

        BlockNode &blk = nodes[block_idx];
        const VkDeviceSize rem = blk.size - aligned_size;
        if (rem >= kMinAlign)
        {
            const uint32_t tail_idx = alloc_node();
            BlockNode &blk_ref = nodes[block_idx];
            BlockNode &tail = nodes[tail_idx];
            tail.offset = blk_ref.offset + aligned_size;
            tail.size = rem;
            tail.prev_phys = block_idx;
            tail.next_phys = blk_ref.next_phys;
            tail.is_free = true;
            tail.alloc_id = 0;
            tail.site_id = 0;

            if (blk_ref.next_phys != kInvalid)
            {
                nodes[blk_ref.next_phys].prev_phys = tail_idx;
            }
            blk_ref.next_phys = tail_idx;
            blk_ref.size = aligned_size;

            insert_free_block(tail_idx);
        }

        BlockNode &final_blk = nodes[block_idx];
        final_blk.is_free = false;
        final_blk.alloc_id = alloc_id;
        final_blk.site_id = site_id;
        used_bytes += final_blk.size;
        out_offset = final_blk.offset;
        out_node_idx = block_idx;
        return true;
    }

    void free_slice(uint32_t node_idx) noexcept
    {
        if (node_idx == kInvalid || node_idx >= nodes.size() || !nodes[node_idx].in_use)
        {
            return;
        }

        BlockNode &blk = nodes[node_idx];
        if (blk.is_free)
        {
            return;
        }

        used_bytes -= blk.size;
        blk.is_free = true;
        blk.alloc_id = 0;
        blk.site_id = 0;

        // Coalesce with previous physical block if free.
        const uint32_t prev = blk.prev_phys;
        if (prev != kInvalid && nodes[prev].is_free)
        {
            remove_free_block(prev);
            nodes[prev].size += nodes[node_idx].size;
            nodes[prev].next_phys = nodes[node_idx].next_phys;
            if (nodes[node_idx].next_phys != kInvalid)
            {
                nodes[nodes[node_idx].next_phys].prev_phys = prev;
            }
            release_node(node_idx);
            node_idx = prev;
        }

        // Coalesce with next physical block if free.
        const uint32_t next = nodes[node_idx].next_phys;
        if (next != kInvalid && nodes[next].is_free)
        {
            remove_free_block(next);
            nodes[node_idx].size += nodes[next].size;
            nodes[node_idx].next_phys = nodes[next].next_phys;
            if (nodes[next].next_phys != kInvalid)
            {
                nodes[nodes[next].next_phys].prev_phys = node_idx;
            }
            release_node(next);
        }

        insert_free_block(node_idx);
    }

    std::vector<BlockSnapshot> snapshot_blocks() const
    {
        std::vector<BlockSnapshot> out;
        // Walk physical chain starting from offset 0 (node 0 is always physical head if in_use,
        // or find head via prev_phys == kInvalid).
        uint32_t head = kInvalid;
        for (uint32_t i = 0; i < static_cast<uint32_t>(nodes.size()); ++i)
        {
            if (nodes[i].in_use && nodes[i].prev_phys == kInvalid)
            {
                head = i;
                break;
            }
        }
        uint32_t cur = head;
        while (cur != kInvalid)
        {
            const BlockNode &n = nodes[cur];
            out.push_back({n.offset, n.size, n.alloc_id, n.site_id, n.is_free});
            cur = n.next_phys;
        }
        return out;
    }

  private:
    std::vector<BlockNode> nodes;
    std::vector<uint32_t> free_node_stack;
    uint32_t fl_bitmap = 0;
    std::array<uint16_t, kFlCount> sl_bitmap{};
    std::array<std::array<uint32_t, kSlCount>, kFlCount> free_heads{};

    static void mapping_insert(VkDeviceSize size, uint32_t &out_fl_idx,
                               uint32_t &out_sl_idx) noexcept
    {
        uint32_t fl = static_cast<uint32_t>(std::bit_width(size) - 1);
        if (fl < kFlMin)
        {
            fl = kFlMin;
        }
        if (fl > kFlMax)
        {
            fl = kFlMax;
        }
        out_fl_idx = fl - kFlMin;
        out_sl_idx = static_cast<uint32_t>((size >> (fl - kSlLog2)) & (kSlCount - 1u));
    }

    static void mapping_search(VkDeviceSize size, uint32_t &out_fl_idx,
                               uint32_t &out_sl_idx) noexcept
    {
        uint32_t fl = static_cast<uint32_t>(std::bit_width(size) - 1);
        if (fl >= kFlMin && fl <= kFlMax)
        {
            const VkDeviceSize round = (1ULL << (fl - kSlLog2)) - 1ULL;
            size += round;
        }
        mapping_insert(size, out_fl_idx, out_sl_idx);
    }

    uint32_t find_suitable_block(uint32_t fl_idx, uint32_t sl_idx) const noexcept
    {
        if (fl_idx >= kFlCount)
        {
            return kInvalid;
        }
        uint32_t sl_map = static_cast<uint32_t>(sl_bitmap[fl_idx]) & (~0u << sl_idx);
        if (sl_map == 0u)
        {
            const uint32_t fl_map =
                (fl_idx + 1u < kFlCount) ? (fl_bitmap & (~0u << (fl_idx + 1u))) : 0u;
            if (fl_map == 0u)
            {
                return kInvalid;
            }
            fl_idx = static_cast<uint32_t>(std::countr_zero(fl_map));
            sl_map = static_cast<uint32_t>(sl_bitmap[fl_idx]);
        }
        sl_idx = static_cast<uint32_t>(std::countr_zero(sl_map));
        return free_heads[fl_idx][sl_idx];
    }

    void insert_free_block(uint32_t node_idx) noexcept
    {
        uint32_t fl_idx = 0;
        uint32_t sl_idx = 0;
        mapping_insert(nodes[node_idx].size, fl_idx, sl_idx);

        const uint32_t current_head = free_heads[fl_idx][sl_idx];
        nodes[node_idx].prev_free = kInvalid;
        nodes[node_idx].next_free = current_head;
        if (current_head != kInvalid)
        {
            nodes[current_head].prev_free = node_idx;
        }
        free_heads[fl_idx][sl_idx] = node_idx;
        fl_bitmap |= (1u << fl_idx);
        sl_bitmap[fl_idx] = static_cast<uint16_t>(sl_bitmap[fl_idx] | (1u << sl_idx));
    }

    void remove_free_block(uint32_t node_idx) noexcept
    {
        uint32_t fl_idx = 0;
        uint32_t sl_idx = 0;
        mapping_insert(nodes[node_idx].size, fl_idx, sl_idx);

        const uint32_t prev = nodes[node_idx].prev_free;
        const uint32_t next = nodes[node_idx].next_free;
        if (next != kInvalid)
        {
            nodes[next].prev_free = prev;
        }
        if (prev != kInvalid)
        {
            nodes[prev].next_free = next;
        }
        else
        {
            free_heads[fl_idx][sl_idx] = next;
            if (next == kInvalid)
            {
                sl_bitmap[fl_idx] = static_cast<uint16_t>(sl_bitmap[fl_idx] & ~(1u << sl_idx));
                if (sl_bitmap[fl_idx] == 0u)
                {
                    fl_bitmap &= ~(1u << fl_idx);
                }
            }
        }
        nodes[node_idx].prev_free = kInvalid;
        nodes[node_idx].next_free = kInvalid;
    }

    uint32_t alloc_node() noexcept
    {
        if (!free_node_stack.empty())
        {
            const uint32_t idx = free_node_stack.back();
            free_node_stack.pop_back();
            nodes[idx] = BlockNode{};
            nodes[idx].in_use = true;
            return idx;
        }
        const uint32_t idx = static_cast<uint32_t>(nodes.size());
        nodes.push_back(BlockNode{});
        nodes[idx].in_use = true;
        return idx;
    }

    void release_node(uint32_t idx) noexcept
    {
        nodes[idx].in_use = false;
        nodes[idx].is_free = false;
        free_node_stack.push_back(idx);
    }
};

} // namespace vulkann

#include "vk_pipeline.hpp"
#include "vk_context.hpp"
#include "vk_memory.hpp"
#include <array>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <unordered_map>

namespace vulkann
{

namespace
{

std::string get_pipeline_cache_path(uint32_t device_id)
{
    const char *home = std::getenv("HOME");
    std::filesystem::path dir;
    if (home && *home)
    {
        dir = std::filesystem::path(home) / ".cache" / "vulkann";
    }
    else
    {
        dir = std::filesystem::temp_directory_path() / "vulkann_cache";
    }
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    return (dir / ("pipeline_cache_dev" + std::to_string(device_id) + ".bin")).string();
}

std::vector<uint32_t> read_spirv_file(const std::string &filepath)
{
    std::ifstream file(filepath, std::ios::ate | std::ios::binary);
    if (!file.is_open())
    {
        throw std::runtime_error("Failed to open SPIR-V file: " + filepath);
    }
    size_t file_size = static_cast<size_t>(file.tellg());
    std::vector<uint32_t> buffer(file_size / sizeof(uint32_t));
    file.seekg(0);
    file.read(reinterpret_cast<char *>(buffer.data()), static_cast<std::streamsize>(file_size));
    return buffer;
}

VkPipelineCache ensure_device_pipeline_cache(VulkanDeviceContext &dev)
{
    std::lock_guard<std::mutex> lock(dev.pipeline_cache_mutex);
    if (dev.pipeline_cache != VK_NULL_HANDLE)
    {
        return dev.pipeline_cache;
    }

    const std::string cache_path = get_pipeline_cache_path(dev.device_id);
    std::vector<char> cache_data;
    std::ifstream f(cache_path, std::ios::binary | std::ios::ate);
    if (f.is_open())
    {
        size_t sz = static_cast<size_t>(f.tellg());
        if (sz >= 16)
        {
            f.seekg(0);
            cache_data.resize(sz);
            f.read(cache_data.data(), static_cast<std::streamsize>(sz));
        }
    }

    VkPipelineCacheCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO;
    if (!cache_data.empty())
    {
        ci.initialDataSize = cache_data.size();
        ci.pInitialData = cache_data.data();
    }

    VkPipelineCache pcache = VK_NULL_HANDLE;
    VkResult res = vkCreatePipelineCache(dev.device, &ci, nullptr, &pcache);
    if (res != VK_SUCCESS)
    {
        ci.initialDataSize = 0;
        ci.pInitialData = nullptr;
        vkCreatePipelineCache(dev.device, &ci, nullptr, &pcache);
    }

    dev.pipeline_cache = pcache;
    return pcache;
}

} // namespace

KernelId kernel_id_from_name(std::string_view name)
{
    static const std::unordered_map<std::string_view, KernelId> kMap = []()
    {
        std::unordered_map<std::string_view, KernelId> m;
        m.reserve(kNumKernels);
        for (size_t i = 0; i < kNumKernels; ++i)
        {
            auto kid = static_cast<KernelId>(i);
            m.emplace(kernel_name(kid), kid);
        }
        return m;
    }();
    auto it = kMap.find(name);
    if (it == kMap.end())
    {
        throw std::runtime_error("Unknown Slang kernel name: " + std::string(name));
    }
    return it->second;
}

VulkanPipelineManager::VulkanPipelineManager() : shader_dir("shaders")
{
}

VulkanPipelineManager &VulkanPipelineManager::instance()
{
    static VulkanPipelineManager *mgr = new VulkanPipelineManager();
    return *mgr;
}

void VulkanPipelineManager::set_shader_directory(const std::string &dir)
{
    shader_dir = dir;
}

std::string VulkanPipelineManager::get_shader_directory() const
{
    return shader_dir;
}

void VulkanPipelineManager::flush_device_pipeline_cache(VulkanDeviceContext &dev)
{
    std::lock_guard<std::mutex> lock(dev.pipeline_cache_mutex);
    if (!dev.pipeline_cache_dirty || dev.device == VK_NULL_HANDLE ||
        dev.pipeline_cache == VK_NULL_HANDLE)
    {
        return;
    }
    size_t data_size = 0;
    VkResult res = vkGetPipelineCacheData(dev.device, dev.pipeline_cache, &data_size, nullptr);
    if (res == VK_SUCCESS && data_size > 0)
    {
        std::vector<char> data(data_size);
        res = vkGetPipelineCacheData(dev.device, dev.pipeline_cache, &data_size, data.data());
        if (res == VK_SUCCESS && data_size > 0)
        {
            std::ofstream out(get_pipeline_cache_path(dev.device_id),
                              std::ios::binary | std::ios::trunc);
            if (out.is_open())
            {
                out.write(data.data(), static_cast<std::streamsize>(data_size));
            }
        }
    }
    dev.pipeline_cache_dirty = false;
}

void VulkanPipelineManager::destroy_device_pipelines(VulkanDeviceContext &dev)
{
    if (dev.device == VK_NULL_HANDLE)
    {
        return;
    }
    flush_device_pipeline_cache(dev);

    for (auto &slot : dev.pipelines)
    {
        PipelineRecord &rec = slot.record;
        if (!rec.initialized || rec.device == VK_NULL_HANDLE)
        {
            continue;
        }
        if (rec.compute_pipeline != VK_NULL_HANDLE)
        {
            vkDestroyPipeline(rec.device, rec.compute_pipeline, nullptr);
            rec.compute_pipeline = VK_NULL_HANDLE;
        }
        if (rec.pipeline_layout != VK_NULL_HANDLE)
        {
            vkDestroyPipelineLayout(rec.device, rec.pipeline_layout, nullptr);
            rec.pipeline_layout = VK_NULL_HANDLE;
        }
        if (rec.desc_pool != VK_NULL_HANDLE)
        {
            vkDestroyDescriptorPool(rec.device, rec.desc_pool, nullptr);
            rec.desc_pool = VK_NULL_HANDLE;
        }
        if (rec.desc_layout != VK_NULL_HANDLE)
        {
            vkDestroyDescriptorSetLayout(rec.device, rec.desc_layout, nullptr);
            rec.desc_layout = VK_NULL_HANDLE;
        }
        if (rec.shader_module != VK_NULL_HANDLE)
        {
            vkDestroyShaderModule(rec.device, rec.shader_module, nullptr);
            rec.shader_module = VK_NULL_HANDLE;
        }
        rec.device = VK_NULL_HANDLE;
        rec.initialized = false;
    }

    {
        std::lock_guard<std::mutex> jlk(dev.jit_pipeline_mutex);
        for (auto &kv : dev.jit_pipelines)
        {
            PipelineRecord &rec = kv.second;
            if (rec.compute_pipeline != VK_NULL_HANDLE)
                vkDestroyPipeline(dev.device, rec.compute_pipeline, nullptr);
            if (rec.pipeline_layout != VK_NULL_HANDLE)
                vkDestroyPipelineLayout(dev.device, rec.pipeline_layout, nullptr);
            if (rec.desc_pool != VK_NULL_HANDLE)
                vkDestroyDescriptorPool(dev.device, rec.desc_pool, nullptr);
            if (rec.desc_layout != VK_NULL_HANDLE)
                vkDestroyDescriptorSetLayout(dev.device, rec.desc_layout, nullptr);
            if (rec.shader_module != VK_NULL_HANDLE)
                vkDestroyShaderModule(dev.device, rec.shader_module, nullptr);
        }
        dev.jit_pipelines.clear();
    }

    std::lock_guard<std::mutex> lock(dev.pipeline_cache_mutex);
    if (dev.pipeline_cache != VK_NULL_HANDLE)
    {
        vkDestroyPipelineCache(dev.device, dev.pipeline_cache, nullptr);
        dev.pipeline_cache = VK_NULL_HANDLE;
    }
    dev.pipeline_cache_dirty = false;
}

void VulkanPipelineManager::clear()
{
    VulkanManager::instance_ref().for_each_active_device([](VulkanDeviceContext &dev)
                                                         { destroy_device_pipelines(dev); });
}

PipelineRecord &VulkanPipelineManager::get_or_create_pipeline(VulkanDeviceContext &dev,
                                                              KernelId kid,
                                                              uint32_t num_storage_buffers,
                                                              size_t push_constant_size)
{
    OncePipelineSlot &slot = dev.pipelines[static_cast<size_t>(kid)];
    std::call_once(
        slot.once,
        [&]()
        {
            const std::string name(kernel_name(kid));
            const std::string full_path = shader_dir + "/" + name + ".spv";
            std::vector<uint32_t> code = read_spirv_file(full_path);

            PipelineRecord rec;
            rec.device = dev.device;
            rec.num_buffers = num_storage_buffers;

            VkShaderModuleCreateInfo module_info{};
            module_info.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
            module_info.codeSize = code.size() * sizeof(uint32_t);
            module_info.pCode = code.data();

            if (vkCreateShaderModule(dev.device, &module_info, nullptr, &rec.shader_module) !=
                VK_SUCCESS)
            {
                throw std::runtime_error("vkCreateShaderModule failed for " + full_path);
            }

            constexpr size_t kStackBindings = 16;
            std::array<VkDescriptorSetLayoutBinding, kStackBindings> stack_bindings{};
            std::vector<VkDescriptorSetLayoutBinding> heap_bindings;
            VkDescriptorSetLayoutBinding *bindings = stack_bindings.data();
            if (num_storage_buffers > kStackBindings)
            {
                heap_bindings.resize(num_storage_buffers);
                bindings = heap_bindings.data();
            }
            for (uint32_t i = 0; i < num_storage_buffers; ++i)
            {
                bindings[i] = {};
                bindings[i].binding = i;
                bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                bindings[i].descriptorCount = 1;
                bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
            }

            VkDescriptorSetLayoutCreateInfo layout_info{};
            layout_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
            if (dev.has_push_descriptor && dev.cmd_push_descriptor_set != nullptr)
            {
                layout_info.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR;
            }
            layout_info.bindingCount = num_storage_buffers;
            layout_info.pBindings = bindings;

            if (vkCreateDescriptorSetLayout(dev.device, &layout_info, nullptr, &rec.desc_layout) !=
                VK_SUCCESS)
            {
                throw std::runtime_error("vkCreateDescriptorSetLayout failed for " + name);
            }

            VkPushConstantRange pc_range{};
            pc_range.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
            pc_range.offset = 0;
            pc_range.size = static_cast<uint32_t>(push_constant_size);

            VkPipelineLayoutCreateInfo pipeline_layout_info{};
            pipeline_layout_info.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
            pipeline_layout_info.setLayoutCount = 1;
            pipeline_layout_info.pSetLayouts = &rec.desc_layout;
            if (push_constant_size > 0)
            {
                pipeline_layout_info.pushConstantRangeCount = 1;
                pipeline_layout_info.pPushConstantRanges = &pc_range;
            }

            if (vkCreatePipelineLayout(dev.device, &pipeline_layout_info, nullptr,
                                       &rec.pipeline_layout) != VK_SUCCESS)
            {
                throw std::runtime_error("vkCreatePipelineLayout failed for " + name);
            }

            VkComputePipelineCreateInfo pipeline_info{};
            pipeline_info.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
            pipeline_info.layout = rec.pipeline_layout;
            pipeline_info.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
            pipeline_info.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
            pipeline_info.stage.module = rec.shader_module;
            pipeline_info.stage.pName = "main";

            VkPipelineShaderStageRequiredSubgroupSizeCreateInfoEXT req_subgroup_size{};
            req_subgroup_size.sType =
                VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO_EXT;
            if (dev.capabilities.subgroup_size_control && dev.capabilities.subgroup_size > 0)
            {
                req_subgroup_size.requiredSubgroupSize = dev.capabilities.subgroup_size;
                pipeline_info.stage.pNext = &req_subgroup_size;
                pipeline_info.stage.flags =
                    VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT_EXT;
            }

            VkPipelineCache pcache = ensure_device_pipeline_cache(dev);
            VkResult res = vkCreateComputePipelines(dev.device, pcache, 1, &pipeline_info, nullptr,
                                                    &rec.compute_pipeline);
            if (res != VK_SUCCESS)
            {
                pipeline_info.stage.pNext = nullptr;
                pipeline_info.stage.flags = 0;
                res = vkCreateComputePipelines(dev.device, pcache, 1, &pipeline_info, nullptr,
                                               &rec.compute_pipeline);
            }
            if (res != VK_SUCCESS)
            {
                throw std::runtime_error("vkCreateComputePipelines failed for " + name);
            }

            {
                std::lock_guard<std::mutex> lock(dev.pipeline_cache_mutex);
                dev.pipeline_cache_dirty = true;
            }

            if (!dev.has_push_descriptor || dev.cmd_push_descriptor_set == nullptr)
            {
                constexpr uint32_t kSetsPerPool = 2048;

                VkDescriptorPoolSize pool_size{};
                pool_size.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                pool_size.descriptorCount = num_storage_buffers * kSetsPerPool;

                VkDescriptorPoolCreateInfo pool_info{};
                pool_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
                pool_info.flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT;
                pool_info.maxSets = kSetsPerPool;
                pool_info.poolSizeCount = 1;
                pool_info.pPoolSizes = &pool_size;

                if (vkCreateDescriptorPool(dev.device, &pool_info, nullptr, &rec.desc_pool) !=
                    VK_SUCCESS)
                {
                    throw std::runtime_error("vkCreateDescriptorPool failed for " + name);
                }
            }

            rec.initialized = true;
            slot.record = rec;
        });

    return slot.record;
}

VkDescriptorSet VulkanPipelineManager::allocate_descriptor_set(VulkanDeviceContext &dev,
                                                               PipelineRecord &record, KernelId kid)
{
    VkDescriptorSetAllocateInfo alloc_info{};
    alloc_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    alloc_info.descriptorPool = record.desc_pool;
    alloc_info.descriptorSetCount = 1;
    alloc_info.pSetLayouts = &record.desc_layout;

    VkDescriptorSet set = VK_NULL_HANDLE;
    VkResult res = vkAllocateDescriptorSets(dev.device, &alloc_info, &set);
    if (res != VK_SUCCESS)
    {
        throw std::runtime_error("vkAllocateDescriptorSets failed for " +
                                 std::string(kernel_name(kid)) + ": " + std::to_string(res) +
                                 " (descriptor pool exhausted; check kMaxPendingDescSets)");
    }
    return set;
}

void VulkanPipelineManager::dispatch(uint32_t device_id, KernelId kid,
                                     std::span<VulkanBuffer *const> buffers,
                                     const void *push_constants, size_t push_constants_size,
                                     uint32_t group_count_x, uint32_t group_count_y,
                                     uint32_t group_count_z)
{
    if (group_count_x == 0 || group_count_y == 0 || group_count_z == 0)
    {
        return;
    }

    for (size_t i = 0; i < buffers.size(); ++i)
    {
        VulkanBuffer *b = buffers[i];
        if (b != nullptr && b->device_ctx && b->device_ctx->device_id != device_id)
        {
            throw std::runtime_error("Device mismatch in kernel '" + std::string(kernel_name(kid)) +
                                     "' at binding " + std::to_string(i) +
                                     ": expected vk:" + std::to_string(device_id) +
                                     ", got vk:" + std::to_string(b->device_ctx->device_id) +
                                     " (buffer_bytes=" + std::to_string(b->size) +
                                     "). Call tensor.to('vk:" + std::to_string(device_id) +
                                     "') to move them to the same device.");
        }
    }

    auto dev = VulkanManager::instance_ref().get_device(device_id);
    PipelineRecord &rec = get_or_create_pipeline(*dev, kid, static_cast<uint32_t>(buffers.size()),
                                                 push_constants_size);

    const bool use_push = dev->has_push_descriptor && dev->cmd_push_descriptor_set != nullptr;
    const bool write_breadcrumbs = DebugRuntime::instance().crash_breadcrumbs_enabled() &&
                                   dev->breadcrumbs.buffer != VK_NULL_HANDLE;
    std::string call_site;
    if (write_breadcrumbs)
    {
        call_site = DebugRuntime::instance().take_next_call_site();
    }

    dev->record_dispatch(
        [&](VkCommandBuffer cmd)
        {
            constexpr size_t kStackBuffers = 16;
            std::array<VkDescriptorBufferInfo, kStackBuffers> stack_infos{};
            std::array<VkWriteDescriptorSet, kStackBuffers> stack_writes{};
            std::vector<VkDescriptorBufferInfo> heap_infos;
            std::vector<VkWriteDescriptorSet> heap_writes;

            VkDescriptorBufferInfo *buffer_infos = stack_infos.data();
            VkWriteDescriptorSet *writes = stack_writes.data();
            if (buffers.size() > kStackBuffers)
            {
                heap_infos.resize(buffers.size());
                heap_writes.resize(buffers.size());
                buffer_infos = heap_infos.data();
                writes = heap_writes.data();
            }

            const VkDescriptorSet desc_set =
                use_push ? VK_NULL_HANDLE : allocate_descriptor_set(*dev, rec, kid);

            for (size_t i = 0; i < buffers.size(); ++i)
            {
                VulkanBuffer *buf = buffers[i];
                if (buf == nullptr)
                {
                    // Bind per-device read-only 64B zero dummy_buffer for optional parameters
                    buffer_infos[i].buffer = dev->dummy_buffer;
                    buffer_infos[i].offset = 0;
                    buffer_infos[i].range = 64;
                }
                else
                {
                    buffer_infos[i].buffer = buf->buffer;
                    buffer_infos[i].offset = buf->arena_offset;
                    buffer_infos[i].range = buf->from_arena ? buf->arena_block_size : VK_WHOLE_SIZE;
                }

                writes[i] = {};
                writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                writes[i].dstSet = desc_set;
                writes[i].dstBinding = static_cast<uint32_t>(i);
                writes[i].dstArrayElement = 0;
                writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                writes[i].descriptorCount = 1;
                writes[i].pBufferInfo = &buffer_infos[i];
            }

            uint32_t bc_slot = 0;
            uint32_t bc_seq = 0;
            if (write_breadcrumbs)
            {
                bc_seq = dev->breadcrumbs.next_seq++;
                if (dev->breadcrumbs.next_seq == 0 ||
                    (dev->breadcrumbs.next_seq & 0x80000000u) != 0u)
                {
                    dev->breadcrumbs.next_seq = 1;
                }
                bc_slot = bc_seq % BreadcrumbRing::kSlots;
                BreadcrumbEntry &meta = dev->breadcrumbs.meta[bc_slot];
                meta.seq_id = bc_seq;
                meta.kernel_id = static_cast<uint16_t>(kid);
                meta.group_x = group_count_x;
                meta.group_y = group_count_y;
                meta.group_z = group_count_z;
                meta.completed = false;
                meta.call_site = std::move(call_site);

                vkCmdFillBuffer(cmd, dev->breadcrumbs.buffer,
                                static_cast<VkDeviceSize>(bc_slot) * sizeof(uint32_t),
                                sizeof(uint32_t), bc_seq);
            }

            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, rec.compute_pipeline);
            if (use_push)
            {
                dev->cmd_push_descriptor_set(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                             rec.pipeline_layout, 0,
                                             static_cast<uint32_t>(buffers.size()), writes);
            }
            else
            {
                vkUpdateDescriptorSets(dev->device, static_cast<uint32_t>(buffers.size()), writes,
                                       0, nullptr);
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, rec.pipeline_layout, 0,
                                        1, &desc_set, 0, nullptr);
            }

            if (push_constants != nullptr && push_constants_size > 0)
            {
                vkCmdPushConstants(cmd, rec.pipeline_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                                   static_cast<uint32_t>(push_constants_size), push_constants);
            }

            vkCmdDispatch(cmd, group_count_x, group_count_y, group_count_z);

            if (write_breadcrumbs)
            {
                vkCmdFillBuffer(cmd, dev->breadcrumbs.buffer,
                                static_cast<VkDeviceSize>(bc_slot) * sizeof(uint32_t),
                                sizeof(uint32_t), bc_seq | 0x80000000u);
            }

            return DescriptorAllocation{rec.desc_pool, desc_set};
        },
        buffers);
}

void VulkanPipelineManager::dispatch_check_numerics(uint32_t device_id, VulkanBuffer *data_buf,
                                                    VkBuffer anomaly_buf,
                                                    const void *push_constants,
                                                    size_t push_constants_size,
                                                    uint32_t group_count_x)
{
    if (group_count_x == 0 || data_buf == nullptr || anomaly_buf == VK_NULL_HANDLE)
    {
        return;
    }
    auto dev = VulkanManager::instance_ref().get_device(device_id);
    PipelineRecord &rec =
        get_or_create_pipeline(*dev, KernelId::check_numerics, 2u, push_constants_size);
    const bool use_push = dev->has_push_descriptor && dev->cmd_push_descriptor_set != nullptr;
    std::array<VulkanBuffer *, 1> keep_bufs{data_buf};

    dev->record_dispatch(
        [&](VkCommandBuffer cmd) -> DescriptorAllocation
        {
            VkDescriptorBufferInfo buf_infos[2]{};
            buf_infos[0].buffer = data_buf->buffer;
            buf_infos[0].offset = data_buf->arena_offset;
            buf_infos[0].range = data_buf->size;
            buf_infos[1].buffer = anomaly_buf;
            buf_infos[1].offset = 0;
            buf_infos[1].range = 64;

            VkDescriptorSet desc_set = VK_NULL_HANDLE;
            if (!use_push)
            {
                desc_set = allocate_descriptor_set(*dev, rec, KernelId::check_numerics);
            }

            VkWriteDescriptorSet writes[2]{};
            for (uint32_t i = 0; i < 2; ++i)
            {
                writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                writes[i].dstSet = desc_set;
                writes[i].dstBinding = i;
                writes[i].descriptorCount = 1;
                writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                writes[i].pBufferInfo = &buf_infos[i];
            }

            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, rec.compute_pipeline);
            if (use_push)
            {
                dev->cmd_push_descriptor_set(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                             rec.pipeline_layout, 0, 2, writes);
            }
            else
            {
                vkUpdateDescriptorSets(dev->device, 2, writes, 0, nullptr);
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, rec.pipeline_layout, 0,
                                        1, &desc_set, 0, nullptr);
            }
            vkCmdPushConstants(cmd, rec.pipeline_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                               static_cast<uint32_t>(push_constants_size), push_constants);
            vkCmdDispatch(cmd, group_count_x, 1u, 1u);
            return DescriptorAllocation{rec.desc_pool, desc_set};
        },
        keep_bufs);
}

void VulkanPipelineManager::dispatch_jit(uint32_t device_id, uint64_t spirv_hash,
                                         const std::vector<uint32_t> &spirv,
                                         std::span<VulkanBuffer *const> buffers,
                                         const void *push_constants, size_t push_constants_size,
                                         uint32_t group_count_x, uint32_t group_count_y,
                                         uint32_t group_count_z)
{
    if (group_count_x == 0 || group_count_y == 0 || group_count_z == 0)
    {
        return;
    }

    auto dev = VulkanManager::instance_ref().get_device(device_id);
    PipelineRecord *rec_ptr = nullptr;
    {
        std::lock_guard<std::mutex> jlk(dev->jit_pipeline_mutex);
        auto it = dev->jit_pipelines.find(spirv_hash);
        if (it == dev->jit_pipelines.end())
        {
            PipelineRecord rec;
            rec.device = dev->device;
            rec.num_buffers = static_cast<uint32_t>(buffers.size());

            VkShaderModuleCreateInfo module_info{};
            module_info.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
            module_info.codeSize = spirv.size() * sizeof(uint32_t);
            module_info.pCode = spirv.data();
            if (vkCreateShaderModule(dev->device, &module_info, nullptr, &rec.shader_module) !=
                VK_SUCCESS)
            {
                throw std::runtime_error("vkCreateShaderModule failed for JIT kernel");
            }

            std::vector<VkDescriptorSetLayoutBinding> bindings(buffers.size());
            for (uint32_t i = 0; i < static_cast<uint32_t>(buffers.size()); ++i)
            {
                bindings[i].binding = i;
                bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                bindings[i].descriptorCount = 1;
                bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
            }

            VkDescriptorSetLayoutCreateInfo layout_info{};
            layout_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
            if (dev->has_push_descriptor && dev->cmd_push_descriptor_set != nullptr)
            {
                layout_info.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR;
            }
            layout_info.bindingCount = static_cast<uint32_t>(bindings.size());
            layout_info.pBindings = bindings.data();
            if (vkCreateDescriptorSetLayout(dev->device, &layout_info, nullptr, &rec.desc_layout) !=
                VK_SUCCESS)
            {
                throw std::runtime_error("vkCreateDescriptorSetLayout failed for JIT kernel");
            }

            VkPushConstantRange pc_range{};
            pc_range.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
            pc_range.offset = 0;
            pc_range.size = static_cast<uint32_t>(push_constants_size);

            VkPipelineLayoutCreateInfo pl_info{};
            pl_info.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
            pl_info.setLayoutCount = 1;
            pl_info.pSetLayouts = &rec.desc_layout;
            if (push_constants_size > 0)
            {
                pl_info.pushConstantRangeCount = 1;
                pl_info.pPushConstantRanges = &pc_range;
            }
            if (vkCreatePipelineLayout(dev->device, &pl_info, nullptr, &rec.pipeline_layout) !=
                VK_SUCCESS)
            {
                throw std::runtime_error("vkCreatePipelineLayout failed for JIT kernel");
            }

            VkComputePipelineCreateInfo cp_info{};
            cp_info.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
            cp_info.layout = rec.pipeline_layout;
            cp_info.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
            cp_info.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
            cp_info.stage.module = rec.shader_module;
            cp_info.stage.pName = "main";
            VkPipelineCache pcache = ensure_device_pipeline_cache(*dev);
            if (vkCreateComputePipelines(dev->device, pcache, 1, &cp_info, nullptr,
                                         &rec.compute_pipeline) != VK_SUCCESS)
            {
                throw std::runtime_error("vkCreateComputePipelines failed for JIT kernel");
            }
            rec.initialized = true;
            it = dev->jit_pipelines.emplace(spirv_hash, std::move(rec)).first;
        }
        rec_ptr = &it->second;
    }

    PipelineRecord &rec = *rec_ptr;
    const bool use_push = dev->has_push_descriptor && dev->cmd_push_descriptor_set != nullptr;
    dev->record_dispatch(
        [&](VkCommandBuffer cmd) -> DescriptorAllocation
        {
            std::vector<VkDescriptorBufferInfo> buf_infos(buffers.size());
            std::vector<VkWriteDescriptorSet> writes(buffers.size());
            VkDescriptorSet desc_set = VK_NULL_HANDLE;
            if (!use_push)
            {
                desc_set = allocate_descriptor_set(*dev, rec, KernelId::elementwise_unary_vec4);
            }
            for (uint32_t i = 0; i < static_cast<uint32_t>(buffers.size()); ++i)
            {
                VulkanBuffer *b = buffers[i];
                buf_infos[i].buffer = b->buffer;
                buf_infos[i].offset = b->arena_offset;
                buf_infos[i].range = b->size;
                writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                writes[i].dstSet = desc_set;
                writes[i].dstBinding = i;
                writes[i].descriptorCount = 1;
                writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                writes[i].pBufferInfo = &buf_infos[i];
            }
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, rec.compute_pipeline);
            if (use_push)
            {
                dev->cmd_push_descriptor_set(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                             rec.pipeline_layout, 0,
                                             static_cast<uint32_t>(writes.size()), writes.data());
            }
            else
            {
                vkUpdateDescriptorSets(dev->device, static_cast<uint32_t>(writes.size()),
                                       writes.data(), 0, nullptr);
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, rec.pipeline_layout, 0,
                                        1, &desc_set, 0, nullptr);
            }
            if (push_constants != nullptr && push_constants_size > 0)
            {
                vkCmdPushConstants(cmd, rec.pipeline_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                                   static_cast<uint32_t>(push_constants_size), push_constants);
            }
            vkCmdDispatch(cmd, group_count_x, group_count_y, group_count_z);
            return DescriptorAllocation{rec.desc_pool, desc_set};
        },
        buffers);
}

} // namespace vulkann

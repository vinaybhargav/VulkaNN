#include "vk_context.hpp"
#include "vk_graph.hpp"
#include "vk_memory.hpp"
#include "vk_pipeline.hpp"
#include <cstring>
#include <sstream>

namespace vulkann
{

VulkanDeviceContext::VulkanDeviceContext(uint32_t id, VkPhysicalDevice pdev)
    : device_id(id), physical_device(pdev)
{
    vkGetPhysicalDeviceProperties(physical_device, &properties);
    vkGetPhysicalDeviceMemoryProperties(physical_device, &memory_properties);
    total_vram_bytes = 0;
    for (uint32_t i = 0; i < memory_properties.memoryHeapCount; ++i)
    {
        if (memory_properties.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT)
        {
            total_vram_bytes += memory_properties.memoryHeaps[i].size;
        }
    }

    // Capabilities consulted by kernel selection: a variant is only considered
    // when the device reports it can run it.
    //
    // Subgroup data is a *property* struct and must be chained to
    // vkGetPhysicalDeviceProperties2; chaining it to the features query leaves
    // it silently zero-initialised.
    bool supported_shader_int64 = false;
    bool supported_shader_int16 = false;
    bool supported_uniform_storage_16bit = false;
    bool supported_shader_int8 = false;
    {
        VkPhysicalDeviceSubgroupProperties subgroup{};
        subgroup.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES;

        VkPhysicalDeviceProperties2 properties2{};
        properties2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        properties2.pNext = &subgroup;

        vkGetPhysicalDeviceProperties2(physical_device, &properties2);

        VkPhysicalDeviceShaderFloat16Int8Features float16{};
        float16.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES;

        VkPhysicalDevice16BitStorageFeatures storage_16bit{};
        storage_16bit.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES;
        storage_16bit.pNext = &float16;

        VkPhysicalDeviceFeatures2 features2{};
        features2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        features2.pNext = &storage_16bit;

        vkGetPhysicalDeviceFeatures2(physical_device, &features2);

        capabilities.subgroup_size = subgroup.subgroupSize;
        capabilities.max_workgroup_invocations = properties.limits.maxComputeWorkGroupInvocations;
        capabilities.max_shared_memory_bytes = properties.limits.maxComputeSharedMemorySize;
        capabilities.float16_arithmetic = float16.shaderFloat16 == VK_TRUE;
        capabilities.storage_16bit = storage_16bit.storageBuffer16BitAccess == VK_TRUE;
        capabilities.subgroup_basic =
            (subgroup.supportedOperations & VK_SUBGROUP_FEATURE_BASIC_BIT) != 0;
        capabilities.subgroup_arithmetic =
            (subgroup.supportedOperations & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) != 0;

        supported_shader_int64 = features2.features.shaderInt64 == VK_TRUE;
        supported_shader_int16 = features2.features.shaderInt16 == VK_TRUE;
        supported_uniform_storage_16bit =
            storage_16bit.uniformAndStorageBuffer16BitAccess == VK_TRUE;
        supported_shader_int8 = float16.shaderInt8 == VK_TRUE;
    }

    // Find compute queue family
    uint32_t queue_family_count = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(physical_device, &queue_family_count, nullptr);
    std::vector<VkQueueFamilyProperties> queue_families(queue_family_count);
    vkGetPhysicalDeviceQueueFamilyProperties(physical_device, &queue_family_count,
                                             queue_families.data());

    int selected_family = -1;
    // Prefer a dedicated compute queue if available, otherwise any queue with
    // compute bit
    for (uint32_t i = 0; i < queue_family_count; ++i)
    {
        if ((queue_families[i].queueFlags & VK_QUEUE_COMPUTE_BIT) &&
            !(queue_families[i].queueFlags & VK_QUEUE_GRAPHICS_BIT))
        {
            selected_family = i;
            break;
        }
    }
    if (selected_family == -1)
    {
        for (uint32_t i = 0; i < queue_family_count; ++i)
        {
            if (queue_families[i].queueFlags & VK_QUEUE_COMPUTE_BIT)
            {
                selected_family = i;
                break;
            }
        }
    }

    if (selected_family == -1)
    {
        throw std::runtime_error("No queue family with VK_QUEUE_COMPUTE_BIT found on device " +
                                 std::to_string(id));
    }
    compute_queue_family = static_cast<uint32_t>(selected_family);

    // Check for extensions (e.g. VK_KHR_cooperative_matrix)
    uint32_t ext_count = 0;
    vkEnumerateDeviceExtensionProperties(physical_device, nullptr, &ext_count, nullptr);
    std::vector<VkExtensionProperties> available_exts(ext_count);
    vkEnumerateDeviceExtensionProperties(physical_device, nullptr, &ext_count,
                                         available_exts.data());

    std::vector<const char *> enabled_extensions;
    bool has_atomic_float_ext = false;
    bool has_subgroup_size_ctrl_ext = false;
    bool has_coopmat2_ext = false;
    bool has_coopmat_maint1_ext = false;
    bool has_device_fault_ext = false;
    bool has_bda_ext = false;
    for (const auto &e : available_exts)
    {
        if (std::strcmp(e.extensionName, "VK_KHR_cooperative_matrix") == 0)
        {
            has_cooperative_matrix = true;
            enabled_extensions.push_back("VK_KHR_cooperative_matrix");
        }
        else if (std::strcmp(e.extensionName, "VK_NV_cooperative_matrix2") == 0)
        {
            has_coopmat2_ext = true;
        }
        else if (std::strcmp(e.extensionName, "VK_EXT_cooperative_matrix_maintenance1") == 0)
        {
            has_coopmat_maint1_ext = true;
        }
        else if (std::strcmp(e.extensionName, "VK_EXT_shader_atomic_float") == 0)
        {
            has_atomic_float_ext = true;
        }
        else if (std::strcmp(e.extensionName, "VK_EXT_subgroup_size_control") == 0)
        {
            has_subgroup_size_ctrl_ext = true;
        }
        else if (std::strcmp(e.extensionName, "VK_KHR_push_descriptor") == 0)
        {
            has_push_descriptor = true;
            enabled_extensions.push_back("VK_KHR_push_descriptor");
        }
        else if (std::strcmp(e.extensionName, "VK_KHR_buffer_device_address") == 0)
        {
            has_bda_ext = true;
        }
        else if (std::strcmp(e.extensionName, "VK_EXT_device_fault") == 0)
        {
            has_device_fault_ext = true;
        }
    }

    // Check if the device genuinely supports float32 buffer atomic add
    VkPhysicalDeviceShaderAtomicFloatFeaturesEXT atomic_float_features{};
    atomic_float_features.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT_FEATURES_EXT;
    if (has_atomic_float_ext)
    {
        VkPhysicalDeviceFeatures2 test_feats{};
        test_feats.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        test_feats.pNext = &atomic_float_features;
        vkGetPhysicalDeviceFeatures2(physical_device, &test_feats);
        if (atomic_float_features.shaderBufferFloat32AtomicAdd)
        {
            capabilities.shader_atomic_float = true;
            enabled_extensions.push_back("VK_EXT_shader_atomic_float");
        }
    }

    // Check if the device supports subgroup size control
    VkPhysicalDeviceSubgroupSizeControlFeaturesEXT ssc_features{};
    ssc_features.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES_EXT;
    if (has_subgroup_size_ctrl_ext)
    {
        VkPhysicalDeviceFeatures2 test_feats{};
        test_feats.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        test_feats.pNext = &ssc_features;
        vkGetPhysicalDeviceFeatures2(physical_device, &test_feats);
        if (ssc_features.subgroupSizeControl)
        {
            capabilities.subgroup_size_control = true;
            enabled_extensions.push_back("VK_EXT_subgroup_size_control");
        }
    }

    VkPhysicalDeviceCooperativeMatrixFeaturesKHR coop_features{};
    coop_features.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR;
    coop_features.cooperativeMatrix = VK_TRUE;

    VkPhysicalDeviceCooperativeMatrixMaintenance1FeaturesEXT coop_maint1_features{};
    coop_maint1_features.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_MAINTENANCE_1_FEATURES_EXT;
    if (has_coopmat_maint1_ext)
    {
        VkPhysicalDeviceFeatures2 test_feats{};
        test_feats.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        test_feats.pNext = &coop_maint1_features;
        vkGetPhysicalDeviceFeatures2(physical_device, &test_feats);
        capabilities.cooperative_matrix_maintenance1 = true;
        enabled_extensions.push_back("VK_EXT_cooperative_matrix_maintenance1");
    }

    VkPhysicalDeviceCooperativeMatrix2FeaturesNV coopmat2_features{};
    coopmat2_features.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_2_FEATURES_NV;
    if (has_coopmat2_ext)
    {
        VkPhysicalDeviceFeatures2 test_feats{};
        test_feats.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        test_feats.pNext = &coopmat2_features;
        vkGetPhysicalDeviceFeatures2(physical_device, &test_feats);
        if (coopmat2_features.cooperativeMatrixWorkgroupScope)
        {
            capabilities.coopmat2_workgroup_scope = true;
            capabilities.coopmat2_flexible_dimensions =
                coopmat2_features.cooperativeMatrixFlexibleDimensions == VK_TRUE;
            enabled_extensions.push_back("VK_NV_cooperative_matrix2");

            VkPhysicalDeviceCooperativeMatrix2PropertiesNV cm2_props{};
            cm2_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_2_PROPERTIES_NV;
            VkPhysicalDeviceProperties2 props2{};
            props2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
            props2.pNext = &cm2_props;
            vkGetPhysicalDeviceProperties2(physical_device, &props2);
            capabilities.coopmat2_max_workgroup_size =
                cm2_props.cooperativeMatrixWorkgroupScopeMaxWorkgroupSize;
            capabilities.coopmat2_max_dimension =
                cm2_props.cooperativeMatrixFlexibleDimensionsMaxDimension;
        }
    }

    VkPhysicalDeviceFaultFeaturesEXT fault_features{};
    fault_features.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FAULT_FEATURES_EXT;
    if (has_device_fault_ext)
    {
        VkPhysicalDeviceFeatures2 test_feats{};
        test_feats.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        test_feats.pNext = &fault_features;
        vkGetPhysicalDeviceFeatures2(physical_device, &test_feats);
        if (fault_features.deviceFault)
        {
            has_device_fault = true;
            enabled_extensions.push_back("VK_EXT_device_fault");
        }
    }

    VkPhysicalDeviceBufferDeviceAddressFeatures bda_features{};
    bda_features.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES;
    if (has_bda_ext || VK_API_VERSION_MINOR(properties.apiVersion) >= 2 ||
        VK_API_VERSION_MAJOR(properties.apiVersion) > 1)
    {
        VkPhysicalDeviceFeatures2 test_feats{};
        test_feats.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        test_feats.pNext = &bda_features;
        vkGetPhysicalDeviceFeatures2(physical_device, &test_feats);
        if (bda_features.bufferDeviceAddress == VK_TRUE)
        {
            has_buffer_device_address = true;
            if (VK_API_VERSION_MAJOR(properties.apiVersion) == 1 &&
                VK_API_VERSION_MINOR(properties.apiVersion) < 2 && has_bda_ext)
            {
                enabled_extensions.push_back("VK_KHR_buffer_device_address");
            }
        }
    }

    VkPhysicalDeviceShaderFloat16Int8Features enabled_float16{};
    enabled_float16.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES;
    enabled_float16.shaderFloat16 = capabilities.float16_arithmetic ? VK_TRUE : VK_FALSE;
    enabled_float16.shaderInt8 = supported_shader_int8 ? VK_TRUE : VK_FALSE;

    void **chain_tail = &enabled_float16.pNext;
    if (has_cooperative_matrix)
    {
        *chain_tail = &coop_features;
        chain_tail = &coop_features.pNext;
    }
    if (capabilities.cooperative_matrix_maintenance1)
    {
        *chain_tail = &coop_maint1_features;
        chain_tail = &coop_maint1_features.pNext;
    }
    if (capabilities.coopmat2_workgroup_scope)
    {
        *chain_tail = &coopmat2_features;
        chain_tail = &coopmat2_features.pNext;
    }
    if (capabilities.shader_atomic_float)
    {
        *chain_tail = &atomic_float_features;
        chain_tail = &atomic_float_features.pNext;
    }
    if (capabilities.subgroup_size_control)
    {
        *chain_tail = &ssc_features;
        chain_tail = &ssc_features.pNext;
    }
    if (has_device_fault)
    {
        *chain_tail = &fault_features;
        chain_tail = &fault_features.pNext;
    }
    if (has_buffer_device_address)
    {
        *chain_tail = &bda_features;
        chain_tail = &bda_features.pNext;
    }

    VkPhysicalDevice16BitStorageFeatures enabled_16bit{};
    enabled_16bit.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES;
    enabled_16bit.storageBuffer16BitAccess = capabilities.storage_16bit ? VK_TRUE : VK_FALSE;
    enabled_16bit.uniformAndStorageBuffer16BitAccess =
        supported_uniform_storage_16bit ? VK_TRUE : VK_FALSE;
    enabled_16bit.pNext = &enabled_float16;

    float queue_priority = 1.0f;
    VkDeviceQueueCreateInfo queue_create_info{};
    queue_create_info.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    queue_create_info.queueFamilyIndex = compute_queue_family;
    queue_create_info.queueCount = 1;
    queue_create_info.pQueuePriorities = &queue_priority;

    VkPhysicalDeviceFeatures device_features{};
    device_features.shaderFloat64 = VK_FALSE;
    device_features.shaderInt64 = supported_shader_int64 ? VK_TRUE : VK_FALSE;
    device_features.shaderInt16 = supported_shader_int16 ? VK_TRUE : VK_FALSE;

    VkDeviceCreateInfo device_create_info{};
    device_create_info.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    device_create_info.pNext = &enabled_16bit;
    device_create_info.queueCreateInfoCount = 1;
    device_create_info.pQueueCreateInfos = &queue_create_info;
    device_create_info.pEnabledFeatures = &device_features;
    device_create_info.enabledExtensionCount = static_cast<uint32_t>(enabled_extensions.size());
    device_create_info.ppEnabledExtensionNames = enabled_extensions.data();

    VkResult res = vkCreateDevice(physical_device, &device_create_info, nullptr, &device);
    if (res != VK_SUCCESS)
    {
        throw std::runtime_error("Failed to create Vulkan logical device " + std::to_string(id));
    }

    if (has_push_descriptor)
    {
        cmd_push_descriptor_set = reinterpret_cast<PFN_vkCmdPushDescriptorSetKHR>(
            vkGetDeviceProcAddr(device, "vkCmdPushDescriptorSetKHR"));
        if (cmd_push_descriptor_set == nullptr)
        {
            has_push_descriptor = false;
        }
    }
    if (has_device_fault)
    {
        get_device_fault_info = reinterpret_cast<PFN_vkGetDeviceFaultInfoEXT>(
            vkGetDeviceProcAddr(device, "vkGetDeviceFaultInfoEXT"));
    }
    if (has_buffer_device_address)
    {
        get_buffer_device_address = reinterpret_cast<PFN_vkGetBufferDeviceAddress>(
            vkGetDeviceProcAddr(device, "vkGetBufferDeviceAddress"));
        if (get_buffer_device_address == nullptr)
        {
            get_buffer_device_address = reinterpret_cast<PFN_vkGetBufferDeviceAddress>(
                vkGetDeviceProcAddr(device, "vkGetBufferDeviceAddressKHR"));
        }
        if (get_buffer_device_address == nullptr)
        {
            has_buffer_device_address = false;
        }
    }

    // Query cooperative matrix properties
    if (has_cooperative_matrix)
    {
        auto pfnGetProps =
            (PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR)vkGetInstanceProcAddr(
                VulkanManager::instance_ref().get_instance(),
                "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR");
        if (pfnGetProps)
        {
            uint32_t num_props = 0;
            pfnGetProps(physical_device, &num_props, nullptr);
            if (num_props > 0)
            {
                std::vector<VkCooperativeMatrixPropertiesKHR> props(num_props);
                for (auto &pr : props)
                    pr.sType = VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR;
                pfnGetProps(physical_device, &num_props, props.data());
                for (const auto &pr : props)
                {
                    cooperative_matrix_configs.push_back(
                        {pr.MSize, pr.NSize, pr.KSize, static_cast<uint32_t>(pr.AType),
                         static_cast<uint32_t>(pr.BType), static_cast<uint32_t>(pr.CType),
                         static_cast<uint32_t>(pr.ResultType), static_cast<uint32_t>(pr.scope)});
                }
            }
        }

        // Does this device expose the shape the coopmat kernel is written for?
        for (const auto &config : cooperative_matrix_configs)
        {
            if (config.M == 16 && config.N == 16 && config.K == 16 &&
                config.a_type == VK_COMPONENT_TYPE_FLOAT16_KHR &&
                config.b_type == VK_COMPONENT_TYPE_FLOAT16_KHR &&
                config.c_type == VK_COMPONENT_TYPE_FLOAT32_KHR &&
                config.scope == VK_SCOPE_SUBGROUP_KHR)
            {
                capabilities.fp16_coopmat_16x16 = true;
                break;
            }
        }
    }

    vkGetDeviceQueue(device, compute_queue_family, 0, &compute_queue);

    // Create command pool
    VkCommandPoolCreateInfo pool_info{};
    pool_info.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    pool_info.queueFamilyIndex = compute_queue_family;
    pool_info.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    res = vkCreateCommandPool(device, &pool_info, nullptr, &command_pool);
    if (res != VK_SUCCESS)
    {
        throw std::runtime_error("Failed to create Vulkan command pool on device " +
                                 std::to_string(id));
    }

    // Command buffers and fences are allocated once and recycled in a ring;
    // creating them per dispatch was a large part of the per-op overhead.
    slots.resize(kSlotCount);
    std::vector<VkCommandBuffer> ring_cmds(kSlotCount);
    VkCommandBufferAllocateInfo cmd_alloc{};
    cmd_alloc.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cmd_alloc.commandPool = command_pool;
    cmd_alloc.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cmd_alloc.commandBufferCount = kSlotCount;
    res = vkAllocateCommandBuffers(device, &cmd_alloc, ring_cmds.data());
    if (res != VK_SUCCESS)
    {
        throw std::runtime_error("vkAllocateCommandBuffers failed on device " + std::to_string(id));
    }

    VkFenceCreateInfo fence_info{};
    fence_info.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    for (uint32_t i = 0; i < kSlotCount; ++i)
    {
        slots[i].cmd = ring_cmds[i];
        res = vkCreateFence(device, &fence_info, nullptr, &slots[i].fence);
        if (res != VK_SUCCESS)
        {
            throw std::runtime_error("vkCreateFence failed on device " + std::to_string(id));
        }
    }
    res = vkCreateFence(device, &fence_info, nullptr, &transfer_fence);
    if (res != VK_SUCCESS)
    {
        throw std::runtime_error("vkCreateFence (transfer) failed on device " + std::to_string(id));
    }

    // Per-device 64-byte read-only zero dummy buffer (eliminates out->gpu_buf() aliasing)
    {
        VkBufferCreateInfo binfo{};
        binfo.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        binfo.size = 64;
        binfo.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        binfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        if (vkCreateBuffer(device, &binfo, nullptr, &dummy_buffer) != VK_SUCCESS)
        {
            throw std::runtime_error("Failed to create per-device dummy_buffer");
        }
        VkMemoryRequirements mreqs{};
        vkGetBufferMemoryRequirements(device, dummy_buffer, &mreqs);
        VkMemoryAllocateInfo ainfo{};
        ainfo.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        ainfo.allocationSize = mreqs.size;
        ainfo.memoryTypeIndex =
            find_memory_type(mreqs.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                                       VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        if (vkAllocateMemory(device, &ainfo, nullptr, &dummy_memory) != VK_SUCCESS ||
            vkBindBufferMemory(device, dummy_buffer, dummy_memory, 0) != VK_SUCCESS)
        {
            throw std::runtime_error("Failed to allocate/bind per-device dummy_buffer");
        }
        // Per-device 64-byte host-coherent NaN/Inf anomaly sentinel buffer
        if (vkCreateBuffer(device, &binfo, nullptr, &anomaly_buffer) == VK_SUCCESS)
        {
            VkMemoryRequirements areqs{};
            vkGetBufferMemoryRequirements(device, anomaly_buffer, &areqs);
            VkMemoryAllocateInfo aa{};
            aa.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
            aa.allocationSize = areqs.size;
            aa.memoryTypeIndex =
                find_memory_type(areqs.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                                           VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
            if (vkAllocateMemory(device, &aa, nullptr, &anomaly_memory) == VK_SUCCESS &&
                vkBindBufferMemory(device, anomaly_buffer, anomaly_memory, 0) == VK_SUCCESS)
            {
                void *amapped = nullptr;
                if (vkMapMemory(device, anomaly_memory, 0, 64, 0, &amapped) == VK_SUCCESS)
                {
                    std::memset(amapped, 0, 64);
                    anomaly_mapped = static_cast<uint32_t *>(amapped);
                }
            }
        }
        void *mapped = nullptr;
        if (vkMapMemory(device, dummy_memory, 0, 64, 0, &mapped) == VK_SUCCESS && mapped)
        {
            std::memset(mapped, 0, 64);
            vkUnmapMemory(device, dummy_memory);
        }
    }

    // Per-device host-coherent crash breadcrumb ring (256 x uint32_t)
    {
        const VkDeviceSize ring_bytes = BreadcrumbRing::kSlots * sizeof(uint32_t);
        VkBufferCreateInfo binfo{};
        binfo.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        binfo.size = ring_bytes;
        binfo.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
        binfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        if (vkCreateBuffer(device, &binfo, nullptr, &breadcrumbs.buffer) == VK_SUCCESS)
        {
            VkMemoryRequirements mreqs{};
            vkGetBufferMemoryRequirements(device, breadcrumbs.buffer, &mreqs);
            VkMemoryAllocateInfo ainfo{};
            ainfo.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
            ainfo.allocationSize = mreqs.size;
            ainfo.memoryTypeIndex =
                find_memory_type(mreqs.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                                           VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
            if (vkAllocateMemory(device, &ainfo, nullptr, &breadcrumbs.memory) == VK_SUCCESS &&
                vkBindBufferMemory(device, breadcrumbs.buffer, breadcrumbs.memory, 0) ==
                    VK_SUCCESS &&
                vkMapMemory(device, breadcrumbs.memory, 0, ring_bytes, 0,
                            reinterpret_cast<void **>(&breadcrumbs.mapped)) == VK_SUCCESS)
            {
                std::memset(breadcrumbs.mapped, 0, static_cast<size_t>(ring_bytes));
            }
        }
    }
}

VulkanDeviceContext::~VulkanDeviceContext()
{
    if (device != VK_NULL_HANDLE)
    {
        vkDeviceWaitIdle(device);
        memory_pool.reset();
        VulkanPipelineManager::destroy_device_pipelines(*this);
        if (breadcrumbs.mapped != nullptr && breadcrumbs.memory != VK_NULL_HANDLE)
        {
            vkUnmapMemory(device, breadcrumbs.memory);
            breadcrumbs.mapped = nullptr;
        }
        if (breadcrumbs.buffer != VK_NULL_HANDLE)
        {
            vkDestroyBuffer(device, breadcrumbs.buffer, nullptr);
            breadcrumbs.buffer = VK_NULL_HANDLE;
        }
        if (breadcrumbs.memory != VK_NULL_HANDLE)
        {
            vkFreeMemory(device, breadcrumbs.memory, nullptr);
            breadcrumbs.memory = VK_NULL_HANDLE;
        }
        if (anomaly_mapped != nullptr && anomaly_memory != VK_NULL_HANDLE)
        {
            vkUnmapMemory(device, anomaly_memory);
            anomaly_mapped = nullptr;
        }
        if (anomaly_buffer != VK_NULL_HANDLE)
        {
            vkDestroyBuffer(device, anomaly_buffer, nullptr);
            anomaly_buffer = VK_NULL_HANDLE;
        }
        if (anomaly_memory != VK_NULL_HANDLE)
        {
            vkFreeMemory(device, anomaly_memory, nullptr);
            anomaly_memory = VK_NULL_HANDLE;
        }
        if (dummy_buffer != VK_NULL_HANDLE)
        {
            vkDestroyBuffer(device, dummy_buffer, nullptr);
            dummy_buffer = VK_NULL_HANDLE;
        }
        if (dummy_memory != VK_NULL_HANDLE)
        {
            vkFreeMemory(device, dummy_memory, nullptr);
            dummy_memory = VK_NULL_HANDLE;
        }
        for (auto &slot : slots)
        {
            if (slot.fence != VK_NULL_HANDLE)
            {
                vkDestroyFence(device, slot.fence, nullptr);
                slot.fence = VK_NULL_HANDLE;
            }
        }
        if (transfer_fence != VK_NULL_HANDLE)
        {
            vkDestroyFence(device, transfer_fence, nullptr);
            transfer_fence = VK_NULL_HANDLE;
        }
        if (command_pool != VK_NULL_HANDLE)
        {
            vkDestroyCommandPool(device, command_pool, nullptr);
            command_pool = VK_NULL_HANDLE;
        }
        vkDestroyDevice(device, nullptr);
        device = VK_NULL_HANDLE;
    }
}

uint32_t VulkanDeviceContext::find_memory_type(uint32_t type_filter,
                                               VkMemoryPropertyFlags required_flags) const
{
    for (uint32_t i = 0; i < memory_properties.memoryTypeCount; i++)
    {
        if ((type_filter & (1 << i)) &&
            (memory_properties.memoryTypes[i].propertyFlags & required_flags) == required_flags)
        {
            return i;
        }
    }
    throw std::runtime_error("Failed to find suitable Vulkan memory type!");
}

// ---------------------------------------------------------------------------
// Batched execution
//
// Every dispatch is recorded into an open command buffer instead of being
// submitted and waited on immediately. Submission happens when a batch fills,
// when something needs results, or on an explicit synchronize(). Because the
// device has a single compute queue, submissions complete in FIFO order, so
// waiting on the newest fence also proves that all older work has finished.
// ---------------------------------------------------------------------------

namespace
{
// Kept as a named constant so the header and implementation cannot drift.
constexpr size_t kMaxPendingDescSets = VulkanDeviceContext::kMaxPendingDescSets;
} // namespace

void VulkanDeviceContext::add_compute_barrier(VkCommandBuffer cmd)
{
    VkMemoryBarrier mem_barrier{};
    mem_barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    mem_barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
    mem_barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                                VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;

    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT, 0,
                         1, &mem_barrier, 0, nullptr, 0, nullptr);
}

void VulkanDeviceContext::record_copy(VkBuffer src, VkBuffer dst, VkDeviceSize size_bytes,
                                      VkDeviceSize src_offset, VkDeviceSize dst_offset,
                                      IntrusivePtr<VulkanBuffer> src_keep,
                                      IntrusivePtr<VulkanBuffer> dst_keep)
{
    std::lock_guard<std::mutex> lock(submit_mutex);

    if (active_graph != nullptr)
    {
        VkCommandBuffer gcmd = active_graph->cmd;
        VkBufferCopy copy_region{};
        copy_region.srcOffset = src_offset;
        copy_region.dstOffset = dst_offset;
        copy_region.size = size_bytes;
        vkCmdCopyBuffer(gcmd, src, dst, 1, &copy_region);
        add_compute_barrier(gcmd);
        if (src_keep)
            active_graph->pinned_buffers.push_back(std::move(src_keep));
        if (dst_keep)
            active_graph->pinned_buffers.push_back(std::move(dst_keep));
        ++active_graph->dispatches;
        dispatches_recorded.fetch_add(1, std::memory_order_relaxed);
        return;
    }

    open_batch_locked();
    Slot &slot = slots[static_cast<size_t>(open_slot)];
    VkCommandBuffer cmd = slot.cmd;

    VkBufferCopy copy_region{};
    copy_region.srcOffset = src_offset;
    copy_region.dstOffset = dst_offset;
    copy_region.size = size_bytes;
    vkCmdCopyBuffer(cmd, src, dst, 1, &copy_region);

    add_compute_barrier(cmd);

    if (src_keep)
        slot.pending_buffers.push_back(std::move(src_keep));
    if (dst_keep)
        slot.pending_buffers.push_back(std::move(dst_keep));

    ++ops_in_batch;
    dispatches_recorded.fetch_add(1, std::memory_order_relaxed);

    if (ops_in_batch >= effective_max_ops_per_batch())
    {
        flush_locked();
    }
}

VkCommandBuffer VulkanDeviceContext::active_graph_cmd() const
{
    return active_graph ? active_graph->cmd : VK_NULL_HANDLE;
}

void VulkanDeviceContext::finish_graph_dispatch(const DescriptorAllocation &descriptor,
                                                std::span<VulkanBuffer *const> buffers)
{
    if (!active_graph)
        return;
    if (descriptor.set != VK_NULL_HANDLE)
    {
        active_graph->owned_descriptors.push_back(descriptor);
    }
    for (VulkanBuffer *b : buffers)
    {
        if (b != nullptr)
        {
            active_graph->pinned_buffers.emplace_back(b);
        }
    }
    ++active_graph->dispatches;
    dispatches_recorded.fetch_add(1, std::memory_order_relaxed);
}

void VulkanDeviceContext::open_batch_locked()
{
    if (open_slot >= 0)
        return;

    // Reclaim any finished slots first so temporary buffers return to the arena
    // promptly.
    for (auto &s : slots)
    {
        if (s.in_use && vkGetFenceStatus(device, s.fence) == VK_SUCCESS)
        {
            s.in_use = false;
            s.pending_buffers.clear();
        }
    }

    Slot &slot = slots[next_slot];
    if (slot.in_use)
    {
        // Reusing a slot: wait for its previous submission to drain.
        vkWaitForFences(device, 1, &slot.fence, VK_TRUE, UINT64_MAX);
        slot.in_use = false;
        slot.pending_buffers.clear();
    }

    // The fence is unsignalled at this point, so resetting is safe.
    vkResetFences(device, 1, &slot.fence);

    VkResult res = vkResetCommandBuffer(slot.cmd, 0);
    if (res != VK_SUCCESS)
    {
        throw std::runtime_error("vkResetCommandBuffer failed on device " +
                                 std::to_string(device_id));
    }

    VkCommandBufferBeginInfo begin_info{};
    begin_info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    begin_info.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    res = vkBeginCommandBuffer(slot.cmd, &begin_info);
    if (res != VK_SUCCESS)
    {
        throw std::runtime_error("vkBeginCommandBuffer failed on device " +
                                 std::to_string(device_id));
    }

    open_slot = static_cast<int32_t>(next_slot);
    next_slot = (next_slot + 1) % kSlotCount;
    ops_in_batch = 0;
}

void VulkanDeviceContext::finish_dispatch_locked(std::span<VulkanBuffer *const> buffers)
{
    Slot &slot = slots[static_cast<size_t>(open_slot)];
    for (VulkanBuffer *b : buffers)
    {
        if (b != nullptr)
        {
            slot.pending_buffers.emplace_back(b);
        }
    }

    ++ops_in_batch;
    dispatches_recorded.fetch_add(1, std::memory_order_relaxed);

    VkDeviceSize slot_bytes = 0;
    for (const auto &b : slot.pending_buffers)
    {
        if (b)
            slot_bytes += b->size;
    }

    if (ops_in_batch >= effective_max_ops_per_batch() ||
        slot_bytes >= max_in_flight_temp_bytes() / 2ULL)
    {
        flush_locked();
    }
}

void VulkanDeviceContext::flush_locked()
{
    if (open_slot < 0)
        return;

    Slot &slot = slots[static_cast<size_t>(open_slot)];

    VkResult res = vkEndCommandBuffer(slot.cmd);
    if (res != VK_SUCCESS)
    {
        throw std::runtime_error("vkEndCommandBuffer failed on device " +
                                 std::to_string(device_id));
    }

    VkSubmitInfo submit_info{};
    submit_info.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    submit_info.commandBufferCount = 1;
    submit_info.pCommandBuffers = &slot.cmd;

    res = vkQueueSubmit(compute_queue, 1, &submit_info, slot.fence);
    if (res != VK_SUCCESS)
    {
        if (res == VK_ERROR_DEVICE_LOST)
        {
            throw std::runtime_error(format_device_lost_diagnostics(res));
        }
        throw std::runtime_error("vkQueueSubmit failed on device " + std::to_string(device_id) +
                                 " (VkResult=" + std::to_string(static_cast<int>(res)) + ")");
    }

    slot.in_use = true;
    last_submitted_slot = open_slot;
    open_slot = -1;
    ops_in_batch = 0;
    batches_submitted.fetch_add(1, std::memory_order_relaxed);

    // If in-flight slots hold large temporary working sets (> 48 MiB of
    // standalone/arena slices across slots), drain the just-submitted batch so 2
    // GB GPUs neither OOM nor trip the 5s kernel watchdog across back-to-back
    // multi-second submissions.
    VkDeviceSize in_flight_bytes = 0;
    for (const auto &s : slots)
    {
        if (s.in_use)
        {
            for (const auto &b : s.pending_buffers)
            {
                if (b)
                    in_flight_bytes += b->size;
            }
        }
    }
    if (in_flight_bytes > max_in_flight_temp_bytes())
    {
        vkWaitForFences(device, 1, &slot.fence, VK_TRUE, UINT64_MAX);
        for (auto &s : slots)
        {
            s.in_use = false;
            s.pending_buffers.clear();
        }
        last_submitted_slot = -1;
        for (const auto &descriptor : pending_descriptors)
        {
            if (descriptor.set != VK_NULL_HANDLE)
            {
                vkFreeDescriptorSets(device, descriptor.pool, 1, &descriptor.set);
            }
        }
        pending_descriptors.clear();
    }
}

void VulkanDeviceContext::synchronize_locked()
{
    flush_locked();

    if (last_submitted_slot >= 0)
    {
        Slot &slot = slots[static_cast<size_t>(last_submitted_slot)];
        VkResult wres = vkWaitForFences(device, 1, &slot.fence, VK_TRUE, UINT64_MAX);
        if (wres == VK_ERROR_DEVICE_LOST)
        {
            throw std::runtime_error(format_device_lost_diagnostics(wres));
        }
        // FIFO on a single queue: every earlier submission has completed too.
        for (auto &s : slots)
        {
            s.in_use = false;
            s.pending_buffers.clear();
        }
        last_submitted_slot = -1;
    }

    for (const auto &descriptor : pending_descriptors)
    {
        if (descriptor.set != VK_NULL_HANDLE)
        {
            vkFreeDescriptorSets(device, descriptor.pool, 1, &descriptor.set);
        }
    }
    pending_descriptors.clear();

    if (graph_submitted_since_sync)
    {
        vkQueueWaitIdle(compute_queue);
        graph_submitted_since_sync = false;
    }
}

void VulkanDeviceContext::flush()
{
    std::lock_guard<std::mutex> lock(submit_mutex);
    flush_locked();
}

void VulkanDeviceContext::synchronize()
{
    DebugRuntime::instance().notify_sync(device_id, "device_synchronize");
    {
        std::lock_guard<std::mutex> lock(submit_mutex);
        synchronize_locked();
    }
    VulkanPipelineManager::flush_device_pipeline_cache(*this);
}

void VulkanDeviceContext::submit_transfer(const std::function<void(VkCommandBuffer)> &record)
{
    DebugRuntime::instance().notify_sync(device_id, "host_transfer_sync");
    std::lock_guard<std::mutex> lock(submit_mutex);

    // Pending compute writes must be ordered ahead of the copy.
    flush_locked();

    VkCommandBufferAllocateInfo alloc_info{};
    alloc_info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    alloc_info.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    alloc_info.commandPool = command_pool;
    alloc_info.commandBufferCount = 1;

    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkResult res = vkAllocateCommandBuffers(device, &alloc_info, &cmd);
    if (res != VK_SUCCESS)
    {
        throw std::runtime_error("vkAllocateCommandBuffers (transfer) failed on device " +
                                 std::to_string(device_id));
    }

    VkCommandBufferBeginInfo begin_info{};
    begin_info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    begin_info.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(cmd, &begin_info);

    record(cmd);

    VkMemoryBarrier mem_barrier{};
    mem_barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    mem_barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    mem_barrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT | VK_ACCESS_SHADER_READ_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_PIPELINE_STAGE_HOST_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1,
                         &mem_barrier, 0, nullptr, 0, nullptr);

    if (vkEndCommandBuffer(cmd) != VK_SUCCESS)
    {
        vkFreeCommandBuffers(device, command_pool, 1, &cmd);
        throw std::runtime_error("vkEndCommandBuffer (transfer) failed on device " +
                                 std::to_string(device_id));
    }

    VkSubmitInfo submit_info{};
    submit_info.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    submit_info.commandBufferCount = 1;
    submit_info.pCommandBuffers = &cmd;

    vkResetFences(device, 1, &transfer_fence);
    if (vkQueueSubmit(compute_queue, 1, &submit_info, transfer_fence) != VK_SUCCESS)
    {
        vkFreeCommandBuffers(device, command_pool, 1, &cmd);
        throw std::runtime_error("vkQueueSubmit (transfer) failed on device " +
                                 std::to_string(device_id));
    }
    vkWaitForFences(device, 1, &transfer_fence, VK_TRUE, UINT64_MAX);

    // This wait also covers the batch flushed above, so reclamation is safe.
    for (auto &s : slots)
    {
        s.in_use = false;
        s.pending_buffers.clear();
    }
    last_submitted_slot = -1;

    for (const auto &descriptor : pending_descriptors)
    {
        if (descriptor.set != VK_NULL_HANDLE)
        {
            vkFreeDescriptorSets(device, descriptor.pool, 1, &descriptor.set);
        }
    }
    pending_descriptors.clear();

    vkFreeCommandBuffers(device, command_pool, 1, &cmd);
}

VulkanManager::VulkanManager()
{
    VkApplicationInfo app_info{};
    app_info.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app_info.pApplicationName = "VulkaNN Engine";
    app_info.applicationVersion = VK_MAKE_VERSION(1, 0, 0);
    app_info.pEngineName = "VulkaNN";
    app_info.engineVersion = VK_MAKE_VERSION(1, 0, 0);
    app_info.apiVersion = VK_API_VERSION_1_3;

    VkInstanceCreateInfo create_info{};
    create_info.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    create_info.pApplicationInfo = &app_info;

    VkResult res = vkCreateInstance(&create_info, nullptr, &instance);
    if (res != VK_SUCCESS)
    {
        throw std::runtime_error("Failed to initialize Vulkan instance: code " +
                                 std::to_string(res));
    }

    uint32_t device_count = 0;
    vkEnumeratePhysicalDevices(instance, &device_count, nullptr);
    if (device_count == 0)
    {
        throw std::runtime_error("No Vulkan physical devices found on system!");
    }
    physical_devices.resize(device_count);
    vkEnumeratePhysicalDevices(instance, &device_count, physical_devices.data());
    active_devices.resize(device_count, nullptr);
}

VulkanManager::~VulkanManager()
{
    // Order matters: drain the queues, release pooled buffers, then destroy the
    // resources that depend on the logical devices.
    for (auto &dev : active_devices)
    {
        if (dev)
        {
            dev->synchronize();
        }
    }
    VulkanMemoryManager::instance().shutdown();
    VulkanPipelineManager::instance().clear();
    active_devices.clear();
    if (instance != VK_NULL_HANDLE)
    {
        vkDestroyInstance(instance, nullptr);
        instance = VK_NULL_HANDLE;
    }
}

VulkanManager &VulkanManager::instance_ref()
{
    // Deliberately heap-allocated so C++ static exit order cannot race with
    // NVIDIA/Intel driver internal static destructors at process exit.
    // Cleanup is driven deterministically via Python's atexit hook.
    static VulkanManager *manager = new VulkanManager();
    return *manager;
}

uint32_t VulkanManager::get_device_count()
{
    return static_cast<uint32_t>(physical_devices.size());
}

DeviceInfo VulkanManager::get_device_info(uint32_t device_id)
{
    if (device_id >= physical_devices.size())
    {
        throw std::out_of_range("Device ID out of range: " + std::to_string(device_id));
    }
    VkPhysicalDeviceProperties props;
    vkGetPhysicalDeviceProperties(physical_devices[device_id], &props);

    VkPhysicalDeviceMemoryProperties mem_props;
    vkGetPhysicalDeviceMemoryProperties(physical_devices[device_id], &mem_props);

    VkDeviceSize total_vram = 0;
    for (uint32_t i = 0; i < mem_props.memoryHeapCount; ++i)
    {
        if (mem_props.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT)
        {
            total_vram += mem_props.memoryHeaps[i].size;
        }
    }

    std::string vendor = "Unknown";
    if (props.vendorID == 0x1002)
        vendor = "AMD";
    else if (props.vendorID == 0x10DE)
        vendor = "NVIDIA";
    else if (props.vendorID == 0x8086)
        vendor = "Intel";
    else if (props.vendorID == 0x13B5)
        vendor = "ARM";
    else if (props.vendorID == 0x5143)
        vendor = "Qualcomm";

    DeviceInfo info;
    info.id = device_id;
    info.name = props.deviceName;
    info.vendor = vendor;
    info.vendor_id = props.vendorID;
    info.device_id = props.deviceID;
    info.api_major = VK_API_VERSION_MAJOR(props.apiVersion);
    info.api_minor = VK_API_VERSION_MINOR(props.apiVersion);
    info.total_memory = total_vram;
    info.is_discrete = (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU);

    // Populate cooperative matrix capabilities
    auto dev = get_device(device_id);
    info.has_cooperative_matrix = dev->has_cooperative_matrix;
    info.has_buffer_device_address = dev->has_buffer_device_address;
    info.cooperative_matrix_configs = dev->cooperative_matrix_configs;
    info.capabilities = dev->capabilities;

    return info;
}

std::vector<DeviceInfo> VulkanManager::get_all_device_info()
{
    std::vector<DeviceInfo> list;
    for (uint32_t i = 0; i < physical_devices.size(); ++i)
    {
        list.push_back(get_device_info(i));
    }
    return list;
}

std::shared_ptr<VulkanDeviceContext> VulkanManager::get_device(uint32_t device_id)
{
    std::lock_guard<std::mutex> lock(manager_mutex);
    if (device_id >= physical_devices.size())
    {
        throw std::out_of_range("Device ID " + std::to_string(device_id) + " does not exist!");
    }
    if (!active_devices[device_id])
    {
        active_devices[device_id] =
            std::make_shared<VulkanDeviceContext>(device_id, physical_devices[device_id]);
    }
    return active_devices[device_id];
}

void VulkanManager::synchronize_device(uint32_t device_id)
{
    auto dev = get_device(device_id);
    dev->wait_idle();
}

void VulkanManager::synchronize_all()
{
    // Snapshot under the manager lock, then synchronize without holding it:
    // a dispatch takes manager_mutex (to fetch the device) before submit_mutex,
    // so holding manager_mutex while waiting on submit_mutex would invert the
    // order and risk a deadlock.
    std::vector<std::shared_ptr<VulkanDeviceContext>> devices;
    {
        std::lock_guard<std::mutex> lock(manager_mutex);
        devices = active_devices;
    }

    // Submit everywhere first, then wait everywhere. Waiting device-by-device
    // would submit device N only after device N-1 drained, serialising work
    // that could have run concurrently.
    for (auto &dev : devices)
    {
        if (dev)
        {
            dev->flush();
        }
    }
    for (auto &dev : devices)
    {
        if (dev)
        {
            dev->synchronize();
        }
    }
}

std::vector<BreadcrumbEntry> VulkanDeviceContext::recent_breadcrumbs() const
{
    std::lock_guard<std::mutex> lock(submit_mutex);
    std::vector<BreadcrumbEntry> out;
    if (breadcrumbs.mapped == nullptr)
    {
        return out;
    }
    for (uint32_t i = 0; i < BreadcrumbRing::kSlots; ++i)
    {
        const BreadcrumbEntry &meta = breadcrumbs.meta[i];
        if (meta.seq_id == 0)
        {
            continue;
        }
        uint32_t gpu_word = breadcrumbs.mapped[i];
        BreadcrumbEntry item = meta;
        item.completed = (gpu_word == (meta.seq_id | 0x80000000u));
        out.push_back(std::move(item));
    }
    return out;
}

std::string VulkanDeviceContext::format_device_lost_diagnostics(VkResult err) const
{
    std::ostringstream oss;
    oss << "VK_ERROR_DEVICE_LOST on vk:" << device_id << " (" << properties.deviceName
        << ", VkResult=" << static_cast<int>(err) << ")";
    if (breadcrumbs.mapped != nullptr)
    {
        const BreadcrumbEntry *last_incomplete = nullptr;
        for (uint32_t i = 0; i < BreadcrumbRing::kSlots; ++i)
        {
            const BreadcrumbEntry &meta = breadcrumbs.meta[i];
            if (meta.seq_id == 0)
            {
                continue;
            }
            const uint32_t word = breadcrumbs.mapped[i];
            if (word == meta.seq_id)
            {
                if (!last_incomplete || meta.seq_id > last_incomplete->seq_id)
                {
                    last_incomplete = &meta;
                }
            }
        }
        if (last_incomplete)
        {
            oss << " inside kernel '"
                << kernel_name(static_cast<KernelId>(last_incomplete->kernel_id)) << "' grid=("
                << last_incomplete->group_x << "," << last_incomplete->group_y << ","
                << last_incomplete->group_z << ")";
            if (!last_incomplete->call_site.empty())
            {
                oss << " launched at " << last_incomplete->call_site;
            }
        }
    }
    if (has_device_fault && get_device_fault_info != nullptr)
    {
        VkDeviceFaultCountsEXT counts{};
        counts.sType = VK_STRUCTURE_TYPE_DEVICE_FAULT_COUNTS_EXT;
        if (get_device_fault_info(device, &counts, nullptr) == VK_SUCCESS)
        {
            VkDeviceFaultInfoEXT info{};
            info.sType = VK_STRUCTURE_TYPE_DEVICE_FAULT_INFO_EXT;
            std::vector<VkDeviceFaultAddressInfoEXT> addrs(counts.addressInfoCount);
            std::vector<VkDeviceFaultVendorInfoEXT> vendors(counts.vendorInfoCount);
            std::vector<uint8_t> vendor_bin(counts.vendorBinarySize);
            info.pAddressInfos = addrs.data();
            info.pVendorInfos = vendors.data();
            info.pVendorBinaryData = vendor_bin.data();
            if (get_device_fault_info(device, &counts, &info) == VK_SUCCESS)
            {
                oss << " | DeviceFault: " << info.description;
            }
        }
    }
    return oss.str();
}

void DebugRuntime::notify_sync(uint32_t device_id, const char *reason)
{
    sync_events_.fetch_add(1, std::memory_order_relaxed);
    const SyncWarnMode mode = current_sync_warn_mode();
    if (mode == SyncWarnMode::Off)
    {
        return;
    }
    std::function<void(uint32_t, const char *)> cb;
    {
        std::lock_guard<std::mutex> lk(cb_mutex_);
        cb = sync_cb_;
    }
    if (cb)
    {
        cb(device_id, reason);
    }
    else if (mode == SyncWarnMode::Raise)
    {
        throw std::runtime_error(std::string("Blocking GPU->CPU sync detected on vk:") +
                                 std::to_string(device_id) + " (" + reason + ")");
    }
}

} // namespace vulkann

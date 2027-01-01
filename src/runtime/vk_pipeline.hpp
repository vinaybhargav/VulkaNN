#pragma once

#include <array>
#include <cstdint>
#include <initializer_list>
#include <mutex>
#include <span>
#include <string>
#include <string_view>
#include <vector>
#include <vulkan/vulkan.h>

namespace vulkann
{

class VulkanBuffer;
class VulkanDeviceContext;

#define VULKANN_KERNEL_LIST(X)                                                                     \
    X(gemm_t32_k16_r2)                                                                             \
    X(gemm_t64_k16_r4)                                                                             \
    X(gemm_t64_k8_r4)                                                                              \
    X(gemm_t64_k16_r8)                                                                             \
    X(gemm_t128_k8_r8)                                                                             \
    X(gemm_t128_k16_r8)                                                                            \
    X(matmul)                                                                                      \
    X(matmul_tiled64)                                                                              \
    X(matmul_tiled)                                                                                \
    X(matmul_coopmat)                                                                              \
    X(gemm_t64_k16_r4_relu)                                                                        \
    X(gemm_t64_k16_r4_gelu)                                                                        \
    X(gemm_t64_k16_r4_silu)                                                                        \
    X(gemm_vec4_t128x64_k16)                                                                       \
    X(gemm_vec4_t128x128_k16)                                                                      \
    X(adam_step)                                                                                   \
    X(elementwise_unary_vec4)                                                                      \
    X(elementwise_unary_scalar)                                                                    \
    X(elementwise_binary_vec4)                                                                     \
    X(elementwise_binary_broadcast)                                                                \
    X(copy_strided)                                                                                \
    X(reduction)                                                                                   \
    X(reduction_generic)                                                                           \
    X(reduction_strided)                                                                           \
    X(softmax)                                                                                     \
    X(softmax_cross_entropy)                                                                       \
    X(layernorm)                                                                                   \
    X(layernorm_backward_dx)                                                                       \
    X(rmsnorm)                                                                                     \
    X(rmsnorm_backward_dx)                                                                         \
    X(conv2d)                                                                                      \
    X(conv2d_backward_input)                                                                       \
    X(conv2d_backward_weight)                                                                      \
    X(maxpool2d)                                                                                   \
    X(maxpool2d_backward)                                                                          \
    X(avgpool2d)                                                                                   \
    X(avgpool2d_backward)                                                                          \
    X(embedding_forward)                                                                           \
    X(embedding_backward)                                                                          \
    X(philox_rng)                                                                                  \
    X(sgd_step)                                                                                    \
    X(gemm_fp16)                                                                                   \
    X(matmul_coopmat_fp16)                                                                         \
    X(matmul_coopmat2_fp16)                                                                        \
    X(cast_dtype)                                                                                  \
    X(where_kernel)                                                                                \
    X(masked_fill_kernel)                                                                          \
    X(gather_kernel)                                                                               \
    X(scatter_kernel)                                                                              \
    X(scatter_add_kernel)                                                                          \
    X(index_select_kernel)                                                                         \
    X(index_add_kernel)                                                                            \
    X(copy_into_slice)                                                                             \
    X(pad_nd_kernel)                                                                               \
    X(pad_nd_backward_kernel)                                                                      \
    X(tril_triu_kernel)                                                                            \
    X(flip_roll_kernel)                                                                            \
    X(argmax_argmin_kernel)                                                                        \
    X(prod_all_any_kernel)                                                                         \
    X(scan_kernel)                                                                                 \
    X(sort_topk_kernel)                                                                            \
    X(im2col_kernel)                                                                               \
    X(col2im_kernel)                                                                               \
    X(conv2d_grouped_forward)                                                                      \
    X(conv2d_grouped_backward_input)                                                               \
    X(conv2d_grouped_backward_weight)                                                              \
    X(batchnorm_stats)                                                                             \
    X(batchnorm_forward)                                                                           \
    X(batchnorm_backward_reduce)                                                                   \
    X(batchnorm_backward_dx)                                                                       \
    X(groupnorm_forward)                                                                           \
    X(groupnorm_backward_dx)                                                                       \
    X(groupnorm_backward_gamma_beta)                                                               \
    X(snake_forward)                                                                               \
    X(snake_backward_dx)                                                                           \
    X(snake_backward_params)                                                                       \
    X(ssm_scan_forward)                                                                            \
    X(ssm_scan_backward)                                                                           \
    X(flash_attention_forward)                                                                     \
    X(flash_attention_backward_prep)                                                               \
    X(flash_attention_backward_dq)                                                                 \
    X(flash_attention_backward_dkv)                                                                \
    X(rope_kernel)                                                                                 \
    X(glu_forward)                                                                                 \
    X(glu_backward)                                                                                \
    X(gemm_quant_kernel)                                                                           \
    X(quantize_pack_weights)                                                                       \
    X(amp_unscale_check)                                                                           \
    X(autodiff_unary_fwd)                                                                          \
    X(autodiff_unary_bwd)                                                                          \
    X(autodiff_binary_fwd)                                                                         \
    X(autodiff_binary_bwd)                                                                         \
    X(check_numerics)

enum class KernelId : uint16_t
{
#define VULKANN_ENUM_ITEM(name) name,
    VULKANN_KERNEL_LIST(VULKANN_ENUM_ITEM)
#undef VULKANN_ENUM_ITEM
    Count
};

inline constexpr size_t kNumKernels = static_cast<size_t>(KernelId::Count);

inline constexpr std::string_view kernel_name(KernelId id) noexcept
{
    constexpr std::array<std::string_view, kNumKernels> kNames = {{
#define VULKANN_NAME_ITEM(name) #name,
        VULKANN_KERNEL_LIST(VULKANN_NAME_ITEM)
#undef VULKANN_NAME_ITEM
    }};
    const size_t idx = static_cast<size_t>(id);
    return idx < kNames.size() ? kNames[idx] : "unknown";
}

KernelId kernel_id_from_name(std::string_view name);

struct PipelineRecord
{
    VkDevice device = VK_NULL_HANDLE;
    VkShaderModule shader_module = VK_NULL_HANDLE;
    VkDescriptorSetLayout desc_layout = VK_NULL_HANDLE;
    VkPipelineLayout pipeline_layout = VK_NULL_HANDLE;
    VkPipeline compute_pipeline = VK_NULL_HANDLE;
    VkDescriptorPool desc_pool = VK_NULL_HANDLE;
    uint32_t num_buffers = 0;
    bool initialized = false;
};

struct OncePipelineSlot
{
    std::once_flag once;
    PipelineRecord record;
};

class VulkanPipelineManager
{
  private:
    std::string shader_dir;

    VulkanPipelineManager();
    ~VulkanPipelineManager() = default;

    PipelineRecord &get_or_create_pipeline(VulkanDeviceContext &dev, KernelId kid,
                                           uint32_t num_storage_buffers, size_t push_constant_size);

    VkDescriptorSet allocate_descriptor_set(VulkanDeviceContext &dev, PipelineRecord &record,
                                            KernelId kid);

  public:
    static VulkanPipelineManager &instance();

    void clear();
    void set_shader_directory(const std::string &dir);
    std::string get_shader_directory() const;

    static void destroy_device_pipelines(VulkanDeviceContext &dev);
    static void flush_device_pipeline_cache(VulkanDeviceContext &dev);

    void dispatch(uint32_t device_id, KernelId kid, std::span<VulkanBuffer *const> buffers,
                  const void *push_constants, size_t push_constants_size, uint32_t group_count_x,
                  uint32_t group_count_y = 1, uint32_t group_count_z = 1);

    void dispatch_jit(uint32_t device_id, uint64_t spirv_hash, const std::vector<uint32_t> &spirv,
                      std::span<VulkanBuffer *const> buffers, const void *push_constants,
                      size_t push_constants_size, uint32_t group_count_x,
                      uint32_t group_count_y = 1, uint32_t group_count_z = 1);

    void dispatch_check_numerics(uint32_t device_id, VulkanBuffer *data_buf, VkBuffer anomaly_buf,
                                 const void *push_constants, size_t push_constants_size,
                                 uint32_t group_count_x);

    void dispatch(uint32_t device_id, KernelId kid, std::initializer_list<VulkanBuffer *> buffers,
                  const void *push_constants, size_t push_constants_size, uint32_t group_count_x,
                  uint32_t group_count_y = 1, uint32_t group_count_z = 1)
    {
        dispatch(device_id, kid, std::span<VulkanBuffer *const>(buffers.begin(), buffers.size()),
                 push_constants, push_constants_size, group_count_x, group_count_y, group_count_z);
    }

    void dispatch(uint32_t device_id, const std::string &shader_name,
                  std::span<VulkanBuffer *const> buffers, const void *push_constants,
                  size_t push_constants_size, uint32_t group_count_x, uint32_t group_count_y = 1,
                  uint32_t group_count_z = 1)
    {
        dispatch(device_id, kernel_id_from_name(shader_name), buffers, push_constants,
                 push_constants_size, group_count_x, group_count_y, group_count_z);
    }

    void dispatch(uint32_t device_id, const std::string &shader_name,
                  std::initializer_list<VulkanBuffer *> buffers, const void *push_constants,
                  size_t push_constants_size, uint32_t group_count_x, uint32_t group_count_y = 1,
                  uint32_t group_count_z = 1)
    {
        dispatch(device_id, kernel_id_from_name(shader_name),
                 std::span<VulkanBuffer *const>(buffers.begin(), buffers.size()), push_constants,
                 push_constants_size, group_count_x, group_count_y, group_count_z);
    }
};

} // namespace vulkann

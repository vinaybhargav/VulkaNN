#pragma once

#include "core/intrusive_ptr.hpp"
#include "core/small_vec.hpp"
#include "dtype.hpp"
#include "runtime/vk_context.hpp"
#include "runtime/vk_memory.hpp"
#include "runtime/vk_pipeline.hpp"

#include <atomic>
#include <cstdint>
#include <new>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace vulkann
{

struct TensorStorage : public IntrusiveRefCounted<TensorStorage>
{
    std::vector<uint8_t> cpu_bytes;
    IntrusivePtr<VulkanBuffer> gpu_buffer;
    uint64_t id = 0;
    uint32_t version = 0;

    static uint64_t next_id()
    {
        static std::atomic<uint64_t> counter{1};
        return counter.fetch_add(1, std::memory_order_relaxed);
    }
};

class NativeTensor : public IntrusiveRefCounted<NativeTensor>
{
  public:
    ShapeVec shape;
    ShapeVec strides;
    size_t numel = 0;
    int device_id = -1; // -1 = CPU, >= 0 = Vulkan GPU ID
    ScalarType dtype = ScalarType::Float32;
    size_t storage_offset = 0; // in elements
    IntrusivePtr<TensorStorage> storage;

    NativeTensor(const ShapeVec &shape, int dev_id = -1, ScalarType dt = ScalarType::Float32);

    // Zero-copy view constructor sharing an existing TensorStorage.
    NativeTensor(const ShapeVec &view_shape, const ShapeVec &view_strides, size_t offset_elems,
                 IntrusivePtr<TensorStorage> shared_storage, int dev_id, ScalarType dt);

    NativeTensor(const NativeTensor &) = delete;
    NativeTensor &operator=(const NativeTensor &) = delete;

    // Lock-free thread-local slab pool so chained view ops allocate 0 heap blocks.
    static void *operator new(size_t sz);
    static void operator delete(void *ptr, size_t sz) noexcept;
    static uint64_t heap_alloc_count() noexcept;

    IntrusivePtr<NativeTensor> intrusive_from_this() const noexcept
    {
        return IntrusivePtr<NativeTensor>(self_ptr_);
    }

    IntrusivePtr<NativeTensor> shared_from_this() const noexcept
    {
        return IntrusivePtr<NativeTensor>(self_ptr_);
    }

    static IntrusivePtr<NativeTensor> create(const ShapeVec &shape, int dev_id = -1,
                                             ScalarType dt = ScalarType::Float32);

    static IntrusivePtr<NativeTensor> from_float_array(const float *data, const ShapeVec &shape,
                                                       int dev_id = -1);

    static IntrusivePtr<NativeTensor> from_raw_bytes(const void *data, size_t byte_count,
                                                     const ShapeVec &shape, int dev_id,
                                                     ScalarType dt);

    void compute_default_strides();
    bool is_contiguous() const;
    bool is_dense_zero_offset() const
    {
        return is_contiguous() && storage_offset == 0;
    }

    size_t itemsize() const
    {
        return element_size(dtype);
    }
    size_t nbytes() const
    {
        return numel * itemsize();
    }
    uint64_t storage_id() const
    {
        return storage ? storage->id : 0;
    }
    uint32_t version() const
    {
        return storage ? storage->version : 0;
    }
    void bump_version()
    {
        if (storage)
            ++storage->version;
    }
    uintptr_t data_ptr() const;
    std::string dtype_str() const
    {
        return dtype_name(dtype);
    }

    VulkanBuffer *gpu_buf() const noexcept
    {
        return storage ? storage->gpu_buffer.get() : nullptr;
    }
    uint8_t *cpu_raw_ptr()
    {
        return (storage && !storage->cpu_bytes.empty()) ? storage->cpu_bytes.data() : nullptr;
    }
    const uint8_t *cpu_raw_ptr() const
    {
        return (storage && !storage->cpu_bytes.empty()) ? storage->cpu_bytes.data() : nullptr;
    }
    float *cpu_f32()
    {
        return reinterpret_cast<float *>(cpu_raw_ptr());
    }
    const float *cpu_f32() const
    {
        return reinterpret_cast<const float *>(cpu_raw_ptr());
    }

    void copy_from_host(const float *src, size_t count);
    void copy_to_host(float *dst, size_t count);
    void copy_from_raw_bytes(const void *src, size_t byte_count);
    void to_raw_bytes(void *dst, size_t byte_count) const;

    IntrusivePtr<NativeTensor> to_device(int target_device_id);
    IntrusivePtr<NativeTensor> clone() const;
    IntrusivePtr<NativeTensor> contiguous() const;
    IntrusivePtr<NativeTensor> force_contiguous() const;
    IntrusivePtr<NativeTensor> cast(ScalarType target_dtype) const;

    IntrusivePtr<NativeTensor> strided_copy(const ShapeVec &out_shape,
                                            const ShapeVec &src_strides) const;

    // Zero-copy view ops (all return views sharing storage with 0 GPU dispatches and 0 heap allocs)
    IntrusivePtr<NativeTensor> as_strided(const ShapeVec &new_shape, const ShapeVec &new_strides,
                                          int64_t new_offset = -1) const;
    IntrusivePtr<NativeTensor> transpose_view(int64_t dim0, int64_t dim1) const;
    IntrusivePtr<NativeTensor> permute_view(const ShapeVec &dims) const;
    IntrusivePtr<NativeTensor> expand_view(const ShapeVec &new_shape) const;
    IntrusivePtr<NativeTensor> slice_view(int64_t dim, int64_t start, int64_t stop,
                                          int64_t step = 1) const;
    IntrusivePtr<NativeTensor> reshape_view(const ShapeVec &new_shape) const;

    void copy_from_native(const IntrusivePtr<NativeTensor> &src);
    IntrusivePtr<NativeTensor> slice_dim0(int64_t start, int64_t end) const;
    static IntrusivePtr<NativeTensor>
    cat_dim0(const std::vector<IntrusivePtr<NativeTensor>> &tensors, int target_device_id);
    static IntrusivePtr<NativeTensor> cat(const std::vector<IntrusivePtr<NativeTensor>> &tensors,
                                          int64_t dim, int target_device_id);

    // Phase 3.1: Indexing & Conditional
    static IntrusivePtr<NativeTensor> where_op(const IntrusivePtr<NativeTensor> &cond,
                                               const IntrusivePtr<NativeTensor> &a,
                                               const IntrusivePtr<NativeTensor> &b);
    IntrusivePtr<NativeTensor> masked_fill(const IntrusivePtr<NativeTensor> &mask,
                                           float value) const;
    IntrusivePtr<NativeTensor> gather(int64_t dim, const IntrusivePtr<NativeTensor> &index) const;
    IntrusivePtr<NativeTensor> scatter(int64_t dim, const IntrusivePtr<NativeTensor> &index,
                                       const IntrusivePtr<NativeTensor> &src,
                                       float scalar_val = 0.0f, bool use_scalar = false,
                                       bool accumulate = false) const;
    IntrusivePtr<NativeTensor> index_select(int64_t dim,
                                            const IntrusivePtr<NativeTensor> &index) const;
    void index_add_(int64_t dim, const IntrusivePtr<NativeTensor> &index,
                    const IntrusivePtr<NativeTensor> &src, float alpha = 1.0f);

    // Phase 3.2: Manipulation (Pad, Tril/Triu, Flip, Roll)
    IntrusivePtr<NativeTensor> pad_nd(const ShapeVec &pad_before, const ShapeVec &pad_after,
                                      uint32_t mode = 0, float pad_value = 0.0f) const;
    IntrusivePtr<NativeTensor> pad_nd_backward(const ShapeVec &in_shape, const ShapeVec &pad_before,
                                               uint32_t mode = 0) const;
    IntrusivePtr<NativeTensor> tril_triu(bool is_upper, int64_t diagonal = 0) const;
    IntrusivePtr<NativeTensor> flip(const ShapeVec &dims) const;
    IntrusivePtr<NativeTensor> roll(const ShapeVec &shifts, const ShapeVec &dims) const;

    // Phase 3.3: Extended Reductions, Prefix Scans, Sort / Top-K
    IntrusivePtr<NativeTensor> argmax_argmin(int64_t dim = -999999, bool keepdim = false,
                                             bool is_min = false) const;
    IntrusivePtr<NativeTensor> reduce_prod_all_any(int64_t dim = -999999, bool keepdim = false,
                                                   uint32_t mode = 0) const;
    IntrusivePtr<NativeTensor> scan_op(int64_t dim, uint32_t mode) const;
    std::pair<IntrusivePtr<NativeTensor>, IntrusivePtr<NativeTensor>>
    sort_topk(int64_t dim, int64_t k = -1, bool descending = true) const;

    void fill_(float val);
    void zero_();
    void adam_step_(const IntrusivePtr<NativeTensor> &grad,
                    const IntrusivePtr<NativeTensor> &exp_avg,
                    const IntrusivePtr<NativeTensor> &exp_avg_sq, float lr, float beta1,
                    float beta2, float eps, float weight_decay, bool decoupled, int64_t step);
    void sgd_step_(const IntrusivePtr<NativeTensor> &grad,
                   const IntrusivePtr<NativeTensor> &momentum_buf, float lr, float momentum,
                   float dampening, float weight_decay, bool nesterov, bool first_step);
    void random_philox_(uint32_t mode, float p1, float p2, uint64_t seed, uint32_t offset,
                        const IntrusivePtr<NativeTensor> &src = nullptr);

    IntrusivePtr<NativeTensor> binary_op(uint32_t op_type, IntrusivePtr<NativeTensor> other);
    IntrusivePtr<NativeTensor> binary_op_scalar(uint32_t op_type, float scalar_val,
                                                bool reverse = false);
    IntrusivePtr<NativeTensor> unary_op(uint32_t op_type, float p1 = 0.0f, float p2 = 0.0f);
    IntrusivePtr<NativeTensor> matmul(IntrusivePtr<NativeTensor> other, bool trans_a = false,
                                      bool trans_b = false,
                                      IntrusivePtr<NativeTensor> bias = nullptr,
                                      uint32_t epilogue = 0);

    IntrusivePtr<NativeTensor> reduce_sum(int64_t dim = -1, bool keepdim = false);
    IntrusivePtr<NativeTensor> reduce_mean(int64_t dim = -1, bool keepdim = false);
    IntrusivePtr<NativeTensor> reduce_max(int64_t dim = -1, bool keepdim = false);

    IntrusivePtr<NativeTensor> softmax(int64_t dim = -1, bool is_log = false);
    IntrusivePtr<NativeTensor>
    cross_entropy_per_row(const IntrusivePtr<NativeTensor> &targets) const;
    IntrusivePtr<NativeTensor>
    cross_entropy_grad(const IntrusivePtr<NativeTensor> &targets,
                       const IntrusivePtr<NativeTensor> &grad_out = nullptr,
                       float scale = 1.0f) const;

    IntrusivePtr<NativeTensor> conv2d(IntrusivePtr<NativeTensor> weight,
                                      IntrusivePtr<NativeTensor> bias = nullptr,
                                      uint32_t stride_h = 1, uint32_t stride_w = 1,
                                      uint32_t pad_h = 0, uint32_t pad_w = 0, uint32_t groups = 1,
                                      bool use_im2col = true);
    IntrusivePtr<NativeTensor> conv2d_backward_input(IntrusivePtr<NativeTensor> weight,
                                                     const ShapeVec &in_shape,
                                                     uint32_t stride_h = 1, uint32_t stride_w = 1,
                                                     uint32_t pad_h = 0, uint32_t pad_w = 0,
                                                     uint32_t groups = 1, bool use_im2col = true);
    IntrusivePtr<NativeTensor> conv2d_backward_weight(IntrusivePtr<NativeTensor> input,
                                                      const ShapeVec &weight_shape,
                                                      uint32_t stride_h = 1, uint32_t stride_w = 1,
                                                      uint32_t pad_h = 0, uint32_t pad_w = 0,
                                                      uint32_t groups = 1, bool use_im2col = true);

    std::tuple<IntrusivePtr<NativeTensor>, IntrusivePtr<NativeTensor>, IntrusivePtr<NativeTensor>>
    batchnorm(IntrusivePtr<NativeTensor> running_mean, IntrusivePtr<NativeTensor> running_var,
              IntrusivePtr<NativeTensor> gamma = nullptr, IntrusivePtr<NativeTensor> beta = nullptr,
              bool training = true, float momentum = 0.1f, float eps = 1e-5f);
    std::tuple<IntrusivePtr<NativeTensor>, IntrusivePtr<NativeTensor>, IntrusivePtr<NativeTensor>>
    batchnorm_backward(IntrusivePtr<NativeTensor> grad_out, IntrusivePtr<NativeTensor> save_mean,
                       IntrusivePtr<NativeTensor> save_invstd,
                       IntrusivePtr<NativeTensor> gamma = nullptr, float eps = 1e-5f,
                       bool need_dx = true, bool need_dgamma = true, bool need_dbeta = true);

    std::pair<IntrusivePtr<NativeTensor>, IntrusivePtr<NativeTensor>>
    groupnorm(uint32_t num_groups, IntrusivePtr<NativeTensor> gamma = nullptr,
              IntrusivePtr<NativeTensor> beta = nullptr, float eps = 1e-5f);
    std::tuple<IntrusivePtr<NativeTensor>, IntrusivePtr<NativeTensor>, IntrusivePtr<NativeTensor>>
    groupnorm_backward(IntrusivePtr<NativeTensor> grad_out, IntrusivePtr<NativeTensor> mean_invstd,
                       uint32_t num_groups, IntrusivePtr<NativeTensor> gamma = nullptr,
                       bool need_dx = true, bool need_dgamma = true, bool need_dbeta = true);

    IntrusivePtr<NativeTensor>
    snake(IntrusivePtr<NativeTensor> alpha = nullptr, IntrusivePtr<NativeTensor> beta = nullptr,
          int64_t channel_dim = 1, bool log_scale = false, float scalar_a = 1.0f, float eps = 1e-9f,
          uint32_t mode = 0, IntrusivePtr<NativeTensor> gamma = nullptr, float scalar_gamma = 0.0f);
    std::tuple<IntrusivePtr<NativeTensor>, IntrusivePtr<NativeTensor>, IntrusivePtr<NativeTensor>,
               IntrusivePtr<NativeTensor>>
    snake_backward(IntrusivePtr<NativeTensor> grad_out, IntrusivePtr<NativeTensor> alpha = nullptr,
                   IntrusivePtr<NativeTensor> beta = nullptr, int64_t channel_dim = 1,
                   bool log_scale = false, float scalar_a = 1.0f, float eps = 1e-9f,
                   bool need_dx = true, bool need_dalpha = false, bool need_dbeta = false,
                   uint32_t mode = 0, IntrusivePtr<NativeTensor> gamma = nullptr,
                   float scalar_gamma = 0.0f, bool need_dgamma = false);

    IntrusivePtr<NativeTensor> selective_scan(IntrusivePtr<NativeTensor> delta,
                                              IntrusivePtr<NativeTensor> A,
                                              IntrusivePtr<NativeTensor> B_mat,
                                              IntrusivePtr<NativeTensor> C_mat,
                                              IntrusivePtr<NativeTensor> D_vec = nullptr);
    std::tuple<IntrusivePtr<NativeTensor>, IntrusivePtr<NativeTensor>, IntrusivePtr<NativeTensor>,
               IntrusivePtr<NativeTensor>, IntrusivePtr<NativeTensor>, IntrusivePtr<NativeTensor>>
    selective_scan_backward(IntrusivePtr<NativeTensor> grad_out, IntrusivePtr<NativeTensor> delta,
                            IntrusivePtr<NativeTensor> A, IntrusivePtr<NativeTensor> B_mat,
                            IntrusivePtr<NativeTensor> C_mat,
                            IntrusivePtr<NativeTensor> D_vec = nullptr);

    // Phase 4: FlashAttention-2, RoPE, SwiGLU/GeGLU, QuantizedLinear, AMP Check
    std::pair<IntrusivePtr<NativeTensor>, IntrusivePtr<NativeTensor>>
    flash_attention(IntrusivePtr<NativeTensor> K, IntrusivePtr<NativeTensor> V,
                    bool is_causal = false, float scale = -1.0f);
    std::tuple<IntrusivePtr<NativeTensor>, IntrusivePtr<NativeTensor>, IntrusivePtr<NativeTensor>>
    flash_attention_backward(IntrusivePtr<NativeTensor> grad_out, IntrusivePtr<NativeTensor> K,
                             IntrusivePtr<NativeTensor> V, IntrusivePtr<NativeTensor> O,
                             IntrusivePtr<NativeTensor> L, bool is_causal = false,
                             float scale = -1.0f);

    IntrusivePtr<NativeTensor> rope(IntrusivePtr<NativeTensor> cos_t,
                                    IntrusivePtr<NativeTensor> sin_t, uint32_t seq_dim = 2,
                                    bool is_backward = false);

    IntrusivePtr<NativeTensor> glu(IntrusivePtr<NativeTensor> b, uint32_t mode = 0);
    std::pair<IntrusivePtr<NativeTensor>, IntrusivePtr<NativeTensor>>
    glu_backward(IntrusivePtr<NativeTensor> grad_out, IntrusivePtr<NativeTensor> b,
                 uint32_t mode = 0);

    IntrusivePtr<NativeTensor> gemm_quant(IntrusivePtr<NativeTensor> qweight,
                                          IntrusivePtr<NativeTensor> scales,
                                          IntrusivePtr<NativeTensor> bias = nullptr,
                                          uint32_t group_size = 64, uint32_t bits = 4);
    std::pair<IntrusivePtr<NativeTensor>, IntrusivePtr<NativeTensor>>
    quantize_weights(uint32_t group_size = 64, uint32_t bits = 4);

    static bool amp_unscale_and_check(const std::vector<IntrusivePtr<NativeTensor>> &grads,
                                      float inv_scale);

    IntrusivePtr<NativeTensor> autodiff_unary_fwd(uint32_t op_type, float param = 0.0f);
    IntrusivePtr<NativeTensor>
    autodiff_unary_bwd(uint32_t op_type, IntrusivePtr<NativeTensor> grad_out, float param = 0.0f);
    IntrusivePtr<NativeTensor>
    autodiff_binary_fwd(uint32_t op_type, IntrusivePtr<NativeTensor> other, float param = 1.0f);
    std::pair<IntrusivePtr<NativeTensor>, IntrusivePtr<NativeTensor>>
    autodiff_binary_bwd(uint32_t op_type, IntrusivePtr<NativeTensor> other,
                        IntrusivePtr<NativeTensor> grad_out, float param = 1.0f);

    IntrusivePtr<NativeTensor> layernorm(IntrusivePtr<NativeTensor> gamma = nullptr,
                                         IntrusivePtr<NativeTensor> beta = nullptr,
                                         float eps = 1e-5f, uint32_t norm_dims = 1);
    std::tuple<IntrusivePtr<NativeTensor>, IntrusivePtr<NativeTensor>, IntrusivePtr<NativeTensor>>
    layernorm_backward(IntrusivePtr<NativeTensor> grad_out, IntrusivePtr<NativeTensor> gamma,
                       float eps, uint32_t norm_dims, bool need_dx = true, bool need_dgamma = true,
                       bool need_dbeta = true);

    IntrusivePtr<NativeTensor> rmsnorm(IntrusivePtr<NativeTensor> gamma = nullptr,
                                       float eps = 1e-6f, uint32_t norm_dims = 1);
    std::pair<IntrusivePtr<NativeTensor>, IntrusivePtr<NativeTensor>>
    rmsnorm_backward(IntrusivePtr<NativeTensor> grad_out, IntrusivePtr<NativeTensor> gamma,
                     float eps, uint32_t norm_dims, bool need_dx = true, bool need_dgamma = true);

    std::pair<IntrusivePtr<NativeTensor>, IntrusivePtr<NativeTensor>>
    maxpool2d(uint32_t kH, uint32_t kW, uint32_t stride_h, uint32_t stride_w, uint32_t pad_h,
              uint32_t pad_w);
    IntrusivePtr<NativeTensor> maxpool2d_backward(IntrusivePtr<NativeTensor> indices,
                                                  const ShapeVec &in_shape, uint32_t kH,
                                                  uint32_t kW, uint32_t stride_h, uint32_t stride_w,
                                                  uint32_t pad_h, uint32_t pad_w);

    IntrusivePtr<NativeTensor> avgpool2d(uint32_t kH, uint32_t kW, uint32_t stride_h,
                                         uint32_t stride_w, uint32_t pad_h, uint32_t pad_w,
                                         bool count_include_pad = true, bool is_adaptive = false,
                                         uint32_t adaptive_out_h = 1, uint32_t adaptive_out_w = 1);
    IntrusivePtr<NativeTensor> avgpool2d_backward(const ShapeVec &in_shape, uint32_t kH,
                                                  uint32_t kW, uint32_t stride_h, uint32_t stride_w,
                                                  uint32_t pad_h, uint32_t pad_w,
                                                  bool count_include_pad = true,
                                                  bool is_adaptive = false);

    IntrusivePtr<NativeTensor> embedding(IntrusivePtr<NativeTensor> weight,
                                         int64_t padding_idx = -1);
    IntrusivePtr<NativeTensor> embedding_backward(IntrusivePtr<NativeTensor> indices,
                                                  int64_t num_embeddings, int64_t padding_idx = -1);

  private:
    struct MetadataOnly
    {
    };
    NativeTensor(const ShapeVec &s, int dev_id, MetadataOnly);

    IntrusivePtr<NativeTensor> broadcast_binary_op(uint32_t op_type,
                                                   IntrusivePtr<NativeTensor> other);

    NativeTensor *self_ptr_ = nullptr;
};

} // namespace vulkann

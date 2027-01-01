#pragma once

#include "core/intrusive_ptr.hpp"
#include "core/small_vec.hpp"
#include "tensor.hpp"
#include <cstdint>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace vulkann
{
namespace autograd
{

class CppNode;

struct SavedTensor
{
    IntrusivePtr<NativeTensor> tensor;
    uint64_t saved_version = 0;
    bool was_saved = false;

    SavedTensor() = default;
    explicit SavedTensor(const IntrusivePtr<NativeTensor> &t)
        : tensor(t), saved_version(t ? t->version() : 0), was_saved(t != nullptr)
    {
    }

    IntrusivePtr<NativeTensor> unpack() const
    {
        if (was_saved && tensor && tensor->version() != saved_version)
        {
            throw std::runtime_error("one of the variables needed for gradient computation "
                                     "has been modified by an inplace operation");
        }
        return tensor;
    }
};

struct InputEdge
{
    std::shared_ptr<CppNode> fn;
    uint64_t leaf_id = 0; // non-zero when this input is a differentiable leaf
    uint32_t output_nr = 0;
    ShapeVec shape;
    int device_id = -1;
    ScalarType dtype = ScalarType::Float32;
    bool requires_grad = false;
    bool is_leaf = false;
};

class CppNode
{
  public:
    std::string name;
    int device_id = -1;
    uint32_t op_site_id = 0;
    std::vector<InputEdge> inputs;
    uint32_t num_outputs = 1;
    std::function<void()> post_hook;

    explicit CppNode(std::string n, int dev_id = -1, uint32_t site_id = 0)
        : name(std::move(n)), device_id(dev_id), op_site_id(site_id)
    {
    }
    virtual ~CppNode() = default;

    virtual std::vector<IntrusivePtr<NativeTensor>>
    apply(std::vector<IntrusivePtr<NativeTensor>> &&grad_outputs) = 0;
};

inline IntrusivePtr<NativeTensor> reduce_broadcast_gradient(const IntrusivePtr<NativeTensor> &grad,
                                                            const ShapeVec &target_shape)
{
    if (!grad || grad->shape == target_shape)
    {
        return grad;
    }
    IntrusivePtr<NativeTensor> g = grad;
    const size_t grad_ndim = g->shape.size();
    const size_t target_ndim = target_shape.size();
    const size_t ndim_diff = (grad_ndim > target_ndim) ? (grad_ndim - target_ndim) : 0;

    for (size_t i = 0; i < ndim_diff; ++i)
    {
        g = g->reduce_sum(0, false);
    }
    for (size_t i = 0; i < target_ndim; ++i)
    {
        if (target_shape[i] == 1 && g->shape[i] > 1)
        {
            g = g->reduce_sum(static_cast<int>(i), true);
        }
    }
    if (g->shape != target_shape)
    {
        if (g->is_contiguous())
        {
            g = g->reshape_view(target_shape);
        }
        else
        {
            g = g->contiguous()->reshape_view(target_shape);
        }
    }
    return g;
}

} // namespace autograd
} // namespace vulkann

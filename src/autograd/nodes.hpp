#pragma once

#include "node.hpp"
#include <cmath>

namespace vulkann
{
namespace autograd
{

class AddBackwardNode final : public CppNode
{
  public:
    explicit AddBackwardNode(int dev_id, uint32_t site_id = 0)
        : CppNode("AddBackward", dev_id, site_id)
    {
    }
    std::vector<IntrusivePtr<NativeTensor>>
    apply(std::vector<IntrusivePtr<NativeTensor>> &&grads) override
    {
        return {grads[0], grads[0]};
    }
};

class SubBackwardNode final : public CppNode
{
  public:
    explicit SubBackwardNode(int dev_id, uint32_t site_id = 0)
        : CppNode("SubBackward", dev_id, site_id)
    {
    }
    std::vector<IntrusivePtr<NativeTensor>>
    apply(std::vector<IntrusivePtr<NativeTensor>> &&grads) override
    {
        auto g = grads[0];
        return {g, g->unary_op(0)};
    }
};

class NegBackwardNode final : public CppNode
{
  public:
    explicit NegBackwardNode(int dev_id, uint32_t site_id = 0)
        : CppNode("NegBackward", dev_id, site_id)
    {
    }
    std::vector<IntrusivePtr<NativeTensor>>
    apply(std::vector<IntrusivePtr<NativeTensor>> &&grads) override
    {
        return {grads[0]->unary_op(0)};
    }
};

class MulBackwardNode final : public CppNode
{
  public:
    SavedTensor a;
    SavedTensor b;
    MulBackwardNode(const IntrusivePtr<NativeTensor> &ta, const IntrusivePtr<NativeTensor> &tb,
                    int dev_id, uint32_t site_id = 0)
        : CppNode("MulBackward", dev_id, site_id), a(ta), b(tb)
    {
    }
    std::vector<IntrusivePtr<NativeTensor>>
    apply(std::vector<IntrusivePtr<NativeTensor>> &&grads) override
    {
        auto g = grads[0];
        auto ta = a.unpack();
        auto tb = b.unpack();
        IntrusivePtr<NativeTensor> ga = inputs[0].requires_grad ? g->binary_op(2, tb) : nullptr;
        IntrusivePtr<NativeTensor> gb =
            (inputs.size() > 1 && inputs[1].requires_grad) ? g->binary_op(2, ta) : nullptr;
        return {ga, gb};
    }
};

class DivBackwardNode final : public CppNode
{
  public:
    SavedTensor a;
    SavedTensor b;
    DivBackwardNode(const IntrusivePtr<NativeTensor> &ta, const IntrusivePtr<NativeTensor> &tb,
                    int dev_id, uint32_t site_id = 0)
        : CppNode("DivBackward", dev_id, site_id), a(ta), b(tb)
    {
    }
    std::vector<IntrusivePtr<NativeTensor>>
    apply(std::vector<IntrusivePtr<NativeTensor>> &&grads) override
    {
        auto g = grads[0];
        auto ta = a.unpack();
        auto tb = b.unpack();
        IntrusivePtr<NativeTensor> ga = inputs[0].requires_grad ? g->binary_op(3, tb) : nullptr;
        IntrusivePtr<NativeTensor> gb = nullptr;
        if (inputs.size() > 1 && inputs[1].requires_grad)
        {
            auto num = g->unary_op(0)->binary_op(2, ta);
            auto den = tb->binary_op(2, tb);
            gb = num->binary_op(3, den);
        }
        return {ga, gb};
    }
};

class ScalarScaleBackwardNode final : public CppNode
{
  public:
    float scale;
    ScalarScaleBackwardNode(std::string n, float s, int dev_id, uint32_t site_id = 0)
        : CppNode(std::move(n), dev_id, site_id), scale(s)
    {
    }
    std::vector<IntrusivePtr<NativeTensor>>
    apply(std::vector<IntrusivePtr<NativeTensor>> &&grads) override
    {
        return {grads[0]->binary_op_scalar(2, scale, false)};
    }
};

class ActivationBackwardNode final : public CppNode
{
  public:
    // mode: 1=Exp(g*out), 2=Log(g/in), 3=Sqrt(g/(2*out)), 8=Tanh(g*(1-out^2)),
    //       9=Sigmoid(g*out*(1-out)), 10=Relu(g.bin(10,in)), 11=Gelu(g.bin(11,in)),
    //       12=Silu(g.bin(12,in))
    int op_code;
    SavedTensor saved;
    ActivationBackwardNode(std::string n, int code, const IntrusivePtr<NativeTensor> &t, int dev_id,
                           uint32_t site_id = 0)
        : CppNode(std::move(n), dev_id, site_id), op_code(code), saved(t)
    {
    }
    std::vector<IntrusivePtr<NativeTensor>>
    apply(std::vector<IntrusivePtr<NativeTensor>> &&grads) override
    {
        auto g = grads[0];
        auto t = saved.unpack();
        switch (op_code)
        {
        case 1:
            return {g->binary_op(2, t)};
        case 2:
            return {g->binary_op(3, t)};
        case 3:
            return {g->binary_op(3, t->binary_op_scalar(2, 2.0f, false))};
        case 8:
        {
            auto out2 = t->binary_op(2, t);
            auto one_minus = out2->binary_op_scalar(1, 1.0f, true);
            return {g->binary_op(2, one_minus)};
        }
        case 9:
        {
            auto one_minus = t->binary_op_scalar(1, 1.0f, true);
            return {g->binary_op(2, t)->binary_op(2, one_minus)};
        }
        case 10:
        case 11:
        case 12:
            return {g->binary_op(op_code, t)};
        default:
            throw std::runtime_error("Unsupported ActivationBackwardNode op_code");
        }
    }
};

class MatmulBackwardNode final : public CppNode
{
  public:
    SavedTensor a;
    SavedTensor b;
    MatmulBackwardNode(const IntrusivePtr<NativeTensor> &ta, const IntrusivePtr<NativeTensor> &tb,
                       int dev_id, uint32_t site_id = 0)
        : CppNode("MatmulBackward", dev_id, site_id), a(ta), b(tb)
    {
    }
    std::vector<IntrusivePtr<NativeTensor>>
    apply(std::vector<IntrusivePtr<NativeTensor>> &&grads) override
    {
        auto g = grads[0];
        auto ta = a.unpack();
        auto tb = b.unpack();
        IntrusivePtr<NativeTensor> ga = nullptr;
        IntrusivePtr<NativeTensor> gb = nullptr;
        if (inputs[0].requires_grad)
        {
            if (ta->shape.size() == 2 && tb->shape.size() == 2)
            {
                ga = g->matmul(tb, false, true, nullptr, 0);
            }
            else
            {
                const int ndim = static_cast<int>(tb->shape.size());
                ga = g->matmul(tb->transpose_view(ndim - 2, ndim - 1), false, false, nullptr, 0);
            }
        }
        if (inputs.size() > 1 && inputs[1].requires_grad)
        {
            if (ta->shape.size() == 2 && tb->shape.size() == 2)
            {
                gb = ta->matmul(g, true, false, nullptr, 0);
            }
            else
            {
                const int ndim = static_cast<int>(ta->shape.size());
                gb = ta->transpose_view(ndim - 2, ndim - 1)->matmul(g, false, false, nullptr, 0);
            }
        }
        return {ga, gb};
    }
};

class ReshapeBackwardNode final : public CppNode
{
  public:
    ShapeVec src_shape;
    ReshapeBackwardNode(ShapeVec s, int dev_id, uint32_t site_id = 0)
        : CppNode("ReshapeBackward", dev_id, site_id), src_shape(std::move(s))
    {
    }
    std::vector<IntrusivePtr<NativeTensor>>
    apply(std::vector<IntrusivePtr<NativeTensor>> &&grads) override
    {
        auto g = grads[0];
        if (!g->is_contiguous())
        {
            g = g->contiguous();
        }
        return {g->reshape_view(src_shape)};
    }
};

class TransposeBackwardNode final : public CppNode
{
  public:
    int dim0;
    int dim1;
    TransposeBackwardNode(int d0, int d1, int dev_id, uint32_t site_id = 0)
        : CppNode("TransposeBackward", dev_id, site_id), dim0(d0), dim1(d1)
    {
    }
    std::vector<IntrusivePtr<NativeTensor>>
    apply(std::vector<IntrusivePtr<NativeTensor>> &&grads) override
    {
        return {grads[0]->transpose_view(dim0, dim1)};
    }
};

class ToDeviceBackwardNode final : public CppNode
{
  public:
    int src_device_id;
    ToDeviceBackwardNode(int src_dev, int dst_dev, uint32_t site_id = 0)
        : CppNode("ToDeviceBackward", dst_dev, site_id), src_device_id(src_dev)
    {
    }
    std::vector<IntrusivePtr<NativeTensor>>
    apply(std::vector<IntrusivePtr<NativeTensor>> &&grads) override
    {
        return {grads[0]->to_device(src_device_id)};
    }
};

class ReduceSumBackwardNode final : public CppNode
{
  public:
    ShapeVec src_shape;
    int dim;
    bool keepdim;
    bool is_mean;
    float mean_scale;
    ReduceSumBackwardNode(ShapeVec s, int d, bool kd, bool mean_mode, float scale, int dev_id,
                          uint32_t site_id = 0)
        : CppNode(mean_mode ? "MeanBackward" : "SumBackward", dev_id, site_id),
          src_shape(std::move(s)), dim(d), keepdim(kd), is_mean(mean_mode), mean_scale(scale)
    {
    }
    std::vector<IntrusivePtr<NativeTensor>>
    apply(std::vector<IntrusivePtr<NativeTensor>> &&grads) override
    {
        auto g = grads[0];
        if (is_mean)
        {
            g = g->binary_op_scalar(2, mean_scale, false);
        }
        if (dim != -999999 && !keepdim)
        {
            const int ndim = static_cast<int>(src_shape.size());
            const int norm_dim = (dim < 0) ? (dim + ndim) : dim;
            ShapeVec unsqueezed;
            for (int i = 0; i < static_cast<int>(g->shape.size()); ++i)
            {
                if (i == norm_dim)
                {
                    unsqueezed.push_back(1);
                }
                unsqueezed.push_back(g->shape[static_cast<size_t>(i)]);
            }
            if (norm_dim == static_cast<int>(g->shape.size()))
            {
                unsqueezed.push_back(1);
            }
            g = (g->is_contiguous() ? g : g->contiguous())->reshape_view(unsqueezed);
        }
        return {g->expand_view(src_shape)->contiguous()};
    }
};

} // namespace autograd
} // namespace vulkann

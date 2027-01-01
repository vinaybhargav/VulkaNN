#pragma once

#include "tensor/tensor_internal.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace vulkann
{

inline constexpr size_t kOmpThreshold = 16384;

inline void coalesce_dims(ShapeVec &shape, ShapeVec &sa)
{
    if (shape.empty())
    {
        return;
    }
    ShapeVec ns;
    ShapeVec nsa;
    for (size_t i = 0; i < shape.size(); ++i)
    {
        if (shape[i] == 1)
        {
            continue;
        }
        if (!ns.empty() && nsa.back() == sa[i] * shape[i])
        {
            ns.back() *= shape[i];
            nsa.back() = sa[i];
        }
        else
        {
            ns.push_back(shape[i]);
            nsa.push_back(sa[i]);
        }
    }
    if (ns.empty())
    {
        ns.push_back(1);
        nsa.push_back(0);
    }
    shape = std::move(ns);
    sa = std::move(nsa);
}

inline void coalesce_dims_2(ShapeVec &shape, ShapeVec &sa, ShapeVec &sb)
{
    if (shape.empty())
    {
        return;
    }
    ShapeVec ns;
    ShapeVec nsa;
    ShapeVec nsb;
    for (size_t i = 0; i < shape.size(); ++i)
    {
        if (shape[i] == 1)
        {
            continue;
        }
        if (!ns.empty() && nsa.back() == sa[i] * shape[i] && nsb.back() == sb[i] * shape[i])
        {
            ns.back() *= shape[i];
            nsa.back() = sa[i];
            nsb.back() = sb[i];
        }
        else
        {
            ns.push_back(shape[i]);
            nsa.push_back(sa[i]);
            nsb.push_back(sb[i]);
        }
    }
    if (ns.empty())
    {
        ns.push_back(1);
        nsa.push_back(0);
        nsb.push_back(0);
    }
    shape = std::move(ns);
    sa = std::move(nsa);
    sb = std::move(nsb);
}

template <typename Fn>
inline void for_each_unary_f32(float *__restrict out, size_t total_numel, const ShapeVec &raw_shape,
                               const float *__restrict a, size_t a_off, const ShapeVec &raw_sa,
                               Fn &&fn)
{
    if (total_numel == 0)
    {
        return;
    }
    ShapeVec shape = raw_shape;
    ShapeVec sa = raw_sa;
    coalesce_dims(shape, sa);
    const float *__restrict a_base = a + a_off;

    if (shape.size() == 1)
    {
        const size_t n = static_cast<size_t>(shape[0]);
        const int64_t st = sa[0];
        if (st == 1)
        {
#ifdef _OPENMP
#pragma omp parallel for simd if (n >= kOmpThreshold) schedule(static)
#endif
            for (size_t i = 0; i < n; ++i)
            {
                out[i] = fn(a_base[i]);
            }
        }
        else if (st == 0)
        {
            const float v = fn(a_base[0]);
            std::fill_n(out, n, v);
        }
        else
        {
#ifdef _OPENMP
#pragma omp parallel for if (n >= kOmpThreshold) schedule(static)
#endif
            for (size_t i = 0; i < n; ++i)
            {
                out[i] = fn(a_base[static_cast<ptrdiff_t>(i) * st]);
            }
        }
        return;
    }

    const size_t inner_n = static_cast<size_t>(shape.back());
    const int64_t inner_st = sa.back();
    const size_t outer_n = total_numel / inner_n;
    const size_t outer_ndim = shape.size() - 1;

#ifdef _OPENMP
#pragma omp parallel for if (total_numel >= kOmpThreshold) schedule(static)
#endif
    for (size_t o = 0; o < outer_n; ++o)
    {
        size_t rem = o;
        ptrdiff_t off_a = 0;
        for (int d = static_cast<int>(outer_ndim) - 1; d >= 0; --d)
        {
            const size_t ud = static_cast<size_t>(d);
            const size_t dim_sz = static_cast<size_t>(shape[ud]);
            const size_t coord = rem % dim_sz;
            rem /= dim_sz;
            off_a += static_cast<ptrdiff_t>(coord) * sa[ud];
        }
        float *__restrict dst = out + o * inner_n;
        const float *__restrict src = a_base + off_a;
        if (inner_st == 1)
        {
            for (size_t i = 0; i < inner_n; ++i)
            {
                dst[i] = fn(src[i]);
            }
        }
        else if (inner_st == 0)
        {
            const float v = fn(src[0]);
            std::fill_n(dst, inner_n, v);
        }
        else
        {
            for (size_t i = 0; i < inner_n; ++i)
            {
                dst[i] = fn(src[static_cast<ptrdiff_t>(i) * inner_st]);
            }
        }
    }
}

template <typename Fn>
inline void for_each_binary_f32(float *__restrict out, size_t total_numel,
                                const ShapeVec &raw_shape, const float *__restrict a, size_t a_off,
                                const ShapeVec &raw_sa, const float *__restrict b, size_t b_off,
                                const ShapeVec &raw_sb, Fn &&fn)
{
    if (total_numel == 0)
    {
        return;
    }
    ShapeVec shape = raw_shape;
    ShapeVec sa = raw_sa;
    ShapeVec sb = raw_sb;
    coalesce_dims_2(shape, sa, sb);
    const float *__restrict a_base = a + a_off;
    const float *__restrict b_base = b + b_off;

    if (shape.size() == 1)
    {
        const size_t n = static_cast<size_t>(shape[0]);
        const int64_t sta = sa[0];
        const int64_t stb = sb[0];
        if (sta == 1 && stb == 1)
        {
#ifdef _OPENMP
#pragma omp parallel for simd if (n >= kOmpThreshold) schedule(static)
#endif
            for (size_t i = 0; i < n; ++i)
            {
                out[i] = fn(a_base[i], b_base[i]);
            }
        }
        else if (sta == 1 && stb == 0)
        {
            const float bv = b_base[0];
#ifdef _OPENMP
#pragma omp parallel for simd if (n >= kOmpThreshold) schedule(static)
#endif
            for (size_t i = 0; i < n; ++i)
            {
                out[i] = fn(a_base[i], bv);
            }
        }
        else if (sta == 0 && stb == 1)
        {
            const float av = a_base[0];
#ifdef _OPENMP
#pragma omp parallel for simd if (n >= kOmpThreshold) schedule(static)
#endif
            for (size_t i = 0; i < n; ++i)
            {
                out[i] = fn(av, b_base[i]);
            }
        }
        else
        {
#ifdef _OPENMP
#pragma omp parallel for if (n >= kOmpThreshold) schedule(static)
#endif
            for (size_t i = 0; i < n; ++i)
            {
                out[i] = fn(a_base[static_cast<ptrdiff_t>(i) * sta],
                            b_base[static_cast<ptrdiff_t>(i) * stb]);
            }
        }
        return;
    }

    const size_t inner_n = static_cast<size_t>(shape.back());
    const int64_t inner_sta = sa.back();
    const int64_t inner_stb = sb.back();
    const size_t outer_n = total_numel / inner_n;
    const size_t outer_ndim = shape.size() - 1;

#ifdef _OPENMP
#pragma omp parallel for if (total_numel >= kOmpThreshold) schedule(static)
#endif
    for (size_t o = 0; o < outer_n; ++o)
    {
        size_t rem = o;
        ptrdiff_t off_a = 0;
        ptrdiff_t off_b = 0;
        for (int d = static_cast<int>(outer_ndim) - 1; d >= 0; --d)
        {
            const size_t ud = static_cast<size_t>(d);
            const size_t dim_sz = static_cast<size_t>(shape[ud]);
            const size_t coord = rem % dim_sz;
            rem /= dim_sz;
            off_a += static_cast<ptrdiff_t>(coord) * sa[ud];
            off_b += static_cast<ptrdiff_t>(coord) * sb[ud];
        }
        float *__restrict dst = out + o * inner_n;
        const float *__restrict pa = a_base + off_a;
        const float *__restrict pb = b_base + off_b;
        if (inner_sta == 1 && inner_stb == 1)
        {
            for (size_t i = 0; i < inner_n; ++i)
            {
                dst[i] = fn(pa[i], pb[i]);
            }
        }
        else if (inner_sta == 1 && inner_stb == 0)
        {
            const float bv = pb[0];
            for (size_t i = 0; i < inner_n; ++i)
            {
                dst[i] = fn(pa[i], bv);
            }
        }
        else if (inner_sta == 0 && inner_stb == 1)
        {
            const float av = pa[0];
            for (size_t i = 0; i < inner_n; ++i)
            {
                dst[i] = fn(av, pb[i]);
            }
        }
        else
        {
            for (size_t i = 0; i < inner_n; ++i)
            {
                dst[i] = fn(pa[static_cast<ptrdiff_t>(i) * inner_sta],
                            pb[static_cast<ptrdiff_t>(i) * inner_stb]);
            }
        }
    }
}

template <typename Fn> inline void dispatch_binary_f32(uint32_t op, Fn &&exec)
{
    constexpr float kSqrt2OverPi = 0.7978845608f;
    constexpr float kGeluCoeff = 0.044715f;
    switch (op)
    {
    case 0:
        exec([](float a, float b) { return a + b; });
        return;
    case 1:
        exec([](float a, float b) { return a - b; });
        return;
    case 2:
        exec([](float a, float b) { return a * b; });
        return;
    case 3:
        exec([](float a, float b) { return a / b; });
        return;
    case 4:
        exec([](float a, float b) { return std::pow(a, b); });
        return;
    case 5:
        exec([](float a, float b) { return std::max(a, b); });
        return;
    case 6:
        exec([](float a, float b) { return std::min(a, b); });
        return;
    case 7:
        exec([](float a, float b) { return (a > b) ? 1.0f : 0.0f; });
        return;
    case 8:
        exec([](float a, float b) { return (a < b) ? 1.0f : 0.0f; });
        return;
    case 9:
    case 14:
        exec([](float a, float b) { return (a == b) ? 1.0f : 0.0f; });
        return;
    case 10:
        exec([](float a, float b) { return (b > 0.0f) ? a : 0.0f; });
        return;
    case 11:
        exec(
            [](float a, float b)
            {
                const float x2 = b * b;
                const float inner = kSqrt2OverPi * (b + kGeluCoeff * x2 * b);
                const float t = std::tanh(inner);
                const float dt = (1.0f - t * t) * kSqrt2OverPi * (1.0f + 3.0f * kGeluCoeff * x2);
                return a * (0.5f * (1.0f + t) + 0.5f * b * dt);
            });
        return;
    case 12:
        exec(
            [](float a, float b)
            {
                const float s = 1.0f / (1.0f + std::exp(-b));
                return a * s * (1.0f + b * (1.0f - s));
            });
        return;
    case 13:
        exec([](float a, float b) { return (b > 0.0f) ? a : ((b < 0.0f) ? -a : 0.0f); });
        return;
    case 15:
        exec([](float a, float b) { return (a >= b) ? 1.0f : 0.0f; });
        return;
    case 16:
        exec([](float a, float b) { return (a <= b) ? 1.0f : 0.0f; });
        return;
    default:
        throw std::runtime_error("Unsupported binary op_type: " + std::to_string(op));
    }
}

template <typename Fn> inline void dispatch_unary_f32(uint32_t op, float p1, float p2, Fn &&exec)
{
    constexpr float kSqrt2OverPi = 0.7978845608f;
    constexpr float kGeluCoeff = 0.044715f;
    switch (op)
    {
    case 0:
        exec([](float x) { return -x; });
        return;
    case 1:
        exec([](float x) { return std::exp(x); });
        return;
    case 2:
        exec([](float x) { return std::log(x); });
        return;
    case 3:
        exec([](float x) { return std::sqrt(x); });
        return;
    case 4:
        exec([](float x) { return 1.0f / std::sqrt(x); });
        return;
    case 5:
        exec([](float x) { return std::abs(x); });
        return;
    case 6:
        exec([](float x) { return std::sin(x); });
        return;
    case 7:
        exec([](float x) { return std::cos(x); });
        return;
    case 8:
        exec([](float x) { return std::tanh(x); });
        return;
    case 9:
        exec([](float x) { return 1.0f / (1.0f + std::exp(-x)); });
        return;
    case 10:
        exec([](float x) { return std::max(x, 0.0f); });
        return;
    case 11:
        exec(
            [](float x)
            {
                const float inner = kSqrt2OverPi * (x + kGeluCoeff * x * x * x);
                return 0.5f * x * (1.0f + std::tanh(inner));
            });
        return;
    case 12:
        exec([](float x) { return x / (1.0f + std::exp(-x)); });
        return;
    case 13:
        exec([p1, p2](float x) { return std::min(std::max(x, p1), p2); });
        return;
    case 14:
        exec([](float x) { return (x > 0.0f) ? 1.0f : ((x < 0.0f) ? -1.0f : 0.0f); });
        return;
    case 15:
        exec([p1, p2](float x) { return x * p1 + p2; });
        return;
    case 16:
        exec([](float x) { return std::nearbyint(x); });
        return;
    case 17:
        exec([](float x) { return std::ceil(x); });
        return;
    case 18:
        exec([](float x) { return std::floor(x); });
        return;
    case 19:
        exec([](float x) { return std::trunc(x); });
        return;
    case 20:
        exec([](float x) { return x - std::trunc(x); });
        return;
    case 21:
        exec([](float x) { return x * x; });
        return;
    case 22:
        exec([](float x) { return 1.0f / x; });
        return;
    case 23:
        exec([](float x) { return std::exp2(x); });
        return;
    case 24:
        exec([](float x) { return std::expm1(x); });
        return;
    case 25:
        exec([](float x) { return std::log2(x); });
        return;
    case 26:
        exec([](float x) { return std::log10(x); });
        return;
    case 27:
        exec([](float x) { return std::log1p(x); });
        return;
    case 28:
        exec([](float x) { return std::tan(x); });
        return;
    case 29:
        exec([](float x) { return std::asin(x); });
        return;
    case 30:
        exec([](float x) { return std::acos(x); });
        return;
    case 31:
        exec([](float x) { return std::atan(x); });
        return;
    case 32:
        exec([](float x) { return std::sinh(x); });
        return;
    case 33:
        exec([](float x) { return std::cosh(x); });
        return;
    case 34:
        exec([](float x) { return std::asinh(x); });
        return;
    case 35:
        exec([](float x) { return std::acosh(x); });
        return;
    case 36:
        exec([](float x) { return std::atanh(x); });
        return;
    case 37:
        exec([](float x) { return std::erf(x); });
        return;
    case 38:
        exec([](float x) { return std::erfc(x); });
        return;
    case 39:
        exec([](float x) { return std::isnan(x) ? 1.0f : 0.0f; });
        return;
    case 40:
        exec([](float x) { return std::isinf(x) ? 1.0f : 0.0f; });
        return;
    case 41:
        exec([](float x) { return std::isfinite(x) ? 1.0f : 0.0f; });
        return;
    default:
        throw std::runtime_error("Unsupported unary op_type: " + std::to_string(op));
    }
}

} // namespace vulkann

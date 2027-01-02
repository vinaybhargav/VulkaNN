#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <utility>

namespace vulkann
{

template <typename T> struct IntrusiveTraits
{
    static void destroy(T *ptr) noexcept
    {
        delete ptr;
    }
};

template <typename Derived> class IntrusiveRefCounted
{
  public:
    IntrusiveRefCounted() noexcept = default;
    IntrusiveRefCounted(const IntrusiveRefCounted &) noexcept : ref_count_(0)
    {
    }
    IntrusiveRefCounted &operator=(const IntrusiveRefCounted &) noexcept
    {
        return *this;
    }

    void add_ref() const noexcept
    {
        ref_count_.fetch_add(1u, std::memory_order_relaxed);
    }

    void release_ref() noexcept
    {
        // memory_order_acq_rel guarantees all writes on any MultiGPU worker thread
        // happen-before the final thread destroys or recycles the object.
        if (ref_count_.fetch_sub(1u, std::memory_order_acq_rel) == 1u)
        {
            IntrusiveTraits<Derived>::destroy(static_cast<Derived *>(this));
        }
    }

    uint32_t use_count() const noexcept
    {
        return ref_count_.load(std::memory_order_acquire);
    }

  private:
    mutable std::atomic<uint32_t> ref_count_{0};
};

template <typename T> class IntrusivePtr
{
  public:
    using element_type = T;

    constexpr IntrusivePtr() noexcept = default;
    constexpr IntrusivePtr(std::nullptr_t) noexcept : ptr_(nullptr)
    {
    }

    explicit IntrusivePtr(T *ptr, bool add_ref = true) noexcept : ptr_(ptr)
    {
        if (ptr_ != nullptr && add_ref)
        {
            ptr_->add_ref();
        }
    }

    IntrusivePtr(const IntrusivePtr &other) noexcept : ptr_(other.ptr_)
    {
        if (ptr_ != nullptr)
        {
            ptr_->add_ref();
        }
    }

    IntrusivePtr(IntrusivePtr &&other) noexcept : ptr_(other.ptr_)
    {
        other.ptr_ = nullptr;
    }

    ~IntrusivePtr() noexcept
    {
        if (ptr_ != nullptr)
        {
            ptr_->release_ref();
        }
    }

    IntrusivePtr &operator=(const IntrusivePtr &other) noexcept
    {
        if (other.ptr_ != nullptr)
        {
            other.ptr_->add_ref();
        }
        if (ptr_ != nullptr)
        {
            ptr_->release_ref();
        }
        ptr_ = other.ptr_;
        return *this;
    }

    IntrusivePtr &operator=(IntrusivePtr &&other) noexcept
    {
        if (this != &other)
        {
            if (ptr_ != nullptr)
            {
                ptr_->release_ref();
            }
            ptr_ = other.ptr_;
            other.ptr_ = nullptr;
        }
        return *this;
    }

    IntrusivePtr &operator=(std::nullptr_t) noexcept
    {
        reset();
        return *this;
    }

    void reset() noexcept
    {
        if (ptr_ != nullptr)
        {
            ptr_->release_ref();
            ptr_ = nullptr;
        }
    }

    void reset(T *ptr, bool add_ref = true) noexcept
    {
        if (ptr != nullptr && add_ref)
        {
            ptr->add_ref();
        }
        if (ptr_ != nullptr)
        {
            ptr_->release_ref();
        }
        ptr_ = ptr;
    }

    T *get() const noexcept
    {
        return ptr_;
    }

    T *release() noexcept
    {
        T *tmp = ptr_;
        ptr_ = nullptr;
        return tmp;
    }

    T &operator*() const noexcept
    {
        return *ptr_;
    }

    T *operator->() const noexcept
    {
        return ptr_;
    }

    explicit operator bool() const noexcept
    {
        return ptr_ != nullptr;
    }

    uint32_t use_count() const noexcept
    {
        return ptr_ != nullptr ? ptr_->use_count() : 0u;
    }

    bool operator==(const IntrusivePtr &other) const noexcept
    {
        return ptr_ == other.ptr_;
    }

    bool operator!=(const IntrusivePtr &other) const noexcept
    {
        return ptr_ != other.ptr_;
    }

    bool operator==(std::nullptr_t) const noexcept
    {
        return ptr_ == nullptr;
    }

    bool operator!=(std::nullptr_t) const noexcept
    {
        return ptr_ != nullptr;
    }

  private:
    T *ptr_ = nullptr;
};

template <typename T> inline bool operator==(std::nullptr_t, const IntrusivePtr<T> &rhs) noexcept
{
    return rhs.get() == nullptr;
}

template <typename T> inline bool operator!=(std::nullptr_t, const IntrusivePtr<T> &rhs) noexcept
{
    return rhs.get() != nullptr;
}

template <typename T, typename... Args> inline IntrusivePtr<T> make_intrusive(Args &&...args)
{
    return IntrusivePtr<T>(new T(std::forward<Args>(args)...), true);
}

} // namespace vulkann

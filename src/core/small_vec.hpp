#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

namespace vulkann
{

template <typename T, size_t N = 6> class SmallVec
{
  public:
    using value_type = T;
    using size_type = size_t;
    using difference_type = ptrdiff_t;
    using reference = T &;
    using const_reference = const T &;
    using pointer = T *;
    using const_pointer = const T *;
    using iterator = T *;
    using const_iterator = const T *;

    SmallVec() noexcept : size_(0), capacity_(static_cast<uint32_t>(N)), data_(inline_)
    {
    }

    explicit SmallVec(size_t count) : SmallVec()
    {
        resize(count);
    }

    SmallVec(size_t count, const T &value) : SmallVec()
    {
        assign(count, value);
    }

    SmallVec(std::initializer_list<T> init) : SmallVec()
    {
        assign(init.begin(), init.end());
    }

    SmallVec(const std::vector<T> &vec) : SmallVec()
    {
        assign(vec.begin(), vec.end());
    }

    SmallVec(std::span<const T> sp) : SmallVec()
    {
        assign(sp.begin(), sp.end());
    }

    template <typename It, std::enable_if_t<!std::is_integral_v<It>, int> = 0>
    SmallVec(It first, It last) : SmallVec()
    {
        assign(first, last);
    }

    SmallVec(const SmallVec &other) : SmallVec()
    {
        reserve(other.size_);
        for (uint32_t i = 0; i < other.size_; ++i)
        {
            data_[i] = other.data_[i];
        }
        size_ = other.size_;
    }

    SmallVec(SmallVec &&other) noexcept : SmallVec()
    {
        if (other.is_inline())
        {
            for (uint32_t i = 0; i < other.size_; ++i)
            {
                inline_[i] = std::move(other.inline_[i]);
            }
            size_ = other.size_;
            other.size_ = 0;
        }
        else
        {
            data_ = other.data_;
            size_ = other.size_;
            capacity_ = other.capacity_;
            other.data_ = other.inline_;
            other.size_ = 0;
            other.capacity_ = static_cast<uint32_t>(N);
        }
    }

    ~SmallVec()
    {
        if (!is_inline())
        {
            delete[] data_;
        }
    }

    SmallVec &operator=(const SmallVec &other)
    {
        if (this == &other)
        {
            return *this;
        }
        reserve(other.size_);
        for (uint32_t i = 0; i < other.size_; ++i)
        {
            data_[i] = other.data_[i];
        }
        size_ = other.size_;
        return *this;
    }

    SmallVec &operator=(SmallVec &&other) noexcept
    {
        if (this == &other)
        {
            return *this;
        }
        if (!is_inline())
        {
            delete[] data_;
        }
        if (other.is_inline())
        {
            data_ = inline_;
            capacity_ = static_cast<uint32_t>(N);
            for (uint32_t i = 0; i < other.size_; ++i)
            {
                inline_[i] = std::move(other.inline_[i]);
            }
            size_ = other.size_;
            other.size_ = 0;
        }
        else
        {
            data_ = other.data_;
            size_ = other.size_;
            capacity_ = other.capacity_;
            other.data_ = other.inline_;
            other.size_ = 0;
            other.capacity_ = static_cast<uint32_t>(N);
        }
        return *this;
    }

    SmallVec &operator=(std::initializer_list<T> init)
    {
        assign(init.begin(), init.end());
        return *this;
    }

    bool is_inline() const noexcept
    {
        return data_ == inline_;
    }

    size_t size() const noexcept
    {
        return size_;
    }

    bool empty() const noexcept
    {
        return size_ == 0;
    }

    size_t capacity() const noexcept
    {
        return capacity_;
    }

    T *data() noexcept
    {
        return data_;
    }

    const T *data() const noexcept
    {
        return data_;
    }

    T &operator[](size_t idx) noexcept
    {
        return data_[idx];
    }

    const T &operator[](size_t idx) const noexcept
    {
        return data_[idx];
    }

    T &front() noexcept
    {
        return data_[0];
    }

    const T &front() const noexcept
    {
        return data_[0];
    }

    T &back() noexcept
    {
        return data_[size_ - 1];
    }

    const T &back() const noexcept
    {
        return data_[size_ - 1];
    }

    iterator begin() noexcept
    {
        return data_;
    }

    const_iterator begin() const noexcept
    {
        return data_;
    }

    const_iterator cbegin() const noexcept
    {
        return data_;
    }

    iterator end() noexcept
    {
        return data_ + size_;
    }

    const_iterator end() const noexcept
    {
        return data_ + size_;
    }

    const_iterator cend() const noexcept
    {
        return data_ + size_;
    }

    void clear() noexcept
    {
        size_ = 0;
    }

    void reserve(size_t new_cap)
    {
        if (new_cap <= capacity_)
        {
            return;
        }
        uint32_t grown = capacity_ * 2u;
        if (grown < static_cast<uint32_t>(new_cap))
        {
            grown = static_cast<uint32_t>(new_cap);
        }
        T *new_buf = new T[grown];
        for (uint32_t i = 0; i < size_; ++i)
        {
            new_buf[i] = std::move(data_[i]);
        }
        if (!is_inline())
        {
            delete[] data_;
        }
        data_ = new_buf;
        capacity_ = grown;
    }

    void resize(size_t new_size)
    {
        reserve(new_size);
        for (size_t i = size_; i < new_size; ++i)
        {
            data_[i] = T{};
        }
        size_ = static_cast<uint32_t>(new_size);
    }

    void resize(size_t new_size, const T &value)
    {
        reserve(new_size);
        for (size_t i = size_; i < new_size; ++i)
        {
            data_[i] = value;
        }
        size_ = static_cast<uint32_t>(new_size);
    }

    void assign(size_t count, const T &value)
    {
        reserve(count);
        for (size_t i = 0; i < count; ++i)
        {
            data_[i] = value;
        }
        size_ = static_cast<uint32_t>(count);
    }

    template <typename It, std::enable_if_t<!std::is_integral_v<It>, int> = 0>
    void assign(It first, It last)
    {
        clear();
        for (; first != last; ++first)
        {
            push_back(*first);
        }
    }

    void push_back(const T &val)
    {
        if (size_ == capacity_)
        {
            reserve(static_cast<size_t>(capacity_) * 2u);
        }
        data_[size_++] = val;
    }

    void push_back(T &&val)
    {
        if (size_ == capacity_)
        {
            reserve(static_cast<size_t>(capacity_) * 2u);
        }
        data_[size_++] = std::move(val);
    }

    template <typename... Args> T &emplace_back(Args &&...args)
    {
        if (size_ == capacity_)
        {
            reserve(static_cast<size_t>(capacity_) * 2u);
        }
        data_[size_] = T(std::forward<Args>(args)...);
        return data_[size_++];
    }

    void pop_back() noexcept
    {
        --size_;
    }

    operator std::span<const T>() const noexcept
    {
        return {data_, size_};
    }

    std::vector<T> to_vector() const
    {
        return std::vector<T>(data_, data_ + size_);
    }

    bool operator==(const SmallVec &other) const noexcept
    {
        if (size_ != other.size_)
        {
            return false;
        }
        for (uint32_t i = 0; i < size_; ++i)
        {
            if (!(data_[i] == other.data_[i]))
            {
                return false;
            }
        }
        return true;
    }

    bool operator!=(const SmallVec &other) const noexcept
    {
        return !(*this == other);
    }

    bool operator==(const std::vector<T> &other) const noexcept
    {
        if (size_ != other.size())
        {
            return false;
        }
        for (uint32_t i = 0; i < size_; ++i)
        {
            if (!(data_[i] == other[i]))
            {
                return false;
            }
        }
        return true;
    }

    bool operator!=(const std::vector<T> &other) const noexcept
    {
        return !(*this == other);
    }

  private:
    uint32_t size_ = 0;
    uint32_t capacity_ = static_cast<uint32_t>(N);
    T *data_ = nullptr;
    T inline_[N]{};
};

using ShapeVec = SmallVec<int64_t, 6>;
static_assert(sizeof(ShapeVec) == 64, "ShapeVec must fit in a single 64-byte cache line");

} // namespace vulkann

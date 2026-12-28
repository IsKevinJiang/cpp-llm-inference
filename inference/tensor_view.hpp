#pragma once

#include <cstddef>
#include <span>

template <typename T>
class BasicTensorView {
private:
    std::span<const std::size_t> shape_;
    std::span<T> data_;

public:
    explicit BasicTensorView(std::span<const std::size_t> shape, std::span<T> data) noexcept
        : shape_(shape), data_(data) {}

    std::span<const std::size_t> get_shape() const noexcept {
        return shape_;
    }

    std::span<T> values() const noexcept {
        return data_;
    }

    std::size_t size() const noexcept {
        return data_.size();
    }
};

using TensorView = BasicTensorView<const float>;
using MutableTensorView = BasicTensorView<float>;

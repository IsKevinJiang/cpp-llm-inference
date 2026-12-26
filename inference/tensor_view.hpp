#pragma once

#include <cstddef>
#include <span>

class TensorView {
private:
    std::span<const std::size_t> shape_;
    std::span<const float> data_;

public:
    explicit TensorView(std::span<const std::size_t> shape, std::span<const float> data) noexcept
        : shape_(shape), data_(data) {}

    std::span<const std::size_t> get_shape() const noexcept {
        return shape_;
    }

    std::span<const float> values() const noexcept {
        return data_;
    }

    std::size_t size() const noexcept {
        return data_.size();
    }
};

#pragma once

#include "tensor.hpp"
#include "tensor_view.hpp"

#include <concepts>
#include <functional>
#include <span>

template <typename T>
concept TensorInput = std::same_as<T, Tensor> || std::same_as<T, TensorView> || std::same_as<T, MutableTensorView>;

template <typename T>
concept TensorOutput = std::same_as<T, Tensor> || std::same_as<T, MutableTensorView>;

namespace tensor_detail {

// Views can share part of a tensor even when the two objects have different addresses.
inline bool overlaps(std::span<const float> a, std::span<const float> b) {
    if (a.empty() || b.empty()) {
        return false;
    }
    const std::less<const float*> before;
    return before(a.data(), b.data() + b.size()) && before(b.data(), a.data() + a.size());
}

}  // namespace tensor_detail

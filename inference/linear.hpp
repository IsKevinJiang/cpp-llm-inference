#pragma once

#include "tensor_input.hpp"

#include <cstddef>
#include <stdexcept>

namespace linear_detail {

inline bool matches_storage(std::size_t rows, std::size_t cols, std::size_t count) {
    if (rows == 0) {
        return count == 0;
    }
    return count / rows == cols && count % rows == 0;
}

}

inline void linear(const TensorInput auto& input, const TensorInput auto& weights, TensorOutput auto& output) {
    const auto input_shape = input.get_shape();
    const auto weight_shape = weights.get_shape();
    const auto output_shape = output.get_shape();

    if (input_shape.size() != 2 || weight_shape.size() != 2 || output_shape.size() != 2) {
        throw std::invalid_argument("linear requires two-dimensional input, weights, and output");
    }

    const std::size_t M = input_shape[0];
    const std::size_t K = input_shape[1];
    const std::size_t N = weight_shape[0];

    if (weight_shape[1] != K) {
        throw std::invalid_argument("linear input and weights must have the same column count");
    }
    if (output_shape[0] != M || output_shape[1] != N) {
        throw std::invalid_argument("linear output must have shape [input rows, weight rows]");
    }

    const auto a = input.values();
    const auto b = weights.values();
    auto out = output.values();
    if (!linear_detail::matches_storage(M, K, a.size()) ||
        !linear_detail::matches_storage(N, K, b.size()) ||
        !linear_detail::matches_storage(M, N, out.size())) {
        throw std::invalid_argument("linear tensor shape does not match its storage");
    }
    if (tensor_detail::overlaps(a, out) || tensor_detail::overlaps(b, out)) {
        throw std::invalid_argument("linear output must not overlap input or weights");
    }
    if (out.empty()) {
        return;
    }

    for (std::size_t i = 0; i < M; i++) {
        for (std::size_t j = 0; j < N; j++) {
            float curr = 0.0f;

            for (std::size_t k = 0; k < K; k++) {
                curr += a[i * K + k] * b[j * K + k];
            }

            out[i * N + j] = curr;
        }
    }
}

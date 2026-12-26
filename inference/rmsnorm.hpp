#pragma once

#include "tensor_input.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <span>
#include <stdexcept>

inline void rmsnorm_row(std::span<const float> input, std::span<const float> weights, std::span<float> output, float epsilon = 1e-6f) {
    if (input.empty()) {
        throw std::invalid_argument("RMSNorm input must be nonempty");
    }
    if (weights.size() != input.size() || output.size() != input.size()) {
        throw std::invalid_argument("RMSNorm input, weights, and output must have equal lengths");
    }
    if (epsilon <= 0.0f || !std::isfinite(epsilon)) {
        throw std::invalid_argument("RMSNorm epsilon must be positive and finite");
    }

    float sum_squares = 0;
    for (std::size_t i = 0; i < input.size(); i++) {
        sum_squares += input[i] * input[i] ;
    }
    const float mean_square = sum_squares / static_cast<float>(input.size());
    const float inv_rms = 1.0f / std::sqrt(mean_square + epsilon);

    for (std::size_t i = 0; i < input.size(); i++) {
        output[i] = input[i] * inv_rms * weights[i];
    }
}

inline void rmsnorm(const TensorInput auto& input, const TensorInput auto& weights, Tensor& output,
                    float epsilon = 1e-6f) {
    const auto input_shape = input.get_shape();
    if (input_shape.empty()) {
        throw std::invalid_argument("RMSNorm input must have at least one dimension");
    }

    const auto row_size = input_shape.back();
    if (row_size == 0) {
        throw std::invalid_argument("RMSNorm input's last dimension must be nonzero");
    }
    if (!std::ranges::equal(input_shape, output.get_shape()) || input.size() != output.size()) {
        throw std::invalid_argument("RMSNorm output shape must match the input shape");
    }
    if (weights.get_shape().size() != 1) {
        throw std::invalid_argument("RMSNorm weights must be one-dimensional");
    }
    if (weights.get_shape().front() != row_size || weights.size() != row_size) {
        throw std::invalid_argument("RMSNorm weight count must match the input's last dimension");
    }
    if (epsilon <= 0.0f || !std::isfinite(epsilon)) {
        throw std::invalid_argument("RMSNorm epsilon must be positive and finite");
    }

    const std::size_t rows = input.size() / row_size;
    if (rows > 1 && tensor_detail::overlaps(weights.values(), output.values())) {
        throw std::invalid_argument("RMSNorm output would overwrite weights needed by later rows");
    }

    for (std::size_t i = 0; i < rows; i++) {
        const std::size_t offset = i * row_size;
        const auto input_row = input.values().subspan(offset, row_size);
        const auto output_row = output.values().subspan(offset, row_size);
        rmsnorm_row(input_row, weights.values(), output_row, epsilon);
    }

}

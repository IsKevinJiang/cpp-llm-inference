#pragma once

#include "tensor_input.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>

inline void embedding(std::span<const std::int32_t> token_ids, const TensorInput auto& weights, Tensor& output) {
    const auto weight_shape = weights.get_shape();
    const auto output_shape = output.get_shape();
    if (weight_shape.size() != 2 || output_shape.size() != 2) {
        throw std::invalid_argument("embedding requires two-dimensional weights and output");
    }

    const std::size_t seq_len = token_ids.size();
    const std::size_t vocab_size = weight_shape[0];
    const std::size_t hidden_size = weight_shape[1];
    if (output_shape[0] != seq_len || output_shape[1] != hidden_size) {
        throw std::invalid_argument("embedding output must have shape [sequence length, hidden size]");
    }

    const auto weight_values = weights.values();
    auto output_values = output.values();
    if ((vocab_size != 0 && hidden_size > weight_values.size() / vocab_size) ||
        weight_values.size() != vocab_size * hidden_size) {
        throw std::invalid_argument("embedding weight shape does not match its storage");
    }
    if (tensor_detail::overlaps(weight_values, output_values)) {
        throw std::invalid_argument("embedding output must not overlap weights");
    }

    for (const auto id : token_ids) {
        if (id < 0 || static_cast<std::size_t>(id) >= vocab_size) {
            throw std::out_of_range("embedding token ID is outside the vocabulary");
        }
    }

    for (std::size_t i = 0; i < seq_len; i++) {
        const auto token_id = static_cast<std::size_t>(token_ids[i]);

        const std::size_t src_offset = token_id * hidden_size;
        const std::size_t dst_offset = i * hidden_size;

        std::copy_n(
            weight_values.data() + src_offset,
            hidden_size,
            output_values.data() + dst_offset
        );
    }
}

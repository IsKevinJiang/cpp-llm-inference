#pragma once

#include "tensor.hpp"
#include "tensor_input.hpp"
#include "tensor_view.hpp"

#include <cmath>
#include <cstddef>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

struct RoPECache {
    Tensor cos_cache;
    Tensor sin_cache;

    RoPECache(std::size_t max_seq_len, std::size_t rope_dim, float base = 10000.0f)
        : cos_cache(checked_shape(max_seq_len, rope_dim, base)),
          sin_cache({max_seq_len, rope_dim / 2}) {
        std::span<float> cos_values = cos_cache.values();
        std::span<float> sin_values = sin_cache.values();

        for (std::size_t dim = 0; dim < rope_dim / 2; ++dim) {
            const float exponent = -2.0f * static_cast<float>(dim) / static_cast<float>(rope_dim);
            const float freq = std::pow(base, exponent);

            for (std::size_t pos = 0; pos < max_seq_len; ++pos) {
                const float angle = freq * static_cast<float>(pos);
                const std::size_t flat_index = pos * (rope_dim / 2) + dim;
                cos_values[flat_index] = std::cos(angle);
                sin_values[flat_index] = std::sin(angle);
            }
        }
    }

private:
    static std::vector<std::size_t> checked_shape(std::size_t max_seq_len, std::size_t rope_dim, float base) {
        if (max_seq_len == 0) {
            throw std::invalid_argument("RoPE maximum sequence length must be positive");
        }
        if (rope_dim == 0 || rope_dim % 2 != 0) {
            throw std::invalid_argument("RoPE dimension must be positive and even");
        }
        if (base <= 0.0f || !std::isfinite(base)) {
            throw std::invalid_argument("RoPE base must be positive and finite");
        }
        return {max_seq_len, rope_dim / 2};
    }
};

inline void apply_rope_row(std::span<float> row, const RoPECache& cache, std::size_t position) {
    const std::size_t rope_dim = row.size();
    const std::size_t half_dim = rope_dim / 2;
    const std::span<const float> cos_values = cache.cos_cache.values();
    const std::span<const float> sin_values = cache.sin_cache.values();

    if (rope_dim == 0 || rope_dim % 2 != 0) {
        throw std::invalid_argument("RoPE row must have a positive even length");
    }
    const auto cos_shape = cache.cos_cache.get_shape();
    const auto sin_shape = cache.sin_cache.get_shape();
    if (cos_shape.size() != 2 || sin_shape.size() != 2 || cos_shape[0] != sin_shape[0] ||
        cos_shape[1] != half_dim || sin_shape[1] != half_dim) {
        throw std::invalid_argument("RoPE caches must match and have one column per feature pair");
    }
    if (position >= cos_shape[0]) {
        throw std::out_of_range("RoPE position is outside the cache");
    }
    if (tensor_detail::overlaps(row, cos_values) || tensor_detail::overlaps(row, sin_values)) {
        throw std::invalid_argument("RoPE row must not overlap the cache");
    }

    const std::size_t cache_offset = position * half_dim;
    for (std::size_t i = 0; i < half_dim; ++i) {
        const float x1 = row[i];
        const float x2 = row[i + half_dim];
        const float cos_val = cos_values[cache_offset + i];
        const float sin_val = sin_values[cache_offset + i];

        row[i] = x1 * cos_val - x2 * sin_val;
        row[i + half_dim] = x1 * sin_val + x2 * cos_val;
    }
}

inline void apply_rope(TensorOutput auto& input, const RoPECache& cache, std::size_t offset = 0) {
    const auto input_shape = input.get_shape();
    const auto cache_shape = cache.cos_cache.get_shape();
    const auto sin_shape = cache.sin_cache.get_shape();
    if (input_shape.size() != 3 || cache_shape.size() != 2) {
        throw std::invalid_argument("RoPE expects [tokens, heads, head_width] and a 2D cache");
    }
    if (sin_shape.size() != 2 || sin_shape[0] != cache_shape[0] || sin_shape[1] != cache_shape[1]) {
        throw std::invalid_argument("RoPE sine and cosine caches must have matching shapes");
    }

    const std::size_t num_tokens = input_shape[0];
    const std::size_t num_heads = input_shape[1];
    const std::size_t head_width = input_shape[2];
    if (cache_shape[1] == 0 || cache_shape[1] > head_width / 2) {
        throw std::invalid_argument("RoPE features must fit inside each head");
    }
    if (offset > cache_shape[0] || num_tokens > cache_shape[0] - offset) {
        throw std::out_of_range("RoPE token positions exceed the cache");
    }
    if (num_heads == 0 || num_heads > std::numeric_limits<std::size_t>::max() / head_width) {
        throw std::invalid_argument("RoPE requires a positive, representable token width");
    }

    const std::size_t rope_dim = 2 * cache_shape[1];
    const std::size_t token_width = num_heads * head_width;
    auto input_values = input.values();
    if (input_values.size() % token_width != 0 || input_values.size() / token_width != num_tokens) {
        throw std::invalid_argument("RoPE input storage must match its shape");
    }
    if (tensor_detail::overlaps(input_values, cache.cos_cache.values()) ||
        tensor_detail::overlaps(input_values, cache.sin_cache.values())) {
        throw std::invalid_argument("RoPE input must not overlap the cache");
    }

    for (std::size_t t = 0; t < num_tokens; ++t) {
        const std::size_t position = offset + t;
        for (std::size_t h = 0; h < num_heads; ++h) {
            const std::size_t head_start = t * token_width + h * head_width;
            const std::size_t rope_start = head_start + (head_width - rope_dim);
            auto row = input_values.subspan(rope_start, rope_dim);
            apply_rope_row(row, cache, position);
        }
    }
}

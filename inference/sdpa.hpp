#pragma once

#include "tensor_input.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

inline void softmax_inplace(std::span<float> scores) {
    if (scores.empty()) {
        throw std::invalid_argument("softmax requires a nonempty row");
    }

    float maximum = scores.front();
    for (const float score : scores) {
        if (!std::isfinite(score)) {
            throw std::domain_error("softmax scores must be finite");
        }
        maximum = std::max(maximum, score);
    }

    double sum = 0.0;
    for (float& score : scores) {
        score = std::exp(score - maximum);
        sum += score;
    }

    const float inverse_sum = static_cast<float>(1.0 / sum);
    for (float& score : scores) {
        score *= inverse_sum;
    }
}

namespace sdpa_detail {

inline void validate_3d(const TensorInput auto& tensor) {
    const auto shape = tensor.get_shape();
    if (shape.size() != 3 || shape[0] == 0 || shape[1] == 0 || shape[2] == 0) {
        throw std::invalid_argument("SDPA expects positive [tokens, heads, features] dimensions");
    }

    // Divide instead of multiplying untrusted view dimensions, which could overflow.
    const auto size = tensor.size();
    if (size % shape[2] != 0 || size / shape[2] % shape[1] != 0 ||
        size / shape[2] / shape[1] != shape[0]) {
        throw std::invalid_argument("SDPA tensor shape does not match its storage");
    }
}

}

// Q and output contain new tokens. K and V also include the cached prefix.
inline void sdpa(const TensorInput auto& q, const TensorInput auto& k, const TensorInput auto& v,
                 TensorOutput auto& output, float scale, std::size_t offset = 0) {
    sdpa_detail::validate_3d(q);
    sdpa_detail::validate_3d(k);
    sdpa_detail::validate_3d(v);
    sdpa_detail::validate_3d(output);

    const auto q_shape = q.get_shape();
    const auto k_shape = k.get_shape();
    const auto v_shape = v.get_shape();
    const auto out_shape = output.get_shape();
    const std::size_t num_tokens = q_shape[0];
    const std::size_t num_heads = q_shape[1];
    const std::size_t head_dim = q_shape[2];
    const std::size_t kv_length = k_shape[0];
    const std::size_t kv_heads = k_shape[1];
    const std::size_t value_dim = v_shape[2];

    if (!std::isfinite(scale) || scale <= 0.0f) {
        throw std::invalid_argument("SDPA scale must be positive and finite");
    }
    if (offset > kv_length || num_tokens != kv_length - offset || v_shape[0] != kv_length) {
        throw std::invalid_argument("SDPA K and V must contain the cached prefix and all new tokens");
    }
    if ((kv_heads != 1 && kv_heads != num_heads) || v_shape[1] != kv_heads) {
        throw std::invalid_argument("SDPA K and V must share one head or have one head per query head");
    }
    if (k_shape[2] != head_dim) {
        throw std::invalid_argument("SDPA query and key feature widths must match");
    }
    if (out_shape[0] != num_tokens || out_shape[1] != num_heads || out_shape[2] != value_dim) {
        throw std::invalid_argument("SDPA output must have shape [new tokens, query heads, value width]");
    }

    const auto queries = q.values();
    const auto keys = k.values();
    const auto values = v.values();
    auto out = output.values();
    if (tensor_detail::overlaps(out, queries) || tensor_detail::overlaps(out, keys) ||
        tensor_detail::overlaps(out, values)) {
        throw std::invalid_argument("SDPA output must not overlap Q, K or V");
    }

    std::vector<float> score_buffer(kv_length);
    for (std::size_t t = 0; t < num_tokens; ++t) {
        const std::size_t visible = offset + t + 1;
        auto scores = std::span{score_buffer}.first(visible);

        for (std::size_t h = 0; h < num_heads; ++h) {
            const std::size_t kv_head = kv_heads == 1 ? 0 : h;
            const std::size_t query_start = (t * num_heads + h) * head_dim;

            for (std::size_t j = 0; j < visible; ++j) {
                const std::size_t key_start = (j * kv_heads + kv_head) * head_dim;
                float dot = 0.0f;
                for (std::size_t d = 0; d < head_dim; ++d) {
                    dot += queries[query_start + d] * keys[key_start + d];
                }
                scores[j] = dot * scale;
            }

            softmax_inplace(scores);

            const std::size_t output_start = (t * num_heads + h) * value_dim;
            auto output_row = out.subspan(output_start, value_dim);
            std::ranges::fill(output_row, 0.0f);

            for (std::size_t j = 0; j < visible; ++j) {
                const std::size_t value_start = (j * kv_heads + kv_head) * value_dim;
                const float weight = scores[j];
                for (std::size_t d = 0; d < value_dim; ++d) {
                    output_row[d] += weight * values[value_start + d];
                }
            }
        }
    }
}

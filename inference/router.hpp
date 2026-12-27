#pragma once

#include "linear.hpp"
#include "tensor.hpp"
#include "tensor_input.hpp"
#include "tensor_view.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

struct RouterCandidate {
    std::size_t expert_id = 0;
    float affinity = 0.0f;
    float score = -std::numeric_limits<float>::infinity();
};

struct RouterOutput {
    std::vector<std::array<std::size_t, 2>> expert_ids;
    std::vector<std::array<float, 2>> weights;

    RouterOutput(std::size_t num_tokens)
        : expert_ids(num_tokens), weights(num_tokens) {}
};

inline void route(const TensorInput auto& input, const TensorView& weights,
                  const TensorView& expert_bias, Tensor& logits, RouterOutput& output) {
    const auto input_shape = input.get_shape();
    const auto weight_shape = weights.get_shape();
    if (input_shape.size() != 2 || weight_shape.size() != 2) {
        throw std::invalid_argument("router input and weights must be two-dimensional");
    }

    const std::size_t num_tokens = input_shape[0];
    const std::size_t num_experts = weight_shape[0];
    if (input_shape[1] == 0 || num_experts < 2) {
        throw std::invalid_argument("top-2 routing requires a positive hidden size and at least two experts");
    }
    const auto bias_shape = expert_bias.get_shape();
    if (bias_shape.size() != 1 || bias_shape[0] != num_experts || expert_bias.size() != num_experts) {
        throw std::invalid_argument("router needs one bias per expert");
    }
    if (output.expert_ids.size() != num_tokens || output.weights.size() != num_tokens) {
        throw std::invalid_argument("router output must have one pair of IDs and weights per token");
    }
    if (tensor_detail::overlaps(expert_bias.values(), logits.values())) {
        throw std::invalid_argument("router logits must not overwrite the expert bias");
    }

    linear(input, weights, logits);
    const auto logit_values = logits.values();
    const auto biases = expert_bias.values();

    for (std::size_t i = 0; i < num_tokens; ++i) {
        RouterCandidate best;
        RouterCandidate second_best;

        for (std::size_t j = 0; j < num_experts; ++j) {
            const float logit = logit_values[i * num_experts + j];
            const float exp_term = std::exp(-std::abs(logit));
            const float affinity = (logit < 0.0f ? exp_term : 1.0f) / (1.0f + exp_term);
            const float score = affinity + biases[j];
            if (!std::isfinite(score)) {
                throw std::domain_error("router selection score must be finite");
            }
            const RouterCandidate candidate{j, affinity, score};

            if (candidate.score > best.score) {
                second_best = best;
                best = candidate;
            } else if (candidate.score > second_best.score) {
                second_best = candidate;
            }
        }

        const float total = best.affinity + second_best.affinity;
        if (total == 0.0f) {
            throw std::domain_error("both selected router affinities underflowed to zero");
        }
        output.expert_ids[i] = {best.expert_id, second_best.expert_id};
        output.weights[i] = {best.affinity / total, second_best.affinity / total};
    }
}

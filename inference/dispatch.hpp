#pragma once

#include "expert.hpp"
#include "router.hpp"
#include "tensor.hpp"
#include "tensor_input.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numeric>
#include <span>
#include <stdexcept>
#include <vector>

struct TokenAssignment {
    std::size_t token_index;
    float weight;
};

struct DispatchWorkspace {
    std::vector<TokenAssignment> assignments;
    std::vector<std::size_t> counts;
    std::vector<std::size_t> offsets;
    std::vector<std::size_t> cursors;

    DispatchWorkspace(std::size_t max_tokens, std::size_t num_experts) {
        if (num_experts < 2) {
            throw std::invalid_argument("top-2 dispatch requires at least two experts");
        }
        if (max_tokens > assignments.max_size() / 2 || num_experts >= offsets.max_size()) {
            throw std::length_error("dispatch workspace exceeds vector capacity");
        }
        assignments.resize(max_tokens * 2);
        counts.resize(num_experts);
        offsets.resize(num_experts + 1);
        cursors.resize(num_experts);
    }
};

namespace dispatch_detail {

inline void validate(const RouterOutput& routing, const DispatchWorkspace& workspace) {
    const auto num_tokens = routing.expert_ids.size();
    const auto num_experts = workspace.counts.size();
    if (routing.weights.size() != num_tokens) {
        throw std::invalid_argument("dispatch requires one weight pair per token");
    }
    if (num_experts < 2 || workspace.offsets.size() != num_experts + 1 ||
        workspace.cursors.size() != num_experts) {
        throw std::invalid_argument("dispatch workspace has inconsistent expert buffers");
    }
    if (num_tokens > workspace.assignments.size() / 2) {
        throw std::invalid_argument("dispatch workspace has insufficient assignment capacity");
    }

    for (std::size_t i = 0; i < num_tokens; ++i) {
        const auto [first, second] = routing.expert_ids[i];
        if (first >= num_experts || second >= num_experts) {
            throw std::out_of_range("dispatch expert ID is outside the workspace");
        }
        if (first == second) {
            throw std::invalid_argument("top-2 dispatch requires two distinct experts per token");
        }

        const auto [w1, w2] = routing.weights[i];
        if (!std::isfinite(w1) || !std::isfinite(w2) ||
            w1 < 0.0f || w1 > 1.0f || w2 < 0.0f || w2 > 1.0f) {
            throw std::invalid_argument("dispatch weights must be finite and in [0, 1]");
        }
        if (std::abs((w1 + w2) - 1.0f) > 1e-6f) {
            throw std::invalid_argument("dispatch weights must sum to one per token");
        }
    }
}

}

inline void build_dispatch_plan(const RouterOutput& routing, DispatchWorkspace& workspace) {
    dispatch_detail::validate(routing, workspace);

    std::fill(workspace.counts.begin(), workspace.counts.end(), 0);

    for (std::size_t i = 0; i < routing.expert_ids.size(); ++i) {
        for (std::size_t j = 0; j < 2; ++j) {
            const std::size_t expert_id = routing.expert_ids[i][j];
            workspace.counts[expert_id]++;
        }
    }

    workspace.offsets[0] = 0;
    for (std::size_t i = 0; i < workspace.counts.size(); ++i) {
        workspace.offsets[i + 1] = workspace.offsets[i] + workspace.counts[i];
    }

    std::copy_n(workspace.offsets.begin(), workspace.counts.size(), workspace.cursors.begin());

    for (std::size_t i = 0; i < routing.expert_ids.size(); ++i) {
        for (std::size_t j = 0; j < 2; ++j) {
            const std::size_t expert_id = routing.expert_ids[i][j];
            const float weight = routing.weights[i][j];
            const std::size_t pos = workspace.cursors[expert_id];

            workspace.assignments[pos] = TokenAssignment{i, weight};
            workspace.cursors[expert_id]++;
        }
    }
}

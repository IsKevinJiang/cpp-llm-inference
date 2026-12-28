#pragma once

#include "expert.hpp"
#include "router.hpp"
#include "tensor.hpp"
#include "tensor_input.hpp"
#include "tensor_view.hpp"

#include <algorithm>
#include <array>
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

    Tensor gather_buffer;
    std::array<std::size_t, 2> gather_shape;

    DispatchWorkspace(std::size_t max_tokens, std::size_t num_experts, std::size_t hidden_dim = 0)
    : gather_buffer({max_tokens, hidden_dim}), gather_shape({0,hidden_dim}) {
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

inline std::span<const TokenAssignment> expert_assignments(
    const DispatchWorkspace& workspace, std::size_t expert_id, std::size_t num_tokens) {
    const auto num_experts = workspace.counts.size();
    if (num_experts < 2 || workspace.offsets.size() != num_experts + 1) {
        throw std::invalid_argument("dispatch requires consistent expert counts and offsets");
    }
    if (expert_id >= num_experts) {
        throw std::out_of_range("dispatch expert ID is outside the workspace");
    }
    // A top-2 plan has exactly two active assignments per input row.
    if (num_tokens > workspace.assignments.size() / 2 || workspace.offsets.front() != 0 ||
        workspace.offsets.back() != 2 * num_tokens) {
        throw std::invalid_argument("dispatch plan does not match the token count");
    }

    const auto start = workspace.offsets[expert_id];
    const auto end = workspace.offsets[expert_id + 1];
    if (start > end || end > workspace.offsets.back() || end - start != workspace.counts[expert_id]) {
        throw std::invalid_argument("inconsistent assignment range for the selected expert");
    }
    if (end - start > num_tokens) {
        throw std::invalid_argument("an expert cannot have more assignments than tokens");
    }
    return std::span<const TokenAssignment>(workspace.assignments).subspan(start, end - start);
}

inline void validate_gather(const TensorInput auto& input, std::size_t expert_id,
                            const DispatchWorkspace& workspace) {
    const auto [num_tokens, hidden_dim] = expert_detail::matrix_shape(input, "gather input");
    const auto [capacity, width] = expert_detail::matrix_shape(workspace.gather_buffer, "gather buffer");
    if (hidden_dim == 0 || width != hidden_dim) {
        throw std::invalid_argument("gather input and buffer must have the same positive hidden dimension");
    }
    if (tensor_detail::overlaps(input.values(), workspace.gather_buffer.values())) {
        throw std::invalid_argument("gather input must not overlap the gather buffer");
    }

    const auto assignments = expert_assignments(workspace, expert_id, num_tokens);
    if (assignments.size() > capacity) {
        throw std::invalid_argument("too many assignments for the gather buffer");
    }
    for (const auto& assignment : assignments) {
        if (assignment.token_index >= num_tokens) {
            throw std::out_of_range("gather token index is outside the input");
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

inline TensorView gather_tokens(const TensorInput auto& input, std::size_t expert_id, DispatchWorkspace& workspace) {
    dispatch_detail::validate_gather(input, expert_id, workspace);

    const std::size_t start = workspace.offsets[expert_id];
    const std::size_t end = workspace.offsets[expert_id + 1];
    const std::size_t count = end - start;
    const std::size_t hidden_dim = input.get_shape().back();

    for (std::size_t i = 0; i < count; ++i) {
        TokenAssignment token_assignment = workspace.assignments[start+i];
        std::size_t src_offset = token_assignment.token_index * hidden_dim;
        std::size_t dst_offset = i * hidden_dim;

        std::copy_n(input.values().begin() + src_offset, hidden_dim, workspace.gather_buffer.values().begin() + dst_offset);
    }

    workspace.gather_shape = {count, hidden_dim};
    const auto gathered_values = workspace.gather_buffer.values().first(count * hidden_dim);
    return TensorView(workspace.gather_shape, gathered_values);
}

inline void weighted_scatter_add(const TensorInput auto& expert_output, std::size_t expert_id, const DispatchWorkspace& workspace, TensorOutput auto& output) {
    const auto [num_tokens, hidden_dim] = expert_detail::matrix_shape(output, "scatter output");
    const auto assignments = dispatch_detail::expert_assignments(workspace, expert_id, num_tokens);
    const auto expert_shape = expert_detail::matrix_shape(expert_output, "expert output");
    if (hidden_dim == 0 || expert_shape != std::array{assignments.size(), hidden_dim}) {
        throw std::invalid_argument("expert output must have one row per assignment and match the hidden width");
    }

    const std::span<const float> expert_values = expert_output.values();
    auto output_values = output.values();
    if (tensor_detail::overlaps(expert_values, output_values)) {
        throw std::invalid_argument("scatter output must not overlap expert output");
    }

    for (const auto& [token_index, weight] : assignments) {
        if (token_index >= num_tokens) {
            throw std::out_of_range("scatter token index is outside the output");
        }
        if (!std::isfinite(weight) || weight < 0.0f || weight > 1.0f) {
            throw std::invalid_argument("scatter weights must be finite and in [0, 1]");
        }
    }

    for (std::size_t i = 0; i < assignments.size(); ++i) {
        const auto& [token_index, weight] = assignments[i];
        const std::size_t src_offset = i * hidden_dim;
        const std::size_t dst_offset = token_index * hidden_dim;
        for (std::size_t j = 0; j < hidden_dim; ++j) {
            output_values[dst_offset + j] += weight * expert_values[src_offset + j];
        }
    }
}

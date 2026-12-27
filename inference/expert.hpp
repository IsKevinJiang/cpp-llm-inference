#pragma once

#include "linear.hpp"
#include "swiglu.hpp"
#include "tensor.hpp"
#include "tensor_input.hpp"
#include "tensor_view.hpp"

#include <array>
#include <cstddef>
#include <span>
#include <stdexcept>
#include <string>

struct ExpertWeights {
    TensorView gate_proj;
    TensorView up_proj;
    TensorView down_proj;
};

struct ExpertWorkspace {
    Tensor gate;
    Tensor up;
    Tensor activated;

    ExpertWorkspace(std::size_t num_tokens, std::size_t intermediate_dim)
        : gate({num_tokens, intermediate_dim}),
          up({num_tokens, intermediate_dim}),
          activated({num_tokens, intermediate_dim}) {}
};

namespace expert_detail {

inline std::array<std::size_t, 2> matrix_shape(const TensorInput auto& matrix, const char* name) {
    const auto shape = matrix.get_shape();
    if (shape.size() != 2) {
        throw std::invalid_argument(std::string(name) + " must be two-dimensional");
    }
    if (!linear_detail::matches_storage(shape[0], shape[1], matrix.size())) {
        throw std::invalid_argument(std::string(name) + " shape does not match its storage");
    }
    return {shape[0], shape[1]};
}

inline void validate(const TensorInput auto& input, const ExpertWeights& weights,
                     const ExpertWorkspace& workspace, const Tensor& output) {
    const auto input_shape = matrix_shape(input, "expert input");
    const auto gate_shape = matrix_shape(weights.gate_proj, "gate projection");
    const auto [num_tokens, hidden_dim] = input_shape;
    const auto intermediate_dim = gate_shape[0];
    if (hidden_dim == 0 || intermediate_dim == 0) {
        throw std::invalid_argument("expert hidden and intermediate dimensions must be positive");
    }
    if (gate_shape[1] != hidden_dim || matrix_shape(weights.up_proj, "up projection") != gate_shape) {
        throw std::invalid_argument("gate and up weights must have shape [intermediate, hidden]");
    }
    if (matrix_shape(weights.down_proj, "down projection") != std::array{hidden_dim, intermediate_dim}) {
        throw std::invalid_argument("down weights must have shape [hidden, intermediate]");
    }
    if (matrix_shape(output, "expert output") != input_shape) {
        throw std::invalid_argument("expert output shape must match the input");
    }

    const std::array scratch_shape{num_tokens, intermediate_dim};
    if (matrix_shape(workspace.gate, "gate buffer") != scratch_shape ||
        matrix_shape(workspace.up, "up buffer") != scratch_shape ||
        matrix_shape(workspace.activated, "activation buffer") != scratch_shape) {
        throw std::invalid_argument("expert workspace buffers must have shape [tokens, intermediate]");
    }

    const std::span<const float> sources[] = {
        input.values(), weights.gate_proj.values(), weights.up_proj.values(), weights.down_proj.values()
    };
    for (const auto source : sources) {
        if (tensor_detail::overlaps(source, workspace.gate.values()) ||
            tensor_detail::overlaps(source, workspace.up.values()) ||
            tensor_detail::overlaps(source, workspace.activated.values()) ||
            tensor_detail::overlaps(source, output.values())) {
            throw std::invalid_argument("expert workspace and output must not overlap input or weights");
        }
    }
    if (&output == &workspace.gate || &output == &workspace.up || &output == &workspace.activated) {
        throw std::invalid_argument("expert output must be separate from the workspace");
    }
}

}

inline void expert_forward(const TensorInput auto& input, const ExpertWeights& weights,
                           ExpertWorkspace& workspace, Tensor& output) {
    expert_detail::validate(input, weights, workspace, output);

    linear(input, weights.gate_proj, workspace.gate);
    linear(input, weights.up_proj, workspace.up);
    swiglu(workspace.gate, workspace.up, workspace.activated);
    linear(workspace.activated, weights.down_proj, output);
}

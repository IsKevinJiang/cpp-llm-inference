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

    ExpertWorkspace(std::size_t max_tokens, std::size_t intermediate_dim)
        : gate({max_tokens, intermediate_dim}),
          up({max_tokens, intermediate_dim}),
          activated({max_tokens, intermediate_dim}) {}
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
                     const ExpertWorkspace& workspace, const TensorOutput auto& output) {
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

    const auto validate_buffer = [&](const Tensor& buffer, const char* name) {
        const auto [capacity, width] = matrix_shape(buffer, name);
        if (capacity < num_tokens || width != intermediate_dim) {
            throw std::invalid_argument(std::string(name) + " has too few rows or the wrong intermediate width");
        }
        if (tensor_detail::overlaps(output.values(), buffer.values())) {
            throw std::invalid_argument(std::string("expert output must not overlap the ") + name);
        }
    };
    validate_buffer(workspace.gate, "gate buffer");
    validate_buffer(workspace.up, "up buffer");
    validate_buffer(workspace.activated, "activation buffer");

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
}

}

inline void expert_forward(const TensorInput auto& input, const ExpertWeights& weights,
                           ExpertWorkspace& workspace, TensorOutput auto& output) {
    expert_detail::validate(input, weights, workspace, output);

    const std::size_t num_tokens = input.get_shape()[0];
    const std::size_t intermediate_dim = weights.gate_proj.get_shape()[0];
    const std::array<std::size_t, 2> active_shape{num_tokens, intermediate_dim};
    const std::size_t active_elements = num_tokens * intermediate_dim;

    MutableTensorView gate_view(active_shape, workspace.gate.values().first(active_elements));
    MutableTensorView up_view(active_shape, workspace.up.values().first(active_elements));
    MutableTensorView activated_view(active_shape, workspace.activated.values().first(active_elements));

    linear(input, weights.gate_proj, gate_view);
    linear(input, weights.up_proj, up_view);
    swiglu(gate_view, up_view, activated_view);
    linear(activated_view, weights.down_proj, output);
}

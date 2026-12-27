#pragma once

#include "linear.hpp"
#include "swiglu.hpp"
#include "tensor.hpp"
#include "tensor_input.hpp"
#include "tensor_view.hpp"

#include <algorithm>
#include <cstddef>
#include <stdexcept>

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

inline void expert_forward(const TensorInput auto& input, const ExpertWeights& weights, ExpertWorkspace& workspace, Tensor& output) {
    std::span<const std::size_t> input_shape = input.get_shape();

    const std::size_t num_tokens = input_shape[0];
    const std::size_t hidden_dim = input_shape[1];
    const std::size_t intermediate_dim = weights.gate_proj.get_shape()[0];

    linear(input, weights.gate_proj, workspace.gate);
    linear(input, weights.up_proj, workspace.up);
    swiglu(workspace.gate, workspace.up, workspace.activated);
    linear(workspace.activated, weights.down_proj, output);
}

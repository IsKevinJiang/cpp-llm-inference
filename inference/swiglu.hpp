#pragma once

#include "tensor_input.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>

inline void swiglu(const TensorInput auto& gate, const TensorInput auto& up, TensorOutput auto& output) {
    const auto shape = output.get_shape();
    if (!std::ranges::equal(gate.get_shape(), shape) || !std::ranges::equal(up.get_shape(), shape)) {
        throw std::invalid_argument("SwiGLU gate, up, and output must have identical shapes");
    }

    const auto gate_values = gate.values();
    const auto up_values = up.values();
    auto output_values = output.values();
    if (gate_values.size() != output_values.size() || up_values.size() != output_values.size()) {
        throw std::invalid_argument("SwiGLU input storage must match the output element count");
    }
    if (tensor_detail::overlaps(gate_values, output_values) ||
        tensor_detail::overlaps(up_values, output_values)) {
        throw std::invalid_argument("SwiGLU output must not overlap either input");
    }

    for (std::size_t i = 0; i < output_values.size(); ++i) {
        const float g = gate_values[i];
        const float exp_term = std::exp(-std::abs(g));
        const float silu = (g < 0.0f ? g * exp_term : g) / (1.0f + exp_term);
        output_values[i] = silu * up_values[i];
    }
}

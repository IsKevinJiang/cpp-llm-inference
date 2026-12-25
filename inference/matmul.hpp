#pragma once

#include <tensor.hpp>
#include <stdexcept>
#include <cstddef>

inline void matmul(const Tensor& A, const Tensor& B, Tensor& output) {
    const auto A_shape = A.get_shape();
    const auto B_shape = B.get_shape();
    const auto output_shape = output.get_shape();

    if (A_shape.size() != 2 || B_shape.size() != 2 || output_shape.size() != 2) {
        throw std::invalid_argument("matmul requires two-dimensional inputs and output");
    }

    const std::size_t M = A_shape[0];
    const std::size_t K = A_shape[1];
    const std::size_t N = B_shape[1];

    if (K != B_shape[0]) {
        throw std::invalid_argument("matmul requires A's column count to match B's row count");
    }
    if (output_shape[0] != M || output_shape[1] != N) {
        throw std::invalid_argument("matmul output must have A's row count and B's column count");
    }
    if (&output == &A || &output == &B) {
        throw std::invalid_argument("matmul output must be a separate tensor from both inputs");
    }

    auto a = A.values();
    auto b = B.values();
    auto out = output.values();

    for (std::size_t i = 0; i < M; i++) {
        for (std::size_t j = 0; j < N; j++){
            float curr = 0.0f;

            for (std::size_t k = 0; k < K; k++) {
                curr += a[i * K + k] * b[k * N + j];
            }

            out[i * N + j] = curr;
        }
    }
}

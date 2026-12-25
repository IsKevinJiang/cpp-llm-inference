#pragma once

#include "tensor.hpp"

#include <algorithm>
#include <cstddef>
#include <stdexcept>

namespace matmul_detail {

struct Dimensions {
    std::size_t M, K, N;
};

inline Dimensions validate(const Tensor& A, const Tensor& B, const Tensor& output) {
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

    return {M, K, N};
}

}  // namespace matmul_detail

inline void matmul(const Tensor& A, const Tensor& B, Tensor& output) {
    const auto [M, K, N] = matmul_detail::validate(A, B, output);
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

inline void matmul_ikj(const Tensor& A, const Tensor& B, Tensor& output) {
    const auto [M, K, N] = matmul_detail::validate(A, B, output);
    const auto a = A.values();
    const auto b = B.values();
    auto out = output.values();

    std::ranges::fill(out, 0.0f);
    for (std::size_t i = 0; i < M; ++i) {
        for (std::size_t k = 0; k < K; ++k) {
            const float a_ik = a[i * K + k];
            for (std::size_t j = 0; j < N; ++j) {
                out[i * N + j] += a_ik * b[k * N + j];
            }
        }
    }
}

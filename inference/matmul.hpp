#pragma once

#include "tensor_input.hpp"

#include <algorithm>
#include <cstddef>
#include <stdexcept>

namespace matmul_detail {

struct Dimensions {
    std::size_t M, K, N;
};

inline void validate_input(const Tensor& matrix, const Tensor& output) {
    if (&matrix == &output) {
        throw std::invalid_argument("matmul output must be a separate tensor from both inputs");
    }
}

inline void validate_input(const TensorView& matrix, const Tensor& output) {
    if (tensor_detail::overlaps(matrix.values(), output.values())) {
        throw std::invalid_argument("matmul output must not overlap an input view");
    }
    const auto shape = matrix.get_shape();
    const auto rows = shape[0];
    const auto cols = shape[1];
    // Check the product without letting untrusted dimensions wrap around.
    if ((rows != 0 && cols > matrix.size() / rows) || rows * cols != matrix.size()) {
        throw std::invalid_argument("Matrix view shape does not match its storage");
    }
}

inline Dimensions validate(const TensorInput auto& A, const TensorInput auto& B,
                           const Tensor& output) {
    const auto A_shape = A.get_shape();
    const auto B_shape = B.get_shape();
    const auto output_shape = output.get_shape();

    if (A_shape.size() != 2 || B_shape.size() != 2 || output_shape.size() != 2) {
        throw std::invalid_argument("matmul requires two-dimensional inputs and output");
    }

    validate_input(A, output);
    validate_input(B, output);

    const std::size_t M = A_shape[0];
    const std::size_t K = A_shape[1];
    const std::size_t N = B_shape[1];

    if (K != B_shape[0]) {
        throw std::invalid_argument("matmul requires A's column count to match B's row count");
    }
    if (output_shape[0] != M || output_shape[1] != N) {
        throw std::invalid_argument("matmul output must have A's row count and B's column count");
    }

    return {M, K, N};
}

}  // namespace matmul_detail

inline void matmul(const TensorInput auto& A, const TensorInput auto& B, Tensor& output) {
    const auto [M, K, N] = matmul_detail::validate(A, B, output);
    auto a = A.values();
    auto b = B.values();
    auto out = output.values();
    if (out.empty()) {
        return;
    }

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

inline void matmul_ikj(const TensorInput auto& A, const TensorInput auto& B, Tensor& output) {
    const auto [M, K, N] = matmul_detail::validate(A, B, output);
    const auto a = A.values();
    const auto b = B.values();
    auto out = output.values();

    std::ranges::fill(out, 0.0f);
    if (out.empty() || K == 0) {
        return;
    }
    for (std::size_t i = 0; i < M; ++i) {
        for (std::size_t k = 0; k < K; ++k) {
            const float a_ik = a[i * K + k];
            for (std::size_t j = 0; j < N; ++j) {
                out[i * N + j] += a_ik * b[k * N + j];
            }
        }
    }
}

inline void matmul_blocked(const TensorInput auto& A, const TensorInput auto& B, Tensor& output,
                           std::size_t block_size = 32) {
    const auto [M, K, N] = matmul_detail::validate(A, B, output);
    if (block_size == 0) {
        throw std::invalid_argument("matmul block size must be positive");
    }

    const auto a = A.values();
    const auto b = B.values();
    auto out = output.values();

    std::ranges::fill(out, 0.0f);
    if (out.empty() || K == 0) {
        return;
    }

    for (std::size_t ii = 0; ii < M; ii += block_size) {
        const std::size_t i_end = std::min(ii + block_size, M);
        for (std::size_t kk = 0; kk < K; kk += block_size) {
            const std::size_t k_end = std::min(kk + block_size, K);
            for (std::size_t jj = 0; jj < N; jj += block_size) {
                const std::size_t j_end = std::min(jj + block_size, N);

                for (std::size_t i = ii; i < i_end; ++i) {
                    for (std::size_t k = kk; k < k_end; ++k) {
                        const float a_ik = a[i * K + k];
                        for (std::size_t j = jj; j < j_end; ++j) {
                            out[i * N + j] += a_ik * b[k * N + j];
                        }
                    }
                }
            }
        }
    }
}

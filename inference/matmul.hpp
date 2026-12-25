#pragma once

#include <tensor.hpp>
#include <stdexcept>
#include <cstddef>

inline void matmul(const Tensor& A, const Tensor& B, Tensor& output) {
    const auto A_shape = A.get_shape();
    const auto B_shape = B.get_shape();
    std::size_t M = A_shape[0];
    std::size_t K = A_shape[1];
    std::size_t N = B_shape[1];


}

#include "matmul.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <initializer_list>
#include <stdexcept>

namespace {

Tensor matrix(std::size_t rows, std::size_t cols, std::initializer_list<float> values) {
    Tensor result({rows, cols});
    if (values.size() != result.size()) {
        throw std::logic_error("Test matrix has the wrong number of values");
    }
    std::ranges::copy(values, result.values().begin());
    return result;
}

void expect_values(const Tensor& result, std::initializer_list<float> expected) {
    ASSERT_EQ(result.size(), expected.size());
    std::size_t i = 0;
    for (float value : expected) {
        EXPECT_FLOAT_EQ(result.values()[i], value) << "Flat index " << i;
        ++i;
    }
}

using MatmulFunction = void (*)(const Tensor&, const Tensor&, Tensor&);

class MatmulTest : public ::testing::TestWithParam<MatmulFunction> {
protected:
    const MatmulFunction multiply = GetParam();

    void expect_rejected(const Tensor& a, const Tensor& b, Tensor& output) {
        const Tensor before = output;
        EXPECT_THROW(multiply(a, b, output), std::invalid_argument);
        EXPECT_TRUE(std::ranges::equal(output.get_shape(), before.get_shape()));
        EXPECT_TRUE(std::ranges::equal(output.values(), before.values()));
    }
};

void multiply_blocked(const Tensor& a, const Tensor& b, Tensor& output) {
    matmul_blocked(a, b, output);
}

constexpr MatmulFunction ijk = matmul;
constexpr MatmulFunction ikj = matmul_ikj;

INSTANTIATE_TEST_SUITE_P(LoopOrder, MatmulTest, ::testing::Values(ijk, ikj, multiply_blocked),
                         [](const auto& info) {
                             if (info.param == ijk) return "IJK";
                             if (info.param == ikj) return "IKJ";
                             return "BlockedIKJ";
                         });

TEST_P(MatmulTest, MultipliesRectangularMatricesWithMoreColumnsThanInnerTerms) {
    // All three dimensions differ so swapping any two loop bounds is visible.
    const auto a = matrix(2, 3, {1, 2, 3,
                                4, 5, 6});
    const auto b = matrix(3, 4, {1,  2,  3,  4,
                                5,  6,  7,  8,
                                9, 10, 11, 12});
    Tensor output({2, 4});

    multiply(a, b, output);

    expect_values(output, {38, 44,  50,  56,
                           83, 98, 113, 128});
}

TEST_P(MatmulTest, MatchesPyTorchForSignedFractionalInputs) {
    const auto a = matrix(3, 5, {0.1f,   -2, 3.25f, 0.125f, -0.3f,
                                2.75f, 1.1f, -0.5f,      0,  1.2f,
                                -1.5f, 0.4f,     2,  -3.2f,  0.5f});
    const auto b = matrix(5, 2, {1.5f,  -0.3f,
                                2.25f, 0.625f,
                                   -1,  1.75f,
                                 0.7f,  -0.2f,
                                 0.5f,   3.1f});
    Tensor output({3, 2});

    multiply(a, b, output);

    // CPU float32 reference from torch.mm(a, b). Reduction order can vary.
    const float expected[] = {-7.6624999f,  3.45250034f,
                               7.69999981f, 2.70749998f,
                              -5.34000015f, 6.39000034f};
    for (std::size_t i = 0; i < output.size(); ++i) {
        const float tolerance = 1e-6f + 1e-5f * std::abs(expected[i]);
        EXPECT_NEAR(output.values()[i], expected[i], tolerance) << "Flat index " << i;
    }
}

TEST_P(MatmulTest, MultipliesOneByOneMatrices) {
    Tensor output({1, 1});

    multiply(matrix(1, 1, {-3}), matrix(1, 1, {0.5f}), output);

    expect_values(output, {-1.5f});
}

TEST_P(MatmulTest, ComputesDotProduct) {
    const auto row = matrix(1, 3, {2, -1, 4});
    const auto column = matrix(3, 1, {3, 2, -2});
    Tensor output({1, 1});

    multiply(row, column, output);

    expect_values(output, {-4});
}

TEST_P(MatmulTest, ComputesOuterProduct) {
    const auto column = matrix(2, 1, {2, -3});
    const auto row = matrix(1, 3, {4, 0, -1});
    Tensor output({2, 3});

    multiply(column, row, output);

    expect_values(output, {8, 0, -2, -12, 0, 3});
}

TEST_P(MatmulTest, ProjectsOneTokenAcrossMultipleColumns) {
    const auto token = matrix(1, 3, {1, -2, 3});
    const auto weights = matrix(3, 2, {2, 1, -1, 0, 4, 2});
    Tensor output({1, 2});

    multiply(token, weights, output);

    expect_values(output, {16, 7});
}

TEST_P(MatmulTest, ComputesOneDotProductPerRowForColumnVector) {
    const auto a = matrix(3, 2, {1, 2, 3, 4, 5, 6});
    const auto column = matrix(2, 1, {2, -1});
    Tensor output({3, 1});

    multiply(a, column, output);

    expect_values(output, {0, 2, 4});
}

TEST_P(MatmulTest, IdentityWorksOnEitherSideOfRectangularMatrix) {
    const auto a = matrix(2, 3, {1, -2, 3, 4, 0, 6});
    const auto left = matrix(2, 2, {1, 0, 0, 1});
    const auto right = matrix(3, 3, {1, 0, 0, 0, 1, 0, 0, 0, 1});
    Tensor output({2, 3});

    multiply(left, a, output);
    expect_values(output, {1, -2, 3, 4, 0, 6});

    std::ranges::fill(output.values(), 99.0f);
    multiply(a, right, output);
    expect_values(output, {1, -2, 3, 4, 0, 6});
}

TEST_P(MatmulTest, OverwritesReusedOutputAndPreservesInputs) {
    const auto a = matrix(2, 2, {1, 2, 3, 4});
    const auto b = matrix(2, 2, {0, 1, -1, 0});
    Tensor output({2, 2});

    multiply(a, b, output);
    expect_values(output, {-2, 1, -4, 3});
    multiply(b, a, output);
    expect_values(output, {3, 4, -1, -2});

    expect_values(a, {1, 2, 3, 4});
    expect_values(b, {0, 1, -1, 0});
}

TEST_P(MatmulTest, ZeroMatrixClearsPreviousOutputOnEitherSide) {
    const auto a = matrix(2, 2, {1, -1, 3, 4});
    const Tensor zero({2, 2});
    Tensor output({2, 2});

    std::ranges::fill(output.values(), 42.0f);
    multiply(zero, a, output);
    expect_values(output, {0, 0, 0, 0});

    std::ranges::fill(output.values(), 42.0f);
    multiply(a, zero, output);
    expect_values(output, {0, 0, 0, 0});
}

TEST_P(MatmulTest, AllowsSameTensorAsBothInputs) {
    const auto a = matrix(2, 2, {1, 2, 3, 4});
    Tensor output({2, 2});

    multiply(a, a, output);

    expect_values(output, {7, 10, 15, 22});
}

TEST_P(MatmulTest, ProjectsTwoTokensFrom512To1536Features) {
    constexpr std::size_t hidden = 512;
    constexpr std::size_t features = 1536;
    Tensor tokens({2, hidden});
    Tensor weights({hidden, features});
    Tensor output({2, features});

    // Select opposite ends of the shared dimension to check both row strides.
    tokens.values()[0] = 1;
    tokens.values()[2 * hidden - 1] = -2;
    for (std::size_t j = 0; j < features; ++j) {
        weights.values()[j] = static_cast<float>(j + 1);
        weights.values()[(hidden - 1) * features + j] = static_cast<float>(features - j);
    }

    multiply(tokens, weights, output);

    for (std::size_t j = 0; j < features; ++j) {
        ASSERT_FLOAT_EQ(output.values()[j], static_cast<float>(j + 1)) << "Column " << j;
        ASSERT_FLOAT_EQ(output.values()[features + j], -2.0f * (features - j)) << "Column " << j;
    }
}

TEST_P(MatmulTest, ZeroInnerDimensionWritesZeroForEveryDotProduct) {
    const Tensor a({2, 0});
    const Tensor b({0, 3});
    Tensor output({2, 3});
    std::ranges::fill(output.values(), 42.0f);

    multiply(a, b, output);

    expect_values(output, {0, 0, 0, 0, 0, 0});
}

TEST_P(MatmulTest, ZeroRowsProducesEmptyOutput) {
    Tensor output({0, 4});

    EXPECT_NO_THROW(multiply(Tensor({0, 3}), Tensor({3, 4}), output));
    EXPECT_TRUE(output.values().empty());
}

TEST_P(MatmulTest, ZeroColumnsProducesEmptyOutput) {
    Tensor output({2, 0});

    EXPECT_NO_THROW(multiply(Tensor({2, 3}), Tensor({3, 0}), output));
    EXPECT_TRUE(output.values().empty());
}

TEST_P(MatmulTest, RejectsNonMatrixLeftInput) {
    const Tensor b({3, 4});
    Tensor output({2, 4});
    std::ranges::fill(output.values(), 7.0f);

    expect_rejected(Tensor({}), b, output);
    expect_rejected(Tensor({6}), b, output);
    expect_rejected(Tensor({2, 3, 1}), b, output);
}

TEST_P(MatmulTest, RejectsNonMatrixRightInput) {
    const Tensor a({2, 3});
    Tensor output({2, 4});
    std::ranges::fill(output.values(), 7.0f);

    expect_rejected(a, Tensor({}), output);
    expect_rejected(a, Tensor({12}), output);
    expect_rejected(a, Tensor({3, 4, 1}), output);
}

TEST_P(MatmulTest, RejectsNonMatrixOutput) {
    const Tensor a({2, 3});
    const Tensor b({3, 4});
    Tensor scalar({});
    Tensor vector({8});
    Tensor rankThree({2, 4, 1});

    expect_rejected(a, b, scalar);
    expect_rejected(a, b, vector);
    expect_rejected(a, b, rankThree);
}

TEST_P(MatmulTest, RejectsMismatchedInnerDimensions) {
    const Tensor a({2, 3});
    Tensor output({2, 4});
    std::ranges::fill(output.values(), 7.0f);

    expect_rejected(a, Tensor({2, 4}), output);
    expect_rejected(a, Tensor({4, 4}), output);
}

TEST_P(MatmulTest, RejectsWrongOutputShapeEvenWithSameElementCount) {
    const Tensor a({2, 3});
    const Tensor b({3, 4});
    Tensor wrongRows({3, 4});
    Tensor wrongColumns({2, 5});
    Tensor transposed({4, 2});

    expect_rejected(a, b, wrongRows);
    expect_rejected(a, b, wrongColumns);
    expect_rejected(a, b, transposed);
}

TEST_P(MatmulTest, RejectsOutputAliasingEitherInputBeforeWriting) {
    auto a = matrix(2, 2, {1, 2, 3, 4});
    auto b = matrix(2, 2, {5, 6, 7, 8});

    expect_rejected(a, b, a);
    expect_rejected(a, b, b);
    expect_rejected(a, a, a);
}

TEST_P(MatmulTest, ChecksInnerDimensionsEvenWithNoOutputRows) {
    Tensor output({0, 4});

    expect_rejected(Tensor({0, 3}), Tensor({2, 4}), output);
}

TEST(MatmulBlocked, HandlesPartialTilesAndReusedOutput) {
    Tensor a({35, 37});
    Tensor b({37, 41});
    Tensor expected({35, 41});
    Tensor output({35, 41});
    for (std::size_t i = 0; i < a.size(); ++i) {
        a.values()[i] = static_cast<int>(i % 11) - 5;
    }
    for (std::size_t i = 0; i < b.size(); ++i) {
        b.values()[i] = static_cast<int>(i % 7) - 3;
    }

    matmul(a, b, expected);
    for (std::size_t block_size : {1, 3, 8, 16, 32, 64, 128, 256}) {
        SCOPED_TRACE(block_size);
        std::ranges::fill(output.values(), 42.0f);
        matmul_blocked(a, b, output, block_size);
        EXPECT_TRUE(std::ranges::equal(output.values(), expected.values()));
    }
}

TEST(MatmulBlocked, RejectsZeroBlockSizeBeforeWriting) {
    const Tensor a({2, 3});
    const Tensor b({3, 2});
    auto output = matrix(2, 2, {1, 2, 3, 4});

    EXPECT_THROW(matmul_blocked(a, b, output, 0), std::invalid_argument);
    expect_values(output, {1, 2, 3, 4});
}

TEST(MatmulViews, SupportsTwoViewsAndMixedInputs) {
    const auto a = matrix(2, 3, {1, 2, 3, 4, 5, 6});
    const auto b = matrix(3, 2, {2, 0, 0, 1, -1, 3});
    const TensorView left(a.get_shape(), a.values());
    const TensorView right(b.get_shape(), b.values());
    Tensor out({2, 2});

    matmul(left, right, out);
    expect_values(out, {-1, 11, 2, 23});
    matmul_ikj(left, b, out);
    expect_values(out, {-1, 11, 2, 23});
    matmul_blocked(left, right, out, 2);
    expect_values(out, {-1, 11, 2, 23});
}

TEST(MatmulViews, RejectsPartialOverlapBeforeClearingOutput) {
    const auto a = matrix(2, 1, {2, 3});
    auto out = matrix(2, 2, {1, 2, 3, 4});
    const std::size_t shape[] = {1, 2};
    const TensorView weights(shape, out.values().subspan(1, 2));

    EXPECT_THROW(matmul(a, weights, out), std::invalid_argument);
    EXPECT_THROW(matmul_ikj(a, weights, out), std::invalid_argument);
    EXPECT_THROW(matmul_blocked(a, weights, out), std::invalid_argument);
    expect_values(out, {1, 2, 3, 4});
}

TEST(MatmulViews, RejectsShortInputStorageOnEitherSide) {
    const auto a = matrix(2, 2, {1, 2, 3, 4});
    const TensorView short_view(a.get_shape(), a.values().first(3));
    auto out = matrix(2, 2, {7, 7, 7, 7});

    EXPECT_THROW(matmul(short_view, a, out), std::invalid_argument);
    EXPECT_THROW(matmul_ikj(a, short_view, out), std::invalid_argument);
    expect_values(out, {7, 7, 7, 7});
}

}  // namespace

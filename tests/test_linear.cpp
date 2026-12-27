#include "linear.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <initializer_list>
#include <limits>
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

void expect_rejected(const TensorInput auto& input, const TensorInput auto& weights, Tensor& output) {
    const Tensor before = output;
    EXPECT_THROW(linear(input, weights, output), std::invalid_argument);
    EXPECT_TRUE(std::ranges::equal(output.get_shape(), before.get_shape()));
    EXPECT_TRUE(std::ranges::equal(output.values(), before.values()));
}

TEST(LinearTest, AdvancesByInputFeaturesBetweenWeightRows) {
    const auto input = matrix(1, 3, {2, 3, 4});
    const auto weights = matrix(2, 3, {1, 2, 3,
                                       4, 5, 6});
    Tensor output({1, 2});

    linear(input, weights, output);

    // A stride of N instead of K would start the second dot product at 3 and give 38.
    expect_values(output, {20, 47});
}

TEST(LinearTest, ExpandsFeaturesForMultipleTokens) {
    const auto input = matrix(2, 3, {1, 2, 3,
                                     4, 5, 6});
    const auto weights = matrix(4, 3, { 1,  2,  3,
                                        4,  5,  6,
                                        7,  8,  9,
                                       10, 11, 12});
    Tensor output({2, 4});

    linear(input, weights, output);

    expect_values(output, {14, 32,  50,  68,
                           32, 77, 122, 167});
}

TEST(LinearTest, MatchesPyTorchForSignedFractionalInputs) {
    const auto input = matrix(3, 5, {0.1f,  -2, 3.25f, 0.125f, -0.3f,
                                    2.75f, 1.1f, -0.5f,      0,  1.2f,
                                    -1.5f, 0.4f,     2,  -3.2f,  0.5f});
    const auto weights = matrix(2, 5, { 1.5f,  2.25f,    -1,  0.7f, 0.5f,
                                       -0.3f, 0.625f, 1.75f, -0.2f, 3.1f});
    Tensor output({3, 2});

    linear(input, weights, output);

    // CPU float32 reference from torch.nn.functional.linear(input, weights).
    const float expected[] = {-7.66249990f, 3.45250010f,
                               7.69999981f, 2.70749998f,
                              -5.34000015f, 6.39000034f};
    for (std::size_t i = 0; i < output.size(); ++i) {
        const float tolerance = 1e-6f + 1e-5f * std::abs(expected[i]);
        EXPECT_NEAR(output.values()[i], expected[i], tolerance) << "Flat index " << i;
    }
}

TEST(LinearTest, ComputesOneOutputFeaturePerToken) {
    const auto input = matrix(3, 2, {1, 2, 3, 4, 5, 6});
    const auto weights = matrix(1, 2, {2, -1});
    Tensor output({3, 1});

    linear(input, weights, output);

    expect_values(output, {0, 2, 4});
}

TEST(LinearTest, ProjectsASingleInputFeature) {
    const auto input = matrix(2, 1, {2, -3});
    const auto weights = matrix(3, 1, {4, 0, -1});
    Tensor output({2, 3});

    linear(input, weights, output);

    expect_values(output, {8, 0, -2, -12, 0, 3});
}

TEST(LinearTest, OverwritesReusedOutputAndPreservesInputs) {
    const auto input = matrix(2, 2, {1, 2, 3, 4});
    const auto weights = matrix(2, 2, {0, 1, -1, 0});
    auto output = matrix(2, 2, {7, 7, 7, 7});

    linear(input, weights, output);
    expect_values(output, {2, -1, 4, -3});
    linear(input, Tensor({2, 2}), output);
    expect_values(output, {0, 0, 0, 0});

    expect_values(input, {1, 2, 3, 4});
    expect_values(weights, {0, 1, -1, 0});
}

TEST(LinearTest, AllowsSharedReadOnlyStorage) {
    const auto input = matrix(2, 3, {1, 2, 3, 4, 5, 6});
    Tensor output({2, 2});

    linear(input, input, output);

    expect_values(output, {14, 32, 32, 77});
}

TEST(LinearTest, ProjectsTwoTokensFrom512To1536Features) {
    constexpr std::size_t hidden = 512;
    constexpr std::size_t features = 1536;
    Tensor input({2, hidden});
    Tensor weights({features, hidden});
    Tensor output({2, features});

    // Each token selects a different end of every weight row.
    input.values().front() = 1;
    input.values().back() = -2;
    for (std::size_t j = 0; j < features; ++j) {
        weights.values()[j * hidden] = static_cast<float>(j + 1);
        weights.values()[j * hidden + hidden - 1] = static_cast<float>(features - j);
    }

    linear(input, TensorView(weights.get_shape(), weights.values()), output);

    for (std::size_t j = 0; j < features; ++j) {
        ASSERT_FLOAT_EQ(output.values()[j], static_cast<float>(j + 1)) << "Column " << j;
        ASSERT_FLOAT_EQ(output.values()[features + j], -2.0f * static_cast<float>(features - j))
            << "Column " << j;
    }
}

TEST(LinearTest, ZeroInputFeaturesClearEveryOutput) {
    Tensor output({2, 3});
    std::ranges::fill(output.values(), 42.0f);

    linear(Tensor({2, 0}), Tensor({3, 0}), output);

    expect_values(output, {0, 0, 0, 0, 0, 0});
}

TEST(LinearTest, ZeroTokensProduceEmptyOutput) {
    Tensor output({0, 4});

    EXPECT_NO_THROW(linear(Tensor({0, 3}), Tensor({4, 3}), output));
    EXPECT_TRUE(output.values().empty());
}

TEST(LinearTest, ZeroOutputFeaturesProduceEmptyOutput) {
    Tensor output({2, 0});

    EXPECT_NO_THROW(linear(Tensor({2, 3}), Tensor({0, 3}), output));
    EXPECT_TRUE(output.values().empty());
}

TEST(LinearViews, SupportsMixedInputsAndTwoViews) {
    const auto input = matrix(2, 3, {1, 2, 3, 4, 5, 6});
    const auto weights = matrix(2, 3, {2, 0, -1, 0, 1, 3});
    const TensorView x(input.get_shape(), input.values());
    const TensorView w(weights.get_shape(), weights.values());
    const auto check = [](const auto& tokens, const auto& projection) {
        Tensor output({2, 2});
        linear(tokens, projection, output);
        expect_values(output, {-1, 11, 2, 23});
    };

    check(x, weights);
    check(input, w);
    check(x, w);
}

TEST(LinearValidation, RejectsNonMatrixInputsAndWeights) {
    const Tensor input({2, 3});
    const Tensor weights({4, 3});
    Tensor output({2, 4});
    std::ranges::fill(output.values(), 7.0f);

    expect_rejected(Tensor({}), weights, output);
    expect_rejected(Tensor({6}), weights, output);
    expect_rejected(Tensor({2, 3, 1}), weights, output);
    expect_rejected(input, Tensor({}), output);
    expect_rejected(input, Tensor({12}), output);
    expect_rejected(input, Tensor({4, 3, 1}), output);
}

TEST(LinearValidation, RejectsNonMatrixOutput) {
    const Tensor input({2, 3});
    const Tensor weights({4, 3});
    Tensor scalar({});
    Tensor vector({8});
    Tensor rank_three({2, 4, 1});

    expect_rejected(input, weights, scalar);
    expect_rejected(input, weights, vector);
    expect_rejected(input, weights, rank_three);
}

TEST(LinearValidation, RejectsMismatchedInputFeaturesEvenForEmptyOutput) {
    Tensor output({2, 4});
    Tensor empty({0, 4});
    std::ranges::fill(output.values(), 7.0f);

    expect_rejected(Tensor({2, 3}), Tensor({4, 2}), output);
    expect_rejected(Tensor({2, 3}), Tensor({4, 5}), output);
    expect_rejected(Tensor({0, 3}), Tensor({4, 2}), empty);
}

TEST(LinearValidation, RejectsWrongOutputShapeEvenWithSameElementCount) {
    const Tensor input({2, 3});
    const Tensor weights({4, 3});
    Tensor wrong_rows({3, 4});
    Tensor wrong_columns({2, 5});
    Tensor transposed({4, 2});

    expect_rejected(input, weights, wrong_rows);
    expect_rejected(input, weights, wrong_columns);
    expect_rejected(input, weights, transposed);
}

TEST(LinearValidation, RejectsOutputAliasingEitherOperand) {
    auto input = matrix(2, 2, {1, 2, 3, 4});
    auto weights = matrix(2, 2, {5, 6, 7, 8});

    expect_rejected(input, weights, input);
    expect_rejected(input, weights, weights);
    expect_rejected(input, input, input);
}

TEST(LinearViews, RejectsPartialOverlapWithOutputOnEitherSide) {
    auto output = matrix(2, 2, {1, 2, 3, 4});
    const auto column = matrix(2, 1, {5, 6});
    const TensorView partial(column.get_shape(), output.values().subspan(1, 2));

    expect_rejected(partial, column, output);
    expect_rejected(column, partial, output);
}

TEST(LinearViews, RejectsShortAndLongStorageOnEitherSide) {
    const Tensor operand({2, 2});
    const Tensor storage({5});
    const TensorView short_view(operand.get_shape(), storage.values().first(3));
    const TensorView long_view(operand.get_shape(), storage.values());
    auto output = matrix(2, 2, {1, 2, 3, 4});

    expect_rejected(short_view, operand, output);
    expect_rejected(operand, short_view, output);
    expect_rejected(long_view, operand, output);
    expect_rejected(operand, long_view, output);
}

TEST(LinearViews, RejectsNonemptyStorageForZeroRows) {
    const std::size_t shape[] = {0, 3};
    const float data[] = {1};
    const TensorView malformed(shape, data);
    Tensor no_tokens({0, 2});
    Tensor no_features({2, 0});

    expect_rejected(malformed, Tensor({2, 3}), no_tokens);
    expect_rejected(Tensor({2, 3}), malformed, no_features);
}

TEST(LinearViews, RejectsElementCountsThatWouldWrapToZero) {
    constexpr auto huge = std::numeric_limits<std::size_t>::max() / 2 + 1;
    const std::size_t shape[] = {2, huge};
    const TensorView malformed(shape, {});
    const Tensor empty({0, huge});
    Tensor no_tokens({0, 2});
    Tensor no_features({2, 0});

    expect_rejected(malformed, empty, no_features);
    expect_rejected(empty, malformed, no_tokens);
}

}  // namespace

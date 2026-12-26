#include "rmsnorm.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <span>
#include <stdexcept>

namespace {

void expect_close(std::span<const float> actual, std::span<const float> expected) {
    ASSERT_EQ(actual.size(), expected.size());
    for (std::size_t i = 0; i < expected.size(); ++i) {
        const float tolerance = 1e-6f + 1e-5f * std::abs(expected[i]);
        EXPECT_NEAR(actual[i], expected[i], tolerance) << "Flat index " << i;
    }
}

TEST(RMSNormRow, DividesByRootMeanSquareWithoutCentering) {
    // Mean square is 25 / 4, so the RMS is approximately 2.5.
    const float input[] = {3, -4, 0, 0};
    const float weights[] = {1, 1, 1, 1};
    float output[4]{};

    rmsnorm_row(input, weights, output);

    const float expected[] = {1.2f, -1.6f, 0, 0};
    expect_close(output, expected);
}

TEST(RMSNormRow, OverwritesOutputWithZerosForZeroInput) {
    const float input[] = {0, 0, 0};
    const float weights[] = {1, -3, 0.5f};
    float output[] = {7, 7, 7};

    rmsnorm_row(input, weights, output);

    for (float value : output) {
        EXPECT_EQ(value, 0.0f);
    }
}

TEST(RMSNormRow, AppliesOneLearnedWeightPerFeature) {
    const float input[] = {2, -2, 2, -2};
    const float weights[] = {-1, 0.5f, 0, -3};
    float output[4]{};

    rmsnorm_row(input, weights, output);

    const float expected[] = {-1, -0.5f, 0, 3};
    expect_close(output, expected);
}

TEST(RMSNormRow, AddsCustomEpsilonInsideSquareRoot) {
    const float input[] = {-1};
    const float weights[] = {3};
    float output[1]{};

    rmsnorm_row(input, weights, output, 3.0f);

    EXPECT_FLOAT_EQ(output[0], -1.5f);
}

TEST(RMSNormRow, NormalizesBeforeMultiplyingByLargeWeight) {
    // Multiplying 4 by 1e38 first would overflow float32.
    const float input[] = {4};
    const float weights[] = {1e38f};
    float output[1]{};

    rmsnorm_row(input, weights, output);

    EXPECT_TRUE(std::isfinite(output[0]));
    expect_close(output, weights);
}

TEST(RMSNormTensor, TreatsVectorAsOneRowWithDefaultEpsilon) {
    Tensor input({2});
    Tensor weights({2});
    Tensor output({2});
    input.values()[0] = 0.001f;
    input.values()[1] = -0.001f;
    weights.values()[0] = 1;
    weights.values()[1] = 2;

    rmsnorm(input, weights, output);

    // The mean square equals the default epsilon of 1e-6.
    const float expected[] = {0.707106769f, -1.41421354f};
    expect_close(output.values(), expected);
}

TEST(RMSNormTensor, NormalizesRowsIndependentlyAndReusesWeights) {
    Tensor input({3, 2});
    Tensor weights({2});
    Tensor output({3, 2});
    const float values[] = {1, 1, 0, 0, -8, 8};
    const float scales[] = {2, -0.5f};
    std::ranges::copy(values, input.values().begin());
    std::ranges::copy(scales, weights.values().begin());
    std::ranges::fill(output.values(), 99.0f);

    rmsnorm(input, weights, output);

    const float expected[] = {2, -0.5f, 0, 0, -2, -0.5f};
    expect_close(output.values(), expected);
    EXPECT_TRUE(std::ranges::equal(input.values(), values));
    EXPECT_TRUE(std::ranges::equal(weights.values(), scales));
}

TEST(RMSNormTensor, MatchesPyTorchAcrossBatchesAndTokens) {
    Tensor input({2, 2, 3});
    Tensor weights({3});
    Tensor output({2, 2, 3});
    const float values[] = {
        1, -2, 3,
        0.001f, -0.002f, 0,
        -4, 0, 1.5f,
        0.25f, 0.25f, -0.25f,
    };
    const float scales[] = {0.5f, -2, 1.25f};
    std::ranges::copy(values, input.values().begin());
    std::ranges::copy(scales, weights.values().begin());

    rmsnorm(input, weights, output, 1e-5f);

    // CPU float32 output from modelforge/normalization.py RMSNorm(3, eps=1e-5).
    const float expected[] = {
        0.231454775f, 1.8516382f, 1.73591077f,
        0.146385014f, 1.17108011f, 0,
        -0.810884178f, 0, 0.760203898f,
        0.499960005f, -1.99984002f, -1.24989998f,
    };
    expect_close(output.values(), expected);
}

TEST(RMSNormTensor, IncludesLastFeatureAtModelHiddenWidth) {
    constexpr std::size_t width = 512;
    Tensor input({2, width});
    Tensor weights({width});
    Tensor output({2, width});
    std::ranges::fill(weights.values(), 1.0f);
    input.values()[width - 1] = 32;
    input.values()[width] = -32;

    rmsnorm(input, weights, output);

    // Each row has one nonzero feature, so its mean square is 1024 / 512.
    const float magnitude = 32.0f / std::sqrt(2.0f + 1e-6f);
    EXPECT_NEAR(output.values()[width - 1], magnitude, 1e-5f);
    EXPECT_NEAR(output.values()[width], -magnitude, 1e-5f);
    EXPECT_EQ(std::ranges::count(output.values(), 0.0f), 2 * width - 2);
}

TEST(RMSNormTensor, SupportsInPlaceNormalization) {
    Tensor input({2, 2});
    Tensor weights({2});
    const float values[] = {2, -2, 5, 5};
    std::ranges::copy(values, input.values().begin());
    std::ranges::fill(weights.values(), 1.0f);

    rmsnorm(input, weights, input);

    const float expected[] = {1, -1, 1, 1};
    expect_close(input.values(), expected);
}

TEST(RMSNormTensor, AllowsZeroRowsWhenFeatureWidthIsNonzero) {
    const Tensor input({2, 0, 3});
    const Tensor weights({3});
    Tensor output({2, 0, 3});

    EXPECT_NO_THROW(rmsnorm(input, weights, output));
    EXPECT_TRUE(output.values().empty());
}

TEST(RMSNormRowValidation, RejectsEmptyRow) {
    EXPECT_THROW(rmsnorm_row({}, {}, {}), std::invalid_argument);
}

TEST(RMSNormRowValidation, RejectsMismatchedWeightOrOutputLengths) {
    const float input[] = {1, 2};
    const float weights[] = {1, 1};
    float output[2]{};
    float shortBuffer[1]{};
    float longBuffer[3]{};

    EXPECT_THROW(rmsnorm_row(input, shortBuffer, output), std::invalid_argument);
    EXPECT_THROW(rmsnorm_row(input, longBuffer, output), std::invalid_argument);
    EXPECT_THROW(rmsnorm_row(input, weights, shortBuffer), std::invalid_argument);
    EXPECT_THROW(rmsnorm_row(input, weights, longBuffer), std::invalid_argument);
}

TEST(RMSNormValidation, RejectsScalarInput) {
    const Tensor input({});
    const Tensor weights({1});
    Tensor output({});

    EXPECT_THROW(rmsnorm(input, weights, output), std::invalid_argument);
}

TEST(RMSNormValidation, RejectsZeroFeatureWidth) {
    const Tensor input({2, 0});
    const Tensor weights({0});
    Tensor output({2, 0});

    EXPECT_THROW(rmsnorm(input, weights, output), std::invalid_argument);
}

TEST(RMSNormValidation, RejectsDifferentOutputShapeEvenWithSameSize) {
    const Tensor input({2, 3});
    const Tensor weights({3});
    Tensor transposed({3, 2});
    Tensor flattened({6});

    EXPECT_THROW(rmsnorm(input, weights, transposed), std::invalid_argument);
    EXPECT_THROW(rmsnorm(input, weights, flattened), std::invalid_argument);
}

TEST(RMSNormValidation, RejectsNonVectorWeightsEvenWithCorrectElementCount) {
    const Tensor input({2, 3});
    const Tensor weights({1, 3});
    Tensor output({2, 3});

    EXPECT_THROW(rmsnorm(input, weights, output), std::invalid_argument);
}

TEST(RMSNormValidation, RejectsWrongFeatureCount) {
    const Tensor input({2, 3});
    const Tensor tooFew({2});
    const Tensor tooMany({4});
    Tensor output({2, 3});

    EXPECT_THROW(rmsnorm(input, tooFew, output), std::invalid_argument);
    EXPECT_THROW(rmsnorm(input, tooMany, output), std::invalid_argument);
}

TEST(RMSNormValidation, RejectsInvalidEpsilonEvenWhenThereAreNoRows) {
    const float row[] = {1};
    float result[1]{};
    const Tensor input({0, 1});
    const Tensor weights({1});
    Tensor output({0, 1});
    const float infinity = std::numeric_limits<float>::infinity();
    const float invalid[] = {0, -1, infinity, -infinity, std::numeric_limits<float>::quiet_NaN()};

    for (float epsilon : invalid) {
        SCOPED_TRACE(epsilon);
        EXPECT_THROW(rmsnorm_row(row, row, result, epsilon), std::invalid_argument);
        // With zero rows, only the tensor wrapper can detect the invalid epsilon.
        EXPECT_THROW(rmsnorm(input, weights, output, epsilon), std::invalid_argument);
    }
}

TEST(RMSNormViews, SupportsInPlaceInputWithBorrowedWeights) {
    Tensor input({2, 2});
    const float values[] = {1, -1, 1, 1};
    const float weights[] = {2, -4};
    const std::size_t shape[] = {2};
    std::ranges::copy(values, input.values().begin());
    const TensorView tokens(input.get_shape(), input.values());
    const TensorView scale(shape, weights);

    rmsnorm(tokens, scale, input, 3.0f);

    const float expected[] = {1, 2, 1, -2};
    expect_close(input.values(), expected);
}

TEST(RMSNormViews, RejectsOutputOverlappingWeightsReusedByLaterRows) {
    const Tensor input({2, 2});
    Tensor output({2, 2});
    std::ranges::fill(output.values(), 9.0f);
    const std::size_t shape[] = {2};
    const TensorView scale(shape, output.values().first(2));

    EXPECT_THROW(rmsnorm(input, scale, output), std::invalid_argument);
    EXPECT_EQ(std::ranges::count(output.values(), 9.0f), 4);
}

TEST(RMSNormViews, RejectsInconsistentInputAndWeightShapes) {
    const Tensor input({2, 2});
    const Tensor weights({2});
    Tensor output({2, 2});
    const TensorView short_input(input.get_shape(), input.values().first(3));
    const std::size_t wrong_shape[] = {3};
    const TensorView wrong_scale(wrong_shape, weights.values());

    EXPECT_THROW(rmsnorm(short_input, weights, output), std::invalid_argument);
    EXPECT_THROW(rmsnorm(input, wrong_scale, output), std::invalid_argument);
}

}  // namespace

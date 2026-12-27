#include "embedding.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <numeric>
#include <span>
#include <stdexcept>
#include <vector>

namespace {

using TokenId = std::int32_t;

void expect_values(const Tensor& output, std::initializer_list<float> expected) {
    ASSERT_EQ(output.size(), expected.size());
    std::size_t i = 0;
    for (float value : expected) {
        EXPECT_EQ(output.values()[i], value) << "Flat index " << i;
        ++i;
    }
}

template <typename Exception = std::invalid_argument>
void expect_rejected(std::span<const TokenId> ids, const TensorInput auto& weights, Tensor& output) {
    const Tensor before = output;
    EXPECT_THROW(embedding(ids, weights, output), Exception);
    EXPECT_TRUE(std::ranges::equal(output.get_shape(), before.get_shape()));
    EXPECT_TRUE(std::ranges::equal(output.values(), before.values()));
}

TEST(EmbeddingTest, MatchesPyTorchForRepeatedAndOutOfOrderIds) {
    const TokenId ids[] = {3, 0, 2, 3, 1};
    const float values[] = {0.25f,      -3,     8,
                            -1.5f,    0.5f,     2,
                                7, -0.125f,     0,
                               42,       1, -9.5f};
    Tensor weights({4, 3});
    std::ranges::copy(values, weights.values().begin());
    Tensor output({5, 3});
    std::ranges::fill(output.values(), 99.0f);

    embedding(ids, weights, output);

    // CPU float32 reference from torch.nn.functional.embedding(ids, weights).
    expect_values(output, {   42,       1, -9.5f,
                           0.25f,      -3,     8,
                               7, -0.125f,     0,
                              42,       1, -9.5f,
                           -1.5f,    0.5f,     2});
    EXPECT_TRUE(std::ranges::equal(weights.values(), values));
}

TEST(EmbeddingTest, DecodesOneTokenIntoReusedOutput) {
    Tensor weights({3, 2});
    std::iota(weights.values().begin(), weights.values().end(), 1.0f);
    Tensor output({1, 2});
    const TokenId last[] = {2};
    const TokenId first[] = {0};

    embedding(last, weights, output);
    expect_values(output, {5, 6});
    embedding(first, weights, output);
    expect_values(output, {1, 2});
}

TEST(EmbeddingTest, RepeatedTokensHaveIndependentOutputRows) {
    const TokenId ids[] = {0, 0, 0};
    Tensor weights({1, 1});
    weights.values()[0] = -3.5f;
    Tensor output({3, 1});

    embedding(ids, weights, output);
    output.values()[0] = 42;

    expect_values(output, {42, -3.5f, -3.5f});
    expect_values(weights, {-3.5f});
}

TEST(EmbeddingTest, GathersFullContextWith512FeaturesPerToken) {
    constexpr std::size_t context = 2048;
    constexpr std::size_t hidden = 512;
    Tensor weights({4096, hidden});
    std::iota(weights.values().begin(), weights.values().end(), 1.0f);
    std::vector<TokenId> ids(context);
    std::iota(ids.rbegin(), ids.rend(), 2048);  // Rows 4095 down to 2048.
    Tensor output({context, hidden});

    embedding(ids, weights, output);

    auto remaining = weights.values();
    for (std::size_t i = 0; i < context; ++i) {
        const auto row = output.values().subspan(i * hidden, hidden);
        ASSERT_TRUE(std::ranges::equal(row, remaining.last(hidden))) << "Token " << i;
        remaining = remaining.first(remaining.size() - hidden);
    }
}

TEST(EmbeddingTest, EmptySequenceProducesEmptyOutput) {
    Tensor output({0, 3});

    EXPECT_NO_THROW(embedding({}, Tensor({4, 3}), output));
    EXPECT_NO_THROW(embedding({}, Tensor({0, 3}), output));
    EXPECT_TRUE(output.values().empty());
}

TEST(EmbeddingTest, ZeroWidthStillRequiresValidTokenIds) {
    const Tensor weights({2, 0});
    Tensor output({2, 0});
    const TokenId valid[] = {1, 0};
    const TokenId invalid[] = {1, 2};

    EXPECT_NO_THROW(embedding(valid, weights, output));
    EXPECT_TRUE(output.values().empty());
    expect_rejected<std::out_of_range>(invalid, weights, output);
}

TEST(EmbeddingViews, ReadsOnlyTheSelectedTokenAndWeightSubspans) {
    const TokenId ids[] = {-1, 1, 0, 1, 99};
    const std::size_t shape[] = {2, 3};
    const float data[] = {99, 1, 2, 3, 4, 5, 6, 98};
    const TensorView weights(shape, std::span{data}.subspan(1, 6));
    Tensor output({3, 3});

    embedding(std::span{ids}.subspan(1, 3), weights, output);

    expect_values(output, {4, 5, 6, 1, 2, 3, 4, 5, 6});
}

TEST(EmbeddingViews, CopiesFloatBitsWithoutArithmetic) {
    const TokenId ids[] = {0};
    const std::size_t shape[] = {1, 4};
    const float data[] = {-0.0f, std::numeric_limits<float>::denorm_min(),
                          std::numeric_limits<float>::infinity(),
                          std::numeric_limits<float>::quiet_NaN()};
    Tensor output({1, 4});

    embedding(ids, TensorView(shape, data), output);

    for (std::size_t i = 0; i < output.size(); ++i) {
        EXPECT_EQ(std::bit_cast<std::uint32_t>(output.values()[i]),
                  std::bit_cast<std::uint32_t>(data[i])) << "Column " << i;
    }
}

TEST(EmbeddingValidation, RejectsLateInvalidIdBeforeWritingAnyRows) {
    const Tensor weights({3, 2});
    Tensor output({4, 2});
    std::iota(output.values().begin(), output.values().end(), 1.0f);

    for (TokenId bad : {-1, 3, std::numeric_limits<TokenId>::min(),
                         std::numeric_limits<TokenId>::max()}) {
        SCOPED_TRACE(bad);
        const TokenId ids[] = {2, 0, 1, bad};
        expect_rejected<std::out_of_range>(ids, weights, output);
    }
}

TEST(EmbeddingValidation, RejectsTokenZeroForEmptyVocabulary) {
    const TokenId ids[] = {0};
    Tensor output({1, 3});

    expect_rejected<std::out_of_range>(ids, Tensor({0, 3}), output);
}

TEST(EmbeddingValidation, RejectsNonMatrixWeights) {
    const TokenId ids[] = {0, 1};
    Tensor output({2, 3});

    expect_rejected(ids, Tensor({}), output);
    expect_rejected(ids, Tensor({6}), output);
    expect_rejected(ids, Tensor({2, 3, 1}), output);
}

TEST(EmbeddingValidation, RejectsNonMatrixOutput) {
    const TokenId ids[] = {0, 1};
    const Tensor weights({4, 3});
    Tensor scalar({});
    Tensor vector({6});
    Tensor rank_three({2, 3, 1});

    expect_rejected(ids, weights, scalar);
    expect_rejected(ids, weights, vector);
    expect_rejected(ids, weights, rank_three);
}

TEST(EmbeddingValidation, RejectsWrongSequenceLengthOrHiddenSize) {
    const TokenId ids[] = {0, 1};
    const Tensor weights({4, 3});
    Tensor wrong_rows({4, 3});
    Tensor wrong_columns({2, 4});
    Tensor transposed({3, 2});
    Tensor empty_wrong_width({0, 4});

    expect_rejected(ids, weights, wrong_rows);
    expect_rejected(ids, weights, wrong_columns);
    expect_rejected(ids, weights, transposed);
    expect_rejected({}, weights, empty_wrong_width);
}

TEST(EmbeddingValidation, RejectsOutputAliasingTheWeightTensor) {
    const TokenId ids[] = {1, 0};
    Tensor weights({2, 3});
    std::iota(weights.values().begin(), weights.values().end(), 1.0f);

    expect_rejected(ids, weights, weights);
}

TEST(EmbeddingViews, RejectsPartialOverlapBeforeWriting) {
    const TokenId ids[] = {1, 0, 1};
    const std::size_t shape[] = {2, 2};
    Tensor output({3, 2});
    std::iota(output.values().begin(), output.values().end(), 1.0f);
    const TensorView weights(shape, output.values().subspan(1, 4));

    expect_rejected(ids, weights, output);
}

TEST(EmbeddingViews, RejectsShortAndLongStorageEvenWhenSelectedRowFits) {
    const TokenId ids[] = {0};
    const std::size_t shape[] = {2, 3};
    const float data[] = {1, 2, 3, 4, 5, 6, 7};
    Tensor output({1, 3});

    expect_rejected(ids, TensorView(shape, std::span{data}.first(5)), output);
    expect_rejected(ids, TensorView(shape, data), output);
}

TEST(EmbeddingViews, RejectsNonemptyStorageForZeroRows) {
    const std::size_t shape[] = {0, 3};
    const float data[] = {1};
    Tensor output({0, 3});

    expect_rejected({}, TensorView(shape, data), output);
}

TEST(EmbeddingViews, RejectsElementCountThatWouldOverflowToZero) {
    constexpr auto huge = std::numeric_limits<std::size_t>::max() / 2 + 1;
    const std::size_t shape[] = {huge, 2};
    Tensor output({0, 2});

    expect_rejected({}, TensorView(shape, {}), output);
}

}  // namespace

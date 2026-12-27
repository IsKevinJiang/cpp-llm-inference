#include "router.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <limits>
#include <span>
#include <stdexcept>

namespace {

TensorView view(const Tensor& tensor) {
    return TensorView(tensor.get_shape(), tensor.values());
}

void expect_route(const RouterOutput& output, std::size_t token,
                  std::array<std::size_t, 2> ids, std::array<float, 2> weights) {
    SCOPED_TRACE(token);
    ASSERT_LT(token, output.expert_ids.size());
    ASSERT_LT(token, output.weights.size());
    EXPECT_EQ(output.expert_ids[token], ids);
    const auto [first, second] = output.weights[token];
    EXPECT_NEAR(first, weights[0], 1e-6f);
    EXPECT_NEAR(second, weights[1], 1e-6f);
    EXPECT_NEAR(first + second, 1.0f, 1e-6f);
}

void expect_rejected(const TensorInput auto& input, const TensorView& weights,
                     const TensorView& bias, Tensor& logits, RouterOutput& output) {
    const auto old_logits = logits;
    const auto old_output = output;
    EXPECT_THROW(route(input, weights, bias, logits, output), std::invalid_argument);
    EXPECT_TRUE(std::ranges::equal(logits.values(), old_logits.values()));
    EXPECT_EQ(output.expert_ids, old_output.expert_ids);
    EXPECT_EQ(output.weights, old_output.weights);
}

class RouterTest : public ::testing::Test {
protected:
    Tensor input{{2, 2}};
    Tensor weights{{3, 2}};
    Tensor bias{{3}};
    Tensor logits{{2, 3}};
    RouterOutput output{2};

    void SetUp() override {
        const float tokens[] = {2, 0, 0, 2};
        const float projection[] = {1, 0, 0, 1, -1, -1};
        std::ranges::copy(tokens, input.values().begin());
        std::ranges::copy(projection, weights.values().begin());
        std::ranges::fill(logits.values(), 42.0f);
        for (auto& pair : output.expert_ids) pair = {99, 99};
        for (auto& pair : output.weights) pair = {-1, -1};
    }
};

TEST_F(RouterTest, MatchesModelForgeAndResetsCandidatesForEachToken) {
    const auto original = input;
    route(input, view(weights), view(bias), logits, output);

    // CPU float32 reference from ModelForge's modelforge.moe.MoE.route.
    const float expected_logits[] = {2, 0, -2, 0, 2, -2};
    EXPECT_TRUE(std::ranges::equal(logits.values(), expected_logits));
    expect_route(output, 0, {0, 1}, {0.63789028f, 0.36210969f});
    expect_route(output, 1, {1, 0}, {0.63789028f, 0.36210969f});
    EXPECT_TRUE(std::ranges::equal(input.values(), original.values()));
}

TEST_F(RouterTest, BiasChangesSelectionButOnlyAffinitiesDetermineWeights) {
    // Expert 2 jumps from last to first and still gets the smaller weight.
    bias.values()[2] = 0.9f;
    route(view(input), view(weights), view(bias), logits, output);

    expect_route(output, 0, {2, 0}, {0.11920293f, 0.88079709f});
    expect_route(output, 1, {2, 1}, {0.11920293f, 0.88079709f});
}

TEST_F(RouterTest, FindsTwoWinnersEvenWhenAllSelectionScoresAreNegative) {
    std::ranges::fill(bias.values(), -2.0f);
    bias.values()[2] = -1.1f;
    route(input, view(weights), view(bias), logits, output);

    expect_route(output, 0, {2, 0}, {0.11920293f, 0.88079709f});
    expect_route(output, 1, {2, 1}, {0.11920293f, 0.88079709f});
}

TEST_F(RouterTest, ReusesBuffersAndFavorsLowerIdsOnTies) {
    const auto* logit_data = logits.values().data();
    const auto* ids = output.expert_ids.data();
    const auto* probabilities = output.weights.data();
    route(input, view(weights), view(bias), logits, output);

    std::ranges::fill(input.values(), 0.0f);
    route(input, view(weights), view(bias), logits, output);
    expect_route(output, 0, {0, 1}, {0.5f, 0.5f});
    expect_route(output, 1, {0, 1}, {0.5f, 0.5f});

    // A late winner must demote the first tied expert to the second slot.
    bias.values()[2] = 1.0f;
    route(input, view(weights), view(bias), logits, output);
    expect_route(output, 0, {2, 0}, {0.5f, 0.5f});
    EXPECT_EQ(logits.values().data(), logit_data);
    EXPECT_EQ(output.expert_ids.data(), ids);
    EXPECT_EQ(output.weights.data(), probabilities);
}

TEST(RouterForward, RoutesOneTokenWithExactlyTwoExperts) {
    const std::size_t shape[] = {2, 1};
    const float projection[] = {-2, -1};
    Tensor input({1, 1});
    input.values()[0] = 1;
    const Tensor bias({2});
    Tensor logits({1, 2});
    RouterOutput output(1);

    route(input, TensorView(shape, projection), view(bias), logits, output);

    expect_route(output, 0, {1, 0}, {0.69289023f, 0.30710977f});
}

TEST(RouterForward, RoutesFullContextAcrossAll32Experts) {
    constexpr std::size_t tokens = 2048;
    constexpr std::size_t hidden = 512;
    constexpr std::size_t experts = 32;
    Tensor input({tokens, hidden});
    Tensor weights({experts, hidden});
    const Tensor bias({experts});
    Tensor logits({tokens, experts});
    RouterOutput output(tokens);

    // Each of the last 32 input features picks a different pair, including [31, 0].
    for (std::size_t e = 0; e < experts; ++e) {
        const auto feature = hidden - experts + e;
        weights.values()[e * hidden + feature] = 2;
        weights.values()[((e + 1) % experts) * hidden + feature] = 1;
    }
    for (std::size_t i = 0; i < tokens; ++i) {
        input.values()[i * hidden + hidden - experts + i % experts] = 1;
    }

    route(view(input), view(weights), view(bias), logits, output);

    for (std::size_t i = 0; i < tokens; ++i) {
        SCOPED_TRACE(i);
        ASSERT_EQ(output.expert_ids[i][0], i % experts);
        ASSERT_EQ(output.expert_ids[i][1], (i + 1) % experts);
        ASSERT_NEAR(output.weights[i][0], 0.54644907f, 1e-6f);
        ASSERT_NEAR(output.weights[i][1], 0.45355090f, 1e-6f);
    }
}

TEST_F(RouterTest, AcceptsEmptyBatchButStillChecksExpertCount) {
    const Tensor empty({0, 2});
    Tensor empty_logits({0, 3});
    RouterOutput empty_output(0);

    EXPECT_NO_THROW(route(empty, view(weights), view(bias), empty_logits, empty_output));
    EXPECT_TRUE(empty_output.expert_ids.empty());
    EXPECT_TRUE(empty_output.weights.empty());
    expect_rejected(empty, view(weights), view(Tensor({2})), empty_logits, empty_output);
}

TEST_F(RouterTest, NormalizesSaturatedLogitsWithoutOverflow) {
    input.values()[0] = 1000;
    input.values()[3] = 1000;

    route(input, view(weights), view(bias), logits, output);

    expect_route(output, 0, {0, 1}, {2.0f / 3.0f, 1.0f / 3.0f});
    expect_route(output, 1, {1, 0}, {2.0f / 3.0f, 1.0f / 3.0f});
}

TEST_F(RouterTest, RejectsZeroTotalAffinityInsteadOfDividingByZero) {
    std::ranges::fill(weights.values(), -1000.0f);

    EXPECT_THROW(route(input, view(weights), view(bias), logits, output), std::domain_error);
}

TEST_F(RouterTest, RejectsNonfiniteSelectionScoresEvenOutsideTheTopTwo) {
    bias.values()[2] = -std::numeric_limits<float>::infinity();
    EXPECT_THROW(route(input, view(weights), view(bias), logits, output), std::domain_error);

    bias.values()[2] = 0;
    weights.values()[4] = std::numeric_limits<float>::quiet_NaN();
    EXPECT_THROW(route(input, view(weights), view(bias), logits, output), std::domain_error);
}

TEST_F(RouterTest, RejectsNonMatrixInputOrProjection) {
    expect_rejected(Tensor({}), view(weights), view(bias), logits, output);
    expect_rejected(Tensor({4}), view(weights), view(bias), logits, output);
    expect_rejected(Tensor({2, 2, 1}), view(weights), view(bias), logits, output);
    expect_rejected(input, view(Tensor({6})), view(bias), logits, output);
    expect_rejected(input, view(Tensor({3, 2, 1})), view(bias), logits, output);
}

TEST_F(RouterTest, RejectsZeroOrMismatchedHiddenWidths) {
    expect_rejected(Tensor({2, 0}), view(Tensor({3, 0})), view(bias), logits, output);
    expect_rejected(input, view(Tensor({3, 4})), view(bias), logits, output);
}

TEST_F(RouterTest, RequiresAtLeastTwoRoutedExperts) {
    for (std::size_t count : {0u, 1u}) {
        SCOPED_TRACE(count);
        Tensor small_logits({2, count});
        const Tensor projection({count, 2});
        const Tensor small_bias({count});
        expect_rejected(input, view(projection), view(small_bias), small_logits, output);
    }
}

TEST_F(RouterTest, RequiresOneBiasPerExpertInAVector) {
    expect_rejected(input, view(weights), view(Tensor({})), logits, output);
    expect_rejected(input, view(weights), view(Tensor({1, 3})), logits, output);
    expect_rejected(input, view(weights), view(Tensor({2})), logits, output);
    expect_rejected(input, view(weights), view(Tensor({4})), logits, output);
}

TEST_F(RouterTest, RejectsShortAndLongTensorViews) {
    const Tensor storage({7});
    for (std::size_t extra : {0u, 2u}) {
        const auto data = storage.values();
        const TensorView bad_input(input.get_shape(), data.first(input.size() - 1 + extra));
        const TensorView bad_weights(weights.get_shape(), data.first(weights.size() - 1 + extra));
        const TensorView bad_bias(bias.get_shape(), data.first(bias.size() - 1 + extra));

        expect_rejected(bad_input, view(weights), view(bias), logits, output);
        expect_rejected(input, bad_weights, view(bias), logits, output);
        expect_rejected(input, view(weights), bad_bias, logits, output);
    }
}

TEST_F(RouterTest, RejectsWrongLogitShapeEvenWithMatchingElementCount) {
    Tensor flat({6});
    Tensor transposed({3, 2});
    Tensor wrong_tokens({1, 3});
    Tensor wrong_experts({2, 4});
    expect_rejected(input, view(weights), view(bias), flat, output);
    expect_rejected(input, view(weights), view(bias), transposed, output);
    expect_rejected(input, view(weights), view(bias), wrong_tokens, output);
    expect_rejected(input, view(weights), view(bias), wrong_experts, output);
}

TEST_F(RouterTest, ChecksBothOutputVectorSizesBeforeWriting) {
    for (std::size_t size : {1u, 3u}) {
        auto bad_ids = output;
        bad_ids.expert_ids.resize(size);
        expect_rejected(input, view(weights), view(bias), logits, bad_ids);

        auto bad_weights = output;
        bad_weights.weights.resize(size);
        expect_rejected(input, view(weights), view(bias), logits, bad_weights);
    }
}

TEST_F(RouterTest, RejectsLogitsOverlappingAnyReadOnlyInput) {
    const TensorView input_alias(input.get_shape(), logits.values().subspan(1, 4));
    const TensorView weight_alias(weights.get_shape(), logits.values());
    const TensorView bias_alias(bias.get_shape(), logits.values().subspan(2, 3));

    expect_rejected(input_alias, view(weights), view(bias), logits, output);
    expect_rejected(input, weight_alias, view(bias), logits, output);
    expect_rejected(input, view(weights), bias_alias, logits, output);
}

}  // namespace

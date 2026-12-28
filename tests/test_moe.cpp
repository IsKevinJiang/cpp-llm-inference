#include "moe.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <span>
#include <stdexcept>
#include <vector>

namespace {

class MoETest : public ::testing::Test {
protected:
    const std::size_t router_shape[2] = {4, 2};
    const std::size_t bias_shape[1] = {4};
    const std::size_t expand[2] = {3, 2};
    const std::size_t reduce[2] = {2, 3};
    const float router[8] = {1, 0, 0, 1, -1, -1, 0.5f, 0.25f};
    const float bias[4] = {-0.08f, 0.1f, 0.04f, -0.8f};
    const float gate[6] = {1, 0, 0, -1, 0.5f, 0.75f};
    const float up[6] = {0.5f, -1, 1, 1, 0, 2};
    float down[5][6]{};

    ExpertWeights expert(std::size_t id) const {
        return {TensorView(expand, gate), TensorView(expand, up), TensorView(reduce, down[id])};
    }

    MoEWeights weights{TensorView(router_shape, router), TensorView(bias_shape, bias),
                       expert(0), {expert(1), expert(2), expert(3), expert(4)}};
    Tensor input{{4, 2}};
    Tensor output{{4, 2}};
    MoEWorkspace workspace{4, 2, 3, 4};

    void SetUp() override {
        const float projection[] = {1, 0.5f, -0.5f, -0.25f, 1, 0.5f};
        const float scales[] = {1, -1, 0.25f, 2, 4};
        for (std::size_t i = 0; i < 5; ++i) {
            for (std::size_t j = 0; j < 6; ++j) {
                down[i][j] = scales[i] * projection[j];
            }
        }
        const float tokens[] = {1, -0.5f, -1, 2, 0.5f, 0.75f, -0.25f, -1};
        std::ranges::copy(tokens, input.values().begin());
        std::ranges::fill(output.values(), 42.0f);
    }
};

TEST_F(MoETest, MatchesModelForgeSharedAndTopTwoRoutedExperts) {
    // ModelForge MoE(2, 3, 4, 1, 2).eval() on [2, 2, 2], flattened to four rows.
    const float expected[] = {0.358464062f, -0.025690902f, -1.508295298f, 1.751649857f,
                              -0.474878013f, 0.104496129f, -2.065939903f, -1.612823486f};
    const auto original = input;
    moe_forward(input, weights, workspace, output);

    const std::vector<std::array<std::size_t, 2>> ids{{0, 1}, {1, 2}, {1, 0}, {2, 1}};
    EXPECT_EQ(workspace.routing.expert_ids, ids);
    EXPECT_EQ(workspace.dispatch.counts, (std::vector<std::size_t>{2, 4, 2, 0}));
    EXPECT_TRUE(std::ranges::equal(input.values(), original.values()));
    for (std::size_t i = 0; i < output.size(); ++i) {
        EXPECT_NEAR(output.values()[i], expected[i], 1e-6f + 1e-5f * std::abs(expected[i])) << i;
    }
}

TEST_F(MoETest, ReusesWorkspaceAndReplacesPreviousContributions) {
    const auto* temporary = workspace.expert_output.values().data();
    moe_forward(input, weights, workspace, output);
    std::ranges::fill(input.values(), 0.0f);
    moe_forward(input, weights, workspace, output);
    EXPECT_TRUE(std::ranges::all_of(output.values(), [](float x) { return x == 0.0f; }));
    EXPECT_EQ(workspace.dispatch.counts, (std::vector<std::size_t>{0, 4, 4, 0}));
    EXPECT_EQ(workspace.expert_output.values().data(), temporary);
}

TEST_F(MoETest, AcceptsOneTokenAndWritesOnlyTheOutputView) {
    const std::size_t shape[] = {1, 2};
    const TensorView token(shape, input.values().last(2));
    MutableTensorView result(shape, output.values().subspan(1, 2));
    MoEWorkspace single(1, 2, 3, 4);
    moe_forward(token, weights, single, result);
    EXPECT_NEAR(result.values()[0], -2.065939903f, 1e-5f);
    EXPECT_NEAR(result.values()[1], -1.612823486f, 1e-5f);
    EXPECT_EQ(output.values()[0], 42);
    EXPECT_EQ(output.values()[3], 42);
}

TEST_F(MoETest, AcceptsEmptyBatch) {
    MoEWorkspace empty(0, 2, 3, 4);
    Tensor result({0, 2});
    moe_forward(Tensor({0, 2}), weights, empty, result);
    EXPECT_TRUE(result.values().empty());
    EXPECT_EQ(empty.dispatch.counts, (std::vector<std::size_t>{0, 0, 0, 0}));
}

TEST_F(MoETest, RejectsMismatchedRouterAndExpertCounts) {
    weights.routed_experts.pop_back();
    EXPECT_THROW(moe_forward(input, weights, workspace, output), std::invalid_argument);
    weights.routed_experts.push_back(expert(4));
    workspace.dispatch.counts.pop_back();
    EXPECT_THROW(moe_forward(input, weights, workspace, output), std::invalid_argument);
}

TEST_F(MoETest, RejectsIncompatibleShapesAndShortOutputViews) {
    Tensor flat({8});
    EXPECT_THROW(moe_forward(flat, weights, workspace, output), std::invalid_argument);
    EXPECT_THROW(moe_forward(input, weights, workspace, flat), std::invalid_argument);
    MutableTensorView short_view(output.get_shape(), output.values().first(7));
    EXPECT_THROW(moe_forward(input, weights, workspace, short_view), std::invalid_argument);
    MoEWorkspace wrong_batch(3, 2, 3, 4);
    EXPECT_THROW(moe_forward(input, weights, wrong_batch, output), std::invalid_argument);
    workspace.expert_output = Tensor({3, 2});
    EXPECT_THROW(moe_forward(input, weights, workspace, output), std::invalid_argument);
}

TEST_F(MoETest, RejectsBadRoutedWeightsBeforeWritingSharedOutput) {
    weights.routed_experts[2].down_proj = TensorView(reduce, {});
    EXPECT_THROW(moe_forward(input, weights, workspace, output), std::invalid_argument);
    EXPECT_TRUE(std::ranges::all_of(output.values(), [](float x) { return x == 42; }));
}

TEST_F(MoETest, RejectsCrossStageOverlap) {
    EXPECT_THROW(moe_forward(input, weights, workspace, input), std::invalid_argument);
    EXPECT_THROW(moe_forward(input, weights, workspace, workspace.expert_output), std::invalid_argument);
    EXPECT_THROW(moe_forward(workspace.dispatch.gather_buffer, weights, workspace, output), std::invalid_argument);
    weights.routed_experts[1].up_proj = TensorView(expand, workspace.logits.values().subspan(1, 6));
    EXPECT_THROW(moe_forward(input, weights, workspace, output), std::invalid_argument);
    weights.routed_experts[1].up_proj = TensorView(expand, output.values().first(6));
    EXPECT_THROW(moe_forward(input, weights, workspace, output), std::invalid_argument);
    EXPECT_TRUE(std::ranges::all_of(output.values(), [](float x) { return x == 42; }));
}

}  // namespace

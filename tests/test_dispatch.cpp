#include "dispatch.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <initializer_list>
#include <limits>
#include <numeric>
#include <random>
#include <span>
#include <stdexcept>
#include <vector>

namespace {

RouterOutput example_routing() {
    RouterOutput routing(4);
    routing.expert_ids = {{0, 2}, {1, 0}, {2, 3}, {0, 1}};
    routing.weights = {{0.7f, 0.3f}, {0.6f, 0.4f}, {0.8f, 0.2f}, {0.9f, 0.1f}};
    return routing;
}

void expect_assignments(const DispatchWorkspace& plan,
                        std::initializer_list<TokenAssignment> expected) {
    ASSERT_EQ(plan.offsets.back(), expected.size());
    ASSERT_GE(plan.assignments.size(), expected.size());
    std::size_t pos = 0;
    for (const auto& assignment : expected) {
        SCOPED_TRACE(pos);
        EXPECT_EQ(plan.assignments[pos].token_index, assignment.token_index);
        EXPECT_EQ(plan.assignments[pos].weight, assignment.weight);
        ++pos;
    }
}

// Scan by expert to obtain the reference order independently of prefix sums and cursors.
void expect_matches_reference(const RouterOutput& routing, const DispatchWorkspace& plan) {
    ASSERT_EQ(plan.offsets.size(), plan.counts.size() + 1);
    ASSERT_EQ(plan.cursors.size(), plan.counts.size());
    ASSERT_GE(plan.assignments.size(), 2 * routing.expert_ids.size());
    std::size_t pos = 0;
    for (std::size_t e = 0; e < plan.counts.size(); ++e) {
        SCOPED_TRACE(e);
        const auto start = pos;
        ASSERT_EQ(plan.offsets[e], start);
        for (std::size_t i = 0; i < routing.expert_ids.size(); ++i) {
            for (std::size_t slot = 0; slot < 2; ++slot) {
                if (routing.expert_ids[i][slot] == e) {
                    ASSERT_EQ(plan.assignments[pos].token_index, i) << "position " << pos;
                    ASSERT_EQ(plan.assignments[pos].weight, routing.weights[i][slot]) << "position " << pos;
                    ++pos;
                }
            }
        }
        EXPECT_EQ(plan.counts[e], pos - start);
        EXPECT_EQ(plan.cursors[e], pos);
    }
    EXPECT_EQ(plan.offsets.back(), pos);
    EXPECT_EQ(pos, 2 * routing.expert_ids.size());
}

template <typename Exception = std::invalid_argument>
void expect_rejected(const RouterOutput& routing, DispatchWorkspace& workspace) {
    const auto before = workspace;
    EXPECT_THROW(build_dispatch_plan(routing, workspace), Exception);
    EXPECT_EQ(workspace.counts, before.counts);
    EXPECT_EQ(workspace.offsets, before.offsets);
    EXPECT_EQ(workspace.cursors, before.cursors);
    ASSERT_EQ(workspace.assignments.size(), before.assignments.size());
    for (std::size_t i = 0; i < before.assignments.size(); ++i) {
        EXPECT_EQ(workspace.assignments[i].token_index, before.assignments[i].token_index);
        EXPECT_EQ(workspace.assignments[i].weight, before.assignments[i].weight);
    }
}

TEST(DispatchWorkspaceTest, SizesTokenAndExpertBuffersIndependently) {
    const DispatchWorkspace workspace(2048, 32);
    EXPECT_EQ(workspace.assignments.size(), 4096u);
    EXPECT_EQ(workspace.counts.size(), 32u);
    EXPECT_EQ(workspace.offsets.size(), 33u);
    EXPECT_EQ(workspace.cursors.size(), 32u);
}

TEST(DispatchWorkspaceTest, RequiresTwoOrMoreExperts) {
    EXPECT_THROW(DispatchWorkspace(1, 0), std::invalid_argument);
    EXPECT_THROW(DispatchWorkspace(1, 1), std::invalid_argument);
}

TEST(DispatchWorkspaceTest, RejectsOverflowBeforeAllocating) {
    constexpr auto limit = std::numeric_limits<std::size_t>::max();
    EXPECT_THROW(DispatchWorkspace(limit / 2 + 1, 2), std::length_error);
    EXPECT_THROW(DispatchWorkspace(0, limit), std::length_error);
}

TEST(DispatchPlan, GroupsByExpertAndPreservesTokenOrderAndWeights) {
    const auto routing = example_routing();
    DispatchWorkspace plan(4, 4);

    build_dispatch_plan(routing, plan);

    EXPECT_EQ(plan.counts, (std::vector<std::size_t>{3, 2, 2, 1}));
    EXPECT_EQ(plan.offsets, (std::vector<std::size_t>{0, 3, 5, 7, 8}));
    EXPECT_EQ(plan.cursors, (std::vector<std::size_t>{3, 5, 7, 8}));
    expect_assignments(plan, {{0, 0.7f}, {1, 0.4f}, {3, 0.9f},
                              {1, 0.6f}, {3, 0.1f},
                              {0, 0.3f}, {2, 0.8f},
                              {2, 0.2f}});
}

TEST(DispatchPlan, OneTokenLeavesEmptyExpertRanges) {
    RouterOutput routing(1);
    routing.expert_ids[0] = {3, 1};
    routing.weights[0] = {0.2f, 0.8f};
    DispatchWorkspace plan(1, 5);

    build_dispatch_plan(routing, plan);

    EXPECT_EQ(plan.offsets, (std::vector<std::size_t>{0, 0, 1, 1, 2, 2}));
    expect_assignments(plan, {{0, 0.8f}, {0, 0.2f}});
    expect_matches_reference(routing, plan);
}

TEST(DispatchPlan, AcceptsEmptyBatchAndZeroTokenCapacity) {
    const RouterOutput routing(0);
    DispatchWorkspace plan(0, 2);
    build_dispatch_plan(routing, plan);
    EXPECT_TRUE(plan.assignments.empty());
    expect_matches_reference(routing, plan);
}

TEST(DispatchPlan, PreservesZeroWeightsAndFloatRounding) {
    RouterOutput routing(2);
    routing.expert_ids = {{1, 0}, {0, 1}};
    routing.weights = {{1.0f, 0.0f}, {0.5f, 0.5000001f}};
    DispatchWorkspace plan(2, 2);

    build_dispatch_plan(routing, plan);

    expect_matches_reference(routing, plan);
}

TEST(DispatchPlan, ReusesAllocationAcrossFullSmallAndEmptyBatches) {
    DispatchWorkspace plan(2048, 32);
    const auto* assignments = plan.assignments.data();
    const auto* counts = plan.counts.data();
    const auto* offsets = plan.offsets.data();
    const auto* cursors = plan.cursors.data();

    for (std::size_t tokens : {2048u, 1u, 0u, 2048u}) {
        SCOPED_TRACE(tokens);
        RouterOutput routing(tokens);
        for (std::size_t i = 0; i < tokens; ++i) {
            // All tokens use the same two experts, in alternating slot order.
            routing.expert_ids[i] = {i % 2 == 0 ? 31u : 0u, i % 2 == 0 ? 0u : 31u};
            routing.weights[i] = {0.75f, 0.25f};
        }
        build_dispatch_plan(routing, plan);
        expect_matches_reference(routing, plan);
        EXPECT_EQ(plan.counts.front(), tokens);
        EXPECT_EQ(plan.counts.back(), tokens);
        EXPECT_EQ(plan.assignments.data(), assignments);
        EXPECT_EQ(plan.counts.data(), counts);
        EXPECT_EQ(plan.offsets.data(), offsets);
        EXPECT_EQ(plan.cursors.data(), cursors);
    }
}

TEST(DispatchPlan, MatchesReferenceAcrossDeterministicRandomBatches) {
    std::mt19937 random(1234);
    DispatchWorkspace plan(128, 32);
    for (std::size_t trial = 0; trial < 50; ++trial) {
        SCOPED_TRACE(trial);
        RouterOutput routing(random() % 129);
        for (std::size_t i = 0; i < routing.expert_ids.size(); ++i) {
            const std::size_t first = random() % 32;
            const std::size_t second = (first + 1 + random() % 31) % 32;
            const float weight = static_cast<float>(random() % 1025) / 1024.0f;
            routing.expert_ids[i] = {first, second};
            routing.weights[i] = {weight, 1.0f - weight};
        }
        build_dispatch_plan(routing, plan);
        expect_matches_reference(routing, plan);
    }
}

TEST(DispatchPlan, KeepsRouterWeightsPairedWithIdsAfterBiasedSelection) {
    const std::size_t input_shape[] = {2, 2};
    const std::size_t weight_shape[] = {3, 2};
    const std::size_t bias_shape[] = {3};
    const float input[] = {2, 0, 0, 2};
    const float weights[] = {1, 0, 0, 1, -1, -1};
    const float bias[] = {0, 0, 0.9f};
    Tensor logits({2, 3});
    RouterOutput routing(2);
    DispatchWorkspace plan(2, 3);

    route(TensorView(input_shape, input), TensorView(weight_shape, weights),
          TensorView(bias_shape, bias), logits, routing);
    build_dispatch_plan(routing, plan);

    // Expert 2 wins on bias for both tokens but receives the smaller routing weight.
    EXPECT_EQ(plan.offsets, (std::vector<std::size_t>{0, 1, 2, 4}));
    EXPECT_NEAR(plan.assignments[0].weight, 0.88079709f, 1e-6f);
    EXPECT_NEAR(plan.assignments[2].weight, 0.11920293f, 1e-6f);
    expect_matches_reference(routing, plan);
}

class DispatchValidation : public ::testing::Test {
protected:
    RouterOutput routing = example_routing();
    DispatchWorkspace plan{4, 4};

    void SetUp() override {
        // Leave a different, valid plan in the workspace to detect premature writes.
        RouterOutput previous(1);
        previous.expert_ids[0] = {3, 2};
        previous.weights[0] = {0.25f, 0.75f};
        build_dispatch_plan(previous, plan);
    }
};

TEST_F(DispatchValidation, RejectsMissingOrExtraWeightRows) {
    routing.weights.pop_back();
    expect_rejected(routing, plan);
    routing = example_routing();
    routing.weights.push_back({0.5f, 0.5f});
    expect_rejected(routing, plan);
}

TEST_F(DispatchValidation, RejectsBatchesExceedingAssignmentCapacity) {
    DispatchWorkspace too_small(3, 4);
    expect_rejected(routing, too_small);
    plan.assignments.pop_back();
    expect_rejected(routing, plan);
}

TEST_F(DispatchValidation, RejectsInconsistentWorkspaceBuffersEvenForEmptyBatches) {
    for (auto member : {&DispatchWorkspace::counts, &DispatchWorkspace::offsets,
                        &DispatchWorkspace::cursors}) {
        auto bad = plan;
        (bad.*member).pop_back();
        expect_rejected(routing, bad);
        expect_rejected(RouterOutput(0), bad);
    }
    plan.counts.resize(1);
    plan.cursors.resize(1);
    plan.offsets.resize(2);
    expect_rejected(RouterOutput(0), plan);
}

TEST_F(DispatchValidation, RejectsOutOfRangeIdInEitherSlotOfLastToken) {
    for (std::size_t slot = 0; slot < 2; ++slot) {
        SCOPED_TRACE(slot);
        routing = example_routing();
        routing.expert_ids.back()[slot] = plan.counts.size();
        expect_rejected<std::out_of_range>(routing, plan);
        routing.expert_ids.back()[slot] = std::numeric_limits<std::size_t>::max();
        expect_rejected<std::out_of_range>(routing, plan);
    }
}

TEST_F(DispatchValidation, RejectsSameExpertTwiceForOneToken) {
    routing.expert_ids.back() = {1, 1};
    expect_rejected(routing, plan);
}

TEST_F(DispatchValidation, RejectsNonfiniteWeightsInEitherSlot) {
    const auto infinity = std::numeric_limits<float>::infinity();
    for (std::size_t slot = 0; slot < 2; ++slot) {
        SCOPED_TRACE(slot);
        routing = example_routing();
        for (float value : {infinity, -infinity, std::numeric_limits<float>::quiet_NaN()}) {
            routing.weights.back()[slot] = value;
            expect_rejected(routing, plan);
        }
    }
}

TEST_F(DispatchValidation, RejectsWeightsOutsideUnitIntervalEvenNearNormalizedSum) {
    for (std::size_t slot = 0; slot < 2; ++slot) {
        SCOPED_TRACE(slot);
        routing.weights.back()[slot] = -1e-7f;
        routing.weights.back()[1 - slot] = 1.0f;
        expect_rejected(routing, plan);
        routing.weights.back()[slot] = 1.0000001f;
        routing.weights.back()[1 - slot] = 0.0f;
        expect_rejected(routing, plan);
    }
}

TEST_F(DispatchValidation, RejectsWeightsThatDoNotSumToOne) {
    routing.weights.back() = {0, 0};
    expect_rejected(routing, plan);
    routing.weights.back() = {0.4f, 0.5f};
    expect_rejected(routing, plan);
    routing.weights.back() = {0.5f, 0.6f};
    expect_rejected(routing, plan);
}

class GatherTokens : public ::testing::Test {
protected:
    Tensor input{{4, 3}};
    DispatchWorkspace workspace{6, 5, 3};

    void SetUp() override {
        std::iota(input.values().begin(), input.values().end(), 1.0f);
        build_dispatch_plan(example_routing(), workspace);
    }
};

TEST_F(GatherTokens, CopiesUnweightedRowsInDispatchOrderFromBothRoutingSlots) {
    // Expert 1 is token 1's first choice and token 3's second choice.
    const auto gathered = gather_tokens(input, 1, workspace);
    const std::size_t shape[] = {2, 3};
    const float rows[] = {4, 5, 6, 10, 11, 12};
    EXPECT_TRUE(std::ranges::equal(gathered.get_shape(), shape));
    EXPECT_TRUE(std::ranges::equal(gathered.values(), rows));
    EXPECT_EQ(gathered.get_shape().data(), workspace.gather_shape.data());
    EXPECT_EQ(gathered.values().data(), workspace.gather_buffer.values().data());
}

TEST_F(GatherTokens, ReusesBufferAndExposesOnlyActiveRowsForViewInput) {
    const TensorView view(input.get_shape(), input.values());
    const auto* buffer = workspace.gather_buffer.values().data();
    const auto first = gather_tokens(view, 0, workspace);
    const float rows[] = {1, 2, 3, 4, 5, 6, 10, 11, 12};
    ASSERT_TRUE(std::ranges::equal(first.values(), rows));

    const auto next = gather_tokens(view, 3, workspace);
    const std::size_t shape[] = {1, 3};
    const float row[] = {7, 8, 9};
    EXPECT_TRUE(std::ranges::equal(next.get_shape(), shape));
    EXPECT_TRUE(std::ranges::equal(next.values(), row));
    EXPECT_EQ(next.values().data(), buffer);
}

TEST_F(GatherTokens, ReturnsEmptyViewForUnusedExpertAfterNonemptyGather) {
    gather_tokens(input, 0, workspace);
    const auto empty = gather_tokens(input, 4, workspace);
    const std::size_t shape[] = {0, 3};
    EXPECT_TRUE(std::ranges::equal(empty.get_shape(), shape));
    EXPECT_TRUE(empty.values().empty());
}

TEST(GatherBoundary, AcceptsEmptyBatchWithZeroCapacity) {
    DispatchWorkspace workspace(0, 2, 512);
    build_dispatch_plan(RouterOutput(0), workspace);
    const Tensor input({0, 512});
    const auto empty = gather_tokens(input, 1, workspace);
    const std::size_t shape[] = {0, 512};
    EXPECT_TRUE(std::ranges::equal(empty.get_shape(), shape));
    EXPECT_TRUE(empty.values().empty());
}

TEST(GatherBoundary, HandlesEveryTokenRoutedToLastExpertAtModelDimensions) {
    constexpr std::size_t tokens = 2048;
    Tensor input({tokens, 512});
    std::iota(input.values().begin(), input.values().end(), 1.0f);
    RouterOutput routing(tokens);
    routing.expert_ids.assign(tokens, {0, 31});
    routing.weights.assign(tokens, {1.0f, 0.0f});
    DispatchWorkspace workspace(tokens, 32, 512);
    build_dispatch_plan(routing, workspace);

    const auto gathered = gather_tokens(input, 31, workspace);
    EXPECT_TRUE(std::ranges::equal(gathered.get_shape(), input.get_shape()));
    EXPECT_TRUE(std::ranges::equal(gathered.values(), input.values()));
}

TEST_F(GatherTokens, RejectsInvalidExpertBeforeIndexingOffsets) {
    EXPECT_THROW(gather_tokens(input, workspace.counts.size(), workspace), std::out_of_range);
    EXPECT_THROW(gather_tokens(input, std::numeric_limits<std::size_t>::max(), workspace), std::out_of_range);
}

TEST_F(GatherTokens, RejectsWrongInputRankAndHiddenDimension) {
    EXPECT_THROW(gather_tokens(Tensor({}), 0, workspace), std::invalid_argument);
    EXPECT_THROW(gather_tokens(Tensor({12}), 0, workspace), std::invalid_argument);
    EXPECT_THROW(gather_tokens(Tensor({1, 4, 3}), 0, workspace), std::invalid_argument);
    EXPECT_THROW(gather_tokens(Tensor({4, 2}), 0, workspace), std::invalid_argument);
    workspace.gather_buffer = Tensor({6, 0});
    EXPECT_THROW(gather_tokens(Tensor({4, 0}), 0, workspace), std::invalid_argument);
}

TEST_F(GatherTokens, RejectsMalformedViewsIncludingOverflowingShapes) {
    const TensorView short_view(input.get_shape(), input.values().first(11));
    EXPECT_THROW(gather_tokens(short_view, 0, workspace), std::invalid_argument);
    const float extra[13] = {};
    EXPECT_THROW(gather_tokens(TensorView(input.get_shape(), extra), 0, workspace), std::invalid_argument);
    // Multiplication would wrap to zero for a naive storage check.
    const std::size_t huge[] = {4, std::numeric_limits<std::size_t>::max() / 2 + 1};
    EXPECT_THROW(gather_tokens(TensorView(huge, {}), 0, workspace), std::invalid_argument);
}

TEST_F(GatherTokens, RejectsInputWithDifferentTokenCountFromPlan) {
    EXPECT_THROW(gather_tokens(Tensor({3, 3}), 0, workspace), std::invalid_argument);
    EXPECT_THROW(gather_tokens(Tensor({5, 3}), 0, workspace), std::invalid_argument);
    DispatchWorkspace unplanned(4, 5, 3);
    EXPECT_THROW(gather_tokens(input, 0, unplanned), std::invalid_argument);
}

TEST_F(GatherTokens, RejectsMissingMalformedOrUndersizedBuffer) {
    DispatchWorkspace plan_only(4, 4);
    build_dispatch_plan(example_routing(), plan_only);
    EXPECT_THROW(gather_tokens(input, 0, plan_only), std::invalid_argument);
    workspace.gather_buffer = Tensor({18});
    EXPECT_THROW(gather_tokens(input, 0, workspace), std::invalid_argument);
    workspace.gather_buffer = Tensor({2, 3});
    EXPECT_THROW(gather_tokens(input, 0, workspace), std::invalid_argument);
}

TEST_F(GatherTokens, RejectsOverlappingTensorAndPartialView) {
    workspace.gather_buffer = Tensor({4, 3});
    EXPECT_THROW(gather_tokens(workspace.gather_buffer, 1, workspace), std::invalid_argument);
    workspace.gather_buffer = Tensor({6, 3});
    const TensorView partial(input.get_shape(), workspace.gather_buffer.values().subspan(1, input.size()));
    EXPECT_THROW(gather_tokens(partial, 1, workspace), std::invalid_argument);
}

TEST_F(GatherTokens, RejectsInconsistentPlanStorage) {
    workspace.assignments.resize(7);
    EXPECT_THROW(gather_tokens(input, 3, workspace), std::invalid_argument);
    workspace.assignments.resize(8);
    workspace.offsets.front() = 1;
    EXPECT_THROW(gather_tokens(input, 0, workspace), std::invalid_argument);
    workspace.offsets.clear();
    EXPECT_THROW(gather_tokens(input, 0, workspace), std::invalid_argument);
}

TEST_F(GatherTokens, RejectsReversedOutOfBoundsOrInconsistentExpertRange) {
    workspace.offsets[2] = 2;
    EXPECT_THROW(gather_tokens(input, 1, workspace), std::invalid_argument);
    workspace.offsets[2] = 5;
    workspace.counts[1] = 1;
    EXPECT_THROW(gather_tokens(input, 1, workspace), std::invalid_argument);
    workspace.offsets[4] = 9;
    workspace.counts[3] = 2;
    EXPECT_THROW(gather_tokens(input, 3, workspace), std::invalid_argument);
}

TEST_F(GatherTokens, RejectsMoreAssignmentsThanTokensForOneExpert) {
    workspace.offsets[1] = 5;
    workspace.counts[0] = 5;
    EXPECT_THROW(gather_tokens(input, 0, workspace), std::invalid_argument);
}

TEST_F(GatherTokens, BadLastTokenPreservesPreviousShapeAndAllBufferValues) {
    gather_tokens(input, 3, workspace);
    const auto shape = workspace.gather_shape;
    const auto before = workspace.gather_buffer;
    workspace.assignments[workspace.offsets[1] - 1].token_index = 4;

    EXPECT_THROW(gather_tokens(input, 0, workspace), std::out_of_range);
    EXPECT_EQ(workspace.gather_shape, shape);
    EXPECT_TRUE(std::ranges::equal(workspace.gather_buffer.values(), before.values()));
}

TEST(WeightedScatterAdd, AccumulatesBothRoutingSlotsIntoOriginalRows) {
    DispatchWorkspace workspace(4, 4);
    build_dispatch_plan(example_routing(), workspace);
    Tensor output({4, 2});
    std::ranges::fill(output.values(), 1.0f);

    // Expert 0 handles tokens 0, 1, 3. Expert 1 adds to tokens 1 and 3.
    const std::size_t shape0[] = {3, 2};
    const float rows0[] = {10, -10, 10, 5, 20, 10};
    const std::size_t shape1[] = {2, 2};
    const float rows1[] = {0, 15, -10, 20};
    weighted_scatter_add(TensorView(shape0, rows0), 0, workspace, output);
    weighted_scatter_add(TensorView(shape1, rows1), 1, workspace, output);

    const float expected[] = {8, -6, 5, 12, 1, 1, 18, 12};
    for (std::size_t i = 0; i < output.size(); ++i) {
        EXPECT_FLOAT_EQ(output.values()[i], expected[i]) << "element " << i;
    }
}

TEST(WeightedScatterAdd, CombinesGatheredExpertResultsWithReusableBuffers) {
    DispatchWorkspace workspace(4, 5, 1);
    build_dispatch_plan(example_routing(), workspace);
    ExpertWorkspace scratch(4, 1);
    Tensor input({4, 1});
    std::iota(input.values().begin(), input.values().end(), 1.0f);
    Tensor buffer({4, 1});
    float storage[] = {42, 0, 0, 0, 0, 42};
    MutableTensorView output(input.get_shape(), std::span{storage}.subspan(1, 4));

    const std::size_t shape[] = {1, 1};
    const float one[] = {1};
    const TensorView identity(shape, one);
    for (std::size_t e = 0; e < workspace.counts.size(); ++e) {
        const auto tokens = gather_tokens(input, e, workspace);
        MutableTensorView result(tokens.get_shape(), buffer.values().first(tokens.size()));
        const float scale[] = {static_cast<float>(e + 1)};
        const ExpertWeights weights{identity, identity, TensorView(shape, scale)};
        expert_forward(tokens, weights, scratch, result);
        weighted_scatter_add(result, e, workspace, output);
    }

    // Each scalar expert computes (expert ID + 1) * SiLU(x) * x.
    const float combined_scales[] = {1.6f, 1.6f, 3.2f, 1.1f};
    for (std::size_t i = 0; i < input.size(); ++i) {
        const float x = input.values()[i];
        const float expected = combined_scales[i] * x * x / (1.0f + std::exp(-x));
        EXPECT_NEAR(output.values()[i], expected, 1e-5f);
    }
    EXPECT_EQ(storage[0], 42);
    EXPECT_EQ(storage[5], 42);
}

TEST(WeightedScatterAdd, ZeroWeightAndEmptyRangesLeaveResultsUntouched) {
    DispatchWorkspace workspace(1, 3);
    RouterOutput routing(1);
    routing.expert_ids[0] = {0, 1};
    routing.weights[0] = {1, 0};
    build_dispatch_plan(routing, workspace);
    Tensor output({1, 2});
    std::ranges::fill(output.values(), 5.0f);
    Tensor expert({1, 2});
    std::ranges::fill(expert.values(), 10.0f);
    weighted_scatter_add(expert, 1, workspace, output);
    weighted_scatter_add(Tensor({0, 2}), 2, workspace, output);
    EXPECT_EQ(output.values()[0], 5);
    EXPECT_EQ(output.values()[1], 5);

    DispatchWorkspace empty(0, 2);
    build_dispatch_plan(RouterOutput(0), empty);
    Tensor no_tokens({0, 2});
    EXPECT_NO_THROW(weighted_scatter_add(Tensor({0, 2}), 0, empty, no_tokens));
}

class ScatterValidation : public ::testing::Test {
protected:
    DispatchWorkspace workspace{4, 4};
    Tensor expert{{2, 2}};
    Tensor output{{4, 2}};

    void SetUp() override {
        build_dispatch_plan(example_routing(), workspace);
        std::ranges::fill(expert.values(), 10.0f);
        std::ranges::fill(output.values(), 7.0f);
    }

    void TearDown() override {
        EXPECT_TRUE(std::ranges::all_of(output.values(), [](float x) { return x == 7.0f; }));
    }
};

TEST_F(ScatterValidation, RejectsWrongShapesAndMalformedStorage) {
    EXPECT_THROW(weighted_scatter_add(Tensor({4}), 1, workspace, output), std::invalid_argument);
    EXPECT_THROW(weighted_scatter_add(Tensor({3, 2}), 1, workspace, output), std::invalid_argument);
    EXPECT_THROW(weighted_scatter_add(Tensor({2, 3}), 1, workspace, output), std::invalid_argument);
    Tensor wrong_batch({3, 2});
    EXPECT_THROW(weighted_scatter_add(expert, 1, workspace, wrong_batch), std::invalid_argument);
    Tensor zero_width({4, 0});
    EXPECT_THROW(weighted_scatter_add(Tensor({2, 0}), 1, workspace, zero_width), std::invalid_argument);
    const TensorView short_input(expert.get_shape(), expert.values().first(3));
    EXPECT_THROW(weighted_scatter_add(short_input, 1, workspace, output), std::invalid_argument);
    MutableTensorView short_output(output.get_shape(), output.values().first(7));
    EXPECT_THROW(weighted_scatter_add(expert, 1, workspace, short_output), std::invalid_argument);
}

TEST_F(ScatterValidation, RejectsPartialOverlap) {
    const TensorView partial(expert.get_shape(), output.values().subspan(1, 4));
    EXPECT_THROW(weighted_scatter_add(partial, 1, workspace, output), std::invalid_argument);
}

TEST_F(ScatterValidation, RejectsInvalidExpertAndDamagedPlan) {
    EXPECT_THROW(weighted_scatter_add(expert, workspace.counts.size(), workspace, output), std::out_of_range);
    workspace.offsets[2] = workspace.offsets[1] - 1;
    EXPECT_THROW(weighted_scatter_add(expert, 1, workspace, output), std::invalid_argument);
    workspace.offsets.clear();
    EXPECT_THROW(weighted_scatter_add(expert, 1, workspace, output), std::invalid_argument);
}

TEST_F(ScatterValidation, RejectsBadFinalAssignmentBeforeAnyWrites) {
    auto& last = workspace.assignments[workspace.offsets[2] - 1];
    last.token_index = 4;
    EXPECT_THROW(weighted_scatter_add(expert, 1, workspace, output), std::out_of_range);
    last.token_index = 3;
    for (float weight : {-0.1f, 1.1f, std::numeric_limits<float>::infinity(),
                         std::numeric_limits<float>::quiet_NaN()}) {
        last.weight = weight;
        EXPECT_THROW(weighted_scatter_add(expert, 1, workspace, output), std::invalid_argument);
    }
}

}  // namespace

#include "dispatch.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <initializer_list>
#include <limits>
#include <random>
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

}  // namespace

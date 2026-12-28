#include "expert.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <initializer_list>
#include <limits>
#include <stdexcept>
#include <utility>

namespace {

TensorView view(const Tensor& tensor) {
    return TensorView(tensor.get_shape(), tensor.values());
}

void expect_close(const Tensor& result, std::initializer_list<float> expected) {
    ASSERT_EQ(result.size(), expected.size());
    std::size_t i = 0;
    for (float value : expected) {
        EXPECT_NEAR(result.values()[i], value, 1e-6f + 1e-5f * std::abs(value)) << "Flat index " << i;
        ++i;
    }
}

void expect_unchanged(const Tensor& actual, const Tensor& before) {
    EXPECT_TRUE(std::ranges::equal(actual.get_shape(), before.get_shape()));
    EXPECT_TRUE(std::ranges::equal(actual.values(), before.values()));
}

void expect_rejected(const TensorInput auto& input, const ExpertWeights& weights,
                     ExpertWorkspace& workspace, Tensor& output) {
    const auto previous_workspace = workspace;
    const auto previous_output = output;
    EXPECT_THROW(expert_forward(input, weights, workspace, output), std::invalid_argument);
    expect_unchanged(workspace.gate, previous_workspace.gate);
    expect_unchanged(workspace.up, previous_workspace.up);
    expect_unchanged(workspace.activated, previous_workspace.activated);
    expect_unchanged(output, previous_output);
}

class ExpertTest : public ::testing::Test {
protected:
    // Keep the shapes and values alive for the lifetime of the borrowed weights.
    const std::size_t expand[2] = {4, 3};
    const std::size_t reduce[2] = {3, 4};
    const float gate[12] = {1, 0, -1, 0, 2, 1, 0.5f, 1, 0, -1, 1, 2};
    const float up[12] = {2, 0, 1, 1, -1, 0, 0, 1, 2, 1, 0.5f, 0};
    const float down[12] = {1, 0.5f, 0, -1, 0, 1, -2, 1, -1, 0, 1, 0.25f};
    ExpertWeights weights{TensorView(expand, gate), TensorView(expand, up), TensorView(reduce, down)};
    Tensor input{{2, 3}};
    ExpertWorkspace workspace{2, 4};
    Tensor output{{2, 3}};

    void SetUp() override {
        const float tokens[] = {1, -2, 0.5f, -1, 1, 2};
        std::ranges::copy(tokens, input.values().begin());
        std::ranges::fill(workspace.gate.values(), 11.0f);
        std::ranges::fill(workspace.up.values(), 12.0f);
        std::ranges::fill(workspace.activated.values(), 13.0f);
        std::ranges::fill(output.values(), 14.0f);
    }
};

TEST_F(ExpertTest, MatchesModelForgeProjectionsAndOutput) {
    const auto original = input;
    expert_forward(input, weights, workspace, output);

    // CPU float32 reference from ModelForge's modelforge.feed_forward.SwiGLU(3, 4).
    expect_close(workspace.gate, {0.5f, -3.5f, -1.5f, -2, -3, 4, 0.5f, 6});
    expect_close(workspace.up, {2.5f, 3, -1, 0, 0, -2, 5, -0.5f});
    expect_close(workspace.activated, {0.77807420f, -0.30777842f, 0.27363831f, 0,
                                     0, -7.85611010f, 1.55614841f, -2.99258232f});
    expect_close(output, {0.62418497f, -0.85505503f, -0.50443590f,
                         -0.93547273f, -13.960989f, 0.80800283f});
    expect_unchanged(input, original);
}

TEST_F(ExpertTest, ReusesBuffersForDifferentExpertsAndBorrowedTokens) {
    const auto* gate_data = workspace.gate.values().data();
    const auto* up_data = workspace.up.values().data();
    const auto* activated_data = workspace.activated.values().data();
    const auto* output_data = output.values().data();

    expert_forward(input, weights, workspace, output);
    std::swap(weights.gate_proj, weights.up_proj);
    expert_forward(view(input), weights, workspace, output);
    expect_close(output, {-3.84583664f, -10.8088522f, -0.75176507f,
                           0.65581036f, -7.05278111f, 2.20011258f});

    expert_forward(Tensor({2, 3}), weights, workspace, output);
    expect_close(output, {0, 0, 0, 0, 0, 0});
    EXPECT_EQ(workspace.gate.values().data(), gate_data);
    EXPECT_EQ(workspace.up.values().data(), up_data);
    EXPECT_EQ(workspace.activated.values().data(), activated_data);
    EXPECT_EQ(output.values().data(), output_data);
}

TEST_F(ExpertTest, ReusesWorkspaceForFewerTokensWithoutWritingInactiveRows) {
    expert_forward(input, weights, workspace, output);
    const auto before = workspace;
    std::ranges::fill(output.values(), 42.0f);

    // Process just the second token using the first row of each buffer.
    const std::size_t shape[] = {1, 3};
    const TensorView token(shape, input.values().last(3));
    MutableTensorView result(shape, output.values().first(3));
    expert_forward(token, weights, workspace, result);

    expect_close(output, {-0.93547273f, -13.960989f, 0.80800283f, 42, 42, 42});
    for (auto member : {&ExpertWorkspace::gate, &ExpertWorkspace::up, &ExpertWorkspace::activated}) {
        const auto rows = (workspace.*member).values();
        const auto previous = (before.*member).values();
        ASSERT_EQ(rows.size(), 8u);
        EXPECT_TRUE(std::ranges::equal(rows.first(4), previous.last(4)));
        EXPECT_TRUE(std::ranges::equal(rows.last(4), previous.last(4)));
    }
}

TEST_F(ExpertTest, EmptyBatchLeavesPreallocatedWorkspaceUntouched) {
    const auto before = workspace;
    Tensor result({0, 3});
    expert_forward(Tensor({0, 3}), weights, workspace, result);
    expect_unchanged(workspace.gate, before.gate);
    expect_unchanged(workspace.up, before.up);
    expect_unchanged(workspace.activated, before.activated);
}

TEST(ExpertForward, HandlesSingleTokenAtBothModelForgeWidths) {
    constexpr std::size_t hidden = 512;
    for (const std::size_t width : {768u, 2048u}) {
        SCOPED_TRACE(width);
        Tensor input({1, hidden});
        Tensor gate({width, hidden});
        Tensor up({width, hidden});
        Tensor down({hidden, width});
        ExpertWorkspace workspace(1, width);
        Tensor output({1, hidden});

        // Only the last intermediate feature contributes to the last output feature.
        input.values().back() = 1;
        gate.values().back() = -2;
        up.values().back() = 3;
        down.values().back() = 1;
        const ExpertWeights weights{view(gate), view(up), view(down)};
        expert_forward(input, weights, workspace, output);

        EXPECT_NEAR(output.values().back(), -0.71521753f, 1e-6f);
        EXPECT_TRUE(std::ranges::all_of(output.values().first(hidden - 1),
                                        [](float x) { return x == 0; }));
    }
}

TEST_F(ExpertTest, AcceptsNoRoutedTokensButStillValidatesWeights) {
    const Tensor empty({0, 3});
    ExpertWorkspace scratch(0, 4);
    Tensor result({0, 3});
    EXPECT_NO_THROW(expert_forward(empty, weights, scratch, result));
    EXPECT_TRUE(result.values().empty());

    weights.down_proj = TensorView(reduce, {});
    expect_rejected(empty, weights, scratch, result);
}

TEST_F(ExpertTest, RejectsMissingDimensionsBeforeIndexing) {
    expect_rejected(Tensor({}), weights, workspace, output);
    expect_rejected(Tensor({6}), weights, workspace, output);
    expect_rejected(Tensor({1, 2, 3}), weights, workspace, output);
    Tensor flat_output({6});
    expect_rejected(input, weights, workspace, flat_output);

    for (auto member : {&ExpertWeights::gate_proj, &ExpertWeights::up_proj, &ExpertWeights::down_proj}) {
        auto bad = weights;
        bad.*member = TensorView({}, {});
        expect_rejected(input, bad, workspace, output);
    }
}

TEST_F(ExpertTest, RejectsGateAndUpWeightsWithWrongOrientation) {
    const TensorView transposed(reduce, gate);
    auto bad = weights;
    bad.gate_proj = transposed;
    expect_rejected(input, bad, workspace, output);
    bad = weights;
    bad.up_proj = transposed;
    expect_rejected(input, bad, workspace, output);
}

TEST_F(ExpertTest, RejectsDownAndOutputThatAgreeOnTheWrongHiddenWidth) {
    // The final linear call alone would accept this [1, 4] projection and [2, 1] output.
    const Tensor narrow_down({1, 4});
    Tensor narrow_output({2, 1});
    weights.down_proj = view(narrow_down);
    expect_rejected(input, weights, workspace, narrow_output);
}

TEST_F(ExpertTest, RejectsWrongDownInputWidthOrOutputShape) {
    Tensor wrong_rows({3, 3});
    Tensor transposed({3, 2});
    expect_rejected(input, weights, workspace, wrong_rows);
    expect_rejected(input, weights, workspace, transposed);

    const Tensor bad_down({3, 5});
    weights.down_proj = view(bad_down);
    expect_rejected(input, weights, workspace, output);
}

TEST_F(ExpertTest, RejectsWrongWorkspaceDimensionsBeforeAnyProjection) {
    ExpertWorkspace wrong_rows(1, 4);
    ExpertWorkspace wrong_width(2, 3);
    expect_rejected(input, weights, wrong_rows, output);
    expect_rejected(input, weights, wrong_width, output);

    for (auto member : {&ExpertWorkspace::gate, &ExpertWorkspace::up, &ExpertWorkspace::activated}) {
        auto bad = workspace;
        bad.*member = Tensor({4, 2});
        expect_rejected(input, weights, bad, output);
    }
}

TEST_F(ExpertTest, RejectsZeroHiddenOrIntermediateWidth) {
    const Tensor zero_hidden({2, 0});
    const Tensor expand_empty({4, 0});
    const Tensor reduce_empty({0, 4});
    Tensor result({2, 0});
    const ExpertWeights no_hidden{view(expand_empty), view(expand_empty), view(reduce_empty)};
    expect_rejected(zero_hidden, no_hidden, workspace, result);

    const Tensor no_rows({0, 3});
    const Tensor no_columns({3, 0});
    const ExpertWeights no_features{view(no_rows), view(no_rows), view(no_columns)};
    ExpertWorkspace scratch(2, 0);
    expect_rejected(input, no_features, scratch, output);
}

TEST_F(ExpertTest, RejectsShortAndLongViewsAtEveryStage) {
    const Tensor storage({13});
    for (std::size_t count : {5u, 7u}) {
        expect_rejected(TensorView(input.get_shape(), storage.values().first(count)),
                        weights, workspace, output);
    }
    for (auto member : {&ExpertWeights::gate_proj, &ExpertWeights::up_proj, &ExpertWeights::down_proj}) {
        for (std::size_t count : {11u, 13u}) {
            auto bad = weights;
            bad.*member = TensorView((weights.*member).get_shape(), storage.values().first(count));
            expect_rejected(input, bad, workspace, output);
        }
    }
}

TEST_F(ExpertTest, RejectsOverflowingViewSize) {
    const auto huge = std::numeric_limits<std::size_t>::max() / 2 + 1;
    const std::size_t shape[] = {huge, 2};
    expect_rejected(TensorView(shape, {}), weights, workspace, output);
}

TEST_F(ExpertTest, RejectsInputOverlappingOutputOrWorkspace) {
    expect_rejected(input, weights, workspace, input);
    const TensorView partial(input.get_shape(), workspace.up.values().subspan(1, 6));
    expect_rejected(partial, weights, workspace, output);
}

TEST_F(ExpertTest, RejectsWeightsOverlappingAnEarlierWorkspaceWrite) {
    // A valid down projection can still be destroyed by writing the gate buffer.
    const Tensor tokens({4, 3});
    ExpertWorkspace scratch(4, 4);
    Tensor result({4, 3});
    weights.down_proj = TensorView(reduce, scratch.gate.values().subspan(2, 12));
    expect_rejected(tokens, weights, scratch, result);
}

TEST_F(ExpertTest, RejectsWeightsOverlappingOutput) {
    const Tensor tokens({4, 3});
    ExpertWorkspace scratch(4, 4);
    Tensor result({4, 3});
    weights.up_proj = TensorView(expand, result.values());
    expect_rejected(tokens, weights, scratch, result);
}

TEST(ExpertForward, AllowsSharedReadOnlyWeightsButRejectsOutputInWorkspace) {
    const Tensor input({2, 2});
    const TensorView shared = view(input);
    const ExpertWeights weights{shared, shared, shared};
    ExpertWorkspace workspace(2, 2);
    Tensor output({2, 2});

    EXPECT_NO_THROW(expert_forward(input, weights, workspace, output));
    expect_rejected(input, weights, workspace, workspace.gate);
    expect_rejected(input, weights, workspace, workspace.up);
    expect_rejected(input, weights, workspace, workspace.activated);
}

}  // namespace

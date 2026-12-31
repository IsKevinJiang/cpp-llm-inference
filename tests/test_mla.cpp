#include "mla.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <span>
#include <stdexcept>

namespace {

void expect_mla_close(std::span<const float> actual, std::span<const float> expected) {
    ASSERT_EQ(actual.size(), expected.size());
    for (std::size_t i = 0; i < actual.size(); ++i) {
        EXPECT_NEAR(actual[i], expected[i], 3e-6f + 1e-5f * std::abs(expected[i])) << i;
    }
}

// Fixed CPU float32 reference from ModelForge MLA(4, 3, 2, 8, 2).eval().
const float golden[] = {
    -0.407766998f, 1.560774446f, -0.916484833f, -0.515593410f,
    -0.420013607f, 1.007135987f, -0.879026055f, -0.543825626f,
    -0.095815606f, 0.657583237f, 0.012052789f, -0.058994353f,
    0.054351553f, 0.417045772f, -0.115129665f, 0.013996661f
};

struct TinyMLA {
    Tensor qd{{3, 4}}, qn{{3}}, qu{{8, 3}}, kd{{3, 4}}, kn{{3}}, ku{{4, 3}}, vu{{4, 3}};
    Tensor kr{{2, 4}}, wo{{4, 4}};
    Tensor x{{4, 4}}, y{{4, 4}};
    RoPECache rope{8, 2};
    MLAWorkspace workspace{4, 4, 2, 3, 2};

    TinyMLA() {
        std::size_t index = 0;
        for (auto* tensor : {&qd, &qn, &qu, &kd, &kn, &ku, &vu, &kr, &wo}) {
            for (std::size_t i = 0; i < tensor->size(); ++i) {
                tensor->values()[i] = (static_cast<float>((7 * i + 3 * index) % 17) - 8) / 8;
            }
            ++index;
        }
        const float data[] = {1, -0.5f, 0.25f, 1.5f, 2, -1, 3, 0, -1, 2, 0, 1, 4, 1, -2, 0.5f};
        std::ranges::copy(data, x.values().begin());
        std::ranges::fill(y.values(), 23.0f);
    }

    MLAWeights weights() const {
        const auto view = [](const Tensor& t) { return TensorView(t.get_shape(), t.values()); };
        return {view(qd), view(qn), view(qu), view(kd), view(kn), view(ku), view(vu), view(kr), view(wo)};
    }
};

TEST(MLATest, MatchesPyTorchAndPreservesInput) {
    TinyMLA m;
    const Tensor saved = m.x;
    mla_forward(m.x, m.weights(), m.rope, m.workspace, m.y);
    expect_mla_close(m.y.values(), golden);
    EXPECT_TRUE(std::ranges::equal(saved.values(), m.x.values()));
}

TEST(MLATest, PacksEachHeadsContentWithItsTokensSharedRotatedKey) {
    TinyMLA m;
    mla_forward(m.x, m.weights(), m.rope, m.workspace, m.y);
    const float latent[] = {
        0.331325859f, 1.180348396f, -0.036238767f,
        -0.228692442f, 1.029116035f, 0.119110651f,
        0.575753093f, -0.345451862f, -0.151135191f,
        0.748021722f, 0.151626036f, 0.106138222f
    };
    const float positions[] = {-0.906250000f, 0.062500000f, -5.211541653f, -1.407287836f,
                               1.639397860f, 2.124970436f, -0.370709062f, -1.714846849f};
    expect_mla_close(m.workspace.kv_latent.values(), latent);
    expect_mla_close(m.workspace.k_pos.values(), positions);

    for (std::size_t t = 0; t < 4; ++t) {
        for (std::size_t h = 0; h < 2; ++h) {
            const auto row = 2 * t + h;
            const auto key = m.workspace.keys.values().subspan(4 * row, 4);
            expect_mla_close(key.first(2), m.workspace.k_content.values().subspan(2 * row, 2));
            expect_mla_close(key.last(2), std::span{positions}.subspan(2 * t, 2));
        }
    }
}

TEST(MLATest, ShiftsRoPEAtLastValidOffsetWithoutAddingAPrefix) {
    TinyMLA m;
    std::array<float, 18> storage{};
    storage.fill(42.0f);
    const TensorView input(m.x.get_shape(), m.x.values());
    MutableTensorView output(m.y.get_shape(), std::span{storage}.subspan(1, 16));
    mla_forward(input, m.weights(), m.rope, m.workspace, output, 4);

    // A common rotation preserves QK dot products. Check the rotation itself too.
    expect_mla_close(output.values(), golden);
    const float x = -0.90625f;
    const float y = 0.0625f;
    const auto pos = m.workspace.k_pos.values();
    EXPECT_NEAR(pos[0], x * std::cos(4.0f) - y * std::sin(4.0f), 1e-6f);
    EXPECT_NEAR(pos[1], x * std::sin(4.0f) + y * std::cos(4.0f), 1e-6f);
    EXPECT_EQ(storage.front(), 42.0f);
    EXPECT_EQ(storage.back(), 42.0f);
}

TEST(MLATest, FutureTokensCannotChangeEarlierOutputsWhenWorkspaceIsReused) {
    TinyMLA m;
    mla_forward(m.x, m.weights(), m.rope, m.workspace, m.y);
    const Tensor first = m.y;
    std::ranges::fill(m.x.values().last(4), 0.0f);
    mla_forward(m.x, m.weights(), m.rope, m.workspace, m.y);
    expect_mla_close(m.y.values().first(12), first.values().first(12));
    EXPECT_FALSE(std::ranges::equal(m.y.values().last(4), first.values().last(4)));
}

TEST(MLATest, SingleTokenWithUnequalContentAndRotaryWidthsReturnsProjectedValue) {
    TinyMLA m;
    MLAWorkspace workspace(1, 4, 1, 3, 2);
    Tensor q_up({6, 3});
    auto weights = m.weights();
    weights.q_up = TensorView(q_up.get_shape(), q_up.values());
    const std::array<std::size_t, 2> shape{1, 4};
    const TensorView input(shape, m.x.values().first(4));
    Tensor output({1, 4});
    mla_forward(input, weights, m.rope, workspace, output, 7);
    expect_mla_close(workspace.merged.values(), workspace.values.values());
    expect_mla_close(output.values(), std::span{golden}.first(4));
}

TEST(MLATest, RejectsOutOfRangePositionsBeforeWriting) {
    TinyMLA m;
    const Tensor before = m.y;
    EXPECT_THROW(mla_forward(m.x, m.weights(), m.rope, m.workspace, m.y, 5), std::out_of_range);
    EXPECT_THROW(mla_forward(m.x, m.weights(), m.rope, m.workspace, m.y,
                             std::numeric_limits<std::size_t>::max()), std::out_of_range);
    EXPECT_TRUE(std::ranges::equal(before.values(), m.y.values()));
}

TEST(MLATest, RejectsWrongShapesAndTruncatedWeightsBeforeWriting) {
    TinyMLA m;
    const Tensor before = m.y;
    const Tensor wrong({2, 8});
    EXPECT_THROW(mla_forward(wrong, m.weights(), m.rope, m.workspace, m.y), std::invalid_argument);
    auto weights = m.weights();
    weights.o_proj = TensorView(m.wo.get_shape(), m.wo.values().first(15));
    EXPECT_THROW(mla_forward(m.x, weights, m.rope, m.workspace, m.y), std::invalid_argument);
    const RoPECache wrong_rope(8, 4);
    EXPECT_THROW(mla_forward(m.x, m.weights(), wrong_rope, m.workspace, m.y), std::invalid_argument);
    m.workspace.values = Tensor({2, 8});
    EXPECT_THROW(mla_forward(m.x, m.weights(), m.rope, m.workspace, m.y), std::invalid_argument);
    EXPECT_TRUE(std::ranges::equal(before.values(), m.y.values()));
}

TEST(MLATest, RejectsOverlappingInputsOutputsAndWorkspace) {
    TinyMLA m;
    const Tensor saved = m.x;
    const Tensor before = m.wo;
    EXPECT_THROW(mla_forward(m.x, m.weights(), m.rope, m.workspace, m.x), std::invalid_argument);
    EXPECT_THROW(mla_forward(m.x, m.weights(), m.rope, m.workspace, m.wo), std::invalid_argument);
    EXPECT_THROW(mla_forward(m.workspace.values, m.weights(), m.rope, m.workspace, m.y), std::invalid_argument);
    EXPECT_THROW(mla_forward(m.x, m.weights(), m.rope, m.workspace, m.workspace.merged), std::invalid_argument);
    EXPECT_TRUE(std::ranges::equal(saved.values(), m.x.values()));
    EXPECT_TRUE(std::ranges::equal(before.values(), m.wo.values()));
}

TEST(MLATest, RejectsInvalidWorkspaceDimensionsAndQueryWidthOverflow) {
    EXPECT_THROW(MLAWorkspace(0, 4, 2, 3, 2), std::invalid_argument);
    EXPECT_THROW(MLAWorkspace(1, 4, 0, 3, 2), std::invalid_argument);
    EXPECT_THROW(MLAWorkspace(1, 4, 3, 3, 2), std::invalid_argument);
    EXPECT_THROW(MLAWorkspace(1, 4, 2, 3, 3), std::invalid_argument);
    EXPECT_THROW(MLAWorkspace(1, 4, 2, 3, std::numeric_limits<std::size_t>::max() - 1), std::length_error);
}

}  // namespace

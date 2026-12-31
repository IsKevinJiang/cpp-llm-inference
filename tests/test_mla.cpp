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

TEST(MLACacheTest, AppendsSingleAndMultipleRowsAndResetsWithoutReallocation) {
    MLACache cache(3, 3, 2);
    const auto* latents = cache.kv_latent.values().data();
    const auto* positions = cache.k_pos.values().data();
    EXPECT_EQ(cache.capacity(), 3u);
    EXPECT_EQ(cache.length, 0u);

    const float data[] = {1, 2, 3, 4, 5, 6, 7, 8, 9};
    const float pos[] = {10, 11, 12, 13, 14, 15};
    const std::array<std::size_t, 2> one_latent{1, 3}, one_pos{1, 2};
    const std::array<std::size_t, 2> two_latents{2, 3}, two_pos{2, 2};
    const TensorView first(one_latent, std::span{data}.first(3));
    const TensorView first_pos(one_pos, std::span{pos}.first(2));
    cache.append(first, first_pos);
    EXPECT_EQ(cache.length, 1u);
    cache.append(TensorView(two_latents, std::span{data}.last(6)), TensorView(two_pos, std::span{pos}.last(4)));
    EXPECT_EQ(cache.length, 3u);
    EXPECT_THROW(cache.append(first, first_pos), std::out_of_range);
    EXPECT_TRUE(std::ranges::equal(cache.kv_latent.values(), data));
    EXPECT_TRUE(std::ranges::equal(cache.k_pos.values(), pos));

    cache.reset();
    EXPECT_EQ(cache.length, 0u);
    cache.append(TensorView(one_latent, std::span{data}.last(3)), TensorView(one_pos, std::span{pos}.last(2)));
    EXPECT_EQ(cache.length, 1u);
    EXPECT_EQ(cache.kv_latent.values().data(), latents);
    EXPECT_EQ(cache.k_pos.values().data(), positions);
    EXPECT_EQ(latents[0], 7.0f);
    EXPECT_EQ(positions[0], 14.0f);
}

TEST(MLACacheTest, RejectsInvalidDimensionsAndBadAppendsBeforeWriting) {
    EXPECT_THROW(MLACache(0, 3, 2), std::invalid_argument);
    EXPECT_THROW(MLACache(4, 0, 2), std::invalid_argument);
    EXPECT_THROW(MLACache(4, 3, 0), std::invalid_argument);
    EXPECT_THROW(MLACache(4, 3, 3), std::invalid_argument);
    EXPECT_THROW(MLACache(std::numeric_limits<std::size_t>::max(), 3, 2), std::length_error);

    MLACache cache(4, 3, 2);
    Tensor c({1, 3}), p({1, 2});
    std::ranges::fill(c.values(), 9.0f);
    std::ranges::fill(p.values(), 8.0f);
    const TensorView short_row(c.get_shape(), c.values().first(2));
    const TensorView alias(p.get_shape(), cache.kv_latent.values().first(2));
    EXPECT_THROW(cache.append(Tensor({0, 3}), Tensor({0, 2})), std::invalid_argument);
    EXPECT_THROW(cache.append(Tensor({3}), p), std::invalid_argument);
    EXPECT_THROW(cache.append(c, Tensor({2, 2})), std::invalid_argument);
    EXPECT_THROW(cache.append(Tensor({1, 4}), p), std::invalid_argument);
    EXPECT_THROW(cache.append(c, Tensor({1, 4})), std::invalid_argument);
    EXPECT_THROW(cache.append(short_row, p), std::invalid_argument);
    EXPECT_THROW(cache.append(c, alias), std::invalid_argument);
    EXPECT_EQ(cache.length, 0u);
    EXPECT_EQ(cache.kv_latent.values()[0], 0.0f);
    EXPECT_EQ(cache.k_pos.values()[0], 0.0f);
    cache.length = std::numeric_limits<std::size_t>::max();
    EXPECT_THROW(cache.append(c, p), std::out_of_range);
}

// Check each chunk immediately, including the committed cache prefix.
void check_chunk(TinyMLA& m, MLACache& cache, MLAWorkspace& ws, bool absorbed) {
    const auto begin = cache.length;
    const auto count = ws.q.get_shape()[0];
    const std::array<std::size_t, 2> shape{count, 4};
    const TensorView input(shape, m.x.values().subspan(begin * 4, count * 4));
    MutableTensorView output(shape, m.y.values().subspan(begin * 4, count * 4));
    if (absorbed) {
        mla_forward_cached_absorbed(input, m.weights(), m.rope, ws, cache, output);
    } else {
        mla_forward_cached(input, m.weights(), m.rope, ws, cache, output);
    }
    ASSERT_EQ(cache.length, begin + count);
    expect_mla_close(output.values(), std::span{golden}.subspan(begin * 4, count * 4));
    expect_mla_close(cache.kv_latent.values().first(cache.length * 3),
                     m.workspace.kv_latent.values().first(cache.length * 3));
    expect_mla_close(cache.k_pos.values().first(cache.length * 2),
                     m.workspace.k_pos.values().first(cache.length * 2));
}

TEST(MLACacheTest, EveryPartitionMatchesUncachedAndPyTorchOnBothPaths) {
    TinyMLA m;
    Tensor reference({4, 4});
    mla_forward(m.x, m.weights(), m.rope, m.workspace, reference);
    MLACache cache(4, 3, 2);
    for (bool absorbed : {false, true}) {
        // The three boundaries between four tokens give eight possible chunk schedules.
        for (unsigned mask = 0; mask < 8; ++mask) {
            SCOPED_TRACE(::testing::Message() << "absorbed=" << absorbed << " mask=" << mask);
            cache.reset();
            std::ranges::fill(m.y.values(), std::numeric_limits<float>::quiet_NaN());
            for (std::size_t end = 1; end <= 4; ++end) {
                if (end == 4 || (mask & (1u << (end - 1)))) {
                    MLAWorkspace ws(end - cache.length, 4, 2, 3, 2);
                    check_chunk(m, cache, ws, absorbed);
                }
            }
            expect_mla_close(m.y.values(), reference.values());
        }
    }
}

TEST(MLACacheTest, ExpandedAndAbsorbedCallsShareHistoryAcrossPrefillAndDecode) {
    TinyMLA m;
    Tensor reference({4, 4});
    mla_forward(m.x, m.weights(), m.rope, m.workspace, reference);
    MLACache cache(8, 3, 2);
    MLAWorkspace prefill(2, 4, 2, 3, 2);
    MLAWorkspace decode(1, 4, 2, 3, 2);
    for (bool start_absorbed : {false, true}) {
        cache.reset();
        check_chunk(m, cache, prefill, start_absorbed);
        check_chunk(m, cache, decode, !start_absorbed);
        check_chunk(m, cache, decode, start_absorbed);
        expect_mla_close(m.y.values(), reference.values());
    }
}

TEST(MLACacheTest, AbsorbedDecodeReusesScratchWithoutExpandingHistoryOrReadingUnusedRows) {
    TinyMLA m;
    Tensor reference({4, 4});
    mla_forward(m.x, m.weights(), m.rope, m.workspace, reference);
    MLACache cache(8, 3, 2);
    MLAWorkspace ws(1, 4, 2, 3, 2);
    std::ranges::fill(cache.kv_latent.values(), std::numeric_limits<float>::quiet_NaN());
    std::ranges::fill(cache.k_pos.values(), std::numeric_limits<float>::quiet_NaN());
    check_chunk(m, cache, ws, true);
    const auto* scores = ws.scores.data();
    for (int t = 1; t < 4; ++t) {
        check_chunk(m, cache, ws, true);
        EXPECT_EQ(ws.scores.data(), scores);
    }
    EXPECT_TRUE(ws.history_content.empty());
    EXPECT_TRUE(ws.history_keys.empty());
    EXPECT_TRUE(ws.history_values.empty());
}

TEST(MLACacheTest, AbsorptionHandlesDistinctHeadLatentAndRotaryWidths) {
    // d = 3, L = 5, R = 4. The attention scale must stay 1/sqrt(7).
    Tensor qd({5, 6}), qn({5}), qu({14, 5}), kd({5, 6}), kn({5});
    Tensor ku({6, 5}), vu({6, 5}), kr({4, 6}), wo({6, 6}), input({6, 6});
    std::size_t index = 0;
    for (auto* tensor : {&qd, &qn, &qu, &kd, &kn, &ku, &vu, &kr, &wo, &input}) {
        for (auto& value : tensor->values()) {
            value = std::sin(static_cast<float>(++index)) * 0.5f;
        }
    }
    const auto view = [](const Tensor& tensor) { return TensorView(tensor.get_shape(), tensor.values()); };
    const MLAWeights weights{view(qd), view(qn), view(qu), view(kd), view(kn), view(ku), view(vu), view(kr), view(wo)};
    const RoPECache rope(6, 4);
    Tensor full({6, 6}), chunk({2, 6});
    MLAWorkspace reference(6, 6, 2, 5, 4), ws(2, 6, 2, 5, 4);
    MLACache cache(6, 5, 4);
    mla_forward(input, weights, rope, reference, full);
    for (std::size_t offset = 0; offset < full.size(); offset += chunk.size()) {
        const TensorView x(chunk.get_shape(), input.values().subspan(offset, chunk.size()));
        mla_forward_cached_absorbed(x, weights, rope, ws, cache, chunk);
        expect_mla_close(chunk.values(), full.values().subspan(offset, chunk.size()));
    }
}

TEST(MLACacheTest, ExpandedDecodePreservesBorrowedWorkspaceShapes) {
    TinyMLA m;
    MLAWorkspace ws(1, 4, 2, 3, 2);
    MLACache cache(4, 3, 2);
    const auto shape = ws.values.get_shape();
    for (std::size_t t = 0; t < 4; ++t) {
        const TensorView input(shape, m.x.values().subspan(t * 4, 4));
        MutableTensorView output(shape, m.y.values().subspan(t * 4, 4));
        mla_forward_cached(input, m.weights(), m.rope, ws, cache, output);
        EXPECT_EQ(shape.data(), ws.values.get_shape().data());
    }
    expect_mla_close(m.y.values(), golden);
}

TEST(MLACacheTest, FailedAttentionDoesNotCommitAndCanBeRetried) {
    for (bool absorbed : {false, true}) {
        TinyMLA m;
        MLACache cache(4, 3, 2);
        MLAWorkspace ws(2, 4, 2, 3, 2);
        Tensor reference({4, 4});
        mla_forward(m.x, m.weights(), m.rope, m.workspace, reference);
        check_chunk(m, cache, ws, absorbed);

        Tensor bad({2, 4}), output({2, 4});
        bad.values().back() = std::numeric_limits<float>::quiet_NaN();
        std::ranges::fill(output.values(), 42.0f);
        if (absorbed) {
            EXPECT_THROW(mla_forward_cached_absorbed(bad, m.weights(), m.rope, ws, cache, output), std::domain_error);
        } else {
            EXPECT_THROW(mla_forward_cached(bad, m.weights(), m.rope, ws, cache, output), std::domain_error);
        }
        ASSERT_EQ(cache.length, 2u);
        EXPECT_TRUE(std::ranges::all_of(output.values(), [](float x) { return x == 42.0f; }));
        check_chunk(m, cache, ws, absorbed);
        expect_mla_close(m.y.values(), reference.values());
    }
}

TEST(MLACacheTest, ChecksCapacityAndRoPELimitIndependently) {
    TinyMLA m;
    MLACache too_small(3, 3, 2);
    MLACache cache(8, 3, 2);
    const RoPECache short_rope(6, 2);
    EXPECT_THROW(mla_forward_cached(m.x, m.weights(), m.rope, m.workspace, too_small, m.y), std::out_of_range);
    EXPECT_EQ(too_small.length, 0u);
    mla_forward_cached_absorbed(m.x, m.weights(), short_rope, m.workspace, cache, m.y);
    const auto before = cache.kv_latent;
    const auto output = m.y;
    EXPECT_THROW(mla_forward_cached(m.x, m.weights(), short_rope, m.workspace, cache, m.y), std::out_of_range);
    EXPECT_EQ(cache.length, 4u);
    EXPECT_TRUE(std::ranges::equal(cache.kv_latent.values(), before.values()));
    EXPECT_TRUE(std::ranges::equal(m.y.values(), output.values()));
    mla_forward_cached(m.x, m.weights(), m.rope, m.workspace, cache, m.y);
    EXPECT_EQ(cache.length, 8u);
    EXPECT_THROW(mla_forward_cached_absorbed(m.x, m.weights(), m.rope, m.workspace, cache, m.y), std::out_of_range);
    EXPECT_EQ(cache.length, 8u);
}

TEST(MLACacheTest, RejectsMismatchedAndAliasedStorageBeforeWriting) {
    TinyMLA m;
    MLACache wrong(8, 4, 2);
    MLACache cache(8, 3, 2);
    const auto before = m.y;
    EXPECT_THROW(mla_forward_cached(m.x, m.weights(), m.rope, m.workspace, wrong, m.y), std::invalid_argument);
    const TensorView input(m.x.get_shape(), cache.kv_latent.values().subspan(2, 16));
    MutableTensorView output(m.y.get_shape(), cache.k_pos.values());
    EXPECT_THROW(mla_forward_cached_absorbed(input, m.weights(), m.rope, m.workspace, cache, m.y),
                 std::invalid_argument);
    EXPECT_THROW(mla_forward_cached(m.x, m.weights(), m.rope, m.workspace, cache, output), std::invalid_argument);
    auto weights = m.weights();
    weights.o_proj = TensorView(m.wo.get_shape(), cache.kv_latent.values().last(16));
    EXPECT_THROW(mla_forward_cached(m.x, weights, m.rope, m.workspace, cache, m.y), std::invalid_argument);
    EXPECT_EQ(cache.length, 0u);
    EXPECT_TRUE(std::ranges::equal(before.values(), m.y.values()));
}

}  // namespace

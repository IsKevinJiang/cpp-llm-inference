#include "rope.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numeric>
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

TEST(RoPECacheTest, StoresOneAnglePerPositionAndFeaturePair) {
    const RoPECache cache(5, 8, 16.0f);
    const std::size_t shape[] = {5, 4};
    ASSERT_TRUE(std::ranges::equal(cache.cos_cache.get_shape(), shape));
    ASSERT_TRUE(std::ranges::equal(cache.sin_cache.get_shape(), shape));

    // With base 16 and eight features, each successive frequency halves.
    const double frequencies[] = {1.0, 0.5, 0.25, 0.125};
    for (std::size_t pos = 0; pos < 5; ++pos) {
        for (std::size_t pair = 0; pair < 4; ++pair) {
            const double angle = static_cast<double>(pos) * frequencies[pair];
            const std::size_t index = pos * 4 + pair;
            EXPECT_NEAR(cache.cos_cache.values()[index], std::cos(angle), 1e-6) << index;
            EXPECT_NEAR(cache.sin_cache.values()[index], std::sin(angle), 1e-6) << index;
        }
    }
}

TEST(RoPECacheTest, RejectsEmptyContextAndInvalidRotaryDimensions) {
    EXPECT_THROW(RoPECache(0, 4), std::invalid_argument);
    EXPECT_THROW(RoPECache(8, 0), std::invalid_argument);
    EXPECT_THROW(RoPECache(8, 3), std::invalid_argument);
}

TEST(RoPECacheTest, RejectsNonpositiveAndNonfiniteBases) {
    const float inf = std::numeric_limits<float>::infinity();
    for (float base : {0.0f, -1.0f, inf, -inf, std::numeric_limits<float>::quiet_NaN()}) {
        EXPECT_THROW(RoPECache(8, 4, base), std::invalid_argument) << base;
    }
}

TEST(RoPERow, PositionZeroIsIdentityForOnePair) {
    const RoPECache cache(1, 2);
    float row[] = {-2, 3};

    apply_rope_row(row, cache, 0);

    EXPECT_EQ(row[0], -2);
    EXPECT_EQ(row[1], 3);
}

TEST(RoPERow, RotatesSplitHalvesUsingBothOriginalValues) {
    RoPECache cache(2, 4);
    // Give the two pairs opposite quarter turns at position 1.
    cache.cos_cache.values()[2] = 0;
    cache.cos_cache.values()[3] = 0;
    cache.sin_cache.values()[2] = 1;
    cache.sin_cache.values()[3] = -1;
    float row[] = {1, 2, 3, 4};

    apply_rope_row(row, cache, 1);

    const float expected[] = {-3, 4, 1, -2};
    EXPECT_TRUE(std::ranges::equal(row, expected));
}

TEST(RoPERow, PreservesLengthAndRelativePositionInAttentionScores) {
    const RoPECache cache(32, 8);
    const std::array<float, 8> q{1, -2, 3, 0, 0.25f, 2, -1, 1};
    const std::array<float, 8> k{0, 1, 2, -3, -1, 0.75f, 4, 1};
    auto dot = [](const auto& x, const auto& y) {
        return std::inner_product(x.begin(), x.end(), y.begin(), 0.0);
    };
    auto score = [&](std::size_t shift) {
        auto query = q;
        auto key = k;
        apply_rope_row(query, cache, 7 + shift);
        apply_rope_row(key, cache, 2 + shift);
        EXPECT_NEAR(dot(query, query), dot(q, q), 1e-5);
        EXPECT_NEAR(dot(key, key), dot(k, k), 1e-5);
        return dot(query, key);
    };

    EXPECT_NEAR(score(0), score(24), 1e-5);
}

TEST(RoPERow, RejectsEmptyOddAndMismatchedWidths) {
    const RoPECache cache(2, 4);
    float row[] = {1, 2, 3, 4, 5, 6};
    EXPECT_THROW(apply_rope_row({}, cache, 1), std::invalid_argument);
    EXPECT_THROW(apply_rope_row(std::span{row}.first(5), cache, 1), std::invalid_argument);
    EXPECT_THROW(apply_rope_row(std::span{row}.first(2), cache, 1), std::invalid_argument);
    EXPECT_THROW(apply_rope_row(row, cache, 1), std::invalid_argument);
}

TEST(RoPERow, RejectsPositionPastCacheWithoutWriting) {
    const RoPECache cache(2, 4);
    std::array<float, 4> row{1, -2, 3, 4};
    const auto before = row;
    EXPECT_THROW(apply_rope_row(row, cache, 2), std::out_of_range);
    EXPECT_EQ(row, before);
}

TEST(RoPETensor, MatchesModelForgeAcrossTokensAndHeadsWithOffset) {
    const RoPECache cache(8, 4);
    Tensor queries({2, 2, 6});
    const float input[] = {
        10, 11, 1, -2, 3, 0.5f,
        12, 13, -1, 2, 4, 0,
        14, 15, 3, 0, 2, -1,
        16, 17, 0.5f, -1.5f, -2, 4
    };
    std::ranges::copy(input, queries.values().begin());

    apply_rope(queries, cache, 6);

    // ModelForge RotaryEmbedding(4, 8) on the last four features at positions 6 and 7.
    const float expected[] = {
        1.798416734f, -2.026383162f, 2.601095200f, 0.379172266f,
        0.157491684f, 1.996401072f, 4.120096684f, 0.119928010f,
        0.947733641f, 0.069942847f, 3.478764296f, -0.997551024f,
        1.690924287f, -1.776098013f, -1.179311275f, 3.885289907f
    };
    for (std::size_t row = 0; row < 4; ++row) {
        const auto head = queries.values().subspan(row * 6, 6);
        EXPECT_EQ(head[0], input[row * 6]);
        EXPECT_EQ(head[1], input[row * 6 + 1]);
        expect_close(head.last(4), std::span{expected}.subspan(row * 4, 4));
    }
}

TEST(RoPETensor, MatchesModelForgeSharedKeysInsideBorrowedStorage) {
    const RoPECache cache(8, 4);
    const std::size_t shape[] = {2, 1, 4};
    float storage[] = {-99, 1, 2, 3, 4, -2, 3, 1, -4, 99};
    MutableTensorView keys(shape, std::span{storage}.subspan(1, 8));

    apply_rope(keys, cache, 6);

    // Shared keys from the same PyTorch forward pass as the queries above.
    const float expected[] = {1.798416734f, 1.756545067f, 2.601095200f, 4.112730026f,
                              -2.164791107f, 3.272424459f, -0.560070932f, -3.780375481f};
    expect_close(keys.values(), expected);
    EXPECT_EQ(storage[0], -99);
    EXPECT_EQ(storage[9], 99);
}

TEST(RoPETensor, PrefillAndSingleTokenDecodeMatchOnePassAtContextLimit) {
    const RoPECache cache(2048, 64);
    Tensor queries({2048, 8, 64});
    for (std::size_t i = 0; i < queries.size(); ++i) {
        queries.values()[i] = static_cast<float>(i % 31) - 15.0f;
    }
    Tensor chunked = queries;
    constexpr std::size_t token_width = 8 * 64;
    const std::size_t prompt_shape[] = {2047, 8, 64};
    const std::size_t token_shape[] = {1, 8, 64};
    MutableTensorView prompt(prompt_shape, chunked.values().first(2047 * token_width));
    MutableTensorView token(token_shape, chunked.values().last(token_width));

    apply_rope(queries, cache);
    apply_rope(prompt, cache, 0);
    apply_rope(token, cache, 2047);

    EXPECT_TRUE(std::ranges::equal(queries.values(), chunked.values()));
}

TEST(RoPETensor, AllowsEmptySequenceAtEndOfCache) {
    const RoPECache cache(4, 4);
    Tensor empty({0, 2, 4});
    EXPECT_NO_THROW(apply_rope(empty, cache, 4));
    EXPECT_TRUE(empty.values().empty());
    EXPECT_THROW(apply_rope(empty, cache, 5), std::out_of_range);
}

TEST(RoPEValidation, RejectsNonThreeDimensionalInputs) {
    const RoPECache cache(2, 4);
    Tensor matrix({2, 4});
    Tensor batched({1, 2, 1, 4});
    EXPECT_THROW(apply_rope(matrix, cache), std::invalid_argument);
    EXPECT_THROW(apply_rope(batched, cache), std::invalid_argument);
}

TEST(RoPEValidation, RejectsMissingHeadsAndUndersizedHeads) {
    const RoPECache cache(2, 4);
    Tensor no_heads({2, 0, 4});
    Tensor no_features({2, 1, 0});
    Tensor narrow({2, 1, 3});
    EXPECT_THROW(apply_rope(no_heads, cache), std::invalid_argument);
    EXPECT_THROW(apply_rope(no_features, cache), std::invalid_argument);
    EXPECT_THROW(apply_rope(narrow, cache), std::invalid_argument);
}

TEST(RoPEValidation, RejectsInvalidPositionRangesBeforeAnyRotation) {
    const RoPECache cache(4, 4);
    Tensor input({2, 2, 4});
    std::iota(input.values().begin(), input.values().end(), 1.0f);
    const Tensor before = input;

    // The first token fits at position 3 but the second would run off the end.
    EXPECT_THROW(apply_rope(input, cache, 3), std::out_of_range);
    EXPECT_TRUE(std::ranges::equal(input.values(), before.values()));
    EXPECT_THROW(apply_rope(input, cache, std::numeric_limits<std::size_t>::max()), std::out_of_range);
    EXPECT_TRUE(std::ranges::equal(input.values(), before.values()));
}

TEST(RoPEValidation, RejectsShortLongAndOverflowingViewsBeforeWriting) {
    const RoPECache cache(4, 4);
    Tensor storage({12});
    std::iota(storage.values().begin(), storage.values().end(), 1.0f);
    const Tensor before = storage;
    const std::size_t shape[] = {2, 1, 4};
    const std::size_t huge_shape[] = {2, std::numeric_limits<std::size_t>::max() / 4 + 2, 4};
    MutableTensorView short_view(shape, storage.values().first(7));
    MutableTensorView long_view(shape, storage.values());
    MutableTensorView overflowing(huge_shape, storage.values().first(8));

    EXPECT_THROW(apply_rope(short_view, cache, 1), std::invalid_argument);
    EXPECT_THROW(apply_rope(long_view, cache, 1), std::invalid_argument);
    EXPECT_THROW(apply_rope(overflowing, cache, 1), std::invalid_argument);
    EXPECT_TRUE(std::ranges::equal(storage.values(), before.values()));
}

TEST(RoPEValidation, RejectsMalformedCachesForRowsAndTensors) {
    Tensor input({1, 1, 4});
    std::iota(input.values().begin(), input.values().end(), 1.0f);
    const Tensor before = input;
    const auto check = [&](const RoPECache& cache) {
        EXPECT_THROW(apply_rope_row(input.values(), cache, 1), std::invalid_argument);
        EXPECT_THROW(apply_rope(input, cache, 1), std::invalid_argument);
        EXPECT_TRUE(std::ranges::equal(input.values(), before.values()));
    };

    RoPECache cache(4, 4);
    cache.sin_cache = Tensor({8});
    check(cache);
    cache.sin_cache = Tensor({3, 2});
    check(cache);
    cache.sin_cache = Tensor({4, 1});
    check(cache);
    cache.sin_cache = Tensor({4, 2});
    cache.cos_cache = Tensor({8});
    check(cache);
    cache.cos_cache = Tensor({4, 0});
    cache.sin_cache = Tensor({4, 0});
    check(cache);
}

TEST(RoPEValidation, RejectsAliasingEitherCacheForRowsAndTensors) {
    RoPECache cache(4, 4);
    const std::size_t shape[] = {1, 1, 4};
    for (Tensor* table : {&cache.cos_cache, &cache.sin_cache}) {
        const Tensor before = *table;
        MutableTensorView view(shape, table->values().subspan(1, 4));

        EXPECT_THROW(apply_rope_row(view.values(), cache, 1), std::invalid_argument);
        EXPECT_THROW(apply_rope(view, cache, 1), std::invalid_argument);
        EXPECT_TRUE(std::ranges::equal(table->values(), before.values()));
    }
}

}  // namespace

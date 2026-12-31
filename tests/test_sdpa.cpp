#include "sdpa.hpp"
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numeric>
#include <span>
#include <stdexcept>
#include <vector>

namespace {

TEST(SDPASoftmax, HandlesLargeAndEqualLogitsWithoutOverflow) {
    float row[] = {10000, 10001, 10000};
    softmax_inplace(row);
    const double e = std::exp(1.0);
    EXPECT_NEAR(row[0], 1 / (2 + e), 1e-6);
    EXPECT_NEAR(row[1], e / (2 + e), 1e-6);
    EXPECT_FLOAT_EQ(row[2], row[0]);
    float tied[] = {-10000, -10000};
    softmax_inplace(tied);
    EXPECT_FLOAT_EQ(tied[0], 0.5f);
    EXPECT_FLOAT_EQ(tied[1], 0.5f);
    float single[] = {0};
    softmax_inplace(single);
    EXPECT_EQ(single[0], 1);
}

TEST(SDPASoftmax, RejectsEmptyAndNonfiniteRowsBeforeWriting) {
    EXPECT_THROW(softmax_inplace({}), std::invalid_argument);
    const float inf = std::numeric_limits<float>::infinity();
    for (const auto bad : {inf, -inf, std::numeric_limits<float>::quiet_NaN()}) {
        float row[] = {2, bad};
        EXPECT_THROW(softmax_inplace(row), std::domain_error);
        EXPECT_EQ(row[0], 2);
    }
}

TEST(SDPATest, MasksFutureTokensAndOverwritesAllOutputChannels) {
    const std::size_t q_shape[] = {3, 1, 1};
    const std::size_t v_shape[] = {3, 1, 2};
    const float q[] = {0, 1, 0};
    const float k[] = {0, 2, 10000};
    const float v[] = {1, 6, 3, 4, 8, 2};
    Tensor out({3, 1, 2});
    std::ranges::fill(out.values(), -100.0f);

    sdpa(TensorView(q_shape, q), TensorView(q_shape, k), TensorView(v_shape, v), out, 0.5f);

    const double prob = std::exp(1.0) / (1 + std::exp(1.0));
    EXPECT_EQ(out.values()[0], 1);
    EXPECT_EQ(out.values()[1], 6);
    EXPECT_NEAR(out.values()[2], 1 + 2 * prob, 1e-6);
    EXPECT_NEAR(out.values()[3], 6 - 2 * prob, 1e-6);
    EXPECT_NEAR(out.values()[4], 4, 1e-6);
    EXPECT_NEAR(out.values()[5], 4, 1e-6);
}

TEST(SDPATest, ChunkOffsetAndSharedHeadsMatchAnIndependentDenseReference) {
    for (const std::size_t kv_heads : std::array<std::size_t, 2>{1, 3}) {
        Tensor q({3, 3, 5});
        Tensor k({7, kv_heads, 5});
        Tensor v({7, kv_heads, 2});
        Tensor y({3, 3, 2});
        for (auto* tensor : {&q, &k, &v}) {
            for (std::size_t i = 0; i < tensor->size(); ++i) {
                tensor->values()[i] = std::sin(0.41f * static_cast<float>(i));
            }
        }

        sdpa(q, k, v, y, 0.25f, 4);

        for (std::size_t t = 0; t < 3; ++t) {
            for (std::size_t h = 0; h < 3; ++h) {
                std::array<double, 7> mass{};
                double total = 0;
                for (std::size_t j = 0; j < 7; ++j) {
                    double dot = 0;
                    for (std::size_t d = 0; d < 5; ++d) {
                        const std::size_t qi[] = {t, h, d};
                        const std::size_t ki[] = {j, h % kv_heads, d};
                        dot += static_cast<double>(q.at(qi)) * k.at(ki);
                    }
                    mass[j] = j > 4 + t ? 0 : std::exp(dot / 4);
                    total += mass[j];
                }
                for (std::size_t d = 0; d < 2; ++d) {
                    double expected = 0;
                    for (std::size_t j = 0; j < 7; ++j) {
                        const std::size_t vi[] = {j, h % kv_heads, d};
                        expected += mass[j] * v.at(vi) / total;
                    }
                    const std::size_t oi[] = {t, h, d};
                    EXPECT_NEAR(y.at(oi), expected, 2e-6) << t << " " << h << " " << d;
                }
            }
        }
    }
}

TEST(SDPATest, MatchesPyTorchAfterLargeUniformScoreShift) {
    // One query sees all eight tokens. Each output channel sums the attention
    // probabilities of four tokens. PyTorch SDPA gives the same result for both shifts.
    Tensor q({1, 1, 1});
    q.values()[0] = 1.0f;
    Tensor k({8, 1, 1});
    const float scores[] = {2, 4, 6, 3, 5, 8, 9, 1};
    const std::size_t v_shape[] = {8, 1, 2};
    const float values[] = {1, 0, 1, 0, 1, 0, 1, 0, 0, 1, 0, 1, 0, 1, 0, 1};
    const TensorView v(v_shape, values);
    Tensor out({1, 1, 2});

    for (float shift : {0.0f, 10000.0f}) {
        SCOPED_TRACE(shift);
        for (std::size_t i = 0; i < k.size(); ++i) {
            k.values()[i] = scores[i] + shift;
        }
        sdpa(q, k, v, out, 1.0f, 7);

        EXPECT_NEAR(out.values()[0], 0.0414226614f, 1e-6f);
        EXPECT_NEAR(out.values()[1], 0.958577335f, 1e-6f);
    }
}

TEST(SDPATest, SingleDecodeSeesHistoryAndStaysInsideBorrowedOutput) {
    Tensor q({1, 1, 4});
    Tensor k({4, 1, 4});
    Tensor v({4, 1, 1});
    std::iota(v.values().begin(), v.values().end(), 1.0f);
    const std::size_t shape[] = {1, 1, 1};
    std::array<float, 3> storage{20, 30, 40};
    MutableTensorView out(shape, std::span{storage}.subspan(1, 1));
    sdpa(q, k, v, out, 0.5f, 3);
    EXPECT_EQ(storage, (std::array<float, 3>{20, 2.5f, 40}));
}

TEST(SDPAValidation, RejectsBadScaleOffsetAndDimensionsBeforeWriting) {
    Tensor q({2, 2, 2});
    Tensor out({2, 2, 2});
    std::ranges::fill(out.values(), 19.0f);
    const Tensor saved = out;
    for (const float scale : {0.f, -1.f, std::numeric_limits<float>::infinity(),
                              std::numeric_limits<float>::quiet_NaN()}) {
        EXPECT_THROW(sdpa(q, q, q, out, scale), std::invalid_argument);
    }
    EXPECT_THROW(sdpa(q, q, q, out, 1, 1), std::invalid_argument);
    EXPECT_THROW(sdpa(q, q, q, out, 1, std::numeric_limits<std::size_t>::max()), std::invalid_argument);
    EXPECT_THROW(sdpa(Tensor({4, 2}), q, q, out, 1), std::invalid_argument);
    EXPECT_THROW(sdpa(Tensor({0, 2, 2}), q, q, out, 1), std::invalid_argument);
    EXPECT_THROW(sdpa(q, Tensor({2, 2, 3}), q, out, 1), std::invalid_argument);
    EXPECT_THROW(sdpa(q, Tensor({2, 3, 2}), Tensor({2, 3, 2}), out, 1), std::invalid_argument);
    EXPECT_THROW(sdpa(q, q, Tensor({2, 1, 2}), out, 1), std::invalid_argument);
    EXPECT_THROW(sdpa(q, q, Tensor({3, 2, 2}), out, 1), std::invalid_argument);
    EXPECT_THROW(sdpa(q, q, Tensor({2, 2, 1}), out, 1), std::invalid_argument);
    EXPECT_TRUE(std::ranges::equal(saved.values(), out.values()));
}

TEST(SDPAValidation, RejectsShortOversizeAndOverflowingViews) {
    Tensor a({2, 2, 2});
    Tensor out({2, 2, 2});
    Tensor buffer({9});
    const std::size_t huge[] = {std::numeric_limits<std::size_t>::max() / 4 + 3, 2, 2};
    TensorView malformed(huge, a.values());
    TensorView short_k(a.get_shape(), a.values().first(7));
    MutableTensorView long_out(out.get_shape(), buffer.values());
    EXPECT_THROW(sdpa(malformed, a, a, out, 1), std::invalid_argument);
    EXPECT_THROW(sdpa(a, short_k, a, out, 1), std::invalid_argument);
    EXPECT_THROW(sdpa(a, a, a, long_out, 1), std::invalid_argument);
}

TEST(SDPAValidation, RejectsPartialAndCompleteOutputAliasing) {
    Tensor a({2, 1, 2});
    Tensor b({2, 1, 2});
    Tensor shared({5});
    TensorView k(a.get_shape(), shared.values().first(4));
    MutableTensorView output(a.get_shape(), shared.values().last(4));
    EXPECT_THROW(sdpa(a, b, b, a, 1), std::invalid_argument);
    EXPECT_THROW(sdpa(a, k, b, output, 1), std::invalid_argument);
    EXPECT_THROW(sdpa(a, a, b, b, 1), std::invalid_argument);
}

}  // namespace

#include "swiglu.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <span>
#include <stdexcept>

namespace {

void expect_close(const Tensor& output, std::span<const float> expected) {
    ASSERT_EQ(output.size(), expected.size());
    for (std::size_t i = 0; i < expected.size(); ++i) {
        const float tolerance = 1e-6f + 1e-5f * std::abs(expected[i]);
        EXPECT_NEAR(output.values()[i], expected[i], tolerance) << "Flat index " << i;
    }
}

void expect_rejected(const TensorInput auto& gate, const TensorInput auto& up, Tensor& output) {
    const Tensor before = output;
    EXPECT_THROW(swiglu(gate, up, output), std::invalid_argument);
    EXPECT_TRUE(std::ranges::equal(output.get_shape(), before.get_shape()));
    EXPECT_TRUE(std::ranges::equal(output.values(), before.values()));
}

TEST(SwiGLUTest, MatchesPyTorchForOwnedAndBorrowedInputs) {
    const float gates[] = {2, -5, 0, 1, -1, 0.125f, 5, -0.5f};
    const float ups[] = {4, 3, 8, 2, -2, 0.5f, -0.25f, 0};
    // CPU float32 reference from torch.nn.functional.silu(gate) * up.
    const float expected[] = {7.04637623f, -0.10039276f, 0, 1.46211720f,
                              0.53788286f, 0.03320059f, -1.24163389f, 0};
    Tensor gate({2, 4});
    Tensor up({2, 4});
    std::ranges::copy(gates, gate.values().begin());
    std::ranges::copy(ups, up.values().begin());
    const TensorView gate_view(gate.get_shape(), gate.values());
    const TensorView up_view(up.get_shape(), up.values());

    Tensor output({2, 4});
    const auto check = [&](const auto& g, const auto& u) {
        std::ranges::fill(output.values(), 42.0f);
        swiglu(g, u, output);
        expect_close(output, expected);
    };
    check(gate, up);
    check(gate_view, up);
    check(gate, up_view);
    check(gate_view, up_view);
    EXPECT_TRUE(std::ranges::equal(gate.values(), gates));
    EXPECT_TRUE(std::ranges::equal(up.values(), ups));
}

TEST(SwiGLUTest, HandlesLargePositiveAndNegativeGates) {
    const std::size_t shape[] = {3};
    const float gate[] = {-1000, 0, 1000};
    const float up[] = {3, 5, -2};
    Tensor output({3});

    swiglu(TensorView(shape, gate), TensorView(shape, up), output);

    const float expected[] = {0, 0, -2000};
    expect_close(output, expected);
}

TEST(SwiGLUTest, AcceptsScalarInputs) {
    Tensor gate({});
    Tensor up({});
    Tensor output({});
    gate.values()[0] = -2;
    up.values()[0] = 3;

    swiglu(gate, up, output);

    EXPECT_NEAR(output.values()[0], -0.71521753f, 1e-6f);
}

TEST(SwiGLUTest, SupportsHigherRanksAndSharedReadOnlyInputs) {
    Tensor input({2, 1, 2});
    const float data[] = {2, -5, 0, 1};
    std::ranges::copy(data, input.values().begin());
    Tensor output({2, 1, 2});

    swiglu(input, input, output);

    const float expected[] = {3.52318811f, 0.16732126f, 0, 0.73105860f};
    expect_close(output, expected);
}

TEST(SwiGLUTest, EmptyTensorsRequireMatchingShapes) {
    const Tensor empty({2, 0, 4});
    Tensor output({2, 0, 4});

    EXPECT_NO_THROW(swiglu(empty, empty, output));
    EXPECT_TRUE(output.values().empty());
    expect_rejected(empty, Tensor({0, 4}), output);
}

TEST(SwiGLUValidation, RejectsShapeMismatchesEvenWithEqualElementCounts) {
    const Tensor input({2, 3});
    Tensor output({2, 3});
    Tensor transposed({3, 2});
    std::ranges::fill(output.values(), 7.0f);

    expect_rejected(transposed, input, output);
    expect_rejected(input, Tensor({6}), output);
    expect_rejected(input, input, transposed);
}

TEST(SwiGLUValidation, RejectsShortAndLongViewsBeforeWriting) {
    const Tensor input({2, 2});
    const Tensor storage({5});
    const TensorView short_view(input.get_shape(), storage.values().first(3));
    const TensorView long_view(input.get_shape(), storage.values());
    Tensor output({2, 2});
    std::ranges::fill(output.values(), 7.0f);

    expect_rejected(short_view, input, output);
    expect_rejected(input, short_view, output);
    expect_rejected(long_view, input, output);
    expect_rejected(input, long_view, output);
    expect_rejected(short_view, short_view, output);
}

TEST(SwiGLUValidation, RejectsOutputAliasingEitherInput) {
    Tensor gate({2, 2});
    Tensor up({2, 2});
    std::ranges::fill(gate.values(), 2.0f);
    std::ranges::fill(up.values(), -3.0f);

    expect_rejected(gate, up, gate);
    expect_rejected(gate, up, up);
}

}  // namespace

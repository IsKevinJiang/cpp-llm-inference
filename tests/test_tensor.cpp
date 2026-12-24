#include "tensor.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <limits>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

namespace {

TEST(TensorConstruction, SizeIsProductOfDimensions) {
    const Tensor tensor({2, 3, 4});

    EXPECT_EQ(tensor.size(), 24u);
    EXPECT_EQ(tensor.values().size(), 24u);
}

TEST(TensorConstruction, PreservesShapeAfterCallerChangesInput) {
    std::vector<std::size_t> dimensions{2, 3, 4};
    const Tensor tensor(dimensions);
    dimensions[0] = 9;

    const auto shape = tensor.get_shape();
    ASSERT_EQ(shape.size(), 3u);
    EXPECT_EQ(shape[0], 2u);
    EXPECT_EQ(shape[1], 3u);
    EXPECT_EQ(shape[2], 4u);
}

TEST(TensorConstruction, InitializesAllElementsToZero) {
    const Tensor tensor({3, 4});

    ASSERT_EQ(tensor.values().size(), 12u);
    for (float value : tensor.values()) {
        EXPECT_EQ(value, 0.0f);
    }
}

TEST(TensorConstruction, RejectsElementCountOverflow) {
    // Multiplying this dimension by two would wrap the element count to zero.
    const auto tooLarge = std::numeric_limits<std::size_t>::max() / 2 + 1;
    EXPECT_THROW(Tensor({tooLarge, 2}), std::length_error);
}

TEST(TensorConstruction, EmptyShapeRepresentsOneScalar) {
    Tensor scalar({});
    EXPECT_TRUE(scalar.get_shape().empty());
    ASSERT_EQ(scalar.size(), 1u);

    scalar.at({}) = 7.0f;
    EXPECT_EQ(scalar.values().front(), 7.0f);
}

TEST(TensorConstruction, ZeroDimensionProducesEmptyStorage) {
    const Tensor tensor({2, 0, 3});
    const std::size_t index[] = {0, 0, 0};

    EXPECT_EQ(tensor.size(), 0u);
    EXPECT_TRUE(tensor.values().empty());
    EXPECT_THROW(tensor.at(index), std::out_of_range);
}

TEST(TensorIndexing, FirstAndLastElementsOfVectorAreIndependent) {
    Tensor tensor({5});
    const std::size_t first[] = {0};
    const std::size_t last[] = {4};

    tensor.at(first) = 1.0f;
    tensor.at(last) = 9.0f;

    EXPECT_EQ(tensor.at(first), 1.0f);
    EXPECT_EQ(tensor.at(last), 9.0f);
}

TEST(TensorIndexing, MatrixRowsAreAdjacentInStorage) {
    Tensor tensor({3, 4});
    const std::size_t endOfRow[] = {0, 3};
    const std::size_t nextRow[] = {1, 0};

    tensor.at(endOfRow) = 3.5f;
    tensor.at(nextRow) = -2.0f;

    ASSERT_EQ(tensor.values().size(), 12u);
    EXPECT_EQ(tensor.values()[3], 3.5f);
    EXPECT_EQ(tensor.values()[4], -2.0f);
}

TEST(TensorIndexing, Every3DCoordinateMatchesRowMajorOrder) {
    const Tensor tensor({2, 3, 4});
    const auto values = tensor.values();
    ASSERT_EQ(values.size(), 24u);

    // Walk the coordinates in order, independently of the offset formula.
    std::size_t offset = 0;
    for (std::size_t i = 0; i < 2; ++i) {
        for (std::size_t j = 0; j < 3; ++j) {
            for (std::size_t k = 0; k < 4; ++k) {
                const std::size_t index[] = {i, j, k};
                EXPECT_EQ(&tensor.at(index), &values[offset]) << "at offset " << offset;
                ++offset;
            }
        }
    }
}

TEST(TensorIndexing, HandlesSingletonAxesInHigherRanks) {
    const Tensor tensor({2, 1, 3, 4});
    const std::size_t index[] = {1, 0, 2, 1};

    ASSERT_EQ(tensor.values().size(), 24u);
    EXPECT_EQ(&tensor.at(index), &tensor.values()[21]);
}

TEST(TensorIndexing, ModelForgeHiddenStatesUse512FloatsPerToken) {
    const Tensor tensor({2048, 512});
    const std::size_t feature[] = {5, 100};
    const std::size_t last[] = {2047, 511};

    ASSERT_EQ(tensor.values().size(), 1048576u);
    EXPECT_EQ(&tensor.at(feature), &tensor.values()[2660]);
    EXPECT_EQ(&tensor.at(last), &tensor.values().back());
}

TEST(TensorBounds, RejectsTooFewIndices) {
    const Tensor tensor({2, 3});
    const std::size_t index[] = {1};
    EXPECT_THROW(tensor.at(index), std::invalid_argument);
}

TEST(TensorBounds, RejectsTooManyIndices) {
    Tensor tensor({2, 3});
    const std::size_t index[] = {0, 1, 2};
    EXPECT_THROW(tensor.at(index), std::invalid_argument);
}

TEST(TensorBounds, InvalidColumnCannotSpillIntoNextRow) {
    Tensor tensor({3, 4});
    const std::size_t invalid[] = {0, 4};
    const std::size_t valid[] = {1, 0};
    tensor.at(valid) = 7.0f;

    // Both coordinates would yield offset 4 without per-axis checks.
    EXPECT_THROW(tensor.at(invalid) = 99.0f, std::out_of_range);
    EXPECT_EQ(tensor.at(valid), 7.0f);
}

TEST(TensorBounds, ChecksFirstMiddleAndLastAxes) {
    const Tensor tensor({2, 3, 4});
    const std::size_t first[] = {2, 0, 0};
    const std::size_t middle[] = {0, 3, 0};
    const std::size_t last[] = {0, 0, 5};

    EXPECT_THROW(tensor.at(first), std::out_of_range);
    EXPECT_THROW(tensor.at(middle), std::out_of_range);
    EXPECT_THROW(tensor.at(last), std::out_of_range);
}

TEST(TensorViews, ConstAndMutableReferencesShareOneElement) {
    Tensor tensor({3, 4});
    const Tensor& readOnly = tensor;
    const std::size_t index[] = {1, 2};

    static_assert(std::is_same_v<decltype(tensor.at(index)), float&>);
    static_assert(std::is_same_v<decltype(readOnly.at(index)), const float&>);

    const float& observed = readOnly.at(index);
    tensor.at(index) = 6.25f;
    EXPECT_EQ(&observed, &tensor.at(index));
    EXPECT_EQ(observed, 6.25f);
}

TEST(TensorViews, SpansReflectWritesInBothDirections) {
    Tensor tensor({2, 3});
    const Tensor& readOnly = tensor;
    const std::size_t index[] = {1, 1};

    static_assert(std::is_same_v<decltype(tensor.values()), std::span<float>>);
    static_assert(std::is_same_v<decltype(readOnly.values()), std::span<const float>>);
    static_assert(std::is_same_v<decltype(tensor.get_shape()), std::span<const std::size_t>>);

    auto writable = tensor.values();
    const auto observed = readOnly.values();
    ASSERT_EQ(writable.size(), 6u);
    ASSERT_EQ(observed.size(), 6u);
    EXPECT_EQ(writable.data(), observed.data());

    writable[4] = 12.5f;
    EXPECT_EQ(readOnly.at(index), 12.5f);
    tensor.at(index) = -4.0f;
    EXPECT_EQ(observed[4], -4.0f);
}

TEST(TensorOwnership, CopyHasIndependentStorage) {
    Tensor original({2, 3});
    const std::size_t index[] = {1, 2};
    original.at(index) = 5.0f;

    Tensor copy = original;
    EXPECT_TRUE(std::ranges::equal(copy.get_shape(), original.get_shape()));
    EXPECT_EQ(copy.at(index), 5.0f);
    copy.at(index) = -1.0f;
    EXPECT_EQ(original.at(index), 5.0f);
}

TEST(TensorOwnership, MoveTransfersStorageAndPreservesValues) {
    Tensor source({2, 3});
    const std::size_t index[] = {1, 2};
    source.at(index) = 8.0f;
    const float* storage = source.values().data();

    const Tensor destination = std::move(source);
    EXPECT_EQ(destination.values().data(), storage);
    EXPECT_EQ(destination.size(), 6u);
    EXPECT_EQ(destination.at(index), 8.0f);
}

}  // namespace

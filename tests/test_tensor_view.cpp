#include "tensor_view.hpp"

#include <gtest/gtest.h>

#include <cstddef>
#include <span>
#include <type_traits>
#include <utility>

namespace {

static_assert(std::is_nothrow_constructible_v<TensorView, std::span<const std::size_t>,
                                              std::span<const float>>);
static_assert(std::is_same_v<decltype(std::declval<const TensorView&>().get_shape()),
                             std::span<const std::size_t>>);
static_assert(std::is_same_v<decltype(std::declval<const TensorView&>().values()),
                             std::span<const float>>);

TEST(TensorViewTest, BorrowsBothShapeAndData) {
    const std::size_t shape[] = {2, 3};
    float data[] = {1, 2, 3, 4, 5, 6};
    const TensorView view(shape, data);

    EXPECT_EQ(view.get_shape().data(), shape);
    EXPECT_EQ(view.values().data(), data);
    EXPECT_EQ(view.size(), 6u);
    data[4] = -8.5f;
    EXPECT_FLOAT_EQ(view.values()[4], -8.5f);
}

TEST(TensorViewTest, CopyRemainsValidWhenOriginalViewIsDestroyed) {
    const std::size_t shape[] = {2};
    const float data[] = {-1, 3};
    TensorView copy({}, {});
    {
        const TensorView original(shape, data);
        copy = original;
    }

    ASSERT_EQ(copy.get_shape().size(), 1u);
    EXPECT_EQ(copy.get_shape().data(), shape);
    EXPECT_EQ(copy.values().data(), data);
    EXPECT_FLOAT_EQ(copy.values()[1], 3.0f);
}

TEST(TensorViewTest, SubspanCountsFloatsAndStartsAtSelectedElement) {
    const std::size_t shape[] = {2};
    const float data[] = {42, -2, 7, 99};
    const TensorView view(shape, std::span{data}.subspan(1, 2));

    ASSERT_EQ(view.size(), 2u);
    EXPECT_FLOAT_EQ(view.values().front(), -2.0f);
    EXPECT_FLOAT_EQ(view.values().back(), 7.0f);
}

TEST(TensorViewTest, DistinguishesScalarFromEmptyTensor) {
    const float value[] = {5};
    const TensorView scalar({}, value);
    EXPECT_TRUE(scalar.get_shape().empty());
    EXPECT_EQ(scalar.size(), 1u);

    const std::size_t shape[] = {2, 0, 3};
    const TensorView empty(shape, {});
    EXPECT_EQ(empty.get_shape().size(), 3u);
    EXPECT_TRUE(empty.values().empty());
    EXPECT_EQ(empty.size(), 0u);
}

}  // namespace

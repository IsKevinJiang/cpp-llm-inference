#include "safetensors.hpp"

#include "embedding.hpp"
#include "matmul.hpp"
#include "rmsnorm.hpp"

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include <unistd.h>

namespace {

using Json = nlohmann::json;

Json f32(const std::vector<std::size_t>& shape, std::size_t begin, std::size_t end) {
    return {{"dtype", "F32"}, {"shape", shape}, {"data_offsets", {begin, end}}};
}

class SafeTensorsTest : public ::testing::Test {
protected:
    std::string path;

    void SetUp() override {
        auto pattern = (std::filesystem::temp_directory_path() / "safetensors-XXXXXX").string();
        const int fd = ::mkstemp(pattern.data());
        ASSERT_GE(fd, 0);
        path = pattern;
        ASSERT_EQ(::close(fd), 0);
    }

    void TearDown() override {
        if (!path.empty()) {
            std::filesystem::remove(path);
        }
    }

    void write_file(const Json& header, std::size_t data_size) const {
        write_payload(header, std::string(data_size, '\0'));
    }

    void write_floats(const Json& header, std::span<const float> values, bool misalign = false) const {
        write_payload(header, std::string(reinterpret_cast<const char*>(values.data()),
                                          values.size_bytes()), misalign);
    }

    void write_payload(const Json& header, const std::string& payload, bool misalign = false) const {
        auto text = header.dump();
        while (text.size() % 8 != 0) {
            text.push_back(' ');
        }
        if (misalign) {
            text.push_back(' ');
        }
        std::ofstream out;
        out.exceptions(std::ios::badbit | std::ios::failbit);
        out.open(path, std::ios::binary);
        std::uint64_t length = text.size();
        for (int i = 0; i < 8; ++i) {
            out.put(static_cast<char>(length & 0xff));
            length >>= 8;
        }
        out << text << payload;
        out.close();
    }
};

TEST_F(SafeTensorsTest, RetrievesNonzeroOffsetAndReusesBothSpans) {
    const float payload[] = {42, 1, -2, 3.5f, 4, 5, -6};
    write_floats({{"z.scalar", f32({}, 0, 4)}, {"a.matrix", f32({2, 3}, 4, 28)}}, payload);
    const SafeTensorsFile file(path);
    const auto matrix = file.get_tensor("a.matrix");
    const auto scalar = file.get_tensor("z.scalar");
    const auto again = file.get_tensor("a.matrix");

    const std::size_t shape[] = {2, 3};
    EXPECT_TRUE(std::ranges::equal(matrix.get_shape(), shape));
    EXPECT_TRUE(std::ranges::equal(matrix.values(), std::span{payload}.subspan(1)));
    EXPECT_EQ(matrix.get_shape().data(), again.get_shape().data());
    EXPECT_EQ(matrix.values().data(), again.values().data());
    EXPECT_TRUE(scalar.get_shape().empty());
    ASSERT_EQ(scalar.size(), 1u);
    EXPECT_FLOAT_EQ(scalar.values().front(), 42.0f);
}

TEST_F(SafeTensorsTest, EmptyTensorKeepsItsDimensions) {
    write_file({{"empty", f32({2, 0, 3}, 0, 0)}}, 0);
    const SafeTensorsFile file(path);
    const auto view = file.get_tensor("empty");
    const std::size_t shape[] = {2, 0, 3};
    EXPECT_TRUE(std::ranges::equal(view.get_shape(), shape));
    EXPECT_TRUE(view.values().empty());
}

TEST_F(SafeTensorsTest, MissingAndReservedNamesAreNotTensorEntries) {
    write_file({{"__metadata__", {{"framework", "pt"}}}, {"weight", f32({1}, 0, 4)}}, 4);
    const SafeTensorsFile file(path);
    EXPECT_THROW(file.get_tensor("missing"), std::out_of_range);
    EXPECT_THROW(file.get_tensor("__metadata__"), std::out_of_range);
    EXPECT_EQ(file.get_tensor("weight").size(), 1u);
}

TEST_F(SafeTensorsTest, RejectsUnalignedFloatView) {
    const float value[] = {1.25f};
    write_floats({{"weight", f32({1}, 0, 4)}}, value, true);
    const SafeTensorsFile file(path);
    EXPECT_THROW(file.get_tensor("weight"), std::runtime_error);
}

TEST_F(SafeTensorsTest, EmbeddingOutputSurvivesUnmappingTheWeights) {
    const float payload[] = {42, 1, 2, 3, 4, 5, 6};
    write_floats({{"scalar", f32({}, 0, 4)}, {"embed.weight", f32({3, 2}, 4, 28)}}, payload);
    const std::int32_t ids[] = {2, 0, 2, 1};
    Tensor output({4, 2});
    {
        const SafeTensorsFile file(path);
        embedding(ids, file.get_tensor("embed.weight"), output);
    }

    const float expected[] = {5, 6, 1, 2, 5, 6, 3, 4};
    EXPECT_TRUE(std::ranges::equal(output.values(), expected));
}

TEST_F(SafeTensorsTest, RunsRmsNormThenAllMatmulKernelsWithMappedWeights) {
    const float weights[] = {1, -2, 0.5f, 1, 2, 3, -4, 5, 6};
    write_floats({{"norm", f32({3}, 0, 12)}, {"projection", f32({3, 2}, 12, 36)}}, weights);
    const SafeTensorsFile file(path);
    const auto scale = file.get_tensor("norm");
    const auto projection = file.get_tensor("projection");
    Tensor input({2, 3});
    Tensor normalized({2, 3});
    Tensor output({2, 2});
    const float tokens[] = {1, -1, 1, -1, 1, 1};
    std::ranges::copy(tokens, input.values().begin());

    // Mean square 1 and epsilon 3 give an exact reciprocal RMS of 0.5.
    rmsnorm(input, scale, normalized, 3.0f);
    const float expected_norm[] = {0.5f, 1, 0.25f, -0.5f, -1, 0.25f};
    EXPECT_TRUE(std::ranges::equal(normalized.values(), expected_norm));

    const float expected[] = {4.75f, -1.5f, -2.25f, 4.5f};
    matmul(normalized, projection, output);
    EXPECT_TRUE(std::ranges::equal(output.values(), expected));
    matmul_ikj(normalized, projection, output);
    EXPECT_TRUE(std::ranges::equal(output.values(), expected));
    matmul_blocked(normalized, projection, output, 2);
    EXPECT_TRUE(std::ranges::equal(output.values(), expected));
    EXPECT_TRUE(std::ranges::equal(scale.values(), std::span{weights}.first(3)));
    EXPECT_TRUE(std::ranges::equal(projection.values(), std::span{weights}.subspan(3)));
}

TEST_F(SafeTensorsTest, AcceptsContiguousTensorsInDifferentNameAndFileOrders) {
    write_file({{"__metadata__", {{"format", "pt"}}},
                {"a.matrix", f32({2, 3}, 2048, 2072)},
                {"z.norm.weight", f32({512}, 0, 2048)}},
               2072);
    EXPECT_NO_THROW(SafeTensorsFile{path});
}

TEST_F(SafeTensorsTest, ScalarHasExactlyOneFloat) {
    write_file({{"scalar", f32({}, 0, 4)}}, 4);
    EXPECT_NO_THROW(SafeTensorsFile{path});
    write_file({{"scalar", f32({}, 0, 0)}}, 0);
    EXPECT_THROW(SafeTensorsFile{path}, std::runtime_error);
}

TEST_F(SafeTensorsTest, AcceptsEmptyTensorsAtSharedBoundaries) {
    write_file({{"first", f32({1}, 0, 4)},
                {"second", f32({2}, 4, 12)},
                {"empty1", f32({2, 0, 5}, 4, 4)},
                {"empty2", f32({0}, 4, 4)},
                {"empty3", f32({0}, 12, 12)}},
               12);
    EXPECT_NO_THROW(SafeTensorsFile{path});
}

TEST_F(SafeTensorsTest, ZeroDimensionMakesTheWholeProductZero) {
    const auto limit = std::numeric_limits<std::size_t>::max();
    write_file({{"empty", f32({limit, 2, 0}, 0, 0)}}, 0);
    EXPECT_NO_THROW(SafeTensorsFile{path});
}

TEST_F(SafeTensorsTest, RejectsElementCountOverflowThatWouldWrapToZero) {
    const auto large = std::numeric_limits<std::size_t>::max() / 2 + 1;
    write_file({{"huge", f32({large, 2}, 0, 0)}}, 0);
    EXPECT_THROW(SafeTensorsFile{path}, std::runtime_error);
}

TEST_F(SafeTensorsTest, RejectsByteCountOverflowThatWouldWrapToZero) {
    const auto large = std::numeric_limits<std::size_t>::max() / 4 + 1;
    write_file({{"huge", f32({large}, 0, 0)}}, 0);
    EXPECT_THROW(SafeTensorsFile{path}, std::runtime_error);
}

TEST_F(SafeTensorsTest, RejectsTooFewOrTooManyBytesForShape) {
    write_file({{"norm.weight", f32({512}, 0, 1024)}}, 1024);
    EXPECT_THROW(SafeTensorsFile{path}, std::runtime_error);
    write_file({{"matrix", f32({2, 3}, 0, 28)}}, 28);
    EXPECT_THROW(SafeTensorsFile{path}, std::runtime_error);
}

TEST_F(SafeTensorsTest, RejectsReversedOffsets) {
    write_file({{"reversed", f32({1}, 4, 0)}}, 4);
    EXPECT_THROW(SafeTensorsFile{path}, std::runtime_error);
}

TEST_F(SafeTensorsTest, ChecksBoundsAgainstPayloadExcludingHeader) {
    write_file({{"truncated", f32({2}, 0, 8)}}, 7);
    EXPECT_THROW(SafeTensorsFile{path}, std::runtime_error);
}

TEST_F(SafeTensorsTest, RejectsOverlapsEvenWhenIndividualSizesMatch) {
    write_file({{"a", f32({2}, 0, 8)}, {"b", f32({2}, 4, 12)}}, 12);
    EXPECT_THROW(SafeTensorsFile{path}, std::runtime_error);
}

TEST_F(SafeTensorsTest, RejectsEmptyRangeInsideAnotherTensor) {
    write_file({{"a", f32({2}, 0, 8)}, {"b", f32({0}, 4, 4)}}, 8);
    EXPECT_THROW(SafeTensorsFile{path}, std::runtime_error);
}

TEST_F(SafeTensorsTest, RejectsLeadingAndInteriorGaps) {
    write_file({{"a", f32({1}, 4, 8)}}, 8);
    EXPECT_THROW(SafeTensorsFile{path}, std::runtime_error);
    write_file({{"a", f32({1}, 0, 4)}, {"b", f32({1}, 8, 12)}}, 12);
    EXPECT_THROW(SafeTensorsFile{path}, std::runtime_error);
}

TEST_F(SafeTensorsTest, RejectsTrailingUnclaimedBytes) {
    write_file({{"a", f32({1}, 0, 4)}}, 5);
    EXPECT_THROW(SafeTensorsFile{path}, std::runtime_error);
}

TEST_F(SafeTensorsTest, HeaderWithoutTensorsRequiresEmptyPayload) {
    write_file(Json::object(), 0);
    EXPECT_NO_THROW(SafeTensorsFile{path});
    write_file(Json::object(), 1);
    EXPECT_THROW(SafeTensorsFile{path}, std::runtime_error);
}

}  // namespace

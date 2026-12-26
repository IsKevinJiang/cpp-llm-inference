#include "safetensors.hpp"

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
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
        auto text = header.dump();
        while (text.size() % 8 != 0) {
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
        out << text << std::string(data_size, '\0');
        out.close();
    }
};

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

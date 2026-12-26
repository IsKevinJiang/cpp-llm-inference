#include "mapped_file.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>

#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

namespace {

static_assert(!std::is_copy_constructible_v<MappedFile>);
static_assert(!std::is_copy_assignable_v<MappedFile>);
static_assert(std::is_nothrow_move_constructible_v<MappedFile>);
static_assert(std::is_nothrow_move_assignable_v<MappedFile>);
static_assert(std::is_nothrow_destructible_v<MappedFile>);

using ByteView = std::span<const std::byte>;
static_assert(std::is_same_v<decltype(std::declval<MappedFile&>().bytes()), ByteView>);
static_assert(std::is_same_v<decltype(std::declval<const MappedFile&>().bytes()), ByteView>);
static_assert(std::is_same_v<decltype(std::declval<const MappedFile&>().size()), std::size_t>);
static_assert(noexcept(std::declval<const MappedFile&>().bytes()));
static_assert(noexcept(std::declval<const MappedFile&>().size()));

class MappedFileTest : public ::testing::Test {
protected:
    std::filesystem::path directory;

    void SetUp() override {
        auto pattern = (std::filesystem::temp_directory_path() / "mapped-file-XXXXXX").string();
        ASSERT_NE(::mkdtemp(pattern.data()), nullptr);
        directory = pattern;
    }

    void TearDown() override {
        if (!directory.empty()) {
            std::filesystem::remove_all(directory);
        }
    }

    std::string write_file(const std::string& name, std::string_view contents) const {
        const auto path = directory / name;
        std::ofstream output;
        output.exceptions(std::ios::failbit | std::ios::badbit);
        output.open(path, std::ios::binary);
        output << contents;
        output.close();
        return path.string();
    }
};

void expect_contents(const MappedFile& file, std::string_view expected) {
    const auto bytes = file.bytes();
    EXPECT_EQ(file.size(), expected.size());
    ASSERT_EQ(bytes.size(), expected.size());
    ASSERT_NE(bytes.data(), nullptr);
    EXPECT_TRUE(std::ranges::equal(bytes, std::as_bytes(std::span{expected})));
}

void expect_empty(const MappedFile& file) {
    EXPECT_EQ(file.size(), 0u);
    EXPECT_TRUE(file.bytes().empty());
    EXPECT_EQ(file.bytes().data(), nullptr);
}

// POSIX open returns the lowest available descriptor. Probe it before and after
// construction in this single-threaded test process to catch leaked descriptors.
int next_descriptor() {
    const int fd = ::open("/dev/null", O_RDONLY);
    if (fd != -1) {
        ::close(fd);
    }
    return fd;
}

// Ask the OS about one page without dereferencing a potentially stale pointer.
// The mappings are read-only and private, so there are no changes to flush.
int probe_page(const std::byte* address) {
    return ::msync(const_cast<std::byte*>(address), 1, MS_ASYNC);
}

void expect_unmapped(const std::byte* address) {
    const int result = probe_page(address);
    const int error = errno;
    ASSERT_EQ(result, -1);
    EXPECT_EQ(error, ENOMEM);
}

TEST_F(MappedFileTest, MapsASingleByte) {
    const MappedFile file(write_file("one.bin", "x"));
    expect_contents(file, "x");
}

TEST_F(MappedFileTest, RepeatedViewsShareStorageAndPreserveAllByteValues) {
    std::string contents;
    for (int i = 0; i < 256; ++i) {
        contents.push_back(static_cast<char>(i));
    }
    const MappedFile file(write_file("binary.bin", contents));

    const auto first = file.bytes();
    expect_contents(file, contents);
    EXPECT_EQ(file.bytes().data(), first.data());
}

TEST_F(MappedFileTest, ReadsAcrossPageBoundariesWithoutRoundingUpTheFileSize) {
    const auto page_size = ::sysconf(_SC_PAGESIZE);
    ASSERT_GT(page_size, 0);
    const auto page = static_cast<std::size_t>(page_size);
    std::string contents(2 * page + 13, '\0');
    contents[page - 1] = 'a';
    contents[page] = 'b';
    contents.back() = 'c';

    const MappedFile file(write_file("weights.bin", contents));
    expect_contents(file, contents);
}

TEST_F(MappedFileTest, ClosesDescriptorWhileMappingRemainsReadable) {
    const auto path = write_file("weights.bin", "weights");
    const int before = next_descriptor();
    ASSERT_GE(before, 0);

    const MappedFile file(path);

    EXPECT_EQ(next_descriptor(), before);
    expect_contents(file, "weights");
}

TEST_F(MappedFileTest, MappingSurvivesUnlinkAndReplacementAtSamePath) {
    const auto path = write_file("weights.bin", "original");
    const MappedFile original(path);

    ASSERT_TRUE(std::filesystem::remove(path));
    const MappedFile replacement(write_file("weights.bin", "new"));

    expect_contents(original, "original");
    expect_contents(replacement, "new");
}

TEST_F(MappedFileTest, RejectsMissingFile) {
    const auto missing = (directory / "missing.bin").string();
    EXPECT_THROW(MappedFile{missing}, std::runtime_error);
}

TEST_F(MappedFileTest, RejectsEmptyFileAndClosesDescriptor) {
    const auto path = write_file("empty.bin", "");
    const int before = next_descriptor();
    ASSERT_GE(before, 0);

    EXPECT_THROW(MappedFile{path}, std::runtime_error);
    EXPECT_EQ(next_descriptor(), before);
}

TEST_F(MappedFileTest, RejectsDirectoryAndClosesDescriptor) {
    const int before = next_descriptor();
    ASSERT_GE(before, 0);

    EXPECT_THROW(MappedFile{directory.string()}, std::runtime_error);
    EXPECT_EQ(next_descriptor(), before);
}

TEST_F(MappedFileTest, MoveConstructionPreservesViewAfterSourceDestruction) {
    std::optional<MappedFile> owner;
    ByteView view;
    {
        MappedFile source(write_file("weights.bin", "weights"));
        view = source.bytes();
        owner.emplace(std::move(source));
        expect_empty(source);
    }

    ASSERT_EQ(probe_page(view.data()), 0);
    EXPECT_EQ(owner->bytes().data(), view.data());
    expect_contents(*owner, "weights");
}

TEST_F(MappedFileTest, MoveAssignmentReleasesOldMappingAndTransfersOwnership) {
    MappedFile destination(write_file("old.bin", "old"));
    const auto* old_address = destination.bytes().data();
    MappedFile source(write_file("new.bin", "new weights"));
    const auto view = source.bytes();

    MappedFile& result = (destination = std::move(source));

    expect_unmapped(old_address);
    EXPECT_EQ(&result, &destination);
    expect_empty(source);
    ASSERT_EQ(probe_page(view.data()), 0);
    EXPECT_EQ(destination.bytes().data(), view.data());
    expect_contents(destination, "new weights");
}

TEST_F(MappedFileTest, MovedFromObjectCanReceiveAnotherMapping) {
    MappedFile source(write_file("first.bin", "first"));
    const MappedFile owner(std::move(source));

    source = MappedFile(write_file("second.bin", "second"));

    expect_contents(source, "second");
    expect_contents(owner, "first");
}

TEST_F(MappedFileTest, AssigningFromEmptySourceReleasesDestination) {
    MappedFile source(write_file("source.bin", "source"));
    const MappedFile owner(std::move(source));
    MappedFile destination(write_file("old.bin", "old"));
    const auto* old_address = destination.bytes().data();

    destination = std::move(source);

    expect_unmapped(old_address);
    expect_empty(destination);
    expect_empty(source);
    expect_contents(owner, "source");
}

TEST_F(MappedFileTest, SelfMoveAssignmentKeepsTheOriginalMapping) {
    MappedFile file(write_file("weights.bin", "weights"));
    const auto view = file.bytes();
    auto& alias = file;

    MappedFile& result = (file = std::move(alias));

    EXPECT_EQ(&result, &file);
    ASSERT_EQ(probe_page(view.data()), 0);
    EXPECT_EQ(file.bytes().data(), view.data());
    expect_contents(file, "weights");
}

TEST_F(MappedFileTest, DestructorUnmapsEveryPageIncludingThePartialLastPage) {
    const auto page_size = ::sysconf(_SC_PAGESIZE);
    ASSERT_GT(page_size, 0);
    const auto page = static_cast<std::size_t>(page_size);
    const auto path = write_file("weights.bin", std::string(page + 1, 'w'));
    const std::byte* first;
    const std::byte* last;
    {
        const MappedFile file(path);
        ASSERT_EQ(file.bytes().size(), page + 1);
        first = file.bytes().data();
        last = first + page;
        ASSERT_EQ(probe_page(first), 0);
        ASSERT_EQ(probe_page(last), 0);
    }

    expect_unmapped(first);
    expect_unmapped(last);
}

}  // namespace

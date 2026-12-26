#pragma once

#include <cstddef>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

class MappedFile {
public:
    explicit MappedFile(const std::string& path) {
        int fd = open(path.c_str(), O_RDONLY);
        if (fd == -1) {
            throw std::runtime_error("Failed to open the file");
        }

        struct stat file_info;
        if (fstat(fd, &file_info) == -1) {
            close(fd);
            throw std::runtime_error("Failed to retrieve file info");
        }

        if (file_info.st_size <= 0 || !std::in_range<std::size_t>(file_info.st_size)) {
            close(fd);
            throw std::runtime_error("File size must be positive and fit in std::size_t");
        }
        size_ = static_cast<std::size_t>(file_info.st_size);

        data_ = mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd, 0);
        if (data_ == MAP_FAILED) {
            close(fd);
            throw std::runtime_error("Failed to memory map file");
        }
        close(fd);
    }

    ~MappedFile() {
        if (size_ != 0) {
            munmap(data_, size_);
        }
    }

    MappedFile(const MappedFile&) = delete;
    MappedFile& operator=(const MappedFile&) = delete;

    MappedFile(MappedFile&& other) noexcept
        : data_(std::exchange(other.data_, nullptr)),
          size_(std::exchange(other.size_, 0)) {}

    MappedFile& operator=(MappedFile&& other) noexcept {
        if (this == &other) {
            return *this;
        }

        if (size_ != 0) {
            munmap(data_, size_);
        }

        data_ = std::exchange(other.data_, nullptr);
        size_ = std::exchange(other.size_, 0);
        return *this;
    }

    std::size_t size() const noexcept {
        return size_;
    }

    std::span<const std::byte> bytes() const noexcept {
        return {static_cast<const std::byte*>(data_), size_};
    }

private:
    void* data_ = nullptr;
    std::size_t size_ = 0;
};

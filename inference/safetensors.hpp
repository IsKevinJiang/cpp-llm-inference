#pragma once

#include "mapped_file.hpp"

#include <cstddef>
#include <string>
#include <unordered_map>
#include <vector>

struct TensorMetadata {
    std::string dtype;
    std::vector<std::size_t> shape;
    std::size_t begin_offset = 0;
    std::size_t end_offset = 0;
};

class SafeTensorsFile {
public:
    MappedFile file_;
    std::unordered_map<std::string, TensorMetadata> tensors_;
    std::size_t data_offset_ = 0;

    explicit SafeTensorsFile(const std::string& path)
        : file_(path) {}
};

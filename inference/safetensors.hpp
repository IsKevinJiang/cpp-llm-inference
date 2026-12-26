#pragma once

#include "mapped_file.hpp"
#include "tensor_view.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

struct TensorMetadata {
    std::string dtype;
    std::vector<std::size_t> shape;
    std::size_t begin_offset = 0;
    std::size_t end_offset = 0;
};

class SafeTensorsFile {
private:
    MappedFile file_;
    std::unordered_map<std::string, TensorMetadata> tensors_;
    std::size_t data_offset_ = 0;

    static std::size_t read_size(const nlohmann::json& value, const std::string& name,
                                 const char* field) {
        if (!value.is_number_unsigned()) {
            throw std::runtime_error("Expected an unsigned integer in " + name + "." + field);
        }

        const auto number = value.get<std::uint64_t>();
        if (!std::in_range<std::size_t>(number)) {
            throw std::runtime_error("Value exceeds std::size_t in " + name + "." + field);
        }
        return static_cast<std::size_t>(number);
    }

    static std::size_t expected_bytes(const std::string& name, std::span<const std::size_t> shape) {
        static_assert(sizeof(float) == 4, "F32 tensors require four-byte floats");
        // A zero axis makes the entire tensor empty, even if earlier axes are huge.
        if (std::ranges::find(shape, std::size_t{0}) != shape.end()) {
            return 0;
        }

        constexpr auto limit = std::numeric_limits<std::size_t>::max();
        std::size_t elements = 1;  // An empty shape describes a scalar.
        for (const auto dimension : shape) {
            if (elements > limit / dimension) {
                throw std::runtime_error("Element count overflow for tensor '" + name + "'");
            }
            elements *= dimension;
        }

        if (elements > limit / sizeof(float)) {
            throw std::runtime_error("Byte count overflow for tensor '" + name + "'");
        }
        return elements * sizeof(float);
    }

    void validate_layout(std::size_t data_size) const {
        std::vector<std::pair<std::size_t, std::size_t>> ranges;
        ranges.reserve(tensors_.size());
        for (const auto& [name, tensor] : tensors_) {
            ranges.emplace_back(tensor.begin_offset, tensor.end_offset);
        }

        // Sort by start, then end, so empty ranges come first at a shared boundary.
        std::ranges::sort(ranges);
        std::size_t next_offset = 0;
        for (const auto& [begin, end] : ranges) {
            if (begin < next_offset) {
                throw std::runtime_error("Overlapping tensor ranges at byte " + std::to_string(begin));
            }
            if (begin > next_offset) {
                throw std::runtime_error("Gap in tensor data at byte " + std::to_string(next_offset));
            }
            next_offset = end;
        }
        if (next_offset != data_size) {
            throw std::runtime_error("Unclaimed bytes at the end of the tensor data");
        }
    }

public:
    explicit SafeTensorsFile(const std::string& path)
        : file_(path) {
        constexpr std::size_t prefix_size = sizeof(std::uint64_t);
        std::span<const std::byte> byte_span = file_.bytes();
        if (byte_span.size() < prefix_size) {
            throw std::runtime_error("Safetensors file is too short to contain the 8-byte header length");
        }

        std::uint64_t header_length = 0;
        for (std::size_t i = 0; i < prefix_size; i++) {
            header_length |= std::to_integer<std::uint64_t>(byte_span[i]) << (8 * i);
        }
        if (header_length > byte_span.size() - prefix_size) {
            throw std::runtime_error("Safetensors header extends past the end of the file");
        }

        const auto header_span = byte_span.subspan(prefix_size, static_cast<std::size_t>(header_length));
        data_offset_ = prefix_size + header_span.size();

        const std::string_view header_text{reinterpret_cast<const char*>(header_span.data()), header_span.size()};
        if (header_text.empty()) {
            throw std::runtime_error("Safetensors header is empty");
        }
        if (header_text.front() != '{') {
            throw std::runtime_error("Safetensors header must start with '{'");
        }
        if (header_text.find('\0') != std::string_view::npos) {
            throw std::runtime_error("Safetensors header contains a null byte");
        }

        const auto header_json = nlohmann::json::parse(header_text);
        if (!header_json.is_object()) {
            throw std::runtime_error("Safetensors header must be a JSON object");
        }

        const auto data_size = byte_span.size() - data_offset_;
        tensors_.reserve(header_json.size());
        for (const auto& [name, metadata] : header_json.items()) {
            if (name == "__metadata__") {
                continue;
            }
            if (!metadata.is_object()) {
                throw std::runtime_error("Expected a JSON object for tensor '" + name + "'");
            }

            TensorMetadata tensor_metadata{};
            tensor_metadata.dtype = metadata.at("dtype").get<std::string>();
            if (tensor_metadata.dtype != "F32") {
                throw std::runtime_error("Unsupported dtype '" + tensor_metadata.dtype +
                                         "' for tensor '" + name + "' (expected F32)");
            }

            const auto& shape = metadata.at("shape");
            if (!shape.is_array()) {
                throw std::runtime_error("Expected a shape array for tensor '" + name + "'");
            }
            tensor_metadata.shape.reserve(shape.size());
            for (const auto& dimension : shape) {
                tensor_metadata.shape.push_back(read_size(dimension, name, "shape"));
            }

            const auto& offsets = metadata.at("data_offsets");
            if (!offsets.is_array() || offsets.size() != 2) {
                throw std::runtime_error("Expected two data offsets for tensor '" + name + "'");
            }
            tensor_metadata.begin_offset = read_size(offsets.at(0), name, "data_offsets");
            tensor_metadata.end_offset = read_size(offsets.at(1), name, "data_offsets");

            const auto begin = tensor_metadata.begin_offset;
            const auto end = tensor_metadata.end_offset;
            if (begin > end || end > data_size) {
                throw std::runtime_error("Invalid data offsets for tensor '" + name + "'");
            }
            if (end - begin != expected_bytes(name, tensor_metadata.shape)) {
                throw std::runtime_error("Byte count does not match shape for tensor '" + name + "'");
            }

            tensors_.emplace(name, std::move(tensor_metadata));
        }
        validate_layout(data_size);
    }

    TensorView get_tensor(const std::string& name) const {
        static_assert(std::endian::native == std::endian::little && std::numeric_limits<float>::is_iec559, "Mapped F32 weights require little-endian IEEE 754 floats");

        const auto& metadata = tensors_.at(name);
        const std::size_t absolute_offset = data_offset_ + metadata.begin_offset;
        const std::size_t byte_count = metadata.end_offset - metadata.begin_offset;
        const auto tensor_bytes = file_.bytes().subspan(absolute_offset, byte_count);
        if (tensor_bytes.empty()) {
            return TensorView(metadata.shape, {});
        }

        if (reinterpret_cast<std::uintptr_t>(tensor_bytes.data()) % alignof(float) != 0) {
            throw std::runtime_error("Unaligned F32 data for tensor '" + name + "'");
        }

        const auto* data = reinterpret_cast<const float*>(tensor_bytes.data());
        const std::span<const float> values(data, byte_count / sizeof(float));
        return TensorView(metadata.shape, values);
    }
};

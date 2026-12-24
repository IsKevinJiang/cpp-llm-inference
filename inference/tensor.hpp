#pragma once

#include <cstddef>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <utility>
#include <vector>
#include <span>

class Tensor {
public:
    explicit Tensor(std::vector<std::size_t> shapes) : shape(std::move(shapes)) {
        const auto count = std::accumulate(shape.begin(), shape.end(),std::size_t{1}, checked_multiply);
        data.resize(count);
    }

    float& at(std::span<const std::size_t> indices) {
        std::size_t index = flat_index(indices);
        return data[index];
    }

    const float& at(std::span<const std::size_t> indices) const{
        std::size_t index = flat_index(indices);
        return data[index];
    }

    std::span<float> values() {
        return data;
    }

    std::span<const float> values() const {
        return data;
    }

    std::span<const std::size_t> get_shape() const {
        return shape;
    }

    std::size_t size() const {
        return data.size();
    }
private:
    std::vector<std::size_t> shape;
    std::vector<float> data;

    static std::size_t checked_multiply(std::size_t count, std::size_t dimension) {
        if (dimension != 0 && count > std::numeric_limits<std::size_t>::max() / dimension) {
            throw std::length_error("Tensor element count exceeds size_t");
        }
        return count * dimension;
    }

    std::size_t flat_index(std::span<const std::size_t> indices) const {
        std::size_t offset = 0;
        if (indices.size() != shape.size()) {
            throw std::invalid_argument("Does not match number of dimensions");
        }

        for (std::size_t i = 0 ; i < indices.size() ; i++) {
            if (indices[i] >= shape[i]) {
                throw std::out_of_range("Indexing out of range");
            }
            offset = offset * shape[i] + indices[i];
        }

        return offset;
    }
};

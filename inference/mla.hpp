#pragma once

#include "linear.hpp"
#include "rmsnorm.hpp"
#include "rope.hpp"
#include "sdpa.hpp"
#include "tensor.hpp"
#include "tensor_input.hpp"
#include "tensor_view.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <initializer_list>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>

// The checkpoint owns the shapes and data behind these read-only views.
struct MLAWeights {
    TensorView q_down;
    TensorView q_norm;
    TensorView q_up;
    TensorView kv_down;
    TensorView kv_norm;
    TensorView k_up;
    TensorView v_up;
    TensorView k_rope;
    TensorView o_proj;
};

namespace mla_detail {

inline std::size_t checked_query_width(
    std::size_t num_tokens, std::size_t hidden_dim, std::size_t num_heads,
    std::size_t latent_dim, std::size_t rope_dim) {
    if (num_tokens == 0 || hidden_dim == 0 || num_heads == 0 || latent_dim == 0) {
        throw std::invalid_argument("MLA dimensions must be positive");
    }
    if (hidden_dim % num_heads != 0) {
        throw std::invalid_argument("MLA hidden dimension must be divisible by the head count");
    }
    if (rope_dim == 0 || rope_dim % 2 != 0) {
        throw std::invalid_argument("MLA RoPE dimension must be positive and even");
    }
    if (num_heads > (std::numeric_limits<std::size_t>::max() - hidden_dim) / rope_dim) {
        throw std::length_error("MLA query width exceeds size_t");
    }
    return hidden_dim + num_heads * rope_dim;
}

}  // namespace mla_detail

// Scratch buffers for one uncached forward pass, reusable across sequential layers.
struct MLAWorkspace {
    Tensor q;
    Tensor q_latent;
    Tensor kv_latent;
    Tensor k_content;
    Tensor k_pos;
    Tensor keys;
    Tensor values;
    Tensor merged;

    MLAWorkspace(std::size_t num_tokens, std::size_t hidden_dim, std::size_t num_heads,
                 std::size_t latent_dim, std::size_t rope_dim)
        : q({num_tokens, mla_detail::checked_query_width(num_tokens, hidden_dim, num_heads, latent_dim, rope_dim)}),
          q_latent({num_tokens, latent_dim}),
          kv_latent({num_tokens, latent_dim}),
          k_content({num_tokens, hidden_dim}),
          k_pos({num_tokens, rope_dim}),
          keys({num_tokens, num_heads, hidden_dim / num_heads + rope_dim}),
          values({num_tokens, hidden_dim}),
          merged({num_tokens, hidden_dim}) {}
};

namespace mla_detail {

inline void require_shape(const TensorInput auto& tensor, std::initializer_list<std::size_t> expected,
                          const char* name) {
    if (!std::ranges::equal(tensor.get_shape(), expected)) {
        throw std::invalid_argument(std::string("MLA shape mismatch for ") + name);
    }

    // Divide the storage count so malformed view dimensions cannot overflow a product.
    std::size_t remaining = tensor.size();
    for (const auto dim : expected) {
        if (dim == 0 || remaining % dim != 0) {
            throw std::invalid_argument(std::string("MLA invalid storage for ") + name);
        }
        remaining /= dim;
    }
    if (remaining != 1) {
        throw std::invalid_argument(std::string("MLA invalid storage for ") + name);
    }
}

inline void validate(const TensorInput auto& input, const MLAWeights& weights, const RoPECache& rope,
                     const MLAWorkspace& workspace, const TensorOutput auto& output, std::size_t offset) {
    const auto x = input.get_shape();
    const auto keys = workspace.keys.get_shape();
    const auto down = weights.q_down.get_shape();
    const auto pos = weights.k_rope.get_shape();
    if (x.size() != 2 || keys.size() != 3 || down.size() != 2 || pos.size() != 2) {
        throw std::invalid_argument("MLA expects a matrix input, matrix projections and 3D keys");
    }

    const auto tokens = x[0];
    const auto hidden = x[1];
    const auto heads = keys[1];
    const auto latent = down[0];
    const auto rotary = pos[0];
    const auto width = checked_query_width(tokens, hidden, heads, latent, rotary);

    require_shape(input, {tokens, hidden}, "input");
    require_shape(output, {tokens, hidden}, "output");

    require_shape(weights.q_down, {latent, hidden}, "q_down");
    require_shape(weights.q_norm, {latent}, "q_norm");
    require_shape(weights.q_up, {width, latent}, "q_up");
    require_shape(weights.kv_down, {latent, hidden}, "kv_down");
    require_shape(weights.kv_norm, {latent}, "kv_norm");
    require_shape(weights.k_up, {hidden, latent}, "k_up");
    require_shape(weights.v_up, {hidden, latent}, "v_up");
    require_shape(weights.k_rope, {rotary, hidden}, "k_rope");
    require_shape(weights.o_proj, {hidden, hidden}, "o_proj");

    require_shape(workspace.q, {tokens, width}, "query buffer");
    require_shape(workspace.q_latent, {tokens, latent}, "query latent buffer");
    require_shape(workspace.kv_latent, {tokens, latent}, "KV latent buffer");
    require_shape(workspace.k_content, {tokens, hidden}, "key content buffer");
    require_shape(workspace.k_pos, {tokens, rotary}, "positional key buffer");
    require_shape(workspace.keys, {tokens, heads, width / heads}, "keys buffer");
    require_shape(workspace.values, {tokens, hidden}, "values buffer");
    require_shape(workspace.merged, {tokens, hidden}, "merged buffer");

    const auto table = rope.cos_cache.get_shape();
    if (table.size() != 2) {
        throw std::invalid_argument("MLA expects a 2D RoPE table");
    }
    require_shape(rope.cos_cache, {table[0], rotary / 2}, "RoPE cosines");
    require_shape(rope.sin_cache, {table[0], rotary / 2}, "RoPE sines");
    if (offset > table[0] || tokens > table[0] - offset) {
        throw std::out_of_range("MLA token positions exceed the RoPE cache");
    }

    const std::span<const float> sources[] = {
        input.values(), weights.q_down.values(), weights.q_norm.values(), weights.q_up.values(),
        weights.kv_down.values(), weights.kv_norm.values(), weights.k_up.values(), weights.v_up.values(),
        weights.k_rope.values(), weights.o_proj.values(), rope.cos_cache.values(), rope.sin_cache.values()
    };
    const std::span<const float> scratch[] = {
        workspace.q.values(), workspace.q_latent.values(), workspace.kv_latent.values(),
        workspace.k_content.values(), workspace.k_pos.values(), workspace.keys.values(),
        workspace.values.values(), workspace.merged.values()
    };
    for (const auto src : sources) {
        if (tensor_detail::overlaps(src, output.values())) {
            throw std::invalid_argument("MLA output must not overlap input, weights or RoPE tables");
        }
        for (const auto buffer : scratch) {
            if (tensor_detail::overlaps(src, buffer)) {
                throw std::invalid_argument("MLA workspace must not overlap input, weights or RoPE tables");
            }
        }
    }
    for (const auto buffer : scratch) {
        if (tensor_detail::overlaps(buffer, output.values())) {
            throw std::invalid_argument("MLA output must not overlap the workspace");
        }
    }
}

}  // namespace mla_detail

// Uncached attention. The offset sets the first RoPE position within the table.
inline void mla_forward(const TensorInput auto& input, const MLAWeights& weights, const RoPECache& rope,
                        MLAWorkspace& workspace, TensorOutput auto& output, std::size_t offset = 0) {
    mla_detail::validate(input, weights, rope, workspace, output, offset);

    linear(input, weights.q_down, workspace.q_latent);
    rmsnorm(workspace.q_latent, weights.q_norm, workspace.q_latent);

    linear(input, weights.kv_down, workspace.kv_latent);
    rmsnorm(workspace.kv_latent, weights.kv_norm, workspace.kv_latent);

    linear(workspace.q_latent, weights.q_up, workspace.q);
    linear(workspace.kv_latent, weights.k_up, workspace.k_content);
    linear(workspace.kv_latent, weights.v_up, workspace.values);
    linear(input, weights.k_rope, workspace.k_pos);

    const auto key_shape = workspace.keys.get_shape();
    MutableTensorView q_view(key_shape, workspace.q.values());
    const auto pos_shape = workspace.k_pos.get_shape();
    const std::array<std::size_t, 3> k_pos_shape{pos_shape[0], 1, pos_shape[1]};
    MutableTensorView k_pos_view(k_pos_shape, workspace.k_pos.values());

    apply_rope(q_view, rope, offset);
    apply_rope(k_pos_view, rope, offset);

    const std::size_t num_tokens = key_shape[0];
    const std::size_t num_heads = key_shape[1];
    const std::size_t qk_head_dim = key_shape[2];
    const std::size_t rope_dim = pos_shape[1];
    const std::size_t head_dim = qk_head_dim - rope_dim;

    const auto content = workspace.k_content.values();
    const auto positions = workspace.k_pos.values();
    auto keys = workspace.keys.values();
    for (std::size_t t = 0; t < num_tokens; ++t) {
        // All heads for this token share the same rotated positional key.
        const auto pos = positions.subspan(t * rope_dim, rope_dim);
        for (std::size_t h = 0; h < num_heads; ++h) {
            const std::size_t row = t * num_heads + h;
            auto key = keys.subspan(row * qk_head_dim, qk_head_dim);
            std::ranges::copy(content.subspan(row * head_dim, head_dim), key.begin());
            std::ranges::copy(pos, key.last(rope_dim).begin());
        }
    }

    const std::array<std::size_t, 3> value_shape{num_tokens, num_heads, head_dim};
    const TensorView v_view(value_shape, workspace.values.values());
    MutableTensorView merged_view(value_shape, workspace.merged.values());
    const float scale = 1.0f / std::sqrt(static_cast<float>(qk_head_dim));
    // The RoPE offset shifts positions. SDPA has no cached prefix in this path.
    sdpa(q_view, workspace.keys, v_view, merged_view, scale);
    linear(workspace.merged, weights.o_proj, output);
}

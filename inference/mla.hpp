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
#include <numeric>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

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

// Reuse across layers. Token buffers match the current chunk. Only the reference
// attention path needs expanded K/V scratch for the visible prefix.
struct MLAWorkspace {
    Tensor q;
    Tensor q_latent;
    Tensor kv_latent;
    Tensor k_content;
    Tensor k_pos;
    Tensor keys;
    Tensor values;
    Tensor merged;
    std::vector<float> absorbed_query;
    std::vector<float> weighted_latent;
    std::vector<float> scores;
    std::vector<float> history_content;
    std::vector<float> history_keys;
    std::vector<float> history_values;

    MLAWorkspace(std::size_t num_tokens, std::size_t hidden_dim, std::size_t num_heads,
                 std::size_t latent_dim, std::size_t rope_dim)
        : q({num_tokens, mla_detail::checked_query_width(num_tokens, hidden_dim, num_heads, latent_dim, rope_dim)}),
          q_latent({num_tokens, latent_dim}),
          kv_latent({num_tokens, latent_dim}),
          k_content({num_tokens, hidden_dim}),
          k_pos({num_tokens, rope_dim}),
          keys({num_tokens, num_heads, hidden_dim / num_heads + rope_dim}),
          values({num_tokens, hidden_dim}),
          merged({num_tokens, hidden_dim}),
          absorbed_query(latent_dim),
          weighted_latent(latent_dim) {}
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

inline std::size_t checked_capacity(std::size_t capacity, std::size_t latent, std::size_t rotary) {
    if (capacity == 0 || latent == 0 || rotary == 0 || rotary % 2 != 0) {
        throw std::invalid_argument("MLA cache requires positive dimensions and even RoPE width");
    }
    return capacity;
}

}  // namespace mla_detail

// One layer of one sequence. Only rows [0, length) belong to the current prefix.
struct MLACache {
    Tensor kv_latent;
    Tensor k_pos;
    std::size_t length = 0;

    MLACache(std::size_t capacity, std::size_t latent_dim, std::size_t rope_dim)
        : kv_latent({mla_detail::checked_capacity(capacity, latent_dim, rope_dim), latent_dim}),
          k_pos({capacity, rope_dim}) {}

    std::size_t capacity() const {
        const auto shape = kv_latent.get_shape();
        if (shape.size() != 2) {
            throw std::invalid_argument("MLA cache expects a matrix of latents");
        }
        return shape[0];
    }

    void reset() noexcept { length = 0; }

    // Takes normalized KV latents and positional keys that have already had RoPE applied.
    void append(const TensorInput auto& latent, const TensorInput auto& positions);
};

namespace mla_detail {

inline void check_append(const MLACache& cache, std::size_t tokens, std::size_t latent, std::size_t rotary) {
    const auto capacity = checked_capacity(cache.capacity(), latent, rotary);
    require_shape(cache.kv_latent, {capacity, latent}, "cached KV latents");
    require_shape(cache.k_pos, {capacity, rotary}, "cached positional keys");
    if (cache.length > capacity || tokens > capacity - cache.length) {
        throw std::out_of_range("MLA chunk exceeds cache capacity");
    }
}

// Write unused rows only. A forward pass publishes them after attention succeeds.
inline void stage(MLACache& cache, const TensorInput auto& latent, const TensorInput auto& positions) {
    auto tail = cache.kv_latent.values().subspan(cache.length * latent.get_shape()[1], latent.size());
    std::ranges::copy(latent.values(), tail.begin());
    tail = cache.k_pos.values().subspan(cache.length * positions.get_shape()[1], positions.size());
    std::ranges::copy(positions.values(), tail.begin());
}

}  // namespace mla_detail

inline void MLACache::append(const TensorInput auto& latent, const TensorInput auto& positions) {
    const auto shape = latent.get_shape();
    const auto pos = positions.get_shape();
    if (shape.size() != 2 || pos.size() != 2) {
        throw std::invalid_argument("MLA append expects two matrices");
    }
    mla_detail::require_shape(latent, {shape[0], shape[1]}, "new KV latents");
    mla_detail::require_shape(positions, {shape[0], pos[1]}, "new positional keys");
    mla_detail::check_append(*this, shape[0], shape[1], pos[1]);
    const std::span<const float> sources[] = {latent.values(), positions.values()};
    for (const auto src : sources) {
        if (tensor_detail::overlaps(src, kv_latent.values()) || tensor_detail::overlaps(src, k_pos.values())) {
            throw std::invalid_argument("MLA append sources must not overlap cache storage");
        }
    }
    mla_detail::stage(*this, latent, positions);
    length += shape[0];
}

namespace mla_detail {

struct Layout {
    std::size_t tokens;
    std::size_t hidden;
    std::size_t heads;
    std::size_t latent;
    std::size_t rotary;

    std::size_t head_dim() const { return hidden / heads; }
    std::size_t qk_dim() const { return head_dim() + rotary; }
    float scale() const { return 1.0f / std::sqrt(static_cast<float>(qk_dim())); }
};

inline Layout validate(const TensorInput auto& input, const MLAWeights& weights, const RoPECache& rope,
                       const MLAWorkspace& workspace, const TensorOutput auto& output, std::size_t offset,
                       const MLACache* cache = nullptr) {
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
    if (workspace.absorbed_query.size() != latent || workspace.weighted_latent.size() != latent) {
        throw std::invalid_argument("MLA workspace has incompatible attention buffers");
    }
    require_shape(workspace.k_content, {tokens, hidden}, "key content buffer");
    require_shape(workspace.k_pos, {tokens, rotary}, "positional key buffer");
    require_shape(workspace.keys, {tokens, heads, width / heads}, "keys buffer");
    require_shape(workspace.values, {tokens, hidden}, "values buffer");
    require_shape(workspace.merged, {tokens, hidden}, "merged buffer");

    if (cache) {
        check_append(*cache, tokens, latent, rotary);
    }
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
        workspace.values.values(), workspace.merged.values(), workspace.absorbed_query,
        workspace.weighted_latent, workspace.scores, workspace.history_content,
        workspace.history_keys, workspace.history_values
    };
    if (cache) {
        const auto check_alias = [&](std::span<const float> data) {
            if (tensor_detail::overlaps(data, cache->kv_latent.values()) ||
                tensor_detail::overlaps(data, cache->k_pos.values())) {
                throw std::invalid_argument("MLA cache must be separate from input, weights, RoPE and output");
            }
        };
        for (const auto src : sources) {
            check_alias(src);
        }
        check_alias(output.values());
    }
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
    return {tokens, hidden, heads, latent, rotary};
}

inline void project(const TensorInput auto& input, const MLAWeights& weights, const RoPECache& rope,
                    MLAWorkspace& workspace, const Layout& layout, std::size_t offset) {
    linear(input, weights.q_down, workspace.q_latent);
    rmsnorm(workspace.q_latent, weights.q_norm, workspace.q_latent);
    linear(workspace.q_latent, weights.q_up, workspace.q);

    linear(input, weights.kv_down, workspace.kv_latent);
    rmsnorm(workspace.kv_latent, weights.kv_norm, workspace.kv_latent);
    linear(input, weights.k_rope, workspace.k_pos);

    const std::array q_shape{layout.tokens, layout.heads, layout.qk_dim()};
    const std::array<std::size_t, 3> pos_shape{layout.tokens, 1, layout.rotary};
    MutableTensorView q_view(q_shape, workspace.q.values());
    MutableTensorView k_pos_view(pos_shape, workspace.k_pos.values());
    apply_rope(q_view, rope, offset);
    apply_rope(k_pos_view, rope, offset);
}

// Keep chunk tensors (and any borrowed shapes) stable. Only expanded decode
// needs history scratch. Reserve the full cache capacity on first use.
inline std::span<float> expanded_storage(Tensor& chunk, std::vector<float>& history, std::size_t width,
                                         std::size_t total, std::size_t capacity) {
    if (total == chunk.get_shape()[0]) {
        return chunk.values();
    }
    if (capacity > history.max_size() / width) {
        throw std::length_error("Expanded MLA history exceeds vector capacity");
    }
    if (history.size() < capacity * width) {
        history.resize(capacity * width);
    }
    return std::span{history}.first(total * width);
}

// The uncached and reference cached paths both attend over explicit per-head K and V.
inline void expanded_attention(const MLAWeights& weights, MLAWorkspace& workspace, const Layout& layout,
                               const Tensor& latent, const Tensor& positions, std::size_t prefix) {
    const auto total = prefix + layout.tokens;
    const auto capacity = latent.get_shape()[0];
    const auto head_dim = layout.head_dim();
    const auto qk_dim = layout.qk_dim();
    const std::array latent_shape{total, layout.latent};
    const TensorView active_latent(latent_shape, latent.values().first(total * layout.latent));
    const std::array flat_shape{total, layout.hidden};
    auto content_data = expanded_storage(workspace.k_content, workspace.history_content, layout.hidden, total, capacity);
    auto value_data = expanded_storage(workspace.values, workspace.history_values, layout.hidden, total, capacity);
    MutableTensorView content(flat_shape, content_data);
    MutableTensorView values(flat_shape, value_data);
    linear(active_latent, weights.k_up, content);
    linear(active_latent, weights.v_up, values);

    const std::array key_shape{total, layout.heads, qk_dim};
    auto key_data = expanded_storage(workspace.keys, workspace.history_keys, layout.heads * qk_dim, total, capacity);
    MutableTensorView keys(key_shape, key_data);
    for (std::size_t t = 0; t < total; ++t) {
        // All heads for this token share the same rotated positional key.
        const auto pos = positions.values().subspan(t * layout.rotary, layout.rotary);
        for (std::size_t h = 0; h < layout.heads; ++h) {
            const std::size_t row = t * layout.heads + h;
            auto key = keys.values().subspan(row * qk_dim, qk_dim);
            std::ranges::copy(content.values().subspan(row * head_dim, head_dim), key.begin());
            std::ranges::copy(pos, key.last(layout.rotary).begin());
        }
    }

    const std::array q_shape{layout.tokens, layout.heads, qk_dim};
    const std::array value_shape{total, layout.heads, head_dim};
    const std::array output_shape{layout.tokens, layout.heads, head_dim};
    const TensorView q(q_shape, workspace.q.values());
    const TensorView v(value_shape, values.values());
    MutableTensorView merged(output_shape, workspace.merged.values());
    sdpa(q, keys, v, merged, layout.scale(), prefix);
}

// For one head, each row of k_up and v_up contains a contiguous latent vector.
// Work on a single query at a time, keeping the two cache matrices separate.
inline void absorbed_attention(const MLAWeights& weights, MLAWorkspace& workspace, const Layout& layout,
                               const MLACache& cache) {
    const auto head_dim = layout.head_dim();
    const auto qk_dim = layout.qk_dim();
    const auto scale = layout.scale();  // The original QK width still defines the temperature.
    const auto latents = cache.kv_latent.values();
    const auto positions = cache.k_pos.values();
    auto& query = workspace.absorbed_query;
    auto& weighted = workspace.weighted_latent;
    if (workspace.scores.size() < cache.capacity()) {
        workspace.scores.resize(cache.capacity());
    }

    for (std::size_t t = 0; t < layout.tokens; ++t) {
        const auto visible = cache.length + t + 1;
        auto scores = std::span{workspace.scores}.first(visible);
        for (std::size_t h = 0; h < layout.heads; ++h) {
            const auto row = t * layout.heads + h;
            const auto q = workspace.q.values().subspan(row * qk_dim, qk_dim);
            const auto q_pos = q.last(layout.rotary);

            // q_content^T (W_k c) = (W_k^T q_content)^T c for every cached latent c.
            std::ranges::fill(query, 0.0f);
            for (std::size_t d = 0; d < head_dim; ++d) {
                const auto start = (h * head_dim + d) * layout.latent;
                const auto wk = weights.k_up.values().subspan(start, layout.latent);
                for (std::size_t a = 0; a < layout.latent; ++a) {
                    query[a] += q[d] * wk[a];
                }
            }
            for (std::size_t j = 0; j < visible; ++j) {
                const auto c = latents.subspan(j * layout.latent, layout.latent);
                const auto k_pos = positions.subspan(j * layout.rotary, layout.rotary);
                const float dot = std::inner_product(query.begin(), query.end(), c.begin(), 0.0f);
                scores[j] = std::inner_product(q_pos.begin(), q_pos.end(), k_pos.begin(), dot) * scale;
            }
            softmax_inplace(scores);

            // Sum the latents first, then project that one vector through this head's W_v.
            std::ranges::fill(weighted, 0.0f);
            for (std::size_t j = 0; j < visible; ++j) {
                const auto c = latents.subspan(j * layout.latent, layout.latent);
                for (std::size_t a = 0; a < layout.latent; ++a) {
                    weighted[a] += scores[j] * c[a];
                }
            }
            auto result = workspace.merged.values().subspan(row * head_dim, head_dim);
            for (std::size_t d = 0; d < head_dim; ++d) {
                const auto start = (h * head_dim + d) * layout.latent;
                const auto wv = weights.v_up.values().subspan(start, layout.latent);
                result[d] = std::inner_product(weighted.begin(), weighted.end(), wv.begin(), 0.0f);
            }
        }
    }
}

enum class AttentionMode { expanded, absorbed };

inline void cached_forward(const TensorInput auto& input, const MLAWeights& weights, const RoPECache& rope,
                           MLAWorkspace& workspace, MLACache& cache, TensorOutput auto& output, AttentionMode mode) {
    const auto layout = validate(input, weights, rope, workspace, output, cache.length, &cache);
    project(input, weights, rope, workspace, layout, cache.length);
    stage(cache, workspace.kv_latent, workspace.k_pos);
    if (mode == AttentionMode::absorbed) {
        absorbed_attention(weights, workspace, layout, cache);
    } else {
        expanded_attention(weights, workspace, layout, cache.kv_latent, cache.k_pos, cache.length);
    }
    linear(workspace.merged, weights.o_proj, output);
    cache.length += layout.tokens;
}

}  // namespace mla_detail

// Uncached attention. The offset shifts RoPE positions, with no prefix in SDPA.
inline void mla_forward(const TensorInput auto& input, const MLAWeights& weights, const RoPECache& rope,
                        MLAWorkspace& workspace, TensorOutput auto& output, std::size_t offset = 0) {
    const auto layout = mla_detail::validate(input, weights, rope, workspace, output, offset);
    mla_detail::project(input, weights, rope, workspace, layout, offset);
    mla_detail::expanded_attention(weights, workspace, layout, workspace.kv_latent, workspace.k_pos, 0);
    linear(workspace.merged, weights.o_proj, output);
}

// Pass only the new tokens. Both cached paths can extend the same layer's prefix.
inline void mla_forward_cached(const TensorInput auto& input, const MLAWeights& weights, const RoPECache& rope,
                               MLAWorkspace& workspace, MLACache& cache, TensorOutput auto& output) {
    mla_detail::cached_forward(input, weights, rope, workspace, cache, output, mla_detail::AttentionMode::expanded);
}

inline void mla_forward_cached_absorbed(const TensorInput auto& input, const MLAWeights& weights,
                                        const RoPECache& rope, MLAWorkspace& workspace, MLACache& cache,
                                        TensorOutput auto& output) {
    mla_detail::cached_forward(input, weights, rope, workspace, cache, output, mla_detail::AttentionMode::absorbed);
}

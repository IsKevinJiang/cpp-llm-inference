#include "mla.hpp"

#include <benchmark/benchmark.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <random>

namespace {

// One layer and one new token. Both paths start from identical synthetic
// compressed histories, so the expanded reference must reconstruct K and V.
void BM_MLADecode(benchmark::State& state, bool absorbed) {
    constexpr std::size_t hidden = 512, heads = 8, latent = 128, rotary = 64, capacity = 2048;
    const auto visible = static_cast<std::size_t>(state.range(0));
    Tensor x({1, hidden}), output({1, hidden}), reference({1, hidden});
    Tensor q_down({latent, hidden}), q_norm({latent}), q_up({hidden + heads * rotary, latent});
    Tensor kv_down({latent, hidden}), kv_norm({latent}), k_up({hidden, latent}), v_up({hidden, latent});
    Tensor k_rope({rotary, hidden}), o_proj({hidden, hidden});
    MLACache cache(capacity, latent, rotary);
    RoPECache rope(capacity, rotary);
    MLAWorkspace workspace(1, hidden, heads, latent, rotary);

    std::mt19937 generator(101);
    const auto randomize = [&](Tensor& tensor, float stddev) {
        std::normal_distribution<float> samples(0.0f, stddev);
        for (float& value : tensor.values()) {
            value = samples(generator);
        }
    };
    randomize(x, 1.0f);
    for (auto* tensor : {&q_down, &q_up, &kv_down, &k_up, &v_up, &k_rope, &o_proj}) {
        randomize(*tensor, 0.7f / std::sqrt(static_cast<float>(tensor->get_shape()[1])));
    }
    std::ranges::fill(q_norm.values(), 1.0f);
    std::ranges::fill(kv_norm.values(), 1.0f);
    randomize(cache.kv_latent, 1.0f);
    randomize(cache.k_pos, 0.7f);
    const auto view = [](const Tensor& tensor) { return TensorView(tensor.get_shape(), tensor.values()); };
    const MLAWeights weights{view(q_down), view(q_norm), view(q_up), view(kv_down), view(kv_norm),
                             view(k_up), view(v_up), view(k_rope), view(o_proj)};

    const auto decode = [&] {
        // Only the last row changes. Replay the same step at a fixed prefix length.
        cache.length = visible - 1;
        if (absorbed) {
            mla_forward_cached_absorbed(x, weights, rope, workspace, cache, output);
        } else {
            mla_forward_cached(x, weights, rope, workspace, cache, output);
        }
    };
    // Check the result and warm the workspace before timing.
    MLAWorkspace check(1, hidden, heads, latent, rotary);
    cache.length = visible - 1;
    mla_forward_cached(x, weights, rope, check, cache, reference);
    decode();
    for (std::size_t i = 0; i < hidden; ++i) {
        const float error = std::abs(output.values()[i] - reference.values()[i]);
        if (!std::isfinite(error) || error > 2e-5f) {
            state.SkipWithError("MLA decode differs from the expanded reference");
            return;
        }
    }

    auto* result = output.values().data();
    benchmark::DoNotOptimize(result);
    for (auto _ : state) {
        decode();
        benchmark::ClobberMemory();
    }
}

void lengths(benchmark::internal::Benchmark* bench) {
    bench->ArgName("visible")->Arg(1)->Arg(16)->Arg(128)->Arg(512)->Arg(2048)
        ->UseRealTime()->Unit(benchmark::kMillisecond);
}

BENCHMARK_CAPTURE(BM_MLADecode, expanded, false)->Apply(lengths);
BENCHMARK_CAPTURE(BM_MLADecode, absorbed, true)->Apply(lengths);

}  // namespace

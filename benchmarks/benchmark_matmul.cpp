#include <benchmark/benchmark.h>
#include "matmul.hpp"

#include <cstddef>
#include <random>

template <auto multiply>
static void BM_Matmul(benchmark::State& state) {
    constexpr std::size_t M = 128;
    constexpr std::size_t K = 512;
    constexpr std::size_t N = 1536;

    Tensor A({M, K});
    Tensor B({K, N});
    Tensor output({M, N});

    std::mt19937 generator(42);
    std::uniform_real_distribution<float> distribution(-1.0f, 1.0f);
    for (float& value : A.values()) {
        value = distribution(generator);
    }
    for (float& value : B.values()) {
        value = distribution(generator);
    }

    // Expose the output buffer so the compiler keeps each iteration's writes.
    auto output_data = output.values().data();
    benchmark::DoNotOptimize(output_data);

    // Google Benchmark times only this loop.
    for (auto _ : state) {
        multiply(A, B, output);
        benchmark::ClobberMemory();
    }
}

BENCHMARK_TEMPLATE(BM_Matmul, matmul)->UseRealTime()->Unit(benchmark::kMillisecond);
BENCHMARK_TEMPLATE(BM_Matmul, matmul_ikj)->UseRealTime()->Unit(benchmark::kMillisecond);

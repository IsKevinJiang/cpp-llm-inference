#include <benchmark/benchmark.h>
#include "matmul.hpp"

#include <cstddef>
#include <cstdint>
#include <random>

struct MatmulShape {
    std::int64_t M, K, N;
};

constexpr MatmulShape shapes[] = {
    // Same weight matrix, different token counts.
    {1, 512, 1536},
    {16, 512, 1536},
    {128, 512, 1536},
    {2048, 512, 1536},
    // More weights at a fixed token count.
    {128, 1024, 3072},
    {128, 2048, 6144},
    // Square matrices.
    {512, 512, 512},
    {1024, 1024, 1024},
    {2048, 2048, 2048},
};

static void MatrixSizes(benchmark::internal::Benchmark* bench) {
    for (const auto& [M, K, N] : shapes) {
        bench->Args({M, K, N});
    }
}

static void BlockedMatrixSizes(benchmark::internal::Benchmark* bench) {
    for (const auto& [M, K, N] : shapes) {
        for (int block_size : {8, 16, 32, 64, 128, 256}) {
            bench->Args({M, K, N, block_size});
        }
    }
}

template <auto multiply, typename... Args>
static void BM_Matmul(benchmark::State& state, Args... args) {
    const auto M = static_cast<std::size_t>(state.range(0));
    const auto K = static_cast<std::size_t>(state.range(1));
    const auto N = static_cast<std::size_t>(state.range(2));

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
        multiply(A, B, output, args...);
        benchmark::ClobberMemory();
    }
}

static void BM_MatmulBlocked(benchmark::State& state) {
    const auto block_size = static_cast<std::size_t>(state.range(3));
    BM_Matmul<matmul_blocked<Tensor, Tensor>>(state, block_size);
}

BENCHMARK_TEMPLATE(BM_Matmul, matmul<Tensor, Tensor>)
    ->Name("BM_Matmul<matmul>")
    ->Apply(MatrixSizes)->ArgNames({"M", "K", "N"})
    ->UseRealTime()->Unit(benchmark::kMillisecond);
BENCHMARK_TEMPLATE(BM_Matmul, matmul_ikj<Tensor, Tensor>)
    ->Name("BM_Matmul<matmul_ikj>")
    ->Apply(MatrixSizes)->ArgNames({"M", "K", "N"})
    ->UseRealTime()->Unit(benchmark::kMillisecond);
BENCHMARK(BM_MatmulBlocked)
    ->Apply(BlockedMatrixSizes)->ArgNames({"M", "K", "N", "block"})
    ->UseRealTime()->Unit(benchmark::kMillisecond);

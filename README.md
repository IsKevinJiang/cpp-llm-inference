# C++ LLM Inference Engine

A C++20 CPU inference engine in development for [ModelForge](https://github.com/IsKevinJiang/ModelForge). ModelForge contains the PyTorch model and training code. This repository implements the tensor operations needed to run that model in C++.

## Implementation

| Component | Current behavior |
| --- | --- |
| [Tensor](inference/tensor.hpp) | Owns contiguous float32 storage, checks row-major indices, and exposes data through non-owning spans. |
| [RMSNorm](inference/rmsnorm.hpp) | Normalizes each token across its last dimension using learned weights. Supports caller-provided output buffers and in-place execution. |
| [Matrix multiplication](inference/matmul.hpp) | Multiplies two row-major float32 matrices into a caller-provided output. The [matmul tests](tests/test_matmul.cpp) cover rectangular products, PyTorch reference values, and input validation. |
| [Multi-head latent attention](inference/mla.hpp) | Supports full causal attention, chunked prefill and one-token decode with a compact KV cache. The [MLA guide](docs/mla.md) explains weight absorption and how to benchmark both cached paths. |

## Build and test

Use a C++20 compiler, CMake 3.20 or newer, and Git. The first configuration downloads a pinned version of GoogleTest.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

The [tensor tests](tests/test_tensor.cpp) cover ownership, storage layout, indexing, and bounds checks. The [RMSNorm tests](tests/test_rmsnorm.cpp) include float32 reference values from [ModelForge’s PyTorch implementation](https://github.com/IsKevinJiang/ModelForge/blob/main/modelforge/normalization.py). The tests run without Python, model weights, or a GPU.

## License

[MIT](LICENSE)

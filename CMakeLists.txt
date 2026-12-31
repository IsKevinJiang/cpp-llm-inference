cmake_minimum_required(VERSION 3.20)
project(CppLLMInference LANGUAGES CXX)

include(FetchContent)

# Use extraction time for downloaded files on CMake 3.24 and newer.
if(POLICY CMP0135)
    cmake_policy(SET CMP0135 NEW)
endif()

FetchContent_Declare(
    nlohmann_json
    URL https://github.com/nlohmann/json/releases/download/v3.12.0/json.tar.xz
    URL_HASH SHA256=42f6e95cad6ec532fd372391373363b62a14af6d771056dbfc86160e6dfff7aa
)
FetchContent_MakeAvailable(nlohmann_json)

add_library(inference INTERFACE)
target_include_directories(inference INTERFACE inference)
target_compile_features(inference INTERFACE cxx_std_20)
target_link_libraries(inference INTERFACE nlohmann_json::nlohmann_json)

include(CTest)
option(BUILD_BENCHMARKS "Build inference benchmarks" OFF)

if(BUILD_TESTING)
    FetchContent_Declare(
        googletest
        GIT_REPOSITORY https://github.com/google/googletest.git
        GIT_TAG 063de7e9578f82b369302001269680b4b1553359 # v1.18.0
    )
    FetchContent_MakeAvailable(googletest)

    add_executable(test_tensor tests/test_tensor.cpp)
    target_link_libraries(test_tensor PRIVATE inference GTest::gtest_main)

    include(GoogleTest)
    gtest_discover_tests(test_tensor)

    add_executable(test_tensor_view tests/test_tensor_view.cpp)
    target_link_libraries(test_tensor_view PRIVATE inference GTest::gtest_main)
    gtest_discover_tests(test_tensor_view)

    add_executable(test_rmsnorm tests/test_rmsnorm.cpp)
    target_link_libraries(test_rmsnorm PRIVATE inference GTest::gtest_main)
    gtest_discover_tests(test_rmsnorm)

    add_executable(test_matmul tests/test_matmul.cpp)
    target_link_libraries(test_matmul PRIVATE inference GTest::gtest_main)
    gtest_discover_tests(test_matmul)

    add_executable(test_linear tests/test_linear.cpp)
    target_link_libraries(test_linear PRIVATE inference GTest::gtest_main)
    gtest_discover_tests(test_linear)

    add_executable(test_embedding tests/test_embedding.cpp)
    target_link_libraries(test_embedding PRIVATE inference GTest::gtest_main)
    gtest_discover_tests(test_embedding)

    add_executable(test_swiglu tests/test_swiglu.cpp)
    target_link_libraries(test_swiglu PRIVATE inference GTest::gtest_main)
    gtest_discover_tests(test_swiglu)

    add_executable(test_expert tests/test_expert.cpp)
    target_link_libraries(test_expert PRIVATE inference GTest::gtest_main)
    gtest_discover_tests(test_expert)

    add_executable(test_router tests/test_router.cpp)
    target_link_libraries(test_router PRIVATE inference GTest::gtest_main)
    gtest_discover_tests(test_router)

    add_executable(test_dispatch tests/test_dispatch.cpp)
    target_link_libraries(test_dispatch PRIVATE inference GTest::gtest_main)
    gtest_discover_tests(test_dispatch)

    add_executable(test_moe tests/test_moe.cpp)
    target_link_libraries(test_moe PRIVATE inference GTest::gtest_main)
    gtest_discover_tests(test_moe)

    add_executable(test_rope tests/test_rope.cpp)
    target_link_libraries(test_rope PRIVATE inference GTest::gtest_main)
    gtest_discover_tests(test_rope)

    add_executable(test_sdpa tests/test_sdpa.cpp)
    target_link_libraries(test_sdpa PRIVATE inference GTest::gtest_main)
    gtest_discover_tests(test_sdpa)

    add_executable(test_mla tests/test_mla.cpp)
    target_link_libraries(test_mla PRIVATE inference GTest::gtest_main)
    gtest_discover_tests(test_mla)

    add_executable(test_mapped_file tests/test_mapped_file.cpp)
    target_link_libraries(test_mapped_file PRIVATE inference GTest::gtest_main)
    gtest_discover_tests(test_mapped_file)

    add_executable(test_safetensors tests/test_safetensors.cpp)
    target_link_libraries(test_safetensors PRIVATE inference GTest::gtest_main)
    gtest_discover_tests(test_safetensors)
endif()

if(BUILD_BENCHMARKS)
    set(BENCHMARK_ENABLE_TESTING OFF)
    set(BENCHMARK_ENABLE_INSTALL OFF)
    FetchContent_Declare(
        benchmark
        GIT_REPOSITORY https://github.com/google/benchmark.git
        GIT_TAG eddb0241389718a23a42db6af5f0164b6e0139af # v1.9.4
    )
    FetchContent_MakeAvailable(benchmark)

    add_executable(benchmark_matmul benchmarks/benchmark_matmul.cpp)
    target_link_libraries(benchmark_matmul PRIVATE inference benchmark::benchmark_main)

    add_executable(benchmark_mla benchmarks/benchmark_mla.cpp)
    target_link_libraries(benchmark_mla PRIVATE inference benchmark::benchmark_main)
endif()

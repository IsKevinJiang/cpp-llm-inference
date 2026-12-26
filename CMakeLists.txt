cmake_minimum_required(VERSION 3.20)
project(CppLLMInference LANGUAGES CXX)

add_library(inference INTERFACE)
target_include_directories(inference INTERFACE inference)
target_compile_features(inference INTERFACE cxx_std_20)

include(CTest)
include(FetchContent)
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

    add_executable(test_rmsnorm tests/test_rmsnorm.cpp)
    target_link_libraries(test_rmsnorm PRIVATE inference GTest::gtest_main)
    gtest_discover_tests(test_rmsnorm)

    add_executable(test_matmul tests/test_matmul.cpp)
    target_link_libraries(test_matmul PRIVATE inference GTest::gtest_main)
    gtest_discover_tests(test_matmul)

    add_executable(test_mapped_file tests/test_mapped_file.cpp)
    target_link_libraries(test_mapped_file PRIVATE inference GTest::gtest_main)
    gtest_discover_tests(test_mapped_file)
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
endif()

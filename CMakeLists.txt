cmake_minimum_required(VERSION 3.20)
project(CppLLMInference LANGUAGES CXX)

add_library(inference INTERFACE)
target_include_directories(inference INTERFACE inference)
target_compile_features(inference INTERFACE cxx_std_20)

include(CTest)
if(BUILD_TESTING)
    include(FetchContent)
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
endif()

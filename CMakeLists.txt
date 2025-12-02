cmake_minimum_required(VERSION 3.26)
project(learned_index_rocksdb LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(LEARNED_INDEX_ENABLE_SANITIZERS "Enable address/undefined sanitizers" OFF)

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_LIST_DIR}/cmake")

include(FetchContent)
include(CTest)

if (LEARNED_INDEX_ENABLE_SANITIZERS)
  set(SANITIZER_FLAGS "-fsanitize=address,undefined")
endif()

set(LEARNED_INDEX_SOURCES
    src/learned_index_options.cc
    src/learned_index_types.cc
    src/sst_learned_index_manager.cc
    src/level_learned_index_manager.cc
    src/global_learned_index_manager.cc
    src/rocksdb_integration.cc)

add_library(learned_index STATIC ${LEARNED_INDEX_SOURCES})
target_include_directories(learned_index PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_compile_features(learned_index PUBLIC cxx_std_20)

target_compile_options(learned_index PRIVATE
    -Wall -Wextra -Wpedantic -Wconversion -Wshadow -Werror=return-type)

if (SANITIZER_FLAGS)
  target_compile_options(learned_index PRIVATE ${SANITIZER_FLAGS})
  target_link_options(learned_index PRIVATE ${SANITIZER_FLAGS})
endif()

FetchContent_Declare(
    googletest
    URL https://github.com/google/googletest/archive/refs/tags/v1.15.2.tar.gz
)
set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(googletest)

if (BUILD_TESTING)
  add_executable(learned_index_tests tests/learned_index_tests.cc)
  target_link_libraries(learned_index_tests PRIVATE learned_index GTest::gtest_main)

  include(GoogleTest)
  gtest_discover_tests(learned_index_tests)
endif()

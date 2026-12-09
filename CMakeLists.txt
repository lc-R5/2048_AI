cmake_minimum_required(VERSION 3.16)
project(ai2048 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# -march=native uses every instruction your CPU has (faster), but the binaries
# then only run on this kind of CPU. Turn off with -DNATIVE=OFF.
option(NATIVE "Optimize for this machine's CPU" ON)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
  if(NATIVE)
    add_compile_options(-march=native)
  endif()
endif()

find_package(Threads REQUIRED)

add_executable(evaluate src/evaluate.cpp)
target_include_directories(evaluate PRIVATE src)
target_link_libraries(evaluate PRIVATE Threads::Threads)

add_executable(train src/train.cpp)
target_include_directories(train PRIVATE src)

add_executable(test_board tests/test_board.cpp)
target_include_directories(test_board PRIVATE src)

add_executable(test_ntuple tests/test_ntuple.cpp)
target_include_directories(test_ntuple PRIVATE src)

add_executable(test_search tests/test_search.cpp)
target_include_directories(test_search PRIVATE src)

enable_testing()
add_test(NAME engine COMMAND test_board)
add_test(NAME ntuple COMMAND test_ntuple)
add_test(NAME search COMMAND test_search)

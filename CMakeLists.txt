cmake_minimum_required(VERSION 3.16)
project(hpo_scheduling LANGUAGES CXX)

find_package(OpenMP REQUIRED)
add_executable(hpo src/hpo.cpp)
target_compile_features(hpo PRIVATE cxx_std_17)
target_link_libraries(hpo PRIVATE OpenMP::OpenMP_CXX)
target_compile_options(hpo PRIVATE -O3 -Wall -Wextra -Wpedantic)


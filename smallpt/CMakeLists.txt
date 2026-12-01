cmake_minimum_required(VERSION 3.18)

project(cu_smallpt LANGUAGES CXX CUDA)

# Turing (T4 / RTX 20, sm_75) and Ampere (RTX 30 incl. laptop 3050 Ti, sm_86).
# Override with -DCMAKE_CUDA_ARCHITECTURES=native (CMake >= 3.24) or e.g. 89.
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES 75 86)
endif()

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release)
endif()

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# CUDA renderer
add_executable(cu_smallpt main.cu)
set_target_properties(cu_smallpt PROPERTIES CUDA_STANDARD 14 CXX_STANDARD 14)

# CPU / OpenMP baseline
add_executable(smallpt_cpu smallpt.cpp)
set_target_properties(smallpt_cpu PROPERTIES CXX_STANDARD 14)
find_package(OpenMP)
if(OpenMP_CXX_FOUND)
  target_link_libraries(smallpt_cpu PRIVATE OpenMP::OpenMP_CXX)
endif()

if(MSVC)
  target_compile_definitions(smallpt_cpu PRIVATE _CRT_SECURE_NO_WARNINGS)
  target_compile_options(cu_smallpt PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/wd4819>)
endif()

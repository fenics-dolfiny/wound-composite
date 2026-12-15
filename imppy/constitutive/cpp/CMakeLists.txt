# C++ constitutive kernels selected by kernels.use_cpp: the
# Johnson-Cook law lanes, the hypo constitutive step, the multiplicative path,
# the polar decomposition, with our own 3x3 decompositions (sym3.hpp).
# These are conservative build defaults, not a bitwise mirror contract.
# Different FMA, sincos, builtin and provider choices are eligible under the
# independent constitutive, decomposition and conservation requirements.
cmake_minimum_required(VERSION 3.15)
project(constitutive_cpp LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
set(PYBIND11_FINDPYTHON ON)
find_package(Python 3.11 REQUIRED COMPONENTS Interpreter Development.Module)
set(IMPPY_NATIVE_PYTHON "${Python_EXECUTABLE}")
include("${CMAKE_CURRENT_SOURCE_DIR}/../../cpp/native_output.cmake")
find_package(pybind11 CONFIG REQUIRED)
if(NOT DEFINED CONSTITUTIVE_CPP_SOURCE_SHA256)
  message(FATAL_ERROR "CONSTITUTIVE_CPP_SOURCE_SHA256 is not set: build with make native")
endif()
# Suppress pybind11's automatic LTO before it creates the target.
set(CMAKE_INTERPROCEDURAL_OPTIMIZATION OFF)
pybind11_add_module(_constitutive_cpp MODULE bindings.cpp)
imppy_native_options(_constitutive_cpp)
target_compile_options(_constitutive_cpp PRIVATE -fno-builtin-sin -fno-builtin-cos)
find_package(OpenMP REQUIRED COMPONENTS CXX)
target_link_libraries(_constitutive_cpp PRIVATE OpenMP::OpenMP_CXX)
target_compile_definitions(_constitutive_cpp PRIVATE CONSTITUTIVE_CPP_SOURCE_SHA256="${CONSTITUTIVE_CPP_SOURCE_SHA256}")
set_target_properties(_constitutive_cpp PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${IMPPY_NATIVE_OUTPUT_DIRECTORY}"
  INTERPROCEDURAL_OPTIMIZATION OFF)

# The C++ closest-point kernels behind kernels.use_cpp.

# Build with make native, never by hand: the script computes the source
# hash the extension carries (CONTACT_CPP_SOURCE_SHA256) from the ONE
# definition in imppy/contact/kernels.py, and the loader refuses an extension
# whose hash does not match the sources on disk -- a stale build would run
# different arithmetic under the same flag.

# The options below are the current default, not a Python-bitwise acceptance
# contract. FMA, LTO, CPU targeting and builtin arithmetic may be qualified
# against independent numerical bounds. Preserve finite-value guards and
# conservative geometry proofs, or qualify their replacements explicitly.
cmake_minimum_required(VERSION 3.15)
project(contact_cpp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

set(PYBIND11_FINDPYTHON ON)
find_package(Python 3.11 REQUIRED COMPONENTS Interpreter Development.Module NumPy)
set(IMPPY_NATIVE_PYTHON "${Python_EXECUTABLE}")
include("${CMAKE_CURRENT_SOURCE_DIR}/../../cpp/native_output.cmake")
find_package(pybind11 CONFIG REQUIRED)
find_package(Boost 1.83 REQUIRED)

# Record the resolved exact-arithmetic headers and library with the build.
# No cluster installation path is part of the source or numerical contract.
find_path(IMPPY_CONTACT_GMP_INCLUDE_DIR NAMES gmp.h
  HINTS "${GMP_ROOT}" "$ENV{GMP_ROOT}" "$ENV{EBROOTGMP}" PATH_SUFFIXES include)
find_library(IMPPY_CONTACT_GMP_LIBRARY NAMES gmp
  HINTS "${GMP_ROOT}" "$ENV{GMP_ROOT}" "$ENV{EBROOTGMP}" PATH_SUFFIXES lib lib64)
if(NOT IMPPY_CONTACT_GMP_INCLUDE_DIR OR NOT IMPPY_CONTACT_GMP_LIBRARY)
  message(FATAL_ERROR "Shared GMP development files are required; set GMP_ROOT if not in the compiler search paths")
endif()
if(IMPPY_CONTACT_GMP_LIBRARY MATCHES "\\.a$")
  message(FATAL_ERROR "The qualified contact runtime requires shared GMP, not a static archive")
endif()
file(READ "${IMPPY_CONTACT_GMP_INCLUDE_DIR}/gmp.h" _gmp_header)
foreach(component VERSION VERSION_MINOR VERSION_PATCHLEVEL)
  string(REGEX MATCH "#define[ \t]+__GNU_MP_${component}[ \t]+([0-9]+)" _matched "${_gmp_header}")
  if(NOT _matched)
    message(FATAL_ERROR "Cannot read GMP version from the configured gmp.h")
  endif()
  set(_gmp_${component} "${CMAKE_MATCH_1}")
endforeach()
set(IMPPY_CONTACT_GMP_VERSION "${_gmp_VERSION}.${_gmp_VERSION_MINOR}.${_gmp_VERSION_PATCHLEVEL}" CACHE INTERNAL "Configured GMP header version" FORCE)
if(IMPPY_CONTACT_GMP_VERSION VERSION_LESS "6.3.0")
  message(FATAL_ERROR "Contact exact arithmetic requires GMP >= 6.3.0")
endif()
get_filename_component(IMPPY_CONTACT_GMP_LIBRARY "${IMPPY_CONTACT_GMP_LIBRARY}" REALPATH)
set(IMPPY_CONTACT_GMP_LIBRARY "${IMPPY_CONTACT_GMP_LIBRARY}" CACHE FILEPATH "Resolved shared GMP library" FORCE)
get_filename_component(_gmp_library_directory "${IMPPY_CONTACT_GMP_LIBRARY}" DIRECTORY)
imppy_import_gmp(IMPPY_GMP IMPPY_CONTACT)
list(GET Boost_INCLUDE_DIRS 0 _boost_include)
set(IMPPY_CONTACT_BOOST_INCLUDE_DIR "${_boost_include}" CACHE INTERNAL "Configured exact arithmetic Boost headers" FORCE)
file(STRINGS "${_boost_include}/boost/version.hpp" _boost_version REGEX "^#define BOOST_VERSION [0-9]+")
string(REGEX MATCH "[0-9]+$" _boost_version "${_boost_version}")
if(NOT _boost_version OR _boost_version LESS 108300)
  message(FATAL_ERROR "Configured Boost headers do not provide the reviewed >= 1.83 conversion path")
endif()
set(IMPPY_CONTACT_BOOST_VERSION "${_boost_version}" CACHE INTERNAL "Configured BOOST_VERSION" FORCE)

if(NOT DEFINED CONTACT_CPP_SOURCE_SHA256)
  message(FATAL_ERROR "CONTACT_CPP_SOURCE_SHA256 is not set: build with make native")
endif()

# Set before pybind11_add_module: a later target property cannot remove the
# pybind11::lto flags that pybind11 otherwise attaches automatically.
set(CMAKE_INTERPROCEDURAL_OPTIMIZATION OFF)
# Only bindings.cpp publishes the full source stamp. Isolate its command
# options from the numerical objects: Makefile generators otherwise place the
# changing definition in one shared flags.make and rebuild every source.
add_library(_contact_cpp_bindings OBJECT bindings.cpp)
set_target_properties(_contact_cpp_bindings PROPERTIES
  POSITION_INDEPENDENT_CODE ON
  INTERPROCEDURAL_OPTIMIZATION OFF)
if(NOT DEFINED CMAKE_CXX_VISIBILITY_PRESET)
  set_target_properties(_contact_cpp_bindings PROPERTIES CXX_VISIBILITY_PRESET hidden)
endif()
# Match python_add_library followed by pybind11_add_module's dependency order.
# Otherwise the same include paths appear in a different compiler search order.
target_link_libraries(_contact_cpp_bindings PRIVATE Python::Module pybind11::headers pybind11::module)
pybind11_add_module(_contact_cpp MODULE $<TARGET_OBJECTS:_contact_cpp_bindings> local_bindings.cpp selection_bindings.cpp protocol_bindings.cpp search_bindings.cpp distributed_bindings.cpp ordering_bindings.cpp lifecycle_bindings.cpp)
# Optimized portable kernels with the explicit floating-point flags below.
foreach(compile_target _contact_cpp _contact_cpp_bindings)
  imppy_native_options(${compile_target})
endforeach()
find_package(OpenMP REQUIRED COMPONENTS CXX)      # the lanes of the batched entries (bindings.cpp, set_threads)
find_package(MPI REQUIRED COMPONENTS CXX)
foreach(compile_target _contact_cpp _contact_cpp_bindings)
  target_link_libraries(${compile_target} PRIVATE OpenMP::OpenMP_CXX Python::NumPy MPI::MPI_CXX Boost::headers IMPPY_GMP)
endforeach()
# Preserve the binding's existing module export definition too. All ordinary
# numerical/ABI flags remain identical on both compile targets.
target_compile_definitions(_contact_cpp_bindings PRIVATE _contact_cpp_EXPORTS CONTACT_CPP_SOURCE_SHA256="${CONTACT_CPP_SOURCE_SHA256}")
set_target_properties(_contact_cpp PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${IMPPY_NATIVE_OUTPUT_DIRECTORY}"
  BUILD_RPATH "${_gmp_library_directory}"
  INSTALL_RPATH "${_gmp_library_directory}"
  INTERPROCEDURAL_OPTIMIZATION OFF)

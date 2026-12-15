# One selected interpreter owns its extension, manifest and worker siblings.
execute_process(COMMAND "${IMPPY_NATIVE_PYTHON}" -c
  "import runpy, sys; print(runpy.run_path(sys.argv[1])['bundle_tag']())"
  "${CMAKE_CURRENT_LIST_DIR}/_native_layout.py"
  OUTPUT_VARIABLE IMPPY_NATIVE_ABI OUTPUT_STRIP_TRAILING_WHITESPACE RESULT_VARIABLE _imppy_tag_status)
if(NOT _imppy_tag_status EQUAL 0 OR NOT IMPPY_NATIVE_ABI MATCHES "^cpython-[0-9]+$")
  message(FATAL_ERROR "Cannot select the native CPython bundle directory")
endif()
set(IMPPY_NATIVE_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/${IMPPY_NATIVE_ABI}")

function(imppy_native_options target)
  if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(${target} PRIVATE -O3 -ffp-contract=off -fno-fast-math -fno-builtin-pow -Wall -Wextra)
  else()
    message(FATAL_ERROR "Unsupported native C++ compiler: ${CMAKE_CXX_COMPILER_ID}")
  endif()
  set_target_properties(${target} PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${IMPPY_NATIVE_OUTPUT_DIRECTORY}"
    RUNTIME_OUTPUT_DIRECTORY "${IMPPY_NATIVE_OUTPUT_DIRECTORY}"
    INTERPROCEDURAL_OPTIMIZATION OFF)
endfunction()

function(imppy_import_gmp target prefix)
  add_library(${target} SHARED IMPORTED)
  set_target_properties(${target} PROPERTIES INTERFACE_INCLUDE_DIRECTORIES "${${prefix}_GMP_INCLUDE_DIR}")
  set_target_properties(${target} PROPERTIES IMPORTED_LOCATION "${${prefix}_GMP_LIBRARY}")
endfunction()

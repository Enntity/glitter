# SPDX-License-Identifier: Apache-2.0
cmake_minimum_required(VERSION 3.22)
project(glitter VERSION 0.2.0 LANGUAGES CXX)

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

find_program(GLITTER_LAUNCHER NAMES sccache ccache)
if(GLITTER_LAUNCHER)
  set(CMAKE_CXX_COMPILER_LAUNCHER "${GLITTER_LAUNCHER}")
  set(CMAKE_CUDA_COMPILER_LAUNCHER "${GLITTER_LAUNCHER}")
  message(STATUS "Glitter compiler cache: ${GLITTER_LAUNCHER}")
endif()

set(GLITTER_CUDA "AUTO" CACHE STRING "Enable SM121 CUDA backend (AUTO, ON, OFF)")
set(GLITTER_CUDA_ARCH "120f" CACHE STRING "Target Blackwell arch suffix (120f covers SM120 + SM121 GB10)")
set(GLITTER_TRT "OFF" CACHE STRING "Build optional TensorRT adapter library (AUTO, ON, OFF)")
set(GLITTER_SPARKLES "qwen" CACHE STRING "Semicolon-separated in-tree Sparkles to build (e.g. qwen, NONE)")
option(GLITTER_BUILD_TESTS "Build glitter_tests suite" ON)

set(GLITTER_ENABLE_CUDA OFF)
if(GLITTER_CUDA STREQUAL "ON")
  enable_language(CUDA)
  set(GLITTER_ENABLE_CUDA ON)
elseif(GLITTER_CUDA STREQUAL "AUTO")
  include(CheckLanguage)
  check_language(CUDA)
  if(CMAKE_CUDA_COMPILER)
    enable_language(CUDA)
    set(GLITTER_ENABLE_CUDA ON)
  endif()
endif()

set(GLITTER_ENABLE_TRT OFF)
set(GLITTER_CUDA_ARCH_NUM "")
if(GLITTER_ENABLE_CUDA)
  set(CMAKE_CUDA_STANDARD 20)
  set(CMAKE_CUDA_STANDARD_REQUIRED ON)
  set(CMAKE_CUDA_ARCHITECTURES OFF)
  # CRITICAL for Sparkle plugins: every .so MUST share one single libcudart.so.
  set(CMAKE_CUDA_RUNTIME_LIBRARY Shared)
  find_package(CUDAToolkit REQUIRED)
  string(REGEX REPLACE "^sm_" "" GLITTER_CUDA_ARCH_NUM "${GLITTER_CUDA_ARCH}")

  if(GLITTER_TRT STREQUAL "ON" OR GLITTER_TRT STREQUAL "AUTO")
    find_path(TRT_INCLUDE_DIR NvInfer.h
      PATHS /usr/include/aarch64-linux-gnu /usr/include/x86_64-linux-gnu /usr/local/include)
    find_library(TRT_LIBRARY nvinfer
      PATHS /usr/lib/aarch64-linux-gnu /usr/lib/x86_64-linux-gnu /usr/local/lib)
    if(TRT_INCLUDE_DIR AND TRT_LIBRARY)
      set(GLITTER_ENABLE_TRT ON)
      message(STATUS "Glitter TRT helper enabled: ${TRT_LIBRARY}")
    elseif(GLITTER_TRT STREQUAL "ON")
      message(FATAL_ERROR "GLITTER_TRT=ON requested but TensorRT (NvInfer.h / libnvinfer) not found")
    endif()
  endif()

  message(STATUS "Glitter CUDA enabled: compute_${GLITTER_CUDA_ARCH_NUM}/sm_${GLITTER_CUDA_ARCH_NUM}")
else()
  message(STATUS "Glitter CUDA disabled (host-only build)")
endif()

find_package(Threads REQUIRED)

if(APPLE)
  set(GLITTER_BUILD_RPATH_BIN "@loader_path")
  set(GLITTER_INSTALL_RPATH_BIN "@loader_path/../${CMAKE_INSTALL_LIBDIR};@loader_path")
  set(GLITTER_BUILD_RPATH_SPARKLE "@loader_path/..")
  set(GLITTER_INSTALL_RPATH_SPARKLE "@loader_path/../..")
else()
  set(GLITTER_BUILD_RPATH_BIN "\$ORIGIN")
  set(GLITTER_INSTALL_RPATH_BIN "\$ORIGIN/../${CMAKE_INSTALL_LIBDIR}:\$ORIGIN")
  set(GLITTER_BUILD_RPATH_SPARKLE "\$ORIGIN/..")
  set(GLITTER_INSTALL_RPATH_SPARKLE "\$ORIGIN/../..")
endif()

function(glitter_apply_compile_flags target_name)
  set(options STRICT_CUDA IEEE_CUDA)
  cmake_parse_arguments(ARG "${options}" "" "" ${ARGN})
  target_compile_options(${target_name} PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra -Wpedantic -O3 -fno-rtti>
  )
  if(GLITTER_ENABLE_CUDA)
    target_compile_definitions(${target_name} PUBLIC GLITTER_HAS_CUDA=1)
    if(ARG_STRICT_CUDA)
      set(GLITTER_CUDA_MATH_FLAG --fmad=false)
    elseif(ARG_IEEE_CUDA)
      set(GLITTER_CUDA_MATH_FLAG --fmad=true)
    else()
      set(GLITTER_CUDA_MATH_FLAG --use_fast_math)
    endif()
    target_compile_options(${target_name} PRIVATE
      $<$<COMPILE_LANGUAGE:CUDA>:
        -gencode=arch=compute_${GLITTER_CUDA_ARCH_NUM},code=sm_${GLITTER_CUDA_ARCH_NUM}
        -O3
        ${GLITTER_CUDA_MATH_FLAG}
        --expt-relaxed-constexpr
        --threads=0
        -lineinfo
        -Xcompiler=-O3,-Wall,-Wextra,-fPIC
      >
    )
  else()
    target_compile_definitions(${target_name} PUBLIC GLITTER_HAS_CUDA=0)
  endif()
endfunction()

# ---------------------------------------------------------------------------
# 1. Core Runtime Shared Library (`libglitter_runtime.{so,dylib}`)
#    ZERO model code, ZERO TensorRT, ZERO CUTLASS.
# ---------------------------------------------------------------------------
set(GLITTER_RUNTIME_SOURCES
  src/audio_io.cpp
  src/bpe_tokenizer.cpp
  src/format.cpp
  src/memory.cpp
  src/scheduler.cpp
  src/sparkle.cpp
)
if(GLITTER_ENABLE_CUDA)
  list(APPEND GLITTER_RUNTIME_SOURCES
    src/cuda/cuda_ctx.cu
    src/cuda/kernels_sm121.cu
  )
endif()

add_library(glitter_runtime SHARED ${GLITTER_RUNTIME_SOURCES})
add_library(Glitter::runtime ALIAS glitter_runtime)
target_include_directories(glitter_runtime PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
)
glitter_apply_compile_flags(glitter_runtime)
target_link_libraries(glitter_runtime PUBLIC Threads::Threads ${CMAKE_DL_LIBS})
if(GLITTER_ENABLE_CUDA)
  target_link_libraries(glitter_runtime PUBLIC CUDA::cudart CUDA::cublas)
endif()
set_target_properties(glitter_runtime PROPERTIES
  EXPORT_NAME runtime
  BUILD_RPATH "${GLITTER_BUILD_RPATH_BIN}"
  INSTALL_RPATH "${GLITTER_INSTALL_RPATH_BIN}"
)

# ---------------------------------------------------------------------------
# 2. Optional TensorRT Adapter Library (`libglitter_trt.{so,dylib}`)
# ---------------------------------------------------------------------------
if(GLITTER_ENABLE_TRT)
  add_library(glitter_trt SHARED src/trt_runner.cpp)
  add_library(Glitter::trt ALIAS glitter_trt)
  target_include_directories(glitter_trt PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
  )
  glitter_apply_compile_flags(glitter_trt)
  target_link_libraries(glitter_trt PUBLIC glitter_runtime "${TRT_LIBRARY}")
  target_compile_definitions(glitter_trt PUBLIC GLITTER_HAS_TRT=1)
  target_include_directories(glitter_trt SYSTEM PRIVATE "${TRT_INCLUDE_DIR}")
  set_target_properties(glitter_trt PROPERTIES
    EXPORT_NAME trt
    BUILD_RPATH "${GLITTER_BUILD_RPATH_BIN}"
    INSTALL_RPATH "${GLITTER_INSTALL_RPATH_BIN}"
  )
endif()

# ---------------------------------------------------------------------------
# 3. Optional In-Tree Reference Sparkles (`-DGLITTER_SPARKLES=qwen` or `NONE`)
# ---------------------------------------------------------------------------
function(glitter_add_sparkle arch_name)
  set(options STRICT_CUDA IEEE_CUDA)
  cmake_parse_arguments(ARG "${options}" "" "" ${ARGN})
  set(tgt "glitter_sparkle_${arch_name}")
  add_library(${tgt} SHARED ${ARG_UNPARSED_ARGUMENTS})
  target_include_directories(${tgt} PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/sparkles/${arch_name}")
  if(ARG_STRICT_CUDA)
    glitter_apply_compile_flags(${tgt} STRICT_CUDA)
  elseif(ARG_IEEE_CUDA)
    glitter_apply_compile_flags(${tgt} IEEE_CUDA)
  else()
    glitter_apply_compile_flags(${tgt})
  endif()
  target_link_libraries(${tgt} PRIVATE glitter_runtime)
  set_target_properties(${tgt} PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/sparkles"
    BUILD_RPATH "${GLITTER_BUILD_RPATH_SPARKLE}"
    INSTALL_RPATH "${GLITTER_INSTALL_RPATH_SPARKLE}"
  )
  install(TARGETS ${tgt}
    LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}/glitter/sparkles"
  )
endfunction()

set(GLITTER_BUILT_SPARKLES "")
if(NOT GLITTER_SPARKLES STREQUAL "NONE" AND NOT GLITTER_SPARKLES STREQUAL "")
  foreach(sp IN LISTS GLITTER_SPARKLES)
    if(sp STREQUAL "qwen" AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/sparkles/qwen/sparkle_qwen.cpp")
      glitter_add_sparkle(qwen
        sparkles/qwen/qwen.cpp
        sparkles/qwen/sparkle_qwen.cpp
      )
      list(APPEND GLITTER_BUILT_SPARKLES glitter_sparkle_qwen)
    elseif(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/sparkles/${sp}/CMakeLists.txt")
      add_subdirectory("sparkles/${sp}")
      list(APPEND GLITTER_BUILT_SPARKLES "glitter_sparkle_${sp}")
    else()
      message(FATAL_ERROR "Unknown in-tree Sparkle '${sp}' in GLITTER_SPARKLES")
    endif()
  endforeach()
endif()
add_custom_target(sparkles ALL DEPENDS ${GLITTER_BUILT_SPARKLES})

# ---------------------------------------------------------------------------
# 4. Model-Agnostic `glitter` CLI & Test Suite
# ---------------------------------------------------------------------------
add_executable(glitter src/main.cpp)
glitter_apply_compile_flags(glitter)
target_link_libraries(glitter PRIVATE glitter_runtime)
set_target_properties(glitter PROPERTIES
  BUILD_RPATH "${GLITTER_BUILD_RPATH_BIN}"
  INSTALL_RPATH "${GLITTER_INSTALL_RPATH_BIN}"
)

if(GLITTER_BUILD_TESTS)
  add_executable(glitter_tests tests/test_glitter.cpp)
  glitter_apply_compile_flags(glitter_tests)
  target_link_libraries(glitter_tests PRIVATE glitter_runtime)
  if(GLITTER_BUILT_SPARKLES)
    add_dependencies(glitter_tests sparkles)
  endif()
  set_target_properties(glitter_tests PROPERTIES
    BUILD_RPATH "${GLITTER_BUILD_RPATH_BIN}"
    INSTALL_RPATH "${GLITTER_INSTALL_RPATH_BIN}"
  )
endif()

# ---------------------------------------------------------------------------
# 5. Install SDK (`cmake --install` -> `find_package(Glitter)` for out-of-tree Sparkles)
# ---------------------------------------------------------------------------
set(GLITTER_EXPORT_TARGETS glitter glitter_runtime)
if(GLITTER_ENABLE_TRT)
  list(APPEND GLITTER_EXPORT_TARGETS glitter_trt)
endif()

install(TARGETS ${GLITTER_EXPORT_TARGETS}
  EXPORT GlitterTargets
  RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}"
  LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}"
  ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}"
)
install(DIRECTORY include/glitter DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}")
install(FILES LICENSE DESTINATION "${CMAKE_INSTALL_DATADIR}/glitter")

install(EXPORT GlitterTargets
  FILE GlitterTargets.cmake
  NAMESPACE Glitter::
  DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/Glitter"
)

configure_package_config_file(
  "${CMAKE_CURRENT_SOURCE_DIR}/cmake/GlitterConfig.cmake.in"
  "${CMAKE_CURRENT_BINARY_DIR}/GlitterConfig.cmake"
  INSTALL_DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/Glitter"
)
write_basic_package_version_file(
  "${CMAKE_CURRENT_BINARY_DIR}/GlitterConfigVersion.cmake"
  VERSION "${PROJECT_VERSION}"
  COMPATIBILITY SameMajorVersion
)
install(FILES
  "${CMAKE_CURRENT_BINARY_DIR}/GlitterConfig.cmake"
  "${CMAKE_CURRENT_BINARY_DIR}/GlitterConfigVersion.cmake"
  DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/Glitter"
)

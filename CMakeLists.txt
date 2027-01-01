# SPDX-License-Identifier: Apache-2.0
cmake_minimum_required(VERSION 3.22)
project(glitter VERSION 0.4.2 LANGUAGES CXX)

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
set(GLITTER_CUTLASS_DIR "" CACHE PATH "Optional path to CUTLASS 4.x include dir for FlashHead NVFP4 Sparkle")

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
set(GLITTER_ENABLE_CUTLASS OFF)

if(GLITTER_ENABLE_CUDA)
  set(CMAKE_CUDA_STANDARD 20)
  set(CMAKE_CUDA_STANDARD_REQUIRED ON)
  set(CMAKE_CUDA_ARCHITECTURES OFF)
  # CRITICAL for Sparkle plugins: every .so MUST share one single libcudart.so!
  set(CMAKE_CUDA_RUNTIME_LIBRARY Shared)
  find_package(CUDAToolkit REQUIRED)
  string(REGEX REPLACE "^sm_" "" GLITTER_CUDA_ARCH_NUM "${GLITTER_CUDA_ARCH}")

  find_path(TRT_INCLUDE_DIR NvInfer.h
    PATHS /usr/include/aarch64-linux-gnu /usr/include/x86_64-linux-gnu /usr/local/include)
  find_library(TRT_LIBRARY nvinfer
    PATHS /usr/lib/aarch64-linux-gnu /usr/lib/x86_64-linux-gnu /usr/local/lib)
  if(TRT_INCLUDE_DIR AND TRT_LIBRARY)
    set(GLITTER_ENABLE_TRT ON)
    message(STATUS "Glitter TRT helper enabled (only TRT Sparkles link it): ${TRT_LIBRARY}")
  endif()

  if(NOT GLITTER_CUTLASS_DIR)
    foreach(cand
      /opt/pytorch/pytorch/third_party/cutlass/include
      /opt/pytorch/ao/third_party/cutlass/include
      /usr/local/include)
      if(EXISTS "${cand}/cutlass/gemm/collective/builders/sm120_blockscaled_mma_builder.inl")
        set(GLITTER_CUTLASS_DIR "${cand}")
        break()
      endif()
    endforeach()
  endif()
  if(GLITTER_CUTLASS_DIR AND EXISTS "${GLITTER_CUTLASS_DIR}/cutlass/cutlass.h")
    set(GLITTER_ENABLE_CUTLASS ON)
    message(STATUS "Glitter CUTLASS NVFP4 enabled (FlashHead Sparkle only): ${GLITTER_CUTLASS_DIR}")
  endif()

  message(STATUS "Glitter CUDA enabled: compute_${GLITTER_CUDA_ARCH_NUM}/sm_${GLITTER_CUDA_ARCH_NUM}")
else()
  message(STATUS "Glitter CUDA disabled (host-only build)")
endif()

find_package(Threads REQUIRED)
find_package(ZLIB QUIET)

if(APPLE)
  set(GLITTER_RPATH_BIN "@loader_path")
  set(GLITTER_RPATH_SPARKLE "@loader_path/..")
else()
  set(GLITTER_RPATH_BIN "\$ORIGIN")
  set(GLITTER_RPATH_SPARKLE "\$ORIGIN/..")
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
#    ZERO model code, ZERO TensorRT, ZERO CUTLASS!
# ---------------------------------------------------------------------------
set(GLITTER_RUNTIME_SOURCES
  src/audio_io.cpp
  src/avatar_server.cpp
  src/bpe_tokenizer.cpp
  src/display_carveout.cpp
  src/format.cpp
  src/install.cpp
  src/memory.cpp
  src/scheduler.cpp
  src/sparkle.cpp
)
if(GLITTER_ENABLE_CUDA)
  list(APPEND GLITTER_RUNTIME_SOURCES
    src/cuda/cuda_ctx.cu
    src/cuda/live_detail.cu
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
target_compile_definitions(glitter_runtime PUBLIC GLITTER_VERSION="${PROJECT_VERSION}")
target_link_libraries(glitter_runtime PUBLIC Threads::Threads ${CMAKE_DL_LIBS})
if(GLITTER_ENABLE_CUDA)
  target_link_libraries(glitter_runtime PUBLIC CUDA::cudart CUDA::cublas)
endif()
set_target_properties(glitter_runtime PROPERTIES
  EXPORT_NAME runtime
  BUILD_RPATH "${GLITTER_RPATH_BIN}"
  INSTALL_RPATH "${GLITTER_RPATH_BIN}"
)

# ---------------------------------------------------------------------------
# 2. Optional TensorRT Adapter Library (`libglitter_trt.{so,dylib}`)
#    ONLY Sparkles that need TRT link this — pure CUDA Sparkles never map libnvinfer!
# ---------------------------------------------------------------------------
add_library(glitter_trt SHARED src/trt_runner.cpp)
add_library(Glitter::trt ALIAS glitter_trt)
target_include_directories(glitter_trt PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
)
glitter_apply_compile_flags(glitter_trt)
target_link_libraries(glitter_trt PUBLIC glitter_runtime)
if(GLITTER_ENABLE_TRT)
  target_compile_definitions(glitter_trt PUBLIC GLITTER_HAS_TRT=1)
  target_include_directories(glitter_trt SYSTEM PRIVATE "${TRT_INCLUDE_DIR}")
  target_link_libraries(glitter_trt PUBLIC "${TRT_LIBRARY}")
else()
  target_compile_definitions(glitter_trt PUBLIC GLITTER_HAS_TRT=0)
endif()
set_target_properties(glitter_trt PROPERTIES
  EXPORT_NAME trt
  BUILD_RPATH "${GLITTER_RPATH_BIN}"
  INSTALL_RPATH "${GLITTER_RPATH_BIN}"
)

# Helper macro to declare a dynamic Sparkle plugin in `build/sparkles/`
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
    BUILD_RPATH "${GLITTER_RPATH_SPARKLE}"
    INSTALL_RPATH "${GLITTER_RPATH_SPARKLE}"
  )
endfunction()

# ---------------------------------------------------------------------------
# 3. First-Party Dynamic Sparkle Plugins (`build/sparkles/libglitter_sparkle_*.{so,dylib}`)
# ---------------------------------------------------------------------------

# 3a. Qwen Sparkle (LLM + Scorer) — pure SM121 CUDA, ZERO TRT, ZERO CUTLASS!
glitter_add_sparkle(qwen
  sparkles/qwen/qwen.cpp
  sparkles/qwen/sparkle_qwen.cpp
)

# 3b. Drama 3 Sparkle (40L GDN/FullAttn/MoE + 13L Tower + BPE + Fish DAC TRT)
set(DRAMA3_SOURCES
  sparkles/drama3/bpe.cpp
  sparkles/drama3/drama3.cpp
  sparkles/drama3/sparkle_drama3.cpp
)
if(GLITTER_ENABLE_CUDA)
  list(APPEND DRAMA3_SOURCES sparkles/drama3/kernels_drama3.cu)
endif()
glitter_add_sparkle(drama3 ${DRAMA3_SOURCES})
target_link_libraries(glitter_sparkle_drama3 PRIVATE glitter_trt)
if(GLITTER_ENABLE_CUDA)
  target_link_libraries(glitter_sparkle_drama3 PRIVATE CUDA::cublasLt)
endif()

# 3c. FlashHead Sparkle (30L DiT BF16/NVFP4 cuBLASLt+CUTLASS + Wav2Vec2/LTX-VAE TRT + WanderBank)
set(FLASHHEAD_SOURCES
  sparkles/flashhead/flashhead.cpp
  sparkles/flashhead/wander_bank.cpp
  sparkles/flashhead/sparkle_flashhead.cpp
)
if(GLITTER_ENABLE_CUDA)
  list(APPEND FLASHHEAD_SOURCES sparkles/flashhead/kernels_flashhead.cu)
  if(GLITTER_ENABLE_CUTLASS)
    list(APPEND FLASHHEAD_SOURCES sparkles/flashhead/cutlass_nvfp4_sm121.cu)
  endif()
endif()
glitter_add_sparkle(flashhead ${FLASHHEAD_SOURCES})
target_link_libraries(glitter_sparkle_flashhead PRIVATE glitter_trt)
if(GLITTER_ENABLE_CUDA)
  target_link_libraries(glitter_sparkle_flashhead PRIVATE CUDA::cublasLt)
endif()
if(ZLIB_FOUND)
  target_compile_definitions(glitter_sparkle_flashhead PRIVATE GLITTER_HAS_ZLIB=1)
  target_link_libraries(glitter_sparkle_flashhead PRIVATE ZLIB::ZLIB)
else()
  target_compile_definitions(glitter_sparkle_flashhead PRIVATE GLITTER_HAS_ZLIB=0)
endif()
if(GLITTER_ENABLE_CUTLASS)
  target_compile_definitions(glitter_sparkle_flashhead PRIVATE GLITTER_HAS_CUTLASS=1)
  target_include_directories(glitter_sparkle_flashhead SYSTEM PRIVATE
    "${GLITTER_CUTLASS_DIR}"
    "${GLITTER_CUTLASS_DIR}/../tools/util/include"
  )
else()
  target_compile_definitions(glitter_sparkle_flashhead PRIVATE GLITTER_HAS_CUTLASS=0)
endif()

# 3d. Parakeet 0.6B STT Sparkle (FastConformer TRT + native C++ log-Mel + 2L LSTM/Joint RNNT)
glitter_add_sparkle(parakeet
  sparkles/parakeet/parakeet.cpp
  sparkles/parakeet/sparkle_parakeet.cpp
)
target_link_libraries(glitter_sparkle_parakeet PRIVATE glitter_trt)

# 3d1. Live pictures to twice their size through a small TRT network
glitter_add_sparkle(upscale
  sparkles/upscale/sparkle_upscale.cpp
)
target_link_libraries(glitter_sparkle_upscale PRIVATE glitter_trt)

# 3d2. Fish Audio Realtime1-Mini-ATD Turn Detector Sparkle (pure SM121 CUDA + cuBLAS, ZERO TRT!)
set(ATD_SOURCES
  sparkles/atd/atd.cpp
  sparkles/atd/sparkle_atd.cpp
)
if(GLITTER_ENABLE_CUDA)
  list(APPEND ATD_SOURCES sparkles/atd/kernels_atd.cu)
endif()
glitter_add_sparkle(atd IEEE_CUDA ${ATD_SOURCES})

# 3e. SparkScore d3-ultra 27B NVFP4/FP8 Scorer Sparkle — pure SM121 CUDA + cuBLASLt + TMA!
find_package(JPEG QUIET)
set(SPARKSCORE_SOURCES
  sparkles/sparkscore/pack_store.cpp
  sparkles/sparkscore/vision.cpp
  sparkles/sparkscore/sparkscore.cpp
  sparkles/sparkscore/server.cpp
  sparkles/sparkscore/sparkle_sparkscore.cpp
)
if(GLITTER_ENABLE_CUDA)
  list(APPEND SPARKSCORE_SOURCES
    sparkles/sparkscore/kernels_dense.cu
    sparkles/sparkscore/kernels_gdn.cu
    sparkles/sparkscore/kernels_attn.cu
    sparkles/sparkscore/kernels_elem.cu
    sparkles/sparkscore/kernels_pack.cu
    sparkles/sparkscore/kernels_vision.cu
  )
endif()
glitter_add_sparkle(sparkscore IEEE_CUDA ${SPARKSCORE_SOURCES})
if(GLITTER_ENABLE_CUDA)
  target_link_libraries(glitter_sparkle_sparkscore PRIVATE CUDA::cublasLt CUDA::cuda_driver)
endif()
if(ZLIB_FOUND)
  target_compile_definitions(glitter_sparkle_sparkscore PRIVATE GLITTER_HAS_ZLIB=1)
  target_link_libraries(glitter_sparkle_sparkscore PRIVATE ZLIB::ZLIB)
else()
  target_compile_definitions(glitter_sparkle_sparkscore PRIVATE GLITTER_HAS_ZLIB=0)
endif()
if(JPEG_FOUND)
  target_compile_definitions(glitter_sparkle_sparkscore PRIVATE GLITTER_HAS_JPEG=1)
  target_link_libraries(glitter_sparkle_sparkscore PRIVATE JPEG::JPEG)
else()
  target_compile_definitions(glitter_sparkle_sparkscore PRIVATE GLITTER_HAS_JPEG=0)
endif()

# 3f. Inkling 2 Mini Spark NVFP4 Looped MoE Sparkle — SM121 CUDA + native ViT + cuBLASLt NVFP4 prefill!
set(INKLING_SOURCES
  sparkles/inkling/inkling.cpp
  sparkles/inkling/vision_inkling.cpp
  sparkles/inkling/dflash2.cpp
  sparkles/inkling/sparkle_inkling.cpp
)
if(GLITTER_ENABLE_CUDA)
  list(APPEND INKLING_SOURCES
    sparkles/inkling/kernels_res_conv.cu
    sparkles/inkling/kernels_attn.cu
    sparkles/inkling/kernels_proj.cu
    sparkles/inkling/kernels_skinny.cu
    sparkles/inkling/kernels_moe_decode.cu
    sparkles/inkling/kernels_moe_prefill.cu
    sparkles/inkling/kernels_moe_gemm.cu
    sparkles/inkling/kernels_bm256.cu
    sparkles/inkling/kernels_dflash2.cu
    sparkles/inkling/kernels_vision_inkling.cu
  )
endif()
glitter_add_sparkle(inkling STRICT_CUDA ${INKLING_SOURCES})
if(GLITTER_ENABLE_CUDA)
  target_compile_definitions(glitter_sparkle_inkling PRIVATE HDIM=128)
  target_link_libraries(glitter_sparkle_inkling PRIVATE CUDA::cublasLt)
endif()
if(ZLIB_FOUND)
  target_compile_definitions(glitter_sparkle_inkling PRIVATE GLITTER_HAS_ZLIB=1)
  target_link_libraries(glitter_sparkle_inkling PRIVATE ZLIB::ZLIB)
else()
  target_compile_definitions(glitter_sparkle_inkling PRIVATE GLITTER_HAS_ZLIB=0)
endif()
if(JPEG_FOUND)
  target_compile_definitions(glitter_sparkle_inkling PRIVATE GLITTER_HAS_JPEG=1)
  target_link_libraries(glitter_sparkle_inkling PRIVATE JPEG::JPEG)
else()
  target_compile_definitions(glitter_sparkle_inkling PRIVATE GLITTER_HAS_JPEG=0)
endif()

# 3g. SparkQwen (Qwen4-35B-A3B NVFP4/MXFP8/GDN/QSA/mHC/PLE + ViT + DFlash2) — pure SM121 CUDA, ZERO TRT, ZERO CUTLASS!
set(SPARKQWEN_CORE_SOURCES
  sparkles/sparkqwen/qwen4_ple.cpp
  sparkles/sparkqwen/qwen4_tokenizer.cpp
  sparkles/sparkqwen/qwen4_chat.cpp
  sparkles/sparkqwen/vision_qwen4.cpp
  sparkles/sparkqwen/dflash2_qwen4.cpp
  sparkles/sparkqwen/sparkqwen.cpp
)
if(GLITTER_ENABLE_CUDA)
  list(APPEND SPARKQWEN_CORE_SOURCES
    sparkles/sparkqwen/kernels_proj.cu
    sparkles/sparkqwen/kernels_hc_ple.cu
    sparkles/sparkqwen/kernels_gdn.cu
    sparkles/sparkqwen/kernels_qsa.cu
    sparkles/sparkqwen/kernels_moe.cu
    sparkles/sparkqwen/kernels_vision_qwen4.cu
    sparkles/sparkqwen/kernels_dflash2_qwen4.cu
  )
endif()
add_library(glitter_sparkqwen_core OBJECT ${SPARKQWEN_CORE_SOURCES})
target_include_directories(glitter_sparkqwen_core PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/include"
  "${CMAKE_CURRENT_SOURCE_DIR}/sparkles/sparkqwen"
)
glitter_apply_compile_flags(glitter_sparkqwen_core STRICT_CUDA)
if(GLITTER_ENABLE_CUDA)
  target_compile_definitions(glitter_sparkqwen_core PRIVATE
    C8_H=2048u
    C8_I=512u
    QDF_REPEAT=2
    HCM_FN_U=4u
  )
  target_link_libraries(glitter_sparkqwen_core PRIVATE CUDA::cudart CUDA::cublas CUDA::cublasLt)
endif()
if(ZLIB_FOUND)
  target_compile_definitions(glitter_sparkqwen_core PRIVATE GLITTER_HAS_ZLIB=1)
  target_link_libraries(glitter_sparkqwen_core PRIVATE ZLIB::ZLIB)
else()
  target_compile_definitions(glitter_sparkqwen_core PRIVATE GLITTER_HAS_ZLIB=0)
endif()
if(JPEG_FOUND)
  target_compile_definitions(glitter_sparkqwen_core PRIVATE GLITTER_HAS_JPEG=1)
  target_link_libraries(glitter_sparkqwen_core PRIVATE JPEG::JPEG)
else()
  target_compile_definitions(glitter_sparkqwen_core PRIVATE GLITTER_HAS_JPEG=0)
endif()

glitter_add_sparkle(sparkqwen STRICT_CUDA
  sparkles/sparkqwen/sparkle_sparkqwen.cpp
  $<TARGET_OBJECTS:glitter_sparkqwen_core>
)
if(GLITTER_ENABLE_CUDA)
  target_link_libraries(glitter_sparkle_sparkqwen PRIVATE CUDA::cublasLt)
endif()
if(ZLIB_FOUND)
  target_link_libraries(glitter_sparkle_sparkqwen PRIVATE ZLIB::ZLIB)
endif()
if(JPEG_FOUND)
  target_link_libraries(glitter_sparkle_sparkqwen PRIVATE JPEG::JPEG)
endif()

# 3h. On-demand Bootstrap Portrait Generation Sparkle (FLUX.2-klein-4B / Qwen-Image)
glitter_add_sparkle(flux2
  sparkles/flux2/sparkle_flux2.cpp
)
target_link_libraries(glitter_sparkle_flux2 PRIVATE glitter_trt)

# 3i. On-demand Bootstrap Bookended Motion Video Sparkle (Wan2.2-TI2V-5B / LTX-2.5)
glitter_add_sparkle(wan_motion
  sparkles/wan_motion/sparkle_wan_motion.cpp
)
target_link_libraries(glitter_sparkle_wan_motion PRIVATE glitter_trt)

# 3j. LTX-2.3 & LTX-2.5 22B AV-DiT Open-World Video Sparkles (48L NVFP4 + TRT Video/Audio VAE + Preemptible Quanta)
set(LTX2_CORE_SOURCES
  sparkles/ltx23/ltx23.cpp
)
if(GLITTER_ENABLE_CUDA)
  list(APPEND LTX2_CORE_SOURCES sparkles/ltx23/kernels_ltx23.cu)
endif()
add_library(glitter_ltx2_core OBJECT ${LTX2_CORE_SOURCES})
set_target_properties(glitter_ltx2_core PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(glitter_ltx2_core PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/include"
  "${CMAKE_CURRENT_SOURCE_DIR}/sparkles/ltx23"
)
glitter_apply_compile_flags(glitter_ltx2_core IEEE_CUDA)
target_link_libraries(glitter_ltx2_core PRIVATE glitter_runtime glitter_trt)
if(GLITTER_ENABLE_CUDA)
  target_link_libraries(glitter_ltx2_core PRIVATE CUDA::cublasLt)
endif()

glitter_add_sparkle(ltx23 IEEE_CUDA sparkles/ltx23/sparkle_ltx23.cpp $<TARGET_OBJECTS:glitter_ltx2_core>)
target_link_libraries(glitter_sparkle_ltx23 PRIVATE glitter_trt)
if(GLITTER_ENABLE_CUDA)
  target_link_libraries(glitter_sparkle_ltx23 PRIVATE CUDA::cublasLt)
endif()
if(ZLIB_FOUND)
  target_compile_definitions(glitter_sparkle_ltx23 PRIVATE GLITTER_HAS_ZLIB=1)
  target_link_libraries(glitter_sparkle_ltx23 PRIVATE ZLIB::ZLIB)
else()
  target_compile_definitions(glitter_sparkle_ltx23 PRIVATE GLITTER_HAS_ZLIB=0)
endif()
if(JPEG_FOUND)
  target_compile_definitions(glitter_sparkle_ltx23 PRIVATE GLITTER_HAS_JPEG=1)
  target_link_libraries(glitter_sparkle_ltx23 PRIVATE JPEG::JPEG)
else()
  target_compile_definitions(glitter_sparkle_ltx23 PRIVATE GLITTER_HAS_JPEG=0)
endif()

glitter_add_sparkle(ltx25 IEEE_CUDA sparkles/ltx25/sparkle_ltx25.cpp $<TARGET_OBJECTS:glitter_ltx2_core>)
target_include_directories(glitter_sparkle_ltx25 PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/sparkles/ltx23")
target_link_libraries(glitter_sparkle_ltx25 PRIVATE glitter_trt)
if(GLITTER_ENABLE_CUDA)
  target_link_libraries(glitter_sparkle_ltx25 PRIVATE CUDA::cublasLt)
endif()
if(ZLIB_FOUND)
  target_compile_definitions(glitter_sparkle_ltx25 PRIVATE GLITTER_HAS_ZLIB=1)
  target_link_libraries(glitter_sparkle_ltx25 PRIVATE ZLIB::ZLIB)
else()
  target_compile_definitions(glitter_sparkle_ltx25 PRIVATE GLITTER_HAS_ZLIB=0)
endif()
if(JPEG_FOUND)
  target_compile_definitions(glitter_sparkle_ltx25 PRIVATE GLITTER_HAS_JPEG=1)
  target_link_libraries(glitter_sparkle_ltx25 PRIVATE JPEG::JPEG)
else()
  target_compile_definitions(glitter_sparkle_ltx25 PRIVATE GLITTER_HAS_JPEG=0)
endif()

# 3j2. LTX-2.5 Staged-NVMe Gemma-4-12B + 1D Connector Prompt Encoder (0 GiB steady-state!)
set(LTX25_ENC_SOURCES
  sparkles/ltx25_enc/ltx25_enc.cpp
  sparkles/ltx25_enc/sparkle_ltx25_enc.cpp
)
if(GLITTER_ENABLE_CUDA)
  list(APPEND LTX25_ENC_SOURCES sparkles/ltx25_enc/kernels_ltx25_enc.cu)
endif()
glitter_add_sparkle(ltx25_enc IEEE_CUDA ${LTX25_ENC_SOURCES})
if(GLITTER_ENABLE_CUDA)
  target_link_libraries(glitter_sparkle_ltx25_enc PRIVATE CUDA::cublasLt)
endif()

# 3k. Qwen-Image-2.1-Turbo NVFP4 Sparkle (Two-Stage Sequential NVMe Qwen3-VL-8B + 32L DiT + TRT RGBA VAE)
set(QWEN_IMAGE_SOURCES
  sparkles/qwen_image/qwen_image.cpp
  sparkles/qwen_image/sparkle_qwen_image.cpp
)
if(GLITTER_ENABLE_CUDA)
  list(APPEND QWEN_IMAGE_SOURCES sparkles/qwen_image/kernels_qwen_image.cu)
endif()
glitter_add_sparkle(qwen_image IEEE_CUDA ${QWEN_IMAGE_SOURCES})
target_link_libraries(glitter_sparkle_qwen_image PRIVATE glitter_trt)
if(GLITTER_ENABLE_CUDA)
  target_link_libraries(glitter_sparkle_qwen_image PRIVATE CUDA::cublasLt)
endif()
if(ZLIB_FOUND)
  target_compile_definitions(glitter_sparkle_qwen_image PRIVATE GLITTER_HAS_ZLIB=1)
  target_link_libraries(glitter_sparkle_qwen_image PRIVATE ZLIB::ZLIB)
else()
  target_compile_definitions(glitter_sparkle_qwen_image PRIVATE GLITTER_HAS_ZLIB=0)
endif()
if(JPEG_FOUND)
  target_compile_definitions(glitter_sparkle_qwen_image PRIVATE GLITTER_HAS_JPEG=1)
  target_link_libraries(glitter_sparkle_qwen_image PRIVATE JPEG::JPEG)
else()
  target_compile_definitions(glitter_sparkle_qwen_image PRIVATE GLITTER_HAS_JPEG=0)
endif()

add_custom_target(sparkles ALL DEPENDS
  glitter_sparkle_qwen
  glitter_sparkle_drama3
  glitter_sparkle_flashhead
  glitter_sparkle_parakeet
  glitter_sparkle_upscale
  glitter_sparkle_atd
  glitter_sparkle_sparkscore
  glitter_sparkle_inkling
  glitter_sparkle_sparkqwen
  glitter_sparkle_flux2
  glitter_sparkle_wan_motion
  glitter_sparkle_ltx23
  glitter_sparkle_ltx25
  glitter_sparkle_ltx25_enc
  glitter_sparkle_qwen_image
)

# ---------------------------------------------------------------------------
# 4. Tiny Model-Agnostic `glitter` Binary & Test Suite
#    Links ONLY `glitter_runtime` — zero model headers, zero TRT, zero CUTLASS!
# ---------------------------------------------------------------------------
add_executable(glitter src/main.cpp)
glitter_apply_compile_flags(glitter)
target_link_libraries(glitter PRIVATE glitter_runtime)
set_target_properties(glitter PROPERTIES
  BUILD_RPATH "${GLITTER_RPATH_BIN}"
  INSTALL_RPATH "${GLITTER_RPATH_BIN}"
)

# `glitter install <name>` reads the catalog from beside the binary.
configure_file(sparkles/catalog.json "${CMAKE_BINARY_DIR}/catalog.json" COPYONLY)

add_executable(glitter_tests tests/test_glitter.cpp sparkles/flashhead/wander_bank.cpp)
glitter_apply_compile_flags(glitter_tests)
target_link_libraries(glitter_tests PRIVATE glitter_runtime)
add_dependencies(glitter_tests sparkles)
set_target_properties(glitter_tests PROPERTIES
  BUILD_RPATH "${GLITTER_RPATH_BIN}"
  INSTALL_RPATH "${GLITTER_RPATH_BIN}"
)

add_executable(sparkqwen_tests
  tests/test_sparkqwen.cpp
  $<TARGET_OBJECTS:glitter_sparkqwen_core>
)
target_include_directories(sparkqwen_tests PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/sparkles/sparkqwen")
glitter_apply_compile_flags(sparkqwen_tests)
target_link_libraries(sparkqwen_tests PRIVATE glitter_runtime)
if(GLITTER_ENABLE_CUDA)
  target_link_libraries(sparkqwen_tests PRIVATE CUDA::cublasLt)
endif()
if(ZLIB_FOUND)
  target_compile_definitions(sparkqwen_tests PRIVATE GLITTER_HAS_ZLIB=1)
  target_link_libraries(sparkqwen_tests PRIVATE ZLIB::ZLIB)
else()
  target_compile_definitions(sparkqwen_tests PRIVATE GLITTER_HAS_ZLIB=0)
endif()
if(JPEG_FOUND)
  target_compile_definitions(sparkqwen_tests PRIVATE GLITTER_HAS_JPEG=1)
  target_link_libraries(sparkqwen_tests PRIVATE JPEG::JPEG)
else()
  target_compile_definitions(sparkqwen_tests PRIVATE GLITTER_HAS_JPEG=0)
endif()
add_dependencies(sparkqwen_tests glitter_sparkle_sparkqwen)
set_target_properties(sparkqwen_tests PROPERTIES
  BUILD_RPATH "${GLITTER_RPATH_BIN}"
  INSTALL_RPATH "${GLITTER_RPATH_BIN}"
)

add_executable(drama3_tests
  tests/test_drama3.cpp
  ${DRAMA3_SOURCES}
)
target_include_directories(drama3_tests PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/sparkles/drama3")
glitter_apply_compile_flags(drama3_tests)
target_link_libraries(drama3_tests PRIVATE glitter_runtime glitter_trt)
if(GLITTER_ENABLE_CUDA)
  target_link_libraries(drama3_tests PRIVATE CUDA::cublasLt)
endif()
set_target_properties(drama3_tests PROPERTIES
  BUILD_RPATH "${GLITTER_RPATH_BIN}"
  INSTALL_RPATH "${GLITTER_RPATH_BIN}"
)

add_executable(parakeet_tests
  tests/test_parakeet.cpp
  sparkles/parakeet/parakeet.cpp
  sparkles/parakeet/sparkle_parakeet.cpp
)
target_include_directories(parakeet_tests PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/sparkles/parakeet")
glitter_apply_compile_flags(parakeet_tests)
target_link_libraries(parakeet_tests PRIVATE glitter_runtime glitter_trt)
set_target_properties(parakeet_tests PROPERTIES
  BUILD_RPATH "${GLITTER_RPATH_BIN}"
  INSTALL_RPATH "${GLITTER_RPATH_BIN}"
)

add_executable(atd_tests
  tests/test_atd.cpp
  ${ATD_SOURCES}
)
target_include_directories(atd_tests PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/sparkles/atd")
glitter_apply_compile_flags(atd_tests IEEE_CUDA)
target_link_libraries(atd_tests PRIVATE glitter_runtime)
add_dependencies(atd_tests glitter_sparkle_atd)
set_target_properties(atd_tests PROPERTIES
  BUILD_RPATH "${GLITTER_RPATH_BIN}"
  INSTALL_RPATH "${GLITTER_RPATH_BIN}"
)

# ---------------------------------------------------------------------------
# 5. Install SDK (`cmake --install` -> `find_package(Glitter)` for out-of-tree Sparkles)
# ---------------------------------------------------------------------------
set(GLITTER_EXPORT_TARGETS glitter glitter_runtime glitter_trt)

install(TARGETS ${GLITTER_EXPORT_TARGETS}
  EXPORT GlitterTargets
  RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}"
  LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}"
  ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}"
)
install(DIRECTORY include/glitter DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}")
install(FILES LICENSE CREDITS.md sparkles/catalog.json DESTINATION "${CMAKE_INSTALL_DATADIR}/glitter")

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

# Offline Studio renderer. No adapter dependencies in the serving executable.
if(GLITTER_ENABLE_CUDA AND GLITTER_ENABLE_TRT)
  add_executable(glitter-guided-motion tools/guided/render.cpp tools/guided/unpack.cu)
  glitter_apply_compile_flags(glitter-guided-motion IEEE_CUDA)
  target_include_directories(glitter-guided-motion PRIVATE sparkles/ltx23)
  target_link_libraries(glitter-guided-motion PRIVATE glitter_sparkle_ltx25 glitter_runtime
                        glitter_trt CUDA::cublas CUDA::cudart)
  set_target_properties(glitter-guided-motion PROPERTIES
    BUILD_RPATH "${GLITTER_RPATH_BIN};${GLITTER_RPATH_BIN}/sparkles"
    INSTALL_RPATH "${GLITTER_RPATH_BIN}/../${CMAKE_INSTALL_LIBDIR};${GLITTER_RPATH_BIN}/sparkles")
  install(TARGETS glitter-guided-motion RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}")
  install(TARGETS glitter_sparkle_ltx25 LIBRARY DESTINATION "${CMAKE_INSTALL_BINDIR}/sparkles")
endif()

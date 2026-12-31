cmake_minimum_required(VERSION 3.18)
project(unified_offline_asr LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# Expect SHERPA_ONNX_SRC and SHERPA_ONNX_BUILD to point to the patched
# sherpa-onnx source and prebuilt binary directory.
if(NOT DEFINED SHERPA_ONNX_SRC)
  set(SHERPA_ONNX_SRC "${CMAKE_CURRENT_SOURCE_DIR}/../third_party/sherpa-onnx")
endif()
if(NOT DEFINED SHERPA_ONNX_BUILD)
  set(SHERPA_ONNX_BUILD "${CMAKE_CURRENT_SOURCE_DIR}/../build-macos/sherpa-onnx")
endif()

# Locate fetched dependencies inside sherpa-onnx's _deps directory (or ORT_PREBUILT_DIR).
if(DEFINED ORT_PREBUILT_DIR)
  if(EXISTS "${ORT_PREBUILT_DIR}/headers")
    set(ORT_INCLUDE_DIRS "${ORT_PREBUILT_DIR}/headers")
  else()
    set(ORT_INCLUDE_DIRS "${ORT_PREBUILT_DIR}/include")
  endif()
  if(EXISTS "${ORT_PREBUILT_DIR}/jni/arm64-v8a")
    set(ORT_LIB_DIRS "${ORT_PREBUILT_DIR}/jni/arm64-v8a")
  else()
    set(ORT_LIB_DIRS "${ORT_PREBUILT_DIR}/lib")
  endif()
else()
  file(GLOB ORT_INCLUDE_DIRS "${SHERPA_ONNX_BUILD}/_deps/onnxruntime-src/include")
  file(GLOB ORT_LIB_DIRS
    "${SHERPA_ONNX_BUILD}/_deps/onnxruntime-src/lib"
    "${SHERPA_ONNX_BUILD}/_deps/onnxruntime-src/jni/arm64-v8a"
  )
endif()
file(GLOB JSON_INCLUDE_DIRS "${SHERPA_ONNX_BUILD}/_deps/json-src/include")
file(GLOB KNF_INCLUDE_DIRS "${SHERPA_ONNX_BUILD}/_deps/kaldi_native_fbank-src")
file(GLOB KDEC_INCLUDE_DIRS "${SHERPA_ONNX_BUILD}/_deps/kaldi_decoder-src")
file(GLOB SSP_INCLUDE_DIRS "${SHERPA_ONNX_BUILD}/_deps/simple-sentencepiece-src")
file(GLOB FST_INCLUDE_DIRS "${SHERPA_ONNX_BUILD}/_deps/openfst-src/src/include")
file(GLOB KIO_INCLUDE_DIRS "${SHERPA_ONNX_BUILD}/_deps/kaldi_native_io-src")
file(GLOB EIGEN_INCLUDE_DIRS "${SHERPA_ONNX_BUILD}/_deps/eigen-src")
file(GLOB KALDIFST_INCLUDE_DIRS "${SHERPA_ONNX_BUILD}/_deps/kaldifst-src")

find_library(SHERPA_CORE_LIB sherpa-onnx-core PATHS "${SHERPA_ONNX_BUILD}/lib" NO_DEFAULT_PATH NO_CMAKE_FIND_ROOT_PATH REQUIRED)
find_library(SHERPA_KDEC_LIB kaldi-decoder-core PATHS "${SHERPA_ONNX_BUILD}/lib" NO_DEFAULT_PATH NO_CMAKE_FIND_ROOT_PATH REQUIRED)
find_library(SHERPA_KHMM_LIB kaldi-hmm-gmm-core PATHS "${SHERPA_ONNX_BUILD}/lib" NO_DEFAULT_PATH NO_CMAKE_FIND_ROOT_PATH)
find_library(SHERPA_KNF_LIB kaldi-native-fbank-core PATHS "${SHERPA_ONNX_BUILD}/lib" NO_DEFAULT_PATH NO_CMAKE_FIND_ROOT_PATH REQUIRED)
find_library(SHERPA_KIO_LIB kaldi-native-io-core PATHS "${SHERPA_ONNX_BUILD}/lib" NO_DEFAULT_PATH NO_CMAKE_FIND_ROOT_PATH)
find_library(SHERPA_SSP_LIB ssentencepiece_core PATHS "${SHERPA_ONNX_BUILD}/lib" NO_DEFAULT_PATH NO_CMAKE_FIND_ROOT_PATH REQUIRED)
find_library(SHERPA_KALDIFST_LIB sherpa-onnx-kaldifst-core PATHS "${SHERPA_ONNX_BUILD}/lib" NO_DEFAULT_PATH NO_CMAKE_FIND_ROOT_PATH)
find_library(SHERPA_FSTNGRAM_LIB sherpa-onnx-fstngram PATHS "${SHERPA_ONNX_BUILD}/lib" NO_DEFAULT_PATH NO_CMAKE_FIND_ROOT_PATH)
find_library(SHERPA_FSTLOOKAHEAD_LIB sherpa-onnx-fstlookahead PATHS "${SHERPA_ONNX_BUILD}/lib" NO_DEFAULT_PATH NO_CMAKE_FIND_ROOT_PATH)
find_library(SHERPA_FSTFAR_LIB sherpa-onnx-fstfar PATHS "${SHERPA_ONNX_BUILD}/lib" NO_DEFAULT_PATH NO_CMAKE_FIND_ROOT_PATH)
find_library(SHERPA_FST_LIB sherpa-onnx-fst PATHS "${SHERPA_ONNX_BUILD}/lib" NO_DEFAULT_PATH NO_CMAKE_FIND_ROOT_PATH)
find_library(SHERPA_KISSFFT_LIB kissfft-float PATHS "${SHERPA_ONNX_BUILD}/lib" NO_DEFAULT_PATH NO_CMAKE_FIND_ROOT_PATH)
find_library(SHERPA_UTF8PROC_LIB utf8proc PATHS "${SHERPA_ONNX_BUILD}/lib" NO_DEFAULT_PATH NO_CMAKE_FIND_ROOT_PATH)
find_library(ORT_LIB onnxruntime PATHS ${ORT_LIB_DIRS} "${SHERPA_ONNX_BUILD}/lib" NO_DEFAULT_PATH NO_CMAKE_FIND_ROOT_PATH REQUIRED)

set(UNIFIED_ASR_INCLUDES
  "${CMAKE_CURRENT_SOURCE_DIR}/include"
  "${CMAKE_CURRENT_SOURCE_DIR}/src"
  "${SHERPA_ONNX_SRC}"
  ${ORT_INCLUDE_DIRS}
  ${JSON_INCLUDE_DIRS}
  ${KNF_INCLUDE_DIRS}
  ${KDEC_INCLUDE_DIRS}
  ${SSP_INCLUDE_DIRS}
  ${FST_INCLUDE_DIRS}
  ${KIO_INCLUDE_DIRS}
  ${EIGEN_INCLUDE_DIRS}
  ${KALDIFST_INCLUDE_DIRS}
)

set(UNIFIED_ASR_DEPS
  ${SHERPA_CORE_LIB}
  ${SHERPA_KDEC_LIB}
  ${SHERPA_KNF_LIB}
  ${SHERPA_SSP_LIB}
)
foreach(_opt_lib
  SHERPA_KHMM_LIB
  SHERPA_KIO_LIB
  SHERPA_KALDIFST_LIB
  SHERPA_FSTNGRAM_LIB
  SHERPA_FSTLOOKAHEAD_LIB
  SHERPA_FSTFAR_LIB
  SHERPA_FST_LIB
  SHERPA_KISSFFT_LIB
  SHERPA_UTF8PROC_LIB
)
  if(${_opt_lib})
    list(APPEND UNIFIED_ASR_DEPS ${${_opt_lib}})
  endif()
endforeach()
list(APPEND UNIFIED_ASR_DEPS ${ORT_LIB})

if(ANDROID)
  list(APPEND UNIFIED_ASR_DEPS log android)
elseif(APPLE)
  find_library(FOUNDATION_LIB Foundation)
  list(APPEND UNIFIED_ASR_DEPS ${FOUNDATION_LIB})
endif()

add_library(unified_asr STATIC
  src/language_registry.cc
  src/unified_asr.cc
)
target_include_directories(unified_asr PUBLIC ${UNIFIED_ASR_INCLUDES})
target_link_libraries(unified_asr PUBLIC ${UNIFIED_ASR_DEPS})

# Native CLI & Benchmark Runner (works on macOS ARM64 and Android ARM64 via adb)
add_executable(asr_benchmark_cli
  cli/asr_benchmark_cli.cc
)
target_link_libraries(asr_benchmark_cli PRIVATE unified_asr)
if(APPLE)
  set_target_properties(asr_benchmark_cli PROPERTIES
    BUILD_RPATH "${ORT_LIB_DIRS};${SHERPA_ONNX_BUILD}/lib"
  )
endif()

# Android JNI shared library (built when targeting Android or when JNI is found)
if(ANDROID)
  add_library(unified_asr_jni SHARED
    src/unified_asr_jni.cc
  )
  target_include_directories(unified_asr_jni PRIVATE ${UNIFIED_ASR_INCLUDES})
  target_link_libraries(unified_asr_jni PRIVATE unified_asr)
endif()

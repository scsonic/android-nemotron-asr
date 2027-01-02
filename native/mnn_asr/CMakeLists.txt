cmake_minimum_required(VERSION 3.18)
project(mnn_nemotron_asr LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -O3 -ffast-math")

set(MNN_SRC "${CMAKE_CURRENT_SOURCE_DIR}/../../third_party/MNN" CACHE PATH "MNN source dir")
set(MNN_BUILD "${CMAKE_CURRENT_SOURCE_DIR}/../../build-android-arm64/mnn" CACHE PATH "MNN build dir")
set(JSON_INC "${CMAKE_CURRENT_SOURCE_DIR}/../../build-android-arm64/sherpa-onnx/_deps/json-src/include" CACHE PATH "nlohmann json include")

find_library(MNN_LIB MNN PATHS "${MNN_BUILD}" "${MNN_BUILD}/OFF/arm64-v8a" NO_DEFAULT_PATH NO_CMAKE_FIND_ROOT_PATH REQUIRED)
find_library(MNN_EXPRESS_LIB MNN_Express PATHS "${MNN_BUILD}/express/OFF/arm64-v8a" "${MNN_BUILD}/express" NO_DEFAULT_PATH NO_CMAKE_FIND_ROOT_PATH REQUIRED)

add_library(mnn_nemotron_asr STATIC
  mnn_nemotron_asr.cc
)
target_include_directories(mnn_nemotron_asr PUBLIC
  "${CMAKE_CURRENT_SOURCE_DIR}"
  "${MNN_SRC}/include"
  "${JSON_INC}"
)
target_link_libraries(mnn_nemotron_asr PUBLIC ${MNN_EXPRESS_LIB} ${MNN_LIB})
if(ANDROID)
  target_link_libraries(mnn_nemotron_asr PUBLIC log android)
endif()

add_executable(mnn_asr_bench
  mnn_asr_bench.cc
)
target_link_libraries(mnn_asr_bench PRIVATE mnn_nemotron_asr)

if(ANDROID)
  add_library(mnn_asr_jni SHARED
    mnn_asr_jni.cc
  )
  target_link_libraries(mnn_asr_jni PRIVATE mnn_nemotron_asr dl)
endif()

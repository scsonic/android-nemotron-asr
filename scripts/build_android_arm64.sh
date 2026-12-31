#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
NDK="${ANDROID_NDK_HOME:-$HOME/Library/Android/sdk/ndk/27.0.12077973}"
export PATH="/opt/homebrew/bin:$PATH"

if [ ! -d "$NDK" ]; then
  echo "Android NDK not found at $NDK. Set ANDROID_NDK_HOME." >&2
  exit 1
fi

SHERPA_BUILD="$ROOT/build-android-arm64/sherpa-onnx"
NATIVE_BUILD="$ROOT/build-android-arm64/native"
JNILIBS_DIR="$ROOT/android/asr-sdk/src/main/jniLibs/arm64-v8a"
mkdir -p "$JNILIBS_DIR"

echo "==> [1/2] Building patched sherpa-onnx-core (Android arm64-v8a)"
cmake -B "$SHERPA_BUILD" \
  -S "$ROOT/third_party/sherpa-onnx" \
  -DCMAKE_TOOLCHAIN_FILE="$NDK/build/cmake/android.toolchain.cmake" \
  -DANDROID_ABI=arm64-v8a \
  -DANDROID_PLATFORM=android-26 \
  -DCMAKE_BUILD_TYPE=Release \
  -DSHERPA_ONNX_ENABLE_C_API=OFF \
  -DSHERPA_ONNX_ENABLE_BINARY=OFF \
  -DSHERPA_ONNX_ENABLE_TESTS=OFF \
  -DSHERPA_ONNX_ENABLE_PYTHON=OFF \
  -DSHERPA_ONNX_ENABLE_PORTAUDIO=OFF \
  -DSHERPA_ONNX_ENABLE_TTS=OFF \
  -DSHERPA_ONNX_ENABLE_SPEAKER_DIARIZATION=OFF \
  -DSHERPA_ONNX_ENABLE_WEBSOCKET=OFF \
  -DBUILD_SHARED_LIBS=OFF
cmake --build "$SHERPA_BUILD" --target sherpa-onnx-core -j"$(sysctl -n hw.ncpu 2>/dev/null || nproc)"

echo "==> [2/2] Building unified_asr_jni.so & Android arm64-v8a benchmark CLI"
cmake -B "$NATIVE_BUILD" \
  -S "$ROOT/native" \
  -DCMAKE_TOOLCHAIN_FILE="$NDK/build/cmake/android.toolchain.cmake" \
  -DANDROID_ABI=arm64-v8a \
  -DANDROID_PLATFORM=android-26 \
  -DCMAKE_BUILD_TYPE=Release \
  -DSHERPA_ONNX_SRC="$ROOT/third_party/sherpa-onnx" \
  -DSHERPA_ONNX_BUILD="$SHERPA_BUILD"
cmake --build "$NATIVE_BUILD" -j"$(sysctl -n hw.ncpu 2>/dev/null || nproc)"

cp -f "$NATIVE_BUILD/libunified_asr_jni.so" "$JNILIBS_DIR/"
if [ -f "$SHERPA_BUILD/_deps/onnxruntime-src/jni/arm64-v8a/libonnxruntime.so" ]; then
  cp -f "$SHERPA_BUILD/_deps/onnxruntime-src/jni/arm64-v8a/libonnxruntime.so" "$JNILIBS_DIR/"
fi
echo "==> Done! Android arm64-v8a artifacts:"
ls -lh "$JNILIBS_DIR" "$NATIVE_BUILD/asr_benchmark_cli"

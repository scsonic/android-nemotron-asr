#include <jni.h>
#include <dlfcn.h>
#include <sys/resource.h>

#include <cmath>
#include <string>
#include <vector>

#include "mnn_nemotron_asr.h"
#include "nlohmann/json.hpp"

namespace {

std::string JStr(JNIEnv* env, jstring s) {
  if (!s) return "";
  const char* c = env->GetStringUTFChars(s, nullptr);
  std::string out(c ? c : "");
  if (c) env->ReleaseStringUTFChars(s, c);
  return out;
}

std::vector<std::string> JStrVec(JNIEnv* env, jobjectArray arr) {
  std::vector<std::string> out;
  if (!arr) return out;
  jsize n = env->GetArrayLength(arr);
  out.reserve(n);
  for (jsize i = 0; i < n; ++i) {
    jstring js = static_cast<jstring>(env->GetObjectArrayElement(arr, i));
    out.push_back(JStr(env, js));
    env->DeleteLocalRef(js);
  }
  return out;
}

double GetPeakRssMB() {
  struct rusage ru {};
  if (getrusage(RUSAGE_SELF, &ru) == 0) {
    return static_cast<double>(ru.ru_maxrss) / 1024.0;  // KB -> MB on Linux/Android
  }
  return 0.0;
}

void EnsureGpuBackendLoaded(mnn_asr::BackendType backend) {
  if (backend == mnn_asr::BackendType::kOpenCL) {
    static bool cl_loaded = false;
    if (!cl_loaded) {
      dlopen("libMNN_CL.so", RTLD_NOW | RTLD_GLOBAL);
      cl_loaded = true;
    }
  } else if (backend == mnn_asr::BackendType::kVulkan) {
    static bool vk_loaded = false;
    if (!vk_loaded) {
      dlopen("libMNN_Vulkan.so", RTLD_NOW | RTLD_GLOBAL);
      vk_loaded = true;
    }
  }
}

}  // namespace

extern "C" {

JNIEXPORT jlong JNICALL
Java_com_scsonic_multihotasr_MnnAsrBridge_nativeCreate(
    JNIEnv* env, jclass, jstring j_model_dir, jstring j_encoder_file,
    jstring j_cache_dir, jint backend_id, jint num_threads) {
  mnn_asr::MnnAsrConfig cfg;
  cfg.model_dir = JStr(env, j_model_dir);
  cfg.encoder_file = JStr(env, j_encoder_file);
  if (cfg.encoder_file.empty()) cfg.encoder_file = "encoder_int4.mnn";
  cfg.cache_dir = JStr(env, j_cache_dir);
  cfg.num_threads = num_threads > 0 ? num_threads : 4;
  if (backend_id == 1) cfg.backend = mnn_asr::BackendType::kOpenCL;
  else if (backend_id == 2) cfg.backend = mnn_asr::BackendType::kVulkan;
  else if (backend_id == 3) cfg.backend = mnn_asr::BackendType::kQnnHtp;
  else cfg.backend = mnn_asr::BackendType::kCpu;

  EnsureGpuBackendLoaded(cfg.backend);

  auto* engine = new mnn_asr::MnnNemotronAsr();
  std::string err;
  if (!engine->Init(cfg, &err)) {
    delete engine;
    return 0;
  }
  return reinterpret_cast<jlong>(engine);
}

JNIEXPORT void JNICALL
Java_com_scsonic_multihotasr_MnnAsrBridge_nativeDestroy(JNIEnv*, jclass, jlong handle) {
  auto* engine = reinterpret_cast<mnn_asr::MnnNemotronAsr*>(handle);
  delete engine;
}

JNIEXPORT void JNICALL
Java_com_scsonic_multihotasr_MnnAsrBridge_nativeSetAllowedLanguages(
    JNIEnv* env, jclass, jlong handle, jobjectArray j_langs) {
  auto* engine = reinterpret_cast<mnn_asr::MnnNemotronAsr*>(handle);
  if (!engine) return;
  engine->SetAllowedLanguages(JStrVec(env, j_langs));
}

JNIEXPORT void JNICALL
Java_com_scsonic_multihotasr_MnnAsrBridge_nativeSetHotwords(
    JNIEnv* env, jclass, jlong handle, jobjectArray j_hws, jfloat score) {
  auto* engine = reinterpret_cast<mnn_asr::MnnNemotronAsr*>(handle);
  if (!engine) return;
  engine->SetHotwords(JStrVec(env, j_hws), score);
}

JNIEXPORT void JNICALL
Java_com_scsonic_multihotasr_MnnAsrBridge_nativeReset(JNIEnv*, jclass, jlong handle) {
  auto* engine = reinterpret_cast<mnn_asr::MnnNemotronAsr*>(handle);
  if (engine) engine->Reset();
}

JNIEXPORT void JNICALL
Java_com_scsonic_multihotasr_MnnAsrBridge_nativeAcceptWaveform(
    JNIEnv* env, jclass, jlong handle, jfloatArray j_samples) {
  auto* engine = reinterpret_cast<mnn_asr::MnnNemotronAsr*>(handle);
  if (!engine || !j_samples) return;
  jsize n = env->GetArrayLength(j_samples);
  jfloat* ptr = env->GetFloatArrayElements(j_samples, nullptr);
  if (ptr) {
    engine->AcceptWaveform(ptr, n);
    env->ReleaseFloatArrayElements(j_samples, ptr, JNI_ABORT);
  }
}

JNIEXPORT jstring JNICALL
Java_com_scsonic_multihotasr_MnnAsrBridge_nativeGetPartialText(
    JNIEnv* env, jclass, jlong handle) {
  auto* engine = reinterpret_cast<mnn_asr::MnnNemotronAsr*>(handle);
  if (!engine) return env->NewStringUTF("");
  auto r = engine->GetPartialResult();
  return env->NewStringUTF(r.text.c_str());
}

JNIEXPORT jstring JNICALL
Java_com_scsonic_multihotasr_MnnAsrBridge_nativeFinishUtteranceJson(
    JNIEnv* env, jclass, jlong handle) {
  auto* engine = reinterpret_cast<mnn_asr::MnnNemotronAsr*>(handle);
  if (!engine) return env->NewStringUTF("{}");
  auto r = engine->FinishUtterance();
  nlohmann::json j = {
      {"text", r.text},
      {"isFinal", r.is_final},
      {"firstPartialMs", r.first_partial_ms},
      {"finalLatencyMs", r.final_latency_ms},
      {"audioDurationSec", r.audio_duration_sec},
      {"rtf", r.rtf},
  };
  return env->NewStringUTF(j.dump().c_str());
}

// All-in-C++ PCM16 microphone processor (zero Java allocations / zero JSON per chunk!)
// outMeta[7] = {micLevel, isFinal, autoEndpointed, firstPartialMs, finalLatencyMs, durMs, rtfMilli}
JNIEXPORT jstring JNICALL
Java_com_scsonic_multihotasr_MnnAsrBridge_nativeProcessMicPcm16(
    JNIEnv* env, jclass, jlong handle, jshortArray j_pcm16, jint count,
    jboolean enable_vad, jintArray j_out_meta) {
  auto* engine = reinterpret_cast<mnn_asr::MnnNemotronAsr*>(handle);
  if (!engine || !j_pcm16 || count <= 0) return env->NewStringUTF("");

  jshort* ptr = env->GetShortArrayElements(j_pcm16, nullptr);
  mnn_asr::MnnAsrResult r;
  if (ptr) {
    r = engine->ProcessMicPcm16(reinterpret_cast<const int16_t*>(ptr), count, enable_vad == JNI_TRUE);
    env->ReleaseShortArrayElements(j_pcm16, ptr, JNI_ABORT);
  }

  if (j_out_meta && env->GetArrayLength(j_out_meta) >= 7) {
    jint meta[7] = {
        r.mic_level,
        r.is_final ? 1 : 0,
        r.auto_endpointed ? 1 : 0,
        static_cast<jint>(std::llround(r.first_partial_ms)),
        static_cast<jint>(std::llround(r.final_latency_ms)),
        static_cast<jint>(std::llround(r.audio_duration_sec * 1000.0)),
        static_cast<jint>(std::llround(r.rtf * 1000.0)),
    };
    env->SetIntArrayRegion(j_out_meta, 0, 7, meta);
  }
  return env->NewStringUTF(r.text.c_str());
}

JNIEXPORT jstring JNICALL
Java_com_scsonic_multihotasr_MnnAsrBridge_nativeGetInfoJson(
    JNIEnv* env, jclass, jlong handle) {
  auto* engine = reinterpret_cast<mnn_asr::MnnNemotronAsr*>(handle);
  nlohmann::json j = {
      {"engine", "Pure C++ MNN (Zero ONNXRuntime)"},
      {"activeBackend", engine ? engine->GetActiveBackendName() : ""},
      {"modelLoadTimeMs", engine ? engine->GetLoadTimeMs() : 0.0},
      {"peakRssMB", GetPeakRssMB()},
      {"supportedLocales", engine ? engine->GetSupportedLocales() : std::vector<std::string>{}},
  };
  return env->NewStringUTF(j.dump().c_str());
}

}  // extern "C"

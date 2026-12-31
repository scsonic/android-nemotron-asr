#ifdef __ANDROID__
#include <jni.h>
#else
#if __has_include(<jni.h>)
#include <jni.h>
#endif
#endif

#if defined(JNIEXPORT)

#include <string>
#include <vector>

#include "nlohmann/json.hpp"
#include "unified_asr.h"

namespace {

std::string JStringToStd(JNIEnv *env, jstring s) {
  if (!s) return "";
  const char *c = env->GetStringUTFChars(s, nullptr);
  std::string out(c ? c : "");
  if (c) env->ReleaseStringUTFChars(s, c);
  return out;
}

std::vector<std::string> JStringArrayToVec(JNIEnv *env, jobjectArray arr) {
  std::vector<std::string> out;
  if (!arr) return out;
  jsize n = env->GetArrayLength(arr);
  out.reserve(n);
  for (jsize i = 0; i < n; ++i) {
    jstring js = static_cast<jstring>(env->GetObjectArrayElement(arr, i));
    out.push_back(JStringToStd(env, js));
    env->DeleteLocalRef(js);
  }
  return out;
}

jstring StatusToJsonJString(JNIEnv *env, const unified_asr::AsrStatus &st) {
  nlohmann::json j = {
      {"ok", st.ok},
      {"errorCode", st.error_code},
      {"message", st.message},
  };
  return env->NewStringUTF(j.dump().c_str());
}

jstring ResultToJsonJString(JNIEnv *env, const unified_asr::AsrResult &r) {
  nlohmann::json j = {
      {"text", r.text},
      {"detectedLanguageBcp47", r.detected_language_bcp47},
      {"detectedLanguageRaw", r.detected_language_raw},
      {"isFinal", r.is_final},
      {"firstPartialMs", r.first_partial_ms},
      {"finalLatencyMs", r.final_latency_ms},
      {"audioDurationSec", r.audio_duration_sec},
      {"rtf", r.rtf},
  };
  return env->NewStringUTF(j.dump().c_str());
}

}  // namespace

extern "C" {

JNIEXPORT jlong JNICALL
Java_com_newasr_sdk_NativeAsrBridge_nativeCreateEngine(
    JNIEnv *env, jclass, jint model_type, jstring model_dir, jint num_threads,
    jstring provider, jstring decoding_method, jint allowlist_strategy,
    jfloat hotwords_score) {
  unified_asr::UnifiedAsrConfig cfg;
  cfg.model_type = model_type == 0
                       ? unified_asr::ModelType::kNemotron35Streaming
                       : unified_asr::ModelType::kQwen3Asr06B;
  cfg.model_dir = JStringToStd(env, model_dir);
  cfg.num_threads = num_threads > 0 ? num_threads : 4;
  std::string prov = JStringToStd(env, provider);
  if (!prov.empty()) cfg.provider = prov;
  std::string dm = JStringToStd(env, decoding_method);
  if (!dm.empty()) cfg.decoding_method = dm;
  cfg.allowlist_strategy =
      allowlist_strategy == 1
          ? unified_asr::AllowlistStrategy::kMultiPromptScoring
          : unified_asr::AllowlistStrategy::kAutoSinglePass;
  cfg.hotwords_score = hotwords_score > 0 ? hotwords_score : 1.5f;

  unified_asr::AsrStatus st;
  auto engine = unified_asr::UnifiedAsrEngine::Create(cfg, &st);
  if (!engine) {
    return 0;
  }
  return reinterpret_cast<jlong>(engine.release());
}

JNIEXPORT void JNICALL
Java_com_newasr_sdk_NativeAsrBridge_nativeDestroyEngine(JNIEnv *, jclass,
                                                        jlong handle) {
  auto *engine = reinterpret_cast<unified_asr::UnifiedAsrEngine *>(handle);
  delete engine;
}

JNIEXPORT jstring JNICALL
Java_com_newasr_sdk_NativeAsrBridge_nativeGetSupportedLanguagesJson(
    JNIEnv *env, jclass, jlong engine_handle) {
  auto *engine =
      reinterpret_cast<unified_asr::UnifiedAsrEngine *>(engine_handle);
  nlohmann::json arr = nlohmann::json::array();
  if (engine) {
    for (const auto &c : engine->GetSupportedLanguages()) {
      arr.push_back({
          {"bcp47", c.bcp47},
          {"modelCode", c.model_code},
          {"displayName", c.display_name},
          {"tier", c.tier},
      });
    }
  }
  return env->NewStringUTF(arr.dump().c_str());
}

JNIEXPORT jstring JNICALL
Java_com_newasr_sdk_NativeAsrBridge_nativeGetEngineInfoJson(
    JNIEnv *env, jclass, jlong engine_handle) {
  auto *engine =
      reinterpret_cast<unified_asr::UnifiedAsrEngine *>(engine_handle);
  nlohmann::json j = {
      {"modelName", engine ? engine->GetModelName() : ""},
      {"supportsNativeStreaming", engine ? engine->SupportsNativeStreaming() : false},
      {"hotwordMechanism", engine ? engine->GetHotwordMechanism() : ""},
      {"modelLoadTimeMs", engine ? engine->GetModelLoadTimeMs() : 0.0},
      {"peakRssMB", unified_asr::GetProcessPeakRssMB()},
  };
  return env->NewStringUTF(j.dump().c_str());
}

JNIEXPORT jlong JNICALL
Java_com_newasr_sdk_NativeAsrBridge_nativeCreateSession(JNIEnv *, jclass,
                                                        jlong engine_handle) {
  auto *engine =
      reinterpret_cast<unified_asr::UnifiedAsrEngine *>(engine_handle);
  if (!engine) return 0;
  auto sess = engine->CreateSession();
  return reinterpret_cast<jlong>(sess.release());
}

JNIEXPORT void JNICALL
Java_com_newasr_sdk_NativeAsrBridge_nativeDestroySession(JNIEnv *, jclass,
                                                         jlong session_handle) {
  auto *sess =
      reinterpret_cast<unified_asr::UnifiedAsrSession *>(session_handle);
  delete sess;
}

JNIEXPORT jstring JNICALL
Java_com_newasr_sdk_NativeAsrBridge_nativeSetAllowedLanguages(
    JNIEnv *env, jclass, jlong session_handle, jobjectArray langs) {
  auto *sess =
      reinterpret_cast<unified_asr::UnifiedAsrSession *>(session_handle);
  if (!sess) {
    return StatusToJsonJString(
        env, unified_asr::AsrStatus::Error("INVALID_SESSION", "Null session"));
  }
  auto vec = JStringArrayToVec(env, langs);
  return StatusToJsonJString(env, sess->SetAllowedLanguages(vec));
}

JNIEXPORT jstring JNICALL
Java_com_newasr_sdk_NativeAsrBridge_nativeClearAllowedLanguages(
    JNIEnv *env, jclass, jlong session_handle) {
  auto *sess =
      reinterpret_cast<unified_asr::UnifiedAsrSession *>(session_handle);
  if (!sess) {
    return StatusToJsonJString(
        env, unified_asr::AsrStatus::Error("INVALID_SESSION", "Null session"));
  }
  return StatusToJsonJString(env, sess->ClearAllowedLanguages());
}

JNIEXPORT jstring JNICALL
Java_com_newasr_sdk_NativeAsrBridge_nativeSetHotwords(JNIEnv *env, jclass,
                                                      jlong session_handle,
                                                      jobjectArray hotwords,
                                                      jfloat boost_score) {
  auto *sess =
      reinterpret_cast<unified_asr::UnifiedAsrSession *>(session_handle);
  if (!sess) {
    return StatusToJsonJString(
        env, unified_asr::AsrStatus::Error("INVALID_SESSION", "Null session"));
  }
  auto vec = JStringArrayToVec(env, hotwords);
  return StatusToJsonJString(env, sess->SetHotwords(vec, boost_score));
}

JNIEXPORT jstring JNICALL
Java_com_newasr_sdk_NativeAsrBridge_nativeAddHotword(JNIEnv *env, jclass,
                                                     jlong session_handle,
                                                     jstring hotword) {
  auto *sess =
      reinterpret_cast<unified_asr::UnifiedAsrSession *>(session_handle);
  if (!sess) {
    return StatusToJsonJString(
        env, unified_asr::AsrStatus::Error("INVALID_SESSION", "Null session"));
  }
  return StatusToJsonJString(env,
                             sess->AddHotword(JStringToStd(env, hotword)));
}

JNIEXPORT jstring JNICALL
Java_com_newasr_sdk_NativeAsrBridge_nativeRemoveHotword(JNIEnv *env, jclass,
                                                        jlong session_handle,
                                                        jstring hotword) {
  auto *sess =
      reinterpret_cast<unified_asr::UnifiedAsrSession *>(session_handle);
  if (!sess) {
    return StatusToJsonJString(
        env, unified_asr::AsrStatus::Error("INVALID_SESSION", "Null session"));
  }
  return StatusToJsonJString(env,
                             sess->RemoveHotword(JStringToStd(env, hotword)));
}

JNIEXPORT jstring JNICALL
Java_com_newasr_sdk_NativeAsrBridge_nativeClearHotwords(JNIEnv *env, jclass,
                                                        jlong session_handle) {
  auto *sess =
      reinterpret_cast<unified_asr::UnifiedAsrSession *>(session_handle);
  if (!sess) {
    return StatusToJsonJString(
        env, unified_asr::AsrStatus::Error("INVALID_SESSION", "Null session"));
  }
  return StatusToJsonJString(env, sess->ClearHotwords());
}

JNIEXPORT void JNICALL
Java_com_newasr_sdk_NativeAsrBridge_nativeAcceptWaveform(
    JNIEnv *env, jclass, jlong session_handle, jint sample_rate,
    jfloatArray samples) {
  auto *sess =
      reinterpret_cast<unified_asr::UnifiedAsrSession *>(session_handle);
  if (!sess || !samples) return;
  jsize n = env->GetArrayLength(samples);
  jfloat *ptr = env->GetFloatArrayElements(samples, nullptr);
  if (ptr) {
    sess->AcceptWaveform(sample_rate, ptr, n);
    env->ReleaseFloatArrayElements(samples, ptr, JNI_ABORT);
  }
}

JNIEXPORT jstring JNICALL
Java_com_newasr_sdk_NativeAsrBridge_nativeGetPartialResultJson(
    JNIEnv *env, jclass, jlong session_handle) {
  auto *sess =
      reinterpret_cast<unified_asr::UnifiedAsrSession *>(session_handle);
  if (!sess) return env->NewStringUTF("{}");
  return ResultToJsonJString(env, sess->GetPartialResult());
}

JNIEXPORT jstring JNICALL
Java_com_newasr_sdk_NativeAsrBridge_nativeFinishUtteranceJson(
    JNIEnv *env, jclass, jlong session_handle) {
  auto *sess =
      reinterpret_cast<unified_asr::UnifiedAsrSession *>(session_handle);
  if (!sess) return env->NewStringUTF("{}");
  return ResultToJsonJString(env, sess->FinishUtterance());
}

JNIEXPORT void JNICALL
Java_com_newasr_sdk_NativeAsrBridge_nativeResetUtterance(JNIEnv *, jclass,
                                                         jlong session_handle) {
  auto *sess =
      reinterpret_cast<unified_asr::UnifiedAsrSession *>(session_handle);
  if (sess) sess->ResetUtterance();
}

}  // extern "C"

#endif  // JNIEXPORT

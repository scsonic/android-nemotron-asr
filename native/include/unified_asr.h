#ifndef UNIFIED_ASR_H_
#define UNIFIED_ASR_H_

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace unified_asr {

enum class ModelType {
  kNemotron35Streaming = 0,
  kQwen3Asr06B = 1,
};

enum class AllowlistStrategy {
  // Single-pass decode-time logit/trie masking (default, lowest latency).
  kAutoSinglePass = 0,
  // Nemotron 3.5 optional multi-prompt batched scoring over allowed locales.
  kMultiPromptScoring = 1,
};

struct LanguageCapability {
  std::string bcp47;         // Standard BCP-47 tag, e.g. "ja-JP", "zh-TW"
  std::string model_code;    // Model-native code, e.g. "ja-JP" or "Japanese"
  std::string display_name;  // Human-readable name
  std::string tier;          // "transcription_ready", "broad_coverage",
                             // "adaptation_ready", or "supported"
};

struct AsrStatus {
  bool ok = true;
  std::string error_code = "OK";
  std::string message;

  static AsrStatus Ok() { return {true, "OK", ""}; }
  static AsrStatus Error(const std::string &code, const std::string &msg) {
    return {false, code, msg};
  }
};

struct UnifiedAsrConfig {
  ModelType model_type = ModelType::kNemotron35Streaming;
  std::string model_dir;
  int32_t num_threads = 4;
  std::string provider = "cpu";
  // Nemotron 3.5 options:
  // Use "modified_beam_search" to enable decoder-level ContextGraph hotwords.
  std::string decoding_method = "modified_beam_search";
  int32_t max_active_paths = 4;
  float hotwords_score = 1.5f;
  // Qwen3-ASR options:
  int32_t qwen3_max_total_len = 512;
  int32_t qwen3_max_new_tokens = 128;
  // Multi-language allowlist strategy:
  AllowlistStrategy allowlist_strategy = AllowlistStrategy::kAutoSinglePass;
};

struct AsrResult {
  std::string text;
  std::string detected_language_bcp47;
  std::string detected_language_raw;
  bool is_final = false;
  double first_partial_ms = 0.0;
  double final_latency_ms = 0.0;
  double audio_duration_sec = 0.0;
  double rtf = 0.0;
};

class UnifiedAsrSession {
 public:
  virtual ~UnifiedAsrSession() = default;

  // Dynamically set allowed BCP-47 languages (e.g. {"ja-JP", "en-US"} or {"*"}).
  // Rejects empty list or any unsupported language with an explicit error.
  // Takes effect cleanly at the next utterance boundary without reloading model.
  virtual AsrStatus SetAllowedLanguages(
      const std::vector<std::string> &bcp47_list) = 0;

  // Revert to unrestricted Auto language detection.
  virtual AsrStatus ClearAllowedLanguages() = 0;

  virtual std::vector<std::string> GetAllowedLanguages() const = 0;

  // Session-level hotword / context biasing management.
  virtual AsrStatus SetHotwords(const std::vector<std::string> &hotwords,
                                float boost_score = 1.5f) = 0;
  virtual AsrStatus AddHotword(const std::string &hotword) = 0;
  virtual AsrStatus RemoveHotword(const std::string &hotword) = 0;
  virtual AsrStatus ClearHotwords() = 0;
  virtual std::vector<std::string> GetHotwords() const = 0;

  // Feed 16kHz (or arbitrary sample_rate, auto-resampled) float32 PCM in [-1,1].
  virtual void AcceptWaveform(int32_t sample_rate, const float *samples,
                              int32_t n) = 0;

  // Retrieve current streaming partial result (Nemotron 3.5 true streaming;
  // Qwen3-ASR returns empty until FinishUtterance unless buffered).
  virtual AsrResult GetPartialResult() = 0;

  // Finalize current utterance, return final transcript & latency metrics,
  // and cleanly reset stream state (applying any staged allowlist/hotwords).
  virtual AsrResult FinishUtterance() = 0;

  // Explicitly reset utterance state & caches immediately.
  virtual void ResetUtterance() = 0;
};

class UnifiedAsrEngine {
 public:
  virtual ~UnifiedAsrEngine() = default;

  static std::unique_ptr<UnifiedAsrEngine> Create(const UnifiedAsrConfig &cfg,
                                                  AsrStatus *status);

  virtual ModelType GetModelType() const = 0;
  virtual std::string GetModelName() const = 0;
  virtual bool SupportsNativeStreaming() const = 0;
  virtual std::string GetHotwordMechanism() const = 0;
  virtual double GetModelLoadTimeMs() const = 0;

  // Dynamically discovered capability list for this loaded model.
  virtual std::vector<LanguageCapability> GetSupportedLanguages() const = 0;

  // Validate a BCP-47 tag and map to model-native language code.
  virtual AsrStatus ResolveLanguage(const std::string &bcp47,
                                    LanguageCapability *out_cap) const = 0;

  virtual std::unique_ptr<UnifiedAsrSession> CreateSession() = 0;
};

// Utility to measure current process Peak RSS in megabytes (macOS & Linux/Android).
double GetProcessPeakRssMB();

}  // namespace unified_asr

#endif  // UNIFIED_ASR_H_

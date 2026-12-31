#ifndef UNIFIED_ASR_LANGUAGE_REGISTRY_H_
#define UNIFIED_ASR_LANGUAGE_REGISTRY_H_

#include <string>
#include <unordered_map>
#include <vector>

#include "unified_asr.h"

namespace unified_asr {

class LanguageRegistry {
 public:
  // Build Nemotron 3.5 capability list dynamically from ONNX encoder metadata
  // ("prompt_dictionary" JSON extracted via sherpa-onnx / ONNX Runtime).
  static LanguageRegistry ForNemotron35(
      const std::vector<std::string> &onnx_locales);

  // Build Qwen3-ASR 0.6B capability list from official Qwen3-ASR
  // SUPPORTED_LANGUAGES (30 languages) mapped to standard BCP-47 tags.
  static LanguageRegistry ForQwen3Asr();

  const std::vector<LanguageCapability> &All() const { return caps_; }

  // Strict BCP-47 lookup (case-insensitive, normalizes '_' -> '-').
  AsrStatus Resolve(const std::string &bcp47,
                    LanguageCapability *out_cap) const;

  // Reverse lookup from model-native language code (e.g. "Japanese" or "ja-JP")
  // to canonical BCP-47 tag.
  std::string ModelCodeToBcp47(const std::string &model_code) const;

 private:
  void Add(const LanguageCapability &cap);

  std::vector<LanguageCapability> caps_;
  std::unordered_map<std::string, size_t> bcp47_to_idx_;
  std::unordered_map<std::string, std::string> model_to_bcp47_;
};

std::string NormalizeBcp47Key(const std::string &s);

}  // namespace unified_asr

#endif  // UNIFIED_ASR_LANGUAGE_REGISTRY_H_

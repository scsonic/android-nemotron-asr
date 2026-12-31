#include "language_registry.h"

#include <algorithm>
#include <cctype>
#include <unordered_set>

namespace unified_asr {

std::string NormalizeBcp47Key(const std::string &s) {
  std::string out;
  out.reserve(s.size());
  for (char c : s) {
    if (std::isspace(static_cast<unsigned char>(c))) continue;
    if (c == '_') {
      out.push_back('-');
    } else if (c >= 'A' && c <= 'Z') {
      out.push_back(static_cast<char>(c - 'A' + 'a'));
    } else {
      out.push_back(c);
    }
  }
  return out;
}

static std::string CanonicalizeBcp47Display(const std::string &raw) {
  // Format "ll-RR" (e.g. "ja-jp" -> "ja-JP").
  std::string norm = NormalizeBcp47Key(raw);
  auto dash = norm.find('-');
  if (dash != std::string::npos && dash + 1 < norm.size()) {
    for (size_t i = dash + 1; i < norm.size(); ++i) {
      if (norm[i] >= 'a' && norm[i] <= 'z') {
        norm[i] = static_cast<char>(norm[i] - 'a' + 'A');
      }
    }
  }
  return norm;
}

void LanguageRegistry::Add(const LanguageCapability &cap) {
  size_t idx = caps_.size();
  caps_.push_back(cap);
  bcp47_to_idx_[NormalizeBcp47Key(cap.bcp47)] = idx;
  std::string model_key = NormalizeBcp47Key(cap.model_code);
  if (model_to_bcp47_.find(model_key) == model_to_bcp47_.end()) {
    model_to_bcp47_[model_key] = cap.bcp47;
  }
}

LanguageRegistry LanguageRegistry::ForNemotron35(
    const std::vector<std::string> &onnx_locales) {
  // Official tier metadata from nvidia/nemotron-3.5-asr-streaming-0.6b README.
  static const std::unordered_set<std::string> kTranscriptionReady = {
      "en-us", "en-gb", "es-us", "es-es", "fr-fr", "fr-ca", "it-it",
      "pt-br", "pt-pt", "nl-nl", "de-de", "tr-tr", "ru-ru", "ar-ar",
      "hi-in", "ja-jp", "ko-kr", "vi-vn", "uk-ua"};
  static const std::unordered_set<std::string> kBroadCoverage = {
      "pl-pl", "sv-se", "cs-cz", "nb-no", "da-dk", "bg-bg", "fi-fi",
      "hr-hr", "sk-sk", "zh-cn", "hu-hu", "ro-ro", "et-ee"};
  static const std::unordered_set<std::string> kAdaptationReady = {
      "el-gr", "lt-lt", "lv-lv", "mt-mt", "sl-si", "he-il", "th-th", "nn-no"};

  LanguageRegistry reg;
  for (const auto &raw_loc : onnx_locales) {
    std::string norm = NormalizeBcp47Key(raw_loc);
    if (norm.empty() || norm == "auto") continue;
    std::string canonical = CanonicalizeBcp47Display(raw_loc);
    std::string tier = "unknown";
    if (kTranscriptionReady.count(norm)) {
      tier = "transcription_ready";
    } else if (kBroadCoverage.count(norm)) {
      tier = "broad_coverage";
    } else if (kAdaptationReady.count(norm)) {
      tier = "adaptation_ready";
    } else {
      // Skip untrained/legacy prompt slots in ONNX prompt_dictionary that are
      // not among the 40 officially supported Nemotron 3.5 locales.
      continue;
    }
    reg.Add({canonical, canonical, canonical, tier});
  }
  return reg;
}

LanguageRegistry LanguageRegistry::ForQwen3Asr() {
  // Exact 30 languages from QwenLM/Qwen3-ASR/qwen_asr/inference/utils.py
  // SUPPORTED_LANGUAGES, mapped to standard BCP-47 tags.
  // Note: Qwen3-ASR uses a single "Chinese" label covering Mandarin & 22
  // dialects (zh-CN and zh-TW both map to "Chinese"); "Cantonese" maps to
  // yue-HK / zh-HK; "English" maps to en-US / en-GB.
  LanguageRegistry reg;
  const std::vector<LanguageCapability> kQwenCaps = {
      {"zh-CN", "Chinese", "Chinese (Simplified / Mandarin)", "supported"},
      {"zh-TW", "Chinese", "Chinese (Traditional / Taiwan)", "supported"},
      {"en-US", "English", "English (US)", "supported"},
      {"en-GB", "English", "English (UK)", "supported"},
      {"yue-HK", "Cantonese", "Cantonese (Hong Kong)", "supported"},
      {"zh-HK", "Cantonese", "Cantonese (zh-HK alias)", "supported"},
      {"ar-SA", "Arabic", "Arabic", "supported"},
      {"de-DE", "German", "German", "supported"},
      {"fr-FR", "French", "French", "supported"},
      {"es-ES", "Spanish", "Spanish", "supported"},
      {"pt-BR", "Portuguese", "Portuguese (Brazil)", "supported"},
      {"pt-PT", "Portuguese", "Portuguese (Portugal)", "supported"},
      {"id-ID", "Indonesian", "Indonesian", "supported"},
      {"it-IT", "Italian", "Italian", "supported"},
      {"ko-KR", "Korean", "Korean", "supported"},
      {"ru-RU", "Russian", "Russian", "supported"},
      {"th-TH", "Thai", "Thai", "supported"},
      {"vi-VN", "Vietnamese", "Vietnamese", "supported"},
      {"ja-JP", "Japanese", "Japanese", "supported"},
      {"tr-TR", "Turkish", "Turkish", "supported"},
      {"hi-IN", "Hindi", "Hindi", "supported"},
      {"ms-MY", "Malay", "Malay", "supported"},
      {"nl-NL", "Dutch", "Dutch", "supported"},
      {"sv-SE", "Swedish", "Swedish", "supported"},
      {"da-DK", "Danish", "Danish", "supported"},
      {"fi-FI", "Finnish", "Finnish", "supported"},
      {"pl-PL", "Polish", "Polish", "supported"},
      {"cs-CZ", "Czech", "Czech", "supported"},
      {"fil-PH", "Filipino", "Filipino", "supported"},
      {"fa-IR", "Persian", "Persian", "supported"},
      {"el-GR", "Greek", "Greek", "supported"},
      {"ro-RO", "Romanian", "Romanian", "supported"},
      {"hu-HU", "Hungarian", "Hungarian", "supported"},
      {"mk-MK", "Macedonian", "Macedonian", "supported"},
  };
  for (const auto &c : kQwenCaps) {
    reg.Add(c);
  }
  return reg;
}

AsrStatus LanguageRegistry::Resolve(const std::string &bcp47,
                                    LanguageCapability *out_cap) const {
  std::string key = NormalizeBcp47Key(bcp47);
  if (key.empty()) {
    return AsrStatus::Error("INVALID_LANGUAGE", "Empty language tag");
  }
  auto it = bcp47_to_idx_.find(key);
  if (it == bcp47_to_idx_.end()) {
    return AsrStatus::Error(
        "UNSUPPORTED_LANGUAGE",
        "Language '" + bcp47 +
            "' is not supported by the loaded model's capability list");
  }
  if (out_cap != nullptr) {
    *out_cap = caps_[it->second];
  }
  return AsrStatus::Ok();
}

std::string LanguageRegistry::ModelCodeToBcp47(
    const std::string &model_code) const {
  std::string key = NormalizeBcp47Key(model_code);
  auto it = model_to_bcp47_.find(key);
  if (it != model_to_bcp47_.end()) {
    return it->second;
  }
  return model_code;
}

}  // namespace unified_asr

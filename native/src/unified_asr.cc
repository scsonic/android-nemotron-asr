#include "unified_asr.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <regex>
#include <sstream>
#include <unordered_set>

#if defined(__APPLE__)
#include <mach/mach.h>
#include <sys/resource.h>
#else
#include <sys/resource.h>
#endif

#include "language_registry.h"
#include "nlohmann/json.hpp"
#include "onnxruntime_cxx_api.h"
#include "sherpa-onnx/csrc/offline-recognizer.h"
#include "sherpa-onnx/csrc/online-recognizer.h"
#include "sherpa-onnx/csrc/onnx-utils.h"

namespace unified_asr {

namespace {

using Clock = std::chrono::steady_clock;

double ElapsedMs(Clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

std::string JoinCsv(const std::vector<std::string> &items) {
  std::string out;
  for (size_t i = 0; i < items.size(); ++i) {
    if (i > 0) out.push_back(',');
    out += items[i];
  }
  return out;
}

std::string JoinSlash(const std::vector<std::string> &items) {
  std::string out;
  for (size_t i = 0; i < items.size(); ++i) {
    if (i > 0) out.push_back('/');
    out += items[i];
  }
  return out;
}

// Greedy longest-match SentencePiece tokenizer over Nemotron 3.5 tokens.txt.
// Converts e.g. "NexRetail" -> "▁Ne x R et ail" so sherpa-onnx ContextGraph
// can boost arbitrary hotwords without requiring a separate bpe.vocab file.
std::unordered_set<std::string> LoadTokenSet(const std::string &tokens_path) {
  std::unordered_set<std::string> vocab;
  std::ifstream f(tokens_path);
  std::string line;
  while (std::getline(f, line)) {
    auto sp = line.find(' ');
    if (sp != std::string::npos && sp > 0) {
      vocab.insert(line.substr(0, sp));
    }
  }
  return vocab;
}

std::string TokenizeHotwordForNemotron(
    const std::string &word, const std::unordered_set<std::string> &vocab) {
  static const std::string kSp = "\xE2\x96\x81";  // U+2581 '▁'
  // Replace spaces with SentencePiece word boundary marker '▁'.
  std::string s = kSp;
  for (char c : word) {
    if (c == ' ') {
      s += kSp;
    } else {
      s.push_back(c);
    }
  }
  std::vector<std::string> pieces;
  size_t pos = 0;
  while (pos < s.size()) {
    size_t best_len = 0;
    size_t max_try = std::min<size_t>(24, s.size() - pos);
    for (size_t len = max_try; len >= 1; --len) {
      if (vocab.count(s.substr(pos, len))) {
        best_len = len;
        break;
      }
    }
    if (best_len > 0) {
      pieces.push_back(s.substr(pos, best_len));
      pos += best_len;
    } else {
      // Advance by one UTF-8 codepoint if unmatched
      unsigned char c = static_cast<unsigned char>(s[pos]);
      size_t step = (c < 0x80) ? 1 : ((c & 0xE0) == 0xC0 ? 2 : ((c & 0xF0) == 0xE0 ? 3 : 4));
      pos += std::min(step, s.size() - pos);
    }
  }
  std::string out;
  for (size_t i = 0; i < pieces.size(); ++i) {
    if (i > 0) out.push_back(' ');
    out += pieces[i];
  }
  return out;
}

// Extract trailing or embedded "<xx-XX>" language tag emitted by Nemotron 3.5
// in auto mode when keep_lang_tag=1, returning the clean text and detected tag.
std::pair<std::string, std::string> StripNemotronLangTag(
    const std::string &raw_text) {
  static const std::regex kLangTagRe(R"(\s*<([a-zA-Z]{2,3}-[a-zA-Z]{2,4})>\s*)");
  std::smatch m;
  std::string detected;
  if (std::regex_search(raw_text, m, kLangTagRe)) {
    detected = m[1].str();
  }
  std::string cleaned = std::regex_replace(raw_text, kLangTagRe, " ");
  // Trim leading/trailing spaces
  size_t b = 0;
  while (b < cleaned.size() &&
         std::isspace(static_cast<unsigned char>(cleaned[b]))) {
    ++b;
  }
  size_t e = cleaned.size();
  while (e > b && std::isspace(static_cast<unsigned char>(cleaned[e - 1]))) {
    --e;
  }
  return {cleaned.substr(b, e - b), detected};
}

// Read Nemotron 3.5 supported locales dynamically from encoder.onnx ONNX
// metadata ("prompt_dictionary").
std::vector<std::string> ReadNemotronLocalesFromOnnx(
    const std::string &encoder_path) {
  std::vector<std::string> locales;
  try {
    Ort::Env env(ORT_LOGGING_LEVEL_ERROR, "unified_asr_meta");
    Ort::SessionOptions opts;
    opts.SetIntraOpNumThreads(1);
    Ort::Session sess(env, encoder_path.c_str(), opts);
    Ort::AllocatorWithDefaultOptions alloc;
    Ort::ModelMetadata meta = sess.GetModelMetadata();
    auto val = sherpa_onnx::LookupCustomModelMetaData(meta, "prompt_dictionary",
                                                      alloc);
    if (!val.empty()) {
      auto j = nlohmann::json::parse(val, nullptr, false);
      if (j.is_object()) {
        for (auto &item : j.items()) {
          if (item.key() != "auto") {
            locales.push_back(item.key());
          }
        }
      }
    }
  } catch (...) {
  }
  std::sort(locales.begin(), locales.end());
  return locales;
}

std::string ResolveFile(const std::string &dir,
                        const std::vector<std::string> &candidates) {
  namespace fs = std::filesystem;
  for (const auto &c : candidates) {
    fs::path p = fs::path(dir) / c;
    if (fs::exists(p)) {
      return p.string();
    }
  }
  return "";
}

// ============================================================================
// Nemotron 3.5 ASR Streaming Backend (Cache-Aware FastConformer-RNNT)
// ============================================================================
class Nemotron35Engine;

class Nemotron35Session : public UnifiedAsrSession {
 public:
  Nemotron35Session(const Nemotron35Engine *engine,
                    sherpa_onnx::OnlineRecognizer *recognizer,
                    const LanguageRegistry *registry,
                    const std::unordered_set<std::string> *vocab,
                    AllowlistStrategy strategy, float default_hw_score)
      : engine_(engine),
        recognizer_(recognizer),
        registry_(registry),
        vocab_(vocab),
        strategy_(strategy),
        hotwords_score_(default_hw_score) {
    InitActiveStreams();
  }

  AsrStatus SetAllowedLanguages(
      const std::vector<std::string> &bcp47_list) override {
    std::lock_guard<std::mutex> lock(mu_);
    if (bcp47_list.empty()) {
      return AsrStatus::Error(
          "EMPTY_ALLOWLIST",
          "Allowed language list cannot be empty. Pass {\"*\"} or call "
          "ClearAllowedLanguages() for Auto mode.");
    }
    if (bcp47_list.size() == 1 &&
        (bcp47_list[0] == "*" || NormalizeBcp47Key(bcp47_list[0]) == "auto")) {
      staged_allowlist_bcp47_.clear();
      staged_allowlist_model_.clear();
      config_dirty_ = true;
      if (!utterance_started_) ApplyStagedConfigLocked();
      return AsrStatus::Ok();
    }

    std::vector<std::string> resolved_bcp47;
    std::vector<std::string> resolved_model;
    std::unordered_set<std::string> seen;
    for (const auto &tag : bcp47_list) {
      if (tag == "*") {
        return AsrStatus::Error(
            "INVALID_ALLOWLIST",
            "Wildcard '*' cannot be mixed with explicit languages.");
      }
      LanguageCapability cap;
      AsrStatus st = registry_->Resolve(tag, &cap);
      if (!st.ok) return st;
      if (seen.insert(cap.bcp47).second) {
        resolved_bcp47.push_back(cap.bcp47);
        resolved_model.push_back(cap.model_code);
      }
    }
    staged_allowlist_bcp47_ = std::move(resolved_bcp47);
    staged_allowlist_model_ = std::move(resolved_model);
    config_dirty_ = true;
    if (!utterance_started_) {
      ApplyStagedConfigLocked();
    }
    return AsrStatus::Ok();
  }

  AsrStatus ClearAllowedLanguages() override {
    std::lock_guard<std::mutex> lock(mu_);
    staged_allowlist_bcp47_.clear();
    staged_allowlist_model_.clear();
    config_dirty_ = true;
    if (!utterance_started_) ApplyStagedConfigLocked();
    return AsrStatus::Ok();
  }

  std::vector<std::string> GetAllowedLanguages() const override {
    std::lock_guard<std::mutex> lock(mu_);
    return staged_allowlist_bcp47_;
  }

  AsrStatus SetHotwords(const std::vector<std::string> &hotwords,
                        float boost_score) override {
    std::lock_guard<std::mutex> lock(mu_);
    staged_hotwords_.clear();
    for (const auto &hw : hotwords) {
      if (!hw.empty()) staged_hotwords_.push_back(hw);
    }
    hotwords_score_ = boost_score;
    config_dirty_ = true;
    if (!utterance_started_) ApplyStagedConfigLocked();
    return AsrStatus::Ok();
  }

  AsrStatus AddHotword(const std::string &hotword) override {
    std::lock_guard<std::mutex> lock(mu_);
    if (hotword.empty()) {
      return AsrStatus::Error("INVALID_HOTWORD", "Hotword cannot be empty.");
    }
    if (std::find(staged_hotwords_.begin(), staged_hotwords_.end(), hotword) ==
        staged_hotwords_.end()) {
      staged_hotwords_.push_back(hotword);
      config_dirty_ = true;
      if (!utterance_started_) ApplyStagedConfigLocked();
    }
    return AsrStatus::Ok();
  }

  AsrStatus RemoveHotword(const std::string &hotword) override {
    std::lock_guard<std::mutex> lock(mu_);
    auto it =
        std::remove(staged_hotwords_.begin(), staged_hotwords_.end(), hotword);
    if (it != staged_hotwords_.end()) {
      staged_hotwords_.erase(it, staged_hotwords_.end());
      config_dirty_ = true;
      if (!utterance_started_) ApplyStagedConfigLocked();
    }
    return AsrStatus::Ok();
  }

  AsrStatus ClearHotwords() override {
    std::lock_guard<std::mutex> lock(mu_);
    staged_hotwords_.clear();
    config_dirty_ = true;
    if (!utterance_started_) ApplyStagedConfigLocked();
    return AsrStatus::Ok();
  }

  std::vector<std::string> GetHotwords() const override {
    std::lock_guard<std::mutex> lock(mu_);
    return staged_hotwords_;
  }

  void AcceptWaveform(int32_t sample_rate, const float *samples,
                      int32_t n) override {
    std::lock_guard<std::mutex> lock(mu_);
    if (n <= 0 || samples == nullptr) return;
    if (!utterance_started_) {
      if (config_dirty_) ApplyStagedConfigLocked();
      utterance_started_ = true;
      utterance_start_tp_ = Clock::now();
      has_first_partial_ = false;
      first_partial_ms_ = 0.0;
      total_samples_ = 0;
      last_sample_rate_ = sample_rate;
      // Prepend 200ms leading silence to prevent FastConformer initial-chunk
      // clipping on zero-padded TTS / mic-trigger audio.
      std::vector<float> lead(static_cast<size_t>(sample_rate * 0.2f), 0.0f);
      for (auto &s : streams_) {
        s->AcceptWaveform(sample_rate, lead.data(),
                          static_cast<int32_t>(lead.size()));
      }
    }
    total_samples_ += n;
    for (auto &s : streams_) {
      s->AcceptWaveform(sample_rate, samples, n);
    }
    DecodeReadyLocked();
  }

  AsrResult GetPartialResult() override {
    std::lock_guard<std::mutex> lock(mu_);
    DecodeReadyLocked();
    return BuildResultLocked(/*is_final=*/false);
  }

  AsrResult FinishUtterance() override {
    std::lock_guard<std::mutex> lock(mu_);
    // Append 0.4s tail padding so FastConformer flushes final frames cleanly.
    std::vector<float> tail(static_cast<size_t>(last_sample_rate_ * 0.4f),
                            0.0f);
    for (auto &s : streams_) {
      s->AcceptWaveform(last_sample_rate_, tail.data(),
                        static_cast<int32_t>(tail.size()));
      s->InputFinished();
    }
    DecodeReadyLocked();
    AsrResult res = BuildResultLocked(/*is_final=*/true);
    // Reset cleanly at utterance boundary and apply any staged updates!
    utterance_started_ = false;
    ApplyStagedConfigLocked();
    return res;
  }

  void ResetUtterance() override {
    std::lock_guard<std::mutex> lock(mu_);
    utterance_started_ = false;
    ApplyStagedConfigLocked();
  }

 private:
  void InitActiveStreams() {
    streams_.clear();
    stream_locales_.clear();
    std::vector<std::string> tokenized_hws;
    for (const auto &hw : active_hotwords_) {
      std::string tok = TokenizeHotwordForNemotron(hw, *vocab_);
      if (!tok.empty()) {
        // Also add lowercase variant for case-insensitive BPE matching
        std::string lower = hw;
        std::transform(lower.begin(), lower.end(), lower.begin(),
                       [](unsigned char c) { return std::tolower(c); });
        tokenized_hws.push_back(tok);
        if (lower != hw) {
          std::string tok_l = TokenizeHotwordForNemotron(lower, *vocab_);
          if (!tok_l.empty() && tok_l != tok) {
            tokenized_hws.push_back(tok_l);
          }
        }
      }
    }
    std::string hw_str = JoinSlash(tokenized_hws);
    std::string allow_csv = JoinCsv(active_allowlist_model_);

    auto make_stream = [&]() {
      if (!hw_str.empty()) {
        return recognizer_->CreateStream(hw_str);
      }
      return recognizer_->CreateStream();
    };

    if (strategy_ == AllowlistStrategy::kMultiPromptScoring &&
        active_allowlist_model_.size() >= 2) {
      // Multi-prompt batched streaming: one stream per allowed locale,
      // decoded together in a single batched RunEncoder call!
      for (const auto &loc : active_allowlist_model_) {
        auto s = make_stream();
        s->SetOption("language", loc);
        // Apply script mask for the FULL allowlist so code-switching is kept!
        s->SetOption("allowed_languages", allow_csv);
        s->SetOption("keep_lang_tag", "1");
        streams_.push_back(std::move(s));
        stream_locales_.push_back(loc);
      }
    } else {
      // Single-pass streaming (Auto, Single-Lang native prompt, or Multi-Lang
      // Auto + decode-time logit masking).
      auto s = make_stream();
      if (!allow_csv.empty()) {
        s->SetOption("allowed_languages", allow_csv);
      }
      s->SetOption("keep_lang_tag", "1");
      streams_.push_back(std::move(s));
      stream_locales_.push_back(active_allowlist_model_.size() == 1
                                    ? active_allowlist_model_[0]
                                    : "auto");
    }
  }

  void ApplyStagedConfigLocked() {
    active_allowlist_bcp47_ = staged_allowlist_bcp47_;
    active_allowlist_model_ = staged_allowlist_model_;
    active_hotwords_ = staged_hotwords_;
    config_dirty_ = false;
    InitActiveStreams();
  }

  void DecodeReadyLocked() {
    while (true) {
      std::vector<sherpa_onnx::OnlineStream *> ready;
      ready.reserve(streams_.size());
      for (auto &s : streams_) {
        if (recognizer_->IsReady(s.get())) {
          ready.push_back(s.get());
        }
      }
      if (ready.empty()) break;
      recognizer_->DecodeStreams(ready.data(),
                                 static_cast<int32_t>(ready.size()));
      if (!has_first_partial_) {
        for (auto &s : streams_) {
          auto r = recognizer_->GetResult(s.get());
          auto [clean, _] = StripNemotronLangTag(r.text);
          if (!clean.empty()) {
            has_first_partial_ = true;
            first_partial_ms_ = ElapsedMs(utterance_start_tp_);
            break;
          }
        }
      }
    }
  }

  AsrResult BuildResultLocked(bool is_final) const {
    AsrResult out;
    out.is_final = is_final;
    out.audio_duration_sec =
        last_sample_rate_ > 0
            ? static_cast<double>(total_samples_) / last_sample_rate_
            : 0.0;
    double elapsed_ms = utterance_started_ ? ElapsedMs(utterance_start_tp_) : 0;
    out.first_partial_ms = has_first_partial_ ? first_partial_ms_ : elapsed_ms;
    out.final_latency_ms = elapsed_ms;
    out.rtf = out.audio_duration_sec > 0.0
                  ? (elapsed_ms / 1000.0) / out.audio_duration_sec
                  : 0.0;

    if (streams_.empty()) return out;

    size_t best_idx = 0;
    if (streams_.size() > 1) {
      // Score each multi-prompt stream by mean token log-probability.
      double best_score = -1e18;
      for (size_t i = 0; i < streams_.size(); ++i) {
        const auto &dr = streams_[i]->GetResult();
        double score = -1e9;
        if (!dr.ys_probs.empty()) {
          double sum = 0.0;
          for (float p : dr.ys_probs) sum += p;
          score = sum / static_cast<double>(dr.ys_probs.size());
        }
        if (score > best_score) {
          best_score = score;
          best_idx = i;
        }
      }
    }

    auto r = recognizer_->GetResult(streams_[best_idx].get());
    auto [clean_text, detected_tag] = StripNemotronLangTag(r.text);
    out.text = clean_text;
    if (!detected_tag.empty()) {
      out.detected_language_raw = detected_tag;
      out.detected_language_bcp47 = registry_->ModelCodeToBcp47(detected_tag);
    } else if (stream_locales_[best_idx] != "auto") {
      out.detected_language_raw = stream_locales_[best_idx];
      out.detected_language_bcp47 =
          registry_->ModelCodeToBcp47(stream_locales_[best_idx]);
    }
    return out;
  }

  const Nemotron35Engine *engine_;
  sherpa_onnx::OnlineRecognizer *recognizer_;
  const LanguageRegistry *registry_;
  const std::unordered_set<std::string> *vocab_;
  AllowlistStrategy strategy_;
  float hotwords_score_ = 1.5f;

  mutable std::mutex mu_;
  std::vector<std::string> staged_allowlist_bcp47_;
  std::vector<std::string> staged_allowlist_model_;
  std::vector<std::string> active_allowlist_bcp47_;
  std::vector<std::string> active_allowlist_model_;
  std::vector<std::string> staged_hotwords_;
  std::vector<std::string> active_hotwords_;
  bool config_dirty_ = false;

  std::vector<std::unique_ptr<sherpa_onnx::OnlineStream>> streams_;
  std::vector<std::string> stream_locales_;
  bool utterance_started_ = false;
  Clock::time_point utterance_start_tp_;
  bool has_first_partial_ = false;
  double first_partial_ms_ = 0.0;
  int64_t total_samples_ = 0;
  int32_t last_sample_rate_ = 16000;
};

class Nemotron35Engine : public UnifiedAsrEngine {
 public:
  static std::unique_ptr<Nemotron35Engine> Create(const UnifiedAsrConfig &cfg,
                                                  AsrStatus *status) {
    auto t0 = Clock::now();
    std::string enc =
        ResolveFile(cfg.model_dir, {"encoder.int8.onnx", "encoder.onnx"});
    std::string dec =
        ResolveFile(cfg.model_dir, {"decoder.int8.onnx", "decoder.onnx"});
    std::string join =
        ResolveFile(cfg.model_dir, {"joiner.int8.onnx", "joiner.onnx"});
    std::string tok = ResolveFile(cfg.model_dir, {"tokens.txt"});
    if (enc.empty() || dec.empty() || join.empty() || tok.empty()) {
      if (status) {
        *status = AsrStatus::Error(
            "MODEL_FILES_MISSING",
            "Missing Nemotron 3.5 ONNX files (encoder/decoder/joiner/tokens) "
            "in " +
                cfg.model_dir);
      }
      return nullptr;
    }

    auto onnx_locales = ReadNemotronLocalesFromOnnx(enc);
    if (onnx_locales.empty()) {
      if (status) {
        *status = AsrStatus::Error(
            "METADATA_MISSING",
            "Failed to read prompt_dictionary metadata from " + enc);
      }
      return nullptr;
    }

    sherpa_onnx::OnlineRecognizerConfig rcfg;
    rcfg.model_config.transducer.encoder = enc;
    rcfg.model_config.transducer.decoder = dec;
    rcfg.model_config.transducer.joiner = join;
    rcfg.model_config.tokens = tok;
    rcfg.model_config.num_threads = cfg.num_threads;
    rcfg.model_config.provider_config.provider = cfg.provider;
    rcfg.model_config.model_type = "nemo_transducer";
    // Leave modeling_unit empty because we pre-tokenize hotwords into exact
    // tokens.txt BPE pieces in TokenizeHotwordForNemotron().
    rcfg.decoding_method = cfg.decoding_method;
    rcfg.max_active_paths = cfg.max_active_paths;
    rcfg.hotwords_score = cfg.hotwords_score;

    auto engine = std::unique_ptr<Nemotron35Engine>(new Nemotron35Engine());
    engine->cfg_ = cfg;
    engine->registry_ = LanguageRegistry::ForNemotron35(onnx_locales);
    engine->vocab_ = LoadTokenSet(tok);
    engine->recognizer_ = std::make_unique<sherpa_onnx::OnlineRecognizer>(rcfg);
    engine->load_time_ms_ = ElapsedMs(t0);
    if (status) *status = AsrStatus::Ok();
    return engine;
  }

  ModelType GetModelType() const override {
    return ModelType::kNemotron35Streaming;
  }
  std::string GetModelName() const override {
    return "nvidia/nemotron-3.5-asr-streaming-0.6b";
  }
  bool SupportsNativeStreaming() const override { return true; }
  std::string GetHotwordMechanism() const override {
    return cfg_.decoding_method == "modified_beam_search"
               ? "decoder_context_graph_fst"
               : "none (greedy_search)";
  }
  double GetModelLoadTimeMs() const override { return load_time_ms_; }
  std::vector<LanguageCapability> GetSupportedLanguages() const override {
    return registry_.All();
  }
  AsrStatus ResolveLanguage(const std::string &bcp47,
                            LanguageCapability *out_cap) const override {
    return registry_.Resolve(bcp47, out_cap);
  }
  std::unique_ptr<UnifiedAsrSession> CreateSession() override {
    return std::make_unique<Nemotron35Session>(
        this, recognizer_.get(), &registry_, &vocab_, cfg_.allowlist_strategy,
        cfg_.hotwords_score);
  }

 private:
  UnifiedAsrConfig cfg_;
  LanguageRegistry registry_;
  std::unordered_set<std::string> vocab_;
  std::unique_ptr<sherpa_onnx::OnlineRecognizer> recognizer_;
  double load_time_ms_ = 0.0;
};

// ============================================================================
// Qwen3-ASR 0.6B Backend (Offline LLM-Decoder with Constrained Header Trie)
// ============================================================================
class Qwen3AsrSession : public UnifiedAsrSession {
 public:
  Qwen3AsrSession(sherpa_onnx::OfflineRecognizer *recognizer,
                  const LanguageRegistry *registry)
      : recognizer_(recognizer), registry_(registry) {}

  AsrStatus SetAllowedLanguages(
      const std::vector<std::string> &bcp47_list) override {
    std::lock_guard<std::mutex> lock(mu_);
    if (bcp47_list.empty()) {
      return AsrStatus::Error(
          "EMPTY_ALLOWLIST",
          "Allowed language list cannot be empty. Pass {\"*\"} or call "
          "ClearAllowedLanguages() for Auto mode.");
    }
    if (bcp47_list.size() == 1 &&
        (bcp47_list[0] == "*" || NormalizeBcp47Key(bcp47_list[0]) == "auto")) {
      staged_allowlist_bcp47_.clear();
      staged_allowlist_model_.clear();
      if (pcm_buffer_.empty()) ApplyStagedLocked();
      return AsrStatus::Ok();
    }

    std::vector<std::string> resolved_bcp47;
    std::vector<std::string> resolved_model;
    std::unordered_set<std::string> seen_model;
    for (const auto &tag : bcp47_list) {
      if (tag == "*") {
        return AsrStatus::Error(
            "INVALID_ALLOWLIST",
            "Wildcard '*' cannot be mixed with explicit languages.");
      }
      LanguageCapability cap;
      AsrStatus st = registry_->Resolve(tag, &cap);
      if (!st.ok) return st;
      resolved_bcp47.push_back(cap.bcp47);
      if (seen_model.insert(cap.model_code).second) {
        resolved_model.push_back(cap.model_code);
      }
    }
    staged_allowlist_bcp47_ = std::move(resolved_bcp47);
    staged_allowlist_model_ = std::move(resolved_model);
    if (pcm_buffer_.empty()) ApplyStagedLocked();
    return AsrStatus::Ok();
  }

  AsrStatus ClearAllowedLanguages() override {
    std::lock_guard<std::mutex> lock(mu_);
    staged_allowlist_bcp47_.clear();
    staged_allowlist_model_.clear();
    if (pcm_buffer_.empty()) ApplyStagedLocked();
    return AsrStatus::Ok();
  }

  std::vector<std::string> GetAllowedLanguages() const override {
    std::lock_guard<std::mutex> lock(mu_);
    return staged_allowlist_bcp47_;
  }

  AsrStatus SetHotwords(const std::vector<std::string> &hotwords,
                        float /*boost_score*/) override {
    std::lock_guard<std::mutex> lock(mu_);
    staged_hotwords_.clear();
    for (const auto &hw : hotwords) {
      if (!hw.empty()) staged_hotwords_.push_back(hw);
    }
    if (pcm_buffer_.empty()) ApplyStagedLocked();
    return AsrStatus::Ok();
  }

  AsrStatus AddHotword(const std::string &hotword) override {
    std::lock_guard<std::mutex> lock(mu_);
    if (hotword.empty()) {
      return AsrStatus::Error("INVALID_HOTWORD", "Hotword cannot be empty.");
    }
    if (std::find(staged_hotwords_.begin(), staged_hotwords_.end(), hotword) ==
        staged_hotwords_.end()) {
      staged_hotwords_.push_back(hotword);
      if (pcm_buffer_.empty()) ApplyStagedLocked();
    }
    return AsrStatus::Ok();
  }

  AsrStatus RemoveHotword(const std::string &hotword) override {
    std::lock_guard<std::mutex> lock(mu_);
    auto it =
        std::remove(staged_hotwords_.begin(), staged_hotwords_.end(), hotword);
    if (it != staged_hotwords_.end()) {
      staged_hotwords_.erase(it, staged_hotwords_.end());
      if (pcm_buffer_.empty()) ApplyStagedLocked();
    }
    return AsrStatus::Ok();
  }

  AsrStatus ClearHotwords() override {
    std::lock_guard<std::mutex> lock(mu_);
    staged_hotwords_.clear();
    if (pcm_buffer_.empty()) ApplyStagedLocked();
    return AsrStatus::Ok();
  }

  std::vector<std::string> GetHotwords() const override {
    std::lock_guard<std::mutex> lock(mu_);
    return staged_hotwords_;
  }

  void AcceptWaveform(int32_t sample_rate, const float *samples,
                      int32_t n) override {
    std::lock_guard<std::mutex> lock(mu_);
    if (n <= 0 || samples == nullptr) return;
    if (pcm_buffer_.empty()) {
      ApplyStagedLocked();
      sample_rate_ = sample_rate;
    }
    pcm_buffer_.insert(pcm_buffer_.end(), samples, samples + n);
  }

  AsrResult GetPartialResult() override {
    // Qwen3-ASR ONNX in sherpa-onnx is offline (utterance-level).
    // Callers needing live partials should use VAD chunking or Nemotron 3.5.
    AsrResult r;
    r.is_final = false;
    return r;
  }

  AsrResult FinishUtterance() override {
    std::lock_guard<std::mutex> lock(mu_);
    AsrResult out;
    out.is_final = true;
    out.audio_duration_sec =
        sample_rate_ > 0
            ? static_cast<double>(pcm_buffer_.size()) / sample_rate_
            : 0.0;
    if (pcm_buffer_.empty()) {
      ApplyStagedLocked();
      return out;
    }

    auto t0 = Clock::now();
    auto stream = recognizer_->CreateStream();
    if (!active_allowlist_model_.empty()) {
      stream->SetOption("allowed_languages", JoinCsv(active_allowlist_model_));
    }
    if (!active_hotwords_.empty()) {
      stream->SetOption("hotwords", JoinCsv(active_hotwords_));
    }
    stream->AcceptWaveform(sample_rate_, pcm_buffer_.data(),
                           static_cast<int32_t>(pcm_buffer_.size()));
    recognizer_->DecodeStream(stream.get());
    const auto &r = stream->GetResult();
    double elapsed_ms = ElapsedMs(t0);

    out.text = r.text;
    out.detected_language_raw = r.lang;
    out.detected_language_bcp47 =
        r.lang.empty() ? "" : registry_->ModelCodeToBcp47(r.lang);
    out.first_partial_ms = elapsed_ms;
    out.final_latency_ms = elapsed_ms;
    out.rtf = out.audio_duration_sec > 0.0
                  ? (elapsed_ms / 1000.0) / out.audio_duration_sec
                  : 0.0;

    pcm_buffer_.clear();
    ApplyStagedLocked();
    return out;
  }

  void ResetUtterance() override {
    std::lock_guard<std::mutex> lock(mu_);
    pcm_buffer_.clear();
    ApplyStagedLocked();
  }

 private:
  void ApplyStagedLocked() {
    active_allowlist_bcp47_ = staged_allowlist_bcp47_;
    active_allowlist_model_ = staged_allowlist_model_;
    active_hotwords_ = staged_hotwords_;
  }

  sherpa_onnx::OfflineRecognizer *recognizer_;
  const LanguageRegistry *registry_;
  mutable std::mutex mu_;

  std::vector<std::string> staged_allowlist_bcp47_;
  std::vector<std::string> staged_allowlist_model_;
  std::vector<std::string> active_allowlist_bcp47_;
  std::vector<std::string> active_allowlist_model_;
  std::vector<std::string> staged_hotwords_;
  std::vector<std::string> active_hotwords_;

  std::vector<float> pcm_buffer_;
  int32_t sample_rate_ = 16000;
};

class Qwen3AsrEngine : public UnifiedAsrEngine {
 public:
  static std::unique_ptr<Qwen3AsrEngine> Create(const UnifiedAsrConfig &cfg,
                                                AsrStatus *status) {
    auto t0 = Clock::now();
    std::string conv = ResolveFile(cfg.model_dir, {"conv_frontend.onnx"});
    std::string enc =
        ResolveFile(cfg.model_dir, {"encoder.int8.onnx", "encoder.onnx"});
    std::string dec =
        ResolveFile(cfg.model_dir, {"decoder.int8.onnx", "decoder.onnx"});
    std::string tok = ResolveFile(cfg.model_dir, {"tokenizer"});
    if (conv.empty() || enc.empty() || dec.empty() || tok.empty()) {
      if (status) {
        *status = AsrStatus::Error(
            "MODEL_FILES_MISSING",
            "Missing Qwen3-ASR ONNX files "
            "(conv_frontend/encoder/decoder/tokenizer) in " +
                cfg.model_dir);
      }
      return nullptr;
    }

    sherpa_onnx::OfflineRecognizerConfig rcfg;
    rcfg.model_config.qwen3_asr.conv_frontend = conv;
    rcfg.model_config.qwen3_asr.encoder = enc;
    rcfg.model_config.qwen3_asr.decoder = dec;
    rcfg.model_config.qwen3_asr.tokenizer = tok;
    rcfg.model_config.qwen3_asr.max_total_len = cfg.qwen3_max_total_len;
    rcfg.model_config.qwen3_asr.max_new_tokens = cfg.qwen3_max_new_tokens;
    rcfg.model_config.num_threads = cfg.num_threads;
    rcfg.model_config.provider = cfg.provider;

    auto engine = std::unique_ptr<Qwen3AsrEngine>(new Qwen3AsrEngine());
    engine->registry_ = LanguageRegistry::ForQwen3Asr();
    engine->recognizer_ =
        std::make_unique<sherpa_onnx::OfflineRecognizer>(rcfg);
    engine->load_time_ms_ = ElapsedMs(t0);
    if (status) *status = AsrStatus::Ok();
    return engine;
  }

  ModelType GetModelType() const override { return ModelType::kQwen3Asr06B; }
  std::string GetModelName() const override { return "Qwen/Qwen3-ASR-0.6B"; }
  bool SupportsNativeStreaming() const override { return false; }
  std::string GetHotwordMechanism() const override {
    return "system_prompt_context_biasing";
  }
  double GetModelLoadTimeMs() const override { return load_time_ms_; }
  std::vector<LanguageCapability> GetSupportedLanguages() const override {
    return registry_.All();
  }
  AsrStatus ResolveLanguage(const std::string &bcp47,
                            LanguageCapability *out_cap) const override {
    return registry_.Resolve(bcp47, out_cap);
  }
  std::unique_ptr<UnifiedAsrSession> CreateSession() override {
    return std::make_unique<Qwen3AsrSession>(recognizer_.get(), &registry_);
  }

 private:
  LanguageRegistry registry_;
  std::unique_ptr<sherpa_onnx::OfflineRecognizer> recognizer_;
  double load_time_ms_ = 0.0;
};

}  // namespace

std::unique_ptr<UnifiedAsrEngine> UnifiedAsrEngine::Create(
    const UnifiedAsrConfig &cfg, AsrStatus *status) {
  if (cfg.model_type == ModelType::kNemotron35Streaming) {
    return Nemotron35Engine::Create(cfg, status);
  }
  return Qwen3AsrEngine::Create(cfg, status);
}

double GetProcessPeakRssMB() {
  struct rusage usage;
  if (getrusage(RUSAGE_SELF, &usage) != 0) return 0.0;
#if defined(__APPLE__)
  // On macOS ru_maxrss is in bytes.
  return static_cast<double>(usage.ru_maxrss) / (1024.0 * 1024.0);
#else
  // On Linux / Android ru_maxrss is in kilobytes.
  return static_cast<double>(usage.ru_maxrss) / 1024.0;
#endif
}

}  // namespace unified_asr

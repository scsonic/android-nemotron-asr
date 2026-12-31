#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include "nlohmann/json.hpp"
#include "unified_asr.h"

namespace {

// Minimal 16-bit PCM WAV reader (mono, 16kHz).
bool ReadWav16BitPcm(const std::string &path, int32_t *sample_rate,
                     std::vector<float> *samples) {
  std::ifstream f(path, std::ios::binary);
  if (!f) return false;

  char riff[12];
  f.read(riff, 12);
  if (!f || std::string(riff, 4) != "RIFF" ||
      std::string(riff + 8, 4) != "WAVE") {
    return false;
  }

  uint16_t num_channels = 1;
  uint16_t bits_per_sample = 16;
  *sample_rate = 16000;

  while (f) {
    char hdr[8];
    f.read(hdr, 8);
    if (!f) break;
    std::string chunk_id(hdr, 4);
    uint32_t chunk_size =
        static_cast<uint8_t>(hdr[4]) |
        (static_cast<uint8_t>(hdr[5]) << 8) |
        (static_cast<uint8_t>(hdr[6]) << 16) |
        (static_cast<uint8_t>(hdr[7]) << 24);

    if (chunk_id == "fmt ") {
      std::vector<uint8_t> fmt(chunk_size);
      f.read(reinterpret_cast<char *>(fmt.data()), chunk_size);
      if (chunk_size >= 16) {
        num_channels = fmt[2] | (fmt[3] << 8);
        *sample_rate = fmt[4] | (fmt[5] << 8) | (fmt[6] << 16) | (fmt[7] << 24);
        bits_per_sample = fmt[14] | (fmt[15] << 8);
      }
    } else if (chunk_id == "data") {
      if (bits_per_sample != 16) return false;
      size_t total_samples = chunk_size / 2;
      std::vector<int16_t> raw(total_samples);
      f.read(reinterpret_cast<char *>(raw.data()), chunk_size);
      size_t frames = total_samples / num_channels;
      samples->resize(frames);
      for (size_t i = 0; i < frames; ++i) {
        (*samples)[i] =
            static_cast<float>(raw[i * num_channels]) / 32768.0f;
      }
      return true;
    } else {
      f.seekg(chunk_size, std::ios::cur);
    }
  }
  return false;
}

std::vector<std::string> SplitCsv(const std::string &s) {
  std::vector<std::string> out;
  if (s.empty()) return out;
  size_t pos = 0;
  while (pos <= s.size()) {
    size_t next = s.find(',', pos);
    std::string item =
        next == std::string::npos ? s.substr(pos) : s.substr(pos, next - pos);
    if (!item.empty()) out.push_back(item);
    if (next == std::string::npos) break;
    pos = next + 1;
  }
  return out;
}

unified_asr::AsrResult RunUtterance(unified_asr::UnifiedAsrSession *sess,
                                    const std::string &wav_path,
                                    int32_t chunk_ms) {
  int32_t sr = 16000;
  std::vector<float> samples;
  if (!ReadWav16BitPcm(wav_path, &sr, &samples)) {
    unified_asr::AsrResult err;
    err.text = "[ERROR: failed to read wav]";
    return err;
  }

  int32_t chunk_samples = std::max(1, (sr * chunk_ms) / 1000);
  for (size_t off = 0; off < samples.size(); off += chunk_samples) {
    int32_t n = static_cast<int32_t>(
        std::min<size_t>(chunk_samples, samples.size() - off));
    sess->AcceptWaveform(sr, samples.data() + off, n);
    (void)sess->GetPartialResult();
  }
  return sess->FinishUtterance();
}

void PrintUsage() {
  std::cerr
      << "Usage: asr_benchmark_cli --model-type <nemotron|qwen3> "
         "--model-dir <dir> [options]\n"
      << "  --threads <N>              CPU threads (default 4)\n"
      << "  --provider <cpu|qnn>       Execution provider (default cpu)\n"
      << "  --decoding <method>        modified_beam_search | greedy_search\n"
      << "  --strategy <mode>          single_pass | multi_prompt\n"
      << "  --list-languages           Print supported languages JSON and exit\n"
      << "  --wav <path>               Transcribe a single WAV file\n"
      << "  --allowlist <csv>          e.g. ja-JP,en-US or *\n"
      << "  --hotwords <csv>           e.g. NexRetail,Qwen\n"
      << "  --hotwords-score <float>   default 1.5\n"
      << "  --chunk-ms <int>           streaming feed chunk size (default 160)\n"
      << "  --batch-json <path>        Run a JSON array of test jobs and emit JSON\n";
}

}  // namespace

int main(int argc, char **argv) {
  unified_asr::UnifiedAsrConfig cfg;
  bool list_languages = false;
  std::string wav_path;
  std::string allowlist_csv;
  std::string hotwords_csv;
  std::string batch_json_path;
  int32_t chunk_ms = 160;

  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) return "";
      return argv[++i];
    };
    if (a == "--model-type") {
      std::string v = next();
      cfg.model_type = (v == "qwen3")
                           ? unified_asr::ModelType::kQwen3Asr06B
                           : unified_asr::ModelType::kNemotron35Streaming;
    } else if (a == "--model-dir") {
      cfg.model_dir = next();
    } else if (a == "--threads") {
      cfg.num_threads = std::stoi(next());
    } else if (a == "--provider") {
      cfg.provider = next();
    } else if (a == "--decoding") {
      cfg.decoding_method = next();
    } else if (a == "--strategy") {
      std::string v = next();
      cfg.allowlist_strategy =
          (v == "multi_prompt")
              ? unified_asr::AllowlistStrategy::kMultiPromptScoring
              : unified_asr::AllowlistStrategy::kAutoSinglePass;
    } else if (a == "--hotwords-score") {
      cfg.hotwords_score = std::stof(next());
    } else if (a == "--chunk-ms") {
      chunk_ms = std::stoi(next());
    } else if (a == "--list-languages") {
      list_languages = true;
    } else if (a == "--wav") {
      wav_path = next();
    } else if (a == "--allowlist") {
      allowlist_csv = next();
    } else if (a == "--hotwords") {
      hotwords_csv = next();
    } else if (a == "--batch-json") {
      batch_json_path = next();
    } else if (a == "-h" || a == "--help") {
      PrintUsage();
      return 0;
    }
  }

  if (cfg.model_dir.empty()) {
    PrintUsage();
    return 1;
  }

  unified_asr::AsrStatus st;
  auto engine = unified_asr::UnifiedAsrEngine::Create(cfg, &st);
  if (!engine) {
    std::cerr << "Engine init failed [" << st.error_code << "]: " << st.message
              << "\n";
    return 2;
  }

  if (list_languages) {
    nlohmann::json out = {
        {"modelName", engine->GetModelName()},
        {"supportsNativeStreaming", engine->SupportsNativeStreaming()},
        {"hotwordMechanism", engine->GetHotwordMechanism()},
        {"modelLoadTimeMs", engine->GetModelLoadTimeMs()},
        {"peakRssMB", unified_asr::GetProcessPeakRssMB()},
        {"supportedLanguages", nlohmann::json::array()},
    };
    for (const auto &c : engine->GetSupportedLanguages()) {
      out["supportedLanguages"].push_back({
          {"bcp47", c.bcp47},
          {"modelCode", c.model_code},
          {"displayName", c.display_name},
          {"tier", c.tier},
      });
    }
    std::cout << out.dump(2) << "\n";
    return 0;
  }

  auto session = engine->CreateSession();

  if (!batch_json_path.empty()) {
    std::ifstream jf(batch_json_path);
    if (!jf) {
      std::cerr << "Cannot open batch JSON: " << batch_json_path << "\n";
      return 3;
    }
    nlohmann::json jobs;
    jf >> jobs;

    nlohmann::json report = {
        {"modelName", engine->GetModelName()},
        {"supportsNativeStreaming", engine->SupportsNativeStreaming()},
        {"hotwordMechanism", engine->GetHotwordMechanism()},
        {"decodingMethod", cfg.decoding_method},
        {"allowlistStrategy",
         cfg.allowlist_strategy ==
                 unified_asr::AllowlistStrategy::kMultiPromptScoring
             ? "multi_prompt"
             : "single_pass"},
        {"numThreads", cfg.num_threads},
        {"modelLoadTimeMs", engine->GetModelLoadTimeMs()},
        {"results", nlohmann::json::array()},
    };

    for (const auto &job : jobs) {
      std::string job_id = job.value("job_id", "");
      std::string wav = job.value("wav", "");
      bool reuse_session = job.value("reuse_session", true);
      if (!reuse_session) {
        session = engine->CreateSession();
      }

      unified_asr::AsrStatus allow_st = unified_asr::AsrStatus::Ok();
      if (job.contains("allowed_languages")) {
        auto al = job["allowed_languages"].get<std::vector<std::string>>();
        allow_st = session->SetAllowedLanguages(al);
      } else {
        allow_st = session->ClearAllowedLanguages();
      }

      unified_asr::AsrStatus hw_st = unified_asr::AsrStatus::Ok();
      if (job.contains("hotwords")) {
        auto hws = job["hotwords"].get<std::vector<std::string>>();
        float score = job.value("hotwords_score", cfg.hotwords_score);
        hw_st = session->SetHotwords(hws, score);
      } else {
        hw_st = session->ClearHotwords();
      }

      nlohmann::json entry = {
          {"job_id", job_id},
          {"wav", wav},
          {"allowlistStatus",
           {{"ok", allow_st.ok},
            {"errorCode", allow_st.error_code},
            {"message", allow_st.message}}},
          {"hotwordStatus",
           {{"ok", hw_st.ok},
            {"errorCode", hw_st.error_code},
            {"message", hw_st.message}}},
      };

      if (allow_st.ok && hw_st.ok && !wav.empty()) {
        auto res = RunUtterance(session.get(), wav, chunk_ms);
        entry["text"] = res.text;
        entry["detectedLanguageBcp47"] = res.detected_language_bcp47;
        entry["detectedLanguageRaw"] = res.detected_language_raw;
        entry["firstPartialMs"] = res.first_partial_ms;
        entry["finalLatencyMs"] = res.final_latency_ms;
        entry["audioDurationSec"] = res.audio_duration_sec;
        entry["rtf"] = res.rtf;
      }
      report["results"].push_back(std::move(entry));
    }

    report["peakRssMB"] = unified_asr::GetProcessPeakRssMB();
    std::cout << report.dump(2) << "\n";
    return 0;
  }

  if (!wav_path.empty()) {
    if (!allowlist_csv.empty()) {
      auto ast = session->SetAllowedLanguages(SplitCsv(allowlist_csv));
      if (!ast.ok) {
        std::cerr << "SetAllowedLanguages error [" << ast.error_code
                  << "]: " << ast.message << "\n";
        return 4;
      }
    }
    if (!hotwords_csv.empty()) {
      auto hst = session->SetHotwords(SplitCsv(hotwords_csv), cfg.hotwords_score);
      if (!hst.ok) {
        std::cerr << "SetHotwords error [" << hst.error_code
                  << "]: " << hst.message << "\n";
        return 5;
      }
    }
    auto res = RunUtterance(session.get(), wav_path, chunk_ms);
    nlohmann::json out = {
        {"modelName", engine->GetModelName()},
        {"text", res.text},
        {"detectedLanguageBcp47", res.detected_language_bcp47},
        {"detectedLanguageRaw", res.detected_language_raw},
        {"firstPartialMs", res.first_partial_ms},
        {"finalLatencyMs", res.final_latency_ms},
        {"audioDurationSec", res.audio_duration_sec},
        {"rtf", res.rtf},
        {"peakRssMB", unified_asr::GetProcessPeakRssMB()},
    };
    std::cout << out.dump(2) << "\n";
    return 0;
  }

  PrintUsage();
  return 0;
}

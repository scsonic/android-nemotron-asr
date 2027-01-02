#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "mnn_nemotron_asr.h"

namespace {

bool ReadWav16k(const std::string& path, std::vector<float>& out) {
  std::ifstream f(path, std::ios::binary);
  if (!f.is_open()) return false;
  std::vector<char> buf((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
  if (buf.size() < 44) return false;
  size_t off = 44;
  for (size_t i = 12; i + 8 < std::min<size_t>(buf.size(), 256); ++i) {
    if (buf[i] == 'd' && buf[i + 1] == 'a' && buf[i + 2] == 't' && buf[i + 3] == 'a') {
      off = i + 8;
      break;
    }
  }
  size_t n = (buf.size() - off) / 2;
  out.resize(n);
  const int16_t* p = reinterpret_cast<const int16_t*>(buf.data() + off);
  for (size_t i = 0; i < n; ++i) {
    out[i] = static_cast<float>(p[i]) * (1.0f / 32768.0f);
  }
  return true;
}

std::vector<std::string> SplitCsv(const std::string& s) {
  std::vector<std::string> out;
  std::stringstream ss(s);
  std::string item;
  while (std::getline(ss, item, ',')) {
    if (!item.empty()) out.push_back(item);
  }
  return out;
}

}  // namespace

int main(int argc, char** argv) {
  mnn_asr::MnnAsrConfig cfg;
  std::string wav_path;
  std::string allow_csv = "zh-CN,en-US,ja-JP";
  int runs = 2;

  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--model-dir" && i + 1 < argc) cfg.model_dir = argv[++i];
    else if (a == "--encoder" && i + 1 < argc) cfg.encoder_file = argv[++i];
    else if (a == "--cache-dir" && i + 1 < argc) cfg.cache_dir = argv[++i];
    else if (a == "--wav" && i + 1 < argc) wav_path = argv[++i];
    else if (a == "--allow" && i + 1 < argc) allow_csv = argv[++i];
    else if (a == "--threads" && i + 1 < argc) cfg.num_threads = std::atoi(argv[++i]);
    else if (a == "--runs" && i + 1 < argc) runs = std::atoi(argv[++i]);
    else if (a == "--backend" && i + 1 < argc) {
      std::string b = argv[++i];
      if (b == "opencl") cfg.backend = mnn_asr::BackendType::kOpenCL;
      else if (b == "vulkan") cfg.backend = mnn_asr::BackendType::kVulkan;
      else if (b == "qnn" || b == "npu" || b == "htp") cfg.backend = mnn_asr::BackendType::kQnnHtp;
      else cfg.backend = mnn_asr::BackendType::kCpu;
    }
  }

  std::vector<float> samples;
  if (!ReadWav16k(wav_path, samples)) {
    std::fprintf(stderr, "Failed to read wav: %s\n", wav_path.c_str());
    return 1;
  }

  mnn_asr::MnnNemotronAsr asr;
  std::string err;
  if (!asr.Init(cfg, &err)) {
    std::fprintf(stderr, "Init failed: %s\n", err.c_str());
    return 2;
  }
  asr.SetAllowedLanguages(SplitCsv(allow_csv));

  std::printf("Backend=%s Encoder=%s LoadMs=%.1f\n",
              asr.GetActiveBackendName().c_str(), cfg.encoder_file.c_str(), asr.GetLoadTimeMs());

  for (int r = 0; r < runs; ++r) {
    const int chunk = 2560;  // 160ms
    for (size_t off = 0; off < samples.size(); off += chunk) {
      int n = static_cast<int>(std::min<size_t>(chunk, samples.size() - off));
      asr.AcceptWaveform(samples.data() + off, n);
    }
    auto res = asr.FinishUtterance();
    std::printf("[Run %d] FirstPartial=%.0fms Final=%.0fms Dur=%.2fs RTF=%.3f Text=\"%s\"\n",
                r + 1, res.first_partial_ms, res.final_latency_ms, res.audio_duration_sec,
                res.rtf, res.text.c_str());
  }
  return 0;
}

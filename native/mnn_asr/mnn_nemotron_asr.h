#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace mnn_asr {

enum class BackendType {
  kCpu = 0,     // ARMv8.2 FP16 + SDOT / i8mm
  kOpenCL = 1,  // Adreno / Mali OpenCL GPU
  kVulkan = 2,  // Adreno / Mali Vulkan GPU
  kQnnHtp = 3,  // Qualcomm Hexagon HTP NPU (libMNN_Backend_QNN.so)
};

struct MnnAsrConfig {
  std::string model_dir;
  std::string encoder_file = "encoder.mnn";
  std::string cache_dir;  // Optional: OpenCL/Vulkan shader cache directory
  BackendType backend = BackendType::kOpenCL;
  int num_threads = 4;
  bool use_fp16 = true;
  bool low_memory = true;
  bool pin_big_cores = true;
  float hotwords_score = 1.5f;
};

struct MnnAsrResult {
  std::string text;
  bool is_final = false;
  bool auto_endpointed = false;
  double first_partial_ms = 0.0;
  double final_latency_ms = 0.0;
  double audio_duration_sec = 0.0;
  double rtf = 0.0;
  int mic_level = 0;  // 0..100 RMS meter
};

class MnnNemotronAsr {
 public:
  MnnNemotronAsr();
  ~MnnNemotronAsr();

  bool Init(const MnnAsrConfig& cfg, std::string* err_out = nullptr);

  // Dynamic Multi-Hot language allowlist (e.g. {"zh-CN", "en-US", "ja-JP"} or {"*"})
  void SetAllowedLanguages(const std::vector<std::string>& langs);

  // Hotwords boosting (pure C++ token-level logit bias)
  void SetHotwords(const std::vector<std::string>& hotwords, float boost_score);

  // Standard float32 streaming API
  void Reset();
  void AcceptWaveform(const float* samples, int n);
  MnnAsrResult GetPartialResult();
  MnnAsrResult FinishUtterance();

  // Ultra-fast all-in-C++ PCM16 microphone chunk processor:
  // Handles PCM16->float32, RMS meter, adaptive soft gain, VAD silence endpointing,
  // streaming fbank + MNN decode in a single native call (zero Java allocations / JSON).
  MnnAsrResult ProcessMicPcm16(const int16_t* pcm16, int n, bool enable_vad_endpoint = true);

  double GetLoadTimeMs() const;
  std::string GetActiveBackendName() const;
  std::vector<std::string> GetSupportedLocales() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace mnn_asr

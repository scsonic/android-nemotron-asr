#include "mnn_nemotron_asr.h"

#include <MNN/Interpreter.hpp>
#include <MNN/expr/Executor.hpp>
#include <MNN/expr/ExecutorScope.hpp>
#include <MNN/expr/Expr.hpp>
#include <MNN/expr/ExprCreator.hpp>
#include <MNN/expr/Module.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <mutex>
#include <sstream>
#include <unordered_set>

#if defined(__linux__) || defined(__ANDROID__)
#include <dlfcn.h>
#include <sched.h>
#include <unistd.h>
#endif

#include "nemo_fbank.h"
#include "nlohmann/json.hpp"

namespace mnn_asr {

namespace {

using Clock = std::chrono::steady_clock;

double ElapsedMs(Clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

// Fast ASCII-only strip of "<xx-XX>" language tags (zero std::regex overhead!)
std::string StripLangTagsFast(const std::string& s) {
  std::string out;
  out.reserve(s.size());
  size_t i = 0;
  while (i < s.size()) {
    if (s[i] == '<') {
      size_t close = s.find('>', i + 1);
      if (close != std::string::npos && close - i <= 10) {
        i = close + 1;
        continue;
      }
    }
    out.push_back(s[i++]);
  }
  size_t b = 0;
  while (b < out.size() && out[b] == ' ') ++b;
  size_t e = out.size();
  while (e > b && out[e - 1] == ' ') --e;
  return out.substr(b, e - b);
}

// Decode a UTF-8 codepoint at s[pos], advancing pos.
uint32_t NextCodepoint(const std::string& s, size_t& pos) {
  unsigned char c = static_cast<unsigned char>(s[pos]);
  if (c < 0x80) {
    pos += 1;
    return c;
  } else if ((c & 0xE0) == 0xC0 && pos + 1 < s.size()) {
    uint32_t cp = ((c & 0x1F) << 6) | (static_cast<unsigned char>(s[pos + 1]) & 0x3F);
    pos += 2;
    return cp;
  } else if ((c & 0xF0) == 0xE0 && pos + 2 < s.size()) {
    uint32_t cp = ((c & 0x0F) << 12) |
                  ((static_cast<unsigned char>(s[pos + 1]) & 0x3F) << 6) |
                  (static_cast<unsigned char>(s[pos + 2]) & 0x3F);
    pos += 3;
    return cp;
  } else if ((c & 0xF8) == 0xF0 && pos + 3 < s.size()) {
    uint32_t cp = ((c & 0x07) << 18) |
                  ((static_cast<unsigned char>(s[pos + 1]) & 0x3F) << 12) |
                  ((static_cast<unsigned char>(s[pos + 2]) & 0x3F) << 6) |
                  (static_cast<unsigned char>(s[pos + 3]) & 0x3F);
    pos += 4;
    return cp;
  }
  pos += 1;
  return c;
}

// Classify script bits for fast decode-time allowlist masking of disjoint scripts.
enum ScriptBit : uint32_t {
  kScriptNeutral = 0,
  kScriptLatin = 1u << 0,
  kScriptCjk = 1u << 1,       // Hanzi/Kanji
  kScriptKana = 1u << 2,      // Hiragana/Katakana
  kScriptHangul = 1u << 3,    // Korean
  kScriptCyrillic = 1u << 4,  // Russian/Ukrainian/Bulgarian
  kScriptArabic = 1u << 5,    // Arabic/Urdu
  kScriptDevanagari = 1u << 6,// Hindi
  kScriptThai = 1u << 7,
  kScriptGreek = 1u << 8,
};

uint32_t ClassifyTokenScripts(const std::string& tok) {
  if (tok.empty() || tok[0] == '<') return kScriptNeutral;
  uint32_t bits = 0;
  size_t pos = 0;
  while (pos < tok.size()) {
    uint32_t cp = NextCodepoint(tok, pos);
    if (cp == 0x2581) continue;  // '▁'
    if ((cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z') || (cp >= 0x00C0 && cp <= 0x024F) || (cp >= 0x1E00 && cp <= 0x1EFF)) {
      bits |= kScriptLatin;
    } else if ((cp >= 0x3040 && cp <= 0x30FF) || (cp >= 0x31F0 && cp <= 0x31FF)) {
      bits |= kScriptKana;
    } else if ((cp >= 0x4E00 && cp <= 0x9FFF) || (cp >= 0x3400 && cp <= 0x4DBF)) {
      bits |= kScriptCjk;
    } else if ((cp >= 0xAC00 && cp <= 0xD7AF) || (cp >= 0x1100 && cp <= 0x11FF)) {
      bits |= kScriptHangul;
    } else if (cp >= 0x0400 && cp <= 0x04FF) {
      bits |= kScriptCyrillic;
    } else if (cp >= 0x0600 && cp <= 0x06FF) {
      bits |= kScriptArabic;
    } else if (cp >= 0x0900 && cp <= 0x097F) {
      bits |= kScriptDevanagari;
    } else if (cp >= 0x0E00 && cp <= 0x0E7F) {
      bits |= kScriptThai;
    } else if (cp >= 0x0370 && cp <= 0x03FF) {
      bits |= kScriptGreek;
    }
  }
  return bits;
}

uint32_t AllowedScriptsForLocale(const std::string& loc) {
  std::string p = loc.size() >= 2 ? loc.substr(0, 2) : loc;
  for (char& c : p) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  if (p == "zh") return kScriptCjk;
  if (p == "ja") return kScriptKana | kScriptCjk;
  if (p == "ko") return kScriptHangul;
  if (p == "ru" || p == "uk" || p == "bg") return kScriptCyrillic;
  if (p == "ar" || p == "ur") return kScriptArabic;
  if (p == "hi") return kScriptDevanagari;
  if (p == "th") return kScriptThai;
  if (p == "el") return kScriptGreek;
  return kScriptLatin;
}

}  // namespace

struct MnnNemotronAsr::Impl {
  MnnAsrConfig cfg;
  std::mutex mu;

  // Model metadata
  int vocab_size = 13087;
  int blank_id = 13087;
  int window_size = 41;
  int chunk_shift = 32;
  int cache_ch_d1 = 24;
  int cache_ch_d2 = 56;
  int cache_ch_d3 = 1024;
  int cache_tm_d1 = 24;
  int cache_tm_d2 = 1024;
  int cache_tm_d3 = 8;
  int auto_prompt_id = 118;
  std::unordered_map<std::string, int> prompt_dict;
  std::vector<std::string> supported_locales;

  // Vocabulary + precomputed script mask & hotword token boost table
  std::vector<std::string> id2tok;
  std::unordered_map<std::string, int> tok2id;
  std::vector<uint32_t> tok_scripts;
  std::vector<uint8_t> allowed_token_mask;  // 1 = allowed, 0 = masked out
  bool mask_active = false;
  std::vector<float> hotword_token_bias;    // per-token additive bias

  // MNN Express runtime & modules (encoder on GPU/CPU, tiny decoder/joiner on CPU for zero GPU sync latency!)
  std::shared_ptr<MNN::Express::Executor::RuntimeManager> enc_rt;
  std::shared_ptr<MNN::Express::Executor::RuntimeManager> dec_rt;
  std::unique_ptr<MNN::Express::Module> encoder;
  std::unique_ptr<MNN::Express::Module> decoder;
  std::unique_ptr<MNN::Express::Module> joiner;
  double load_time_ms = 0.0;
  std::string active_backend_name = "CPU";

  // Active Multi-Hot prompt mask [128]
  std::vector<float> prompt_mask;

  // Streaming state
  NemoFbankExtractor fbank;
  int next_chunk_frame = 0;
  std::vector<float> cache_ch;
  std::vector<float> cache_tm;
  int32_t cache_len = 0;
  std::vector<float> dec_h;
  std::vector<float> dec_c;
  std::vector<float> dec_out;
  int32_t last_tok = 13087;
  std::vector<int32_t> emitted_tokens;
  std::string partial_text;

  // Timing & VAD state
  bool utterance_started = false;
  Clock::time_point utterance_t0;
  bool has_first_partial = false;
  double first_partial_ms = 0.0;
  int64_t total_samples = 0;
  bool vad_speech_detected = false;
  int vad_speech_ms = 0;
  int vad_silence_ms = 0;
  int vad_utterance_ms = 0;
  float smoothed_gain = 1.0f;

  void RunDecoderStep(int32_t tok_id) {
    using namespace MNN::Express;
    VARP v_tok = _Input({1, 1}, NCHW, halide_type_of<int32_t>());
    v_tok->writeMap<int32_t>()[0] = tok_id;
    VARP v_h = _Input({2, 1, 640}, NCHW, halide_type_of<float>());
    std::memcpy(v_h->writeMap<float>(), dec_h.data(), dec_h.size() * sizeof(float));
    VARP v_c = _Input({2, 1, 640}, NCHW, halide_type_of<float>());
    std::memcpy(v_c->writeMap<float>(), dec_c.data(), dec_c.size() * sizeof(float));

    auto outs = decoder->onForward({v_tok, v_h, v_c});
    if (outs.size() >= 3) {
      std::memcpy(dec_out.data(), outs[0]->readMap<float>(), dec_out.size() * sizeof(float));
      std::memcpy(dec_h.data(), outs[1]->readMap<float>(), dec_h.size() * sizeof(float));
      std::memcpy(dec_c.data(), outs[2]->readMap<float>(), dec_c.size() * sizeof(float));
    }
  }

  void ResetStreamLocked() {
    fbank.Reset();
    next_chunk_frame = 0;
    cache_ch.assign(static_cast<size_t>(cache_ch_d1) * cache_ch_d2 * cache_ch_d3, 0.0f);
    cache_tm.assign(static_cast<size_t>(cache_tm_d1) * cache_tm_d2 * cache_tm_d3, 0.0f);
    cache_len = 0;
    dec_h.assign(2 * 640, 0.0f);
    dec_c.assign(2 * 640, 0.0f);
    dec_out.assign(640, 0.0f);
    last_tok = blank_id;
    emitted_tokens.clear();
    partial_text.clear();
    utterance_started = false;
    has_first_partial = false;
    first_partial_ms = 0.0;
    total_samples = 0;
    vad_speech_detected = false;
    vad_speech_ms = 0;
    vad_silence_ms = 0;
    vad_utterance_ms = 0;
    RunDecoderStep(blank_id);
  }

  void RebuildTextLocked() {
    std::string raw;
    raw.reserve(emitted_tokens.size() * 4);
    for (int32_t id : emitted_tokens) {
      if (id >= 0 && id < static_cast<int32_t>(id2tok.size())) {
        raw += id2tok[id];
      }
    }
    // Replace SentencePiece '▁' (E2 96 81) with space
    std::string sp;
    sp.reserve(raw.size());
    for (size_t i = 0; i < raw.size();) {
      if (i + 2 < raw.size() &&
          static_cast<unsigned char>(raw[i]) == 0xE2 &&
          static_cast<unsigned char>(raw[i + 1]) == 0x96 &&
          static_cast<unsigned char>(raw[i + 2]) == 0x81) {
        sp.push_back(' ');
        i += 3;
      } else {
        sp.push_back(raw[i++]);
      }
    }
    partial_text = StripLangTagsFast(sp);
  }

  void DecodeReadyChunksLocked() {
    using namespace MNN::Express;
    const int total_logits = vocab_size + 1;  // 13088
    std::vector<float> chunk_buf(static_cast<size_t>(NemoFbankExtractor::kNumMels) * window_size);

    while (next_chunk_frame + window_size <= fbank.NumFrames()) {
      fbank.CopyFramesTransposed(next_chunk_frame, window_size, chunk_buf.data());

      VARP v_audio = _Input({1, NemoFbankExtractor::kNumMels, window_size}, NCHW, halide_type_of<float>());
      std::memcpy(v_audio->writeMap<float>(), chunk_buf.data(), chunk_buf.size() * sizeof(float));

      VARP v_len = _Input({1}, NCHW, halide_type_of<int32_t>());
      v_len->writeMap<int32_t>()[0] = window_size;

      VARP v_cch = _Input({1, cache_ch_d1, cache_ch_d2, cache_ch_d3}, NCHW, halide_type_of<float>());
      std::memcpy(v_cch->writeMap<float>(), cache_ch.data(), cache_ch.size() * sizeof(float));

      VARP v_ctm = _Input({1, cache_tm_d1, cache_tm_d2, cache_tm_d3}, NCHW, halide_type_of<float>());
      std::memcpy(v_ctm->writeMap<float>(), cache_tm.data(), cache_tm.size() * sizeof(float));

      VARP v_clen = _Input({1}, NCHW, halide_type_of<int32_t>());
      v_clen->writeMap<int32_t>()[0] = cache_len;

      VARP v_pmask = _Input({1, 128}, NCHW, halide_type_of<float>());
      std::memcpy(v_pmask->writeMap<float>(), prompt_mask.data(), 128 * sizeof(float));

      auto enc_outs = encoder->onForward({v_audio, v_len, v_cch, v_ctm, v_clen, v_pmask});
      if (enc_outs.size() < 5) break;

      const float* enc_ptr = enc_outs[0]->readMap<float>();  // [1, 1024, T_enc]
      auto enc_info = enc_outs[0]->getInfo();
      int enc_dim = (enc_info && enc_info->dim.size() >= 3) ? enc_info->dim[1] : 1024;
      int enc_t_cap = (enc_info && enc_info->dim.size() >= 3) ? enc_info->dim[2] : 4;
      int enc_len = enc_outs[1]->readMap<int32_t>()[0];
      if (enc_len > enc_t_cap) enc_len = enc_t_cap;

      std::memcpy(cache_ch.data(), enc_outs[2]->readMap<float>(), cache_ch.size() * sizeof(float));
      std::memcpy(cache_tm.data(), enc_outs[3]->readMap<float>(), cache_tm.size() * sizeof(float));
      cache_len = enc_outs[4]->readMap<int32_t>()[0];

      // Greedy RNNT decoding with decode-time allowlist mask & hotword bias
      bool emitted_any = false;
      std::vector<float> enc_frame(enc_dim);
      for (int t = 0; t < enc_len; ++t) {
        for (int d = 0; d < enc_dim; ++d) {
          enc_frame[d] = enc_ptr[d * enc_t_cap + t];
        }
        for (int sym = 0; sym < 10; ++sym) {
          VARP v_enc_t = _Input({1, enc_dim, 1}, NCHW, halide_type_of<float>());
          std::memcpy(v_enc_t->writeMap<float>(), enc_frame.data(), enc_dim * sizeof(float));
          VARP v_dec_t = _Input({1, 640, 1}, NCHW, halide_type_of<float>());
          std::memcpy(v_dec_t->writeMap<float>(), dec_out.data(), 640 * sizeof(float));

          auto j_outs = joiner->onForward({v_enc_t, v_dec_t});
          if (j_outs.empty()) break;
          const float* logits = j_outs[0]->readMap<float>();

          int best_id = blank_id;
          float best_val = logits[blank_id];
          const bool has_hw = !hotword_token_bias.empty();
          for (int k = 0; k < total_logits; ++k) {
            if (mask_active && !allowed_token_mask[k]) continue;
            float v = logits[k] + (has_hw ? hotword_token_bias[k] : 0.0f);
            if (v > best_val) {
              best_val = v;
              best_id = k;
            }
          }
          if (best_id == blank_id) break;
          emitted_tokens.push_back(best_id);
          last_tok = best_id;
          emitted_any = true;
          RunDecoderStep(last_tok);
        }
      }

      if (emitted_any) {
        RebuildTextLocked();
        if (!has_first_partial && !partial_text.empty()) {
          has_first_partial = true;
          first_partial_ms = ElapsedMs(utterance_t0);
        }
      }
      next_chunk_frame += chunk_shift;
    }
  }

  MnnAsrResult BuildResultLocked(bool is_final, bool auto_ep, int mic_level) const {
    MnnAsrResult r;
    r.text = partial_text;
    r.is_final = is_final;
    r.auto_endpointed = auto_ep;
    r.mic_level = mic_level;
    r.audio_duration_sec = static_cast<double>(total_samples) / NemoFbankExtractor::kSampleRate;
    double elapsed = utterance_started ? ElapsedMs(utterance_t0) : 0.0;
    r.first_partial_ms = has_first_partial ? first_partial_ms : elapsed;
    r.final_latency_ms = elapsed;
    r.rtf = r.audio_duration_sec > 0.0 ? (elapsed / 1000.0) / r.audio_duration_sec : 0.0;
    return r;
  }
};

MnnNemotronAsr::MnnNemotronAsr() : impl_(std::make_unique<Impl>()) {}
MnnNemotronAsr::~MnnNemotronAsr() = default;

bool MnnNemotronAsr::Init(const MnnAsrConfig& cfg, std::string* err_out) {
  auto t0 = Clock::now();
  impl_->cfg = cfg;

  // 1. Load model_config.json
  std::ifstream cf(cfg.model_dir + "/model_config.json");
  if (!cf.is_open()) {
    if (err_out) *err_out = "Missing model_config.json in " + cfg.model_dir;
    return false;
  }
  nlohmann::json jcfg;
  try {
    cf >> jcfg;
  } catch (const std::exception& e) {
    if (err_out) *err_out = std::string("Invalid model_config.json: ") + e.what();
    return false;
  }

  auto get_int = [&](const char* k, int def) {
    if (!jcfg.contains(k)) return def;
    if (jcfg[k].is_number_integer()) return jcfg[k].get<int>();
    if (jcfg[k].is_string()) return std::stoi(jcfg[k].get<std::string>());
    return def;
  };
  impl_->vocab_size = get_int("vocab_size", 13087);
  impl_->blank_id = impl_->vocab_size;
  impl_->window_size = get_int("window_size", 41);
  impl_->chunk_shift = get_int("chunk_shift", 32);
  impl_->cache_ch_d1 = get_int("cache_last_channel_dim1", 24);
  impl_->cache_ch_d2 = get_int("cache_last_channel_dim2", 56);
  impl_->cache_ch_d3 = get_int("cache_last_channel_dim3", 1024);
  impl_->cache_tm_d1 = get_int("cache_last_time_dim1", 24);
  impl_->cache_tm_d2 = get_int("cache_last_time_dim2", 1024);
  impl_->cache_tm_d3 = get_int("cache_last_time_dim3", 8);
  impl_->auto_prompt_id = get_int("auto_prompt_id", 118);

  if (jcfg.contains("prompt_dictionary") && jcfg["prompt_dictionary"].is_object()) {
    for (auto& kv : jcfg["prompt_dictionary"].items()) {
      impl_->prompt_dict[kv.key()] = kv.value().get<int>();
      if (kv.key().find('-') != std::string::npos) {
        impl_->supported_locales.push_back(kv.key());
      }
    }
    std::sort(impl_->supported_locales.begin(), impl_->supported_locales.end());
  }

  // 2. Load tokens.txt
  std::ifstream tf(cfg.model_dir + "/tokens.txt");
  if (!tf.is_open()) {
    if (err_out) *err_out = "Missing tokens.txt in " + cfg.model_dir;
    return false;
  }
  impl_->id2tok.assign(impl_->vocab_size + 1, "");
  impl_->tok_scripts.assign(impl_->vocab_size + 1, kScriptNeutral);
  std::string line;
  while (std::getline(tf, line)) {
    auto sp = line.rfind(' ');
    if (sp == std::string::npos) continue;
    std::string tok = line.substr(0, sp);
    int id = std::stoi(line.substr(sp + 1));
    if (id >= 0 && id <= impl_->vocab_size) {
      impl_->id2tok[id] = tok;
      impl_->tok2id[tok] = id;
      impl_->tok_scripts[id] = ClassifyTokenScripts(tok);
    }
  }
  impl_->allowed_token_mask.assign(impl_->vocab_size + 1, 1);

  // 3. Configure MNN RuntimeManagers:
  //    - Encoder: requested backend (OpenCL / Vulkan / ARM82 CPU)
  //    - Decoder + Joiner: tiny matmuls, always CPU ARM82 for <0.3ms zero-GPU-sync latency!
  MNN::ScheduleConfig enc_sc;
  enc_sc.numThread = std::max(1, cfg.num_threads);
  MNN::BackendConfig enc_bc;
  enc_bc.precision = cfg.use_fp16 ? MNN::BackendConfig::Precision_Low : MNN::BackendConfig::Precision_Normal;
  enc_bc.memory = cfg.low_memory ? MNN::BackendConfig::Memory_Low : MNN::BackendConfig::Memory_Normal;
  enc_bc.power = MNN::BackendConfig::Power_High;
  enc_sc.backendConfig = &enc_bc;

  if (cfg.backend == BackendType::kOpenCL) {
    enc_sc.type = MNN_FORWARD_OPENCL;
    enc_sc.backupType = MNN_FORWARD_CPU;
    enc_sc.mode = MNN_GPU_TUNING_FAST | MNN_GPU_MEMORY_BUFFER;
    impl_->active_backend_name = "OpenCL GPU (FP16)";
  } else if (cfg.backend == BackendType::kVulkan) {
    enc_sc.type = MNN_FORWARD_VULKAN;
    enc_sc.backupType = MNN_FORWARD_CPU;
    impl_->active_backend_name = "Vulkan GPU (FP16)";
  } else if (cfg.backend == BackendType::kQnnHtp) {
#if defined(__linux__) || defined(__ANDROID__)
    static bool qnn_registered = false;
    if (!qnn_registered) {
      void* qh = dlopen("libMNN_Backend_QNN.so", RTLD_NOW | RTLD_GLOBAL);
      if (qh) {
        using RegFn = int (*)(void);
        auto fn = reinterpret_cast<RegFn>(dlsym(qh, "MNNRegisterQNNRuntime"));
        if (fn) fn();
        qnn_registered = true;
      }
    }
#endif
    enc_sc.type = MNN_FORWARD_QNN;
    enc_sc.backupType = MNN_FORWARD_CPU;
    impl_->active_backend_name = "Qualcomm QNN HTP (NPU)";
  } else {
    enc_sc.type = MNN_FORWARD_CPU;
    impl_->active_backend_name = "CPU (MNN ARM82 FP16+SDOT)";
  }

  impl_->enc_rt.reset(MNN::Express::Executor::RuntimeManager::createRuntimeManager(enc_sc));
  if (!cfg.cache_dir.empty() && (cfg.backend == BackendType::kOpenCL || cfg.backend == BackendType::kVulkan)) {
    impl_->enc_rt->setCache(cfg.cache_dir + "/mnn_gpu.cache");
  }

  MNN::ScheduleConfig dec_sc;
  dec_sc.type = MNN_FORWARD_CPU;
  dec_sc.numThread = std::min(2, std::max(1, cfg.num_threads));
  MNN::BackendConfig dec_bc;
  dec_bc.precision = MNN::BackendConfig::Precision_Low;
  dec_bc.memory = MNN::BackendConfig::Memory_Low;
  dec_bc.power = MNN::BackendConfig::Power_High;
  dec_sc.backendConfig = &dec_bc;
  impl_->dec_rt.reset(MNN::Express::Executor::RuntimeManager::createRuntimeManager(dec_sc));

  MNN::Express::Module::Config mcfg;
  mcfg.shapeMutable = false;  // Fixed 320ms streaming chunk shape = faster MNN execution!
  mcfg.rearrange = true;

  std::string enc_path = cfg.model_dir + "/" + cfg.encoder_file;
  impl_->encoder.reset(MNN::Express::Module::load(
      {"audio_signal", "length", "cache_last_channel", "cache_last_time", "cache_last_channel_len", "prompt_mask"},
      {"outputs", "encoded_lengths", "cache_last_channel_next", "cache_last_time_next", "cache_last_channel_next_len"},
      enc_path.c_str(), impl_->enc_rt, &mcfg));
  if (!impl_->encoder) {
    if (err_out) *err_out = "Failed to load MNN encoder: " + enc_path;
    return false;
  }

  std::string dec_path = cfg.model_dir + "/decoder.mnn";
  impl_->decoder.reset(MNN::Express::Module::load(
      {"targets", "states.1", "onnx::Slice_3"},
      {"outputs", "states", "162"},
      dec_path.c_str(), impl_->dec_rt, &mcfg));
  if (!impl_->decoder) {
    if (err_out) *err_out = "Failed to load MNN decoder: " + dec_path;
    return false;
  }

  std::string join_path = cfg.model_dir + "/joiner.mnn";
  impl_->joiner.reset(MNN::Express::Module::load(
      {"encoder_outputs", "decoder_outputs"},
      {"outputs"},
      join_path.c_str(), impl_->dec_rt, &mcfg));
  if (!impl_->joiner) {
    if (err_out) *err_out = "Failed to load MNN joiner: " + join_path;
    return false;
  }

  // Default prompt mask: Auto
  impl_->prompt_mask.assign(128, 0.0f);
  impl_->prompt_mask[impl_->auto_prompt_id] = 1.0f;
  impl_->ResetStreamLocked();
  impl_->load_time_ms = ElapsedMs(t0);
  return true;
}

void MnnNemotronAsr::SetAllowedLanguages(const std::vector<std::string>& langs) {
  std::lock_guard<std::mutex> lk(impl_->mu);
  impl_->prompt_mask.assign(128, 0.0f);
  bool is_auto = langs.empty() || (langs.size() == 1 && (langs[0] == "*" || langs[0] == "auto"));
  if (is_auto) {
    impl_->prompt_mask[impl_->auto_prompt_id] = 1.0f;
    impl_->mask_active = false;
    std::fill(impl_->allowed_token_mask.begin(), impl_->allowed_token_mask.end(), 1);
    return;
  }

  int active_count = 0;
  uint32_t allowed_scripts = 0;
  for (const auto& loc : langs) {
    auto it = impl_->prompt_dict.find(loc);
    if (it != impl_->prompt_dict.end() && it->second >= 0 && it->second < 128) {
      if (impl_->prompt_mask[it->second] == 0.0f) {
        impl_->prompt_mask[it->second] = 1.0f;
        active_count++;
      }
      allowed_scripts |= AllowedScriptsForLocale(loc);
    }
  }
  if (active_count == 0) {
    impl_->prompt_mask[impl_->auto_prompt_id] = 1.0f;
    impl_->mask_active = false;
    std::fill(impl_->allowed_token_mask.begin(), impl_->allowed_token_mask.end(), 1);
    return;
  }
  float inv = 1.0f / static_cast<float>(active_count);
  for (float& v : impl_->prompt_mask) v *= inv;

  // Build decode-time disjoint-script mask (never masks blank or neutral punctuation/digits)
  impl_->mask_active = true;
  for (int i = 0; i <= impl_->vocab_size; ++i) {
    if (i == impl_->blank_id) {
      impl_->allowed_token_mask[i] = 1;
      continue;
    }
    uint32_t sb = impl_->tok_scripts[i];
    if (sb == kScriptNeutral) {
      impl_->allowed_token_mask[i] = 1;
    } else {
      impl_->allowed_token_mask[i] = ((sb & allowed_scripts) == sb) ? 1 : 0;
    }
  }
}

void MnnNemotronAsr::SetHotwords(const std::vector<std::string>& hotwords, float boost_score) {
  std::lock_guard<std::mutex> lk(impl_->mu);
  if (hotwords.empty() || boost_score <= 0.0f) {
    impl_->hotword_token_bias.clear();
    return;
  }
  impl_->hotword_token_bias.assign(impl_->vocab_size + 1, 0.0f);
  static const std::string kSp = "\xE2\x96\x81";
  for (const auto& hw : hotwords) {
    if (hw.empty()) continue;
    std::string s = kSp + hw;
    size_t pos = 0;
    while (pos < s.size()) {
      size_t best_len = 0;
      int best_id = -1;
      size_t max_try = std::min<size_t>(24, s.size() - pos);
      for (size_t len = max_try; len >= 1; --len) {
        auto it = impl_->tok2id.find(s.substr(pos, len));
        if (it != impl_->tok2id.end()) {
          best_len = len;
          best_id = it->second;
          break;
        }
      }
      if (best_id >= 0) {
        // Only boost distinctive multi-char pieces (avoid boosting 1-2 char Latin fragments
        // that would corrupt unrelated utterances).
        const std::string& tok = impl_->id2tok[best_id];
        size_t clean_len = tok.size();
        if (clean_len >= 3 &&
            static_cast<unsigned char>(tok[0]) == 0xE2 &&
            static_cast<unsigned char>(tok[1]) == 0x96 &&
            static_cast<unsigned char>(tok[2]) == 0x81) {
          clean_len -= 3;
        }
        if (clean_len >= 3) {
          impl_->hotword_token_bias[best_id] =
              std::max(impl_->hotword_token_bias[best_id], boost_score * 0.35f);
        }
        pos += best_len;
      } else {
        pos += 1;
      }
    }
  }
}

void MnnNemotronAsr::Reset() {
  std::lock_guard<std::mutex> lk(impl_->mu);
  impl_->ResetStreamLocked();
}

void MnnNemotronAsr::AcceptWaveform(const float* samples, int n) {
  std::lock_guard<std::mutex> lk(impl_->mu);
  if (!samples || n <= 0) return;
  if (!impl_->utterance_started) {
    impl_->utterance_started = true;
    impl_->utterance_t0 = Clock::now();
    // 200ms leading silence
    std::vector<float> lead(3200, 0.0f);
    impl_->fbank.AcceptWaveform(lead.data(), static_cast<int>(lead.size()));
  }
  impl_->total_samples += n;
  impl_->fbank.AcceptWaveform(samples, n);
  impl_->DecodeReadyChunksLocked();
}

MnnAsrResult MnnNemotronAsr::GetPartialResult() {
  std::lock_guard<std::mutex> lk(impl_->mu);
  return impl_->BuildResultLocked(false, false, 0);
}

MnnAsrResult MnnNemotronAsr::FinishUtterance() {
  std::lock_guard<std::mutex> lk(impl_->mu);
  std::vector<float> tail(6400, 0.0f);  // 400ms tail padding
  impl_->fbank.AcceptWaveform(tail.data(), static_cast<int>(tail.size()));
  impl_->fbank.InputFinished();
  impl_->DecodeReadyChunksLocked();
  MnnAsrResult res = impl_->BuildResultLocked(true, false, 0);
  impl_->ResetStreamLocked();
  return res;
}

MnnAsrResult MnnNemotronAsr::ProcessMicPcm16(const int16_t* pcm16, int n, bool enable_vad_endpoint) {
  std::lock_guard<std::mutex> lk(impl_->mu);
  if (!pcm16 || n <= 0) return impl_->BuildResultLocked(false, false, 0);

  std::vector<float> pcm(n);
  double sum_sq = 0.0;
  for (int i = 0; i < n; ++i) {
    float v = static_cast<float>(pcm16[i]) * (1.0f / 32768.0f);
    pcm[i] = v;
    sum_sq += static_cast<double>(v) * v;
  }
  float rms = static_cast<float>(std::sqrt(sum_sq / n));
  int level = std::min(100, static_cast<int>(rms * 350.0f));

  const float kSpeechThresh = 0.012f;
  const float kTargetRms = 0.12f;
  const float kMaxGain = 5.0f;
  int chunk_ms = (n * 1000) / NemoFbankExtractor::kSampleRate;
  impl_->vad_utterance_ms += chunk_ms;

  if (rms >= kSpeechThresh) {
    impl_->vad_speech_detected = true;
    impl_->vad_speech_ms += chunk_ms;
    impl_->vad_silence_ms = 0;
    float desired = std::min(kMaxGain, std::max(1.0f, kTargetRms / std::max(rms, 0.01f)));
    impl_->smoothed_gain = 0.8f * impl_->smoothed_gain + 0.2f * desired;
  } else if (impl_->vad_speech_detected) {
    impl_->vad_silence_ms += chunk_ms;
  }

  if (impl_->smoothed_gain > 1.05f) {
    const float g = impl_->smoothed_gain;
    for (int i = 0; i < n; ++i) {
      float s = pcm[i] * g;
      if (s > 0.98f) s = 0.98f;
      else if (s < -0.98f) s = -0.98f;
      pcm[i] = s;
    }
  }

  if (!impl_->utterance_started) {
    impl_->utterance_started = true;
    impl_->utterance_t0 = Clock::now();
    std::vector<float> lead(3200, 0.0f);
    impl_->fbank.AcceptWaveform(lead.data(), static_cast<int>(lead.size()));
  }
  impl_->total_samples += n;
  impl_->fbank.AcceptWaveform(pcm.data(), n);
  impl_->DecodeReadyChunksLocked();

  bool should_ep = enable_vad_endpoint &&
      ((impl_->vad_speech_detected && impl_->vad_speech_ms >= 400 && impl_->vad_silence_ms >= 1200) ||
       (impl_->vad_utterance_ms >= 18000));

  if (should_ep) {
    std::vector<float> tail(6400, 0.0f);
    impl_->fbank.AcceptWaveform(tail.data(), static_cast<int>(tail.size()));
    impl_->fbank.InputFinished();
    impl_->DecodeReadyChunksLocked();
    MnnAsrResult res = impl_->BuildResultLocked(true, true, level);
    impl_->ResetStreamLocked();
    return res;
  }
  return impl_->BuildResultLocked(false, false, level);
}

double MnnNemotronAsr::GetLoadTimeMs() const { return impl_->load_time_ms; }
std::string MnnNemotronAsr::GetActiveBackendName() const { return impl_->active_backend_name; }
std::vector<std::string> MnnNemotronAsr::GetSupportedLocales() const { return impl_->supported_locales; }

}  // namespace mnn_asr

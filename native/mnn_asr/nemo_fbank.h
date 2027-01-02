#pragma once

#include <cmath>
#include <cstdint>
#include <vector>

namespace mnn_asr {

// Pure C++ NeMo-compatible 128-dim Slaney Log-Mel Spectrogram extractor.
// Matches PyTorch/NeMo AudioToMelSpectrogramPreprocessor:
//   sr=16000, n_fft=512, win_length=400 (25ms), hop_length=160 (10ms),
//   preemph=0.97, periodic=False Hann window, center=True zero-pad (256 left/right),
//   Slaney mel filterbank (0..8000 Hz, 128 mels), log(mel + 2^-24).
class NemoFbankExtractor {
 public:
  static constexpr int kSampleRate = 16000;
  static constexpr int kNFft = 512;
  static constexpr int kWinLen = 400;
  static constexpr int kHopLen = 160;
  static constexpr int kNumBins = kNFft / 2 + 1;  // 257
  static constexpr int kNumMels = 128;

  NemoFbankExtractor() {
    InitWindow();
    InitMelFilterbank();
    Reset();
  }

  void Reset() {
    pcm_buf_.clear();
    // Prepend 256 samples of left zero-padding for STFT center=True
    pcm_buf_.assign(kNFft / 2, 0.0f);
    prev_raw_sample_ = 0.0f;
    has_prev_ = false;
    next_frame_pos_ = 0;
    frames_.clear();
  }

  // Feed raw float32 PCM [-1, 1] at 16 kHz.
  void AcceptWaveform(const float* samples, int n) {
    if (!samples || n <= 0) return;
    pcm_buf_.reserve(pcm_buf_.size() + n);
    for (int i = 0; i < n; ++i) {
      float cur = samples[i];
      float pe = has_prev_ ? (cur - 0.97f * prev_raw_sample_) : cur;
      prev_raw_sample_ = cur;
      has_prev_ = true;
      pcm_buf_.push_back(pe);
    }
    ComputeAvailableFrames();
  }

  // Flush trailing 256 samples of right zero-padding (for end of utterance).
  void InputFinished() {
    pcm_buf_.insert(pcm_buf_.end(), kNFft / 2, 0.0f);
    ComputeAvailableFrames();
  }

  int NumFrames() const { return static_cast<int>(frames_.size()) / kNumMels; }

  // Copy [start_frame, start_frame + count) into dst shaped [kNumMels, count] (transposed for encoder).
  void CopyFramesTransposed(int start_frame, int count, float* dst) const {
    for (int m = 0; m < kNumMels; ++m) {
      float* row = dst + m * count;
      for (int t = 0; t < count; ++t) {
        row[t] = frames_[(start_frame + t) * kNumMels + m];
      }
    }
  }

 private:
  static double HzToMelSlaney(double f) {
    const double f_sp = 200.0 / 3.0;
    const double min_log_hz = 1000.0;
    const double min_log_mel = min_log_hz / f_sp;
    const double logstep = std::log(6.4) / 27.0;
    if (f >= min_log_hz) {
      return min_log_mel + std::log(f / min_log_hz) / logstep;
    }
    return f / f_sp;
  }

  static double MelToHzSlaney(double m) {
    const double f_sp = 200.0 / 3.0;
    const double min_log_hz = 1000.0;
    const double min_log_mel = min_log_hz / f_sp;
    const double logstep = std::log(6.4) / 27.0;
    if (m >= min_log_mel) {
      return min_log_hz * std::exp(logstep * (m - min_log_mel));
    }
    return f_sp * m;
  }

  void InitWindow() {
    // Symmetric Hann window of length 400 centered in 512-pt FFT frame (pad 56 left, 56 right)
    constexpr double kPi = 3.14159265358979323846;
    window_.assign(kWinLen, 0.0f);
    for (int i = 0; i < kWinLen; ++i) {
      window_[i] = static_cast<float>(0.5 * (1.0 - std::cos(2.0 * kPi * i / (kWinLen - 1))));
    }
    // Precompute bit-reversal and twiddle factors for 512-pt radix-2 FFT
    bitrev_.resize(kNFft);
    for (int i = 0; i < kNFft; ++i) {
      int r = 0, x = i;
      for (int b = 0; b < 9; ++b) {
        r = (r << 1) | (x & 1);
        x >>= 1;
      }
      bitrev_[i] = r;
    }
    cos_tab_.resize(kNFft / 2);
    sin_tab_.resize(kNFft / 2);
    for (int i = 0; i < kNFft / 2; ++i) {
      double ang = -2.0 * kPi * i / kNFft;
      cos_tab_[i] = static_cast<float>(std::cos(ang));
      sin_tab_[i] = static_cast<float>(std::sin(ang));
    }
  }

  void InitMelFilterbank() {
    std::vector<double> all_freqs(kNumBins);
    for (int i = 0; i < kNumBins; ++i) {
      all_freqs[i] = (kSampleRate * 0.5) * i / (kNumBins - 1);
    }
    double m_min = HzToMelSlaney(0.0);
    double m_max = HzToMelSlaney(kSampleRate * 0.5);
    std::vector<double> f_pts(kNumMels + 2);
    for (int i = 0; i < kNumMels + 2; ++i) {
      double m = m_min + (m_max - m_min) * i / (kNumMels + 1);
      f_pts[i] = MelToHzSlaney(m);
    }
    // Store sparse mel filterbank (start bin, weights) for ultra-fast dot product!
    mel_bins_.resize(kNumMels);
    for (int m = 0; m < kNumMels; ++m) {
      double f_left = f_pts[m];
      double f_center = f_pts[m + 1];
      double f_right = f_pts[m + 2];
      double enorm = 2.0 / (f_right - f_left);
      for (int k = 0; k < kNumBins; ++k) {
        double f = all_freqs[k];
        double down = (f - f_left) / (f_center - f_left);
        double up = (f_right - f) / (f_right - f_center);
        double w = std::min(down, up);
        if (w > 0.0) {
          mel_bins_[m].push_back({k, static_cast<float>(w * enorm)});
        }
      }
    }
  }

  void ComputeAvailableFrames() {
    float re[kNFft];
    float im[kNFft];
    float power[kNumBins];
    const float kLogGuard = 5.960464477539063e-08f;  // 2^-24
    const int kWinPad = (kNFft - kWinLen) / 2;       // 56

    while (next_frame_pos_ + kNFft <= static_cast<int>(pcm_buf_.size())) {
      // Zero-pad 56 left, apply 400-pt Hann window, zero-pad 56 right
      for (int i = 0; i < kNFft; ++i) {
        int j = bitrev_[i];
        float sample = 0.0f;
        if (j >= kWinPad && j < kWinPad + kWinLen) {
          sample = pcm_buf_[next_frame_pos_ + j] * window_[j - kWinPad];
        }
        re[i] = sample;
        im[i] = 0.0f;
      }
      // In-place radix-2 Cooley-Tukey FFT (N = 512)
      for (int len = 2; len <= kNFft; len <<= 1) {
        int half = len >> 1;
        int step = kNFft / len;
        for (int i = 0; i < kNFft; i += len) {
          for (int j = 0; j < half; ++j) {
            float wr = cos_tab_[j * step];
            float wi = sin_tab_[j * step];
            float tr = wr * re[i + j + half] - wi * im[i + j + half];
            float ti = wr * im[i + j + half] + wi * re[i + j + half];
            re[i + j + half] = re[i + j] - tr;
            im[i + j + half] = im[i + j] - ti;
            re[i + j] += tr;
            im[i + j] += ti;
          }
        }
      }
      for (int k = 0; k < kNumBins; ++k) {
        power[k] = re[k] * re[k] + im[k] * im[k];
      }
      size_t base = frames_.size();
      frames_.resize(base + kNumMels);
      for (int m = 0; m < kNumMels; ++m) {
        float sum = 0.0f;
        for (const auto& bw : mel_bins_[m]) {
          sum += bw.second * power[bw.first];
        }
        frames_[base + m] = std::log(sum + kLogGuard);
      }
      next_frame_pos_ += kHopLen;
    }
  }

  std::vector<float> window_;
  std::vector<int> bitrev_;
  std::vector<float> cos_tab_;
  std::vector<float> sin_tab_;
  std::vector<std::vector<std::pair<int, float>>> mel_bins_;

  std::vector<float> pcm_buf_;
  float prev_raw_sample_ = 0.0f;
  bool has_prev_ = false;
  int next_frame_pos_ = 0;
  std::vector<float> frames_;  // [num_frames * 128]
};

}  // namespace mnn_asr

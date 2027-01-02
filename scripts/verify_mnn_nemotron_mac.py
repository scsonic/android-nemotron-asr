#!/usr/bin/env python3
"""
Verify pure MNN inference (ZERO ONNXRuntime) of Multi-Hot Nemotron 3.5 ASR Streaming 0.6B on Mac.
Tests multi-language allowlist switching (zh-CN,en-US,ja-JP vs only en-US phonetic vs only zh-CN).
"""
import json
import os
import time
import wave
import numpy as np
import MNN
import MNN.expr as F
import torch

MODEL_DIR = "/Users/scsonic/Documents/NewAsr/models/nemotron-3.5-multihot-320ms-mnn"


def load_wav_16k(path: str) -> np.ndarray:
    with wave.open(path, "rb") as w:
        assert w.getframerate() == 16000 and w.getnchannels() == 1 and w.getsampwidth() == 2
        pcm = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
    return pcm.astype(np.float32) / 32768.0


def hz_to_mel_slaney(f):
    f_min, f_sp = 0.0, 200.0 / 3
    min_log_hz = 1000.0
    min_log_mel = (min_log_hz - f_min) / f_sp
    logstep = np.log(6.4) / 27.0
    f = np.atleast_1d(np.asarray(f, dtype=np.float64))
    mel = (f - f_min) / f_sp
    log_t = f >= min_log_hz
    mel[log_t] = min_log_mel + np.log(f[log_t] / min_log_hz) / logstep
    return float(mel[0]) if mel.size == 1 else mel


def mel_to_hz_slaney(m):
    f_min, f_sp = 0.0, 200.0 / 3
    min_log_hz = 1000.0
    min_log_mel = (min_log_hz - f_min) / f_sp
    logstep = np.log(6.4) / 27.0
    m = np.atleast_1d(np.asarray(m, dtype=np.float64))
    f = f_min + f_sp * m
    log_t = m >= min_log_mel
    f[log_t] = min_log_hz * np.exp(logstep * (m[log_t] - min_log_mel))
    return float(f[0]) if f.size == 1 else f


def make_slaney_mel_fb(sr=16000, n_fft=512, n_mels=128, fmin=0.0, fmax=8000.0):
    n_freqs = n_fft // 2 + 1
    all_freqs = np.linspace(0, sr / 2.0, n_freqs)
    m_pts = np.linspace(hz_to_mel_slaney(fmin), hz_to_mel_slaney(fmax), n_mels + 2)
    f_pts = mel_to_hz_slaney(m_pts)
    f_diff = np.diff(f_pts)
    slopes = f_pts[np.newaxis, :] - all_freqs[:, np.newaxis]
    down = -slopes[:, :-2] / f_diff[:-1]
    up = slopes[:, 2:] / f_diff[1:]
    fb = np.maximum(0.0, np.minimum(down, up))
    enorm = 2.0 / (f_pts[2 : n_mels + 2] - f_pts[:n_mels])
    fb *= enorm[np.newaxis, :]
    return fb.astype(np.float32)  # [n_freqs, n_mels]


MEL_FB = make_slaney_mel_fb()


def compute_nemo_fbank(samples: np.ndarray) -> np.ndarray:
    """Exact NeMo 128-dim log-mel features matching sherpa-onnx nemo_transducer."""
    # Pre-emphasis 0.97
    x = np.empty_like(samples)
    x[0] = samples[0]
    x[1:] = samples[1:] - 0.97 * samples[:-1]
    # STFT: n_fft=512, win_length=400 (25ms), hop_length=160 (10ms), Hann window, center=True
    xt = torch.from_numpy(x)
    win = torch.hann_window(400, periodic=False)
    stft = torch.stft(xt, n_fft=512, hop_length=160, win_length=400, window=win, center=True, pad_mode="constant", return_complex=True)
    power = (stft.real ** 2 + stft.imag ** 2).numpy()  # [257, T]
    mel = MEL_FB.T @ power  # [128, T]
    log_mel = np.log(mel + 2.0 ** -24)  # NeMo log_zero_guard_value
    return log_mel.T.astype(np.float32)  # [T, 128]


def load_tokens(path: str):
    id2tok = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split(" ")
            if len(parts) >= 2:
                id2tok[int(parts[-1])] = parts[0]
    return id2tok


class MnnNemotronAsr:
    def __init__(self, model_dir: str, num_threads: int = 4):
        with open(os.path.join(model_dir, "model_config.json")) as f:
            self.cfg = json.load(f)
        self.id2tok = load_tokens(os.path.join(model_dir, "tokens.txt"))
        self.blank_id = int(self.cfg["vocab_size"])  # 13087
        self.prompt_dict = self.cfg["prompt_dictionary"]
        self.window_size = int(self.cfg["window_size"])  # 41
        self.chunk_shift = int(self.cfg["chunk_shift"])  # 32

        rt_cfg = {"backend": "CPU", "precision": "low", "numThread": num_threads}
        self.rt = MNN.nn.create_runtime_manager((rt_cfg,))
        t0 = time.time()
        self.encoder = MNN.nn.load_module_from_file(
            os.path.join(model_dir, "encoder.mnn"),
            ["audio_signal", "length", "cache_last_channel", "cache_last_time", "cache_last_channel_len", "prompt_mask"],
            ["outputs", "encoded_lengths", "cache_last_channel_next", "cache_last_time_next", "cache_last_channel_next_len"],
            runtime_manager=self.rt,
        )
        self.decoder = MNN.nn.load_module_from_file(
            os.path.join(model_dir, "decoder.mnn"),
            ["targets", "states.1", "onnx::Slice_3"],
            ["outputs", "states", "162"],
            runtime_manager=self.rt,
        )
        self.joiner = MNN.nn.load_module_from_file(
            os.path.join(model_dir, "joiner.mnn"),
            ["encoder_outputs", "decoder_outputs"],
            ["outputs"],
            runtime_manager=self.rt,
        )
        print(f"[MNN] Loaded encoder+decoder+joiner in {(time.time()-t0)*1000:.0f} ms", flush=True)

    def build_prompt_mask(self, allowed_langs):
        mask = np.zeros((1, 128), dtype=np.float32)
        if not allowed_langs or allowed_langs == ["*"]:
            auto_id = int(self.cfg.get("auto_prompt_id", 118))
            mask[0, auto_id] = 1.0
        else:
            for lang in allowed_langs:
                if lang in self.prompt_dict:
                    mask[0, int(self.prompt_dict[lang])] = 1.0
            s = mask.sum()
            if s > 0:
                mask /= s
        return mask

    def transcribe(self, wav_path: str, allowed_langs):
        samples = load_wav_16k(wav_path)
        dur = len(samples) / 16000.0
        # Add 0.2s lead + 0.4s tail silence matching C++ pipeline
        samples = np.concatenate([np.zeros(3200, dtype=np.float32), samples, np.zeros(6400, dtype=np.float32)])
        feats = compute_nemo_fbank(samples)  # [T, 128]

        cache_ch = np.zeros((1, 24, 56, 1024), dtype=np.float32)
        cache_tm = np.zeros((1, 24, 1024, 8), dtype=np.float32)
        cache_len = np.array([0], dtype=np.int32)
        prompt_mask = self.build_prompt_mask(allowed_langs)

        # Decoder initial state
        h = np.zeros((2, 1, 640), dtype=np.float32)
        c = np.zeros((2, 1, 640), dtype=np.float32)
        last_tok = self.blank_id
        dec_out, h, c = self._run_decoder(last_tok, h, c)

        emitted = []
        t0 = time.time()
        pos = 0
        while pos + self.window_size <= feats.shape[0]:
            chunk = feats[pos : pos + self.window_size].T[np.newaxis, :, :].copy()  # [1, 128, 41]
            length = np.array([self.window_size], dtype=np.int32)
            outs = self.encoder.onForward([
                F.const(chunk, chunk.shape, F.NCHW),
                F.const(length, length.shape, F.NCHW, F.int),
                F.const(cache_ch, cache_ch.shape, F.NCHW),
                F.const(cache_tm, cache_tm.shape, F.NCHW),
                F.const(cache_len, cache_len.shape, F.NCHW, F.int),
                F.const(prompt_mask, prompt_mask.shape, F.NCHW),
            ])
            enc_out = outs[0].read()  # [1, 1024, T_enc]
            enc_len = int(outs[1].read().reshape(-1)[0])
            cache_ch = outs[2].read().copy()
            cache_tm = outs[3].read().copy()
            cache_len = outs[4].read().astype(np.int32).copy()

            # Greedy RNNT decode over enc_len frames
            for t in range(enc_len):
                enc_t = enc_out[:, :, t : t + 1].copy()  # [1, 1024, 1]
                for _ in range(10):  # max symbols per frame
                    logits = self._run_joiner(enc_t, dec_out)  # [13088]
                    tok = int(np.argmax(logits))
                    if tok == self.blank_id:
                        break
                    emitted.append(tok)
                    last_tok = tok
                    dec_out, h, c = self._run_decoder(last_tok, h, c)
            pos += self.chunk_shift

        elapsed = time.time() - t0
        text = "".join(self.id2tok.get(i, "") for i in emitted).replace("\u2581", " ").strip()
        return text, elapsed, elapsed / dur

    def _run_decoder(self, tok_id: int, h: np.ndarray, c: np.ndarray):
        targets = np.array([[tok_id]], dtype=np.int32)
        outs = self.decoder.onForward([
            F.const(targets, targets.shape, F.NCHW, F.int),
            F.const(h, h.shape, F.NCHW),
            F.const(c, c.shape, F.NCHW),
        ])
        return outs[0].read().copy(), outs[1].read().copy(), outs[2].read().copy()

    def _run_joiner(self, enc_t: np.ndarray, dec_out: np.ndarray) -> np.ndarray:
        outs = self.joiner.onForward([
            F.const(enc_t, enc_t.shape, F.NCHW),
            F.const(dec_out, dec_out.shape, F.NCHW),
        ])
        return outs[0].read().reshape(-1)


if __name__ == "__main__":
    asr = MnnNemotronAsr(MODEL_DIR, num_threads=4)
    tests = [
        ("ja_pure_hello.wav (zh/en/ja)", "/Users/scsonic/Documents/NewAsr/android/sample-app/src/main/assets/demo_wavs/ja_pure_hello.wav", ["zh-CN", "en-US", "ja-JP"]),
        ("ja_pure_hello.wav (ONLY en-US phonetic!)", "/Users/scsonic/Documents/NewAsr/android/sample-app/src/main/assets/demo_wavs/ja_pure_hello.wav", ["en-US"]),
        ("ja_pure_hello.wav (ONLY zh-CN phonetic!)", "/Users/scsonic/Documents/NewAsr/android/sample-app/src/main/assets/demo_wavs/ja_pure_hello.wav", ["zh-CN"]),
        ("cs_ja_en_01.wav (zh/en/ja)", "/Users/scsonic/Documents/NewAsr/tests/audio/cs_ja_en_01.wav", ["zh-CN", "en-US", "ja-JP"]),
        ("single_zh_cn_01.wav (zh/en/ja)", "/Users/scsonic/Documents/NewAsr/tests/audio/single_zh_cn_01.wav", ["zh-CN", "en-US", "ja-JP"]),
        ("single_en_us_01.wav (zh/en/ja)", "/Users/scsonic/Documents/NewAsr/tests/audio/single_en_us_01.wav", ["zh-CN", "en-US", "ja-JP"]),
    ]
    for label, wav, allow in tests:
        txt, sec, rtf = asr.transcribe(wav, allow)
        print(f"[{label}] ({sec*1000:.0f} ms, RTF={rtf:.3f}) -> {txt}", flush=True)

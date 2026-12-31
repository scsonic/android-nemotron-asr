# Android Nemotron ASR (`com.scsonic.nemotronasr`)

Offline Android ARM64 streaming ASR built by modifying **NVIDIA Nemotron 3.5 ASR Streaming 0.6B** (`nvidia/nemotron-3.5-asr-streaming-0.6b`) from single 1-hot `prompt_index` conditioning to a native **128-dim Multi-Hot `prompt_mask`** for dynamic multi-language allowlist toggles.

## Highlights
- **Native Multi-Hot Language Allowlist (`prompt_mask: float32[1, 128]`)**: Enable any combination of the 40 supported BCP-47 languages dynamically at utterance boundaries without reloading the model.
- **Phonetic / Romanized Cross-Lingual Decoding**: Fine-tuned on 4-track multilingual, code-switching, and cross-lingual phonetic data so out-of-allowlist speech (e.g. Japanese spoken when only English is enabled) outputs phonetic romanization instead of blank or semantic translation.
- **Decoder-Level Hotword Boosting**: Integrated `ContextGraph` FST hotword boosting in patched `sherpa-onnx` C++ (`patches/sherpa-onnx-allowlist.patch`).
- **Android ARM64 App**: Material 3 app (`arm64-v8a` only) with `CPU / GPU / NPU` backend selection, multi-language toggle chips, hotword controls, live microphone streaming, real-time latency/RTF/WER/CER metrics, and an About page.

## Privacy Policy
See [PRIVACY_POLICY.md](PRIVACY_POLICY.md).

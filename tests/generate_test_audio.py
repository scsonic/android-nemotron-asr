#!/usr/bin/env python3
"""
Generate 16kHz mono 16-bit PCM test WAVs and manifest.json for Android Offline ASR
Language Allowlist & Hotword evaluation.

Uses macOS built-in `say` TTS voices + `ffmpeg` to synthesize clean, repeatable
multilingual, code-switching, out-of-allowlist, and hotword positive/negative samples.
"""

import json
import os
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
AUDIO_DIR = ROOT / "audio"
AUDIO_DIR.mkdir(parents=True, exist_ok=True)

FFMPEG = "/opt/homebrew/bin/ffmpeg"

# Each sample has:
#   id: unique filename stem
#   category: single_lang | code_switch | out_of_allowlist | hotword_pos | hotword_neg | edge
#   languages: list of BCP-47 languages spoken in the utterance
#   reference: ground-truth transcript
#   segments: list of (voice, text) tuples to synthesize and concatenate
#   hotwords: optional list of target hotwords relevant to this test case
#   negative_confusers: optional list of hotwords that MUST NOT be falsely triggered
SAMPLES = [
    # --- 1. Single-language primary samples (9 languages) ---
    {
        "id": "single_en_us_01",
        "category": "single_lang",
        "languages": ["en-US"],
        "reference": "The offline speech recognition engine runs completely on device without internet access.",
        "segments": [("Samantha", "The offline speech recognition engine runs completely on device without internet access.")],
    },
    {
        "id": "single_ja_jp_01",
        "category": "single_lang",
        "languages": ["ja-JP"],
        "reference": "明日の会議は午前十時から東京オフィスで始まります。",
        "segments": [("Kyoko", "明日の会議は午前十時から東京オフィスで始まります。")],
    },
    {
        "id": "single_zh_cn_01",
        "category": "single_lang",
        "languages": ["zh-CN"],
        "reference": "今天的离线语音识别测试在本地设备上运行非常流畅。",
        "segments": [("Tingting", "今天的离线语音识别测试在本地设备上运行非常流畅。")],
    },
    {
        "id": "single_zh_tw_01",
        "category": "single_lang",
        "languages": ["zh-TW"],
        "reference": "今天下午三點我們在台北辦公室討論新產品的測試進度。",
        "segments": [("Meijia", "今天下午三點我們在台北辦公室討論新產品的測試進度。")],
    },
    {
        "id": "single_de_de_01",
        "category": "single_lang",
        "languages": ["de-DE"],
        "reference": "Guten Morgen, die Spracherkennung funktioniert vollständig offline auf dem Gerät.",
        "segments": [("Anna", "Guten Morgen, die Spracherkennung funktioniert vollständig offline auf dem Gerät.")],
    },
    {
        "id": "single_fr_fr_01",
        "category": "single_lang",
        "languages": ["fr-FR"],
        "reference": "Bonjour, le système de reconnaissance vocale fonctionne hors ligne.",
        "segments": [("Thomas", "Bonjour, le système de reconnaissance vocale fonctionne hors ligne.")],
    },
    {
        "id": "single_ko_kr_01",
        "category": "single_lang",
        "languages": ["ko-KR"],
        "reference": "안녕하세요, 오늘 오프라인 음성 인식 테스트를 시작하겠습니다.",
        "segments": [("Yuna", "안녕하세요, 오늘 오프라인 음성 인식 테스트를 시작하겠습니다.")],
    },
    {
        "id": "single_es_es_01",
        "category": "single_lang",
        "languages": ["es-ES"],
        "reference": "Buenos días, el reconocimiento de voz funciona completamente sin conexión.",
        "segments": [("Mónica", "Buenos días, el reconocimiento de voz funciona completamente sin conexión.")],
    },
    {
        "id": "single_ru_ru_01",
        "category": "single_lang",
        "languages": ["ru-RU"],
        "reference": "Доброе утро, система распознавания речи работает полностью автономно.",
        "segments": [("Milena", "Доброе утро, система распознавания речи работает полностью автономно.")],
    },

    # --- 2. Intra-utterance Code-Switching samples ---
    {
        "id": "cs_ja_en_01",
        "category": "code_switch",
        "languages": ["ja-JP", "en-US"],
        "reference": "今日は Docker と Kubernetes を使って API をデプロイします。",
        "expected_terms": ["Docker", "Kubernetes", "API"],
        "segments": [
            ("Kyoko", "今日は"),
            ("Samantha", "Docker"),
            ("Kyoko", "と"),
            ("Samantha", "Kubernetes"),
            ("Kyoko", "を使って"),
            ("Samantha", "API"),
            ("Kyoko", "をデプロイします。"),
        ],
    },
    {
        "id": "cs_en_ja_02",
        "category": "code_switch",
        "languages": ["en-US", "ja-JP"],
        "reference": "Please check the pull request それから明日のミーティングに参加してください。",
        "expected_terms": ["pull request", "ミーティング"],
        "segments": [
            ("Samantha", "Please check the pull request"),
            ("Kyoko", "それから明日のミーティングに参加してください。"),
        ],
    },
    {
        "id": "cs_zh_en_01",
        "category": "code_switch",
        "languages": ["zh-CN", "en-US"],
        "reference": "我们今天要用 Python 和 ONNX Runtime 来部署这个模型。",
        "expected_terms": ["Python", "ONNX", "Runtime"],
        "segments": [
            ("Tingting", "我们今天要用"),
            ("Samantha", "Python"),
            ("Tingting", "和"),
            ("Samantha", "ONNX Runtime"),
            ("Tingting", "来部署这个模型。"),
        ],
    },
    {
        "id": "cs_zhtw_en_01",
        "category": "code_switch",
        "languages": ["zh-TW", "en-US"],
        "reference": "請幫我把 Android 的 Gradle 設定更新到最新版本。",
        "expected_terms": ["Android", "Gradle"],
        "segments": [
            ("Meijia", "請幫我把"),
            ("Samantha", "Android"),
            ("Meijia", "的"),
            ("Samantha", "Gradle"),
            ("Meijia", "設定更新到最新版本。"),
        ],
    },

    # --- 3. Hotword Positive cases (rare/domain/product terms) ---
    {
        "id": "hw_en_01",
        "category": "hotword_pos",
        "languages": ["en-US"],
        "reference": "Please open NexRetail and check the Qwen audio pipeline with FastConformer.",
        "hotwords": ["NexRetail", "Qwen", "FastConformer"],
        "segments": [
            ("Samantha", "Please open NexRetail and check the Qwen audio pipeline with FastConformer."),
        ],
    },
    {
        "id": "hw_ja_en_01",
        "category": "hotword_pos",
        "languages": ["ja-JP", "en-US"],
        "reference": "NexRetail の決済画面で AetherPay を有効にしてください。",
        "hotwords": ["NexRetail", "AetherPay"],
        "segments": [
            ("Samantha", "NexRetail"),
            ("Kyoko", "の決済画面で"),
            ("Samantha", "AetherPay"),
            ("Kyoko", "を有効にしてください。"),
        ],
    },
    {
        "id": "hw_zh_en_01",
        "category": "hotword_pos",
        "languages": ["zh-CN", "en-US"],
        "reference": "请确认 NexRetail 系统里的 Qwen 语音模块已经启动。",
        "hotwords": ["NexRetail", "Qwen"],
        "segments": [
            ("Tingting", "请确认"),
            ("Samantha", "NexRetail"),
            ("Tingting", "系统里的"),
            ("Samantha", "Qwen"),
            ("Tingting", "语音模块已经启动。"),
        ],
    },

    # --- 4. Hotword Negative / False-Positive Control cases ---
    {
        "id": "hw_neg_en_01",
        "category": "hotword_neg",
        "languages": ["en-US"],
        "reference": "The queen went to the next retail store to pay for a fast train ticket.",
        "hotwords": ["NexRetail", "Qwen", "FastConformer", "AetherPay"],
        "negative_confusers": ["NexRetail", "Qwen", "FastConformer", "AetherPay"],
        "segments": [
            ("Samantha", "The queen went to the next retail store to pay for a fast train ticket."),
        ],
    },
    {
        "id": "hw_neg_ja_01",
        "category": "hotword_neg",
        "languages": ["ja-JP"],
        "reference": "次の駅で降りて近くの店で買い物をします。",
        "hotwords": ["NexRetail", "Qwen", "AetherPay"],
        "negative_confusers": ["NexRetail", "Qwen", "AetherPay"],
        "segments": [
            ("Kyoko", "次の駅で降りて近くの店で買い物をします。"),
        ],
    },
]


def synth_segment(voice: str, text: str, out_wav: Path):
    with tempfile.NamedTemporaryFile(suffix=".aiff", delete=False) as tf:
        aiff_path = tf.name
    try:
        subprocess.run(
            ["say", "-v", voice, "-o", aiff_path, text],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        subprocess.run(
            [
                FFMPEG, "-y", "-i", aiff_path,
                "-ac", "1", "-ar", "16000", "-sample_fmt", "s16",
                str(out_wav),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    finally:
        if os.path.exists(aiff_path):
            os.unlink(aiff_path)


def concat_wavs(wav_paths, out_wav: Path):
    if len(wav_paths) == 1:
        os.replace(wav_paths[0], out_wav)
        return
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as flist:
        for p in wav_paths:
            flist.write(f"file '{p}'\n")
        list_path = flist.name
    try:
        subprocess.run(
            [
                FFMPEG, "-y", "-f", "concat", "-safe", "0", "-i", list_path,
                "-ac", "1", "-ar", "16000", "-sample_fmt", "s16",
                str(out_wav),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    finally:
        os.unlink(list_path)


def get_duration_sec(wav_path: Path) -> float:
    import wave
    with wave.open(str(wav_path), "rb") as w:
        return round(w.getnframes() / float(w.getframerate()), 3)


def main():
    manifest = []
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        for sample in SAMPLES:
            out_wav = AUDIO_DIR / f"{sample['id']}.wav"
            seg_wavs = []
            for idx, (voice, text) in enumerate(sample["segments"]):
                seg_path = tmp / f"{sample['id']}_{idx}.wav"
                synth_segment(voice, text, seg_path)
                seg_wavs.append(seg_path)
            concat_wavs(seg_wavs, out_wav)
            dur = get_duration_sec(out_wav)
            entry = {k: v for k, v in sample.items() if k != "segments"}
            entry["wav"] = str(out_wav.relative_to(ROOT))
            entry["duration_sec"] = dur
            manifest.append(entry)
            print(f"Generated {out_wav.name} ({dur:.2f}s) [{sample['category']}]")

        # Also generate a 1.5s silence WAV for edge-case testing
        silence_wav = AUDIO_DIR / "edge_silence_01.wav"
        subprocess.run(
            [
                FFMPEG, "-y", "-f", "lavfi", "-i", "anullsrc=r=16000:cl=mono",
                "-t", "1.5", "-ac", "1", "-ar", "16000", "-sample_fmt", "s16",
                str(silence_wav),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        manifest.append({
            "id": "edge_silence_01",
            "category": "edge",
            "languages": [],
            "reference": "",
            "wav": str(silence_wav.relative_to(ROOT)),
            "duration_sec": 1.5,
        })
        print("Generated edge_silence_01.wav (1.50s) [edge]")

    manifest_path = AUDIO_DIR / "manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    print(f"\nWrote {len(manifest)} entries to {manifest_path}")


if __name__ == "__main__":
    main()

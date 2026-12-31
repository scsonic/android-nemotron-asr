#!/usr/bin/env python3
"""
Test cross-lingual near-homophones and forced-language decoding on the
connected Android QCS8550 device:
  - Words with similar pronunciation across ZH/EN/JA/DE/FR:
    e.g. "カフェ / cafe / 咖啡", "カメラ / camera / Kamera", "ホテル / hotel",
         "タクシー / taxi", "もしもし、テストです" (pure Japanese)
  - Feed the EXACT SAME audio under different single/multi allowlist switches:
    ["en-US"], ["ja-JP"], ["zh-CN"], ["de-DE"], ["fr-FR"], ["en-US", "zh-CN"]
  - Proves decode-time conditioning (NOT post-filter dropping!):
    e.g. Japanese audio with ONLY ["en-US"] enabled -> outputs English text!
"""

import json
import os
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FFMPEG = "/opt/homebrew/bin/ffmpeg"
ADB = "/opt/homebrew/bin/adb"
DEV_ROOT = "/data/local/tmp/newasr"
OUT_DIR = ROOT / "tests/audio_homophones"
OUT_DIR.mkdir(parents=True, exist_ok=True)

CLIPS = [
    ("ja_camera_hotel", "Kyoko", "カメラとホテルのタクシーを予約しました。"),
    ("ja_pure_hello", "Kyoko", "もしもし、おはようございます。テストです。"),
    ("de_kamera_cafe", "Anna", "Kamera, Hotel, Taxi und Kaffee bitte."),
    ("fr_camera_cafe", "Thomas", "Caméra, hôtel, taxi et café s'il vous plaît."),
    ("zh_coffee_taxi", "Tingting", "请帮我买一杯咖啡，然后叫一辆出租车去酒店。"),
]

ALLOWLISTS = [
    ("only_en", ["en-US"]),
    ("only_ja", ["ja-JP"]),
    ("only_zh", ["zh-CN"]),
    ("only_de", ["de-DE"]),
    ("only_fr", ["fr-FR"]),
    ("en_zh_no_ja", ["en-US", "zh-CN"]),
]


def synth_wav(voice: str, text: str, dst: Path):
    with tempfile.NamedTemporaryFile(suffix=".aiff", delete=False) as tf:
        aiff = tf.name
    try:
        subprocess.run(["say", "-v", voice, "-o", aiff, text], check=True,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        subprocess.run([FFMPEG, "-y", "-i", aiff, "-ac", "1", "-ar", "16000",
                        "-sample_fmt", "s16", str(dst)], check=True,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    finally:
        if os.path.exists(aiff):
            os.unlink(aiff)


def main():
    for cid, voice, text in CLIPS:
        wav = OUT_DIR / f"{cid}.wav"
        synth_wav(voice, text, wav)
        print(f"Generated {wav.name}: ({voice}) {text}")

    subprocess.run([ADB, "shell", f"mkdir -p {DEV_ROOT}/audio_homophones"], check=True)
    subprocess.run([ADB, "push", str(OUT_DIR), f"{DEV_ROOT}/"], check=True, stdout=subprocess.DEVNULL)

    jobs = []
    for cid, _, _ in CLIPS:
        for sw_name, langs in ALLOWLISTS:
            jobs.append({
                "job_id": f"{cid}__{sw_name}",
                "allowed_languages": langs,
                "wav": f"{DEV_ROOT}/audio_homophones/{cid}.wav",
                "reuse_session": True,
            })

    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tf:
        json.dump(jobs, tf, ensure_ascii=False, indent=2)
        local_batch = tf.name
    dev_batch = f"{DEV_ROOT}/batch_homophones.json"
    subprocess.run([ADB, "push", local_batch, dev_batch], check=True, stdout=subprocess.DEVNULL)
    os.unlink(local_batch)

    results = {}
    for key, mtype, mdir, extra in [
        ("qwen3_asr_0_6b", "qwen3", f"{DEV_ROOT}/models/qwen3-asr-0.6b-int8", "--threads 4"),
        ("nemotron_3_5", "nemotron", f"{DEV_ROOT}/models/nemotron-3.5-320ms-int8", "--threads 4 --decoding modified_beam_search --strategy single_pass"),
    ]:
        cmd = f"{DEV_ROOT}/asr_benchmark_cli --model-type {mtype} --model-dir {mdir} --batch-json {dev_batch} {extra}"
        proc = subprocess.run([ADB, "shell", cmd], capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(proc.stderr)
        out = proc.stdout
        data = json.loads(out[out.find("{"):])
        results[key] = data
        print(f"\n==================== ANDROID QCS8550: {key} ====================")
        for r in data["results"]:
            cid, sw = r["job_id"].split("__")
            print(f"  {cid:16s} | switch={sw:11s} | det={r.get('detectedLanguageBcp47',''):5s} | {r.get('text','')}")

    out_path = ROOT / "tests/results/benchmark_android_homophones.json"
    out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    main()

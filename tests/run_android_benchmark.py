#!/usr/bin/env python3
"""
Run the full multi-language allowlist toggle & hotword benchmark directly on
the connected Android ARM64 device via `adb shell /data/local/tmp/newasr/asr_benchmark_cli`.
"""

import json
import statistics
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = json.loads((ROOT / "tests/audio/manifest.json").read_text(encoding="utf-8"))
BY_ID = {m["id"]: m for m in MANIFEST}
ADB = "/opt/homebrew/bin/adb"
DEV_ROOT = "/data/local/tmp/newasr"


def percentile(values, p):
    if not values:
        return 0.0
    xs = sorted(values)
    idx = min(len(xs) - 1, max(0, int(round((p / 100.0) * (len(xs) - 1)))))
    return round(xs[idx], 2)


def dev_wav(sid: str) -> str:
    return f"{DEV_ROOT}/{BY_ID[sid]['wav']}"


def build_jobs():
    test_ids = [
        "single_zh_cn_01",
        "single_en_us_01",
        "single_ja_jp_01",
        "single_de_de_01",
        "single_fr_fr_01",
        "single_ko_kr_01",
        "single_es_es_01",
        "single_ru_ru_01",
        "cs_ja_en_01",
        "cs_zh_en_01",
    ]
    jobs = []
    # Phase A: 只開中英日 ["zh-CN", "en-US", "ja-JP"]
    for sid in test_ids:
        jobs.append({
            "job_id": f"zh_en_ja__{sid}",
            "allowed_languages": ["zh-CN", "en-US", "ja-JP"],
            "wav": dev_wav(sid),
            "reuse_session": True,
        })
    # Phase B: 關掉中日，只開英法德 ["en-US", "fr-FR", "de-DE"]
    for sid in test_ids:
        jobs.append({
            "job_id": f"en_fr_de__{sid}",
            "allowed_languages": ["en-US", "fr-FR", "de-DE"],
            "wav": dev_wav(sid),
            "reuse_session": True,
        })
    # Phase C: 切回不限語言 ["*"]
    for sid in ["single_ja_jp_01", "single_de_de_01"]:
        jobs.append({
            "job_id": f"auto_reset__{sid}",
            "allowed_languages": ["*"],
            "wav": dev_wav(sid),
            "reuse_session": True,
        })
    # Phase D: Hotword positive & negative
    jobs.append({
        "job_id": "hw_off__hw_en_01",
        "allowed_languages": ["en-US"],
        "wav": dev_wav("hw_en_01"),
        "reuse_session": True,
    })
    jobs.append({
        "job_id": "hw_on__hw_en_01",
        "allowed_languages": ["en-US"],
        "hotwords": ["NexRetail", "Qwen", "FastConformer"],
        "wav": dev_wav("hw_en_01"),
        "reuse_session": True,
    })
    jobs.append({
        "job_id": "hw_neg__hw_neg_en_01",
        "allowed_languages": ["en-US"],
        "hotwords": ["NexRetail", "Qwen", "FastConformer", "AetherPay"],
        "wav": dev_wav("hw_neg_en_01"),
        "reuse_session": True,
    })
    return jobs


def run_on_device(key: str, model_type: str, dev_model_dir: str, extra_args: list):
    jobs = build_jobs()
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tf:
        json.dump(jobs, tf, ensure_ascii=False, indent=2)
        local_batch = tf.name
    dev_batch = f"{DEV_ROOT}/batch_{key}.json"
    subprocess.run([ADB, "push", local_batch, dev_batch], check=True, stdout=subprocess.DEVNULL)
    Path(local_batch).unlink(missing_ok=True)

    cmd_str = (
        f"{DEV_ROOT}/asr_benchmark_cli --model-type {model_type} "
        f"--model-dir {dev_model_dir} --batch-json {dev_batch} "
        + " ".join(extra_args)
    )
    print(f"\n>>> Running on Android QCS8550: {key} ...", flush=True)
    proc = subprocess.run([ADB, "shell", cmd_str], capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"Device CLI failed ({proc.returncode}):\n{proc.stderr}\n{proc.stdout}")
    out = proc.stdout
    data = json.loads(out[out.find("{"):])

    partials = [r["firstPartialMs"] for r in data["results"] if r.get("audioDurationSec", 0) > 0]
    finals = [r["finalLatencyMs"] for r in data["results"] if r.get("audioDurationSec", 0) > 0]
    rtfs = [r["rtf"] for r in data["results"] if r.get("audioDurationSec", 0) > 0]
    summary = {
        "device": "Qualcomm QCS8550 (kalama / Aida3, Android 13, ARM64 CPU NEON)",
        "modelKey": key,
        "modelName": data["modelName"],
        "modelLoadTimeMs": round(data["modelLoadTimeMs"], 2),
        "peakRssMB": round(data["peakRssMB"], 2),
        "firstPartialP50Ms": percentile(partials, 50),
        "firstPartialP95Ms": percentile(partials, 95),
        "finalP50Ms": percentile(finals, 50),
        "finalP95Ms": percentile(finals, 95),
        "meanRtf": round(statistics.mean(rtfs), 4) if rtfs else 0.0,
        "p95Rtf": percentile(rtfs, 95),
    }
    print(f"Summary [{key}]: {json.dumps(summary)}", flush=True)
    for r in data["results"]:
        phase, sid = r["job_id"].split("__")
        spoken = "+".join(BY_ID[sid]["languages"])
        print(f"  [{phase:10s}] spoken={spoken:11s} det={r.get('detectedLanguageBcp47',''):5s} rtf={r.get('rtf',0):.3f} | {r.get('text','')[:62]}", flush=True)
    return {"summary": summary, "raw": data}


def main():
    results = {}
    results["nemotron_single_pass_cpu"] = run_on_device(
        "nemotron_single_pass_cpu",
        "nemotron",
        f"{DEV_ROOT}/models/nemotron-3.5-320ms-int8",
        ["--threads", "4", "--decoding", "modified_beam_search", "--strategy", "single_pass"],
    )
    results["qwen3_asr_0_6b_cpu"] = run_on_device(
        "qwen3_asr_0_6b_cpu",
        "qwen3",
        f"{DEV_ROOT}/models/qwen3-asr-0.6b-int8",
        ["--threads", "4"],
    )
    out_path = ROOT / "tests/results/benchmark_android_qcs8550_cpu.json"
    out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved Android QCS8550 CPU benchmark -> {out_path}", flush=True)


if __name__ == "__main__":
    main()

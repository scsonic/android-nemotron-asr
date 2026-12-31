#!/usr/bin/env python3
"""
Test 3-language allowlist toggling in a single reused session:
  Phase A: ["zh-CN", "en-US", "ja-JP"] (只開中英日)
  Phase B: ["en-US", "fr-FR", "de-DE"] (同 Session 動態切換為只開英法德)
  Phase C: ["*"]                       (同 Session 切回 Auto)

Tests all 8 spoken languages (en, ja, zh-CN, de, fr, ko, es, ru) + code-switching
(cs_ja_en_01, cs_zh_en_01) under each phase on both Qwen3-ASR 0.6B and Nemotron 3.5.
"""

import json
import os
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CLI = ROOT / "build-macos" / "native" / "asr_benchmark_cli"
MANIFEST = json.loads((ROOT / "tests" / "audio" / "manifest.json").read_text(encoding="utf-8"))
BY_ID = {m["id"]: m for m in MANIFEST}

TEST_IDS = [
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

PHASES = [
    ("zh_en_ja", ["zh-CN", "en-US", "ja-JP"]),
    ("en_fr_de", ["en-US", "fr-FR", "de-DE"]),
]


def run_batch(model_type: str, model_dir: Path, extra_args: list):
    jobs = []
    for phase_name, allowlist in PHASES:
        for sid in TEST_IDS:
            m = BY_ID[sid]
            jobs.append({
                "job_id": f"{phase_name}__{sid}",
                "allowed_languages": allowlist,
                "wav": str(ROOT / "tests" / m["wav"]),
                "reuse_session": True,
            })
    # Phase C: switch back to Auto ["*"] on the same session and verify ja + de
    for sid in ["single_ja_jp_01", "single_de_de_01"]:
        m = BY_ID[sid]
        jobs.append({
            "job_id": f"auto_reset__{sid}",
            "allowed_languages": ["*"],
            "wav": str(ROOT / "tests" / m["wav"]),
            "reuse_session": True,
        })

    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tf:
        json.dump(jobs, tf, ensure_ascii=False, indent=2)
        batch_path = tf.name
    try:
        cmd = [str(CLI), "--model-type", model_type, "--model-dir", str(model_dir), "--batch-json", batch_path] + extra_args
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(proc.stderr)
        out = proc.stdout
        return json.loads(out[out.find("{"):])
    finally:
        os.unlink(batch_path)


def main():
    models = [
        ("qwen3_asr_0_6b", "qwen3", ROOT / "models/qwen3-asr-0.6b-int8", ["--threads", "4"]),
        ("nemotron_single_pass", "nemotron", ROOT / "models/nemotron-3.5-320ms-int8", ["--threads", "4", "--decoding", "modified_beam_search", "--strategy", "single_pass"]),
        ("nemotron_multi_prompt", "nemotron", ROOT / "models/nemotron-3.5-320ms-int8", ["--threads", "4", "--decoding", "modified_beam_search", "--strategy", "multi_prompt"]),
    ]

    all_out = {}
    for key, mtype, mdir, args in models:
        rep = run_batch(mtype, mdir, args)
        all_out[key] = rep
        print(f"\n==================== {key} ====================")
        for r in rep["results"]:
            jid = r["job_id"]
            phase, sid = jid.split("__")
            spoken = "+".join(BY_ID[sid]["languages"])
            det = r.get("detectedLanguageBcp47", "")
            txt = r.get("text", "")
            print(f"  [{phase:10s}] spoken={spoken:11s} -> det={det:6s} | {txt[:65]}")

    out_path = ROOT / "tests/results/benchmark_multilang_toggle.json"
    out_path.write_text(json.dumps(all_out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
End-to-end automated evaluation & benchmark runner for:
  1. NVIDIA Nemotron 3.5 ASR Streaming 0.6B (INT8, 320ms chunk)
  2. Qwen3-ASR 0.6B (INT8)

Dynamically queries each model's supported language list (never hardcoding a
fixed 5-language list), runs Auto vs Allowlist + Hotword A/B benchmarks,
verifies dynamic mid-session switching and error handling, and emits
reproducible JSON reports under tests/results/.
"""

import json
import os
import re
import statistics
import subprocess
import sys
import tempfile
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CLI = ROOT / "build-macos" / "native" / "asr_benchmark_cli"
MANIFEST_PATH = ROOT / "tests" / "audio" / "manifest.json"
RESULTS_DIR = ROOT / "tests" / "results"
DOCS_DIR = ROOT / "docs"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
DOCS_DIR.mkdir(parents=True, exist_ok=True)


def normalize_text(s: str, is_cjk: bool = False) -> str:
    s = unicodedata.normalize("NFKC", s).lower()
    # Strip punctuation
    s = re.sub(r"[^\w\s]", " ", s)
    if is_cjk:
        s = re.sub(r"\s+", "", s)
    else:
        s = re.sub(r"\s+", " ", s).strip()
    return s


def edit_distance(seq1, seq2) -> int:
    m, n = len(seq1), len(seq2)
    dp = list(range(n + 1))
    for i in range(1, m + 1):
        prev = dp[0]
        dp[0] = i
        for j in range(1, n + 1):
            tmp = dp[j]
            cost = 0 if seq1[i - 1] == seq2[j - 1] else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = tmp
    return dp[n]


def compute_error_rate(ref: str, hyp: str, languages: list) -> dict:
    cjk_langs = {"ja-JP", "zh-CN", "zh-TW", "ko-KR", "yue-HK"}
    use_cer = any(l in cjk_langs for l in languages)
    r_norm = normalize_text(ref, is_cjk=use_cer)
    h_norm = normalize_text(hyp, is_cjk=use_cer)
    if use_cer:
        r_seq, h_seq = list(r_norm), list(h_norm)
        metric = "CER"
    else:
        r_seq, h_seq = r_norm.split(), h_norm.split()
        metric = "WER"
    if not r_seq:
        return {"metric": metric, "rate": 0.0 if not h_seq else 1.0}
    dist = edit_distance(r_seq, h_seq)
    return {"metric": metric, "rate": round(dist / len(r_seq), 4)}


def detect_scripts(text: str) -> set:
    scripts = set()
    for ch in text:
        cp = ord(ch)
        if ("A" <= ch <= "Z") or ("a" <= ch <= "z") or (0x00C0 <= cp <= 0x024F):
            scripts.add("Latin")
        elif 0x3040 <= cp <= 0x309F:
            scripts.add("Hiragana")
        elif 0x30A0 <= cp <= 0x30FF:
            scripts.add("Katakana")
        elif 0x4E00 <= cp <= 0x9FFF:
            scripts.add("Han")
        elif 0xAC00 <= cp <= 0xD7AF:
            scripts.add("Hangul")
        elif 0x0400 <= cp <= 0x052F:
            scripts.add("Cyrillic")
        elif 0x0600 <= cp <= 0x06FF:
            scripts.add("Arabic")
    return scripts


def percentile(values: list, p: float) -> float:
    if not values:
        return 0.0
    xs = sorted(values)
    idx = min(len(xs) - 1, max(0, int(round((p / 100.0) * (len(xs) - 1)))))
    return round(xs[idx], 2)


def run_cli_json(args: list) -> dict:
    cmd = [str(CLI)] + args
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"CLI failed (rc={proc.returncode}): {' '.join(cmd)}\nSTDERR:\n{proc.stderr}\nSTDOUT:\n{proc.stdout}"
        )
    # Extract JSON payload from stdout (skip any sherpa-onnx log lines)
    out = proc.stdout
    start = out.find("{")
    if start < 0:
        raise RuntimeError(f"No JSON found in CLI output:\n{out}\nSTDERR:\n{proc.stderr}")
    return json.loads(out[start:])


def benchmark_model(model_key: str, model_type: str, model_dir: Path, extra_args: list):
    print(f"\n==================== Benchmarking {model_key} ====================", flush=True)
    caps_info = run_cli_json(["--model-type", model_type, "--model-dir", str(model_dir), "--list-languages"])
    supported_bcp47 = {c["bcp47"] for c in caps_info["supportedLanguages"]}
    print(f"Model: {caps_info['modelName']} | Supported BCP-47 count: {len(supported_bcp47)} | Load: {caps_info['modelLoadTimeMs']:.1f} ms")

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    by_id = {m["id"]: m for m in manifest}
    wav_abs = lambda m: str(ROOT / "tests" / m["wav"])

    jobs = []

    # 1. API Validation tests (empty allowlist, unsupported language, wildcard)
    jobs.append({
        "job_id": "api_empty_allowlist",
        "allowed_languages": [],
        "wav": "",
        "reuse_session": True,
    })
    jobs.append({
        "job_id": "api_unsupported_lang",
        "allowed_languages": ["xx-ZZ"],
        "wav": "",
        "reuse_session": True,
    })
    if "zh-TW" not in supported_bcp47:
        jobs.append({
            "job_id": "api_unsupported_zhtw",
            "allowed_languages": ["zh-TW"],
            "wav": "",
            "reuse_session": True,
        })

    # 2. Single-language Auto vs Single-Allowlist (dynamically filtered by supported_bcp47!)
    for m in manifest:
        if m["category"] != "single_lang":
            continue
        lang = m["languages"][0]
        if lang not in supported_bcp47:
            continue
        jobs.append({
            "job_id": f"auto_{m['id']}",
            "wav": wav_abs(m),
            "reuse_session": True,
        })
        jobs.append({
            "job_id": f"allow1_{m['id']}",
            "allowed_languages": [lang],
            "wav": wav_abs(m),
            "reuse_session": True,
        })

    # 3. Multi-language allowlist ["ja-JP", "en-US"] on allowed + code-switching + out-of-allowlist
    if {"ja-JP", "en-US"}.issubset(supported_bcp47):
        for sid in ["single_ja_jp_01", "single_en_us_01", "cs_ja_en_01", "cs_en_ja_02"]:
            m = by_id[sid]
            jobs.append({
                "job_id": f"auto_{sid}_cs",
                "wav": wav_abs(m),
                "reuse_session": True,
            })
            jobs.append({
                "job_id": f"allow_ja_en_{sid}",
                "allowed_languages": ["ja-JP", "en-US"],
                "wav": wav_abs(m),
                "reuse_session": True,
            })

        # Out-of-allowlist rejection tests under ["ja-JP", "en-US"]
        for sid in ["single_de_de_01", "single_fr_fr_01", "single_ko_kr_01", "single_ru_ru_01"]:
            m = by_id[sid]
            jobs.append({
                "job_id": f"ooa_ja_en_{sid}",
                "allowed_languages": ["ja-JP", "en-US"],
                "wav": wav_abs(m),
                "reuse_session": True,
            })

    # 4. Multi-language allowlist ["zh-CN", "en-US"] (and ["zh-TW", "en-US"] if supported)
    if {"zh-CN", "en-US"}.issubset(supported_bcp47):
        for sid in ["cs_zh_en_01"]:
            m = by_id[sid]
            jobs.append({"job_id": f"auto_{sid}", "wav": wav_abs(m), "reuse_session": True})
            jobs.append({
                "job_id": f"allow_zhcn_en_{sid}",
                "allowed_languages": ["zh-CN", "en-US"],
                "wav": wav_abs(m),
                "reuse_session": True,
            })
    if {"zh-TW", "en-US"}.issubset(supported_bcp47):
        m = by_id["cs_zhtw_en_01"]
        jobs.append({"job_id": "auto_cs_zhtw_en_01", "wav": wav_abs(m), "reuse_session": True})
        jobs.append({
            "job_id": "allow_zhtw_en_cs_zhtw_en_01",
            "allowed_languages": ["zh-TW", "en-US"],
            "wav": wav_abs(m),
            "reuse_session": True,
        })

    # 5. Dynamic mid-session switching test (same session: ja-JP -> de-DE -> *)
    if {"ja-JP", "de-DE"}.issubset(supported_bcp47):
        jobs.append({
            "job_id": "dyn_switch_1_ja",
            "allowed_languages": ["ja-JP"],
            "wav": wav_abs(by_id["single_ja_jp_01"]),
            "reuse_session": True,
        })
        jobs.append({
            "job_id": "dyn_switch_2_de",
            "allowed_languages": ["de-DE"],
            "wav": wav_abs(by_id["single_de_de_01"]),
            "reuse_session": True,
        })
        jobs.append({
            "job_id": "dyn_switch_3_wildcard_en",
            "allowed_languages": ["*"],
            "wav": wav_abs(by_id["single_en_us_01"]),
            "reuse_session": True,
        })

    # 6. Hotword A/B test (Positive hit rate & Negative false positive rate)
    for sid in ["hw_en_01", "hw_ja_en_01", "hw_zh_en_01"]:
        m = by_id[sid]
        if not set(m["languages"]).issubset(supported_bcp47):
            continue
        jobs.append({
            "job_id": f"hw_off_{sid}",
            "allowed_languages": m["languages"],
            "wav": wav_abs(m),
            "reuse_session": True,
        })
        jobs.append({
            "job_id": f"hw_on_{sid}",
            "allowed_languages": m["languages"],
            "hotwords": m["hotwords"],
            "wav": wav_abs(m),
            "reuse_session": True,
        })

    for sid in ["hw_neg_en_01", "hw_neg_ja_01"]:
        m = by_id[sid]
        if not set(m["languages"]).issubset(supported_bcp47):
            continue
        jobs.append({
            "job_id": f"hw_neg_on_{sid}",
            "allowed_languages": m["languages"],
            "hotwords": m["hotwords"],
            "wav": wav_abs(m),
            "reuse_session": True,
        })

    # 7. Silence edge case
    jobs.append({
        "job_id": "edge_silence",
        "allowed_languages": ["en-US"],
        "wav": wav_abs(by_id["edge_silence_01"]),
        "reuse_session": True,
    })

    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tf:
        json.dump(jobs, tf, ensure_ascii=False, indent=2)
        batch_path = tf.name

    try:
        raw_report = run_cli_json(
            ["--model-type", model_type, "--model-dir", str(model_dir), "--batch-json", batch_path]
            + extra_args
        )
    finally:
        os.unlink(batch_path)

    # Analyze metrics
    res_map = {r["job_id"]: r for r in raw_report["results"]}
    summary = {
        "measurementType": "MEASURED_MACOS_ARM64_M5_PRO",
        "modelKey": model_key,
        "modelName": raw_report["modelName"],
        "supportsNativeStreaming": raw_report["supportsNativeStreaming"],
        "hotwordMechanism": raw_report["hotwordMechanism"],
        "decodingMethod": raw_report["decodingMethod"],
        "allowlistStrategy": raw_report["allowlistStrategy"],
        "supportedLanguageCount": len(supported_bcp47),
        "modelLoadTimeMs": round(raw_report["modelLoadTimeMs"], 2),
        "peakRssMB": round(raw_report["peakRssMB"], 2),
    }

    # Latency & RTF distributions across all audio jobs
    partial_ms = [r["firstPartialMs"] for r in raw_report["results"] if "firstPartialMs" in r and r["audioDurationSec"] > 0]
    final_ms = [r["finalLatencyMs"] for r in raw_report["results"] if "finalLatencyMs" in r and r["audioDurationSec"] > 0]
    rtfs = [r["rtf"] for r in raw_report["results"] if "rtf" in r and r["audioDurationSec"] > 0]
    summary["latency"] = {
        "firstPartialP50Ms": percentile(partial_ms, 50),
        "firstPartialP95Ms": percentile(partial_ms, 95),
        "finalP50Ms": percentile(final_ms, 50),
        "finalP95Ms": percentile(final_ms, 95),
        "meanRtf": round(statistics.mean(rtfs), 4) if rtfs else 0.0,
        "p95Rtf": percentile(rtfs, 95),
    }

    # API validation summary
    summary["apiValidation"] = {
        "emptyAllowlistRejected": not res_map["api_empty_allowlist"]["allowlistStatus"]["ok"],
        "emptyAllowlistCode": res_map["api_empty_allowlist"]["allowlistStatus"]["errorCode"],
        "unsupportedLangRejected": not res_map["api_unsupported_lang"]["allowlistStatus"]["ok"],
        "unsupportedLangCode": res_map["api_unsupported_lang"]["allowlistStatus"]["errorCode"],
    }
    if "api_unsupported_zhtw" in res_map:
        summary["apiValidation"]["zhTwRejectedAsUnsupported"] = not res_map["api_unsupported_zhtw"]["allowlistStatus"]["ok"]

    # Single-language WER/CER comparison: Auto vs Allowlist
    single_eval = []
    for m in manifest:
        if m["category"] != "single_lang":
            continue
        jid_a = f"auto_{m['id']}"
        jid_l = f"allow1_{m['id']}"
        if jid_a in res_map and jid_l in res_map:
            ea = compute_error_rate(m["reference"], res_map[jid_a].get("text", ""), m["languages"])
            el = compute_error_rate(m["reference"], res_map[jid_l].get("text", ""), m["languages"])
            single_eval.append({
                "id": m["id"],
                "lang": m["languages"][0],
                "metric": ea["metric"],
                "autoRate": ea["rate"],
                "allowlistRate": el["rate"],
                "autoText": res_map[jid_a].get("text", ""),
                "allowlistText": res_map[jid_l].get("text", ""),
                "autoDetectedLang": res_map[jid_a].get("detectedLanguageBcp47", ""),
            })
    summary["singleLanguageEval"] = single_eval

    # Code-switching retention rate
    cs_eval = []
    for sid, allow_jid, auto_jid in [
        ("cs_ja_en_01", "allow_ja_en_cs_ja_en_01", "auto_cs_ja_en_01_cs"),
        ("cs_en_ja_02", "allow_ja_en_cs_en_ja_02", "auto_cs_en_ja_02_cs"),
        ("cs_zh_en_01", "allow_zhcn_en_cs_zh_en_01", "auto_cs_zh_en_01"),
        ("cs_zhtw_en_01", "allow_zhtw_en_cs_zhtw_en_01", "auto_cs_zhtw_en_01"),
    ]:
        if allow_jid not in res_map:
            continue
        m = by_id[sid]
        terms = m.get("expected_terms", [])
        auto_txt = res_map[auto_jid].get("text", "")
        allow_txt = res_map[allow_jid].get("text", "")
        auto_hits = sum(1 for t in terms if t.lower() in auto_txt.lower())
        allow_hits = sum(1 for t in terms if t.lower() in allow_txt.lower())
        cs_eval.append({
            "id": sid,
            "expectedTerms": terms,
            "autoRetention": round(auto_hits / len(terms), 4) if terms else 1.0,
            "allowlistRetention": round(allow_hits / len(terms), 4) if terms else 1.0,
            "autoText": auto_txt,
            "allowlistText": allow_txt,
        })
    summary["codeSwitchingEval"] = cs_eval

    # Out-of-allowlist rejection under ["ja-JP", "en-US"]
    ooa_eval = []
    allowed_scripts_ja_en = {"Latin", "Hiragana", "Katakana", "Han"}
    for sid in ["single_de_de_01", "single_fr_fr_01", "single_ko_kr_01", "single_ru_ru_01"]:
        jid = f"ooa_ja_en_{sid}"
        if jid not in res_map:
            continue
        txt = res_map[jid].get("text", "")
        det = res_map[jid].get("detectedLanguageBcp47", "")
        scripts = sorted(detect_scripts(txt))
        disallowed_script_leaked = any(s not in allowed_scripts_ja_en for s in scripts)
        disallowed_lang_tag = bool(det) and det not in {"ja-JP", "en-US", "None"}
        ooa_eval.append({
            "id": sid,
            "spokenLang": by_id[sid]["languages"][0],
            "allowlist": ["ja-JP", "en-US"],
            "outputText": txt,
            "detectedLang": det,
            "outputScripts": scripts,
            "disallowedScriptLeaked": disallowed_script_leaked,
            "disallowedLangTagLeaked": disallowed_lang_tag,
        })
    summary["outOfAllowlistEval"] = ooa_eval

    # Hotword positive hit rate & negative false positive rate
    hw_pos_total, hw_pos_off_hits, hw_pos_on_hits = 0, 0, 0
    hw_pos_details = []
    for sid in ["hw_en_01", "hw_ja_en_01", "hw_zh_en_01"]:
        if f"hw_on_{sid}" not in res_map:
            continue
        m = by_id[sid]
        off_txt = res_map[f"hw_off_{sid}"].get("text", "")
        on_txt = res_map[f"hw_on_{sid}"].get("text", "")
        hws = m["hotwords"]
        off_h = sum(1 for h in hws if h.lower() in off_txt.lower())
        on_h = sum(1 for h in hws if h.lower() in on_txt.lower())
        hw_pos_total += len(hws)
        hw_pos_off_hits += off_h
        hw_pos_on_hits += on_h
        hw_pos_details.append({
            "id": sid,
            "hotwords": hws,
            "withoutHotwordsText": off_txt,
            "withHotwordsText": on_txt,
            "hitsWithout": off_h,
            "hitsWith": on_h,
        })

    hw_neg_total, hw_neg_fp = 0, 0
    hw_neg_details = []
    for sid in ["hw_neg_en_01", "hw_neg_ja_01"]:
        jid = f"hw_neg_on_{sid}"
        if jid not in res_map:
            continue
        m = by_id[sid]
        txt = res_map[jid].get("text", "")
        confs = m["negative_confusers"]
        fp = sum(1 for c in confs if c.lower() in txt.lower())
        hw_neg_total += len(confs)
        hw_neg_fp += fp
        hw_neg_details.append({
            "id": sid,
            "confusers": confs,
            "outputText": txt,
            "falsePositives": fp,
        })

    summary["hotwordEval"] = {
        "hitRateWithoutHotwords": round(hw_pos_off_hits / hw_pos_total, 4) if hw_pos_total else 0.0,
        "hitRateWithHotwords": round(hw_pos_on_hits / hw_pos_total, 4) if hw_pos_total else 0.0,
        "falsePositiveRate": round(hw_neg_fp / hw_neg_total, 4) if hw_neg_total else 0.0,
        "positiveDetails": hw_pos_details,
        "negativeDetails": hw_neg_details,
    }

    # Dynamic switching check
    if "dyn_switch_1_ja" in res_map:
        summary["dynamicSwitchEval"] = [
            {"step": 1, "allowlist": ["ja-JP"], "text": res_map["dyn_switch_1_ja"].get("text", "")},
            {"step": 2, "allowlist": ["de-DE"], "text": res_map["dyn_switch_2_de"].get("text", "")},
            {"step": 3, "allowlist": ["*"], "text": res_map["dyn_switch_3_wildcard_en"].get("text", "")},
        ]

    summary["silenceEdgeCase"] = {
        "text": res_map["edge_silence"].get("text", ""),
        "detectedLang": res_map["edge_silence"].get("detectedLanguageBcp47", ""),
    }

    out_path = RESULTS_DIR / f"benchmark_{model_key}.json"
    out_path.write_text(json.dumps({"summary": summary, "raw": raw_report}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved benchmark report -> {out_path}", flush=True)
    return caps_info, summary


def main():
    models_root = ROOT / "models"
    nemotron_dir = models_root / "nemotron-3.5-320ms-int8"
    qwen3_dir = models_root / "qwen3-asr-0.6b-int8"

    all_caps = {}
    all_summaries = {}

    if (nemotron_dir / "encoder.int8.onnx").exists():
        caps, summ = benchmark_model(
            "nemotron_3_5_single_pass",
            "nemotron",
            nemotron_dir,
            ["--threads", "4", "--decoding", "modified_beam_search", "--strategy", "single_pass"],
        )
        all_caps["nemotron-3.5-asr-streaming-0.6b"] = caps["supportedLanguages"]
        all_summaries["nemotron_3_5_single_pass"] = summ

        _, summ_mp = benchmark_model(
            "nemotron_3_5_multi_prompt",
            "nemotron",
            nemotron_dir,
            ["--threads", "4", "--decoding", "modified_beam_search", "--strategy", "multi_prompt"],
        )
        all_summaries["nemotron_3_5_multi_prompt"] = summ_mp

    if (qwen3_dir / "decoder.int8.onnx").exists():
        caps_q, summ_q = benchmark_model(
            "qwen3_asr_0_6b",
            "qwen3",
            qwen3_dir,
            ["--threads", "4"],
        )
        all_caps["qwen3-asr-0.6b"] = caps_q["supportedLanguages"]
        all_summaries["qwen3_asr_0_6b"] = summ_q

    if all_caps:
        (DOCS_DIR / "supported_languages_bcp47.json").write_text(
            json.dumps(all_caps, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"Wrote {DOCS_DIR / 'supported_languages_bcp47.json'}")

    (RESULTS_DIR / "benchmark_summary_all.json").write_text(
        json.dumps(all_summaries, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Wrote {RESULTS_DIR / 'benchmark_summary_all.json'}")


if __name__ == "__main__":
    main()

# Android Offline ASR 模型查證、能力比較與實測報告

適用模型：
1. **NVIDIA Nemotron 3.5 ASR Streaming 0.6B** (`nvidia/nemotron-3.5-asr-streaming-0.6b` → ONNX INT8 `csukuangfj2/sherpa-onnx-nemotron-3.5-asr-streaming-0.6b-320ms-int8-2026-06-11`)
2. **Qwen3-ASR 0.6B** (`Qwen/Qwen3-ASR-0.6B` → ONNX INT8 `csukuangfj2/sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25`)

所有規格查證均以官方 Model Card、官方程式碼 (`QwenLM/Qwen3-ASR`、`k2-fsa/sherpa-onnx`) 及本專案實測為依據；未於 Android 實機量測之數據均明確標示為「目標」或「尚未驗證」。

---

## 1. 兩模型能力與限制比較表（已查證）

| 查證項目 | NVIDIA Nemotron 3.5 ASR Streaming 0.6B | Qwen3-ASR 0.6B |
| :--- | :--- | :--- |
| **架構** | Cache-Aware FastConformer (24 層) + RNN-T Decoder + Language-ID `prompt_kernel` | Whisper-style Audio Encoder (`conv_frontend` + `encoder`) + Qwen3 LLM Decoder (KV Cache) |
| **INT8 ONNX 模型體積** | **~682 MB** (`encoder.int8.onnx` 657.6 MB + `decoder.int8.onnx` 15.0 MB + `joiner.int8.onnx` 9.5 MB + `tokens.txt` 0.13 MB) | **~992 MB** (`conv_frontend.onnx` 44.1 MB + `encoder.int8.onnx` 182.5 MB + `decoder.int8.onnx` 755.9 MB + `tokenizer/` ~4.5 MB) |
| **官方支援語言數** | **40 個語系**（19 Transcription-ready + 13 Broad-coverage + 8 Adaptation-ready）；詳見 `docs/supported_languages_bcp47.json`。**注意**：ONNX `prompt_dictionary` 含 120 個 slot，其中 80 個為未訓練 legacy slot（例如 `zh-TW` 實測輸出 `---------`），本 SDK 已於載入期嚴格過濾僅開放官方 40 語系。 | **30 種語言**（含 22 種中文方言歸於 `Chinese`），映射到 **34 個標準 BCP-47 標籤**（含 `zh-CN`/`zh-TW` → `Chinese`、`yue-HK`/`zh-HK` → `Cantonese`、`en-US`/`en-GB` → `English`）。 |
| **繁體中文 (`zh-TW`)** | **不支援**（僅支援 `zh-CN`，傳入 `zh-TW` 本 SDK 明確回報 `UNSUPPORTED_LANGUAGE`）。 | **支援輸入與辨識**（映射到 `Chinese`），但輸出預設為簡體漢字（若有繁體需求需搭配 OpenCC 或 LoRA 微調）。 |
| **Auto Language Detection** | **原生支援**（`prompt_index = 101`，輸出附帶 `<xx-XX>` tag）。 | **原生支援**（解碼器自動輸出 `language <Lang><asr_text>`）。 |
| **單一語言指定** | **原生支援**（Encoder `prompt_index` 單一 one-hot 向量）。 | **原生支援**（Decoder 強制前綴 `language <Lang><asr_text>`）。 |
| **多語言白名單（解碼期）** | **原生不支援陣列**；本專案於 `sherpa-onnx` C++ 實作兩種解碼期策略：<br>1. `single_pass`：Auto encoder + RNN-T Joiner **解碼期 Token Logit Mask**（遮蔽非白名單 `<xx-XX>` tag 與跨文字系統 BPE token）。<br>2. `multi_prompt`：單次批次並行 `K` 個允許語系 `prompt_index`，依平均 token log-prob 擇優。 | **原生不支援陣列**；本專案於 `sherpa-onnx` C++ 實作 **解碼期 Constrained Language-Header Trie Masking**（`<asr_text>` 前僅允許白名單語系前綴，單次 forward 零額外延遲）+ `<asr_text>` 後 **跨文字系統 Logit Mask**。 |
| **同句混合語言 (Code-Switching)** | `single_pass` 支援部分混講（如英日混講），但高頻切換短詞易漏；`multi_prompt` 因單流鎖定單語 prompt，混講保留率下降。 | **極強**（LLM Decoder 原生保留中英／日英混講專有名詞，實測 100% 保留 `Docker`/`Kubernetes`/`API`/`Android`/`Gradle`）。 |
| **真 Streaming（Partial / Cache）** | **原生支援**（Cache-Aware FastConformer 保留 `cache_last_channel`/`cache_last_time`，320ms chunk 實測 First Partial P50 **191 ms**）。 | **ONNX Runtime / sherpa-onnx 目前為 Offline（整句解碼）**；官方串流需 vLLM/Transformers 前綴滾動，Android 端若需即時 Partial 需外掛 VAD 分段。 |
| **Hotword / Context Biasing** | **原生解碼器層級 FST Boosting**（`modified_beam_search` + `ContextGraph`，動態 per-stream `CreateStream(hotwords)`；本專案加入 `tokens.txt` SentencePiece 最長匹配分詞器，免外部 `bpe.vocab`）。 | **System Prompt 上下文提示**（`stream->SetOption("hotwords", csv)` 注入 `<|im_start|>system\n`），屬 Prompt Conditioning 而非解碼器 FST 加權；過多 hotword 會佔用 `max_total_len`（預設 512）。 |
| **Android ARM64 Runtime** | ONNX Runtime + 修補版 `sherpa-onnx` C++ / JNI (`arm64-v8a`)，完全離線，CPU NEON INT8。 | ONNX Runtime + 修補版 `sherpa-onnx` C++ / JNI (`arm64-v8a`)，完全離線，CPU NEON INT8。 |

---

## 2. 原生支援、自行修改、無法支援與尚未驗證項目清單

### 原生支援（已查證）
- **Nemotron 3.5**：Cache-aware streaming encoder/decoder cache、單一 `prompt_index` 語言指定、`auto` 語系偵測、`modified_beam_search` + `ContextGraph` 解碼器層級 Hotword 結構。
- **Qwen3-ASR 0.6B**：30 語系自動偵測、單一語言強制前綴、LLM 層級中英／日英混講能力、System Prompt Hotword 提示。

### 本專案自行修改／實作項目（見 `patches/sherpa-onnx-allowlist.patch` 與 `native/`）
1. **Qwen3-ASR 解碼期 Language-Header Trie 約束 + 跨文字系統 Logit Mask**（`offline-recognizer-qwen3-asr-impl.cc`、`language-allowlist-utils.h`）。
2. **Nemotron 3.5 解碼期 Token Masking**（`online-stream.h/.cc`、`online-recognizer-transducer-nemo-impl.h`、`online-transducer-modified-beam-search-nemo-decoder.cc`、`online-transducer-greedy-search-nemo-decoder.cc`）。
3. **Nemotron 3.5 `multi_prompt` 批次並行評分策略** 與 **`tokens.txt` SentencePiece BPE Hotword 分詞器**（`native/src/unified_asr.cc`）。
4. **動態語言能力註冊表 & BCP-47 驗證**（`native/src/language_registry.cc`：過濾 Nemotron 80 個未訓練 legacy prompt slot、拒絕空陣列與不支援語系）。
5. **統一跨模型 C++ API、Android JNI Bridge、Java SDK 與 Android 範例 App**（`native/`、`android/`）。

### 無法原生支援／已知限制
- **Nemotron 3.5 `single_pass` 同拉丁文字系統排除**：白名單為 `["ja-JP", "en-US"]` 時，因 `en-US` 允許拉丁字母，`single_pass` 仍可能將德語／法語轉寫為拉丁文；若需嚴格阻擋德／法語需切換至 `multi_prompt`（代價：RTF +9%，同句混講保留率下降）。
- **Nemotron 3.5 繁體中文 (`zh-TW`)**：官方 checkpoint 未包含 `zh-TW`，如需繁中需以 `zh-CN` + OpenCC 轉換或於 Colab 微調。
- **Qwen3-ASR 0.6B 原生低延遲 Streaming**：`sherpa-onnx` ONNX 路徑僅支援整句解碼；且 byte-level BPE 偶發跨 token UTF-8 組合可能讓極少數非白名單字元通過單 token mask（實測韓文輸入下僅出現 1 字元 `음`）。
- **Qwen3-ASR 0.6B 全靜音邊界**：1.5 秒純靜音在強制單語下偶發輸出 `"system"`，建議前端搭配能量門檻或 Silero VAD 過濾純靜音。

### 尚未驗證項目
- **Android 實機（如 Snapdragon 8 Gen 2/3 或 Dimensity 9xxx ARM64）實測延遲、RTF、Peak RSS、CPU 使用率與長時間連續穩定性**（本機為 macOS Apple M5 Pro，尚未連接實體 Android 手機執行 `adb` 量測）。
- **Android NNAPI / QNN 硬體加速**：目前以跨裝置最穩定的 ONNX Runtime CPU NEON INT8 編譯，NNAPI/QNN 尚未於實機驗證。

---

## 3. 實測數據比較（實測環境：macOS ARM64 Apple M5 Pro, 4 CPU Threads）

> 以下數值均為**實測（macOS ARM64）**，原始 JSON 報告存於 `tests/results/benchmark_summary_all.json`。

| 指標 | Nemotron 3.5 (`single_pass`) | Nemotron 3.5 (`multi_prompt`) | Qwen3-ASR 0.6B (INT8) |
| :--- | :---: | :---: | :---: |
| **模型載入時間 (ms)** | 2,180.2 ms | 2,263.8 ms | 1,639.9 ms |
| **Peak RSS (MB)** | 1,033.2 MB | 1,027.6 MB | 1,541.9 MB |
| **First Partial 延遲 P50 / P95** | **190.7 ms / 537.7 ms** | 195.0 ms / 600.9 ms | 1,343.9 ms / 2,795.9 ms *(Offline)* |
| **Final 延遲 P50 / P95** | 1,482.9 ms / 1,808.1 ms | 1,497.2 ms / 2,462.5 ms | **1,343.9 ms** / 2,795.9 ms |
| **Mean RTF / P95 RTF** | 0.3046 / **0.36** | 0.3329 / 0.44 | **0.2960** / 0.61 |
| **單語 WER/CER（en/ja/zh-CN/de/es/ru）** | **0.00%（全對）** | **0.00%（全對）** | **0.00%（Allowlist 全對）** |
| **單語 `ja-JP` Auto → Allowlist** | 0.00% → 0.00% | 0.00% → 0.00% | **8.33% → 0.00%**（顯著改善） |
| **單語 `ko-KR` CER** | 7.69% | 7.69% | **0.00%** |
| **同句混講保留率 (`cs_ja_en_01` / `cs_en_ja_02`)** | 0% / 100% | 0% / 50% | **100% / 100%** |
| **同句混講保留率 (`cs_zh_en_01` / `cs_zhtw_en_01`)** | 33% / N/A | 0% / N/A | **67% / 100%** |
| **白名單外排除（`[ja-JP, en-US]` 下測 de/fr/ko/ru）** | 韓/俄 100% 排除；德/法拉丁文未排除 | **德/法/韓/俄 100% 排除** | 語系標籤 0% 洩漏；德語於解碼期轉成英語；俄語 0% 西里爾洩漏；韓語僅 1 字元跨 byte 洩漏 |
| **Hotword 命中率（Off → On）** | 0.0% → 14.3% (`score=1.5`) | 0.0% → 14.3% (`score=1.5`) | **0.0% → 42.9%** |
| **Hotword False Positive 率** | **0.0%** | **0.0%** | **0.0%** |
| **動態切換白名單（不重載、無狀態串線）** | 通過 (`ja-JP` → `de-DE` → `*`) | 通過 (`ja-JP` → `de-DE` → `*`) | 通過 (`ja-JP` → `de-DE` → `*`) |
| **空陣列 / 不支援語系錯誤回報** | 通過 (`EMPTY_ALLOWLIST` / `UNSUPPORTED_LANGUAGE`) | 通過 | 通過 |

---

## 4. Android ARM64 實機效能目標（目標值，尚未於實機驗證）

| 指標 | Android 中高階 ARM64 目標（Snapdragon 8 Gen 2/3, 4 threads） | 備註 |
| :--- | :---: | :--- |
| **模型載入時間** | < 3,500 ms | 目標值（尚未驗證） |
| **Peak RSS** | < 1,200 MB (Nemotron 3.5) / < 1,800 MB (Qwen3-ASR) | 目標值（尚未驗證） |
| **First Partial P50 / P95** | < 400 ms / < 800 ms (Nemotron 3.5 Streaming) | 目標值（尚未驗證） |
| **Mean RTF** | < 0.60 (Nemotron 3.5) / < 0.80 (Qwen3-ASR) | 目標值（尚未驗證） |
| **連續執行穩定性** | 連續 500 句 0 Crash、無記憶體洩漏 | 目標值（尚未驗證） |

> 實機驗證方式：將本專案交叉編譯產出的 `build-android-arm64/native/asr_benchmark_cli` 與模型目錄透過 `adb push` 推至 `/data/local/tmp/newasr/`，即可直接執行與 macOS 完全一致的 `--batch-json` Benchmark 並產出 Android 實機實測 JSON。

---

## 5. 選型與後續 Colab GPU 優化建議

- **若產品首要重視「低延遲即時串流 + 較低記憶體（~682 MB 模型 / ~1 GB RAM）」**：選 **Nemotron 3.5 ASR Streaming 0.6B**（搭配 `single_pass` 保留混講，或 `multi_prompt` 嚴格排除同拉丁語系）。若需強化 `zh-TW` 或提高 `NexRetail`/`Qwen` 等短詞 Hotword 命中率，可用 Colab GPU 微調或將 `hotwords_score` 調升至 `2.5–3.0`。
- **若產品首要重視「同句中英／日英混講準確率 + 繁中支援 + 高 Hotword 命中率」**：選 **Qwen3-ASR 0.6B**（搭配前端 Silero VAD 做分段準串流）。若需進一步縮小 Android 體積與記憶體，可用 Colab GPU 進行 Q4/INT4 量化或針對特定語系白名單做 LoRA 微調。

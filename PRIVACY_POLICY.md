# Privacy Policy — Android Nemotron ASR

**Effective Date:** December 31, 2026  
**App Name:** Android Nemotron ASR  
**Package Name:** `com.scsonic.nemotronasr`  
**Developer:** SCSonic  

---

## English

### 1. Overview
**Android Nemotron ASR** (`com.scsonic.nemotronasr`) is a 100% offline, on-device automatic speech recognition (ASR) application built upon a modified NVIDIA Nemotron 3.5 ASR Streaming 0.6B model. Your privacy is fundamental to this application: **all speech processing happens exclusively on your device.**

### 2. Data Collection & Usage
- **No Personal Data Collected:** We do **not** collect, store, sell, or share any personal information, user identifiers, location data, advertising IDs, or usage analytics.
- **No Audio Upload or Cloud Processing:** When you use the microphone to test speech recognition, audio is processed in real time in your device's local memory (RAM) only. Audio is **never** recorded to permanent cloud storage and **never** transmitted over the internet.
- **No Third-Party Tracking:** This app contains **no** third-party advertising SDKs, analytics SDKs, or tracking libraries.

### 3. Permissions
- **Microphone (`android.permission.RECORD_AUDIO`):** Requested solely to capture live speech input when you explicitly press the "Start Microphone Recording" button. Microphone access stops immediately when you press "Stop & Finalize Utterance" or close the app.
- **Internet (`android.permission.INTERNET`):** Used solely on first launch to download the open-weight offline speech recognition model (`evankuo/nemotron-3.5-asr-streaming-multihot-0.6b-int8`) from HuggingFace. No audio, text, or user data is ever transmitted.

### 4. Local Storage
- On first launch, the bundled offline speech recognition model (`nemotron-3.5-multihot-320ms-int8`) is extracted to the app's private internal storage so it can run without internet access. Uninstalling the app removes all associated local files.

### 5. Children's Privacy
- Because this app does not collect or transmit any personal data from any user, it does not knowingly collect personal information from children under 13 (or the applicable age in your jurisdiction).

### 6. Changes to This Policy
- Any future updates to this Privacy Policy will be posted on this page with an updated effective date.

### 7. Contact
- If you have questions about this Privacy Policy, please open an issue in this repository or contact the developer via the Google Play Store developer contact email.

---

## 繁體中文

### 1. 總覽
**Android Nemotron ASR**（套件名稱：`com.scsonic.nemotronasr`）是一款 100% 完全離線、於裝置端執行的語音辨識（ASR）應用程式，基於改版之 NVIDIA Nemotron 3.5 ASR Streaming 0.6B 模型。**所有語音辨識皆僅在您的裝置本機完成。**

### 2. 資料收集與使用
- **不收集任何個人資料**：本應用程式不會收集、儲存、販售或分享任何個人識別資訊、裝置識別碼、位置資訊、廣告 ID 或使用分析數據。
- **不上传任何語音或辨識文字**：當您開啟麥克風進行語音辨識測試時，音訊僅在裝置本機記憶體（RAM）中即時運算，**絕不**上傳至任何伺服器或雲端。
- **無第三方追蹤**：本應用程式不含任何第三方廣告 SDK、分析追蹤套件或資料仲介服務。

### 3. 權限說明
- **麥克風權限（`android.permission.RECORD_AUDIO`）**：僅在您主動點擊「Start Microphone Recording」進行離線語音辨識測試時使用；當您點擊停止或關閉 App 時，麥克風擷取會立即停止。
- **網路權限（`android.permission.INTERNET`）**：僅用於首次啟動時從 HuggingFace 下載離線語音模型檔案（`evankuo/nemotron-3.5-asr-streaming-multihot-0.6b-int8`），絕不傳輸任何錄音、辨識文字或個人資料。

### 4. 本機儲存空間
- 首次啟動時，應用程式會將內附的離線語音模型檔案解壓至 App 私有內部儲存空間以供離線推論使用；解除安裝本應用程式後，所有本機模型檔案將一併清除。

### 5. 兒童隱私權
- 本應用程式不收集或傳輸任何使用者的個人資料，亦不會刻意收集 13 歲以下（或當地法定年齡以下）兒童之個人資訊。

### 6. 隱私權政策修訂
- 若本政策未來有任何更新，將直接公佈於本頁面並更新生效日期。

### 7. 聯絡方式
- 如對本隱私權政策有任何疑問，請透過本 GitHub 專案之 Issues 或 Google Play 商店頁面之開發者聯絡信箱與我們聯繫。

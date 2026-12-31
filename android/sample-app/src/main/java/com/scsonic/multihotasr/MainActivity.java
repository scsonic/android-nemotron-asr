package com.scsonic.multihotasr;

import android.Manifest;
import android.content.pm.PackageManager;
import android.media.AudioFormat;
import android.media.AudioRecord;
import android.media.MediaRecorder;
import android.os.Build;
import android.os.Bundle;
import android.view.View;
import android.widget.EditText;
import android.widget.ProgressBar;
import android.widget.SeekBar;
import android.widget.TextView;
import android.widget.Toast;

import androidx.appcompat.app.AlertDialog;
import androidx.appcompat.app.AppCompatActivity;
import androidx.core.app.ActivityCompat;

import com.google.android.material.bottomnavigation.BottomNavigationView;
import com.google.android.material.button.MaterialButton;
import com.google.android.material.chip.Chip;
import com.google.android.material.chip.ChipGroup;
import com.google.android.material.materialswitch.MaterialSwitch;
import com.newasr.sdk.AllowlistStrategy;
import com.newasr.sdk.AsrConfig;
import com.newasr.sdk.AsrResult;
import com.newasr.sdk.AsrSession;
import com.newasr.sdk.AsrStatus;
import com.newasr.sdk.LanguageCapability;
import com.newasr.sdk.ModelType;
import com.newasr.sdk.OfflineAsrEngine;

import org.json.JSONObject;

import java.io.File;
import java.io.InputStream;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Locale;
import java.util.Set;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.atomic.AtomicBoolean;

/**
 * MultiHot ASR (com.scsonic.multihotasr)
 * Offline Android ARM64 streaming ASR app built on our modified
 * NVIDIA Nemotron 3.5 ASR Streaming 0.6B (128-dim Multi-Hot prompt_mask).
 */
public class MainActivity extends AppCompatActivity {
    private static final int SAMPLE_RATE = 16000;
    private static final int REQ_RECORD_AUDIO = 1001;

    private static final List<String> QUICK_LANGUAGES = Arrays.asList(
            "zh-CN", "en-US", "ja-JP", "de-DE", "fr-FR",
            "ko-KR", "es-ES", "ru-RU", "it-IT", "pt-BR", "vi-VN", "hi-IN"
    );

    private final ExecutorService bgExecutor = Executors.newSingleThreadExecutor();
    private final AtomicBoolean recording = new AtomicBoolean(false);
    private final Set<String> selectedLanguages = new LinkedHashSet<>(Arrays.asList("zh-CN", "en-US", "ja-JP"));
    private boolean autoAllMode = false;
    private final List<String> hotwords = new ArrayList<>(Arrays.asList("NexRetail", "Qwen", "FastConformer"));
    private List<LanguageCapability> allCapabilities = new ArrayList<>();

    private File modelDir;
    private OfflineAsrEngine engine;
    private AsrSession session;

    private String requestedProvider = "cpu";
    private int numThreads = 4;
    private boolean useBeamSearch = true;
    private float hotwordsScore = 1.5f;

    // UI references
    private View studioContainer;
    private View aboutContainer;
    private TextView tvEngineStatus;
    private ProgressBar progressModel;
    private ChipGroup chipGroupBackend;
    private TextView tvThreads;
    private SeekBar seekThreads;
    private MaterialSwitch switchBeamSearch;
    private ChipGroup chipGroupLanguages;
    private TextView tvActiveAllowlist;
    private EditText etHotwordInput;
    private ChipGroup chipGroupHotwords;
    private TextView tvBoostScore;
    private SeekBar seekBoostScore;
    private MaterialButton btnRecordMic;
    private ProgressBar micLevelBar;
    private TextView tvPartialOutput;
    private TextView tvFinalOutput;
    private EditText etReferenceText;
    private TextView tvMetrics;
    private TextView tvAboutDiagnostics;

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        setContentView(R.layout.activity_main);
        bindViews();
        setupNavigation();
        setupHardwareControls();
        setupLanguageControls();
        setupHotwordControls();
        setupAudioControls();

        if (ActivityCompat.checkSelfPermission(this, Manifest.permission.RECORD_AUDIO)
                != PackageManager.PERMISSION_GRANTED) {
            ActivityCompat.requestPermissions(
                    this, new String[]{Manifest.permission.RECORD_AUDIO}, REQ_RECORD_AUDIO);
        }

        extractAndInitEngine();
    }

    private void bindViews() {
        studioContainer = findViewById(R.id.studioContainer);
        aboutContainer = findViewById(R.id.aboutContainer);
        tvEngineStatus = findViewById(R.id.tvEngineStatus);
        progressModel = findViewById(R.id.progressModel);
        chipGroupBackend = findViewById(R.id.chipGroupBackend);
        tvThreads = findViewById(R.id.tvThreads);
        seekThreads = findViewById(R.id.seekThreads);
        switchBeamSearch = findViewById(R.id.switchBeamSearch);
        chipGroupLanguages = findViewById(R.id.chipGroupLanguages);
        tvActiveAllowlist = findViewById(R.id.tvActiveAllowlist);
        etHotwordInput = findViewById(R.id.etHotwordInput);
        chipGroupHotwords = findViewById(R.id.chipGroupHotwords);
        tvBoostScore = findViewById(R.id.tvBoostScore);
        seekBoostScore = findViewById(R.id.seekBoostScore);
        btnRecordMic = findViewById(R.id.btnRecordMic);
        micLevelBar = findViewById(R.id.micLevelBar);
        tvPartialOutput = findViewById(R.id.tvPartialOutput);
        tvFinalOutput = findViewById(R.id.tvFinalOutput);
        etReferenceText = findViewById(R.id.etReferenceText);
        tvMetrics = findViewById(R.id.tvMetrics);
        tvAboutDiagnostics = findViewById(R.id.tvAboutDiagnostics);
    }

    private void setupNavigation() {
        BottomNavigationView bottomNav = findViewById(R.id.bottomNav);
        bottomNav.setOnItemSelectedListener(item -> {
            int id = item.getItemId();
            if (id == R.id.nav_studio) {
                studioContainer.setVisibility(View.VISIBLE);
                aboutContainer.setVisibility(View.GONE);
                return true;
            } else if (id == R.id.nav_about) {
                studioContainer.setVisibility(View.GONE);
                aboutContainer.setVisibility(View.VISIBLE);
                refreshAboutDiagnostics();
                return true;
            }
            return false;
        });
    }

    private void setupHardwareControls() {
        chipGroupBackend.setOnCheckedStateChangeListener((group, checkedIds) -> {
            if (checkedIds.isEmpty()) return;
            int id = checkedIds.get(0);
            if (id == R.id.chipCpu) {
                requestedProvider = "cpu";
            } else if (id == R.id.chipGpu) {
                requestedProvider = "nnapi";
            } else if (id == R.id.chipNpu) {
                requestedProvider = "qnn-htp";
            }
        });

        seekThreads.setOnSeekBarChangeListener(new SeekBar.OnSeekBarChangeListener() {
            @Override
            public void onProgressChanged(SeekBar seekBar, int progress, boolean fromUser) {
                numThreads = progress + 1;
                tvThreads.setText("Threads: " + numThreads);
            }
            @Override public void onStartTrackingTouch(SeekBar seekBar) {}
            @Override public void onStopTrackingTouch(SeekBar seekBar) {}
        });

        switchBeamSearch.setOnCheckedChangeListener((buttonView, isChecked) -> useBeamSearch = isChecked);

        findViewById(R.id.btnReloadEngine).setOnClickListener(v -> {
            if (recording.get()) {
                Toast.makeText(this, "Stop recording before reloading engine", Toast.LENGTH_SHORT).show();
                return;
            }
            reloadEngineAsync();
        });
    }

    private void setupLanguageControls() {
        findViewById(R.id.btnPresetZhEnJa).setOnClickListener(v ->
                setPresetAllowlist(false, Arrays.asList("zh-CN", "en-US", "ja-JP")));
        findViewById(R.id.btnPresetEnFrDe).setOnClickListener(v ->
                setPresetAllowlist(false, Arrays.asList("en-US", "fr-FR", "de-DE")));
        findViewById(R.id.btnPresetOnlyEn).setOnClickListener(v ->
                setPresetAllowlist(false, Arrays.asList("en-US")));
        findViewById(R.id.btnPresetOnlyJa).setOnClickListener(v ->
                setPresetAllowlist(false, Arrays.asList("ja-JP")));
        findViewById(R.id.btnPresetAuto).setOnClickListener(v ->
                setPresetAllowlist(true, new ArrayList<>()));

        findViewById(R.id.btnAllLanguages).setOnClickListener(v -> showAllLanguagesDialog());
        rebuildQuickLanguageChips();
    }

    private void setPresetAllowlist(boolean auto, List<String> langs) {
        autoAllMode = auto;
        selectedLanguages.clear();
        selectedLanguages.addAll(langs);
        rebuildQuickLanguageChips();
        applySessionAllowlistAndHotwords();
    }

    private void rebuildQuickLanguageChips() {
        chipGroupLanguages.removeAllViews();
        for (String bcp47 : QUICK_LANGUAGES) {
            Chip chip = new Chip(this);
            chip.setText(bcp47);
            chip.setCheckable(true);
            chip.setChecked(!autoAllMode && selectedLanguages.contains(bcp47));
            chip.setOnCheckedChangeListener((btn, checked) -> {
                if (checked) {
                    autoAllMode = false;
                    selectedLanguages.add(bcp47);
                } else {
                    selectedLanguages.remove(bcp47);
                    if (selectedLanguages.isEmpty()) {
                        autoAllMode = true;
                    }
                }
                applySessionAllowlistAndHotwords();
            });
            chipGroupLanguages.addView(chip);
        }
        updateAllowlistLabel();
    }

    private void showAllLanguagesDialog() {
        if (allCapabilities.isEmpty()) {
            Toast.makeText(this, "Engine still loading...", Toast.LENGTH_SHORT).show();
            return;
        }
        String[] labels = new String[allCapabilities.size()];
        boolean[] checked = new boolean[allCapabilities.size()];
        for (int i = 0; i < allCapabilities.size(); i++) {
            LanguageCapability c = allCapabilities.get(i);
            labels[i] = c.bcp47 + " (" + c.tier + ")";
            checked[i] = !autoAllMode && selectedLanguages.contains(c.bcp47);
        }
        new AlertDialog.Builder(this)
                .setTitle("Supported Languages (" + allCapabilities.size() + ")")
                .setMultiChoiceItems(labels, checked, (dialog, which, isChecked) -> {
                    String tag = allCapabilities.get(which).bcp47;
                    if (isChecked) {
                        autoAllMode = false;
                        selectedLanguages.add(tag);
                    } else {
                        selectedLanguages.remove(tag);
                    }
                })
                .setPositiveButton("Apply", (d, w) -> {
                    if (selectedLanguages.isEmpty()) autoAllMode = true;
                    rebuildQuickLanguageChips();
                    applySessionAllowlistAndHotwords();
                })
                .setNegativeButton("Cancel", null)
                .show();
    }

    private void setupHotwordControls() {
        rebuildHotwordChips();
        findViewById(R.id.btnAddHotword).setOnClickListener(v -> {
            String hw = etHotwordInput.getText().toString().trim();
            if (hw.isEmpty()) return;
            if (!hotwords.contains(hw)) {
                hotwords.add(hw);
                etHotwordInput.setText("");
                rebuildHotwordChips();
                applySessionAllowlistAndHotwords();
            }
        });
        findViewById(R.id.btnClearHotwords).setOnClickListener(v -> {
            hotwords.clear();
            rebuildHotwordChips();
            applySessionAllowlistAndHotwords();
        });
        seekBoostScore.setOnSeekBarChangeListener(new SeekBar.OnSeekBarChangeListener() {
            @Override
            public void onProgressChanged(SeekBar seekBar, int progress, boolean fromUser) {
                hotwordsScore = 0.5f + (progress * 0.1f);
                tvBoostScore.setText(String.format(Locale.US, "Boost Score: %.1f", hotwordsScore));
            }
            @Override public void onStartTrackingTouch(SeekBar seekBar) {}
            @Override
            public void onStopTrackingTouch(SeekBar seekBar) {
                applySessionAllowlistAndHotwords();
            }
        });
    }

    private void rebuildHotwordChips() {
        chipGroupHotwords.removeAllViews();
        for (String hw : hotwords) {
            Chip chip = new Chip(this);
            chip.setText(hw);
            chip.setCloseIconVisible(true);
            chip.setOnCloseIconClickListener(v -> {
                hotwords.remove(hw);
                rebuildHotwordChips();
                applySessionAllowlistAndHotwords();
            });
            chipGroupHotwords.addView(chip);
        }
    }

    private void setupAudioControls() {
        btnRecordMic.setOnClickListener(v -> toggleRecording());

        findViewById(R.id.btnDemoMoshi).setOnClickListener(v ->
                runDemoAssetWav("demo_wavs/ja_pure_hello.wav", "もしもし、おはようございます。テストです。"));
        findViewById(R.id.btnDemoCamera).setOnClickListener(v ->
                runDemoAssetWav("demo_wavs/ja_camera_hotel.wav", "カメラとホテルのタクシーを予約しました。"));
        findViewById(R.id.btnDemoCodeSwitch).setOnClickListener(v ->
                runDemoAssetWav("demo_wavs/cs_ja_en_01.wav", "今日は Docker と Kubernetes を使って API をデプロイします。"));
    }

    private void extractAndInitEngine() {
        bgExecutor.execute(() -> {
            try {
                modelDir = ModelAssetExtractor.ensureModelReady(this, (pct, msg) ->
                        runOnUiThread(() -> {
                            progressModel.setProgress(pct);
                            tvEngineStatus.setText(msg);
                        }));
                initEngineOnBg();
            } catch (Exception e) {
                runOnUiThread(() -> {
                    progressModel.setVisibility(View.GONE);
                    tvEngineStatus.setText("Model Error: " + e.getMessage());
                });
            }
        });
    }

    private void reloadEngineAsync() {
        if (modelDir == null) return;
        runOnUiThread(() -> {
            progressModel.setVisibility(View.VISIBLE);
            progressModel.setIndeterminate(true);
            tvEngineStatus.setText("Reloading engine (" + requestedProvider.toUpperCase(Locale.US) + ")...");
        });
        bgExecutor.execute(this::initEngineOnBg);
    }

    private void initEngineOnBg() {
        try {
            if (session != null) {
                session.close();
                session = null;
            }
            if (engine != null) {
                engine.close();
                engine = null;
            }
            AsrConfig cfg = new AsrConfig.Builder(ModelType.NEMOTRON_3_5_STREAMING, modelDir.getAbsolutePath())
                    .numThreads(numThreads)
                    .provider(requestedProvider)
                    .decodingMethod(useBeamSearch ? "modified_beam_search" : "greedy_search")
                    .allowlistStrategy(AllowlistStrategy.AUTO_SINGLE_PASS)
                    .hotwordsScore(hotwordsScore)
                    .build();

            engine = new OfflineAsrEngine(cfg);
            session = engine.createSession();
            allCapabilities = engine.getSupportedLanguages();
            applySessionAllowlistAndHotwordsBg();

            String infoJson = engine.getEngineInfoJson();
            JSONObject info = new JSONObject(infoJson);
            double loadMs = info.optDouble("modelLoadTimeMs", 0.0);
            double rssMb = info.optDouble("peakRssMB", 0.0);

            String backendNote = requestedProvider.equals("cpu")
                    ? "CPU (ARM64 NEON)"
                    : (requestedProvider.toUpperCase(Locale.US) + " (auto-fallback CPU if op unsupported)");

            runOnUiThread(() -> {
                progressModel.setIndeterminate(false);
                progressModel.setVisibility(View.GONE);
                tvEngineStatus.setText(String.format(
                        Locale.US,
                        "Ready • %s • %d langs • Load %.0f ms • RSS %.0f MB",
                        backendNote, allCapabilities.size(), loadMs, rssMb));
                refreshAboutDiagnostics();
            });
        } catch (Exception e) {
            runOnUiThread(() -> {
                progressModel.setVisibility(View.GONE);
                tvEngineStatus.setText("Engine init failed: " + e.getMessage());
            });
        }
    }

    private void applySessionAllowlistAndHotwords() {
        updateAllowlistLabel();
        if (session == null) return;
        bgExecutor.execute(this::applySessionAllowlistAndHotwordsBg);
    }

    private void applySessionAllowlistAndHotwordsBg() {
        if (session == null) return;
        AsrStatus st1 = autoAllMode
                ? session.setAllowedLanguages(Arrays.asList("*"))
                : session.setAllowedLanguages(new ArrayList<>(selectedLanguages));
        AsrStatus st2 = session.setHotwords(new ArrayList<>(hotwords), hotwordsScore);
        if (!st1.ok || !st2.ok) {
            runOnUiThread(() -> Toast.makeText(
                    this, "Config error: " + st1 + " / " + st2, Toast.LENGTH_SHORT).show());
        }
    }

    private void updateAllowlistLabel() {
        if (autoAllMode) {
            tvActiveAllowlist.setText("Active Allowlist: [*] Auto (All 40 Languages)");
        } else {
            tvActiveAllowlist.setText("Active Allowlist: " + selectedLanguages + " (Multi-Hot Decode-Time)");
        }
    }

    private void toggleRecording() {
        if (session == null) {
            Toast.makeText(this, "Engine not ready yet", Toast.LENGTH_SHORT).show();
            return;
        }
        if (recording.compareAndSet(false, true)) {
            if (ActivityCompat.checkSelfPermission(this, Manifest.permission.RECORD_AUDIO)
                    != PackageManager.PERMISSION_GRANTED) {
                recording.set(false);
                ActivityCompat.requestPermissions(
                        this, new String[]{Manifest.permission.RECORD_AUDIO}, REQ_RECORD_AUDIO);
                return;
            }
            btnRecordMic.setText("Stop & Finalize Utterance");
            tvPartialOutput.setText("[Partial] Listening...");
            new Thread(this::recordLoop, "asr-mic-loop").start();
        } else {
            recording.set(false);
            btnRecordMic.setText("Start Microphone Recording");
        }
    }

    private void recordLoop() {
        int minBuf = AudioRecord.getMinBufferSize(
                SAMPLE_RATE, AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_16BIT);
        AudioRecord rec = new AudioRecord(
                MediaRecorder.AudioSource.MIC,
                SAMPLE_RATE,
                AudioFormat.CHANNEL_IN_MONO,
                AudioFormat.ENCODING_PCM_16BIT,
                Math.max(minBuf, SAMPLE_RATE / 2));

        short[] pcm16 = new short[2560]; // 160ms chunks
        float[] pcmF = new float[pcm16.length];
        rec.startRecording();

        while (recording.get()) {
            int n = rec.read(pcm16, 0, pcm16.length);
            if (n > 0) {
                double sumSq = 0;
                for (int i = 0; i < n; i++) {
                    float v = pcm16[i] / 32768.0f;
                    pcmF[i] = v;
                    sumSq += v * v;
                }
                int level = (int) Math.min(100, Math.sqrt(sumSq / n) * 300);
                float[] chunk = (n == pcmF.length) ? pcmF : Arrays.copyOf(pcmF, n);
                session.acceptWaveform(SAMPLE_RATE, chunk);
                AsrResult partial = session.getPartialResult();
                runOnUiThread(() -> {
                    micLevelBar.setProgress(level);
                    if (!partial.text.isEmpty()) {
                        tvPartialOutput.setText("[Partial] " + partial.text);
                    }
                });
            }
        }
        rec.stop();
        rec.release();
        AsrResult fin = session.finishUtterance();
        runOnUiThread(() -> {
            micLevelBar.setProgress(0);
            btnRecordMic.setText("Start Microphone Recording");
            displayFinalResult(fin);
        });
    }

    private void runDemoAssetWav(String assetPath, String defaultRef) {
        if (session == null || recording.get()) {
            Toast.makeText(this, "Engine busy or not ready", Toast.LENGTH_SHORT).show();
            return;
        }
        runOnUiThread(() -> {
            tvPartialOutput.setText("[Demo] Streaming " + assetPath + " ...");
            if (etReferenceText.getText().toString().trim().isEmpty()) {
                etReferenceText.setText(defaultRef);
            }
        });
        bgExecutor.execute(() -> {
            try (InputStream is = getAssets().open(assetPath)) {
                byte[] all = is.readAllBytes();
                // Skip standard 44-byte WAV header (or find "data" chunk)
                int dataOffset = 44;
                for (int i = 12; i < Math.min(all.length - 8, 256); i++) {
                    if (all[i] == 'd' && all[i + 1] == 'a' && all[i + 2] == 't' && all[i + 3] == 'a') {
                        dataOffset = i + 8;
                        break;
                    }
                }
                int numSamples = (all.length - dataOffset) / 2;
                float[] samples = new float[numSamples];
                ByteBuffer bb = ByteBuffer.wrap(all, dataOffset, numSamples * 2).order(ByteOrder.LITTLE_ENDIAN);
                for (int i = 0; i < numSamples; i++) {
                    samples[i] = bb.getShort() / 32768.0f;
                }
                int chunk = 2560; // 160ms
                for (int off = 0; off < samples.length; off += chunk) {
                    int n = Math.min(chunk, samples.length - off);
                    session.acceptWaveform(SAMPLE_RATE, Arrays.copyOfRange(samples, off, off + n));
                    AsrResult p = session.getPartialResult();
                    if (!p.text.isEmpty()) {
                        runOnUiThread(() -> tvPartialOutput.setText("[Partial] " + p.text));
                    }
                }
                AsrResult fin = session.finishUtterance();
                runOnUiThread(() -> displayFinalResult(fin));
            } catch (Exception e) {
                runOnUiThread(() -> tvFinalOutput.setText("[Demo Error] " + e.getMessage()));
            }
        });
    }

    private void displayFinalResult(AsrResult res) {
        tvFinalOutput.setText("[Final] " + (res.text.isEmpty() ? "(empty)" : res.text));
        String ref = etReferenceText.getText().toString().trim();
        AccuracyMetrics.EvalResult eval = AccuracyMetrics.evaluate(ref, res.text);
        String accStr = (eval == null)
                ? "N/A (enter ref)"
                : String.format(Locale.US, "%.1f%% (%s=%.1f%%)",
                        eval.accuracyPct, eval.metricName, eval.errorRate * 100.0);

        double rssMb = 0.0;
        try {
            if (engine != null) {
                rssMb = new JSONObject(engine.getEngineInfoJson()).optDouble("peakRssMB", 0.0);
            }
        } catch (Exception ignored) {}

        tvMetrics.setText(String.format(
                Locale.US,
                "First Partial: %.0f ms | Final: %.0f ms | Dur: %.2fs | RTF: %.3f | Peak RSS: %.0f MB | Accuracy: %s",
                res.firstPartialMs, res.finalLatencyMs, res.audioDurationSec, res.rtf, rssMb, accStr));
    }

    private void refreshAboutDiagnostics() {
        StringBuilder sb = new StringBuilder();
        sb.append("Device: ").append(Build.MANUFACTURER).append(" ").append(Build.MODEL)
                .append(" (ABI: ").append(Arrays.toString(Build.SUPPORTED_ABIS)).append(")\n");
        sb.append("Requested Provider: ").append(requestedProvider).append("\n");
        sb.append("Threads: ").append(numThreads).append(" | Beam+Hotwords: ").append(useBeamSearch).append("\n");
        if (engine != null) {
            sb.append("Engine Info: ").append(engine.getEngineInfoJson()).append("\n");
            sb.append("Dynamic Languages Loaded: ").append(allCapabilities.size()).append("\n");
        }
        tvAboutDiagnostics.setText(sb.toString());
    }

    @Override
    protected void onDestroy() {
        recording.set(false);
        bgExecutor.shutdownNow();
        if (session != null) session.close();
        if (engine != null) engine.close();
        super.onDestroy();
    }
}

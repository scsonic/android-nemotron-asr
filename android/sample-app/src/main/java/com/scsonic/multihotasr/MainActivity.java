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

import org.json.JSONArray;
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
import java.util.concurrent.ArrayBlockingQueue;
import java.util.concurrent.BlockingQueue;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicBoolean;

/**
 * Android Nemotron ASR (com.scsonic.nemotronasr) v2.0.0
 * 100% Pure C++ MNN Engine (ZERO ONNXRuntime) with ARMv8.2 FP16+SDOT,
 * Mali-G710 OpenCL GPU, and Vulkan GPU acceleration.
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
    private final AtomicBoolean micBusy = new AtomicBoolean(false);
    private final AtomicBoolean demoBusy = new AtomicBoolean(false);
    private final StringBuilder rollingTranscript = new StringBuilder();
    private final Set<String> selectedLanguages = new LinkedHashSet<>(Arrays.asList("zh-CN", "en-US", "ja-JP"));
    private boolean autoAllMode = false;
    private final List<String> hotwords = new ArrayList<>(Arrays.asList("NexRetail", "Qwen", "FastConformer"));
    private List<String> supportedLocales = new ArrayList<>();

    private File modelDir;
    private volatile long nativeHandle = 0L;

    private int requestedBackend = MnnAsrBridge.BACKEND_CPU;
    private int numThreads = 4;
    private boolean enableVadEndpoint = true;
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

        // Update hardware chip labels for pure C++ MNN backends
        Chip cCpu = findViewById(R.id.chipCpu);
        Chip cGpu = findViewById(R.id.chipGpu);
        Chip cNpu = findViewById(R.id.chipNpu);
        if (cCpu != null) cCpu.setText("CPU (MNN ARM82 FP16)");
        if (cGpu != null) cGpu.setText("GPU (MNN OpenCL)");
        if (cNpu != null) cNpu.setText("GPU (MNN Vulkan)");
        if (switchBeamSearch != null) {
            switchBeamSearch.setText("Auto VAD");
            switchBeamSearch.setChecked(true);
        }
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
                requestedBackend = MnnAsrBridge.BACKEND_CPU;
            } else if (id == R.id.chipGpu) {
                requestedBackend = MnnAsrBridge.BACKEND_OPENCL;
            } else if (id == R.id.chipNpu) {
                requestedBackend = MnnAsrBridge.BACKEND_VULKAN;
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

        switchBeamSearch.setOnCheckedChangeListener((buttonView, isChecked) -> enableVadEndpoint = isChecked);

        findViewById(R.id.btnReloadEngine).setOnClickListener(v -> {
            if (recording.get() || micBusy.get() || demoBusy.get()) {
                Toast.makeText(this, "Stop recording/demo before reloading engine", Toast.LENGTH_SHORT).show();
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
        if (supportedLocales.isEmpty()) {
            Toast.makeText(this, "Engine still loading...", Toast.LENGTH_SHORT).show();
            return;
        }
        String[] labels = supportedLocales.toArray(new String[0]);
        boolean[] checked = new boolean[labels.length];
        for (int i = 0; i < labels.length; i++) {
            checked[i] = !autoAllMode && selectedLanguages.contains(labels[i]);
        }
        new AlertDialog.Builder(this)
                .setTitle("Supported Languages (" + labels.length + ")")
                .setMultiChoiceItems(labels, checked, (dialog, which, isChecked) -> {
                    String tag = labels[which];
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
            @Override public void onStopTrackingTouch(SeekBar seekBar) {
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
            tvEngineStatus.setText("Reloading Pure C++ MNN engine...");
        });
        bgExecutor.execute(this::initEngineOnBg);
    }

    private void initEngineOnBg() {
        try {
            if (nativeHandle != 0L) {
                MnnAsrBridge.nativeDestroy(nativeHandle);
                nativeHandle = 0L;
            }
            String cacheDir = getCacheDir().getAbsolutePath();
            long h = MnnAsrBridge.nativeCreate(
                    modelDir.getAbsolutePath(),
                    ModelAssetExtractor.ENCODER_FILE,
                    cacheDir,
                    requestedBackend,
                    numThreads);
            if (h == 0L) {
                throw new RuntimeException("MnnAsrBridge.nativeCreate returned 0");
            }
            nativeHandle = h;
            applySessionAllowlistAndHotwordsBg();

            String infoJson = MnnAsrBridge.nativeGetInfoJson(h);
            JSONObject info = new JSONObject(infoJson);
            double loadMs = info.optDouble("modelLoadTimeMs", 0.0);
            double rssMb = info.optDouble("peakRssMB", 0.0);
            String activeBackend = info.optString("activeBackend", "MNN");
            JSONArray locs = info.optJSONArray("supportedLocales");
            List<String> parsedLocales = new ArrayList<>();
            if (locs != null) {
                for (int i = 0; i < locs.length(); i++) {
                    parsedLocales.add(locs.optString(i));
                }
            }
            supportedLocales = parsedLocales;

            runOnUiThread(() -> {
                progressModel.setIndeterminate(false);
                progressModel.setVisibility(View.GONE);
                tvEngineStatus.setText(String.format(
                        Locale.US,
                        "Ready • %s • Load %.0f ms • RSS %.0f MB",
                        activeBackend, loadMs, rssMb));
                refreshAboutDiagnostics();
            });
        } catch (Exception e) {
            runOnUiThread(() -> {
                progressModel.setVisibility(View.GONE);
                tvEngineStatus.setText("MNN Init Failed: " + e.getMessage());
            });
        }
    }

    private void applySessionAllowlistAndHotwords() {
        updateAllowlistLabel();
        if (nativeHandle == 0L) return;
        bgExecutor.execute(this::applySessionAllowlistAndHotwordsBg);
    }

    private void applySessionAllowlistAndHotwordsBg() {
        long h = nativeHandle;
        if (h == 0L) return;
        String[] langs = autoAllMode
                ? new String[]{"*"}
                : selectedLanguages.toArray(new String[0]);
        MnnAsrBridge.nativeSetAllowedLanguages(h, langs);
        MnnAsrBridge.nativeSetHotwords(h, hotwords.toArray(new String[0]), hotwordsScore);
    }

    private void updateAllowlistLabel() {
        if (autoAllMode) {
            tvActiveAllowlist.setText("Active Allowlist: [*] Auto (Multi-Hot MNN)");
        } else {
            tvActiveAllowlist.setText("Active Allowlist: " + selectedLanguages + " (Multi-Hot Pure C++ MNN)");
        }
    }

    private void toggleRecording() {
        if (nativeHandle == 0L) {
            Toast.makeText(this, "Engine not ready yet", Toast.LENGTH_SHORT).show();
            return;
        }
        if (demoBusy.get()) {
            Toast.makeText(this, "Wait for Demo WAV to finish", Toast.LENGTH_SHORT).show();
            return;
        }
        if (!recording.get()) {
            if (!micBusy.compareAndSet(false, true)) {
                Toast.makeText(this, "Still finalizing previous utterance...", Toast.LENGTH_SHORT).show();
                return;
            }
            if (ActivityCompat.checkSelfPermission(this, Manifest.permission.RECORD_AUDIO)
                    != PackageManager.PERMISSION_GRANTED) {
                micBusy.set(false);
                ActivityCompat.requestPermissions(
                        this, new String[]{Manifest.permission.RECORD_AUDIO}, REQ_RECORD_AUDIO);
                return;
            }
            recording.set(true);
            rollingTranscript.setLength(0);
            btnRecordMic.setText("Stop & Finalize Utterance");
            tvPartialOutput.setText("[Partial] Listening...");
            new Thread(this::runMicSession, "mnn-mic-session").start();
        } else {
            recording.set(false);
            btnRecordMic.setEnabled(false);
            btnRecordMic.setText("Finalizing...");
        }
    }

    private AudioRecord createAudioRecordSafe() {
        int minBuf = AudioRecord.getMinBufferSize(
                SAMPLE_RATE, AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_16BIT);
        int bufBytes = Math.max(Math.max(minBuf, 4096) * 4, SAMPLE_RATE * 2 * 4);
        int[] sources = {
                MediaRecorder.AudioSource.VOICE_RECOGNITION,
                MediaRecorder.AudioSource.MIC
        };
        for (int src : sources) {
            AudioRecord rec = null;
            try {
                rec = new AudioRecord(
                        src, SAMPLE_RATE, AudioFormat.CHANNEL_IN_MONO,
                        AudioFormat.ENCODING_PCM_16BIT, bufBytes);
                if (rec.getState() == AudioRecord.STATE_INITIALIZED) {
                    return rec;
                }
                rec.release();
            } catch (Exception ignored) {
                if (rec != null) {
                    try { rec.release(); } catch (Exception ignored2) {}
                }
            }
        }
        return null;
    }

    /**
     * Decoupled producer-consumer mic pipeline calling pure C++ MnnAsrBridge.nativeProcessMicPcm16():
     * Zero Java float[] conversions, zero JSON per chunk — RMS, adaptive gain, VAD endpointing,
     * NeMo 128-dim fbank, and MNN FastConformer+RNNT decoding all run natively in C++.
     */
    private void runMicSession() {
        AudioRecord rec = null;
        Thread captureThread = null;
        final BlockingQueue<short[]> pcmQueue = new ArrayBlockingQueue<>(120);
        final AtomicBoolean captureDone = new AtomicBoolean(false);

        try {
            rec = createAudioRecordSafe();
            if (rec == null) {
                runOnUiThread(() -> tvPartialOutput.setText("[Mic Error] Failed to initialize AudioRecord"));
                return;
            }
            final AudioRecord activeRec = rec;
            activeRec.startRecording();
            if (activeRec.getRecordingState() != AudioRecord.RECORDSTATE_RECORDING) {
                runOnUiThread(() -> tvPartialOutput.setText("[Mic Error] AudioRecord failed to start"));
                return;
            }

            captureThread = new Thread(() -> {
                short[] tmp = new short[1600]; // 100ms at 16kHz
                int errs = 0;
                try {
                    while (recording.get()) {
                        int n = activeRec.read(tmp, 0, tmp.length);
                        if (n > 0) {
                            errs = 0;
                            short[] chunk = Arrays.copyOf(tmp, n);
                            if (!pcmQueue.offer(chunk)) {
                                pcmQueue.poll();
                                pcmQueue.offer(chunk);
                            }
                        } else if (n < 0) {
                            if (++errs >= 10) {
                                recording.set(false);
                                break;
                            }
                            try { Thread.sleep(20); } catch (InterruptedException ie) { break; }
                        }
                    }
                } finally {
                    captureDone.set(true);
                }
            }, "mnn-mic-capture");
            captureThread.start();

            final int[] meta = new int[7];
            List<short[]> batch = new ArrayList<>();
            boolean hadAudio = false;
            double lastFirstMs = 0, lastFinalMs = 0, lastDurSec = 0, lastRtf = 0;
            String lastSegText = "";

            while (recording.get() || !captureDone.get() || !pcmQueue.isEmpty()) {
                short[] first = pcmQueue.poll(80, TimeUnit.MILLISECONDS);
                if (first == null) continue;
                batch.clear();
                batch.add(first);
                pcmQueue.drainTo(batch, 8);

                short[] merged;
                if (batch.size() == 1) {
                    merged = first;
                } else {
                    int total = 0;
                    for (short[] b : batch) total += b.length;
                    merged = new short[total];
                    int off = 0;
                    for (short[] b : batch) {
                        System.arraycopy(b, 0, merged, off, b.length);
                        off += b.length;
                    }
                }

                long h = nativeHandle;
                if (h == 0L) break;
                hadAudio = true;
                String text = MnnAsrBridge.nativeProcessMicPcm16(
                        h, merged, merged.length, enableVadEndpoint && recording.get(), meta);
                final int level = meta[0];
                final boolean isFinal = (meta[1] == 1);

                if (isFinal) {
                    lastFirstMs = meta[3];
                    lastFinalMs = meta[4];
                    lastDurSec = meta[5] / 1000.0;
                    lastRtf = meta[6] / 1000.0;
                    lastSegText = text;
                    if (!text.isEmpty()) {
                        if (rollingTranscript.length() > 0) rollingTranscript.append("\n");
                        rollingTranscript.append(text);
                    }
                    final String combined = rollingTranscript.toString();
                    final double f1 = lastFirstMs, f2 = lastFinalMs, d = lastDurSec, r = lastRtf;
                    final String segTxt = lastSegText;
                    runOnUiThread(() -> {
                        micLevelBar.setProgress(level);
                        tvPartialOutput.setText("[Partial] Listening (next sentence)...");
                        displayMetricsAndFinal(combined, segTxt, f1, f2, d, r);
                    });
                } else {
                    final String partialTxt = text;
                    runOnUiThread(() -> {
                        micLevelBar.setProgress(level);
                        if (!partialTxt.isEmpty()) {
                            tvPartialOutput.setText("[Partial] " + partialTxt);
                        }
                    });
                }
            }

            // Final flush on Stop
            long h = nativeHandle;
            if (h != 0L && hadAudio) {
                String finJson = MnnAsrBridge.nativeFinishUtteranceJson(h);
                JSONObject j = new JSONObject(finJson);
                String t = j.optString("text", "");
                if (!t.isEmpty()) {
                    if (rollingTranscript.length() > 0) rollingTranscript.append("\n");
                    rollingTranscript.append(t);
                    lastSegText = t;
                }
                lastFirstMs = j.optDouble("firstPartialMs", lastFirstMs);
                lastFinalMs = j.optDouble("finalLatencyMs", lastFinalMs);
                lastDurSec = j.optDouble("audioDurationSec", lastDurSec);
                lastRtf = j.optDouble("rtf", lastRtf);
            }

            final String finalCombined = rollingTranscript.toString();
            final String segTxt = lastSegText;
            final double f1 = lastFirstMs, f2 = lastFinalMs, d = lastDurSec, r = lastRtf;
            runOnUiThread(() -> {
                tvPartialOutput.setText("[Partial] Waiting for speech...");
                displayMetricsAndFinal(finalCombined, segTxt, f1, f2, d, r);
            });
        } catch (Exception e) {
            runOnUiThread(() -> tvPartialOutput.setText("[Mic Error] " + e.getMessage()));
        } finally {
            recording.set(false);
            if (captureThread != null) {
                try { captureThread.join(1000); } catch (InterruptedException ignored) {}
            }
            if (rec != null) {
                try {
                    if (rec.getRecordingState() == AudioRecord.RECORDSTATE_RECORDING) {
                        rec.stop();
                    }
                } catch (Exception ignored) {}
                try { rec.release(); } catch (Exception ignored) {}
            }
            micBusy.set(false);
            runOnUiThread(() -> {
                micLevelBar.setProgress(0);
                btnRecordMic.setEnabled(true);
                btnRecordMic.setText("Start Microphone Recording");
            });
        }
    }

    private void runDemoAssetWav(String assetPath, String defaultRef) {
        if (nativeHandle == 0L || recording.get() || micBusy.get() || !demoBusy.compareAndSet(false, true)) {
            Toast.makeText(this, "Engine busy or not ready", Toast.LENGTH_SHORT).show();
            return;
        }
        runOnUiThread(() -> {
            btnRecordMic.setEnabled(false);
            tvPartialOutput.setText("[Demo] Streaming " + assetPath + " ...");
            etReferenceText.setText(defaultRef);
        });
        bgExecutor.execute(() -> {
            try (InputStream is = getAssets().open(assetPath)) {
                byte[] all = is.readAllBytes();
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
                long h = nativeHandle;
                MnnAsrBridge.nativeReset(h);
                int chunk = 2560; // 160ms
                for (int off = 0; off < samples.length; off += chunk) {
                    int n = Math.min(chunk, samples.length - off);
                    MnnAsrBridge.nativeAcceptWaveform(h, Arrays.copyOfRange(samples, off, off + n));
                    String p = MnnAsrBridge.nativeGetPartialText(h);
                    if (!p.isEmpty()) {
                        runOnUiThread(() -> tvPartialOutput.setText("[Partial] " + p));
                    }
                }
                JSONObject j = new JSONObject(MnnAsrBridge.nativeFinishUtteranceJson(h));
                String text = j.optString("text", "");
                double f1 = j.optDouble("firstPartialMs", 0.0);
                double f2 = j.optDouble("finalLatencyMs", 0.0);
                double dur = j.optDouble("audioDurationSec", 0.0);
                double rtf = j.optDouble("rtf", 0.0);
                runOnUiThread(() -> displayMetricsAndFinal(text, text, f1, f2, dur, rtf));
            } catch (Exception e) {
                runOnUiThread(() -> tvFinalOutput.setText("[Demo Error] " + e.getMessage()));
            } finally {
                demoBusy.set(false);
                runOnUiThread(() -> btnRecordMic.setEnabled(true));
            }
        });
    }

    private void displayMetricsAndFinal(
            String displayText, String evalText, double firstMs, double finalMs, double durSec, double rtf) {
        String shown = (displayText == null || displayText.isEmpty()) ? "(empty)" : displayText;
        tvFinalOutput.setText("[Final] " + shown);
        String ref = etReferenceText.getText().toString().trim();
        AccuracyMetrics.EvalResult eval = AccuracyMetrics.evaluate(ref, evalText);
        String accStr = (eval == null)
                ? "N/A (enter ref)"
                : String.format(Locale.US, "%.1f%% (%s=%.1f%%)",
                        eval.accuracyPct, eval.metricName, eval.errorRate * 100.0);

        double rssMb = 0.0;
        try {
            if (nativeHandle != 0L) {
                rssMb = new JSONObject(MnnAsrBridge.nativeGetInfoJson(nativeHandle)).optDouble("peakRssMB", 0.0);
            }
        } catch (Exception ignored) {}

        tvMetrics.setText(String.format(
                Locale.US,
                "First Partial: %.0f ms | Final: %.0f ms | Dur: %.2fs | RTF: %.3f | Peak RSS: %.0f MB | Accuracy: %s",
                firstMs, finalMs, durSec, rtf, rssMb, accStr));
    }

    private void refreshAboutDiagnostics() {
        StringBuilder sb = new StringBuilder();
        sb.append("Device: ").append(Build.MANUFACTURER).append(" ").append(Build.MODEL)
                .append(" (ABI: ").append(Arrays.toString(Build.SUPPORTED_ABIS)).append(")\n");
        sb.append("Runtime: 100% Pure C++ MNN (Zero ONNXRuntime) + INT4 HQQ\n");
        sb.append("Threads: ").append(numThreads).append(" | Auto-VAD Endpoint: ").append(enableVadEndpoint).append("\n");
        if (nativeHandle != 0L) {
            sb.append("Engine Info: ").append(MnnAsrBridge.nativeGetInfoJson(nativeHandle)).append("\n");
        }
        tvAboutDiagnostics.setText(sb.toString());
    }

    @Override
    protected void onDestroy() {
        recording.set(false);
        bgExecutor.shutdownNow();
        if (nativeHandle != 0L) {
            MnnAsrBridge.nativeDestroy(nativeHandle);
            nativeHandle = 0L;
        }
        super.onDestroy();
    }
}

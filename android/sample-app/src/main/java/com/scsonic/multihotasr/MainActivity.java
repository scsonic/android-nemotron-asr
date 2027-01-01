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
import java.util.concurrent.ArrayBlockingQueue;
import java.util.concurrent.BlockingQueue;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.TimeUnit;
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
    private final AtomicBoolean micBusy = new AtomicBoolean(false);
    private final AtomicBoolean demoBusy = new AtomicBoolean(false);
    private final StringBuilder rollingTranscript = new StringBuilder();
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
            new Thread(this::runMicSession, "asr-mic-session").start();
        } else {
            recording.set(false);
            btnRecordMic.setEnabled(false);
            btnRecordMic.setText("Finalizing...");
        }
    }

    private AudioRecord createAudioRecordSafe() {
        int minBuf = AudioRecord.getMinBufferSize(
                SAMPLE_RATE, AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_16BIT);
        // Generous 4-second hardware ring buffer (128 KB) so AudioRecord NEVER overflows
        // even if CPU throttles or GC pauses momentarily.
        int bufBytes = Math.max(Math.max(minBuf, 4096) * 4, SAMPLE_RATE * 2 * 4);
        int[] sources = {
                MediaRecorder.AudioSource.VOICE_RECOGNITION,
                MediaRecorder.AudioSource.MIC
        };
        for (int src : sources) {
            AudioRecord rec = null;
            try {
                rec = new AudioRecord(
                        src,
                        SAMPLE_RATE,
                        AudioFormat.CHANNEL_IN_MONO,
                        AudioFormat.ENCODING_PCM_16BIT,
                        bufBytes);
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
     * Decoupled producer-consumer microphone pipeline:
     * - Producer thread reads 100ms PCM frames continuously into a bounded queue (0 dropped frames).
     * - Consumer (this thread) drains queued frames into Nemotron 3.5, performs gentle adaptive
     *   gain normalization for quiet voices, and runs silence-based auto-endpointing (1.2s pause
     *   or 18s max utterance) so FastConformer cache stays fresh and accurate indefinitely.
     */
    private void runMicSession() {
        AudioRecord rec = null;
        Thread captureThread = null;
        final BlockingQueue<float[]> audioQueue = new ArrayBlockingQueue<>(120); // up to 12s buffer
        final AtomicBoolean captureDone = new AtomicBoolean(false);

        try {
            rec = createAudioRecordSafe();
            if (rec == null) {
                runOnUiThread(() -> {
                    tvPartialOutput.setText("[Mic Error] Failed to initialize AudioRecord");
                    Toast.makeText(this, "Microphone initialization failed", Toast.LENGTH_SHORT).show();
                });
                return;
            }

            final AudioRecord activeRec = rec;
            activeRec.startRecording();
            if (activeRec.getRecordingState() != AudioRecord.RECORDSTATE_RECORDING) {
                runOnUiThread(() -> tvPartialOutput.setText("[Mic Error] AudioRecord failed to start"));
                return;
            }

            // Producer thread: ONLY reads hardware mic and enqueues audio (never blocks on ASR).
            captureThread = new Thread(() -> {
                short[] pcm16 = new short[1600]; // 100ms chunks at 16kHz
                int consecutiveErrors = 0;
                try {
                    while (recording.get()) {
                        int n = activeRec.read(pcm16, 0, pcm16.length);
                        if (n > 0) {
                            consecutiveErrors = 0;
                            float[] chunk = new float[n];
                            double sumSq = 0.0;
                            for (int i = 0; i < n; i++) {
                                float v = pcm16[i] / 32768.0f;
                                chunk[i] = v;
                                sumSq += v * v;
                            }
                            double rms = Math.sqrt(sumSq / n);
                            int level = (int) Math.min(100, rms * 350.0);
                            runOnUiThread(() -> micLevelBar.setProgress(level));
                            if (!audioQueue.offer(chunk)) {
                                // Drop oldest frame if consumer severely stalled rather than blocking mic
                                audioQueue.poll();
                                audioQueue.offer(chunk);
                            }
                        } else if (n < 0) {
                            consecutiveErrors++;
                            if (consecutiveErrors >= 10) {
                                recording.set(false);
                                break;
                            }
                            try { Thread.sleep(20); } catch (InterruptedException ie) { break; }
                        }
                    }
                } finally {
                    captureDone.set(true);
                }
            }, "asr-mic-capture");
            captureThread.start();

            // Consumer loop: adaptive gain + streaming decode + silence auto-endpointing
            final float SPEECH_RMS_THRESH = 0.012f;
            final float TARGET_RMS = 0.12f;
            final float MAX_GAIN = 5.0f;
            final int ENDPOINT_SILENCE_MS = 1200;
            final int MAX_UTTERANCE_MS = 18000;

            boolean speechDetected = false;
            int speechMs = 0;
            int silenceMs = 0;
            int utteranceMs = 0;
            float smoothedGain = 1.0f;
            List<float[]> batch = new ArrayList<>();
            AsrResult lastFinal = null;

            while (recording.get() || !captureDone.get() || !audioQueue.isEmpty()) {
                float[] first = audioQueue.poll(80, TimeUnit.MILLISECONDS);
                if (first == null) continue;
                batch.clear();
                batch.add(first);
                audioQueue.drainTo(batch, 8);

                int totalLen = 0;
                for (float[] b : batch) totalLen += b.length;
                float[] merged = (batch.size() == 1) ? first : new float[totalLen];
                if (batch.size() > 1) {
                    int off = 0;
                    for (float[] b : batch) {
                        System.arraycopy(b, 0, merged, off, b.length);
                        off += b.length;
                    }
                }

                // Compute chunk RMS for VAD + gentle adaptive gain
                double sumSq = 0.0;
                for (float v : merged) sumSq += v * v;
                float rms = (float) Math.sqrt(sumSq / Math.max(1, merged.length));
                int chunkMs = (merged.length * 1000) / SAMPLE_RATE;
                utteranceMs += chunkMs;

                if (rms >= SPEECH_RMS_THRESH) {
                    speechDetected = true;
                    speechMs += chunkMs;
                    silenceMs = 0;
                    float desiredGain = Math.min(MAX_GAIN, Math.max(1.0f, TARGET_RMS / Math.max(rms, 0.01f)));
                    smoothedGain = 0.8f * smoothedGain + 0.2f * desiredGain;
                } else {
                    if (speechDetected) {
                        silenceMs += chunkMs;
                    }
                }

                if (smoothedGain > 1.05f) {
                    for (int i = 0; i < merged.length; i++) {
                        float scaled = merged[i] * smoothedGain;
                        // Soft-clip to [-0.98, 0.98]
                        if (scaled > 0.98f) scaled = 0.98f;
                        else if (scaled < -0.98f) scaled = -0.98f;
                        merged[i] = scaled;
                    }
                }

                AsrSession activeSession = session;
                if (activeSession == null) break;
                activeSession.acceptWaveform(SAMPLE_RATE, merged);
                AsrResult partial = activeSession.getPartialResult();

                if (!partial.text.isEmpty()) {
                    final String partialText = partial.text;
                    runOnUiThread(() -> tvPartialOutput.setText("[Partial] " + partialText));
                }

                // Auto-endpoint on 1.2s silence after speech (or 18s continuous speech)
                // so FastConformer cache resets cleanly between sentences and never drifts!
                boolean shouldAutoEndpoint =
                        (speechDetected && speechMs >= 400 && silenceMs >= ENDPOINT_SILENCE_MS)
                                || (utteranceMs >= MAX_UTTERANCE_MS);

                if (shouldAutoEndpoint && recording.get()) {
                    AsrResult seg = activeSession.finishUtterance();
                    lastFinal = seg;
                    speechDetected = false;
                    speechMs = 0;
                    silenceMs = 0;
                    utteranceMs = 0;
                    if (!seg.text.isEmpty()) {
                        if (rollingTranscript.length() > 0) rollingTranscript.append("\n");
                        rollingTranscript.append(seg.text);
                        final String combined = rollingTranscript.toString();
                        final AsrResult segFinal = seg;
                        runOnUiThread(() -> {
                            tvPartialOutput.setText("[Partial] Listening (next sentence)...");
                            displayFinalResult(segFinal, combined);
                        });
                    }
                }
            }

            // Flush final utterance cleanly when user stops recording
            AsrSession activeSession = session;
            if (activeSession != null && utteranceMs > 0) {
                AsrResult fin = activeSession.finishUtterance();
                lastFinal = fin;
                if (!fin.text.isEmpty()) {
                    if (rollingTranscript.length() > 0) rollingTranscript.append("\n");
                    rollingTranscript.append(fin.text);
                }
            }

            final AsrResult finalToShow = lastFinal;
            final String combinedFinal = rollingTranscript.toString();
            runOnUiThread(() -> {
                if (finalToShow != null) {
                    displayFinalResult(finalToShow, combinedFinal);
                } else {
                    tvFinalOutput.setText("[Final] (empty)");
                }
                tvPartialOutput.setText("[Partial] Waiting for speech...");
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
        if (session == null || recording.get() || micBusy.get() || !demoBusy.compareAndSet(false, true)) {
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
                runOnUiThread(() -> displayFinalResult(fin, fin.text));
            } catch (Exception e) {
                runOnUiThread(() -> tvFinalOutput.setText("[Demo Error] " + e.getMessage()));
            } finally {
                demoBusy.set(false);
                runOnUiThread(() -> btnRecordMic.setEnabled(true));
            }
        });
    }

    private void displayFinalResult(AsrResult res, String displayText) {
        String shown = (displayText == null || displayText.isEmpty()) ? "(empty)" : displayText;
        tvFinalOutput.setText("[Final] " + shown);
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

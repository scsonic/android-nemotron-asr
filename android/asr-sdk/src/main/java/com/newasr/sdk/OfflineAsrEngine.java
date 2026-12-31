package com.newasr.sdk;

import org.json.JSONArray;
import org.json.JSONException;
import org.json.JSONObject;

import java.io.Closeable;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;

/**
 * Unified offline Android ARM64 ASR engine supporting both
 * NVIDIA Nemotron 3.5 ASR Streaming 0.6B and Qwen3-ASR 0.6B.
 */
public final class OfflineAsrEngine implements Closeable {
    private long nativeHandle;
    private final AsrConfig config;
    private final List<LanguageCapability> supportedLanguages;

    public OfflineAsrEngine(AsrConfig config) {
        this.config = config;
        this.nativeHandle = NativeAsrBridge.nativeCreateEngine(
                config.modelType.getNativeId(),
                config.modelDir,
                config.numThreads,
                config.provider,
                config.decodingMethod,
                config.allowlistStrategy.getNativeId(),
                config.hotwordsScore);
        if (this.nativeHandle == 0L) {
            throw new IllegalStateException(
                    "Failed to initialize OfflineAsrEngine for " + config.modelType
                            + " from " + config.modelDir);
        }
        this.supportedLanguages = parseSupportedLanguages(
                NativeAsrBridge.nativeGetSupportedLanguagesJson(this.nativeHandle));
    }

    /**
     * Dynamically discovered language capabilities for the loaded model.
     */
    public List<LanguageCapability> getSupportedLanguages() {
        return supportedLanguages;
    }

    public ModelType getModelType() {
        return config.modelType;
    }

    public String getEngineInfoJson() {
        ensureOpen();
        return NativeAsrBridge.nativeGetEngineInfoJson(nativeHandle);
    }

    public AsrSession createSession() {
        ensureOpen();
        long sessionHandle = NativeAsrBridge.nativeCreateSession(nativeHandle);
        if (sessionHandle == 0L) {
            throw new IllegalStateException("Failed to create AsrSession");
        }
        return new AsrSession(sessionHandle);
    }

    @Override
    public synchronized void close() {
        if (nativeHandle != 0L) {
            NativeAsrBridge.nativeDestroyEngine(nativeHandle);
            nativeHandle = 0L;
        }
    }

    private void ensureOpen() {
        if (nativeHandle == 0L) {
            throw new IllegalStateException("OfflineAsrEngine is already closed");
        }
    }

    private static List<LanguageCapability> parseSupportedLanguages(String json) {
        List<LanguageCapability> out = new ArrayList<>();
        try {
            JSONArray arr = new JSONArray(json);
            for (int i = 0; i < arr.length(); i++) {
                JSONObject o = arr.getJSONObject(i);
                out.add(new LanguageCapability(
                        o.optString("bcp47"),
                        o.optString("modelCode"),
                        o.optString("displayName"),
                        o.optString("tier")));
            }
        } catch (JSONException e) {
            throw new IllegalStateException("Malformed supported languages JSON", e);
        }
        return Collections.unmodifiableList(out);
    }
}

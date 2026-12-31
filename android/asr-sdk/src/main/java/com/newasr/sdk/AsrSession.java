package com.newasr.sdk;

import org.json.JSONException;
import org.json.JSONObject;

import java.io.Closeable;
import java.util.List;

/**
 * Stateful offline ASR recognition session with dynamic decode-time Language Allowlist
 * and Hotword biasing. Updates take effect cleanly at utterance boundaries without
 * reloading the model.
 */
public final class AsrSession implements Closeable {
    private long nativeHandle;

    AsrSession(long nativeHandle) {
        this.nativeHandle = nativeHandle;
    }

    public AsrStatus setAllowedLanguages(List<String> bcp47Languages) {
        ensureOpen();
        if (bcp47Languages == null) {
            return new AsrStatus(false, "EMPTY_ALLOWLIST", "Allowed language list cannot be null");
        }
        String[] arr = bcp47Languages.toArray(new String[0]);
        return parseStatus(NativeAsrBridge.nativeSetAllowedLanguages(nativeHandle, arr));
    }

    public AsrStatus clearAllowedLanguages() {
        ensureOpen();
        return parseStatus(NativeAsrBridge.nativeClearAllowedLanguages(nativeHandle));
    }

    public AsrStatus setHotwords(List<String> hotwords) {
        return setHotwords(hotwords, 1.5f);
    }

    public AsrStatus setHotwords(List<String> hotwords, float boostScore) {
        ensureOpen();
        String[] arr = hotwords == null ? new String[0] : hotwords.toArray(new String[0]);
        return parseStatus(NativeAsrBridge.nativeSetHotwords(nativeHandle, arr, boostScore));
    }

    public AsrStatus addHotword(String hotword) {
        ensureOpen();
        return parseStatus(NativeAsrBridge.nativeAddHotword(nativeHandle, hotword));
    }

    public AsrStatus removeHotword(String hotword) {
        ensureOpen();
        return parseStatus(NativeAsrBridge.nativeRemoveHotword(nativeHandle, hotword));
    }

    public AsrStatus clearHotwords() {
        ensureOpen();
        return parseStatus(NativeAsrBridge.nativeClearHotwords(nativeHandle));
    }

    public void acceptWaveform(int sampleRate, float[] samples) {
        ensureOpen();
        if (samples == null || samples.length == 0) return;
        NativeAsrBridge.nativeAcceptWaveform(nativeHandle, sampleRate, samples);
    }

    public AsrResult getPartialResult() {
        ensureOpen();
        return parseResult(NativeAsrBridge.nativeGetPartialResultJson(nativeHandle));
    }

    public AsrResult finishUtterance() {
        ensureOpen();
        return parseResult(NativeAsrBridge.nativeFinishUtteranceJson(nativeHandle));
    }

    public void resetUtterance() {
        ensureOpen();
        NativeAsrBridge.nativeResetUtterance(nativeHandle);
    }

    @Override
    public synchronized void close() {
        if (nativeHandle != 0L) {
            NativeAsrBridge.nativeDestroySession(nativeHandle);
            nativeHandle = 0L;
        }
    }

    private void ensureOpen() {
        if (nativeHandle == 0L) {
            throw new IllegalStateException("AsrSession is already closed");
        }
    }

    private static AsrStatus parseStatus(String json) {
        try {
            JSONObject o = new JSONObject(json);
            return new AsrStatus(
                    o.optBoolean("ok", false),
                    o.optString("errorCode", "UNKNOWN"),
                    o.optString("message", ""));
        } catch (JSONException e) {
            return new AsrStatus(false, "PARSE_ERROR", e.getMessage());
        }
    }

    private static AsrResult parseResult(String json) {
        try {
            JSONObject o = new JSONObject(json);
            return new AsrResult(
                    o.optString("text", ""),
                    o.optString("detectedLanguageBcp47", ""),
                    o.optString("detectedLanguageRaw", ""),
                    o.optBoolean("isFinal", false),
                    o.optDouble("firstPartialMs", 0.0),
                    o.optDouble("finalLatencyMs", 0.0),
                    o.optDouble("audioDurationSec", 0.0),
                    o.optDouble("rtf", 0.0));
        } catch (JSONException e) {
            return new AsrResult("", "", "", false, 0, 0, 0, 0);
        }
    }
}

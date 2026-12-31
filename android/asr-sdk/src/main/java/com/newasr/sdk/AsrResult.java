package com.newasr.sdk;

public final class AsrResult {
    public final String text;
    public final String detectedLanguageBcp47;
    public final String detectedLanguageRaw;
    public final boolean isFinal;
    public final double firstPartialMs;
    public final double finalLatencyMs;
    public final double audioDurationSec;
    public final double rtf;

    public AsrResult(
            String text,
            String detectedLanguageBcp47,
            String detectedLanguageRaw,
            boolean isFinal,
            double firstPartialMs,
            double finalLatencyMs,
            double audioDurationSec,
            double rtf) {
        this.text = text;
        this.detectedLanguageBcp47 = detectedLanguageBcp47;
        this.detectedLanguageRaw = detectedLanguageRaw;
        this.isFinal = isFinal;
        this.firstPartialMs = firstPartialMs;
        this.finalLatencyMs = finalLatencyMs;
        this.audioDurationSec = audioDurationSec;
        this.rtf = rtf;
    }

    @Override
    public String toString() {
        return "AsrResult{text='" + text + "', lang='" + detectedLanguageBcp47
                + "', final=" + isFinal + ", rtf=" + String.format("%.3f", rtf) + "}";
    }
}

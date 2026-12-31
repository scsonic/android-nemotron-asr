package com.newasr.sdk;

final class NativeAsrBridge {
    static {
        try {
            System.loadLibrary("onnxruntime");
        } catch (UnsatisfiedLinkError ignored) {
            // Statically linked into libunified_asr_jni.so
        }
        System.loadLibrary("unified_asr_jni");
    }

    static native long nativeCreateEngine(
            int modelType,
            String modelDir,
            int numThreads,
            String provider,
            String decodingMethod,
            int allowlistStrategy,
            float hotwordsScore);

    static native void nativeDestroyEngine(long engineHandle);

    static native String nativeGetSupportedLanguagesJson(long engineHandle);

    static native String nativeGetEngineInfoJson(long engineHandle);

    static native long nativeCreateSession(long engineHandle);

    static native void nativeDestroySession(long sessionHandle);

    static native String nativeSetAllowedLanguages(long sessionHandle, String[] langs);

    static native String nativeClearAllowedLanguages(long sessionHandle);

    static native String nativeSetHotwords(long sessionHandle, String[] hotwords, float boostScore);

    static native String nativeAddHotword(long sessionHandle, String hotword);

    static native String nativeRemoveHotword(long sessionHandle, String hotword);

    static native String nativeClearHotwords(long sessionHandle);

    static native void nativeAcceptWaveform(long sessionHandle, int sampleRate, float[] samples);

    static native String nativeGetPartialResultJson(long sessionHandle);

    static native String nativeFinishUtteranceJson(long sessionHandle);

    static native void nativeResetUtterance(long sessionHandle);
}

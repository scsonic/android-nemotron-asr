package com.scsonic.multihotasr;

/**
 * Pure C++ MNN JNI bridge (ZERO ONNXRuntime).
 * Supports ARMv8.2 FP16+SDOT CPU, Mali-G710 OpenCL GPU, and Vulkan GPU.
 */
public final class MnnAsrBridge {
    public static final int BACKEND_CPU = 0;
    public static final int BACKEND_OPENCL = 1;
    public static final int BACKEND_VULKAN = 2;
    public static final int BACKEND_QNN_HTP = 3;

    static {
        System.loadLibrary("MNN");
        System.loadLibrary("MNN_Express");
        System.loadLibrary("mnn_asr_jni");
    }

    public static native long nativeCreate(
            String modelDir, String encoderFile, String cacheDir, int backendId, int numThreads);

    public static native void nativeDestroy(long handle);

    public static native void nativeSetAllowedLanguages(long handle, String[] langs);

    public static native void nativeSetHotwords(long handle, String[] hotwords, float score);

    public static native void nativeReset(long handle);

    public static native void nativeAcceptWaveform(long handle, float[] samples);

    public static native String nativeGetPartialText(long handle);

    public static native String nativeFinishUtteranceJson(long handle);

    /**
     * All-in-C++ PCM16 microphone processor (zero Java float[] / JSON overhead).
     * outMeta[7] = {micLevel, isFinal, autoEndpointed, firstPartialMs, finalLatencyMs, durMs, rtfMilli}
     */
    public static native String nativeProcessMicPcm16(
            long handle, short[] pcm16, int count, boolean enableVad, int[] outMeta);

    public static native String nativeGetInfoJson(long handle);
}

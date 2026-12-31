package com.newasr.sdk;

public enum ModelType {
    NEMOTRON_3_5_STREAMING(0),
    QWEN3_ASR_0_6B(1);

    private final int nativeId;

    ModelType(int nativeId) {
        this.nativeId = nativeId;
    }

    public int getNativeId() {
        return nativeId;
    }
}

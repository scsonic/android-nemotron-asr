package com.newasr.sdk;

public enum AllowlistStrategy {
    AUTO_SINGLE_PASS(0),
    MULTI_PROMPT_SCORING(1);

    private final int nativeId;

    AllowlistStrategy(int nativeId) {
        this.nativeId = nativeId;
    }

    public int getNativeId() {
        return nativeId;
    }
}

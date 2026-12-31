package com.newasr.sdk;

public final class AsrStatus {
    public final boolean ok;
    public final String errorCode;
    public final String message;

    public AsrStatus(boolean ok, String errorCode, String message) {
        this.ok = ok;
        this.errorCode = errorCode;
        this.message = message;
    }

    public void throwIfError() {
        if (!ok) {
            throw new IllegalArgumentException("[" + errorCode + "] " + message);
        }
    }

    @Override
    public String toString() {
        return ok ? "OK" : ("ERROR[" + errorCode + "]: " + message);
    }
}

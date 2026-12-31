package com.newasr.sdk;

public final class LanguageCapability {
    public final String bcp47;
    public final String modelCode;
    public final String displayName;
    public final String tier;

    public LanguageCapability(String bcp47, String modelCode, String displayName, String tier) {
        this.bcp47 = bcp47;
        this.modelCode = modelCode;
        this.displayName = displayName;
        this.tier = tier;
    }

    @Override
    public String toString() {
        return bcp47 + " (" + modelCode + ", " + tier + ")";
    }
}

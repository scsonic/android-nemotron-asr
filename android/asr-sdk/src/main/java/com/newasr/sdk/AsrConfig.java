package com.newasr.sdk;

public final class AsrConfig {
    public final ModelType modelType;
    public final String modelDir;
    public final int numThreads;
    public final String provider;
    public final String decodingMethod;
    public final AllowlistStrategy allowlistStrategy;
    public final float hotwordsScore;

    private AsrConfig(Builder b) {
        this.modelType = b.modelType;
        this.modelDir = b.modelDir;
        this.numThreads = b.numThreads;
        this.provider = b.provider;
        this.decodingMethod = b.decodingMethod;
        this.allowlistStrategy = b.allowlistStrategy;
        this.hotwordsScore = b.hotwordsScore;
    }

    public static class Builder {
        private final ModelType modelType;
        private final String modelDir;
        private int numThreads = 4;
        private String provider = "cpu";
        private String decodingMethod = "modified_beam_search";
        private AllowlistStrategy allowlistStrategy = AllowlistStrategy.AUTO_SINGLE_PASS;
        private float hotwordsScore = 1.5f;

        public Builder(ModelType modelType, String modelDir) {
            this.modelType = modelType;
            this.modelDir = modelDir;
        }

        public Builder numThreads(int numThreads) {
            this.numThreads = numThreads;
            return this;
        }

        /** Execution provider: "cpu" (default) or "qnn" (Qualcomm Hexagon HTP NPU). */
        public Builder provider(String provider) {
            this.provider = provider;
            return this;
        }

        public Builder decodingMethod(String decodingMethod) {
            this.decodingMethod = decodingMethod;
            return this;
        }

        public Builder allowlistStrategy(AllowlistStrategy strategy) {
            this.allowlistStrategy = strategy;
            return this;
        }

        public Builder hotwordsScore(float score) {
            this.hotwordsScore = score;
            return this;
        }

        public AsrConfig build() {
            return new AsrConfig(this);
        }
    }
}

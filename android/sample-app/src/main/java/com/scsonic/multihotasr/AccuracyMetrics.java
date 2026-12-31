package com.scsonic.multihotasr;

import java.text.Normalizer;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;

/**
 * Computes WER (for space-delimited scripts) or CER (for CJK/Japanese/Korean)
 * and overall Accuracy % in real time on device.
 */
public final class AccuracyMetrics {

    public static final class EvalResult {
        public final String metricName; // "WER" or "CER"
        public final double errorRate;  // 0.0 .. 1.0+
        public final double accuracyPct; // 0.0 .. 100.0

        public EvalResult(String metricName, double errorRate) {
            this.metricName = metricName;
            this.errorRate = errorRate;
            this.accuracyPct = Math.max(0.0, (1.0 - errorRate) * 100.0);
        }
    }

    public static EvalResult evaluate(String reference, String hypothesis) {
        if (reference == null || reference.trim().isEmpty()) {
            return null;
        }
        String hyp = hypothesis == null ? "" : hypothesis;
        boolean useCer = containsCjk(reference) || containsCjk(hyp);
        String refNorm = normalize(reference, useCer);
        String hypNorm = normalize(hyp, useCer);

        List<String> rSeq = tokenize(refNorm, useCer);
        List<String> hSeq = tokenize(hypNorm, useCer);
        if (rSeq.isEmpty()) {
            return new EvalResult(useCer ? "CER" : "WER", hSeq.isEmpty() ? 0.0 : 1.0);
        }
        int dist = levenshtein(rSeq, hSeq);
        return new EvalResult(useCer ? "CER" : "WER", (double) dist / rSeq.size());
    }

    private static boolean containsCjk(String s) {
        for (int i = 0; i < s.length(); i++) {
            char c = s.charAt(i);
            if ((c >= 0x3040 && c <= 0x30FF)
                    || (c >= 0x4E00 && c <= 0x9FFF)
                    || (c >= 0xAC00 && c <= 0xD7AF)) {
                return true;
            }
        }
        return false;
    }

    private static String normalize(String s, boolean cjk) {
        String n = Normalizer.normalize(s, Normalizer.Form.NFKC).toLowerCase(Locale.ROOT);
        n = n.replaceAll("[\\p{Punct}\\p{IsPunctuation}]+", " ");
        return cjk ? n.replaceAll("\\s+", "") : n.replaceAll("\\s+", " ").trim();
    }

    private static List<String> tokenize(String norm, boolean cjk) {
        List<String> out = new ArrayList<>();
        if (norm.isEmpty()) return out;
        if (cjk) {
            for (int i = 0; i < norm.length(); i++) {
                out.add(String.valueOf(norm.charAt(i)));
            }
        } else {
            for (String w : norm.split(" ")) {
                if (!w.isEmpty()) out.add(w);
            }
        }
        return out;
    }

    private static int levenshtein(List<String> a, List<String> b) {
        int m = a.size();
        int n = b.size();
        int[] dp = new int[n + 1];
        for (int j = 0; j <= n; j++) dp[j] = j;
        for (int i = 1; i <= m; i++) {
            int prev = dp[0];
            dp[0] = i;
            for (int j = 1; j <= n; j++) {
                int tmp = dp[j];
                int cost = a.get(i - 1).equals(b.get(j - 1)) ? 0 : 1;
                dp[j] = Math.min(Math.min(dp[j] + 1, dp[j - 1] + 1), prev + cost);
                prev = tmp;
            }
        }
        return dp[n];
    }
}

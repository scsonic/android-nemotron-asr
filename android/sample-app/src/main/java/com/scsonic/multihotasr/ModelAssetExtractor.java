package com.scsonic.multihotasr;

import android.content.Context;
import android.content.res.AssetManager;

import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;

/**
 * Resolves the Multi-Hot Nemotron 3.5 INT8 ONNX model directory.
 * Checks fast sideload path first, then extracts bundled Play Asset Delivery
 * (`model_pack` install-time asset pack) files into app internal storage once.
 */
public final class ModelAssetExtractor {
    public static final String MODEL_SUBDIR = "nemotron-3.5-multihot-320ms-int8";
    private static final String[] REQUIRED_FILES = {
            "encoder.int8.onnx",
            "decoder.int8.onnx",
            "joiner.int8.onnx",
            "tokens.txt"
    };

    public interface ProgressListener {
        void onProgress(int pct, String message);
    }

    public static File ensureModelReady(Context ctx, ProgressListener listener) throws IOException {
        // 1. Check external sideload path (for fast adb testing)
        File extDir = new File(ctx.getExternalFilesDir(null), "models/" + MODEL_SUBDIR);
        if (hasAllFiles(extDir)) {
            if (listener != null) listener.onProgress(100, "Using external model directory");
            return extDir;
        }

        // 2. Check already-extracted internal directory
        File internalDir = new File(ctx.getFilesDir(), "models/" + MODEL_SUBDIR);
        if (hasAllFiles(internalDir)) {
            if (listener != null) listener.onProgress(100, "Model ready in internal storage");
            return internalDir;
        }

        // 3. Extract from APK / Play Asset Delivery install-time AssetManager
        if (!internalDir.exists() && !internalDir.mkdirs()) {
            throw new IOException("Failed to create model dir: " + internalDir);
        }

        AssetManager am = ctx.getAssets();
        byte[] buf = new byte[256 * 1024];
        for (int idx = 0; idx < REQUIRED_FILES.length; idx++) {
            String fname = REQUIRED_FILES[idx];
            String assetPath = MODEL_SUBDIR + "/" + fname;
            File outFile = new File(internalDir, fname);
            File tmpFile = new File(internalDir, fname + ".tmp");
            if (outFile.exists() && outFile.length() > 0) {
                continue;
            }
            if (listener != null) {
                int basePct = (idx * 100) / REQUIRED_FILES.length;
                listener.onProgress(basePct, "Extracting " + fname + " (" + (idx + 1) + "/" + REQUIRED_FILES.length + ")...");
            }
            try (InputStream in = am.open(assetPath);
                 OutputStream out = new FileOutputStream(tmpFile)) {
                long copied = 0;
                int n;
                while ((n = in.read(buf)) != -1) {
                    out.write(buf, 0, n);
                    copied += n;
                    if (listener != null && (copied % (16L * 1024 * 1024) < buf.length)) {
                        int pct = Math.min(99, (int) ((idx * 25) + Math.min(24, copied / (28L * 1024 * 1024))));
                        listener.onProgress(pct, "Extracting " + fname + " (" + (copied / (1024 * 1024)) + " MB)...");
                    }
                }
            }
            if (!tmpFile.renameTo(outFile)) {
                throw new IOException("Failed to finalize extracted file: " + outFile);
            }
        }
        if (listener != null) listener.onProgress(100, "Model extraction complete");
        return internalDir;
    }

    private static boolean hasAllFiles(File dir) {
        if (!dir.isDirectory()) return false;
        for (String f : REQUIRED_FILES) {
            File p = new File(dir, f);
            if (!p.isFile() || p.length() == 0) return false;
        }
        return true;
    }
}

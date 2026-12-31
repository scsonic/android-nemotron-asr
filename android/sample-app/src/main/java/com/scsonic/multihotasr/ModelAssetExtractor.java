package com.scsonic.multihotasr;

import android.content.Context;

import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.net.HttpURLConnection;
import java.net.URL;

/**
 * Resolves the Multi-Hot Nemotron 3.5 INT8 ONNX model directory.
 * 1. Uses pre-installed external sideload directory if present (zero download).
 * 2. Uses already-downloaded internal app storage if present.
 * 3. Otherwise downloads the 4 INT8 ONNX files from HuggingFace with live progress.
 */
public final class ModelAssetExtractor {
    public static final String MODEL_SUBDIR = "nemotron-3.5-multihot-320ms-int8";
    public static final String HF_BASE_URL =
            "https://huggingface.co/evankuo/nemotron-3.5-asr-streaming-multihot-0.6b-int8/resolve/main/";

    private static final String[] REQUIRED_FILES = {
            "tokens.txt",
            "joiner.int8.onnx",
            "decoder.int8.onnx",
            "encoder.int8.onnx"
    };

    private static final long TOTAL_EXPECTED_BYTES = 682_185_633L;

    public interface ProgressListener {
        void onProgress(int pct, String message);
    }

    public static File ensureModelReady(Context ctx, ProgressListener listener) throws IOException {
        // 1. Check external sideload path (e.g. adb push on Pixel 7)
        File extDir = new File(ctx.getExternalFilesDir(null), "models/" + MODEL_SUBDIR);
        if (hasAllFiles(extDir)) {
            if (listener != null) listener.onProgress(100, "Using local model directory");
            return extDir;
        }

        // 2. Check already-downloaded internal directory
        File internalDir = new File(ctx.getFilesDir(), "models/" + MODEL_SUBDIR);
        if (hasAllFiles(internalDir)) {
            if (listener != null) listener.onProgress(100, "Model ready in internal storage");
            return internalDir;
        }

        // 3. Download from HuggingFace
        if (!internalDir.exists() && !internalDir.mkdirs()) {
            throw new IOException("Failed to create model dir: " + internalDir);
        }

        long completedBytes = 0;
        for (String f : REQUIRED_FILES) {
            File p = new File(internalDir, f);
            if (p.isFile() && p.length() > 0) {
                completedBytes += p.length();
            }
        }

        byte[] buf = new byte[256 * 1024];
        for (int idx = 0; idx < REQUIRED_FILES.length; idx++) {
            String fname = REQUIRED_FILES[idx];
            File outFile = new File(internalDir, fname);
            if (outFile.isFile() && outFile.length() > 0) {
                continue;
            }
            File tmpFile = new File(internalDir, fname + ".tmp");
            String urlStr = HF_BASE_URL + fname;
            if (listener != null) {
                int pct = (int) Math.min(99, (completedBytes * 100L) / TOTAL_EXPECTED_BYTES);
                listener.onProgress(pct, "Downloading " + fname + " (" + (idx + 1) + "/" + REQUIRED_FILES.length + ")...");
            }

            HttpURLConnection conn = openWithRedirects(urlStr);
            try (InputStream in = conn.getInputStream();
                 OutputStream out = new FileOutputStream(tmpFile)) {
                int n;
                long lastReport = completedBytes;
                while ((n = in.read(buf)) != -1) {
                    out.write(buf, 0, n);
                    completedBytes += n;
                    if (listener != null && (completedBytes - lastReport) >= 4L * 1024 * 1024) {
                        lastReport = completedBytes;
                        int pct = (int) Math.min(99, (completedBytes * 100L) / TOTAL_EXPECTED_BYTES);
                        long mbDone = completedBytes / (1024 * 1024);
                        long mbTotal = TOTAL_EXPECTED_BYTES / (1024 * 1024);
                        listener.onProgress(pct, "Downloading " + fname + " (" + mbDone + " / " + mbTotal + " MB)...");
                    }
                }
            } finally {
                conn.disconnect();
            }

            if (!tmpFile.renameTo(outFile)) {
                throw new IOException("Failed to finalize downloaded file: " + outFile);
            }
        }
        if (listener != null) listener.onProgress(100, "Model download complete");
        return internalDir;
    }

    private static HttpURLConnection openWithRedirects(String urlStr) throws IOException {
        String current = urlStr;
        for (int hops = 0; hops < 8; hops++) {
            HttpURLConnection conn = (HttpURLConnection) new URL(current).openConnection();
            conn.setInstanceFollowRedirects(false);
            conn.setConnectTimeout(30_000);
            conn.setReadTimeout(60_000);
            conn.setRequestProperty("User-Agent", "AndroidNemotronASR/1.0.1");
            int code = conn.getResponseCode();
            if (code == HttpURLConnection.HTTP_MOVED_PERM
                    || code == HttpURLConnection.HTTP_MOVED_TEMP
                    || code == 307 || code == 308) {
                String loc = conn.getHeaderField("Location");
                conn.disconnect();
                if (loc == null || loc.isEmpty()) {
                    throw new IOException("Redirect without Location header for " + current);
                }
                current = new URL(new URL(current), loc).toString();
                continue;
            }
            if (code < 200 || code >= 300) {
                conn.disconnect();
                throw new IOException("HTTP " + code + " downloading " + current);
            }
            return conn;
        }
        throw new IOException("Too many redirects downloading " + urlStr);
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

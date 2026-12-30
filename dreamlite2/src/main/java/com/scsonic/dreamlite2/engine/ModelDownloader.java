package com.scsonic.dreamlite2.engine;

import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.net.HttpURLConnection;
import java.net.URL;
import java.util.concurrent.atomic.AtomicBoolean;

/**
 * Resumable ASFT model downloader (files are built by .github/workflows/build-models.yml).
 */
public class ModelDownloader {

    public static final String DEFAULT_BASE_URL =
            "https://github.com/Justify87/AndroidDreamLite2/releases/download/models-v1/";

    public interface Listener {
        void onFileProgress(String filename, int fileIndex, int totalFiles, long downloadedBytes, long totalBytes);
    }

    private final AtomicBoolean cancelled = new AtomicBoolean(false);

    public void cancel() {
        cancelled.set(true);
    }

    public void downloadAll(File modelDir, String baseUrl, Listener listener) throws IOException {
        cancelled.set(false);
        if (!modelDir.exists() && !modelDir.mkdirs()) {
            throw new IOException("Cannot create model directory: " + modelDir);
        }
        String urlRoot = (baseUrl == null || baseUrl.trim().isEmpty()) ? DEFAULT_BASE_URL : baseUrl.trim();
        if (!urlRoot.endsWith("/")) urlRoot += "/";

        String[] files = DreamLite2Engine.MODEL_FILES;
        for (int i = 0; i < files.length; i++) {
            if (cancelled.get()) throw new IOException("Download cancelled");
            downloadFile(urlRoot, files[i], i, files.length, new File(modelDir, files[i]),
                    DreamLite2Engine.EXPECTED_MIN_BYTES[i], listener);
        }
    }

    private void downloadFile(String urlRoot, String name, int idx, int totalFiles,
                              File target, long minBytes, Listener listener) throws IOException {
        File part = new File(target.getParentFile(), name + ".part");
        if (target.exists() && target.length() >= minBytes && !part.exists()) {
            if (listener != null) listener.onFileProgress(name, idx, totalFiles, target.length(), target.length());
            return;
        }
        long existing = part.exists() ? part.length() : 0;

        HttpURLConnection conn = (HttpURLConnection) new URL(urlRoot + name).openConnection();
        conn.setInstanceFollowRedirects(true);
        conn.setConnectTimeout(20000);
        conn.setReadTimeout(60000);
        if (existing > 0) {
            conn.setRequestProperty("Range", "bytes=" + existing + "-");
        }
        int code = conn.getResponseCode();
        boolean append = (code == HttpURLConnection.HTTP_PARTIAL);
        if (!append && code != HttpURLConnection.HTTP_OK) {
            conn.disconnect();
            throw new IOException("HTTP " + code + " downloading " + name);
        }
        long contentLen = conn.getContentLengthLong();
        long total = append ? (existing + contentLen) : contentLen;
        long done = append ? existing : 0;

        try (InputStream in = conn.getInputStream();
             FileOutputStream out = new FileOutputStream(part, append)) {
            byte[] buf = new byte[262144];
            int n;
            long lastNotify = 0;
            while ((n = in.read(buf)) > 0) {
                if (cancelled.get()) {
                    throw new IOException("Download cancelled");
                }
                out.write(buf, 0, n);
                done += n;
                long now = System.currentTimeMillis();
                if (listener != null && (now - lastNotify > 200 || done == total)) {
                    listener.onFileProgress(name, idx, totalFiles, done, total);
                    lastNotify = now;
                }
            }
        } finally {
            conn.disconnect();
        }
        if (target.exists()) target.delete();
        if (!part.renameTo(target)) {
            throw new IOException("Failed to rename " + part + " to " + target);
        }
    }
}

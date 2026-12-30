package com.scsonic.dreamlite2;

import android.app.AlertDialog;
import android.app.Dialog;
import android.content.ContentValues;
import android.content.Intent;
import android.graphics.Bitmap;
import android.graphics.BitmapFactory;
import android.graphics.Color;
import android.net.Uri;
import android.os.Build;
import android.os.Bundle;
import android.os.Environment;
import android.provider.MediaStore;
import android.view.Gravity;
import android.view.View;
import android.view.ViewGroup;
import android.widget.AdapterView;
import android.widget.ArrayAdapter;
import android.widget.Button;
import android.widget.EditText;
import android.widget.FrameLayout;
import android.widget.ImageView;
import android.widget.LinearLayout;
import android.widget.ProgressBar;
import android.widget.SeekBar;
import android.widget.Spinner;
import android.widget.TextView;
import android.widget.Toast;

import androidx.activity.result.ActivityResultLauncher;
import androidx.activity.result.contract.ActivityResultContracts;
import androidx.appcompat.app.AppCompatActivity;
import androidx.appcompat.app.AppCompatDelegate;
import androidx.core.os.LocaleListCompat;

import com.google.android.material.bottomnavigation.BottomNavigationView;
import com.scsonic.dreamlite2.engine.DreamLite2Engine;
import com.scsonic.dreamlite2.engine.DreamLite2Native;
import com.scsonic.dreamlite2.engine.ModelDownloader;

import java.io.File;
import java.io.InputStream;
import java.io.OutputStream;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.util.Random;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

public class MainActivity extends AppCompatActivity {

    private static final int[][] RESOLUTIONS = {
            {512, 512},
            {768, 768},
            {1024, 1024},
            {1088, 928},
            {928, 1088},
            {1280, 768},
            {768, 1280},
            {1408, 704},
            {704, 1408},
    };

    private static final String[] RESOLUTION_LABELS = {
            "512 × 512 (Fast)",
            "768 × 768",
            "1024 × 1024 (1:1)",
            "1088 × 928 (Landscape)",
            "928 × 1088 (Portrait)",
            "1280 × 768 (16:10)",
            "768 × 1280 (10:16)",
            "1408 × 704 (2:1)",
            "704 × 1408 (1:2)",
    };

    private static final String[] BACKEND_LABELS = {
            "Auto (Recommended)",
            "CPU (ARM64 NEON)",
            "GPU — OpenCL",
            "GPU — Vulkan",
            "Qualcomm NPU (QNN HTP)",
    };

    private static final int[] COLOR_VALUES = {
            Color.RED, Color.BLUE, Color.GREEN, Color.YELLOW,
            Color.rgb(168, 85, 247), Color.rgb(249, 115, 22), Color.WHITE, Color.BLACK
    };
    private static final String[] COLOR_KEYS_EN = {
            "red", "blue", "green", "yellow", "purple", "orange", "white", "black"
    };
    private static final int[] COLOR_NAME_RES = {
            R.string.color_red, R.string.color_blue, R.string.color_green, R.string.color_yellow,
            R.string.color_purple, R.string.color_orange, R.string.color_white, R.string.color_black
    };

    private final DreamLite2Engine engine = new DreamLite2Engine();
    private final ExecutorService executor = Executors.newSingleThreadExecutor();
    private final ExecutorService dlExecutor = Executors.newSingleThreadExecutor();
    private final Random random = new Random();
    private ModelDownloader downloader;

    private View panelGenerate, panelModels, panelAbout, panelRefImages;
    private Button btnModeT2i, btnModeI2i, btnGenerate, btnCancel, btnSaveImage, btnSendToEdit;
    private Button btnDownloadModels, btnCancelDownload, btnOpenCanvasEditor;
    private EditText etPrompt, etSteps, etSeed, etDownloadUrl;
    private Spinner spResolution, spBackend, spLanguage;
    private ProgressBar progressGen, progressDownload;
    private TextView tvStatus, tvTopBackendBadge, tvModelDir, tvModelFilesStatus, tvDownloadStatus, tvHardwareInfo;
    private ImageView ivOutput;
    private LinearLayout refSlotsRow;

    private boolean isI2iMode = false;
    private final Bitmap[] refBitmaps = new Bitmap[4];
    private final ImageView[] refThumbViews = new ImageView[4];
    private int pendingPickSlot = 0;
    private Bitmap lastOutputBitmap = null;
    private boolean langSpinnerReady = false;

    private ActivityResultLauncher<String> pickImageLauncher;

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        setContentView(R.layout.activity_main);

        pickImageLauncher = registerForActivityResult(
                new ActivityResultContracts.GetContent(),
                this::onImagePicked);

        bindViews();
        setupSpinners();
        setupRefSlots();
        setupListeners();
        refreshModelStatus();
        probeHardwareAsync();
    }

    private void bindViews() {
        panelGenerate = findViewById(R.id.panelGenerate);
        panelModels = findViewById(R.id.panelModels);
        panelAbout = findViewById(R.id.panelAbout);
        panelRefImages = findViewById(R.id.panelRefImages);

        btnModeT2i = findViewById(R.id.btnModeT2i);
        btnModeI2i = findViewById(R.id.btnModeI2i);
        btnGenerate = findViewById(R.id.btnGenerate);
        btnCancel = findViewById(R.id.btnCancel);
        btnSaveImage = findViewById(R.id.btnSaveImage);
        btnSendToEdit = findViewById(R.id.btnSendToEdit);
        btnOpenCanvasEditor = findViewById(R.id.btnOpenCanvasEditor);
        btnDownloadModels = findViewById(R.id.btnDownloadModels);
        btnCancelDownload = findViewById(R.id.btnCancelDownload);

        etPrompt = findViewById(R.id.etPrompt);
        etSteps = findViewById(R.id.etSteps);
        etSeed = findViewById(R.id.etSeed);
        etDownloadUrl = findViewById(R.id.etDownloadUrl);
        etDownloadUrl.setText(ModelDownloader.DEFAULT_BASE_URL);

        spResolution = findViewById(R.id.spResolution);
        spBackend = findViewById(R.id.spBackend);
        spLanguage = findViewById(R.id.spLanguage);

        progressGen = findViewById(R.id.progressGen);
        progressDownload = findViewById(R.id.progressDownload);
        tvStatus = findViewById(R.id.tvStatus);
        tvTopBackendBadge = findViewById(R.id.tvTopBackendBadge);
        tvModelDir = findViewById(R.id.tvModelDir);
        tvModelFilesStatus = findViewById(R.id.tvModelFilesStatus);
        tvDownloadStatus = findViewById(R.id.tvDownloadStatus);
        tvHardwareInfo = findViewById(R.id.tvHardwareInfo);
        ivOutput = findViewById(R.id.ivOutput);
        refSlotsRow = findViewById(R.id.refSlotsRow);

        tvModelDir.setText(getModelDir().getAbsolutePath());
    }

    private void setupSpinners() {
        ArrayAdapter<String> resAdapter = new ArrayAdapter<>(
                this, R.layout.spinner_item, RESOLUTION_LABELS);
        resAdapter.setDropDownViewResource(R.layout.spinner_dropdown_item);
        spResolution.setAdapter(resAdapter);
        spResolution.setSelection(2); // Default 1024x1024

        ArrayAdapter<String> beAdapter = new ArrayAdapter<>(
                this, R.layout.spinner_item, BACKEND_LABELS);
        beAdapter.setDropDownViewResource(R.layout.spinner_dropdown_item);
        spBackend.setAdapter(beAdapter);
        spBackend.setSelection(0); // Auto

        String[] langs = {"System Default", "English", "繁體中文", "简体中文"};
        ArrayAdapter<String> langAdapter = new ArrayAdapter<>(
                this, R.layout.spinner_item, langs);
        langAdapter.setDropDownViewResource(R.layout.spinner_dropdown_item);
        spLanguage.setAdapter(langAdapter);

        LocaleListCompat curLocales = AppCompatDelegate.getApplicationLocales();
        if (!curLocales.isEmpty()) {
            String tag = curLocales.toLanguageTags();
            if (tag.startsWith("en")) spLanguage.setSelection(1);
            else if (tag.contains("TW") || tag.contains("Hant")) spLanguage.setSelection(2);
            else if (tag.startsWith("zh")) spLanguage.setSelection(3);
        }
        spLanguage.post(() -> langSpinnerReady = true);
        spLanguage.setOnItemSelectedListener(new AdapterView.OnItemSelectedListener() {
            @Override
            public void onItemSelected(AdapterView<?> parent, View view, int pos, long id) {
                if (!langSpinnerReady) return;
                LocaleListCompat target;
                if (pos == 1) target = LocaleListCompat.forLanguageTags("en");
                else if (pos == 2) target = LocaleListCompat.forLanguageTags("zh-TW");
                else if (pos == 3) target = LocaleListCompat.forLanguageTags("zh-CN");
                else target = LocaleListCompat.getEmptyLocaleList();
                if (!target.equals(AppCompatDelegate.getApplicationLocales())) {
                    AppCompatDelegate.setApplicationLocales(target);
                }
            }
            @Override public void onNothingSelected(AdapterView<?> parent) {}
        });
    }

    private void setupRefSlots() {
        refSlotsRow.removeAllViews();
        for (int i = 0; i < 4; i++) {
            final int slot = i;
            FrameLayout card = new FrameLayout(this);
            LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.MATCH_PARENT, 1f);
            lp.setMargins(4, 0, 4, 0);
            card.setLayoutParams(lp);
            card.setBackgroundColor(getColor(R.color.surface_elevated));

            ImageView iv = new ImageView(this);
            iv.setLayoutParams(new FrameLayout.LayoutParams(
                    ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT));
            iv.setScaleType(ImageView.ScaleType.CENTER_CROP);
            card.addView(iv);
            refThumbViews[i] = iv;

            TextView lbl = new TextView(this);
            lbl.setText(getString(R.string.ref_slot_prefix) + " " + (i + 1));
            lbl.setTextColor(Color.WHITE);
            lbl.setTextSize(10f);
            lbl.setBackgroundColor(0x88000000);
            lbl.setPadding(6, 2, 6, 2);
            FrameLayout.LayoutParams llp = new FrameLayout.LayoutParams(
                    ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT, Gravity.TOP | Gravity.START);
            card.addView(lbl, llp);

            card.setOnClickListener(v -> {
                pendingPickSlot = slot;
                pickImageLauncher.launch("image/*");
            });
            card.setOnLongClickListener(v -> {
                refBitmaps[slot] = null;
                refThumbViews[slot].setImageBitmap(null);
                Toast.makeText(this, getString(R.string.ref_clear) + " Ref " + (slot + 1), Toast.LENGTH_SHORT).show();
                return true;
            });

            refSlotsRow.addView(card);
        }
    }

    private void setupListeners() {
        BottomNavigationView nav = findViewById(R.id.bottomNav);
        nav.setOnItemSelectedListener(item -> {
            int id = item.getItemId();
            panelGenerate.setVisibility(id == R.id.nav_generate ? View.VISIBLE : View.GONE);
            panelModels.setVisibility(id == R.id.nav_models ? View.VISIBLE : View.GONE);
            panelAbout.setVisibility(id == R.id.nav_about ? View.VISIBLE : View.GONE);
            if (id == R.id.nav_models) refreshModelStatus();
            return true;
        });

        btnModeT2i.setOnClickListener(v -> setModeI2i(false));
        btnModeI2i.setOnClickListener(v -> setModeI2i(true));

        findViewById(R.id.btnRandomSeed).setOnClickListener(v ->
                etSeed.setText(String.valueOf(Math.abs(random.nextInt(999999999)))));

        btnOpenCanvasEditor.setOnClickListener(v -> {
            if (refBitmaps[0] == null) {
                pendingPickSlot = 0;
                pickImageLauncher.launch("image/*");
            } else {
                openInteractiveCanvasDialog(refBitmaps[0]);
            }
        });

        btnGenerate.setOnClickListener(v -> startGeneration());
        btnCancel.setOnClickListener(v -> engine.cancel());
        btnSaveImage.setOnClickListener(v -> saveOutputToGallery());
        btnSendToEdit.setOnClickListener(v -> {
            if (lastOutputBitmap != null) {
                refBitmaps[0] = lastOutputBitmap.copy(Bitmap.Config.ARGB_8888, false);
                refThumbViews[0].setImageBitmap(refBitmaps[0]);
                setModeI2i(true);
                openInteractiveCanvasDialog(refBitmaps[0]);
            }
        });

        btnDownloadModels.setOnClickListener(v -> startDownloadModels());
        btnCancelDownload.setOnClickListener(v -> {
            if (downloader != null) downloader.cancel();
        });
        findViewById(R.id.btnScanLocal).setOnClickListener(v -> refreshModelStatus());
        findViewById(R.id.btnDeleteModels).setOnClickListener(v -> confirmDeleteModels());
    }

    private void setModeI2i(boolean i2i) {
        isI2iMode = i2i;
        panelRefImages.setVisibility(i2i ? View.VISIBLE : View.GONE);
        btnModeT2i.setBackgroundTintList(getColorStateList(i2i ? R.color.surface_elevated : R.color.accent_primary));
        btnModeI2i.setBackgroundTintList(getColorStateList(i2i ? R.color.accent_primary : R.color.surface_elevated));
    }

    private void onImagePicked(Uri uri) {
        if (uri == null) return;
        try (InputStream is = getContentResolver().openInputStream(uri)) {
            Bitmap bmp = BitmapFactory.decodeStream(is);
            if (bmp != null) {
                refBitmaps[pendingPickSlot] = bmp;
                refThumbViews[pendingPickSlot].setImageBitmap(bmp);
            }
        } catch (Exception e) {
            Toast.makeText(this, "Error loading image: " + e.getMessage(), Toast.LENGTH_SHORT).show();
        }
    }

    private void openInteractiveCanvasDialog(Bitmap sourceBitmap) {
        Dialog dialog = new Dialog(this, android.R.style.Theme_Black_NoTitleBar_Fullscreen);
        dialog.setContentView(R.layout.dialog_canvas_editor);

        InteractiveEditCanvasView canvas = dialog.findViewById(R.id.interactiveCanvas);
        Button btnLine = dialog.findViewById(R.id.btnToolLine);
        Button btnBox = dialog.findViewById(R.id.btnToolBox);
        Button btnUndo = dialog.findViewById(R.id.btnCanvasUndo);
        Button btnClear = dialog.findViewById(R.id.btnCanvasClear);
        Button btnCancel = dialog.findViewById(R.id.btnCanvasCancel);
        Button btnApply = dialog.findViewById(R.id.btnCanvasApply);
        SeekBar seekStroke = dialog.findViewById(R.id.seekStrokeWidth);
        LinearLayout swatchRow = dialog.findViewById(R.id.colorSwatchRow);
        EditText etCanvasPrompt = dialog.findViewById(R.id.etCanvasPrompt);

        etCanvasPrompt.setText(etPrompt.getText().toString());
        canvas.setBaseBitmap(sourceBitmap);
        canvas.setColor(COLOR_VALUES[0], COLOR_KEYS_EN[0]);

        // Populate color swatches
        final View[] swatchViews = new View[COLOR_VALUES.length];
        for (int i = 0; i < COLOR_VALUES.length; i++) {
            final int idx = i;
            Button sw = new Button(this);
            LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(92, 64);
            lp.setMargins(6, 0, 6, 0);
            sw.setLayoutParams(lp);
            sw.setBackgroundColor(COLOR_VALUES[i]);
            sw.setText(idx == 0 ? "✓" : "");
            sw.setTextColor(COLOR_VALUES[i] == Color.WHITE || COLOR_VALUES[i] == Color.YELLOW ? Color.BLACK : Color.WHITE);
            sw.setOnClickListener(v -> {
                canvas.setColor(COLOR_VALUES[idx], COLOR_KEYS_EN[idx]);
                for (int j = 0; j < swatchViews.length; j++) {
                    ((Button) swatchViews[j]).setText(j == idx ? "✓" : "");
                }
            });
            swatchViews[i] = sw;
            swatchRow.addView(sw);
        }

        btnLine.setOnClickListener(v -> {
            canvas.setMode(InteractiveEditCanvasView.MODE_LINE);
            btnLine.setBackgroundTintList(getColorStateList(R.color.accent_primary));
            btnBox.setBackgroundTintList(getColorStateList(R.color.surface_elevated));
        });
        btnBox.setOnClickListener(v -> {
            canvas.setMode(InteractiveEditCanvasView.MODE_BOX);
            btnBox.setBackgroundTintList(getColorStateList(R.color.accent_primary));
            btnLine.setBackgroundTintList(getColorStateList(R.color.surface_elevated));
        });

        seekStroke.setOnSeekBarChangeListener(new SeekBar.OnSeekBarChangeListener() {
            @Override
            public void onProgressChanged(SeekBar sb, int progress, boolean fromUser) {
                canvas.setStrokeWidthNorm(0.004f + (progress / 40.0f) * 0.036f);
            }
            @Override public void onStartTrackingTouch(SeekBar sb) {}
            @Override public void onStopTrackingTouch(SeekBar sb) {}
        });

        // Box mode callback: prompt the user what this colored box should do and auto-append to Prompt!
        canvas.setOnBoxDrawnListener((colorKeyEn, colorInt) -> {
            String displayColor = colorKeyEn;
            for (int i = 0; i < COLOR_KEYS_EN.length; i++) {
                if (COLOR_KEYS_EN[i].equals(colorKeyEn)) {
                    displayColor = getString(COLOR_NAME_RES[i]);
                    break;
                }
            }
            EditText input = new EditText(this);
            input.setHint(R.string.box_prompt_dialog_hint);
            input.setPadding(36, 24, 36, 24);

            new AlertDialog.Builder(this)
                    .setTitle(getString(R.string.box_prompt_dialog_title, displayColor))
                    .setView(input)
                    .setPositiveButton(R.string.btn_ok, (d, which) -> {
                        String action = input.getText().toString().trim();
                        if (!action.isEmpty()) {
                            String clause = getString(R.string.box_prompt_template, colorKeyEn, action);
                            String cur = etCanvasPrompt.getText().toString().trim();
                            etCanvasPrompt.setText(cur.isEmpty() ? clause : (cur + " " + clause));
                            etCanvasPrompt.setSelection(etCanvasPrompt.getText().length());
                        }
                    })
                    .setNegativeButton(R.string.btn_skip, null)
                    .show();
        });

        btnUndo.setOnClickListener(v -> canvas.undo());
        btnClear.setOnClickListener(v -> canvas.clearAll());
        btnCancel.setOnClickListener(v -> dialog.dismiss());
        btnApply.setOnClickListener(v -> {
            Bitmap composited = canvas.renderCompositeBitmap();
            if (composited != null) {
                refBitmaps[0] = composited;
                refThumbViews[0].setImageBitmap(composited);
            }
            etPrompt.setText(etCanvasPrompt.getText().toString());
            dialog.dismiss();
        });

        dialog.show();
    }

    private File getModelDir() {
        File ext = getExternalFilesDir("models");
        return ext != null ? ext : new File(getFilesDir(), "models");
    }

    private String getQnnLibDir() {
        return getApplicationInfo().nativeLibraryDir;
    }

    private void probeHardwareAsync() {
        executor.execute(() -> {
            DreamLite2Engine.DeviceInfo info = DreamLite2Engine.detectDevice(getQnnLibDir());
            runOnUiThread(() -> {
                StringBuilder sb = new StringBuilder();
                sb.append("Summary: ").append(info.summary).append("\n\n");
                sb.append("OpenCL : ").append(info.hasOpenCL ? info.openclDevice : "Unavailable").append("\n");
                sb.append("Vulkan : ").append(info.hasVulkan ? info.vulkanDevice : "Unavailable").append("\n");
                sb.append("QNN NPU: ").append(info.qnnStatus);
                tvHardwareInfo.setText(sb.toString());
            });
        });
    }

    private void refreshModelStatus() {
        File dir = getModelDir();
        StringBuilder sb = new StringBuilder();
        for (int i = 0; i < DreamLite2Engine.MODEL_FILES.length; i++) {
            String name = DreamLite2Engine.MODEL_FILES[i];
            File f = new File(dir, name);
            boolean ok = f.exists() && f.length() >= DreamLite2Engine.EXPECTED_MIN_BYTES[i];
            double mb = f.exists() ? (f.length() / (1024.0 * 1024.0)) : 0.0;
            sb.append(ok ? "[OK] " : "[--] ")
              .append(name)
              .append(String.format(Locale.US, " (%.1f MB) — %s\n",
                      mb, getString(ok ? R.string.status_ready : R.string.status_missing)));
        }
        tvModelFilesStatus.setText(sb.toString().trim());
    }

    private void startDownloadModels() {
        String url = etDownloadUrl.getText().toString().trim();
        File dir = getModelDir();
        btnDownloadModels.setEnabled(false);
        btnCancelDownload.setVisibility(View.VISIBLE);
        progressDownload.setVisibility(View.VISIBLE);
        progressDownload.setProgress(0);

        downloader = new ModelDownloader();
        dlExecutor.execute(() -> {
            try {
                downloader.downloadAll(dir, url, (filename, idx, totalFiles, done, total) ->
                        runOnUiThread(() -> {
                            int pct = total > 0 ? (int) (done * 100L / total) : 0;
                            progressDownload.setProgress(pct);
                            tvDownloadStatus.setText(String.format(Locale.US,
                                    "[%d/%d] %s: %.1f / %.1f MB (%d%%)",
                                    idx + 1, totalFiles, filename,
                                    done / 1048576.0, total / 1048576.0, pct));
                        }));
                runOnUiThread(() -> {
                    tvDownloadStatus.setText(R.string.status_ready);
                    refreshModelStatus();
                });
            } catch (Exception e) {
                runOnUiThread(() -> tvDownloadStatus.setText("Error: " + e.getMessage()));
            } finally {
                runOnUiThread(() -> {
                    btnDownloadModels.setEnabled(true);
                    btnCancelDownload.setVisibility(View.GONE);
                });
            }
        });
    }

    private void confirmDeleteModels() {
        File dir = getModelDir();
        if (dir.exists()) {
            File[] files = dir.listFiles();
            if (files != null) {
                for (File f : files) f.delete();
            }
        }
        engine.unload();
        refreshModelStatus();
        Toast.makeText(this, "Deleted local ASFT files", Toast.LENGTH_SHORT).show();
    }

    private void startGeneration() {
        File modelDir = getModelDir();
        if (!DreamLite2Engine.areModelsReady(modelDir)) {
            Toast.makeText(this, R.string.models_not_ready_msg, Toast.LENGTH_LONG).show();
            return;
        }
        String prompt = etPrompt.getText().toString().trim();
        if (prompt.isEmpty()) {
            Toast.makeText(this, R.string.prompt_hint, Toast.LENGTH_SHORT).show();
            return;
        }

        int resIdx = spResolution.getSelectedItemPosition();
        int width = RESOLUTIONS[resIdx][0];
        int height = RESOLUTIONS[resIdx][1];
        int backendId = spBackend.getSelectedItemPosition();
        int steps = 4;
        long seed = 42;
        try { steps = Math.max(1, Math.min(50, Integer.parseInt(etSteps.getText().toString().trim()))); } catch (Exception ignored) {}
        try { seed = Long.parseLong(etSeed.getText().toString().trim()); } catch (Exception ignored) {}

        List<Bitmap> refs = new ArrayList<>();
        if (isI2iMode) {
            for (Bitmap b : refBitmaps) {
                if (b != null) refs.add(b);
            }
        }

        btnGenerate.setEnabled(false);
        btnCancel.setVisibility(View.VISIBLE);
        progressGen.setVisibility(View.VISIBLE);
        progressGen.setProgress(0);
        tvStatus.setText(R.string.status_loading);

        final int fSteps = steps;
        final long fSeed = seed;
        executor.execute(() -> {
            if (!engine.load(modelDir, backendId, getQnnLibDir(), 0)) {
                runOnUiThread(() -> {
                    tvStatus.setText(R.string.status_failed);
                    btnGenerate.setEnabled(true);
                    btnCancel.setVisibility(View.GONE);
                });
                return;
            }
            String activeBe = engine.getActiveBackendName();
            runOnUiThread(() -> tvTopBackendBadge.setText(activeBe));

            DreamLite2Engine.GenerationResult res = engine.generate(
                    prompt, width, height, fSteps, fSeed, refs,
                    (stage, cur, tot) -> runOnUiThread(() -> {
                        int pct = tot > 0 ? (cur * 100 / tot) : 0;
                        progressGen.setProgress(pct);
                        tvStatus.setText(String.format(Locale.US, "[%s] %s %d/%d", activeBe, stage, cur, tot));
                    }));

            runOnUiThread(() -> {
                btnGenerate.setEnabled(true);
                btnCancel.setVisibility(View.GONE);
                progressGen.setVisibility(View.GONE);
                if (res != null && res.bitmap != null) {
                    lastOutputBitmap = res.bitmap;
                    ivOutput.setImageBitmap(res.bitmap);
                    btnSaveImage.setEnabled(true);
                    btnSendToEdit.setEnabled(true);
                    tvStatus.setText(String.format(Locale.US,
                            "Done (%.2fs) | TE %.2fs | DiT %.2fs | VAE %.2fs | %s",
                            res.totalMs / 1000.0, res.teMs / 1000.0, res.ditMs / 1000.0,
                            (res.vaeEncMs + res.vaeDecMs) / 1000.0, res.backendName));
                } else {
                    tvStatus.setText(R.string.status_failed);
                }
            });
        });
    }

    private void saveOutputToGallery() {
        if (lastOutputBitmap == null) return;
        String filename = "DreamLite2_" + System.currentTimeMillis() + ".png";
        try {
            ContentValues cv = new ContentValues();
            cv.put(MediaStore.Images.Media.DISPLAY_NAME, filename);
            cv.put(MediaStore.Images.Media.MIME_TYPE, "image/png");
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                cv.put(MediaStore.Images.Media.RELATIVE_PATH, Environment.DIRECTORY_PICTURES + "/DreamLite2");
            }
            Uri uri = getContentResolver().insert(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, cv);
            if (uri != null) {
                try (OutputStream out = getContentResolver().openOutputStream(uri)) {
                    lastOutputBitmap.compress(Bitmap.CompressFormat.PNG, 100, out);
                }
                Toast.makeText(this, getString(R.string.saved_to_gallery, filename), Toast.LENGTH_LONG).show();
            }
        } catch (Exception e) {
            Toast.makeText(this, "Save failed: " + e.getMessage(), Toast.LENGTH_SHORT).show();
        }
    }

    @Override
    protected void onDestroy() {
        super.onDestroy();
        engine.unload();
        executor.shutdownNow();
        dlExecutor.shutdownNow();
    }
}

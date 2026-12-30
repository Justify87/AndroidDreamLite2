package com.scsonic.dreamlite2;

import android.content.Context;
import android.graphics.Bitmap;
import android.graphics.Canvas;
import android.graphics.Color;
import android.graphics.Paint;
import android.graphics.Path;
import android.graphics.RectF;
import android.util.AttributeSet;
import android.view.MotionEvent;
import android.view.View;

import java.util.ArrayList;
import java.util.List;

/**
 * Interactive photo annotation canvas supporting:
 * - Line Mode (freehand sketch/scribble — "line is just a line", no prompt side-effect)
 * - Box Mode (colored bounding boxes — notifies listener on box completion to append color-box prompt)
 */
public class InteractiveEditCanvasView extends View {

    public static final int MODE_LINE = 0;
    public static final int MODE_BOX = 1;

    public interface OnBoxDrawnListener {
        void onBoxDrawn(String colorKeyEn, int colorInt);
    }

    private static class Annotation {
        boolean isBox;
        int color;
        float strokeWidthNorm; // fraction of image min(w,h)
        // Stored in normalized [0..1] image coordinates so export matches original resolution cleanly
        List<float[]> linePoints;
        RectF boxRect;
    }

    private Bitmap baseBitmap;
    private final RectF imageDstRect = new RectF();
    private final List<Annotation> annotations = new ArrayList<>();

    private int currentMode = MODE_LINE;
    private int currentColor = Color.RED;
    private String currentColorKeyEn = "red";
    private float strokeWidthNorm = 0.012f;

    private Annotation activeAnnotation = null;
    private float boxStartNx = 0f, boxStartNy = 0f;
    private OnBoxDrawnListener boxDrawnListener;

    private final Paint drawPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final Paint boxFillPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final Paint borderPaint = new Paint(Paint.ANTI_ALIAS_FLAG);

    public InteractiveEditCanvasView(Context context) {
        super(context);
        init();
    }

    public InteractiveEditCanvasView(Context context, AttributeSet attrs) {
        super(context, attrs);
        init();
    }

    private void init() {
        drawPaint.setStyle(Paint.Style.STROKE);
        drawPaint.setStrokeCap(Paint.Cap.ROUND);
        drawPaint.setStrokeJoin(Paint.Join.ROUND);

        boxFillPaint.setStyle(Paint.Style.FILL);

        borderPaint.setStyle(Paint.Style.STROKE);
        borderPaint.setColor(0xFF3B4254);
        borderPaint.setStrokeWidth(2f);
    }

    public void setBaseBitmap(Bitmap bmp) {
        this.baseBitmap = bmp;
        this.annotations.clear();
        this.activeAnnotation = null;
        updateImageRect();
        invalidate();
    }

    public void setMode(int mode) {
        this.currentMode = mode;
    }

    public int getMode() {
        return currentMode;
    }

    public void setColor(int color, String colorKeyEn) {
        this.currentColor = color;
        this.currentColorKeyEn = colorKeyEn;
    }

    public void setStrokeWidthNorm(float norm) {
        this.strokeWidthNorm = Math.max(0.004f, Math.min(0.05f, norm));
    }

    public void setOnBoxDrawnListener(OnBoxDrawnListener listener) {
        this.boxDrawnListener = listener;
    }

    public void undo() {
        if (!annotations.isEmpty()) {
            annotations.remove(annotations.size() - 1);
            invalidate();
        }
    }

    public void clearAll() {
        annotations.clear();
        activeAnnotation = null;
        invalidate();
    }

    public boolean hasAnnotations() {
        return !annotations.isEmpty();
    }

    @Override
    protected void onSizeChanged(int w, int h, int oldw, int oldh) {
        super.onSizeChanged(w, h, oldw, oldh);
        updateImageRect();
    }

    private void updateImageRect() {
        if (baseBitmap == null || getWidth() <= 0 || getHeight() <= 0) {
            imageDstRect.set(0, 0, getWidth(), getHeight());
            return;
        }
        float vw = getWidth();
        float vh = getHeight();
        float bw = baseBitmap.getWidth();
        float bh = baseBitmap.getHeight();
        float scale = Math.min(vw / bw, vh / bh);
        float dw = bw * scale;
        float dh = bh * scale;
        float left = (vw - dw) * 0.5f;
        float top = (vh - dh) * 0.5f;
        imageDstRect.set(left, top, left + dw, top + dh);
    }

    @Override
    protected void onDraw(Canvas canvas) {
        super.onDraw(canvas);
        canvas.drawColor(0xFF12151E);
        if (baseBitmap != null) {
            canvas.drawBitmap(baseBitmap, null, imageDstRect, null);
        }
        canvas.drawRect(imageDstRect, borderPaint);

        for (Annotation a : annotations) {
            drawAnnotation(canvas, a, imageDstRect);
        }
        if (activeAnnotation != null) {
            drawAnnotation(canvas, activeAnnotation, imageDstRect);
        }
    }

    private void drawAnnotation(Canvas canvas, Annotation a, RectF dst) {
        float minDim = Math.min(dst.width(), dst.height());
        drawPaint.setColor(a.color);
        drawPaint.setStrokeWidth(Math.max(3f, a.strokeWidthNorm * minDim));

        if (a.isBox && a.boxRect != null) {
            RectF r = new RectF(
                    dst.left + a.boxRect.left * dst.width(),
                    dst.top + a.boxRect.top * dst.height(),
                    dst.left + a.boxRect.right * dst.width(),
                    dst.top + a.boxRect.bottom * dst.height()
            );
            boxFillPaint.setColor((a.color & 0x00FFFFFF) | 0x22000000);
            canvas.drawRect(r, boxFillPaint);
            canvas.drawRect(r, drawPaint);
        } else if (!a.isBox && a.linePoints != null && !a.linePoints.isEmpty()) {
            Path path = new Path();
            float[] p0 = a.linePoints.get(0);
            path.moveTo(dst.left + p0[0] * dst.width(), dst.top + p0[1] * dst.height());
            for (int i = 1; i < a.linePoints.size(); i++) {
                float[] pt = a.linePoints.get(i);
                path.lineTo(dst.left + pt[0] * dst.width(), dst.top + pt[1] * dst.height());
            }
            if (a.linePoints.size() == 1) {
                canvas.drawPoint(dst.left + p0[0] * dst.width(), dst.top + p0[1] * dst.height(), drawPaint);
            } else {
                canvas.drawPath(path, drawPaint);
            }
        }
    }

    @Override
    public boolean onTouchEvent(MotionEvent event) {
        if (baseBitmap == null || imageDstRect.width() <= 0 || imageDstRect.height() <= 0) {
            return false;
        }
        getParent().requestDisallowInterceptTouchEvent(true);

        float nx = Math.max(0f, Math.min(1f, (event.getX() - imageDstRect.left) / imageDstRect.width()));
        float ny = Math.max(0f, Math.min(1f, (event.getY() - imageDstRect.top) / imageDstRect.height()));

        switch (event.getActionMasked()) {
            case MotionEvent.ACTION_DOWN:
                activeAnnotation = new Annotation();
                activeAnnotation.isBox = (currentMode == MODE_BOX);
                activeAnnotation.color = currentColor;
                activeAnnotation.strokeWidthNorm = strokeWidthNorm;
                if (activeAnnotation.isBox) {
                    boxStartNx = nx;
                    boxStartNy = ny;
                    activeAnnotation.boxRect = new RectF(nx, ny, nx, ny);
                } else {
                    activeAnnotation.linePoints = new ArrayList<>();
                    activeAnnotation.linePoints.add(new float[]{nx, ny});
                }
                invalidate();
                return true;

            case MotionEvent.ACTION_MOVE:
                if (activeAnnotation != null) {
                    if (activeAnnotation.isBox) {
                        activeAnnotation.boxRect.set(
                                Math.min(boxStartNx, nx),
                                Math.min(boxStartNy, ny),
                                Math.max(boxStartNx, nx),
                                Math.max(boxStartNy, ny)
                        );
                    } else {
                        activeAnnotation.linePoints.add(new float[]{nx, ny});
                    }
                    invalidate();
                }
                return true;

            case MotionEvent.ACTION_UP:
            case MotionEvent.ACTION_CANCEL:
                if (activeAnnotation != null) {
                    boolean keep = true;
                    if (activeAnnotation.isBox) {
                        float bw = activeAnnotation.boxRect.width();
                        float bh = activeAnnotation.boxRect.height();
                        keep = (bw > 0.02f && bh > 0.02f);
                    }
                    if (keep) {
                        annotations.add(activeAnnotation);
                        if (activeAnnotation.isBox && boxDrawnListener != null) {
                            boxDrawnListener.onBoxDrawn(currentColorKeyEn, currentColor);
                        }
                    }
                    activeAnnotation = null;
                    invalidate();
                }
                return true;
        }
        return super.onTouchEvent(event);
    }

    /**
     * Composites the base bitmap with all drawn lines and colored boxes into a clean ARGB_8888 bitmap.
     */
    public Bitmap renderCompositeBitmap() {
        if (baseBitmap == null) return null;
        Bitmap out = baseBitmap.copy(Bitmap.Config.ARGB_8888, true);
        Canvas c = new Canvas(out);
        RectF full = new RectF(0, 0, out.getWidth(), out.getHeight());
        for (Annotation a : annotations) {
            drawAnnotation(c, a, full);
        }
        return out;
    }
}

package com.pixelvoice.ime

import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Path
import android.graphics.RectF
import android.util.TypedValue
import android.view.MotionEvent
import android.view.View
import kotlin.math.min

/**
 * Crisp, pixel-centered Material Symbols Rounded vector icon button rendered natively on Canvas.
 * Replaces inconsistent Unicode font glyphs (⌨, ↶, ⌫, ↵) with uniform 2dp rounded vector geometry
 * matching Gboard's dark Material You aesthetic, with tactile press scale feedback.
 */
class DockIconView(
    context: Context,
    iconType: IconType,
    bgColorHex: String = "#FF24262C",
    fgColorHex: String = "#FFE8EAED"
) : View(context) {

    enum class IconType {
        KEYBOARD,
        UNDO,
        BACKSPACE,
        ENTER,
        SEND,
        SEARCH
    }

    var icon: IconType = iconType
        set(value) {
            if (field != value) {
                field = value
                invalidate()
            }
        }

    private val bgPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.FILL
        color = Color.parseColor(bgColorHex)
    }

    private val strokePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeCap = Paint.Cap.ROUND
        strokeJoin = Paint.Join.ROUND
        color = Color.parseColor(fgColorHex)
    }

    private val fillPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.FILL
        color = Color.parseColor(fgColorHex)
    }

    private val path = Path()
    private val rect = RectF()

    private fun dpF(v: Float): Float =
        TypedValue.applyDimension(TypedValue.COMPLEX_UNIT_DIP, v, resources.displayMetrics)

    override fun onTouchEvent(event: MotionEvent): Boolean {
        if (isEnabled) {
            when (event.action) {
                MotionEvent.ACTION_DOWN -> {
                    animate().scaleX(0.90f).scaleY(0.90f).setDuration(70).start()
                }
                MotionEvent.ACTION_UP, MotionEvent.ACTION_CANCEL -> {
                    animate().scaleX(1.0f).scaleY(1.0f).setDuration(110).start()
                }
            }
        }
        return super.onTouchEvent(event)
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        val w = width.toFloat()
        val h = height.toFloat()
        val size = min(w, h)
        if (size <= 0f) return

        val cx = w * 0.5f
        val cy = h * 0.5f
        val r = size * 0.5f

        // Circular pill background
        canvas.drawCircle(cx, cy, r, bgPaint)

        // Uniform Material Rounded 2dp stroke width
        val sw = dpF(1.9f)
        strokePaint.strokeWidth = sw
        val s = size * 0.25f // half-size of the 22dp icon viewport inside a 44dp button

        when (icon) {
            IconType.KEYBOARD -> drawKeyboard(canvas, cx, cy, s, sw)
            IconType.UNDO -> drawUndo(canvas, cx, cy, s)
            IconType.BACKSPACE -> drawBackspace(canvas, cx, cy, s)
            IconType.ENTER -> drawEnter(canvas, cx, cy, s)
            IconType.SEND -> drawSend(canvas, cx, cy, s)
            IconType.SEARCH -> drawSearch(canvas, cx, cy, s)
        }
    }

    private fun drawKeyboard(canvas: Canvas, cx: Float, cy: Float, s: Float, sw: Float) {
        val hw = s * 1.05f
        val hh = s * 0.72f
        rect.set(cx - hw, cy - hh, cx + hw, cy + hh)
        canvas.drawRoundRect(rect, dpF(2.5f), dpF(2.5f), strokePaint)

        // Top row of 4 key dots
        val dotR = sw * 0.48f
        val y1 = cy - hh * 0.34f
        val step = hw * 0.44f
        for (i in -3..3 step 2) {
            canvas.drawCircle(cx + i * step * 0.5f, y1, dotR, fillPaint)
        }
        // Middle row of 3 key dots
        val y2 = cy + hh * 0.04f
        for (i in -1..1) {
            canvas.drawCircle(cx + i * step, y2, dotR, fillPaint)
        }
        // Spacebar line
        val y3 = cy + hh * 0.44f
        canvas.drawLine(cx - hw * 0.42f, y3, cx + hw * 0.42f, y3, strokePaint)
    }

    private fun drawUndo(canvas: Canvas, cx: Float, cy: Float, s: Float) {
        // Curved arrow: starts left-top, loops right and curves down to bottom-right
        val topY = cy - s * 0.32f
        val botY = cy + s * 0.48f
        val leftX = cx - s * 0.72f
        val curveRightX = cx + s * 0.72f
        val arcR = (botY - topY) * 0.5f

        path.reset()
        path.moveTo(leftX, topY)
        path.lineTo(curveRightX - arcR, topY)
        rect.set(curveRightX - 2f * arcR, topY, curveRightX, botY)
        path.arcTo(rect, -90f, 180f, false)
        path.lineTo(cx - s * 0.25f, botY)
        canvas.drawPath(path, strokePaint)

        // Crisp left chevron arrowhead at (leftX, topY)
        val ah = s * 0.36f
        path.reset()
        path.moveTo(leftX + ah, topY - ah * 0.88f)
        path.lineTo(leftX, topY)
        path.lineTo(leftX + ah, topY + ah * 0.88f)
        canvas.drawPath(path, strokePaint)
    }

    private fun drawBackspace(canvas: Canvas, cx: Float, cy: Float, s: Float) {
        // Classic Material backspace tag outline pointing left
        val leftX = cx - s * 0.95f
        val midLeftX = cx - s * 0.38f
        val rightX = cx + s * 0.92f
        val topY = cy - s * 0.64f
        val botY = cy + s * 0.64f

        path.reset()
        path.moveTo(leftX, cy)
        path.lineTo(midLeftX, topY)
        path.lineTo(rightX, topY)
        path.lineTo(rightX, botY)
        path.lineTo(midLeftX, botY)
        path.close()
        canvas.drawPath(path, strokePaint)

        // Crisp centered 'X' inside the tag
        val xCx = cx + s * 0.22f
        val xr = s * 0.27f
        canvas.drawLine(xCx - xr, cy - xr, xCx + xr, cy + xr, strokePaint)
        canvas.drawLine(xCx + xr, cy - xr, xCx - xr, cy + xr, strokePaint)
    }

    private fun drawEnter(canvas: Canvas, cx: Float, cy: Float, s: Float) {
        // Right-angle return arrow: vertical stem down on right, horizontal left, crisp chevron
        val rightX = cx + s * 0.68f
        val leftX = cx - s * 0.68f
        val topY = cy - s * 0.52f
        val botY = cy + s * 0.24f

        path.reset()
        path.moveTo(rightX, topY)
        path.lineTo(rightX, botY)
        path.lineTo(leftX, botY)
        canvas.drawPath(path, strokePaint)

        val ah = s * 0.36f
        path.reset()
        path.moveTo(leftX + ah, botY - ah * 0.88f)
        path.lineTo(leftX, botY)
        path.lineTo(leftX + ah, botY + ah * 0.88f)
        canvas.drawPath(path, strokePaint)
    }

    private fun drawSend(canvas: Canvas, cx: Float, cy: Float, s: Float) {
        // Clean Material paper-plane send icon
        val leftX = cx - s * 0.68f
        val rightX = cx + s * 0.82f
        val topY = cy - s * 0.66f
        val botY = cy + s * 0.66f

        path.reset()
        path.moveTo(leftX, topY)
        path.lineTo(rightX, cy)
        path.lineTo(leftX, botY)
        path.lineTo(leftX + s * 0.28f, cy)
        path.close()
        canvas.drawPath(path, fillPaint)
    }

    private fun drawSearch(canvas: Canvas, cx: Float, cy: Float, s: Float) {
        val lensR = s * 0.54f
        val lcx = cx - s * 0.16f
        val lcy = cy - s * 0.16f
        canvas.drawCircle(lcx, lcy, lensR, strokePaint)
        val diag = lensR * 0.72f
        canvas.drawLine(lcx + diag, lcy + diag, cx + s * 0.72f, cy + s * 0.72f, strokePaint)
    }
}

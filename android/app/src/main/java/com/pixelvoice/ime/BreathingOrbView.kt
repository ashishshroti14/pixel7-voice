package com.pixelvoice.ime

import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.RectF
import android.view.View
import kotlin.math.min
import kotlin.math.sin

/**
 * Flagship Material You breathing microphone orb with:
 *  - Smooth voice-reactive dual ambient halo rings
 *  - Circular auto-stop countdown arc drawn directly around the orb perimeter
 *  - Crisp native Canvas vector microphone icon (zero blurry text/emoji)
 *  - Zero object allocations during onDraw()
 */
class BreathingOrbView(context: Context) : View(context) {

    enum class State {
        IDLE,
        LISTENING,
        FINALIZING
    }

    private var state: State = State.IDLE
    private var smoothEnergy: Float = 0.0f
    private var idlePhase: Float = 0.0f
    private var countdownFraction: Float = 0.0f // 0..1 (visible only when > 0 and < 0.999)

    private val outerHaloPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.FILL
    }
    private val innerHaloPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.FILL
    }
    private val corePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.FILL
    }
    private val ringTrackPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        color = Color.parseColor("#28FFFFFF")
    }
    private val ringArcPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeCap = Paint.Cap.ROUND
        color = Color.parseColor("#FF8AB4F8")
    }
    private val micFillPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.FILL
        color = Color.parseColor("#FF0B192C")
    }
    private val micStrokePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeCap = Paint.Cap.ROUND
        color = Color.parseColor("#FF0B192C")
    }

    private val arcRect = RectF()
    private val micCapsuleRect = RectF()
    private val micUArcRect = RectF()

    fun setState(newState: State) {
        state = newState
        if (newState != State.LISTENING) {
            smoothEnergy = 0f
            countdownFraction = 0f
        }
        invalidate()
    }

    fun setCountdownFraction(fraction: Float) {
        val clamped = fraction.coerceIn(0f, 1f)
        if (kotlin.math.abs(clamped - countdownFraction) < 0.004f) return
        countdownFraction = clamped
        invalidate()
    }

    fun pushRms(rms: Float) {
        val target = ((rms - 0.005f) * 8.5f).coerceIn(0f, 1f)
        smoothEnergy = if (target > smoothEnergy) {
            smoothEnergy * 0.35f + target * 0.65f
        } else {
            smoothEnergy * 0.80f + target * 0.20f
        }
        idlePhase += 0.14f
        invalidate()
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        val w = width.toFloat()
        val h = height.toFloat()
        val size = min(w, h)
        if (size <= 0f) return

        val cx = w * 0.5f
        val cy = h * 0.5f
        val coreR = size * 0.31f
        val breathe = 0.5f + 0.5f * sin(idlePhase)

        when (state) {
            State.LISTENING -> {
                val pulse = (0.15f * breathe + 0.85f * smoothEnergy).coerceIn(0f, 1f)

                // Outer translucent ambient halo
                val outerR = coreR * (1.22f + 0.36f * pulse)
                outerHaloPaint.color = Color.argb((26 + (42 * pulse).toInt()).coerceIn(0, 90), 138, 180, 248)
                canvas.drawCircle(cx, cy, outerR, outerHaloPaint)

                // Inner tighter glow ring
                val innerR = coreR * (1.10f + 0.20f * pulse)
                innerHaloPaint.color = Color.argb((44 + (58 * pulse).toInt()).coerceIn(0, 120), 138, 180, 248)
                canvas.drawCircle(cx, cy, innerR, innerHaloPaint)

                // Core Material You Google Blue orb
                corePaint.color = Color.parseColor("#FF8AB4F8")
                canvas.drawCircle(cx, cy, coreR, corePaint)

                // Circular auto-stop countdown ring around orb perimeter
                if (countdownFraction > 0.005f && countdownFraction < 0.995f) {
                    val strokeW = size * 0.036f
                    val ringR = coreR + strokeW * 1.45f
                    ringTrackPaint.strokeWidth = strokeW
                    ringArcPaint.strokeWidth = strokeW
                    ringArcPaint.color = Color.parseColor("#FFA8C7FA")
                    arcRect.set(cx - ringR, cy - ringR, cx + ringR, cy + ringR)
                    canvas.drawArc(arcRect, 0f, 360f, false, ringTrackPaint)
                    canvas.drawArc(arcRect, -90f, 360f * countdownFraction, false, ringArcPaint)
                }

                micFillPaint.color = Color.parseColor("#FF0B192C")
                micStrokePaint.color = Color.parseColor("#FF0B192C")
                drawMicVector(canvas, cx, cy, coreR * 0.56f)
            }

            State.FINALIZING -> {
                outerHaloPaint.color = Color.argb(40, 129, 201, 149)
                canvas.drawCircle(cx, cy, coreR * 1.24f, outerHaloPaint)
                corePaint.color = Color.parseColor("#FF81C995")
                canvas.drawCircle(cx, cy, coreR, corePaint)

                // Clean checkmark icon
                micStrokePaint.color = Color.parseColor("#FF0D2818")
                micStrokePaint.strokeWidth = coreR * 0.14f
                val s = coreR * 0.42f
                canvas.drawLine(cx - s * 0.72f, cy + s * 0.05f, cx - s * 0.15f, cy + s * 0.58f, micStrokePaint)
                canvas.drawLine(cx - s * 0.15f, cy + s * 0.58f, cx + s * 0.78f, cy - s * 0.48f, micStrokePaint)
            }

            State.IDLE -> {
                corePaint.color = Color.parseColor("#FF2D3038")
                canvas.drawCircle(cx, cy, coreR, corePaint)
                micFillPaint.color = Color.parseColor("#FFE8EAED")
                micStrokePaint.color = Color.parseColor("#FFE8EAED")
                drawMicVector(canvas, cx, cy, coreR * 0.56f)
            }
        }
    }

    private fun drawMicVector(canvas: Canvas, cx: Float, cy: Float, s: Float) {
        val stroke = s * 0.16f
        micStrokePaint.strokeWidth = stroke

        // Capsule body
        val capW = s * 0.52f
        val capTop = cy - s * 0.85f
        val capBottom = cy + s * 0.18f
        micCapsuleRect.set(cx - capW * 0.5f, capTop, cx + capW * 0.5f, capBottom)
        canvas.drawRoundRect(micCapsuleRect, capW * 0.5f, capW * 0.5f, micFillPaint)

        // U-cradle arc around capsule
        val uR = s * 0.52f
        val uCy = cy - s * 0.06f
        micUArcRect.set(cx - uR, uCy - uR, cx + uR, uCy + uR)
        canvas.drawArc(micUArcRect, 0f, 180f, false, micStrokePaint)

        // Stem + base bar
        val stemTop = uCy + uR
        val stemBottom = cy + s * 0.78f
        canvas.drawLine(cx, stemTop, cx, stemBottom, micStrokePaint)
        canvas.drawLine(cx - s * 0.36f, stemBottom, cx + s * 0.36f, stemBottom, micStrokePaint)
    }
}

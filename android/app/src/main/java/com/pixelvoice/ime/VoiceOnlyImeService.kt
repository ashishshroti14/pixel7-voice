package com.pixelvoice.ime

import android.content.Context
import android.graphics.Color
import android.graphics.Typeface
import android.inputmethodservice.InputMethodService
import android.os.Build
import android.os.Handler
import android.os.Looper
import android.os.SystemClock
import android.os.VibrationEffect
import android.os.Vibrator
import android.os.VibratorManager
import android.text.TextUtils
import android.util.TypedValue
import android.view.Gravity
import android.view.MotionEvent
import android.view.View
import android.view.inputmethod.EditorInfo
import android.view.inputmethod.InputMethodManager
import android.widget.LinearLayout
import android.widget.TextView
import com.pixelvoice.engine.SessionTelemetry
import com.pixelvoice.engine.VoiceEngine
import kotlin.math.max

/**
 * Sleek, low-profile, UPI-safe Material You Voice Dock (~136dp tall).
 *
 * - ZERO AccessibilityService, ZERO SYSTEM_ALERT_WINDOW, ZERO INTERNET permission.
 * - Keeps Gboard untouched as default keyboard.
 * - Centered breathing Material You Mic Orb with circular auto-stop countdown arc.
 * - Zero debug clutter or duplicate preview box — just a whisper-quiet 1-line live stream
 *   above the orb that clears as soon as each clause commits into your app.
 * - 1-tap Undo Last Clause, hold-to-repeat Word Backspace, smart Send/Enter, and optional
 *   sub-millisecond disfluency cleaner ("uh"/"um"/stutters).
 */
class VoiceOnlyImeService : InputMethodService(), VoiceEngine.Listener {

    private enum class AutoStopMode(val label: String, val silenceMs: Long, val idleMs: Long) {
        FAST_2_5S("Auto 2.5s", 2500L, 6500L),
        RELAXED_4S("Auto 4s", 4000L, 8000L),
        MANUAL("Manual", 0L, 0L);

        fun next(): AutoStopMode = values()[(ordinal + 1) % values().size]
    }

    private enum class PendingAction {
        NONE,
        RETURN_TO_GBOARD,
        SEND_AND_RETURN,
        RESTART_WITH_NEW_LANG
    }

    companion object {
        private const val PREFS_NAME = "pixelvoice_ime_prefs"
        private const val KEY_AUTO_STOP_MODE = "auto_stop_mode"
        private const val KEY_CLEAN_FILLERS = "clean_fillers"
        private const val KEY_LANG_MODE = "lang_mode"
        private const val TICK_INTERVAL_MS = 40L
        private const val FINALIZE_WATCHDOG_MS = 8000L
    }

    private val mainHandler = Handler(Looper.getMainLooper())

    private lateinit var whisperLine: TextView
    private lateinit var orbView: BreathingOrbView
    private lateinit var undoBtn: DockIconView
    private lateinit var sendBtn: DockIconView
    private lateinit var langToggle: TextView
    private lateinit var autoStopToggle: TextView
    private lateinit var cleanToggle: TextView

    private var autoStopMode: AutoStopMode = AutoStopMode.FAST_2_5S
    private var cleanFillersEnabled: Boolean = true
    private var languageMode: VoiceEngine.LanguageMode = VoiceEngine.LanguageMode.ENGLISH
    private var hinglishAvailable: Boolean = false

    private var active = false
    private var micReady = false
    private var finalizing = false
    private var pendingAction = PendingAction.NONE
    private var lastCommittedFull = ""
    private var lastPartialText = ""
    private var hasActiveComposing = false
    private var clauseBeforeCursor: CharSequence? = null
    private val committedLengths = ArrayDeque<Int>()
    private var isSearchField = false
    private var isSingleLineField = false

    private var sessionStartMs = 0L
    private var sessionRequestMs = 0L
    private var micOpenMs = 0L
    private var stopRequestedMs = 0L
    private var stopTriggeredByAuto = false
    private var lastSpeechMs = 0L
    private var lastWordChangeMs = 0L
    private var hasSpokenAny = false
    private var hasEmittedText = false
    private var backspaceHeld = false

    // Per-session timing telemetry
    private var sessionPartialCount = 0
    private var sessionMaxChunkMs = 0.0
    private var sessionMaxDecodeMs = 0.0
    private var sessionFinalizeMs = 0.0
    private var sessionWordsCommitted = 0
    private var sessionCharsCommitted = 0
    private var sessionMaxRms = 0f
    private var sessionTelemetryFlushed = true

    private val countdownTickRunnable = object : Runnable {
        override fun run() {
            if (!active || finalizing) return
            val mode = autoStopMode
            if (mode == AutoStopMode.MANUAL) {
                orbView.setCountdownFraction(0f)
                return
            }

            val now = SystemClock.uptimeMillis()
            val vadTimeoutMs = if (hasSpokenAny) mode.silenceMs else mode.idleMs
            val vadRefMs = if (hasSpokenAny) lastSpeechMs else sessionStartMs
            val vadElapsed = now - vadRefMs

            // Neural "no-new-words" backstop: even if loud fan/AC/AGC ambient noise keeps
            // energy VAD active, if Parakeet has produced ZERO new words for (silenceMs + 1.5s),
            // auto-stop cleanly instead of listening forever!
            val wordTimeoutMs = mode.silenceMs + 1500L
            val wordElapsed = if (hasEmittedText) (now - lastWordChangeMs) else 0L

            if (vadElapsed >= vadTimeoutMs || (hasEmittedText && wordElapsed >= wordTimeoutMs)) {
                orbView.setCountdownFraction(0f)
                stopListeningAndThen(PendingAction.RETURN_TO_GBOARD, fromAutoStop = true)
                return
            }

            // Smooth circular countdown arc driven by whichever timer is closer to auto-stopping
            val vadShow = if (hasSpokenAny) 550L else 1500L
            val vadFrac = if (vadElapsed > vadShow) {
                1.0f - ((vadElapsed - vadShow).toFloat() / max(1L, vadTimeoutMs - vadShow).toFloat())
            } else {
                1.0f
            }
            val wordShow = 1800L
            val wordFrac = if (hasEmittedText && wordElapsed > wordShow) {
                1.0f - ((wordElapsed - wordShow).toFloat() / max(1L, wordTimeoutMs - wordShow).toFloat())
            } else {
                1.0f
            }
            val minFrac = minOf(vadFrac, wordFrac)
            if (minFrac < 1.0f) {
                orbView.setCountdownFraction(minFrac.coerceIn(0f, 1f))
            } else {
                orbView.setCountdownFraction(0f)
            }

            mainHandler.postDelayed(this, TICK_INTERVAL_MS)
        }
    }

    private val finalizeWatchdogRunnable = Runnable {
        if (finalizing) {
            // Preserve any live composing words already visible in the field instead of dropping them
            if (hasActiveComposing) {
                currentInputConnection?.finishComposingText()
                hasActiveComposing = false
                clauseBeforeCursor = null
            }
            flushSessionTelemetry()
            finalizing = false
            executePendingAction()
        }
    }

    private val backspaceRepeatRunnable = object : Runnable {
        override fun run() {
            if (!backspaceHeld) return
            deleteSingleChar()
            mainHandler.postDelayed(this, 75L)
        }
    }

    private fun dp(v: Int): Int =
        TypedValue.applyDimension(TypedValue.COMPLEX_UNIT_DIP, v.toFloat(), resources.displayMetrics).toInt()

    private fun loadPrefs() {
        val prefs = getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
        val saved = prefs.getString(KEY_AUTO_STOP_MODE, AutoStopMode.FAST_2_5S.name)
        autoStopMode = AutoStopMode.values().firstOrNull { it.name == saved } ?: AutoStopMode.FAST_2_5S
        cleanFillersEnabled = prefs.getBoolean(KEY_CLEAN_FILLERS, true)
        hinglishAvailable = VoiceEngine.isModelInstalled(this, VoiceEngine.LanguageMode.HINGLISH)
        val savedLang = VoiceEngine.LanguageMode.fromPref(prefs.getString(KEY_LANG_MODE, "en"))
        languageMode = if (savedLang == VoiceEngine.LanguageMode.HINGLISH && !hinglishAvailable) {
            VoiceEngine.LanguageMode.ENGLISH
        } else {
            savedLang
        }
    }

    private fun savePrefs() {
        getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
            .edit()
            .putString(KEY_AUTO_STOP_MODE, autoStopMode.name)
            .putBoolean(KEY_CLEAN_FILLERS, cleanFillersEnabled)
            .putString(KEY_LANG_MODE, languageMode.prefId)
            .apply()
    }

    private fun haptic(heavy: Boolean = false) {
        try {
            val vibrator = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
                val vm = getSystemService(Context.VIBRATOR_MANAGER_SERVICE) as? VibratorManager
                vm?.defaultVibrator
            } else {
                @Suppress("DEPRECATION")
                getSystemService(Context.VIBRATOR_SERVICE) as? Vibrator
            } ?: return

            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                val effectId = if (heavy) VibrationEffect.EFFECT_CLICK else VibrationEffect.EFFECT_TICK
                vibrator.vibrate(VibrationEffect.createPredefined(effectId))
            } else {
                @Suppress("DEPRECATION")
                vibrator.vibrate(if (heavy) 22L else 10L)
            }
        } catch (_: Exception) {
        }
    }

    private fun makeDockIcon(
        type: DockIconView.IconType,
        sizeDp: Int = 44,
        bgHex: String = "#FF24262C",
        fgHex: String = "#FFE8EAED"
    ): DockIconView =
        DockIconView(this, type, bgHex, fgHex).apply {
            layoutParams = LinearLayout.LayoutParams(dp(sizeDp), dp(sizeDp))
        }

    override fun onCreateInputView(): View {
        loadPrefs()

        val root = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setBackgroundColor(Color.parseColor("#FF16171B"))
            setPadding(0, 0, 0, dp(10))
            gravity = Gravity.CENTER_HORIZONTAL
        }

        // Subtle 1dp hairline top divider separating dock from app content
        root.addView(View(this).apply {
            setBackgroundColor(Color.parseColor("#1AFFFFFF"))
            layoutParams = LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, dp(1))
        })

        // 1. Single-line whisper stream (transparent, zero box clutter; clears once committed)
        whisperLine = TextView(this).apply {
            text = "Listening"
            setTextColor(Color.parseColor("#FF8E939C"))
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 12.5f)
            gravity = Gravity.CENTER
            maxLines = 1
            ellipsize = TextUtils.TruncateAt.START
            setPadding(dp(22), dp(8), dp(22), dp(2))
            layoutParams = LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT,
                LinearLayout.LayoutParams.WRAP_CONTENT
            )
        }
        root.addView(whisperLine)

        // 2. Centered symmetrical 5-control dock: [⌨]  [↶]   [Breathing Orb]   [⌫]  [↵]
        val dockRow = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER
            setPadding(dp(16), dp(2), dp(16), dp(2))
            layoutParams = LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT,
                dp(82)
            )
        }

        val gboardBtn = makeDockIcon(DockIconView.IconType.KEYBOARD).apply {
            contentDescription = "Back to Gboard"
            setOnClickListener {
                haptic()
                if (active) {
                    stopListeningAndThen(PendingAction.RETURN_TO_GBOARD)
                } else {
                    switchBackToGboard()
                }
            }
        }

        undoBtn = makeDockIcon(DockIconView.IconType.UNDO).apply {
            contentDescription = "Undo last sentence"
            alpha = 0.35f
            isEnabled = false
            setOnClickListener {
                undoLastClause()
            }
        }

        orbView = BreathingOrbView(this).apply {
            contentDescription = "Stop dictation"
            layoutParams = LinearLayout.LayoutParams(dp(80), dp(80))
            setOnClickListener {
                haptic(heavy = true)
                if (active) {
                    stopListeningAndThen(PendingAction.RETURN_TO_GBOARD)
                } else if (!finalizing) {
                    startListening()
                }
            }
            setOnLongClickListener {
                cycleAutoStopMode()
                true
            }
        }

        val backspaceBtn = makeDockIcon(DockIconView.IconType.BACKSPACE).apply {
            contentDescription = "Backspace"
            setOnTouchListener { v, ev ->
                when (ev.action) {
                    MotionEvent.ACTION_DOWN -> {
                        v.animate().scaleX(0.90f).scaleY(0.90f).setDuration(70).start()
                        backspaceHeld = true
                        haptic()
                        deleteSingleChar()
                        mainHandler.postDelayed(backspaceRepeatRunnable, 360L)
                        true
                    }
                    MotionEvent.ACTION_UP, MotionEvent.ACTION_CANCEL -> {
                        v.animate().scaleX(1.0f).scaleY(1.0f).setDuration(110).start()
                        backspaceHeld = false
                        mainHandler.removeCallbacks(backspaceRepeatRunnable)
                        true
                    }
                    else -> false
                }
            }
        }

        sendBtn = makeDockIcon(DockIconView.IconType.ENTER, bgHex = "#FF1A73E8", fgHex = "#FFFFFFFF").apply {
            contentDescription = "Send or Enter"
            setOnClickListener {
                haptic(heavy = true)
                if (active) {
                    stopListeningAndThen(PendingAction.SEND_AND_RETURN)
                } else {
                    performEnterOrSend()
                    switchBackToGboard()
                }
            }
        }

        fun spacer(weight: Float = 1f) = View(this).apply {
            layoutParams = LinearLayout.LayoutParams(0, 1, weight)
        }

        dockRow.addView(gboardBtn)
        dockRow.addView(spacer(0.65f))
        dockRow.addView(undoBtn)
        dockRow.addView(spacer(0.85f))
        dockRow.addView(orbView)
        dockRow.addView(spacer(0.85f))
        dockRow.addView(backspaceBtn)
        dockRow.addView(spacer(0.65f))
        dockRow.addView(sendBtn)
        root.addView(dockRow)

        // 3. Quiet minimal footer micro-toggles: EN/Hinglish · Auto 2.5s · Clean: On
        val footerRow = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER
            layoutParams = LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT,
                LinearLayout.LayoutParams.WRAP_CONTENT
            )
        }

        langToggle = TextView(this).apply {
            text = languageMode.label
            typeface = Typeface.DEFAULT_BOLD
            setTextColor(
                Color.parseColor(
                    if (languageMode == VoiceEngine.LanguageMode.HINGLISH) "#FFFDD663" else "#FF8AB4F8"
                )
            )
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 11.5f)
            setPadding(dp(10), dp(4), dp(10), dp(2))
            visibility = if (hinglishAvailable) View.VISIBLE else View.GONE
            setOnClickListener { toggleLanguageMode() }
        }

        val dot0 = TextView(this).apply {
            text = "·"
            setTextColor(Color.parseColor("#FF4E525A"))
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 12f)
            visibility = if (hinglishAvailable) View.VISIBLE else View.GONE
        }

        autoStopToggle = TextView(this).apply {
            text = autoStopMode.label
            setTextColor(Color.parseColor("#FF7D828A"))
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 11.5f)
            setPadding(dp(10), dp(4), dp(10), dp(2))
            setOnClickListener { cycleAutoStopMode() }
        }

        val dot = TextView(this).apply {
            text = "·"
            setTextColor(Color.parseColor("#FF4E525A"))
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 12f)
        }

        cleanToggle = TextView(this).apply {
            text = if (cleanFillersEnabled) "Clean: On" else "Clean: Off"
            setTextColor(
                Color.parseColor(if (cleanFillersEnabled) "#FF8AB4F8" else "#FF7D828A")
            )
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 11.5f)
            setPadding(dp(10), dp(4), dp(10), dp(2))
            setOnClickListener {
                cleanFillersEnabled = !cleanFillersEnabled
                savePrefs()
                text = if (cleanFillersEnabled) "Clean: On" else "Clean: Off"
                setTextColor(
                    Color.parseColor(if (cleanFillersEnabled) "#FF8AB4F8" else "#FF7D828A")
                )
                haptic()
            }
        }

        footerRow.addView(langToggle)
        footerRow.addView(dot0)
        footerRow.addView(autoStopToggle)
        footerRow.addView(dot)
        footerRow.addView(cleanToggle)
        root.addView(footerRow)

        return root
    }

    private fun toggleLanguageMode() {
        if (!hinglishAvailable) return
        languageMode = languageMode.toggle()
        savePrefs()
        langToggle.text = languageMode.label
        langToggle.setTextColor(
            Color.parseColor(
                if (languageMode == VoiceEngine.LanguageMode.HINGLISH) "#FFFDD663" else "#FF8AB4F8"
            )
        )
        haptic(heavy = true)
        if (active) {
            stopListeningAndThen(PendingAction.RESTART_WITH_NEW_LANG)
        } else if (!finalizing) {
            startListening()
        }
    }

    private fun cycleAutoStopMode() {
        autoStopMode = autoStopMode.next()
        savePrefs()
        if (::autoStopToggle.isInitialized) {
            autoStopToggle.text = autoStopMode.label
        }
        haptic()
        if (active && !finalizing) {
            val now = SystemClock.uptimeMillis()
            lastSpeechMs = now
            lastWordChangeMs = now
            mainHandler.removeCallbacks(countdownTickRunnable)
            orbView.setCountdownFraction(0f)
            if (autoStopMode != AutoStopMode.MANUAL) {
                mainHandler.postDelayed(countdownTickRunnable, TICK_INTERVAL_MS)
            }
        }
    }

    private fun syncUndoButton() {
        if (!::undoBtn.isInitialized) return
        val hasUndo = committedLengths.isNotEmpty()
        undoBtn.isEnabled = hasUndo
        undoBtn.alpha = if (hasUndo) 1.0f else 0.35f
    }

    private fun undoLastClause() {
        val ic = currentInputConnection ?: return
        if (hasActiveComposing) {
            ic.setComposingText("", 1)
            ic.finishComposingText()
            hasActiveComposing = false
            clauseBeforeCursor = null
        }
        val len = committedLengths.removeLastOrNull() ?: return
        ic.deleteSurroundingText(len, 0)
        haptic()
        syncUndoButton()
        markSpeechActivity()
    }

    override fun onStartInputView(info: EditorInfo?, restarting: Boolean) {
        super.onStartInputView(info, restarting)
        committedLengths.clear()
        syncUndoButton()
        isSearchField = ImeTextHelper.isSearchOrQueryField(info?.imeOptions ?: 0, info?.inputType ?: 0)
        isSingleLineField = ImeTextHelper.isSingleLineField(info?.inputType ?: 0)
        updateSendIcon(info)
        startListening()
    }

    override fun onFinishInputView(finishingInput: Boolean) {
        mainHandler.removeCallbacks(countdownTickRunnable)
        mainHandler.removeCallbacks(finalizeWatchdogRunnable)
        mainHandler.removeCallbacks(backspaceRepeatRunnable)
        backspaceHeld = false
        pendingAction = PendingAction.NONE
        finalizing = false
        if (hasActiveComposing) {
            currentInputConnection?.finishComposingText()
            hasActiveComposing = false
            clauseBeforeCursor = null
        }
        if (active) {
            active = false
            VoiceEngine.stopLiveDictation()
        }
        flushSessionTelemetry()
        VoiceEngine.trimMemory()
        super.onFinishInputView(finishingInput)
    }

    override fun onTrimMemory(level: Int) {
        super.onTrimMemory(level)
        if (!active && !finalizing) {
            VoiceEngine.trimMemory()
        }
    }

    override fun onUpdateSelection(
        oldSelStart: Int,
        oldSelEnd: Int,
        newSelStart: Int,
        newSelEnd: Int,
        candidatesStart: Int,
        candidatesEnd: Int
    ) {
        super.onUpdateSelection(oldSelStart, oldSelEnd, newSelStart, newSelEnd, candidatesStart, candidatesEnd)
        if (!hasActiveComposing) {
            clauseBeforeCursor = null
        }
    }

    private fun updateSendIcon(info: EditorInfo?) {
        if (!::sendBtn.isInitialized) return
        val action = (info?.imeOptions ?: 0) and EditorInfo.IME_MASK_ACTION
        sendBtn.icon = when (action) {
            EditorInfo.IME_ACTION_SEND -> DockIconView.IconType.SEND
            EditorInfo.IME_ACTION_SEARCH -> DockIconView.IconType.SEARCH
            else -> DockIconView.IconType.ENTER
        }
    }

    private fun startListening() {
        if (active) return
        mainHandler.removeCallbacks(finalizeWatchdogRunnable)
        mainHandler.removeCallbacks(countdownTickRunnable)
        active = true
        micReady = false
        finalizing = false
        pendingAction = PendingAction.NONE
        lastCommittedFull = ""
        lastPartialText = ""
        hasActiveComposing = false
        clauseBeforeCursor = null
        hasSpokenAny = false
        hasEmittedText = false
        sessionRequestMs = SystemClock.uptimeMillis()
        sessionStartMs = sessionRequestMs
        micOpenMs = 0L
        stopRequestedMs = 0L
        stopTriggeredByAuto = false
        lastSpeechMs = sessionStartMs
        lastWordChangeMs = sessionStartMs
        sessionPartialCount = 0
        sessionMaxChunkMs = 0.0
        sessionMaxDecodeMs = 0.0
        sessionFinalizeMs = 0.0
        sessionWordsCommitted = 0
        sessionCharsCommitted = 0
        sessionMaxRms = 0f
        sessionTelemetryFlushed = false

        // Stay subtle until AAudio is actually capturing (prevents dropped opening words!)
        whisperLine.text = "Starting..."
        whisperLine.setTextColor(Color.parseColor("#FF7D828A"))
        orbView.setState(BreathingOrbView.State.IDLE)
        orbView.setCountdownFraction(0f)

        VoiceEngine.startLiveDictation(this, this, languageMode)
    }

    override fun onMicReady() {
        if (!active || finalizing) return
        micReady = true
        val now = SystemClock.uptimeMillis()
        micOpenMs = max(0L, now - sessionRequestMs)
        sessionStartMs = now
        lastSpeechMs = now
        lastWordChangeMs = now

        whisperLine.text = if (languageMode == VoiceEngine.LanguageMode.HINGLISH) "Listening · Hinglish" else "Listening"
        whisperLine.setTextColor(Color.parseColor("#FF8E939C"))
        orbView.setState(BreathingOrbView.State.LISTENING)
        orbView.setCountdownFraction(0f)
        haptic()

        mainHandler.removeCallbacks(countdownTickRunnable)
        if (autoStopMode != AutoStopMode.MANUAL) {
            mainHandler.postDelayed(countdownTickRunnable, TICK_INTERVAL_MS)
        }
    }

    private fun stopListeningAndThen(action: PendingAction, fromAutoStop: Boolean = false) {
        mainHandler.removeCallbacks(countdownTickRunnable)
        if (!active) {
            pendingAction = action
            executePendingAction()
            return
        }
        active = false
        finalizing = true
        pendingAction = action
        stopRequestedMs = SystemClock.uptimeMillis()
        stopTriggeredByAuto = fromAutoStop
        whisperLine.text = "Finishing..."
        orbView.setState(BreathingOrbView.State.FINALIZING)

        VoiceEngine.stopLiveDictation()
        mainHandler.removeCallbacks(finalizeWatchdogRunnable)
        mainHandler.postDelayed(finalizeWatchdogRunnable, FINALIZE_WATCHDOG_MS)
    }

    private fun flushSessionTelemetry() {
        if (sessionTelemetryFlushed) return
        sessionTelemetryFlushed = true
        val now = SystemClock.uptimeMillis()
        val durMs = max(0L, now - sessionStartMs)
        val stopToCommit = if (stopRequestedMs > 0L) max(0L, now - stopRequestedMs) else 0L
        SessionTelemetry.record(
            this,
            SessionTelemetry.SessionRecord(
                timestampMs = System.currentTimeMillis(),
                durationMs = durMs,
                micOpenMs = micOpenMs,
                partialCount = sessionPartialCount,
                maxChunkMs = sessionMaxChunkMs,
                maxDecodeMs = sessionMaxDecodeMs,
                finalizeMs = sessionFinalizeMs,
                stopToCommitMs = stopToCommit,
                wordsCommitted = sessionWordsCommitted,
                charsCommitted = sessionCharsCommitted,
                autoStopped = stopTriggeredByAuto,
                maxRms = sessionMaxRms
            )
        )
    }

    private fun markSpeechActivity() {
        hasSpokenAny = true
        lastSpeechMs = SystemClock.uptimeMillis()
    }

    private fun clearActiveComposing() {
        if (hasActiveComposing) {
            currentInputConnection?.setComposingText("", 1)
            currentInputConnection?.finishComposingText()
            hasActiveComposing = false
            clauseBeforeCursor = null
        }
    }

    private fun updateLiveComposing(tail: String) {
        val ic = currentInputConnection ?: return
        var cleaned = if (cleanFillersEnabled) ImeTextHelper.cleanDisfluencies(tail) else tail.trim()
        // Never leak an explicit trailing "stop listening/dictating" phrase into the live text box
        cleaned = ImeTextHelper.parseVoiceStopCommand(cleaned).textToCommit
        if (cleaned.isEmpty()) {
            clearActiveComposing()
            return
        }

        // Snapshot text before cursor ONCE when starting a new composing clause
        if (!hasActiveComposing) {
            clauseBeforeCursor = ic.getTextBeforeCursor(4, 0)
        }
        val before = clauseBeforeCursor
        val charBefore = if (!before.isNullOrEmpty()) before[before.length - 1] else null
        val formatted = ImeTextHelper.formatForCommit(cleaned, charBefore, before)
        if (formatted.isNotEmpty()) {
            ic.setComposingText(formatted, 1)
            hasActiveComposing = true
        } else {
            clearActiveComposing()
        }
    }

    private fun commitCleanDelta(delta: String) {
        val ic = currentInputConnection ?: return
        var cleaned = if (cleanFillersEnabled) ImeTextHelper.cleanDisfluencies(delta) else delta.trim()
        cleaned = ImeTextHelper.applyFieldPunctuation(cleaned, isSearchField, isSingleLineField)
        if (cleaned.isEmpty()) {
            clearActiveComposing()
            return
        }

        // Reuse the pre-composing anchor when replacing an active composing span!
        val before = if (hasActiveComposing) clauseBeforeCursor else ic.getTextBeforeCursor(4, 0)
        val charBefore = if (!before.isNullOrEmpty()) before[before.length - 1] else null
        val formatted = ImeTextHelper.formatForCommit(cleaned, charBefore, before)
        if (formatted.isNotEmpty()) {
            ic.commitText(formatted, 1)
            hasActiveComposing = false
            clauseBeforeCursor = null
            committedLengths.addLast(formatted.length)
            if (committedLengths.size > 20) committedLengths.removeFirst()
            sessionCharsCommitted += formatted.length
            sessionWordsCommitted += cleaned.split(Regex("""\s+""")).count { it.isNotEmpty() }
            syncUndoButton()
        } else {
            clearActiveComposing()
        }
    }

    private fun deleteSingleChar() {
        val ic = currentInputConnection ?: return
        if (hasActiveComposing) {
            ic.finishComposingText()
            hasActiveComposing = false
            clauseBeforeCursor = null
            // Advance lastCommittedFull so subsequent partials do NOT re-type the finished clause
            if (lastPartialText.isNotEmpty()) {
                lastCommittedFull = if (lastCommittedFull.isEmpty()) lastPartialText else "$lastCommittedFull $lastPartialText"
                lastPartialText = ""
            }
        }
        val selected = ic.getSelectedText(0)
        if (!selected.isNullOrEmpty()) {
            ic.commitText("", 1)
        } else {
            ic.deleteSurroundingText(1, 0)
        }
    }

    private fun performEnterOrSend() {
        val ic = currentInputConnection ?: return
        val info = currentInputEditorInfo
        val imeOpts = info?.imeOptions ?: 0
        val action = imeOpts and EditorInfo.IME_MASK_ACTION
        val noEnterAction = (imeOpts and EditorInfo.IME_FLAG_NO_ENTER_ACTION) != 0
        if (!noEnterAction && action != EditorInfo.IME_ACTION_NONE && action != EditorInfo.IME_ACTION_UNSPECIFIED) {
            if (ic.performEditorAction(action)) return
        }
        ic.commitText("\n", 1)
    }

    private fun executePendingAction() {
        val action = pendingAction
        pendingAction = PendingAction.NONE
        when (action) {
            PendingAction.RETURN_TO_GBOARD -> {
                haptic()
                switchBackToGboard()
            }
            PendingAction.SEND_AND_RETURN -> {
                performEnterOrSend()
                haptic()
                switchBackToGboard()
            }
            PendingAction.RESTART_WITH_NEW_LANG -> {
                startListening()
            }
            PendingAction.NONE -> {
                orbView.setState(BreathingOrbView.State.IDLE)
                whisperLine.text = "Tap mic to speak"
            }
        }
    }

    private fun switchBackToGboard() {
        if (switchToPreviousInputMethod()) return
        if (switchToNextInputMethod(false)) return
        val imm = getSystemService(Context.INPUT_METHOD_SERVICE) as? InputMethodManager
        imm?.showInputMethodPicker()
    }

    override fun onVadState(isSpeech: Boolean) {
        if (!active || finalizing) return
        if (isSpeech) {
            markSpeechActivity()
        }
    }

    override fun onPartial(update: VoiceEngine.StreamUpdate) {
        if (!active || finalizing) return
        if (update.chunkMs > sessionMaxChunkMs) sessionMaxChunkMs = update.chunkMs
        if (update.decodeMs > sessionMaxDecodeMs) sessionMaxDecodeMs = update.decodeMs
        val full = update.text.trim()
        if (full.isEmpty()) return
        // Stream live composing text directly into the app's input field as you speak!
        val tail = ImeTextHelper.extractDelta(full, lastCommittedFull)
        if (tail.isEmpty()) return
        if (tail != lastPartialText) {
            lastPartialText = tail
            sessionPartialCount++
            hasEmittedText = true
            lastWordChangeMs = SystemClock.uptimeMillis()
            markSpeechActivity()
            updateLiveComposing(tail)
        }
        whisperLine.setTextColor(Color.parseColor("#FF8E939C"))
        whisperLine.text = if (update.chunkMs >= 20.0) {
            "Live · ${update.chunkMs.toInt()} ms"
        } else {
            "Listening"
        }
    }

    override fun onFinal(update: VoiceEngine.StreamUpdate) {
        if (!active && !finalizing) return
        if (finalizing) {
            sessionFinalizeMs = update.chunkMs
        } else if (update.chunkMs > sessionMaxChunkMs) {
            sessionMaxChunkMs = update.chunkMs
        }
        if (update.decodeMs > sessionMaxDecodeMs) sessionMaxDecodeMs = update.decodeMs

        val full = update.text.trim()
        if (full.isEmpty()) {
            clearActiveComposing()
            return
        }
        val rawDelta = ImeTextHelper.extractDelta(full, lastCommittedFull)
        if (rawDelta.isEmpty()) {
            clearActiveComposing()
            return
        }
        lastCommittedFull = full
        lastPartialText = ""
        hasEmittedText = true
        lastWordChangeMs = SystemClock.uptimeMillis()

        val parsed = ImeTextHelper.parseVoiceStopCommand(rawDelta)
        if (parsed.textToCommit.isNotEmpty()) {
            commitCleanDelta(parsed.textToCommit)
        } else {
            clearActiveComposing()
        }

        whisperLine.setTextColor(Color.parseColor("#FF8E939C"))
        whisperLine.text = if (active) "Listening" else ""
        if (active) markSpeechActivity()

        if (parsed.stopRequested && active) {
            stopListeningAndThen(PendingAction.RETURN_TO_GBOARD)
        }
    }

    override fun onStopped() {
        mainHandler.removeCallbacks(finalizeWatchdogRunnable)
        if (hasActiveComposing) {
            currentInputConnection?.finishComposingText()
            hasActiveComposing = false
            clauseBeforeCursor = null
        }
        flushSessionTelemetry()
        finalizing = false
        executePendingAction()
    }

    override fun onRms(rms: Float) {
        if (!active || finalizing) return
        if (rms > sessionMaxRms) sessionMaxRms = rms
        orbView.pushRms(rms)
    }

    override fun onError(msg: String) {
        mainHandler.removeCallbacks(countdownTickRunnable)
        mainHandler.removeCallbacks(finalizeWatchdogRunnable)
        if (hasActiveComposing) {
            currentInputConnection?.finishComposingText()
            hasActiveComposing = false
            clauseBeforeCursor = null
        }
        active = false
        finalizing = false
        pendingAction = PendingAction.NONE
        flushSessionTelemetry()
        whisperLine.setTextColor(Color.parseColor("#FFF28B82"))
        whisperLine.text = msg
        orbView.setState(BreathingOrbView.State.IDLE)
    }
}

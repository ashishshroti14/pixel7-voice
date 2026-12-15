package com.pixelvoice.ui

import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.graphics.Color
import android.os.Bundle
import android.util.Log
import android.widget.EditText
import android.widget.LinearLayout
import android.widget.TextView
import androidx.appcompat.app.AppCompatActivity
import com.pixelvoice.accessibility.TextInsertion
import com.pixelvoice.engine.VoiceEngine

/**
 * Automated ADB end-to-end verification target.
 * Launches with pre-populated EditText ("Hello world", cursor at index 5) and feeds a test WAV
 * through the full VoiceEngine JNI -> libpixelvoice.so -> cursor-preserving injection path.
 */
class SmokeTestActivity : AppCompatActivity() {

    private lateinit var editText: EditText
    private lateinit var status: TextView
    private var lastCommittedFull = ""

    private val receiver = object : BroadcastReceiver() {
        override fun onReceive(context: Context?, intent: Intent?) {
            val text = intent?.getStringExtra("text") ?: return
            val injected = intent.getBooleanExtra("injected", false)
            val ms = intent.getDoubleExtra("chunk_ms", 0.0)
            if (!injected) {
                val res = TextInsertion.spliceAtCursor(
                    editText.text.toString(),
                    editText.selectionStart,
                    editText.selectionEnd,
                    text
                )
                editText.setText(res.newText)
                editText.setSelection(res.newCursor)
            }
            status.text = "PASS|${ms.toInt()}ms|${editText.text}"
            Log.i("PixelVoiceSmoke", "SMOKE_RESULT: ${editText.text} (${ms}ms)")
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        val layout = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setBackgroundColor(Color.parseColor("#FF121316"))
            setPadding(40, 80, 40, 40)
        }
        status = TextView(this).apply {
            text = "READY"
            setTextColor(Color.GREEN)
        }
        editText = EditText(this).apply {
            setText("Prefix: ")
            setSelection(text.length)
            setTextColor(Color.WHITE)
        }
        layout.addView(status)
        layout.addView(editText)
        setContentView(layout)
        editText.requestFocus()

        registerReceiver(receiver, IntentFilter("com.pixelvoice.TEST_RESULT"), RECEIVER_NOT_EXPORTED)

        val wav = intent.getStringExtra("wav_path")
        if (!wav.isNullOrBlank()) {
            status.text = "RUNNING"
            VoiceEngine.feedTestWav(this, wav, object : VoiceEngine.Listener {
                override fun onPartial(update: VoiceEngine.StreamUpdate) {
                    status.text = "PARTIAL|${update.text}"
                }
                override fun onFinal(update: VoiceEngine.StreamUpdate) {
                    val full = update.text.trim()
                    if (full.isEmpty()) return
                    val delta = if (lastCommittedFull.isNotEmpty() && full.startsWith(lastCommittedFull)) {
                        full.substring(lastCommittedFull.length).trim()
                    } else {
                        full
                    }
                    if (delta.isEmpty()) return
                    lastCommittedFull = full
                    val res = TextInsertion.spliceAtCursor(
                        editText.text.toString(),
                        editText.selectionStart,
                        editText.selectionEnd,
                        delta
                    )
                    editText.setText(res.newText)
                    editText.setSelection(res.newCursor)
                    status.text = "PASS|${update.chunkMs.toInt()}ms|${editText.text}"
                    Log.i("PixelVoiceSmoke", "SMOKE_FINAL=${editText.text}")
                }
                override fun onRms(rms: Float) {}
                override fun onError(msg: String) {
                    status.text = "FAIL|$msg"
                    Log.e("PixelVoiceSmoke", "SMOKE_ERROR=$msg")
                }
            })
        }
    }

    override fun onDestroy() {
        unregisterReceiver(receiver)
        super.onDestroy()
    }
}

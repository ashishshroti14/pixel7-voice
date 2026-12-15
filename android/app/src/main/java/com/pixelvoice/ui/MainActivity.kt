package com.pixelvoice.ui

import android.Manifest
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.graphics.Color
import android.graphics.Typeface
import android.graphics.drawable.GradientDrawable
import android.os.Bundle
import android.provider.Settings
import android.util.TypedValue
import android.view.inputmethod.InputMethodManager
import android.widget.Button
import android.widget.EditText
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView
import androidx.appcompat.app.AppCompatActivity
import androidx.core.app.ActivityCompat
import androidx.core.content.ContextCompat
import com.pixelvoice.engine.VoiceEngine

class MainActivity : AppCompatActivity() {

    private lateinit var statusText: TextView

    private fun dp(v: Int): Int =
        TypedValue.applyDimension(TypedValue.COMPLEX_UNIT_DIP, v.toFloat(), resources.displayMetrics).toInt()

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)

        val scroll = ScrollView(this).apply {
            setBackgroundColor(Color.parseColor("#FF121316"))
        }
        val layout = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(20), dp(36), dp(20), dp(32))
        }

        val title = TextView(this).apply {
            text = "PixelVoice — Tensor G2 Offline Voice"
            textSize = 20f
            typeface = Typeface.DEFAULT_BOLD
            setTextColor(Color.WHITE)
        }

        val subtitle = TextView(this).apply {
            text = "Parakeet TDT 0.6B v2 · Bare-Metal ARMv8.2 NEON"
            textSize = 13f
            setTextColor(Color.parseColor("#FF8AB4F8"))
            setPadding(0, dp(4), 0, dp(14))
        }

        statusText = TextView(this).apply {
            textSize = 13.5f
            setTextColor(Color.parseColor("#FFDADCE0"))
            setPadding(dp(14), dp(12), dp(14), dp(12))
            background = GradientDrawable().apply {
                setColor(Color.parseColor("#FF1E2026"))
                cornerRadius = dp(14).toFloat()
            }
        }

        val btnMic = Button(this).apply {
            text = "1. Grant Microphone Permission"
            setOnClickListener {
                ActivityCompat.requestPermissions(this@MainActivity, arrayOf(Manifest.permission.RECORD_AUDIO), 1)
            }
        }

        val btnIme = Button(this).apply {
            text = "2. Enable PixelVoice in Keyboard Settings"
            setOnClickListener {
                startActivity(Intent(Settings.ACTION_INPUT_METHOD_SETTINGS))
            }
        }

        val howTo = TextView(this).apply {
            text = "How to use anywhere (keeps Gboard default):\n" +
                "• Tap the keyboard icon at bottom-right (or hold Spacebar)\n" +
                "• Pick PixelVoice → speak naturally\n" +
                "• Pause 2.5s → commits & snaps right back to Gboard!"
            textSize = 13f
            setTextColor(Color.parseColor("#FFBDC1C6"))
            setPadding(dp(4), dp(16), dp(4), dp(12))
        }

        val testBox = EditText(this).apply {
            hint = "Tap here, switch to PixelVoice, and test auto-stop..."
            setTextColor(Color.WHITE)
            setHintTextColor(Color.parseColor("#FF80868B"))
            minLines = 3
            setPadding(dp(14), dp(14), dp(14), dp(14))
            background = GradientDrawable().apply {
                setColor(Color.parseColor("#FF1E2026"))
                cornerRadius = dp(12).toFloat()
            }
        }

        val btnPicker = Button(this).apply {
            text = "Open Keyboard Switcher Now"
            setOnClickListener {
                testBox.requestFocus()
                val imm = getSystemService(Context.INPUT_METHOD_SERVICE) as InputMethodManager
                imm.showInputMethodPicker()
            }
        }

        layout.addView(title)
        layout.addView(subtitle)
        layout.addView(statusText)
        layout.addView(btnMic, LinearLayout.LayoutParams(
            LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT
        ).apply { topMargin = dp(14) })
        layout.addView(btnIme, LinearLayout.LayoutParams(
            LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT
        ).apply { topMargin = dp(8) })
        layout.addView(howTo)
        layout.addView(testBox, LinearLayout.LayoutParams(
            LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT
        ))
        layout.addView(btnPicker, LinearLayout.LayoutParams(
            LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT
        ).apply { topMargin = dp(10) })

        scroll.addView(layout)
        setContentView(scroll)
    }

    override fun onResume() {
        super.onResume()
        refreshStatus()
    }

    private fun isVoiceImeEnabled(): Boolean {
        val imm = getSystemService(Context.INPUT_METHOD_SERVICE) as InputMethodManager
        return imm.enabledInputMethodList.any { it.packageName == packageName }
    }

    private fun refreshStatus() {
        val micOk = ContextCompat.checkSelfPermission(this, Manifest.permission.RECORD_AUDIO) == PackageManager.PERMISSION_GRANTED
        val imeOk = isVoiceImeEnabled()
        val enOk = VoiceEngine.isModelInstalled(this, VoiceEngine.LanguageMode.ENGLISH)
        val hiOk = VoiceEngine.isModelInstalled(this, VoiceEngine.LanguageMode.HINGLISH)

        statusText.text = buildString {
            appendLine("Privacy & Security:")
            appendLine("• 100% Offline (Zero INTERNET permission)")
            appendLine("• UPI/Banking Safe (Zero Accessibility · Zero Overlay)")
            appendLine("")
            appendLine("Setup Status:")
            appendLine("• English Model: ${if (enOk) "READY (Parakeet TDT 0.6B v2)" else "MISSING"}")
            appendLine("• Hinglish Model: ${if (hiOk) "READY (Roman Hinglish)" else "Not bundled"}")
            appendLine("• Microphone: ${if (micOk) "OK" else "Needed"}")
            append("• PixelVoice IME: ${if (imeOk) "ENABLED (Gboard stays default)" else "Tap step 2 to enable"}")
        }
    }
}

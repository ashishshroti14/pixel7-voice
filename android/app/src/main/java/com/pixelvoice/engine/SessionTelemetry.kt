package com.pixelvoice.engine

import android.content.Context
import android.util.Log
import java.io.File
import java.util.Locale
import java.util.concurrent.Executors

/**
 * Lightweight local-only ring buffer (last 20 sessions) recording per-session latency
 * and audio telemetry to filesDir/session_timings.jsonl + Android Logcat ("PixelVoiceTiming").
 * Strictly offline (zero network, < 4 KB on disk).
 */
object SessionTelemetry {
    private const val TAG = "PixelVoiceTiming"
    private const val FILE_NAME = "session_timings.jsonl"
    private const val MAX_ENTRIES = 20

    data class SessionRecord(
        val timestampMs: Long,
        val durationMs: Long,
        val micOpenMs: Long,
        val partialCount: Int,
        val maxChunkMs: Double,
        val maxDecodeMs: Double,
        val finalizeMs: Double,
        val stopToCommitMs: Long,
        val wordsCommitted: Int,
        val charsCommitted: Int,
        val autoStopped: Boolean,
        val maxRms: Float
    ) {
        fun toJsonLine(): String = String.format(
            Locale.US,
            """{"ts":%d,"dur_ms":%d,"mic_open_ms":%d,"partials":%d,"max_chunk_ms":%.1f,"max_decode_ms":%.1f,"finalize_ms":%.1f,"stop_to_commit_ms":%d,"words":%d,"chars":%d,"auto_stop":%s,"max_rms":%.4f}""",
            timestampMs, durationMs, micOpenMs, partialCount, maxChunkMs, maxDecodeMs,
            finalizeMs, stopToCommitMs, wordsCommitted, charsCommitted, autoStopped.toString(), maxRms
        )

        fun toLogLine(): String = String.format(
            Locale.US,
            "SESSION dur=%.1fs micOpen=%dms partials=%d maxChunk=%.0fms maxDec=%.0fms finalize=%.1fms stopToCommit=%dms words=%d autoStop=%s maxRms=%.3f",
            durationMs / 1000.0, micOpenMs, partialCount, maxChunkMs, maxDecodeMs,
            finalizeMs, stopToCommitMs, wordsCommitted, autoStopped.toString(), maxRms
        )
    }

    private val ioExecutor = Executors.newSingleThreadExecutor { r ->
        Thread(r, "PixelVoice-TelemetryIO").apply { isDaemon = true }
    }

    fun record(context: Context, rec: SessionRecord) {
        Log.i(TAG, rec.toLogLine())
        val dir = context.filesDir
        ioExecutor.execute {
            try {
                val file = File(dir, FILE_NAME)
                val lines = if (file.exists()) {
                    file.readLines().filter { it.isNotBlank() }.toMutableList()
                } else {
                    mutableListOf()
                }
                lines.add(rec.toJsonLine())
                while (lines.size > MAX_ENTRIES) {
                    lines.removeAt(0)
                }
                file.writeText(lines.joinToString("\n") + "\n")
            } catch (e: Exception) {
                Log.w(TAG, "Failed to persist session telemetry", e)
            }
        }
    }
}

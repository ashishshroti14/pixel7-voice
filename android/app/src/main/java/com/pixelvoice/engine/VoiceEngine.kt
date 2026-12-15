package com.pixelvoice.engine

import android.content.Context
import android.media.AudioDeviceInfo
import android.media.AudioManager
import android.os.Handler
import android.os.Looper
import android.util.Log
import java.io.File
import java.io.RandomAccessFile
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicLong

object VoiceEngine {
    private const val TAG = "PixelVoiceEngine"
    const val MODEL_FILENAME = "pixelvoice.pvox"
    const val HINGLISH_MODEL_FILENAME = "pixelvoice_hinglish.pvox"
    private const val IDLE_UNMAP_MS = 10L * 60L * 1000L // 10 min warm cache

    enum class LanguageMode(val prefId: String, val label: String, val filename: String) {
        ENGLISH("en", "EN", MODEL_FILENAME),
        HINGLISH("hi", "Hinglish", HINGLISH_MODEL_FILENAME);

        fun toggle(): LanguageMode = if (this == ENGLISH) HINGLISH else ENGLISH

        companion object {
            fun fromPref(id: String?): LanguageMode =
                values().firstOrNull { it.prefId == id } ?: ENGLISH
        }
    }

    init {
        System.loadLibrary("pixelvoice_jni")
    }

    data class StreamUpdate(
        val text: String,
        val isFinal: Boolean,
        val chunkMs: Double,
        val isSpeech: Boolean = false,
        val decodeMs: Double = 0.0
    )

    interface Listener {
        fun onMicReady() {}
        fun onVadState(isSpeech: Boolean) {}
        fun onPartial(update: StreamUpdate)
        fun onFinal(update: StreamUpdate)
        fun onRms(rms: Float)
        fun onError(msg: String)
        fun onStopped() {}
    }

    private val worker = Executors.newSingleThreadExecutor { r ->
        Thread(r, "PixelVoice-Infer").apply { priority = Thread.MAX_PRIORITY }
    }
    private val mainHandler = Handler(Looper.getMainLooper())
    private val idleUnloadRunnable = Runnable { unloadModel() }

    @Volatile private var handle: Long = 0L
    @Volatile private var loadedMode: LanguageMode? = null
    @Volatile private var desiredMode: LanguageMode = LanguageMode.ENGLISH
    @Volatile private var cachedBuiltInMicId: Int = -1
    private val activeSessionId = AtomicLong(0L)

    fun externalModelFile(context: Context, mode: LanguageMode = desiredMode): File =
        File(context.getExternalFilesDir(null), mode.filename)

    fun modelFile(context: Context, mode: LanguageMode = desiredMode): File =
        File(context.filesDir, mode.filename)

    fun isModelInstalled(context: Context, mode: LanguageMode = LanguageMode.ENGLISH): Boolean {
        val internal = modelFile(context, mode)
        if (internal.exists() && internal.length() > 1024 * 1024) return true
        val ext = externalModelFile(context, mode)
        if (ext.exists() && ext.length() > 1024 * 1024) return true
        return try {
            context.assets.list("")?.contains(mode.filename) == true
        } catch (_: Exception) {
            false
        }
    }

    fun setLanguageMode(mode: LanguageMode) {
        desiredMode = mode
    }

    fun currentLanguageMode(): LanguageMode = desiredMode

    @Synchronized
    fun ensureLoaded(context: Context, mode: LanguageMode = desiredMode): Boolean {
        mainHandler.removeCallbacks(idleUnloadRunnable)
        if (handle != 0L && loadedMode == mode) return true

        // Unmap previously loaded model so only ONE model stays resident in RAM at a time
        if (handle != 0L) {
            nativeDestroy(handle)
            handle = 0L
            loadedMode = null
        }

        val internal = modelFile(context, mode)
        // 1. Extract bundled offline .pvox asset into native F2FS internal filesDir whenever missing or updated
        try {
            val hasAsset = context.assets.list("")?.contains(mode.filename) == true
            if (hasAsset) {
                val assetLen = try {
                    context.assets.openFd(mode.filename).use { it.length }
                } catch (_: Exception) {
                    -1L
                }
                val needsExtract = !internal.exists() ||
                    internal.length() < 1024 * 1024 ||
                    (assetLen > 0L && internal.length() != assetLen)
                if (needsExtract) {
                    Log.i(TAG, "Extracting bundled offline ${mode.filename} (${assetLen / (1024 * 1024)} MB) to native F2FS...")
                    val tmp = File(context.filesDir, "${mode.filename}.tmp")
                    context.assets.open(mode.filename).use { input ->
                        tmp.outputStream().use { output -> input.copyTo(output, bufferSize = 256 * 1024) }
                    }
                    tmp.renameTo(internal)
                }
            }
        } catch (e: Exception) {
            Log.w(TAG, "Asset extraction failed for ${mode.filename}", e)
        }

        // 2. Fallback: stage from externalFilesDir if present and readable
        val ext = externalModelFile(context, mode)
        if ((!internal.exists() || internal.length() < 1024 * 1024) &&
            ext.exists() && ext.length() > 1024 * 1024
        ) {
            try {
                val tmp = File(context.filesDir, "${mode.filename}.tmp")
                ext.inputStream().use { input ->
                    tmp.outputStream().use { output -> input.copyTo(output, bufferSize = 256 * 1024) }
                }
                if (tmp.renameTo(internal)) ext.delete()
            } catch (e: Exception) {
                Log.w(TAG, "External staging failed", e)
            }
        }

        val target = when {
            internal.exists() && internal.length() > 1024 * 1024 -> internal
            ext.exists() && ext.length() > 1024 * 1024 -> ext
            else -> {
                Log.e(TAG, "Model file missing: ${internal.absolutePath}")
                return false
            }
        }
        handle = nativeCreate(target.absolutePath)
        if (handle != 0L) {
            loadedMode = mode
            return true
        }
        return false
    }

    fun unloadModel() {
        // Always serialize nativeDestroy on the single-threaded worker to eliminate UAF with JNI calls!
        val snapSession = activeSessionId.get()
        worker.execute {
            if (activeSessionId.get() != snapSession) return@execute
            synchronized(this@VoiceEngine) {
                if (handle != 0L) {
                    nativeDestroy(handle)
                    handle = 0L
                    loadedMode = null
                    Log.i(TAG, "Unmapped model after idle timeout")
                }
            }
        }
    }

    fun trimMemory() {
        // Drop mmap page cache + scratch arenas safely on worker thread (~500 MB -> ~20 MB idle RSS!)
        val snapSession = activeSessionId.get()
        worker.execute {
            if (activeSessionId.get() != snapSession) return@execute
            synchronized(this@VoiceEngine) {
                if (handle != 0L) {
                    nativeTrimMemory(handle)
                    Log.i(TAG, "Trimmed mmap page cache & scratch buffers")
                }
            }
        }
    }

    private fun scheduleIdleUnload() {
        mainHandler.removeCallbacks(idleUnloadRunnable)
        mainHandler.postDelayed(idleUnloadRunnable, IDLE_UNMAP_MS)
    }

    private fun findBuiltInMicDeviceId(context: Context): Int {
        val cached = cachedBuiltInMicId
        if (cached >= 0) return cached
        val am = context.getSystemService(Context.AUDIO_SERVICE) as? AudioManager ?: return 0
        val inputs = am.getDevices(AudioManager.GET_DEVICES_INPUTS)
        val found = inputs.firstOrNull { it.type == AudioDeviceInfo.TYPE_BUILTIN_MIC }?.id ?: 0
        cachedBuiltInMicId = found
        return found
    }

    fun startLiveDictation(context: Context, listener: Listener, mode: LanguageMode = desiredMode) {
        desiredMode = mode
        // Monotonic session ID prevents ABA / zombie loop on rapid stop->start or language switch!
        val mySessionId = activeSessionId.incrementAndGet()
        mainHandler.removeCallbacks(idleUnloadRunnable)
        worker.execute {
            if (activeSessionId.get() != mySessionId) {
                mainHandler.post { listener.onStopped() }
                return@execute
            }
            if (!ensureLoaded(context, mode)) {
                mainHandler.post { listener.onError("Model missing (${mode.filename})") }
                return@execute
            }
            if (activeSessionId.get() != mySessionId) {
                mainHandler.post { listener.onStopped() }
                return@execute
            }
            nativeReset(handle)
            val micId = findBuiltInMicDeviceId(context)
            if (!nativeStartMic(handle, micId)) {
                // Retry once with refreshed device ID in case audio device ID rotated
                cachedBuiltInMicId = -1
                if (!nativeStartMic(handle, findBuiltInMicDeviceId(context))) {
                    mainHandler.post { listener.onError("Failed to open built-in microphone") }
                    return@execute
                }
            }
            mainHandler.post { listener.onMicReady() }

            var disconnected = false
            while (activeSessionId.get() == mySessionId) {
                if (nativeIsMicDisconnected(handle)) {
                    disconnected = true
                    break
                }
                val rms = nativeGetMicRms(handle)
                mainHandler.post { listener.onRms(rms) }
                val rawBytes = nativeStepMic(handle)
                if (rawBytes != null) {
                    val upd = parseNativeResult(String(rawBytes, Charsets.UTF_8))
                    if (upd != null) {
                        mainHandler.post {
                            listener.onVadState(upd.isSpeech)
                            if (upd.isFinal) listener.onFinal(upd) else listener.onPartial(upd)
                        }
                    }
                } else {
                    Thread.sleep(20)
                }
            }

            // nativeFinalize atomically stops AAudio, drains every remaining buffered sample,
            // and skips redundant re-encoding when no new speech arrived since the last partial!
            val finBytes = nativeFinalize(handle)
            val fin = finBytes?.let { parseNativeResult(String(it, Charsets.UTF_8)) }
            if (fin != null && fin.text.isNotBlank()) {
                mainHandler.post { listener.onFinal(fin.copy(isFinal = true)) }
            }
            if (disconnected) {
                mainHandler.post { listener.onError("Audio interrupted — tap mic to resume") }
            } else {
                mainHandler.post { listener.onStopped() }
            }
            if (activeSessionId.get() == mySessionId) {
                scheduleIdleUnload()
            }
        }
    }

    fun stopLiveDictation() {
        // Advancing sessionId immediately exits any running worker loop without racing a new start()
        activeSessionId.incrementAndGet()
    }

    /** Deterministic offline WAV feed used by automated ADB end-to-end verification. */
    fun feedTestWav(context: Context, wavPath: String, listener: Listener, mode: LanguageMode = LanguageMode.ENGLISH) {
        val mySessionId = activeSessionId.incrementAndGet()
        mainHandler.removeCallbacks(idleUnloadRunnable)
        worker.execute {
            if (!ensureLoaded(context, mode)) {
                mainHandler.post { listener.onError("Model missing") }
                return@execute
            }
            val pcm = if (wavPath.startsWith("asset:")) {
                readWav16MonoBytes(context.assets.open(wavPath.removePrefix("asset:")).use { it.readBytes() })
            } else {
                readWav16Mono(File(wavPath))
            }
            if (pcm == null) {
                mainHandler.post { listener.onError("Cannot read WAV: $wavPath") }
                return@execute
            }
            nativeReset(handle)
            val chunkSize = 2560 // 160 ms at 16 kHz
            var off = 0
            while (off < pcm.size && activeSessionId.get() == mySessionId) {
                val len = minOf(chunkSize, pcm.size - off)
                val slice = pcm.copyOfRange(off, off + len)
                val rawBytes = nativeFeedPcm(handle, slice)
                val upd = rawBytes?.let { parseNativeResult(String(it, Charsets.UTF_8)) }
                if (upd != null && upd.text.isNotBlank()) {
                    mainHandler.post {
                        if (upd.isFinal) listener.onFinal(upd) else listener.onPartial(upd)
                    }
                }
                off += len
            }
            val finBytes = nativeFinalize(handle)
            val fin = finBytes?.let { parseNativeResult(String(it, Charsets.UTF_8)) }
            mainHandler.post {
                listener.onFinal(fin ?: StreamUpdate("", true, 0.0))
            }
            scheduleIdleUnload()
        }
    }

    internal fun parseNativeResult(raw: String): StreamUpdate? {
        // New 5-field format: "<is_final>|<is_speech>|<chunk_ms>|<decode_ms>|<text>"
        // Fallback 3-field format: "<is_final>|<chunk_ms>|<text>"
        val p1 = raw.indexOf('|')
        if (p1 < 0) return null
        val p2 = raw.indexOf('|', p1 + 1)
        if (p2 < 0) return null
        val p3 = raw.indexOf('|', p2 + 1)
        val p4 = if (p3 >= 0) raw.indexOf('|', p3 + 1) else -1
        val isFinal = raw.substring(0, p1) == "1"
        if (p3 >= 0 && p4 >= 0) {
            val f2 = raw.substring(p1 + 1, p2)
            val f3 = raw.substring(p2 + 1, p3).toDoubleOrNull()
            val f4 = raw.substring(p3 + 1, p4).toDoubleOrNull()
            if ((f2 == "0" || f2 == "1") && f3 != null && f4 != null) {
                return StreamUpdate(
                    text = raw.substring(p4 + 1),
                    isFinal = isFinal,
                    chunkMs = f3,
                    isSpeech = (f2 == "1"),
                    decodeMs = f4
                )
            }
        }
        val ms = raw.substring(p1 + 1, p2).toDoubleOrNull() ?: 0.0
        val text = raw.substring(p2 + 1)
        return StreamUpdate(text, isFinal, ms)
    }

    private fun readWav16Mono(file: File): FloatArray? {
        if (!file.exists()) return null
        val bytes = RandomAccessFile(file, "r").use { raf ->
            val b = ByteArray(raf.length().toInt())
            raf.readFully(b)
            b
        }
        return readWav16MonoBytes(bytes)
    }

    private fun readWav16MonoBytes(bytes: ByteArray): FloatArray? {
        if (bytes.size < 44) return null
        var pos = 12
        val bb = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
        while (pos + 8 <= bytes.size) {
            val id = String(bytes, pos, 4)
            val size = bb.getInt(pos + 4)
            if (id == "data") {
                val n = minOf(size, bytes.size - (pos + 8)) / 2
                val out = FloatArray(n)
                var p = pos + 8
                for (i in 0 until n) {
                    out[i] = bb.getShort(p) / 32768.0f
                    p += 2
                }
                return out
            }
            pos += 8 + size + (size and 1)
        }
        return null
    }

    private external fun nativeCreate(modelPath: String): Long
    private external fun nativeDestroy(handle: Long)
    private external fun nativeTrimMemory(handle: Long)
    private external fun nativeReset(handle: Long)
    private external fun nativeStartMic(handle: Long, deviceId: Int): Boolean
    private external fun nativeStopMic(handle: Long)
    private external fun nativeIsMicDisconnected(handle: Long): Boolean
    private external fun nativeGetMicRms(handle: Long): Float
    private external fun nativeStepMic(handle: Long): ByteArray?
    private external fun nativeFeedPcm(handle: Long, pcm: FloatArray): ByteArray?
    private external fun nativeFinalize(handle: Long): ByteArray?
}

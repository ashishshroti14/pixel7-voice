#include <jni.h>
#include <android/log.h>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "aaudio_capture.h"
#include "pixelvoice/engine.h"

#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, "PixelVoiceJNI", __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, "PixelVoiceJNI", __VA_ARGS__)

namespace {

struct JniContext {
    pv_engine_t* engine = nullptr;
    pv_android::AAudioCapture capture;
    std::vector<float> drain_buf;

    JniContext() : drain_buf(8192) {}
    ~JniContext() {
        capture.stop();
        if (engine) {
            pv_destroy(engine);
            engine = nullptr;
        }
    }
};

// Helper: return raw UTF-8 jbyteArray (immune to Modified-UTF-8 / CESU-8 ART CheckJNI aborts!)
jbyteArray make_event_bytes(JNIEnv* env, const pv_event_t& ev) {
    char hdr[96];
    int hlen = std::snprintf(hdr, sizeof(hdr), "%d|%d|%.1f|%.1f|",
                             ev.is_final, ev.is_speech, ev.chunk_ms, ev.decode_ms);
    if (hlen < 0) hlen = 0;
    size_t tlen = ev.text ? std::strlen(ev.text) : 0;
    jsize total = static_cast<jsize>(static_cast<size_t>(hlen) + tlen);
    jbyteArray arr = env->NewByteArray(total);
    if (!arr) return nullptr;
    if (hlen > 0) {
        env->SetByteArrayRegion(arr, 0, hlen, reinterpret_cast<const jbyte*>(hdr));
    }
    if (tlen > 0) {
        env->SetByteArrayRegion(arr, hlen, static_cast<jsize>(tlen), reinterpret_cast<const jbyte*>(ev.text));
    }
    return arr;
}

}  // namespace

extern "C" {

JNIEXPORT jlong JNICALL
Java_com_pixelvoice_engine_VoiceEngine_nativeCreate(JNIEnv* env, jobject /*thiz*/, jstring modelPath) {
    const char* path = env->GetStringUTFChars(modelPath, nullptr);
    pv_config_t cfg = pv_default_config();
    cfg.num_threads = 4;
    cfg.pin_big_mid_cores = 1;
    pv_engine_t* eng = pv_create(path, &cfg);
    env->ReleaseStringUTFChars(modelPath, path);
    if (!eng) {
        LOGE("pv_create failed");
        return 0;
    }
    auto* ctx = new JniContext();
    ctx->engine = eng;
    LOGI("PixelVoice native engine created");
    return reinterpret_cast<jlong>(ctx);
}

JNIEXPORT void JNICALL
Java_com_pixelvoice_engine_VoiceEngine_nativeDestroy(JNIEnv* /*env*/, jobject /*thiz*/, jlong handle) {
    auto* ctx = reinterpret_cast<JniContext*>(handle);
    delete ctx;
}

JNIEXPORT void JNICALL
Java_com_pixelvoice_engine_VoiceEngine_nativeTrimMemory(JNIEnv* /*env*/, jobject /*thiz*/, jlong handle) {
    auto* ctx = reinterpret_cast<JniContext*>(handle);
    if (ctx && ctx->engine) pv_trim_memory(ctx->engine);
}

JNIEXPORT void JNICALL
Java_com_pixelvoice_engine_VoiceEngine_nativeReset(JNIEnv* /*env*/, jobject /*thiz*/, jlong handle) {
    auto* ctx = reinterpret_cast<JniContext*>(handle);
    if (ctx && ctx->engine) pv_reset(ctx->engine);
}

JNIEXPORT jboolean JNICALL
Java_com_pixelvoice_engine_VoiceEngine_nativeStartMic(JNIEnv* /*env*/, jobject /*thiz*/, jlong handle, jint deviceId) {
    auto* ctx = reinterpret_cast<JniContext*>(handle);
    if (!ctx) return JNI_FALSE;
    return ctx->capture.start(deviceId) ? JNI_TRUE : JNI_FALSE;
}

JNIEXPORT void JNICALL
Java_com_pixelvoice_engine_VoiceEngine_nativeStopMic(JNIEnv* /*env*/, jobject /*thiz*/, jlong handle) {
    auto* ctx = reinterpret_cast<JniContext*>(handle);
    if (ctx) ctx->capture.stop();
}

JNIEXPORT jboolean JNICALL
Java_com_pixelvoice_engine_VoiceEngine_nativeIsMicDisconnected(JNIEnv* /*env*/, jobject /*thiz*/, jlong handle) {
    auto* ctx = reinterpret_cast<JniContext*>(handle);
    return (ctx && ctx->capture.is_disconnected()) ? JNI_TRUE : JNI_FALSE;
}

JNIEXPORT jfloat JNICALL
Java_com_pixelvoice_engine_VoiceEngine_nativeGetMicRms(JNIEnv* /*env*/, jobject /*thiz*/, jlong handle) {
    auto* ctx = reinterpret_cast<JniContext*>(handle);
    return ctx ? ctx->capture.last_rms() : 0.0f;
}

// Polls available mic audio in multiples of 640 samples (40ms) and runs one streaming step.
// Returns UTF-8 bytes: "<is_final>|<is_speech>|<chunk_ms>|<decode_ms>|<text>" or nullptr.
JNIEXPORT jbyteArray JNICALL
Java_com_pixelvoice_engine_VoiceEngine_nativeStepMic(JNIEnv* env, jobject /*thiz*/, jlong handle) {
    auto* ctx = reinterpret_cast<JniContext*>(handle);
    if (!ctx || !ctx->engine) return nullptr;
    size_t avail = ctx->capture.available_samples();
    if (avail < 1280) return nullptr;  // Wait for at least 80 ms chunk
    size_t take = (avail / 640) * 640;
    if (take > ctx->drain_buf.size()) take = (ctx->drain_buf.size() / 640) * 640;
    size_t got = ctx->capture.read_samples(ctx->drain_buf.data(), take);
    if (got == 0) return nullptr;

    pv_event_t ev{};
    pv_feed_audio(ctx->engine, ctx->drain_buf.data(), static_cast<int>(got), &ev);
    return make_event_bytes(env, ev);
}

// Feed raw float PCM samples directly (used for deterministic ADB end-to-end WAV testing)
JNIEXPORT jbyteArray JNICALL
Java_com_pixelvoice_engine_VoiceEngine_nativeFeedPcm(JNIEnv* env, jobject /*thiz*/, jlong handle, jfloatArray pcm) {
    auto* ctx = reinterpret_cast<JniContext*>(handle);
    if (!ctx || !ctx->engine || !pcm) return nullptr;
    jsize n = env->GetArrayLength(pcm);
    jfloat* data = env->GetFloatArrayElements(pcm, nullptr);
    pv_event_t ev{};
    pv_feed_audio(ctx->engine, data, static_cast<int>(n), &ev);
    env->ReleaseFloatArrayElements(pcm, data, JNI_ABORT);
    return make_event_bytes(env, ev);
}

JNIEXPORT jbyteArray JNICALL
Java_com_pixelvoice_engine_VoiceEngine_nativeFinalize(JNIEnv* env, jobject /*thiz*/, jlong handle) {
    auto* ctx = reinterpret_cast<JniContext*>(handle);
    if (!ctx || !ctx->engine) return nullptr;

    // Drain EVERY remaining sample from AAudioCapture before finalize so trailing words are NEVER dropped!
    ctx->capture.stop();
    while (ctx->capture.available_samples() > 0) {
        size_t got = ctx->capture.read_samples(ctx->drain_buf.data(), ctx->drain_buf.size());
        if (got == 0) break;
        pv_event_t drain_ev{};
        pv_feed_audio(ctx->engine, ctx->drain_buf.data(), static_cast<int>(got), &drain_ev);
    }

    pv_event_t ev{};
    pv_finalize(ctx->engine, &ev);
    return make_event_bytes(env, ev);
}

}  // extern "C"

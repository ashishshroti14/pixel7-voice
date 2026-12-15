cmake_minimum_required(VERSION 3.22)
project(pixelvoice_jni LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(ENGINE_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../../../../../engine")

add_library(pixelvoice_engine_static STATIC
    "${ENGINE_ROOT}/src/thread_pool.cpp"
    "${ENGINE_ROOT}/src/kernels_neon.cpp"
    "${ENGINE_ROOT}/src/pvox_loader.cpp"
    "${ENGINE_ROOT}/src/model_runner.cpp"
    "${ENGINE_ROOT}/src/parakeet_runner.cpp"
    "${ENGINE_ROOT}/src/whisper_runner.cpp"
    "${ENGINE_ROOT}/src/qwen3_asr_runner.cpp"
)
target_include_directories(pixelvoice_engine_static PUBLIC
    "${ENGINE_ROOT}/include"
    "${ENGINE_ROOT}/src"
)
target_compile_options(pixelvoice_engine_static PRIVATE
    -O3 -march=armv8.2-a+dotprod+fp16 -mtune=cortex-x1
    -ffp-contract=fast -fno-math-errno -fno-trapping-math -flto=thin
)

add_library(pixelvoice_jni SHARED
    aaudio_capture.cpp
    jni_bridge.cpp
)
target_include_directories(pixelvoice_jni PRIVATE
    "${ENGINE_ROOT}/include"
)
target_compile_options(pixelvoice_jni PRIVATE
    -O3 -march=armv8.2-a+dotprod+fp16 -mtune=cortex-x1
    -ffp-contract=fast -fno-math-errno -fno-trapping-math -flto=thin
)
target_link_options(pixelvoice_jni PRIVATE -flto=thin)
target_link_libraries(pixelvoice_jni PRIVATE
    pixelvoice_engine_static
    aaudio
    log
)

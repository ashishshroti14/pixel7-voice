cmake_minimum_required(VERSION 3.22)
project(pixel7_voice_bench LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_executable(smoke_g2 smoke_g2.cpp)
target_compile_options(smoke_g2 PRIVATE -O3 -march=armv8.2-a+dotprod+fp16)

set(ORT_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../third_party/onnxruntime-android")
if(EXISTS "${ORT_ROOT}/jni/arm64-v8a/libonnxruntime.so")
    add_executable(ort_bench ort_bench.cpp)
    target_include_directories(ort_bench PRIVATE "${ORT_ROOT}/headers")
    target_compile_options(ort_bench PRIVATE -O3 -march=armv8.2-a+dotprod+fp16)
    target_link_libraries(ort_bench PRIVATE "${ORT_ROOT}/jni/arm64-v8a/libonnxruntime.so")
endif()

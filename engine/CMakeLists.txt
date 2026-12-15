cmake_minimum_required(VERSION 3.22)
project(pixelvoice_engine LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_library(pixelvoice_core STATIC
    src/thread_pool.cpp
    src/kernels_neon.cpp
    src/pvox_loader.cpp
    src/model_runner.cpp
    src/parakeet_runner.cpp
    src/whisper_runner.cpp
    src/qwen3_asr_runner.cpp
)
target_include_directories(pixelvoice_core PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64|ARM64")
    target_compile_options(pixelvoice_core PRIVATE
        -O3 -march=armv8.2-a+dotprod+fp16 -mtune=cortex-x1
        -ffp-contract=fast -fno-math-errno -fno-trapping-math -flto=thin
    )
    target_link_options(pixelvoice_core PUBLIC -flto=thin)
else()
    target_compile_options(pixelvoice_core PRIVATE -O3)
endif()

add_executable(test_kernels tests/test_kernels.cpp)
target_link_libraries(test_kernels PRIVATE pixelvoice_core)

add_executable(pv_bench tests/pv_bench.cpp)
target_link_libraries(pv_bench PRIVATE pixelvoice_core)

if(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64|ARM64")
    target_compile_options(test_kernels PRIVATE
        -O3 -march=armv8.2-a+dotprod+fp16 -mtune=cortex-x1
        -ffp-contract=fast -fno-math-errno -fno-trapping-math -flto=thin
    )
    target_compile_options(pv_bench PRIVATE
        -O3 -march=armv8.2-a+dotprod+fp16 -mtune=cortex-x1
        -ffp-contract=fast -fno-math-errno -fno-trapping-math -flto=thin
    )
endif()

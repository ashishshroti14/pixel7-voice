<#
.SYNOPSIS
    Build libpixelvoice_jni.so (ARMv8.2-A +dotprod+fp16) with Android NDK r27+, run Kotlin unit tests,
    assemble offline arm64-v8a release APK, and verify zero INTERNET permission via aapt2.
#>
param(
    [switch]$SkipNative,
    [string]$NdkRoot = $env:ANDROID_NDK_HOME,
    [string]$AndroidSdk = $(if ($env:ANDROID_HOME) { $env:ANDROID_HOME } else { "$env:LOCALAPPDATA\Android\Sdk" })
)
$ErrorActionPreference = "Stop"

$root = Split-Path -Parent $PSScriptRoot
if (-not $NdkRoot -and (Test-Path "$AndroidSdk\ndk")) {
    $NdkRoot = (Get-ChildItem "$AndroidSdk\ndk" -Directory | Sort-Object Name -Descending | Select-Object -First 1).FullName
}
$jniOutDir = "$root\android\app\src\main\jniLibs\arm64-v8a"
New-Item -ItemType Directory -Force -Path $jniOutDir | Out-Null
$soPath = "$jniOutDir\libpixelvoice_jni.so"

if (-not $SkipNative) {
    if (-not $NdkRoot -or -not (Test-Path $NdkRoot)) {
        throw "Android NDK not found. Set ANDROID_NDK_HOME or pass -NdkRoot <path>."
    }
    $clang = "$NdkRoot\toolchains\llvm\prebuilt\windows-x86_64\bin\clang++.exe"
    $sysroot = "$NdkRoot\toolchains\llvm\prebuilt\windows-x86_64\sysroot"
    Write-Host "=== 1. Compiling libpixelvoice_jni.so (arm64-v8a, Tensor G2 Cortex-X1 +dotprod+fp16 +ThinLTO) ==="
    & $clang --target=aarch64-linux-android31 --sysroot=$sysroot `
        -shared -fPIC -std=c++20 -O3 "-march=armv8.2-a+dotprod+fp16" "-mtune=cortex-x1" `
        -ffp-contract=fast -fno-math-errno -fno-trapping-math -flto=thin `
        "-I$root\engine\include" "-I$root\engine\src" "-I$root\android\app\src\main\cpp" `
        "$root\engine\src\thread_pool.cpp" `
        "$root\engine\src\kernels_neon.cpp" `
        "$root\engine\src\pvox_loader.cpp" `
        "$root\engine\src\model_runner.cpp" `
        "$root\engine\src\parakeet_runner.cpp" `
        "$root\engine\src\whisper_runner.cpp" `
        "$root\engine\src\qwen3_asr_runner.cpp" `
        "$root\android\app\src\main\cpp\aaudio_capture.cpp" `
        "$root\android\app\src\main\cpp\jni_bridge.cpp" `
        -static-libstdc++ -laaudio -llog "-Wl,-s" "-Wl,-z,max-page-size=16384" -o $soPath
    if ($LASTEXITCODE -ne 0) { throw "Failed to compile libpixelvoice_jni.so" }
}
Get-Item $soPath | Select-Object Name,@{N='KB';E={[math]::Round($_.Length/1KB,1)}}

Write-Host "=== 2. Running Kotlin unit tests & assembling offline release APK ==="
$gradleCmd = if (Test-Path "$root\third_party\gradle-8.11.1\bin\gradle.bat") {
    "$root\third_party\gradle-8.11.1\bin\gradle.bat"
} elseif (Test-Path "$root\android\gradlew.bat") {
    "$root\android\gradlew.bat"
} else {
    "gradle"
}

Push-Location "$root\android"
try {
    & $gradleCmd testDebugUnitTest assembleRelease --no-daemon --console=plain
    if ($LASTEXITCODE -ne 0) { throw "Gradle build failed" }
} finally {
    Pop-Location
}

$buildBase = if ($env:PIXELVOICE_BUILD_DIR) { "$env:PIXELVOICE_BUILD_DIR\app" } else { "$root\android\app\build" }
$apk = "$buildBase\outputs\apk\release\app-release.apk"
if (-not (Test-Path $apk)) { throw "APK not found at $apk" }
Get-Item $apk | Select-Object Name,@{N='MB';E={[math]::Round($_.Length/1MB,2)}}

Write-Host "=== 3. Verifying strictly offline & UPI-safe APK manifest ==="
$aapt2 = (Get-ChildItem "$AndroidSdk\build-tools" -Directory -ErrorAction SilentlyContinue | Sort-Object Name -Descending | ForEach-Object { Join-Path $_.FullName "aapt2.exe" } | Where-Object { Test-Path $_ } | Select-Object -First 1)
if (-not $aapt2) { throw "aapt2.exe not found under $AndroidSdk\build-tools" }
$perms = & $aapt2 dump permissions $apk
$perms | ForEach-Object { Write-Host "  $_" }
foreach ($forbidden in @(
    'android\.permission\.INTERNET',
    'android\.permission\.SYSTEM_ALERT_WINDOW',
    'android\.permission\.BIND_ACCESSIBILITY_SERVICE',
    'android\.permission\.WRITE_SECURE_SETTINGS'
)) {
    if ($perms -match $forbidden) {
        throw "SECURITY GATE FAILED: APK declares forbidden permission matching $forbidden!"
    }
}
Write-Host "=== APK BUILD, UNIT TESTS & OFFLINE/UPI-SAFE SECURITY GATE PASSED! ==="

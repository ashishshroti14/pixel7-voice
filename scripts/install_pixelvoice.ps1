<#
.SYNOPSIS
    Install self-contained offline & UPI-safe PixelVoice APK (bundled Parakeet TDT 0.6B v2),
    verify strictly zero INTERNET / OVERLAY / ACCESSIBILITY / WRITE_SECURE_SETTINGS permissions,
    grant RECORD_AUDIO, and enable the Voice-Only IME (keeping Gboard untouched as default).
#>
param(
    [string]$ApkPath = "",
    [string]$Endpoint = "",
    [string]$AndroidSdk = $(if ($env:ANDROID_HOME) { $env:ANDROID_HOME } else { "$env:LOCALAPPDATA\Android\Sdk" })
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
if (-not $ApkPath) {
    $buildBase = if ($env:PIXELVOICE_BUILD_DIR) { "$env:PIXELVOICE_BUILD_DIR\app" } else { "$root\android\app\build" }
    $ApkPath = "$buildBase\outputs\apk\release\app-release.apk"
}
$aapt2 = (Get-ChildItem "$AndroidSdk\build-tools" -Directory -ErrorAction SilentlyContinue | Sort-Object Name -Descending | ForEach-Object { Join-Path $_.FullName "aapt2.exe" } | Where-Object { Test-Path $_ } | Select-Object -First 1)
if (-not $aapt2) { throw "aapt2.exe not found under $AndroidSdk\build-tools" }

if (-not (Test-Path $ApkPath)) { throw "APK not found: $ApkPath" }

# 1. Verify strictly offline + UPI-safe manifest
Write-Host "=== Verifying offline & UPI-safe manifest ==="
$perms = & $aapt2 dump permissions $ApkPath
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
Write-Host "  [OK] Zero INTERNET / OVERLAY / ACCESSIBILITY / WRITE_SECURE_SETTINGS confirmed."

# 2. Resolve Pixel 7 Pro TLS ADB serial and install via push + pm install
$serial = (& "$PSScriptRoot\adb_pixel.ps1" -Endpoint $Endpoint | Select-Object -Last 1).Trim()
Write-Host "=== Installing onto Pixel 7 Pro ($serial) ==="
& adb -s $serial push $ApkPath /data/local/tmp/pixelvoice.apk
& adb -s $serial shell "pm install -r -g /data/local/tmp/pixelvoice.apk && rm -f /data/local/tmp/pixelvoice.apk"

# 3. Ensure RECORD_AUDIO granted, PixelVoice IME enabled (Gboard stays default), and no stale accessibility/overlay state
& adb -s $serial shell pm grant com.pixelvoice android.permission.RECORD_AUDIO
& adb -s $serial shell ime enable com.pixelvoice/.ime.VoiceOnlyImeService
& adb -s $serial shell "appops set com.pixelvoice SYSTEM_ALERT_WINDOW ignore 2>/dev/null || true"

Write-Host "=== Installed UPI-safe offline PixelVoice successfully! ==="

<#
.SYNOPSIS
    Safe TLS Wireless Debugging helper for Pixel 7 Pro (cheetah) over private hotspot 192.168.137.0/24.
    Never uses legacy adb tcpip 5555. Auto-discovers rotated _adb-tls-connect._tcp ports via mDNS.
#>
param(
    [string]$Endpoint = "",
    [string]$DeviceSerial = "",
    [switch]$StatusOnly,
    [string]$ShellCmd = "",
    [string]$PushSrc = "",
    [string]$PushDst = "",
    [string]$PullSrc = "",
    [string]$PullDst = ""
)

$ErrorActionPreference = "Continue"
& adb start-server 2>&1 | Out-Null

function Resolve-PixelSerial {
    param([string]$HintEndpoint, [string]$SerialFilter)

    $tlsPrefix = if ($SerialFilter) { "adb-$([regex]::Escape($SerialFilter))-[^\s]+" } else { "adb-[^\s]+" }
    $onlinePattern = "^(192\.168\.137\.\d+:\d+|$tlsPrefix)\s+device\b"

    # Check if already connected on private hotspot subnet or TLS mDNS GUID
    $devs = & adb devices -l 2>&1
    $online = $devs | Select-String -Pattern $onlinePattern | Select-Object -First 1
    if ($online) {
        return ($online.Line -split '\s+')[0]
    }

    # Try explicit hint endpoint if provided and in 192.168.137.0/24
    if ($HintEndpoint -and ($HintEndpoint -match '^192\.168\.137\.\d+:\d+$')) {
        & adb connect $HintEndpoint 2>&1 | Out-Null
        $devs = & adb devices -l 2>&1
        $online = $devs | Select-String -Pattern "^$([regex]::Escape($HintEndpoint))\s+device\b" | Select-Object -First 1
        if ($online) { return $HintEndpoint }
    }

    # Discover live TLS port via mDNS (wait up to 5s for warm discovery)
    for ($i = 0; $i -lt 5; $i++) {
        $mdns = (& adb mdns services 2>&1) -join "`n"
        $m = [regex]::Match($mdns, "$tlsPrefix\s+_adb-tls-connect\._tcp\.?\s+(192\.168\.137\.\d+:\d+)")
        if ($m.Success) {
            $ep = $m.Groups[1].Value
            & adb connect $ep 2>&1 | Out-Null
            Start-Sleep -Milliseconds 400
            $devs = & adb devices -l 2>&1
            $online = $devs | Select-String -Pattern $onlinePattern | Select-Object -First 1
            if ($online) {
                return ($online.Line -split '\s+')[0]
            }
        }
        Start-Sleep -Seconds 1
    }

    throw "Android device not reachable via TLS Wireless Debugging on 192.168.137.0/24. Ensure Mobile Hotspot is On and Wireless Debugging is enabled."
}

$serial = Resolve-PixelSerial -HintEndpoint $Endpoint -SerialFilter $DeviceSerial

if ($StatusOnly) {
    Write-Output "PIXEL_SERIAL=$serial"
    'echo "MODEL=$(getprop ro.product.model) SDK=$(getprop ro.build.version.sdk) BATT=$(cat /sys/class/power_supply/battery/capacity 2>/dev/null)%"' | & adb -s $serial shell sh
    exit 0
}

if ($PushSrc -and $PushDst) {
    & adb -s $serial push $PushSrc $PushDst
    exit $LASTEXITCODE
}

if ($PullSrc -and $PullDst) {
    & adb -s $serial pull $PullSrc $PullDst
    exit $LASTEXITCODE
}

if ($ShellCmd) {
    $norm = ($ShellCmd -replace "`r`n", "`n").TrimEnd()
    # Execute via base64-encoded command passed to sh -c so stdin/quoting never hangs on Windows PowerShell!
    $b64 = [Convert]::ToBase64String([System.Text.Encoding]::UTF8.GetBytes($norm))
    & adb -s $serial shell "echo $b64 | base64 -d | sh"
    exit $LASTEXITCODE
}

Write-Output $serial

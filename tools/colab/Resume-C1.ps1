[CmdletBinding()]
param([Parameter(Mandatory)][ValidatePattern('^c1-[a-f0-9]{12}-[gcn](-verify)?$')][string]$Campaign,[switch]$Check)
$ErrorActionPreference='Stop'
$base=(Resolve-Path "$PSScriptRoot/../../dataset/outputs/colab-v2/$Campaign").Path
$manifest=Get-Content -Raw -LiteralPath "$base/staging.json" | ConvertFrom-Json
foreach ($p in $manifest.files.PSObject.Properties) {
    if ((Get-FileHash -LiteralPath (Join-Path $base $p.Name)).Hash -ne $p.Value) { throw "Changed package file $($p.Name)" }
}
$deadline=[DateTimeOffset]::Parse('2026-12-19T16:00:00+07:00')
function Test-C1Finished {
    return ((Test-Path "$base/returned/complete.json") -or (Test-Path "$base/returned/hold.json") -or
            (Test-Path "$base/PAUSE") -or [DateTimeOffset]::Now -ge $deadline)
}
if ($Check) {
    [pscustomobject]@{Campaign=$Campaign;Task=$manifest.task;Verified=$true;Blocked=(Test-C1Finished)}
    return
}
$lock=[IO.File]::Open("$base/monitor.lock",'OpenOrCreate','Write','None')
try {
    for ($attempt=0; $attempt -lt 8 -and !(Test-C1Finished); $attempt++) {
        if ($attempt -gt 0) { Start-Sleep -Seconds 45 }
        if (Test-C1Finished) { break }
        try {
            & "$base/launch.ps1" -Action Run *> "$base/attempt-$attempt.log"
        } catch {
            Add-Content -LiteralPath "$base/monitor.log" -Value "$([DateTimeOffset]::Now) $($_.Exception.Message)"
        }
    }
    if (Test-Path "$base/returned/hold.json") { throw 'Colab stopped, see hold.json' }
    if (!(Test-Path "$base/returned/complete.json")) { throw 'Check last mirrored C1 checkpoint before resuming' }
    Write-Output 'C1 Colab job completed'
} finally { $lock.Dispose() }

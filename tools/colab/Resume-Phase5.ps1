# Resume the existing Phase 5 queue only. Does not create a new OAuth flow.
[CmdletBinding()]
param([switch]$Check)
$ErrorActionPreference = 'Stop'
$repo = (Resolve-Path "$PSScriptRoot\..\..").Path
$base = Join-Path $repo 'dataset\outputs\colab-v2\r4p5'
$launcher = Join-Path $PSScriptRoot 'Atlus-Phase5.ps1'
$deadline = [DateTimeOffset]::Parse('2026-12-19T16:00:00+07:00')
$expected = Get-Content -LiteralPath "$base\staging.json" -Raw | ConvertFrom-Json
foreach ($prop in $expected.PSObject.Properties) {
    $file = if ($prop.Name -eq 'Atlus-Phase5.ps1') { $launcher } else { Join-Path "$base\transfer" $prop.Name }
    if ((Get-FileHash -LiteralPath $file).Hash -ne $prop.Value) { throw "Changed file $file" }
}
function Test-PhaseFiveFinished {
    return (([DateTimeOffset]::Now -ge $deadline) -or (Test-Path "$base\PAUSE") -or
        (Test-Path "$base\returned\hold.json") -or (Test-Path "$base\returned\complete.json"))
}
if (!(Test-Path "$base\returned\use-t4")) { throw 'Missing T4 selector' }
if ($Check) {
    [pscustomobject]@{Blocked=(Test-PhaseFiveFinished); Expires=$deadline; VerifiedPackage=$true}
    return
}
try { $lock=[IO.File]::Open("$base\recovery.lock",'OpenOrCreate','Write','None') }
catch [IO.IOException] { return }
try {
    while (!(Test-PhaseFiveFinished)) {
        try { $running = docker.exe ps --format '{{.Names}}' 2>$null } catch { Start-Sleep -Seconds 60; continue }
        if ($LASTEXITCODE -ne 0 -or $running -contains 'atlus-colab-secure') { Start-Sleep -Seconds 60; continue }
        if (Test-PhaseFiveFinished) { break }
        $record = "$base\restarts.log"
        if ((Test-Path $record) -and @(Get-Content $record).Count -ge 4) { break }
        Add-Content $record ([datetime]::UtcNow.ToString('o'))
        try { & $launcher -Action Run -Campaign r4p5 *> "$base\recovery.log" }
        catch { Start-Sleep -Seconds 120 }
    }
} finally { $lock.Dispose() }

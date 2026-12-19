# Single-campaign recovery after user sign-in, bounded by the model freeze.
$ErrorActionPreference='Stop'
Set-Location (Resolve-Path "$PSScriptRoot\..\..")
$root='dataset/outputs/r4p6b'
if ([DateTimeOffset]::Now -ge [DateTimeOffset]::Parse('2026-12-19T16:00:00+07:00')) { return }
if (Test-Path 'dataset/outputs/colab-v2/r4p6b/PAUSE') { return }
$lock=Get-Content "$root/lock.json" -Raw | ConvertFrom-Json
foreach ($file in $lock.PSObject.Properties) {
    if ((Get-FileHash -LiteralPath $file.Name).Hash -ne $file.Value) { throw "Changed file $($file.Name)" }
}
if (!(Test-Path "$root/fits/BT0-173/history.json")) {
    $env:PYTHONPATH='src;dataset/outputs/ann-env;dataset/outputs/traffic-index-env;dataset/outputs/simulation-env'
    Start-Process -FilePath (Resolve-Path '../atlus/.venv/Scripts/python.exe').Path -ArgumentList '-m','atlus.simulation.r4p6_tree' -WindowStyle Hidden -RedirectStandardOutput "$root/tree-resume.log" -RedirectStandardError "$root/tree-resume.err"
}
& "$PSScriptRoot/Resume-Phase6.ps1"

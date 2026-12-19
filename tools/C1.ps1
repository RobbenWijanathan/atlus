# Project-local C1 controls. Resume only after shutdown or confirmed worker exit.
[CmdletBinding()]
param([ValidateSet('Status','Export','Pause','Resume')][string]$Action='Status')
$ErrorActionPreference='Stop'
$repo=(Resolve-Path "$PSScriptRoot/..").Path
Push-Location $repo
$names='PYTHONPATH','SUMO_HOME','PATH','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'
$prior=@{}
foreach($name in $names){ $prior[$name]=[Environment]::GetEnvironmentVariable($name) }
try {
    $python=(Resolve-Path '../atlus/.venv/Scripts/python.exe').Path
    $base=(Resolve-Path 'dataset/outputs/c1').Path
    $env:PYTHONPATH='src;dataset/outputs/ann-env;dataset/outputs/traffic-index-env;dataset/outputs/simulation-env'
    $env:SUMO_HOME=(Resolve-Path dataset/outputs/simulation-env/sumo).Path
    $env:PATH="$env:SUMO_HOME/bin;$env:PATH"
    $env:OPENBLAS_NUM_THREADS=$env:OMP_NUM_THREADS=$env:MKL_NUM_THREADS='1'
    if ($Action -eq 'Pause') {
        'Pause requested' | Set-Content -LiteralPath "$base/PAUSE"
        Write-Output 'SUMO dispatch will pause after current trials. Graph compilation is independent.'
    } elseif ($Action -eq 'Resume') {
        if ([DateTimeOffset]::Now -ge [DateTimeOffset]::Parse('2026-12-19T16:00:00+07:00')) {
            throw 'C1 dispatch deadline reached'
        }
        $processes=Get-CimInstance Win32_Process -Filter "Name='python.exe'"
        if ($processes | Where-Object { $_.CommandLine -match 'atlus\.simulation\.c1_(graphs|queue|watch)' }) {
            throw 'C1 workers already active. Check status before resuming.'
        }
        $stamp=Get-Date -Format 'yyyyMMdd-HHmmss'
        if (Test-Path "$base/PAUSE") {
            Rename-Item -LiteralPath "$base/PAUSE" -NewName "pause-$stamp.txt"
        }
        $tasks=@{queue='c1_queue --workers 6'; watch='c1_watch'}
        if ((Get-ChildItem -LiteralPath "$base/graphs" -Filter '*.json').Count -lt 889) {
            $tasks['standard']='c1_graphs --workers 3'
            $tasks['large']='c1_graphs --large --workers 1'
        }
        foreach($task in $tasks.Keys) {
            Start-Process -WindowStyle Hidden -FilePath $python -WorkingDirectory $repo -ArgumentList "-u -m atlus.simulation.$($tasks[$task])" -RedirectStandardOutput "$base/$task-$stamp.log" -RedirectStandardError "$base/$task-$stamp.err" -PassThru | Select-Object Id
        }
    } else {
        $opts=@('-m','atlus.simulation.c1_checkpoint')
        if ($Action -eq 'Export') { $opts+='--export' }
        & $python @opts
        if ($LASTEXITCODE -ne 0) { throw "C1 audit failed with $LASTEXITCODE" }
        $progress=Get-Content -LiteralPath "$base/progress.json" -Raw | ConvertFrom-Json
        [pscustomobject]@{Paused=$progress.paused;Active=$progress.active -join ', ';HeartbeatAgeSeconds=[Math]::Round([DateTimeOffset]::Now.ToUnixTimeSeconds()-$progress.updated)}
    }
} finally {
    foreach($name in $names){ [Environment]::SetEnvironmentVariable($name,$prior[$name]) }
    Pop-Location
}

# Pinned local CUDA environment for fold 1. Do not replace system or Colab packages.
[CmdletBinding()]
param([switch]$Check)
$ErrorActionPreference='Stop'
$repo=(Resolve-Path "$PSScriptRoot/..").Path
Push-Location $repo
$oldPath=$env:PYTHONPATH
try {
    $python=(Resolve-Path '../atlus/.venv/Scripts/python.exe').Path
    $env:PYTHONPATH='src;dataset/outputs/cuda130-env;dataset/outputs/ann-env;dataset/outputs/traffic-index-env;dataset/outputs/simulation-env'
    if (!(Test-Path 'dataset/outputs/cuda130-env/torch/version.py')) {throw 'CUDA overlay missing'}
    $lock=[IO.File]::Open("$repo/dataset/outputs/r4p7/local.lock",'OpenOrCreate','Write','None')
    try {
        if ($Check) {
            & $python -c "import torch; from atlus.simulation.p7_local import locked; locked(); print(torch.__version__,torch.cuda.get_device_name(),torch.cuda.get_device_capability()); assert torch.cuda.is_available()"
        } else {
            & $python -u -m atlus.simulation.p7_local --fold 1
        }
        if ($LASTEXITCODE -ne 0) {throw "Phase 7 local job exited with $LASTEXITCODE"}
    } finally { $lock.Dispose() }
} finally {
    $env:PYTHONPATH=$oldPath
    Pop-Location
}

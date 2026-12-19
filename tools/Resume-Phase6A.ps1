param([int]$Workers=8)
# Run only after prior local workers are gone. No changes to the host or Colab.
$ErrorActionPreference = 'Stop'
Push-Location (Resolve-Path "$PSScriptRoot/..")
try {
    $env:PYTHONPATH='src;dataset/outputs/ann-env;dataset/outputs/traffic-index-env;dataset/outputs/simulation-env'
    $py=(Resolve-Path '../atlus/.venv/Scripts/python.exe').Path
    $env:SUMO_HOME=(Resolve-Path 'dataset/outputs/simulation-env/sumo').Path
    $env:PATH="$env:SUMO_HOME/bin;$env:PATH"
    $env:OPENBLAS_NUM_THREADS=$env:OMP_NUM_THREADS=$env:MKL_NUM_THREADS='1'
    function Invoke-PhaseSixModule([string]$Task,[string[]]$Options=@()) {
        & $py -m "atlus.simulation.phase6_$Task" @Options
        if ($LASTEXITCODE) { throw "Phase 6A failed in $Task" }
    }
    $out='dataset/outputs/r4p6a'
    if (!(Test-Path "$out/release.json")) {
        & $py -m atlus.simulation.phase6_campaign --workers $Workers
        if ($LASTEXITCODE) {
            if (!(Test-Path "$out/errors.json")) { throw 'Replay interrupted' }
            Invoke-PhaseSixModule 'quarantine'
        }
        Invoke-PhaseSixModule 'supplement'
        if (!(Test-Path "$out/audit.json")) { Invoke-PhaseSixModule 'audit' }
        Invoke-PhaseSixModule 'publish'
    }
    Invoke-PhaseSixModule 'results'
    Invoke-PhaseSixModule 'inspect'
} finally { Pop-Location }

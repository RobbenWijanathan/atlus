# One verified data release per checkpoint. Remote and local tasks have distinct owners.
[CmdletBinding()]
param([ValidateSet(100,200,400,600)][int]$Milestone=200,
      [ValidateSet('promoted','study')][string]$Track,
      [ValidateSet('real','synthetic','mixed','all')][string]$Arm='mixed',
      [ValidatePattern('^[GCNT]+$')][string]$Models='GCNT',
      [int]$Seed=71,[switch]$Balanced,[switch]$Prepare,[switch]$LocalOnly)
$ErrorActionPreference='Stop'
$repo=(Resolve-Path "$PSScriptRoot/..").Path
Push-Location $repo
$names='PYTHONPATH','SUMO_HOME','PATH','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','CUBLAS_WORKSPACE_CONFIG'
$prior=@{}
foreach($name in $names){ $prior[$name]=[Environment]::GetEnvironmentVariable($name) }
try {
    $python=(Resolve-Path '../atlus/.venv/Scripts/python.exe').Path
    $env:PYTHONPATH='src;dataset/outputs/cuda130-env;dataset/outputs/ann-env;dataset/outputs/traffic-index-env;dataset/outputs/simulation-env'
    $env:SUMO_HOME=(Resolve-Path dataset/outputs/simulation-env/sumo).Path
    $env:PATH="$env:SUMO_HOME/bin;$env:PATH"
    $env:OPENBLAS_NUM_THREADS=$env:OMP_NUM_THREADS=$env:MKL_NUM_THREADS='1'
    $env:CUBLAS_WORKSPACE_CONFIG=':4096:8'
    $options = @('--arm',$Arm.ToLowerInvariant(),'--models',$Models.ToUpperInvariant(),'--seed',$Seed)
    if ($Track) { $options += @('--track',$Track.ToLowerInvariant()) }
    if ($Prepare) { $options += '--prepare' }
    if ($LocalOnly) { $options += '--local-only' }
    if ($Balanced) { $options += '--balanced' }
    & $python -u -m atlus.simulation.c1_campaign --milestone $Milestone @options
    if ($LASTEXITCODE -ne 0) { throw "C1 campaign failed with $LASTEXITCODE" }
} finally {
    foreach($name in $names){ [Environment]::SetEnvironmentVariable($name,$prior[$name]) }
    Pop-Location
}

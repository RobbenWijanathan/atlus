# User-level supervisor for the frozen R3 experiment only. No authentication prompts.
[CmdletBinding()]
param([switch]$RegisterAtLogon, [switch]$Check)
$ErrorActionPreference = 'Stop'
# A pwsh host can pass its own module search path to Windows PowerShell.
if ($PSVersionTable.PSEdition -eq 'Desktop') {
    $env:PSModulePath = "$PSHOME\Modules;$env:PSModulePath"
}
$repo = (Resolve-Path "$PSScriptRoot\..\..").Path
Set-Location -LiteralPath $repo
$gpu = Join-Path $repo 'dataset\outputs\colab-v2\r3'
$local = Join-Path $repo 'dataset\outputs\simulation\catalog\r3_matched_01'
$python = (Resolve-Path '..\atlus\.venv\Scripts\python.exe').Path
$shell = (Get-Command powershell.exe -CommandType Application).Source
$shortcut = Join-Path ([Environment]::GetFolderPath('Startup')) 'Atlus R3 recovery.lnk'
$arguments = "-NoLogo -NoProfile -NonInteractive -WindowStyle Hidden -File ""$PSCommandPath"""
$plan = Get-Item "$gpu\transfer\plan.json"
$expires = $plan.LastWriteTimeUtc.AddDays(7)
if ((Get-FileHash $plan.FullName).Hash -ne 'B7B7EBF23450BDDEC98A177BFA3FDDA51465140B55216C33334D25D30DD35E51') {
    throw 'Unexpected R3 package. Inspect manually.'
}
function Test-AtlusLocalBusy {
    try {
        $file = [IO.File]::Open("$local\running.lock",'OpenOrCreate','ReadWrite','None')
        $file.Dispose()
        return $false
    } catch [IO.IOException] { return $true }
}
function Get-AtlusGpuState {
    if (!(Get-Command docker.exe -ErrorAction SilentlyContinue)) { return 'offline' }
    $names = docker.exe ps --format '{{.Names}}' 2>$null
    if ($LASTEXITCODE -ne 0) { return 'offline' }
    if ($names -contains 'atlus-colab-secure') { return 'busy' }
    return 'idle'
}
function Write-AtlusEvent([string]$Message) {
    Add-Content -LiteralPath "$gpu\recovery.log" -Value "$(Get-Date -Format o) $Message"
}
function Start-AtlusWorker([string]$Directory,[string]$Program,[string]$Options) {
    $log = Join-Path $Directory (Get-Date -Format 'yyyyMMdd-HHmmss')
    $child = Start-Process -FilePath $Program -ArgumentList $Options -WorkingDirectory $repo -WindowStyle Hidden -PassThru -RedirectStandardOutput "$log.log" -RedirectStandardError "$log.err"
    Write-AtlusEvent "Started $Directory PID $($child.Id)"
}
if ($Check) {
    [pscustomobject]@{ LocalBusy=(Test-AtlusLocalBusy); Colab=(Get-AtlusGpuState); AtLogon=(Test-Path -LiteralPath $shortcut); ExpiresUtc=$expires }
    return
}
if ($RegisterAtLogon) {
    if (Test-Path -LiteralPath $shortcut) { throw 'Startup shortcut already exists' }
    $link = (New-Object -ComObject WScript.Shell).CreateShortcut($shortcut)
    $link.TargetPath = $shell
    $link.Arguments = $arguments
    $link.WorkingDirectory = $repo
    $link.Description = 'Resume the Atlus R3 study until completion, hold or seven days after staging.'
    $link.WindowStyle = 7
    $link.Save()
}
try { $lock = [IO.File]::Open("$gpu\supervisor.lock",'OpenOrCreate','Write','None') }
catch [IO.IOException] { return }
try {
    $env:PYTHONPATH = 'src;dataset/outputs/ann-env;dataset/outputs/traffic-index-env;dataset/outputs/simulation-env'
    $env:SUMO_HOME = (Resolve-Path dataset/outputs/simulation-env/sumo).Path
    $env:OPENBLAS_NUM_THREADS = $env:OMP_NUM_THREADS = $env:MKL_NUM_THREADS = '1'
    $cpuTries = $gpuTries = 0
    $nextCpu = $nextGpu = [datetime]::MinValue
    Write-AtlusEvent 'Monitoring R3'
    while ([datetime]::UtcNow -lt $expires -and !(Test-Path "$gpu\STOP-RECOVERY")) {
        try {
            $now = [datetime]::UtcNow
            $state = Get-Content "$local\progress.json" -Raw | ConvertFrom-Json
            $cpuDone = ($state.status -in @('complete','paused','review')) -or (Test-Path "$local\PAUSE")
            $gpuDone = (Test-Path "$gpu\returned\complete.json") -or (Test-Path "$gpu\returned\hold.json") -or (Test-Path "$gpu\PAUSE")
            if (!$cpuDone -and $now -ge $nextCpu -and !(Test-AtlusLocalBusy)) {
                if ($cpuTries -ge 3) { $cpuDone = $true }
                else {
                    $cpuTries++
                    $nextCpu = $now.AddMinutes(5)
                    Start-AtlusWorker $local $python '-u -m atlus.simulation.ann_v2_r3_sumo --workers 6'
                }
            }
            if (!$gpuDone -and $now -ge $nextGpu -and (Get-AtlusGpuState) -eq 'idle') {
                if ($gpuTries -ge 6) { $gpuDone = $true }
                else {
                    $gpuTries++
                    $nextGpu = $now.AddMinutes([math]::Min(60,5*[math]::Pow(2,$gpuTries-1)))
                    Start-AtlusWorker $gpu $shell "-NoProfile -NonInteractive -File ""$PSScriptRoot\Atlus-Colab.ps1"" -Action Run -Campaign r3"
                }
            }
            foreach ($panel in 'models','pairs') {
                $due = if ($panel -eq 'models') { Test-Path "$gpu\returned\complete.json" } else { $state.status -eq 'complete' }
                if ($due -and !(Test-Path "$gpu\$panel.json") -and !(Test-Path "$gpu\$panel.error")) {
                    & $python -m atlus.simulation.ann_v2_r3_results $panel *> "$gpu\$panel.log"
                    if ($LASTEXITCODE) { Set-Content "$gpu\$panel.error" 'See evaluation log' }
                }
            }
            if ($cpuDone -and $gpuDone) { break }
        } catch { Write-AtlusEvent $_.Exception.Message }
        Start-Sleep -Seconds 60
    }
    Write-AtlusEvent "Recovery ended. Local launches $cpuTries, GPU client launches $gpuTries"
    if (Test-Path -LiteralPath $shortcut) {
        $link = (New-Object -ComObject WScript.Shell).CreateShortcut($shortcut)
        if ($link.TargetPath -eq $shell -and $link.Arguments -eq $arguments) {
            Remove-Item -LiteralPath $shortcut
        }
    }
} finally { $lock.Dispose() }

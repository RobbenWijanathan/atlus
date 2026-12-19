# Read-only progress. Only hashes from on-disk receipts count as saved work.
$ErrorActionPreference='Stop'
$root=(Resolve-Path "$PSScriptRoot/../dataset/outputs").Path
$remote="$root/colab-v2/r4p7b/returned"
$local="$root/r4p7/gpu"
function Read-PhaseSevenReport([string]$File) {
    if (Test-Path -LiteralPath $File) {
        Get-Content -Raw -LiteralPath $File | ConvertFrom-Json
    }
}
$jobs=@()
foreach($fold in 1,2,3) {
    foreach($kind in 'T','W','G','L','Q') {
        $task="B$kind$fold-71"
        $progress=$null
        if ($kind -in 'T','W') {
            $device='CPU'
            $base="$root/r4p7/fits"
        } elseif ($fold -eq 1) {
            $device='Local GPU'
            $base=$local
            $progress=Read-PhaseSevenReport "$base/fold1.json"
        } else {
            $device='Colab'
            $base=$remote
            $progress=Read-PhaseSevenReport "$base/progress.json"
        }
        $path="$base/$task"
        $h=Read-PhaseSevenReport "$path/history.json"
        $saved=$null
        $when=$null
        $report=$null
        $phase='queued'
        $pass=$null
        $best=$null
        if (Test-Path -LiteralPath $path) {
            $phase='pending'
            if($device -ne 'CPU') {
                foreach($ck in (Get-ChildItem -LiteralPath $path -Filter '*.pt' | Sort-Object Name -Descending)) {
                    if ((Get-FileHash -LiteralPath $ck.FullName).Hash -eq $ck.BaseName.Split('-')[1]) {
                        $saved=[int]$ck.BaseName.Split('-')[0]
                        $when=$ck.LastWriteTime.ToString('HH:mm:ss')
                        break
                    }
                }
            }
        }
        if ($progress.task -eq $task) {
            $phase=$progress.phase
            $pass=$progress.epoch
            $best=$progress.best
            $report=[Math]::Round($progress.p90,1)
            $stamp=if($device -eq 'Colab'){$progress.updated}else{$progress.timestamp}
            if ([DateTimeOffset]::UtcNow.ToUnixTimeSeconds()-$stamp -gt 300) { $phase='stale' }
        }
        if ($h) {
            $pass=$h.epoch
            $best=$h.best
            $phase='syncing'
            $expected=if($device -eq 'CPU'){$h.files.'predictions.npz'}else{$h.predictions}
            if ((Test-Path "$path/predictions.npz") -and
                    (Get-FileHash -LiteralPath "$path/predictions.npz").Hash -eq $expected -and
                    ($device -eq 'CPU' -or $saved -eq $h.step)) {
                $phase='verified'
                $when=(Get-Item -LiteralPath "$path/history.json").LastWriteTime.ToString('HH:mm:ss')
            }
        }
        $jobs+=[pscustomobject]@{Task=$task;Device=$device;State=$phase;Epoch=$pass;Selected=$best;SavedStep=$saved;LastLocal=$when;P90Seconds=$report}
    }
}
$jobs

$ErrorActionPreference = 'Stop'
$base=(Resolve-Path "$PSScriptRoot/../..").Path
$web=(Resolve-Path "$PSScriptRoot/..").Path
if (!(Test-Path "$base/atlus-surrogate")) { $base=Split-Path $base }
$c1=Join-Path $base 'atlus-surrogate/dataset/outputs/c1'
docker run --rm --network none --cpus=2 --memory=8g --memory-swap=8g --pids-limit=256 --cap-drop=ALL --security-opt=no-new-privileges --mount "type=bind,source=$web,target=/lab/atlus-web" --mount "type=bind,source=$base/atlus-pre-c2/src,target=/lab/atlus-pre-c2/src,readonly" --mount "type=bind,source=$c1,target=/lab/atlus-surrogate/dataset/outputs/c1,readonly" atlus-bench:local python -u bench.py --limited
exit $LASTEXITCODE

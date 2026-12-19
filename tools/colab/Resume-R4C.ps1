# Narrow, time-bounded restart of the frozen T4 campaign, under the same user.
[CmdletBinding()]
param([switch]$Check,[switch]$RegisterAtLogon)
$ErrorActionPreference = 'Stop'
$repo = (Resolve-Path "$PSScriptRoot\..\..").Path
Set-Location -LiteralPath $repo
$base = Join-Path $repo 'dataset\outputs\colab-v2\r4c'
$launcher = Join-Path $PSScriptRoot 'Atlus-Colab.ps1'
$shortcut = Join-Path ([Environment]::GetFolderPath('Startup')) 'Atlus R4C recovery.lnk'
$expires = [datetime]::Parse('2026-12-20T14:00:00Z').ToUniversalTime()
$expected = @{
    'cell.py'='8DCD11C9CAB0331B22AD8C748E4CFB7563CF473A827194ACBAC7300C0CD536B4'
    'run.py'='422C1DCBF2A549BE931BCEF22FB9EAA1CD60BA7DDD625DAAD35216D8DC453BC6'
    'parts.json'='C8162EA065F764A8AA0685538C8125EBCF5AB36F39652B7F34D76C3C1CFEE3B5'
}
function Test-AtlusR4Stop {
    return (([datetime]::UtcNow -ge $expires) -or (Test-Path "$base\PAUSE") -or
        (Test-Path "$base\returned\hold.json") -or (Test-Path "$base\returned\complete.json"))
}
function Assert-AtlusR4Job {
    foreach ($name in $expected.Keys) {
        if ((Get-FileHash -LiteralPath "$base\transfer\$name").Hash -ne $expected[$name]) { throw "Changed $name" }
    }
    if ((Get-FileHash -LiteralPath $launcher).Hash -ne '37D0A0681F393A9C21001C3DCEC40412ECFC0D67ECC8417B19DA1F53D49B732A' -or
        !(Test-Path "$base\returned\use-t4")) { throw 'Unexpected launcher or accelerator' }
}
Assert-AtlusR4Job
if ($Check) {
    [pscustomobject]@{Stop=(Test-AtlusR4Stop); Registered=(Test-Path $shortcut); ExpiresUtc=$expires}
    return
}
if (Test-AtlusR4Stop) { return }
if ($RegisterAtLogon) {
    if (Test-Path $shortcut) { throw 'Existing startup entry' }
    $link = (New-Object -ComObject WScript.Shell).CreateShortcut($shortcut)
    $link.TargetPath = (Get-Command powershell.exe -CommandType Application).Source
    $link.Arguments = "-NoLogo -NoProfile -NonInteractive -WindowStyle Hidden -File `"$PSCommandPath`""
    $link.WorkingDirectory = $repo
    $link.Description = 'Resume Atlus Phase 4C T4 until completion or 20 December 2026 UTC'
    $link.WindowStyle = 7
    $link.Save()
    return
}
try { $lock=[IO.File]::Open("$base\recovery.lock",'OpenOrCreate','Write','None') }
catch [IO.IOException] { return }
try {
    while (!(Test-AtlusR4Stop)) {
        Start-Sleep -Seconds 60
        if ((Test-AtlusR4Stop) -or !(Get-Command docker.exe -ErrorAction SilentlyContinue)) { continue }
        try { $running = docker.exe ps --format '{{.Names}}' 2>$null } catch { continue }
        if ($LASTEXITCODE -ne 0 -or $running -contains 'atlus-colab-secure') { continue }
        Assert-AtlusR4Job
        $record = "$base\restarts.log"
        if ((Test-Path $record) -and @(Get-Content $record).Count -ge 4) { break }
        Add-Content $record ([datetime]::UtcNow.ToString('o'))
        try { & $launcher -Action Run -Campaign r4c *> "$base\recovery.log" }
        catch { Start-Sleep -Seconds 120 }
    }
} finally { $lock.Dispose() }

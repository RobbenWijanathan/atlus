# Use the same Windows user, machine and Docker volumes across Atlus runs.
[CmdletBinding()]
param([ValidateSet('Test','Status','Authorize','Check','Usage','Run','StopR2','ReleaseR3')][string]$Action='Status',
      [ValidateSet('r1','r2','r3','r4c','r4p7b')][string]$Campaign='r1')
$ErrorActionPreference = 'Stop'
if ($env:OS -ne 'Windows_NT') { throw 'This launcher uses Windows DPAPI.' }
$store = Join-Path ([Environment]::GetFolderPath('LocalApplicationData')) 'Atlus\Colab'
$path = Join-Path $store 'unlock.dpapi'
$root = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot "..\..\dataset\outputs\colab-v2\$Campaign"))
if ($Action -eq 'Run' -and !(Test-Path -LiteralPath (Join-Path $root 'transfer\run.py'))) {
    throw "Stage $Campaign before starting Colab."
}
if (!(Test-Path -LiteralPath $path)) {
    if ($Action -ne 'Test') { throw 'No local unlock key. Use Test for initial setup.' }
    [void][IO.Directory]::CreateDirectory($store)
    $bytes = New-Object byte[] 32
    $rng = [Security.Cryptography.RandomNumberGenerator]::Create()
    try {
        $rng.GetBytes($bytes)
        $key = ConvertTo-SecureString -String ([Convert]::ToBase64String($bytes)) -AsPlainText -Force
        $blob = ConvertFrom-SecureString -SecureString $key
        $file = [IO.File]::Open($path,'CreateNew','Write','None')
        try {
            $encrypted = [Text.Encoding]::ASCII.GetBytes($blob)
            $file.Write($encrypted,0,$encrypted.Length)
        } finally { $file.Dispose() }
    } finally { $rng.Dispose(); [Array]::Clear($bytes,0,$bytes.Length) }
}
$unlock = ConvertTo-SecureString -String ([IO.File]::ReadAllText($path))

function Write-AtlusSecretLine([IO.StreamWriter]$Writer,[Security.SecureString]$Value) {
    $ptr = [Runtime.InteropServices.Marshal]::SecureStringToBSTR($Value)
    try {
        $Writer.WriteLine([Runtime.InteropServices.Marshal]::PtrToStringBSTR($ptr))
        $Writer.Flush()
    } finally { [Runtime.InteropServices.Marshal]::ZeroFreeBSTR($ptr) }
}

function Invoke-AtlusColab([string]$Mode) {
    $opts = 'run --rm -i --name atlus-colab-secure --mount type=volume,source=atlus-colab-keys,target=/root/.local/share/python_keyring'
    $opts += ' --mount type=volume,source=atlus-colab-state,target=/root/.config/colab-cli'
    if ($Mode -in @('write-test','read-test','status')) { $opts += ' --network none' }
    if ($Mode -eq 'usage') {
        $opts = $opts.Replace('--name atlus-colab-secure ', '--name atlus-colab-usage ')
        $opts += " --mount ""type=bind,source=$PSScriptRoot\secure_cli.py,target=/opt/atlus/secure_cli.py,readonly"""
    } elseif ($Mode -eq 'stopr2') {
        $opts = $opts.Replace('--name atlus-colab-secure ', '--name atlus-colab-stop-r2 ')
        $opts += " --mount ""type=bind,source=$PSScriptRoot\stop_r2.py,target=/job/run.py,readonly"""
        $opts += " --mount ""type=bind,source=$root\transfer\plan.json,target=/job/plan.json,readonly"""
        $Mode = 'run'
    } elseif ($Mode -in @('run','releaser3')) {
        if ($Mode -eq 'releaser3' -and $Campaign -ne 'r3') { throw 'Specify -Campaign r3' }
        if ($Campaign -eq 'r3' -and ($Mode -eq 'releaser3' -or (Test-Path "$root\prefer-l4"))) {
            $Mode = if ($Mode -eq 'releaser3') { 'release-r3' } else { 'run-l4' }
            $opts += " --mount ""type=bind,source=$PSScriptRoot\secure_cli.py,target=/opt/atlus/secure_cli.py,readonly"""
            $opts += " --mount ""type=bind,source=$PSScriptRoot\r3_runtime.py,target=/opt/atlus/r3_runtime.py,readonly"""
        }
        $opts += " --mount ""type=bind,source=$root\transfer,target=/job,readonly"""
        $opts += " --mount ""type=bind,source=$root\returned,target=/returned"""
    }
    $start = New-Object Diagnostics.ProcessStartInfo
    $start.FileName = (Get-Command docker.exe -CommandType Application).Source
    $start.Arguments = "$opts atlus-colab-cli:r1 $Mode"
    $start.UseShellExecute = $false
    $start.CreateNoWindow = $true
    $start.RedirectStandardInput = $true
    $start.RedirectStandardOutput = $true
    $child = [Diagnostics.Process]::Start($start)
    try {
        Write-AtlusSecretLine $child.StandardInput $unlock
        while ($null -ne ($line = $child.StandardOutput.ReadLine())) {
            if ($line -eq 'ATLUS_LOCAL_AUTH_INPUT' -and $Mode -eq 'authorize') {
                $answer = Read-Host 'Paste the Google code here in this terminal' -AsSecureString
                try { Write-AtlusSecretLine $child.StandardInput $answer } finally { $answer.Dispose() }
            } elseif ($Mode -eq 'authorize' -and $line -match '^\s*https://accounts\.google\.com/') {
                Write-Host 'Open this URL in your browser and approve Colab access:'
                Write-Host ($line.Trim())
            } else { Write-Output $line }
        }
        $child.WaitForExit()
        if ($child.ExitCode -ne 0) { throw "Colab $Mode failed with exit code $($child.ExitCode)." }
    } finally {
        $child.StandardInput.Close()
        $child.Dispose()
    }
}

try {
    switch ($Action) {
        StopR2 { if ($Campaign -ne 'r2') { throw 'Specify -Campaign r2' }; Invoke-AtlusColab 'stopr2' }
        Test { Invoke-AtlusColab 'write-test'; Invoke-AtlusColab 'read-test' }
        Authorize { Invoke-AtlusColab 'authorize'; Invoke-AtlusColab 'check' }
        default { Invoke-AtlusColab $Action.ToLowerInvariant() }
    }
} finally { $unlock.Dispose() }

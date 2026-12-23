[CmdletBinding()]
param([switch]$Install, [switch]$Probe, [switch]$Start,
      [ValidateSet('core','anchor','pages','classic','edit','layer')][string]$Reading)
$ErrorActionPreference = 'Stop'
Push-Location "$PSScriptRoot\.."
$old = $env:PAPERLENS_STRONG
$priorReading = $env:PAPERLENS_READING
try {
    if ($Reading) { $env:PAPERLENS_READING = $Reading }
    $python = '.\.venv-agent\Scripts\python.exe'
    if (!(Test-Path -LiteralPath $python)) { throw 'Run scripts\setup-agent.ps1 first.' }
    if ($Install) {
        & $python -X utf8 -u -m scripts.fetch_strong
        if ($LASTEXITCODE) { throw 'Download or digest verification failed. Rerun with -Install to resume.' }
    }
    $env:PAPERLENS_STRONG = 'on'
    & $python -X utf8 -c 'from research.strong_runtime import capability; c=capability(); print(c); raise SystemExit(0 if c["available"] else 2)'
    if ($LASTEXITCODE) { throw 'Missing local backend or weights. Run .\scripts\strong.ps1 -Install.' }
    if ($Probe) {
        & $python -X utf8 -m scripts.probe_strong
        if ($LASTEXITCODE) { throw 'GPU smoke test failed. Check .local\agent24\startup.log and GPU memory.' }
    }
    if ($Start) { & .\start-agent.ps1 }
} finally {
    $env:PAPERLENS_STRONG = $old
    $env:PAPERLENS_READING = $priorReading
    Pop-Location
}

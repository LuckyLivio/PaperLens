# Optional, project-local Qwen3-8B NF4. No system Python or CUDA changes.
$ErrorActionPreference='Stop'
$root=Split-Path -Parent $PSScriptRoot
Push-Location $root
try {
    $python=Join-Path $root '.venv-agent\Scripts\python.exe'
    if (!(Test-Path -LiteralPath $python)) { throw 'Run the standard setup-agent.ps1 first.' }
    $site=Join-Path $root '.local\agent22\quant'
    & $python -m pip install --target $site --no-deps --only-binary=:all: --index-url https://pypi.org/simple bitsandbytes==0.48.2 accelerate==1.10.1
    if ($LASTEXITCODE) { throw 'Could not install the optional local CUDA dependencies.' }
    & $python -X utf8 -m scripts.agent_large
    if ($LASTEXITCODE) { throw 'Qwen files incomplete. Check connection and free space. Rerun to resume.' }
    Write-Host 'Before launching, set $env:PAPERLENS_FACT_MODEL="Qwen3-8B-NF4" in this PowerShell session.'
} finally { Pop-Location }

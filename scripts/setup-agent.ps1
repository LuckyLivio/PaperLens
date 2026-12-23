[CmdletBinding()]
param([switch]$Models,[switch]$Planner)
$ErrorActionPreference='Stop'
Push-Location "$PSScriptRoot\.."
try {
    $py='.venv-agent\Scripts\python.exe'
    if (!(Test-Path .venv-rank\Lib\site-packages\torch)) { throw 'Prepare the pinned .venv-rank first. See README-v1.md.' }
    if (!(Test-Path $py)) { py -3.12 -m venv .venv-agent }
    & $py -m pip install --index-url https://pypi.org/simple --only-binary=:all: --ignore-installed -r requirements-agent.lock.txt
    if ($LASTEXITCODE) { throw 'Agent dependencies failed' }
    (Resolve-Path .venv-rank\Lib\site-packages).Path | Set-Content .venv-agent\Lib\site-packages\rank.pth -Encoding utf8
    & $py -m pip check
    if ($LASTEXITCODE) { throw 'Incompatible agent environment' }
    if ($Models) {
        foreach ($m in 'embed','rerank') {
            & $py -m scripts.agent_models $m
            if ($LASTEXITCODE) { throw "Could not verify $m weights" }
        }
    }
    if ($Planner) {
        & $py -m scripts.agent_nli
        if ($LASTEXITCODE) { throw 'Could not verify NLI weights' }
        & $py -m scripts.agent_models chat
        if ($LASTEXITCODE) { throw 'Could not verify planner weights' }
    }
} finally { Pop-Location }

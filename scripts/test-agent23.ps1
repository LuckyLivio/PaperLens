[CmdletBinding()]
param([switch]$Live, [switch]$Legacy, [switch]$Recovery)
$ErrorActionPreference = 'Stop'
Push-Location "$PSScriptRoot\.."
try {
    $python = '.\.venv-agent\Scripts\python.exe'
    & $python -X utf8 -m eval23.sealed check
    if ($LASTEXITCODE) { throw 'The 2.3 experimental seal differs from the archived inputs.' }
    & $python -X utf8 -m eval23.heldout.audit
    if ($LASTEXITCODE) { throw 'Source and reference checks failed.' }
    & .\scripts\test-agent22.ps1 -Live:$Live -Legacy:$Legacy
    if ($LASTEXITCODE) { throw 'Regression suite failed.' }
    if ($Recovery) {
        & $python -X utf8 -m scripts.agent_recovery --matrix
        if ($LASTEXITCODE) { throw 'Matrix checkpoint replay failed.' }
    }
} finally { Pop-Location }

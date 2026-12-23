[CmdletBinding()]
param([switch]$Live, [switch]$Legacy, [switch]$Recovery)
$ErrorActionPreference = 'Stop'
Push-Location "$PSScriptRoot\.."
try {
    $python = '.\.venv-agent\Scripts\python.exe'
    foreach ($step in @('eval24.seal check','eval24.dev.verify_oracle','eval24.heldout.audit')) {
        $argv = $step.Split(' ')
        & $python -X utf8 -m @argv
        if ($LASTEXITCODE) { throw "Failed input verification in $step" }
    }
    & .\scripts\test-agent23.ps1 -Live:$Live -Legacy:$Legacy
    if ($LASTEXITCODE) { throw 'Regression suite failed.' }
    if ($Recovery) {
        # Dedicated schema, real server restart, first registered three-paper browser control.
        & $python -X utf8 -m scripts.agent_recovery --strong --browser-survey
        if ($LASTEXITCODE) { throw '20B synthesis checkpoint test failed. Preserve database and logs.' }
    }
} finally { Pop-Location }

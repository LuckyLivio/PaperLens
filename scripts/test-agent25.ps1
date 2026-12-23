[CmdletBinding()]
param([switch]$Live, [switch]$Legacy, [switch]$Recovery, [switch]$Archive)
$ErrorActionPreference='Stop'
Push-Location "$PSScriptRoot\.."
try {
    $python='.\.venv-agent\Scripts\python.exe'
    foreach ($step in @('eval25.seal check','eval25.heldout.audit','eval25.heldout.verify_oracle')) {
        $options=$step.Split(' ')
        & $python -B -X utf8 -m @options
        if ($LASTEXITCODE) {throw "Failed integrity check in $step"}
    }
    & .\scripts\test-agent24.ps1 -Live:$Live -Legacy:$Legacy
    if ($LASTEXITCODE) {throw 'Regression suite failed.'}
    if ($Archive) {
        & $python -B -X utf8 -m eval25.verify
        if ($LASTEXITCODE) {throw 'Archived results changed.'}
    }
    if ($Recovery) {
        & $python -B -X utf8 -m scripts.agent_recovery --strong --browser-survey
        if ($LASTEXITCODE) {throw 'Failed write-to-review recovery test.'}
    }
} finally { Pop-Location }

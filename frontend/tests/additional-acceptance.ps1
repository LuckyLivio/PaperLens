[CmdletBinding()]
param([Parameter(Mandatory)][ValidateSet('cold','upload','workbench','lab','annotations')] [string]$Suite,[Parameter(Mandatory)][int]$Port,[ValidatePattern('^[a-zA-Z0-9-]+$')][string]$RunTag='run1')
$ErrorActionPreference='Stop'
$proj = (Resolve-Path (Join-Path $PSScriptRoot '../..')).Path
$cache = if ($env:PAPERLENS_CACHE) {$env:PAPERLENS_CACHE} else { 'E:\PaperLensCache' }
$runtime = Join-Path $proj ".local\release-browser\$Suite-$RunTag"
$records = Join-Path $proj "artifacts\final\browser\extra\$Suite-$RunTag"
if ((Test-Path -LiteralPath $records) -or (Test-Path -LiteralPath $runtime)) {throw 'Use a new run tag. Existing evidence is preserved.'}
if (Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue) {throw "Port $Port is in use."}
New-Item -ItemType Directory -Path $runtime,$records | Out-Null
$python=Join-Path $proj '.venv-rank\Scripts\python.exe'
# Each fixture may temporarily override local model and server paths process-wide.
$names = @(
    'PAPERLENS_CACHE','PAPERLENS_PARSER_HOME','PAPERLENS_LIBRARY','PAPERLENS_TIER',
    'PAPERLENS_SOCKET_GUARD','PYTHONPATH','HF_HOME','HF_HUB_OFFLINE','HF_DATASETS_OFFLINE',
    'TRANSFORMERS_OFFLINE','HF_HUB_DISABLE_TELEMETRY','PYTHONUTF8','TEMP','TMP',
    'PAPERLENS_BROWSER_TEMP','PAPERLENS_E2E_URL','PAPERLENS_E2E_OUT','PAPERLENS_PREVIEW_E2E_OUT',
    'PAPERLENS_RELEASE_E2E_OUT','PAPERLENS_E2E_PDF','PAPERLENS_RELEASE_COMPARE',
    'PAPERLENS_RELEASE_QUERY','PAPERLENS_PREVIEW_UPLOAD_PDF'
)
$previous = @{}
foreach ($name in $names) { $previous[$name] = [Environment]::GetEnvironmentVariable($name, 'Process') }
$env:PAPERLENS_CACHE=$cache
$env:PAPERLENS_PARSER_HOME=Join-Path $cache 'parser'
$env:PAPERLENS_LIBRARY=Join-Path $runtime 'library'
$env:PAPERLENS_TIER=if ($Suite -in 'cold','upload') {'basic'} else {'standard'}
$env:PAPERLENS_SOCKET_GUARD='1'
$env:PYTHONPATH=Join-Path $proj 'scripts\offline_guard'
$env:HF_HOME=Join-Path $cache 'hf'
$env:HF_HUB_OFFLINE='1'
$env:HF_DATASETS_OFFLINE='1'
$env:TRANSFORMERS_OFFLINE='1'
$env:HF_HUB_DISABLE_TELEMETRY='1'
$env:PYTHONUTF8='1'
$env:TEMP=Join-Path $cache 'temp'
$env:TMP=$env:TEMP
$env:PAPERLENS_BROWSER_TEMP=Join-Path $cache 'browser-temp'
$env:PAPERLENS_E2E_URL="http://127.0.0.1:$Port"
$env:PAPERLENS_E2E_OUT=$records
$env:PAPERLENS_PREVIEW_E2E_OUT=$records
$env:PAPERLENS_RELEASE_E2E_OUT=$records
$env:PAPERLENS_E2E_PDF=Join-Path $cache 'parser\papers\bleu-acl.pdf'
function Start-Fixture([string]$Name) {
    $argv="-m paperlens.server --port $Port --stop-file " + '"' + (Join-Path $runtime 'stop-request') + '"'
    $child=Start-Process -FilePath $python -ArgumentList $argv -WindowStyle Hidden -WorkingDirectory $proj -RedirectStandardOutput (Join-Path $runtime "$Name.out.log") -RedirectStandardError (Join-Path $runtime "$Name.err.log") -PassThru
    for ($i=0;$i -lt 60;$i++) {
        if ($child.HasExited) {break}
        try {if ((Invoke-RestMethod "$env:PAPERLENS_E2E_URL/api/health" -TimeoutSec 2).status -eq 'ok') {return $child}} catch {Start-Sleep -Milliseconds 300}
    }
    if (!$child.HasExited) {New-Item -ItemType File -Path (Join-Path $runtime 'stop-request') -Force | Out-Null}
    throw "Isolated service failed health check. See $runtime."
}
function Stop-Fixture($child) {
    if ($null -ne $child -and !$child.HasExited) {
        New-Item -ItemType File -Path (Join-Path $runtime 'stop-request') -Force | Out-Null
        if (!$child.WaitForExit(30000)) {throw "Isolated service needs further shutdown inspection: $runtime"}
    }
}
function Invoke-Browser([string]$Script,[string]$Mode='') {
    if ($Mode) {node $Script $Mode} else {node $Script}
    if ($LASTEXITCODE -ne 0) {throw "$Script $Mode returned $LASTEXITCODE"}
}
$service=$null
Push-Location (Join-Path $proj 'frontend')
try {
    if ($Suite -eq 'annotations') {
        & (Join-Path $proj 'scripts\v3_workbench_acceptance.ps1') -Port $Port -Tag "p11-annotations-$RunTag" -Suite annotations
        if ($LASTEXITCODE -ne 0) {throw 'Annotation regression failed'}
    } else {
        $service=Start-Fixture 'server'
        switch ($Suite) {
            'lab' {Invoke-Browser 'tests/laboratory.e2e.mjs'}
            'workbench' {
                $env:PAPERLENS_RELEASE_COMPARE='1'
                $env:PAPERLENS_RELEASE_QUERY='How does BLEU prevent very short translations from receiving an artificially high score?'
                Invoke-Browser 'tests/release-workbench.e2e.mjs'
            }
            'cold' {
                $env:PAPERLENS_E2E_PDF=Join-Path $cache 'release\P17-1099.pdf'
                Invoke-Browser 'tests/release-cold.e2e.mjs' 'import'
                Invoke-Browser 'tests/release-cold.e2e.mjs' 'search'
                Stop-Fixture $service
                $service=Start-Fixture 'restart'
                Invoke-Browser 'tests/release-cold.e2e.mjs' 'restart'
            }
            'upload' {
                $env:PAPERLENS_PREVIEW_UPLOAD_PDF=Join-Path $cache 'release\P17-1099.pdf'
                Invoke-Browser 'tests/pdf-preview.e2e.mjs' 'upload'
            }
        }
    }
} finally {
    try {
        Stop-Fixture $service
    } finally {
        Pop-Location
        foreach ($name in $names) {
            [Environment]::SetEnvironmentVariable($name, $previous[$name], 'Process')
        }
    }
}

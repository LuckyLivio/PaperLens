[CmdletBinding()]
param(
    [ValidateRange(1024,65535)][int]$Port = 8769,
    [ValidatePattern('^[A-Za-z0-9-]+$')][string]$Tag = (Get-Date -Format 'yyyyMMdd-HHmmss'),
    [ValidateSet('standard','basic')][string]$Tier = 'standard',
    [ValidateSet('phase08','annotations')][string]$Suite = 'phase08'
)
$ErrorActionPreference = 'Stop'
$repo = Split-Path -Parent $PSScriptRoot
$python = Join-Path $repo '.venv-rank\Scripts\python.exe'
$cache = if ($env:PAPERLENS_CACHE) { $env:PAPERLENS_CACHE } else { 'E:\PaperLensCache' }
$origin = "http://127.0.0.1:$Port"
$run = Join-Path $repo ".local\phase08-workbench\$Tag"
$filename = if ($Tier -eq 'standard') { 'bleu-acl.pdf' } else { 'rouge-acl.pdf' }
$question = if ($Tier -eq 'standard') {
    'How does BLEU prevent very short translations from receiving an artificially high score?'
} else {
    'What did Lin and Och find about using ROUGE-L, W, and S for automatic evaluation of machine translation?'
}
if (Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue) {
    throw "The isolated port $Port is already in use."
}
$evidenceDirectory = if ($Suite -eq 'annotations') { "artifacts\release\after\$Tag" } else { "artifacts\v3\browser\$Tag" }
if (Test-Path -LiteralPath (Join-Path $repo $evidenceDirectory)) {
    throw "Browser evidence already exists for $Tag."
}
if ($Suite -eq 'annotations' -and $Tier -ne 'standard') {
    throw 'The annotation fixture uses the public BLEU PDF and its Standard parse.'
}
$settings = @{
    PAPERLENS_CACHE = $cache
    PAPERLENS_PARSER_HOME = Join-Path $cache 'parser'
    PAPERLENS_SOCKET_GUARD = '1'
    PAPERLENS_BROWSER_TEMP = Join-Path $cache 'browser-temp'
    PAPERLENS_TIER = $Tier
    PAPERLENS_LIBRARY = Join-Path $run 'library'
    PAPERLENS_E2E_URL = $origin
    PAPERLENS_E2E_PDF = Join-Path $cache "parser\papers\$filename"
    PAPERLENS_E2E_RESUME = '0'
    PAPERLENS_E2E_CACHE_CHECK = '0'
    PAPERLENS_E2E_RANK_GATE = $null
    PAPERLENS_E2E_METHOD = 'paperrank-v2'
    PAPERLENS_E2E_QUESTION = $question
    PAPERLENS_E2E_PHASE08_TAG = $Tag
    PAPERLENS_E2E_PHASE08_CROSS_PAGE = if ($Tier -eq 'basic') { 'r-p0006-0010' } else { $null }
    PAPERLENS_E2E_PARSE_TIMEOUT = '20000'
    PYTHONPATH = Join-Path $PSScriptRoot 'offline_guard'
    HF_HOME = Join-Path $cache 'hf'
    HF_HUB_OFFLINE = '1'
    TRANSFORMERS_OFFLINE = '1'
    HF_HUB_DISABLE_TELEMETRY = '1'
    PYTHONUTF8 = '1'
    TEMP = Join-Path $cache 'temp'
    TMP = Join-Path $cache 'temp'
}
$previous = @{}
$child = $null
Push-Location $repo
try {
    foreach ($entry in $settings.GetEnumerator()) {
        $previous[$entry.Key] = [Environment]::GetEnvironmentVariable($entry.Key, 'Process')
        [Environment]::SetEnvironmentVariable($entry.Key, $entry.Value, 'Process')
    }
    & $python -m scripts.v3_workbench_stage $Tag --tier $Tier
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    $stop = Join-Path $run 'stop-request'
    $stdout = Join-Path $run 'server.out.log'
    $stderr = Join-Path $run 'server.err.log'
    $argv = "-m paperlens.server --port $Port --stop-file " + '"' + $stop + '"'
    $child = Start-Process -FilePath $python -ArgumentList $argv -WorkingDirectory $repo -WindowStyle Hidden -PassThru -RedirectStandardOutput $stdout -RedirectStandardError $stderr
    $health = $null
    for ($i = 0; $i -lt 30; $i++) {
        if ($child.HasExited) { break }
        try {
            $health = Invoke-RestMethod -Uri "$origin/api/health" -TimeoutSec 2
            break
        } catch { Start-Sleep -Milliseconds 250 }
    }
    $requiredMethod = if ($Suite -eq 'annotations') { 'bm25' } else { 'paperrank-v2-pdf' }
    if (-not ($health.methods | Where-Object { $_.id -eq $requiredMethod -and $_.available })) {
        throw "The local method $requiredMethod is unavailable. See $stderr."
    }
    Push-Location frontend
    try {
        if ($Suite -eq 'annotations') {
            node tests/manual-annotations.e2e.mjs
        } else {
            npm.cmd run test:e2e
        }
        exit $LASTEXITCODE
    } finally { Pop-Location }
} finally {
    try {
        if ($child -and -not $child.HasExited) {
            New-Item -ItemType File -Path $stop -Force | Out-Null
            if (-not $child.WaitForExit(15000)) { throw "The isolated workbench has not stopped. See $stderr." }
        }
    } finally {
        foreach ($entry in $previous.GetEnumerator()) {
            [Environment]::SetEnvironmentVariable($entry.Key, $entry.Value, 'Process')
        }
        Pop-Location
    }
}

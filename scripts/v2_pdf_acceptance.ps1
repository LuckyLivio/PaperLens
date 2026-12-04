[CmdletBinding()]
param(
    [ValidateSet('standard','basic')][string[]]$Tier = @('standard','basic'),
    [ValidateRange(1024,65535)][int]$Port = 8766,
    [switch]$SkipBrowser
)
$ErrorActionPreference = 'Stop'
$repo = Split-Path -Parent $PSScriptRoot
$python = Join-Path $repo '.venv-rank\Scripts\python.exe'
$plCache = if ($env:PAPERLENS_CACHE) { $env:PAPERLENS_CACHE } else { 'E:\PaperLensCache' }
$origin = "http://127.0.0.1:$Port"
if (Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue) {
    throw "回归验收需要空闲的本机端口 $Port"
}
if (-not (Test-Path -LiteralPath (Join-Path $repo 'artifacts\v2\models\selected.json'))) {
    throw '请先冻结验证集选定的 V2 模型'
}

$settings = @{
    PAPERLENS_CACHE = $plCache
    PAPERLENS_PARSER_HOME = Join-Path $plCache 'parser'
    PAPERLENS_SOCKET_GUARD = '1'
    PAPERLENS_BROWSER_TEMP = Join-Path $plCache 'browser-temp'
    PAPERLENS_TIER = $null
    PAPERLENS_LIBRARY = $null
    PAPERLENS_E2E_URL = $origin
    PAPERLENS_E2E_PDF = Join-Path $plCache 'parser\papers\bleu-acl.pdf'
    PAPERLENS_E2E_RESUME = '1'
    PAPERLENS_E2E_CACHE_CHECK = '0'
    PAPERLENS_E2E_RANK_GATE = $null
    PAPERLENS_E2E_METHOD = 'paperrank-v2'
    PAPERLENS_E2E_QUESTION = 'How does BLEU prevent very short translations from receiving an artificially high score?'
    PYTHONPATH = Join-Path $PSScriptRoot 'offline_guard'
    HF_HOME = Join-Path $plCache 'hf'
    HF_HUB_OFFLINE = '1'
    TRANSFORMERS_OFFLINE = '1'
    HF_HUB_DISABLE_TELEMETRY = '1'
    PYTHONUTF8 = '1'
    TEMP = Join-Path $plCache 'temp'
    TMP = Join-Path $plCache 'temp'
}
$previous = @{}
Push-Location $repo
try {
    foreach ($entry in $settings.GetEnumerator()) {
        $previous[$entry.Key] = [Environment]::GetEnvironmentVariable($entry.Key, 'Process')
        [Environment]::SetEnvironmentVariable($entry.Key, $entry.Value, 'Process')
    }
    foreach ($profile in $Tier) {
        $existing = Join-Path $repo "artifacts\v2\pdf\$profile.json"
        if (Test-Path -LiteralPath $existing) { throw "已有回归结果 $existing" }
        & $python -m scripts.v2_pdf_regression stage --tier $profile
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
        $run = Join-Path $repo ".local\phase07-pdf\$profile"
        $env:PAPERLENS_TIER = $profile
        $env:PAPERLENS_LIBRARY = Join-Path $run 'library'
        $nonce = [Guid]::NewGuid().ToString('N')
        $stop = Join-Path $run "stop-$nonce"
        $stdout = Join-Path $run "$nonce.out.log"
        $stderr = Join-Path $run "$nonce.err.log"
        $argsLine = "-m paperlens.server --port $Port --stop-file " + '"' + $stop + '"'
        $child = Start-Process -FilePath $python -ArgumentList $argsLine -WorkingDirectory $repo -WindowStyle Hidden -PassThru -RedirectStandardOutput $stdout -RedirectStandardError $stderr
        try {
            $health = $null
            for ($i = 0; $i -lt 30; $i++) {
                if ($child.HasExited) { break }
                try {
                    $health = Invoke-RestMethod -Uri "$origin/api/health" -TimeoutSec 2
                    break
                } catch { Start-Sleep -Milliseconds 250 }
            }
            if (-not ($health.methods | Where-Object { $_.id -eq 'paperrank-v2' -and $_.available })) {
                throw "V2 未通过本机健康检查。日志 $stderr"
            }
            & $python -m scripts.v2_pdf_regression run --tier $profile --origin $origin
            if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
            if ($profile -eq 'standard' -and -not $SkipBrowser) {
                Push-Location frontend
                try {
                    npm.cmd run test:e2e
                    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
                } finally { Pop-Location }
            }
        } finally {
            if (-not $child.HasExited) {
                New-Item -ItemType File -Path $stop -Force | Out-Null
                if (-not $child.WaitForExit(15000)) { throw "回归服务仍在停止。日志 $stderr" }
            }
        }
    }
    if ($Tier.Count -eq 2) {
        & $python -m scripts.v2_pdf_regression summarize
        exit $LASTEXITCODE
    }
} finally {
    foreach ($entry in $previous.GetEnumerator()) {
        [Environment]::SetEnvironmentVariable($entry.Key, $entry.Value, 'Process')
    }
    Pop-Location
}

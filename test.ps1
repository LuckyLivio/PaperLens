[CmdletBinding()]
param([switch]$SkipFrontend)
$ErrorActionPreference = 'Stop'
Push-Location $PSScriptRoot
$oldReranker = $env:PAPERLENS_RERANKER_DIR
$oldCache = $env:PAPERLENS_CACHE
$oldUtf8 = $env:PYTHONUTF8
try {
    if (!$oldCache -and (Test-Path "$PSScriptRoot\.local\cache\models")) {
        $env:PAPERLENS_CACHE = Join-Path $PSScriptRoot '.local\cache'
    }
    $rankPath = Join-Path $PSScriptRoot '.local\cache\models\Qwen3-Reranker-0.6B-e61197ed45024b0ed8a2d74b80b4d909f1255473'
    if (!$oldReranker -and (Test-Path "$rankPath\model.safetensors")) {
        $env:PAPERLENS_RERANKER_DIR = $rankPath
    }
    $env:PYTHONUTF8 = '1'
    & '.\.venv-rank\Scripts\python.exe' -m pytest -q tests --ignore=tests/test_parser.py --ignore=tests/test_literature.py --ignore-glob=tests/test_agent*.py --ignore=tests/test_semantic_constraints.py --ignore=tests/test_reader_bridge.py --ignore=tests/test_research_tables.py --ignore=tests/test_eval22_report.py --ignore=tests/test_grounding22.py --ignore=tests/test_increments22.py
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    & '.\.venv-parser\Scripts\python.exe' -m unittest discover -s tests -p test_parser.py
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    if (-not $SkipFrontend) {
        Push-Location frontend
        try {
            npm.cmd run test
            if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
            npm.cmd run build
            if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
        } finally { Pop-Location }
    }
} finally {
    $env:PAPERLENS_RERANKER_DIR = $oldReranker
    $env:PAPERLENS_CACHE = $oldCache
    $env:PYTHONUTF8 = $oldUtf8
    Pop-Location
}

[CmdletBinding()]
param([switch]$SkipFrontend)
$ErrorActionPreference = 'Stop'
Push-Location $PSScriptRoot
try {
    $env:PYTHONUTF8 = '1'
    & '.\.venv-rank\Scripts\python.exe' -m pytest -q tests/test_app.py tests/test_ranking.py tests/test_rank_v2.py tests/test_rank_v2_mining.py tests/test_pdf_reconstruct.py tests/test_pdf_domain_ranking.py tests/test_pdf_dataset_v3.py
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
} finally { Pop-Location }

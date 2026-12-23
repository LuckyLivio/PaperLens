param([switch]$Live, [switch]$Legacy)
$ErrorActionPreference='Stop'
Push-Location "$PSScriptRoot\.."
$flags=@('PAPERLENS_SYNTHESIS_E2E','PAPERLENS_TEST_PG','PAPERLENS_LIVE')
$before=@{}
foreach ($flag in $flags) { $before[$flag]=[Environment]::GetEnvironmentVariable($flag) }
try {
    if ($Live) {
        $env:PAPERLENS_SYNTHESIS_E2E='1'
        $env:PAPERLENS_TEST_PG='1'
        $env:PAPERLENS_LIVE='1'
    }
    $suite=(Get-ChildItem tests/test_agent*.py).FullName
    & .\.venv-agent\Scripts\python.exe -X utf8 -m pytest -q $suite tests/test_literature.py tests/test_research_tables.py tests/test_semantic_constraints.py tests/test_reader_bridge.py tests/test_grounding22.py tests/test_eval22_report.py tests/test_increments22.py agent_eval general_eval
    if ($LASTEXITCODE) { throw 'Agent tests failed.' }
    if ($Legacy) { & .\test.ps1 }
} finally {
    foreach ($flag in $flags) { [Environment]::SetEnvironmentVariable($flag,$before[$flag],'Process') }
    Pop-Location
}

[CmdletBinding()]
param([switch]$Resume)
$ErrorActionPreference='Stop'
Push-Location "$PSScriptRoot\.."
$python='.\.venv-agent\Scripts\python.exe'
function Invoke-PaperLens25Step([string[]]$Arguments) {
    & $python -B -X utf8 -u -m @Arguments
    if ($LASTEXITCODE) { throw "Evaluation stopped at $($Arguments -join ' '). Preserve the local prefix." }
}
$flags=@('PAPERLENS_FACT_MODEL','PYTHONUTF8','HF_HUB_OFFLINE','TRANSFORMERS_OFFLINE')
$before=@{}
foreach ($flag in $flags) { $before[$flag]=[Environment]::GetEnvironmentVariable($flag,'Process') }
try {
    $env:PAPERLENS_FACT_MODEL='Qwen3-1.7B'
    $env:PYTHONUTF8='1'
    $env:HF_HUB_OFFLINE='1'
    $env:TRANSFORMERS_OFFLINE='1'
    Invoke-PaperLens25Step @('eval25.seal','check')
    $out='artifacts/agent25'
    if (Test-Path -LiteralPath "$out/heldout.jsonl.gz") { throw 'Results already exist. Replay with -m eval25.report heldout instead.' }
    & $python -B -X utf8 -c 'from research.strong_runtime import capability; raise SystemExit(0 if capability()["available"] else 2)'
    if ($LASTEXITCODE) { throw 'Local weights or runtime unavailable. Run scripts\strong.ps1 -Install.' }
    foreach ($stage in @('retrieve','writer')) {
        if ($Resume -and (Test-Path -LiteralPath "$out/heldout-$stage.jsonl.gz")) {continue}
        $opts=@('eval25.trial','heldout',$stage)
        if ($Resume) {$opts+='--resume'}
        Invoke-PaperLens25Step $opts
    }
    Invoke-PaperLens25Step @('eval25.trial','heldout','screen')
    Invoke-PaperLens25Step @('eval25.report','heldout')
    Invoke-PaperLens25Step @('eval25.audit','prepare')
} finally {
    foreach ($flag in $flags) { [Environment]::SetEnvironmentVariable($flag,$before[$flag],'Process') }
    Pop-Location
}

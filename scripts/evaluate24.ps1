[CmdletBinding()]
param([switch]$Resume)
$ErrorActionPreference = 'Stop'
Push-Location "$PSScriptRoot\.."
$py = '.\.venv-agent\Scripts\python.exe'
function Invoke-PaperLensTrial([string[]]$Arguments) {
    & $py -X utf8 -u -m @Arguments
    if ($LASTEXITCODE) { throw "Trial halted in $($Arguments[0]). Preserve intermediate files before resuming." }
}
$flags=@('PAPERLENS_FACT_MODEL','PYTHONUTF8','HF_HUB_OFFLINE','TRANSFORMERS_OFFLINE')
$before=@{}
foreach ($flag in $flags) { $before[$flag]=[Environment]::GetEnvironmentVariable($flag,'Process') }
try {
    $env:PAPERLENS_FACT_MODEL='Qwen3-1.7B'
    $env:PYTHONUTF8='1'
    $env:HF_HUB_OFFLINE='1'
    $env:TRANSFORMERS_OFFLINE='1'
    Invoke-PaperLensTrial @('eval24.seal','check')
    & $py -X utf8 -c 'from research.strong_runtime import capability; raise SystemExit(0 if capability()["available"] else 2)'
    if ($LASTEXITCODE) { throw "Missing model. Use scripts\strong.ps1 -Install first." }
    $out='artifacts/agent24'
    if (Test-Path -LiteralPath "$out/heldout.jsonl.gz") { throw 'Results already exist. Use eval24.report on the saved log.' }
    foreach ($track in @('matrix','oss','small')) {
        $path="$out/heldout-$track.jsonl.gz"
        if ($Resume -and (Test-Path -LiteralPath $path)) { continue }
        $opts=@('eval24.trial','heldout',$track)
        if ($Resume) { $opts+='--resume' }
        Invoke-PaperLensTrial $opts
    }
    Invoke-PaperLensTrial @('eval24.screen','heldout','heldout.jsonl.gz','matrix','small','oss')
    Invoke-PaperLensTrial @('eval24.report','--primary','focus')
    Invoke-PaperLensTrial @('eval24.audit','prepare')
} finally {
    foreach ($flag in $flags) { [Environment]::SetEnvironmentVariable($flag,$before[$flag],'Process') }
    Pop-Location
}

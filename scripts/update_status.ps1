[CmdletBinding()]
param(
    [Parameter(Mandatory)][ValidatePattern('^[0-9]{2}$')][string]$Phase,
    [Parameter(Mandatory)][ValidateSet('running','blocked','partial','done')][string]$State,
    [Parameter(Mandatory)][string]$LastSuccess,
    [Parameter(Mandatory)][string]$NextAction,
    [string[]]$Evidence = @(),
    [string[]]$Blockers = @()
)
$ErrorActionPreference = 'Stop'
$repo = Split-Path -Parent $PSScriptRoot
$path = Join-Path $repo 'STATUS.json'
$stamp = [DateTimeOffset]::UtcNow.ToString('o')
$phases = [ordered]@{}
if (Test-Path -LiteralPath $path) {
    $jsonOptions = @{ AsHashtable = $true }
    if ((Get-Command ConvertFrom-Json).Parameters.ContainsKey('DateKind')) { $jsonOptions.DateKind = 'String' }
    $old = Get-Content -LiteralPath $path -Raw | ConvertFrom-Json @jsonOptions
    if ($old.phases) {
        foreach ($key in $old.phases.Keys) { $phases[$key] = $old.phases[$key] }
    }
}
$phases[$Phase] = @{state=$State; updated_at_iso=$stamp; evidence_paths=$Evidence; blockers=$Blockers}
[ordered]@{
    schema_version=1; phase=$Phase; state=$State; updated_at_iso=$stamp
    last_success=$LastSuccess; evidence_paths=$Evidence; next_action=$NextAction; blockers=$Blockers
    phases=$phases
} | ConvertTo-Json -Depth 8 | Set-Content -Encoding utf8 -LiteralPath "$path.tmp"
[IO.File]::Move("$path.tmp", $path, $true)
Add-Content -LiteralPath (Join-Path $repo 'PROGRESS.md') -Encoding utf8 "- $stamp Phase $Phase $State。$LastSuccess $NextAction"

param([ValidateRange(1024,65535)][int]$Port=8770,[switch]$StopDatabase)
$ErrorActionPreference='Stop'
$health=Invoke-RestMethod -TimeoutSec 5 -Uri "http://127.0.0.1:$Port/api/health"
if (!$health.research) { throw 'This port does not serve PaperLens Agent.' }
$path=Join-Path $PSScriptRoot ".local\stop-research-$Port"
New-Item -Type File -Path $path -Force | Out-Null
for ($i=0; $i -lt 300 -and (Test-Path $path); $i++) { Start-Sleep -Milliseconds 500 }
if (Test-Path $path) { throw 'Worker still running. Database left online.' }
if ($StopDatabase -and $health.managed_db) {
    & "$PSScriptRoot\scripts\agent-db.ps1" -Stop
} elseif ($StopDatabase) {
    Write-Warning 'Database is not managed by this server. It was left online.'
}

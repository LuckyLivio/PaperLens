[CmdletBinding()]
param()
$ErrorActionPreference = 'Stop'
$run = Join-Path $PSScriptRoot '.local'
$pidFile = Join-Path $run 'server.json'
if (-not (Test-Path -LiteralPath $pidFile)) { Write-Output 'PaperLens 未运行。'; exit 0 }
$record = Get-Content -Raw -LiteralPath $pidFile | ConvertFrom-Json
if ($record.stop_name -notmatch '^stop-[0-9a-f]{32}$') { throw 'PaperLens 运行记录无效。' }
$process = Get-Process -Id $record.pid -ErrorAction SilentlyContinue
if ($process -and $process.StartTime.ToUniversalTime().Ticks.ToString() -eq $record.start_ticks) {
    $entry = Get-CimInstance Win32_Process -Filter "ProcessId = $($process.Id)"
    if (-not $entry.CommandLine -or $entry.CommandLine -notmatch '-m paperlens\.server --port' -or
        $entry.CommandLine -notlike "*$($record.stop_name)*") {
        throw '运行记录与当前进程不匹配。'
    }
    New-Item -ItemType File -Path (Join-Path $run $record.stop_name) -Force | Out-Null
    if (-not $process.WaitForExit(20000)) { throw '服务仍在结束当前任务。请查看服务日志。' }
}
Remove-Item -LiteralPath $pidFile
Write-Output 'PaperLens 已停止。'
exit 0

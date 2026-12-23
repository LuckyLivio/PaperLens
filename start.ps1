[CmdletBinding()]
param(
    [ValidateRange(1024,65535)][int]$Port = 8765,
    [ValidateSet('standard','basic','native')][string]$Tier = 'standard',
    [string]$Library = '',
    [switch]$BackendOnly,
    [ValidateSet('gpu','auto','cpu')][string]$ParserDevice = $(if ($env:PAPERLENS_PARSER_DEVICE) { $env:PAPERLENS_PARSER_DEVICE } else { 'gpu' })
)
$ErrorActionPreference = 'Stop'
$repo = $PSScriptRoot
$run = Join-Path $repo '.local'
$log = Join-Path $run 'logs'
New-Item -ItemType Directory -Force -Path $run,$log | Out-Null
$pidFile = Join-Path $run 'server.json'
if (Test-Path -LiteralPath $pidFile) {
    $record = Get-Content -Raw -LiteralPath $pidFile | ConvertFrom-Json
    $proc = Get-Process -Id $record.pid -ErrorAction SilentlyContinue
    if ($proc -and $proc.StartTime.ToUniversalTime().Ticks.ToString() -eq $record.start_ticks) {
        throw "PaperLens 已在 http://127.0.0.1:$($record.port) 运行。"
    }
}
$python = (Resolve-Path -LiteralPath (Join-Path $repo '.venv-rank\Scripts\python.exe')).Path
if (-not $BackendOnly -and -not (Test-Path -LiteralPath (Join-Path $repo 'frontend\dist\index.html'))) {
    throw '前端尚未构建。请先执行 README 中的 npm ci 与 npm run build。'
}
if (Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue) {
    throw "端口 $Port 已被占用。"
}
$stopName = 'stop-' + [Guid]::NewGuid().ToString('N')
$stopFile = Join-Path $run $stopName
$stdout = Join-Path $log ($stopName + '.out.log')
$stderr = Join-Path $log ($stopName + '.err.log')
$cache = if ($env:PAPERLENS_CACHE) { $env:PAPERLENS_CACHE } elseif (Test-Path "$repo\.local\cache\models") { "$repo\.local\cache" } else { 'E:\PaperLensCache' }
$temp = Join-Path $cache 'temp'
New-Item -ItemType Directory -Force -Path $temp | Out-Null
$settings = @{
    PAPERLENS_TIER = $Tier
    PAPERLENS_PARSER_DEVICE = $ParserDevice
    PAPERLENS_CACHE = $cache
    PAPERLENS_PARSER_HOME = Join-Path $cache 'parser'
    PAPERLENS_SOCKET_GUARD = '1'
    PYTHONPATH = Join-Path $repo 'scripts\offline_guard'
    HF_HOME = Join-Path $cache 'hf'
    HF_HUB_OFFLINE = '1'
    HF_DATASETS_OFFLINE = '1'
    TRANSFORMERS_OFFLINE = '1'
    HF_HUB_DISABLE_TELEMETRY = '1'
    DO_NOT_TRACK = '1'
    PYTHONUTF8 = '1'
    TEMP = $temp
    TMP = $temp
}
if ($Library) { $settings.PAPERLENS_LIBRARY = $Library }
$previous = @{}
foreach ($key in $settings.Keys) {
    $previous[$key] = [Environment]::GetEnvironmentVariable($key, 'Process')
    [Environment]::SetEnvironmentVariable($key, $settings[$key], 'Process')
}
try {
    $argsLine = "-m paperlens.server --port $Port --stop-file " + '"' + $stopFile + '"'
    $process = Start-Process -FilePath $python -ArgumentList $argsLine -WorkingDirectory $repo -WindowStyle Hidden -PassThru -RedirectStandardOutput $stdout -RedirectStandardError $stderr
    @{
        pid = $process.Id
        start_ticks = $process.StartTime.ToUniversalTime().Ticks.ToString()
        port = $Port
        stop_name = $stopName
        stderr = $stderr
        stdout = $stdout
    } | ConvertTo-Json | Set-Content -LiteralPath "$pidFile.tmp" -Encoding utf8
    [IO.File]::Move("$pidFile.tmp", $pidFile, $true)
} finally {
    foreach ($key in $settings.Keys) { [Environment]::SetEnvironmentVariable($key, $previous[$key], 'Process') }
}
$address = "http://127.0.0.1:$Port"
for ($attempt = 0; $attempt -lt 40; $attempt++) {
    if ($process.HasExited) { break }
    try {
        $response = Invoke-RestMethod -TimeoutSec 2 -Uri "$address/api/health"
        if ($response.status -eq 'ok') {
            Write-Output "PaperLens $address"
            Write-Output "PID $($process.Id) | $stderr"
            exit 0
        }
    } catch {
        Start-Sleep -Milliseconds 400
    }
}
if (-not $process.HasExited) { New-Item -ItemType File -Path $stopFile -Force | Out-Null }
throw "服务未能通过健康检查。日志 $stderr"

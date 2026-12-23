[CmdletBinding()]
param([ValidateRange(1024,65535)][int]$Port=8770,
      [ValidateSet('standard','basic','native')][string]$Tier='standard',
      [switch]$NoBuild)
$ErrorActionPreference='Stop'
Push-Location $PSScriptRoot
try {
    $py='.venv-agent\Scripts\python.exe'
    if (!(Test-Path $py)) { throw 'Missing .venv-agent. Run .\scripts\setup-agent.ps1 first.' }
    if (Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue) { throw "Port $Port is in use." }
    if (!$env:PAPERLENS_DSN) {
        & (Get-Process -Id $PID).Path -NoProfile -File .\scripts\agent-db.ps1
        if ($LASTEXITCODE) { throw 'Local database unavailable. See .local/postgres.log.' }
    }
    foreach ($ui in 'frontend','studio') {
        $built = Get-Item -LiteralPath "$ui\dist\index.html" -ErrorAction SilentlyContinue
        $stale = $false
        if ($built -and !$NoBuild) {
            $sources = @(Get-ChildItem -LiteralPath "$ui\src" -Recurse -File)
            $sources += @(Get-ChildItem -LiteralPath $ui -File | Where-Object {
                $_.Name -match '^(index\.html|package(-lock)?\.json|vite\.config\..+|tsconfig.*\.json)$'
            })
            $stale = [bool]($sources | Where-Object { $_.LastWriteTimeUtc -gt $built.LastWriteTimeUtc } |
                Select-Object -First 1)
        }
        if (!$built -or $stale) {
            if ($NoBuild) { throw "$ui requires npm ci and npm run build." }
            Push-Location $ui
            try {
                if (!(Test-Path node_modules)) {
                    npm.cmd ci --registry https://registry.npmjs.org --no-audit --no-fund
                    if ($LASTEXITCODE) { throw "$ui install failed" }
                }
                npm.cmd run build
                if ($LASTEXITCODE) { throw "$ui build failed" }
            } finally { Pop-Location }
        }
    }
    if ($Tier -ne 'native' -and !(Test-Path ".local\cache\parser\models-$Tier.json")) {
        Write-Warning 'MinerU models missing. Use -Tier native for embedded PDF text, or follow docs/PARSER.md.'
    }
    Write-Output "PaperLens Agent http://127.0.0.1:$Port/research/    Reader http://127.0.0.1:$Port/"
    & $py -m research.server --port $Port --tier $Tier
    if ($LASTEXITCODE) { throw 'PaperLens Agent stopped with errors.' }
} finally { Pop-Location }

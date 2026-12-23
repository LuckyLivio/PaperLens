# Bootstrap a private loopback cluster from an existing local PostgreSQL installation.
param([string]$Postgres='C:\Program Files\PostgreSQL\18', [switch]$Stop)
$ErrorActionPreference='Stop'
$base = (Resolve-Path "$PSScriptRoot\..").Path
$work = Join-Path $base '.local'
$pg = Join-Path $work 'pg18'
$db = Join-Path $work 'pgdata'
$src = Join-Path $work 'pgvector'
$pw = Join-Path $work 'pg.pass'
$bin = Join-Path $pg 'bin'
$port = 55439
if ($Stop) {
    & "$bin\pg_ctl.exe" stop -D $db -m fast
    return
}
if (!(Test-Path "$pg\lib\vector.dll")) {
    if (!(Test-Path "$Postgres\bin\initdb.exe")) { throw 'Supply -Postgres or configure PAPERLENS_DSN.' }
    New-Item -Type Directory -Force $pg | Out-Null
    foreach($dir in 'bin','include','share','lib') {
        Copy-Item -LiteralPath "$Postgres\$dir" -Destination $pg -Recurse -Force
    }
    if (!(Test-Path $src)) {
        git clone --depth 1 --branch v0.8.7 https://github.com/pgvector/pgvector.git $src
    }
    if ((git -C $src rev-parse HEAD) -ne 'f37c13f68b57d2c3472b2214fbcff699d6d34876' -or (git -C $src status --porcelain --untracked-files=no)) { throw 'Unexpected pgvector source' }
    & 'C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\Common7\Tools\Launch-VsDevShell.ps1' -Arch amd64 -HostArch amd64 -SkipAutomaticLocation
    $env:PGROOT = $pg
    Push-Location $src
    try {
        nmake /F Makefile.win install
        if ($LASTEXITCODE) { throw 'pgvector build failed' }
    } finally { Pop-Location }
}
if (!(Test-Path "$db\PG_VERSION")) {
    if (!(Test-Path $pw)) {
        [Convert]::ToHexString([Security.Cryptography.RandomNumberGenerator]::GetBytes(32)) | Set-Content $pw -Encoding ascii
    }
    & "$bin\initdb.exe" -D $db -U paperlens --locale=C -E UTF8 -A scram-sha-256 "--pwfile=$pw"
    if ($LASTEXITCODE) { throw 'initdb failed' }
}
& "$bin\pg_ctl.exe" status -D $db
if ($LASTEXITCODE) {
    & "$bin\pg_ctl.exe" start -w -D $db -o "-h 127.0.0.1 -p $port" -l "$work\postgres.log"
    if ($LASTEXITCODE) { throw 'Private PostgreSQL failed. See .local/postgres.log.' }
}

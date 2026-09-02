param (
    [string]$PgVersion = "18",
    [string]$SourceDir = "$PSScriptRoot\..\pgvector_temp",
    [string]$PgInstallPath = "C:\Program Files\PostgreSQL\$PgVersion"
)

$SourceLib = Join-Path $SourceDir "lib\vector.dll"
$SourceExt = Join-Path $SourceDir "share\extension\*"
$SourceInc = Join-Path $SourceDir "include\server\extension\vector"

$DestLib = Join-Path $PgInstallPath "lib\"
$DestExt = Join-Path $PgInstallPath "share\extension\"
$DestInc = Join-Path $PgInstallPath "include\server\extension\"

if (-not (Test-Path $SourceLib)) {
    Write-Error "Could not find vector.dll at $SourceLib. Please download precompiled pgvector binaries first."
    exit 1
}

Write-Host "Copying vector.dll to $DestLib..."
Copy-Item -Path $SourceLib -Destination $DestLib -Force

Write-Host "Copying extension files to $DestExt..."
Copy-Item -Path $SourceExt -Destination $DestExt -Force

if (Test-Path $SourceInc) {
    Write-Host "Copying include files to $DestInc..."
    Copy-Item -Path $SourceInc -Destination $DestInc -Recurse -Force -ErrorAction SilentlyContinue
}

$ServiceName = "postgresql-x64-$PgVersion"
Write-Host "Restarting $ServiceName service..."
Restart-Service $ServiceName -Force

Write-Host "pgvector installation completed successfully!"

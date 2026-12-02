# Starts Postgres (inside WSL Ubuntu) and the PropertyAI server.
# Usage (PowerShell, from the project folder):   .\start.ps1
# WSL shuts down when no WSL process is running, so a hidden WSL process keeps Postgres alive.

$ErrorActionPreference = "Stop"
$root = $PSScriptRoot

Write-Host "Starting Postgres in WSL..."
Start-Process -WindowStyle Hidden -FilePath "wsl.exe" -ArgumentList '-u', 'root', '--', 'bash', '-c', '"service postgresql start && exec sleep infinity"'

$python = Join-Path $root "backend\.venv\Scripts\python.exe"
for ($i = 0; $i -lt 30; $i++) {
    & $python -c "import psycopg; psycopg.connect('postgresql://propertyai:propertyai@127.0.0.1:5432/propertyai', connect_timeout=2).close()" 2>$null
    if ($LASTEXITCODE -eq 0) { break }
    Start-Sleep -Seconds 1
}
if ($LASTEXITCODE -ne 0) { throw "Postgres did not start. Try: wsl -u root -- service postgresql status" }
Write-Host "Postgres is up."

Set-Location (Join-Path $root "backend")
Write-Host "Server: http://127.0.0.1:8000   (Ctrl+C to stop)"
& $python -m uvicorn app.main:app --host 127.0.0.1 --port 8000

# Edge Vision — Automated Windows Setup Script
$ErrorActionPreference = "Stop"

Write-Host "=== Edge Vision Setup ===" -ForegroundColor Cyan

if (-not (Test-Path ".venv-app")) {
    Write-Host "Creating isolated Python runtime environment (.venv-app)..."
    python -m venv .venv-app
}

Write-Host "Installing backend dependencies..."
.\.venv-app\Scripts\python.exe -m pip install -r requirements\app.txt

Write-Host "Downloading baseline YOLOX-Nano model..."
.\.venv-app\Scripts\python.exe scripts\download_models.py

Write-Host "Installing frontend dependencies & building production bundle..."
Push-Location frontend
npm.cmd install
npm.cmd run build
Pop-Location

Write-Host "Setup complete! Run .\start.bat to launch Edge Vision." -ForegroundColor Green

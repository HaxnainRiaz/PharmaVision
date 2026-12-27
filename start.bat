@echo off
setlocal
title Edge Vision Server

cd /d "%~dp0"

if not exist ".venv-app\Scripts\python.exe" (
    echo [ERROR] Virtual environment .venv-app not found. Run setup.ps1 first.
    pause
    exit /b 1
)

if not exist "frontend\dist\index.html" (
    echo [INFO] Frontend bundle not found. Building frontend...
    pushd frontend
    call npm.cmd run build
    popd
)

echo [Edge Vision] Starting server at http://localhost:8000 ...
start "" http://localhost:8000
".venv-app\Scripts\python.exe" -m uvicorn backend.app.main:app --host 0.0.0.0 --port 8000

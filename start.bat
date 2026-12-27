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

echo [Edge Vision] Ensuring local HTTPS certificate for mobile QR pairing...
".venv-app\Scripts\python.exe" -c "from backend.app.cameras.pairing import detect_lan_ip; from backend.app.cameras.tls import ensure_local_tls_cert; ip=detect_lan_ip(); c,k=ensure_local_tls_cert(ip); print('TLS ready for', ip)"

echo [Edge Vision] Starting HTTPS Mobile Pairing server on port 8443...
start "Edge Vision HTTPS Pairing" /min ".venv-app\Scripts\python.exe" -m uvicorn backend.app.main:app --host 0.0.0.0 --port 8443 --ssl-certfile data\certs\edge_vision_local.crt --ssl-keyfile data\certs\edge_vision_local.key

echo [Edge Vision] Starting HTTP Dashboard server at http://localhost:8000 ...
start "" http://localhost:8000
".venv-app\Scripts\python.exe" -m uvicorn backend.app.main:app --host 0.0.0.0 --port 8000

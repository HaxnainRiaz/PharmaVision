@echo off
echo [Edge Vision] Stopping any running Edge Vision uvicorn server processes...
powershell -NoProfile -Command "Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -like '*backend.app.main:app*' } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force; Write-Host ('Stopped PID ' + $_.ProcessId) }"
echo [Edge Vision] Done.

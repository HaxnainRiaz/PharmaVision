# Edge Vision — Development Progress Log

## Environment Audit (Completed)
- **Workspace**: `c:\Users\FARXAN\OneDrive\Desktop\EdgeVisionProject` (fresh repository initialized with `git init`).
- **Observed Host**: Windows 11 (10.0.26300 AMD64), 12 logical CPUs, 46.56 GB free on `C:`.
- **Target Deployment Hardware**: Windows 10 64-bit, Intel Core i5-7300U, 8 GB RAM, Intel HD Graphics 620 (captured in `configs/profiles/low_end.yaml`).
- **Installed Tools Reused**:
  - Python `3.12.10` (`C:\Users\FARXAN\AppData\Local\Programs\Python\Python312\python.exe`) — used for `.venv-app`
  - Node.js `v26.13.1`, `npm.cmd` `11.20.0` (PowerShell script execution policy blocks `npm.ps1`)
  - Git `2.56.1.windows.1`
  - FFmpeg `9.1-full_build` & FFprobe (WinGet)
  - Visual C++ 2015–2022 Redistributable x64 `v14.51.36231.00`
- **Not Installed (per policy)**: Docker, Kubernetes, CUDA, cloud SDKs.

## Milestone Status
- [x] Phase 1: Environment & repository audit
- [~] Phase 2: Isolated `.venv-app` creation & dependency installation
- [x] Phase 3: Modular repository structure, config profiles, initial docs
- [ ] Phase 4: Baseline YOLOX-Nano download, SHA-256 verification, real inference benchmark
- [ ] Phase 5: Core DB (SQLite WAL), auth, settings, hardware monitor
- [ ] Phase 6: Vision pipeline (OpenVINO/ONNX, ByteTrack, zones, calibration, temporal events)
- [ ] Phase 7: FastAPI REST API + WebSocket hub + camera/upload/QR/POS managers
- [ ] Phase 8: React + TypeScript + Vite + Apache ECharts dashboard
- [ ] Phase 9: Dataset preparation & synthetic pharmacy generator scripts
- [ ] Phase 10: Tests (pytest + vitest), `setup.ps1`, `start.bat`, `stop.bat`, performance report

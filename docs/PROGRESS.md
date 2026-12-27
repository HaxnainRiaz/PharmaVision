# Edge Vision — Development Progress Log

## Environment Audit (Completed)
- **Workspace**: `c:\Users\FARXAN\OneDrive\Desktop\EdgeVisionProject` (Git initialized).
- **Observed Host**: Windows 11 (`10.0.26300` AMD64), 12 logical CPUs, 46.56 GB free on `C:`.
- **Target Deployment Hardware**: Windows 10 64-bit, Intel Core i5-7300U, 8 GB RAM, Intel HD Graphics 620 (`configs/profiles/low_end.yaml`).
- **Reused Tools**:
  - Python `3.12.10` (`.venv-app` isolated runtime)
  - Node.js `v26.13.1`, `npm.cmd` `11.20.0`
  - Git `2.56.1.windows.1`
  - FFmpeg `9.1-full_build` & FFprobe
  - Visual C++ 2015–2022 Redistributable x64 `v14.51.36231.00`
- **Not Installed**: Docker, Kubernetes, CUDA, cloud SDKs.

## Milestone Status
- [x] Phase 1: Environment & repository audit
- [x] Phase 2: Isolated `.venv-app` creation, `requirements/app.lock.txt`, frontend `node_modules`
- [x] Phase 3: Modular repository structure, 4 config profiles, core docs
- [x] Phase 4: Official `yolox_nano.onnx` downloaded (3.49 MB, SHA-256 verified), OpenVINO & ONNX Runtime benchmarked
- [x] Phase 5: Core DB (SQLite WAL), auth helpers, audit log, hardware monitor
- [x] Phase 6: Shared inference engine, ByteTrack tracker, motion gate, zone/line crossing, homography calibration, temporal event engine
- [x] Phase 7: FastAPI REST API, WebSocket telemetry hub, multi-camera manager, uploaded-video jobs, QR mobile pairing, POS import/simulator/correlation
- [x] Phase 8: React + TypeScript + Vite + Apache ECharts dashboard
- [x] Phase 9: Synthetic pharmacy dataset generator, frame extractor, COCO validator/splitter, fine-tuning template
- [x] Phase 10: Pytest (7/7), Vitest (3/3), `setup.ps1`, `start.bat`, `stop.bat`

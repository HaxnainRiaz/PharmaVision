# Edge Vision — Execution Roadmap

1. **Audit environment and existing repository** — Inspect OS, CPU, RAM, storage, Python, Node, Git, FFmpeg, VC++ runtime, existing files.
2. **Install and verify missing dependencies** — Create `.venv-app`, install backend runtime & frontend npm packages, maintain lockfiles.
3. **Establish repository structure and architecture** — Modular monolith folders, config profiles, documentation, git initialization.
4. **Download baseline models and benchmark inference** — Download official YOLOX-Nano ONNX weights, record SHA-256, license, source; run real CPU inference benchmark.
5. **Implement webcam and uploaded-video processing** — Unified pipeline for live webcam & uploaded video jobs with progress, cancel, timestamps, and downloadable reports.
6. **Implement tracking, counting, zones, and calibration** — ByteTrack, directional boundary crossings, zone occupancy, dwell time, homography calibration (meters/cm on calibrated plane only).
7. **Implement event engine and database** — SQLite WAL, SQLAlchemy models, temporal event engine with deduplication, cooldowns, pre/post evidence clips, human review statuses.
8. **Implement frontend dashboard** — Full React + TypeScript + Vite + ECharts dashboard wired to real backend APIs and WebSockets.
9. **Implement RTSP and multi-camera management** — RTSP/DVR/NVR support, main/substream config, health monitoring, auto-reconnect backoff.
10. **Implement mobile camera pairing** — QR session pairing with LAN IP detection, expiry, camera permission handling, and HTTPS/upload fallback guidance.
11. **Implement dataset preparation and custom model training** — Reproducible scripts for COCO/Open Images subset prep, synthetic pharmacy data with auto bounding boxes, CCTV augmentations, YOLOX-Nano fine-tuning guide.
12. **Implement product, cash, and POS intelligence** — Mock POS simulator, CSV/Excel import, CCTV-only vs CCTV+POS correlation, honest labeling of estimates vs facts.
13. **Optimize model performance and resource consumption** — Shared model instance, adaptive FPS, motion gating, bounded queues, profile switching, real measured benchmarks.
14. **Perform integration, regression, offline, and sustained-operation tests** — Pytest backend suite, Vitest frontend checks, `setup.ps1`, `start.bat`, `stop.bat`, git checkpoints.

# Edge Vision — Retail Intelligence & Loss Prevention System

**Edge Vision** is a local-first, offline-capable retail intelligence and loss prevention platform built for pharmacies and retail stores. It converts live multi-camera CCTV streams (RTSP/ONVIF, USB webcams, QR-paired mobile cameras) and uploaded videos into structured business analytics, activity logs, operational insights, and reviewable loss prevention alerts.

> **Important principles**
> - No facial recognition or permanent biometric customer identification.
> - No automatic accusations of theft — unmatched cash or product movement generates *reviewable* alerts.
> - Clearly distinguishes verified facts (POS records, detected zone crossings) from inferred estimates.
> - Pretrained COCO models do **not** natively detect custom pharmacy classes (e.g., blister packs, medicine boxes, currency). Those require custom fine-tuning using the included dataset/training pipeline.
> - Runs 100% locally and offline after initial setup.

## Quick Start (Windows)

```powershell
# 1. Run automated setup (creates venv, installs deps, downloads baseline YOLOX-Nano model)
.\setup.ps1

# 2. Launch backend + frontend dashboard
.\start.bat

# 3. Stop all Edge Vision processes
.\stop.bat
```

Then open **http://localhost:8000** (or **http://localhost:5173** during frontend dev mode).

## Architecture Overview

Modular monolith with hardware-aware processing workers:

- **Backend (`backend/app/`)**: FastAPI + WebSockets, SQLAlchemy + SQLite (WAL mode), Alembic migrations, OpenVINO (primary) + ONNX Runtime (fallback), ByteTrack multi-object tracking, zone/line crossing + homography calibration, temporal event engine, POS/CSV/Excel correlation, evidence clip recording, local auth & audit logs.
- **Frontend (`frontend/`)**: React + TypeScript + Vite, Apache ECharts, responsive dashboard covering Overview, Live Monitoring, Cameras, Zone Editor, Calibration, Events & Review, Analytics (Customer/Queue/Counter/Product/Cash), POS Integration, Video Upload, Reports, Model Management, System Health, and Settings.
- **Isolated Python Environments**:
  - `.venv-app/` — Application runtime (installed by default).
  - `.venv-train/` — Optional PyTorch fine-tuning (`requirements/train.txt`).
  - `.venv-opt/` — Optional NNCF INT8 quantization (`requirements/opt.txt`).

## Configuration Profiles

Located in `configs/profiles/`:
- `low_end.yaml` — Default profile tuned for Intel Core i5-7300U, 8 GB RAM, Intel HD Graphics 620.
- `balanced.yaml` — Quad-core+ CPUs, 8–16 GB RAM.
- `high_performance.yaml` — Modern multi-core workstations.
- `edge_device.yaml` — ARM64 / Raspberry Pi / Linux mini-PC (ONNX Runtime).

## Documentation

- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)
- [docs/ROADMAP.md](docs/ROADMAP.md)
- [docs/PROGRESS.md](docs/PROGRESS.md)
- [docs/MODEL_STRATEGY.md](docs/MODEL_STRATEGY.md)
- [docs/DATASET_STRATEGY.md](docs/DATASET_STRATEGY.md)
- [docs/PERFORMANCE_REPORT.md](docs/PERFORMANCE_REPORT.md)
- [docs/TEST_REPORT.md](docs/TEST_REPORT.md)

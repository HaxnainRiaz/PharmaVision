# Edge Vision — Test Report

*Automated test execution results will be recorded here after backend (pytest) and frontend (vitest) suites run.*

## Planned Test Coverage
- **Backend (`backend/tests/`)**:
  - Config profiles & hardware monitor
  - SQLite WAL database creation & CRUD
  - YOLOX preprocessing/postprocessing & NMS
  - ByteTrack tracker stability & ID retention across brief occlusions
  - Zone polygon containment & directional line-crossing logic
  - Homography calibration round-trip error
  - Temporal event engine cooldown, deduplication & review workflow
  - POS CSV import & transaction correlation (verified vs unmatched vs unknown)
  - FastAPI REST endpoints & auth flow
  - Uploaded-video analysis job end-to-end on synthetic video
- **Frontend (`frontend/`)**:
  - Production TypeScript typecheck & Vite build
  - Core component/API helper unit tests (Vitest)

# Edge Vision — System Architecture

## Design Philosophy

Edge Vision uses a **modular monolith** with independent per-camera worker threads and a **shared AI inference engine**. This avoids the memory overhead of microservices or per-camera model copies — critical on an 8 GB RAM laptop (Intel Core i5-7300U, HD Graphics 620).

```mermaid
flowchart LR
    subgraph Sources["Video Sources"]
        RTSP["RTSP / DVR / NVR"]
        USB["USB Webcam"]
        MOB["Mobile (QR / WebRTC / Upload)"]
        VID["Uploaded Video Files"]
    end

    subgraph Core["Edge Vision Backend (FastAPI Modular Monolith)"]
        ING["Ingestion Workers\n(Bounded Queues + Motion Gate)"]
        SCHED["Hardware-Aware Scheduler\n(Adaptive FPS + CPU/RAM Throttle)"]
        INF["Shared Inference Engine\n(OpenVINO -> ONNX Runtime)"]
        TRK["ByteTrack Multi-Object Tracker\n(Per-Camera Stable IDs)"]
        ZONE["Zone, Line Crossing &\nHomography Calibration"]
        EVT["Temporal Event Engine\n(Cooldown, Dedup, Context Clips)"]
        POS["POS & Inventory Adapter\n(CSV/Excel/REST/Mock)"]
        ANA["Analytics Engine\n(Facts vs Estimates)"]
        DB[("SQLite (WAL Mode)\nSQLAlchemy + Alembic")]
    end

    subgraph UI["Frontend (React + TypeScript + ECharts)"]
        DASH["REST API + WebSockets\nLive Dashboard & Evidence Player"]
    end

    Sources --> ING --> SCHED --> INF --> TRK --> ZONE --> EVT
    POS --> EVT
    EVT --> DB
    EVT --> ANA --> DB
    DB --> DASH
    INF -.->|"MJPEG / WS Preview"| DASH
```

## Module Layout

| Path | Responsibility |
|---|---|
| `backend/app/core/` | Config loader, profile manager, hardware monitor (`psutil`), logging, security/auth |
| `backend/app/db/` | SQLAlchemy models, SQLite WAL engine, session management, Alembic migrations |
| `backend/app/vision/` | Shared inference backends (`InferenceBackend`, OpenVINO, ONNX Runtime), YOLOX-Nano pre/post-processing, motion gating, ByteTrack tracker, homography calibration |
| `backend/app/cameras/` | Camera health monitoring, FFmpeg/OpenCV RTSP + webcam capture, reconnect backoff, QR mobile pairing session manager, uploaded video job processor |
| `backend/app/events/` | Zone/boundary polygon geometry, directional line crossing, dwell time, temporal event engine, deduplication, cooldowns, pre/post evidence clip saver |
| `backend/app/pos/` | Generic POS interface, mock POS simulator, CSV/Excel importer, transaction-event correlation |
| `backend/app/analytics/` | Store visits, occupancy, dwell/queue/service times, counter utilization, conversion (labeled verified vs estimated), daily/weekly/monthly reports |
| `backend/app/api/` | FastAPI routers for all resources, WebSocket live event/metrics hub |
| `backend/app/models_mgmt/` | Model registry loader, SHA-256 verification, benchmark runner |
| `frontend/src/` | React + Vite + TypeScript + Apache ECharts SPA |

## Identifier Separation

To prevent conflation and duplicate counting:
- `camera_id` — Physical or virtual camera record.
- `track_id` — Ephemeral per-camera ByteTrack integer ID (scoped by `camera_id` + session).
- `visit_id` — Temporary anonymous store visit identifier (never biometric).
- `asset_id` — Stationary asset (e.g., cash drawer, counter, shelf zone).
- `event_id` — UUID of a logged temporal event.
- `transaction_id` — External or simulated POS transaction identifier.

## Multi-Camera Visit Association

Cross-camera linking is strictly non-biometric and conservative: it uses synchronized timestamps, configured camera topology edges, and spatial handoff windows. Ambiguous associations remain `unconfirmed`.

## Edge Portability

All inference calls go through `InferenceBackend` (`detect(frame) -> list[Detection]`). Adding future adapters (Intel Linux mini-PC, ARM64/Raspberry Pi, AMD, NVIDIA Jetson TensorRT) requires implementing only this single interface.

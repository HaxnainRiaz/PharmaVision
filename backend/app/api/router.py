"""REST API endpoints for Edge Vision."""

from __future__ import annotations

import csv
import io
import json
import shutil
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from backend.app.analytics.service import get_overview_analytics
from backend.app.cameras.manager import camera_manager
from backend.app.cameras.pairing import create_pairing_session
from backend.app.cameras.video_jobs import video_job_manager
from backend.app.core.config import (
    EVIDENCE_DIR,
    REPORTS_DIR,
    UPLOADS_DIR,
    list_profiles,
    load_settings,
    save_runtime_settings,
    settings,
)
from backend.app.core.hardware import get_system_snapshot
from backend.app.core.security import (
    create_access_token,
    hash_password,
    mask_rtsp_url,
    verify_password,
)
from backend.app.db.database import get_db
from backend.app.db.models import (
    AuditLog,
    Camera,
    CameraCalibration,
    Event,
    PairingSession,
    POSTransaction,
    User,
    VideoJob,
    Zone,
)
from backend.app.models_mgmt.registry import load_registry
from backend.app.pos.service import correlate_pos_with_events, import_pos_file, simulate_pos_transactions
from backend.app.vision.calibration import compute_homography, measure_distance_m
from backend.app.vision.inference import shared_engine

router = APIRouter(prefix="/api")


# ---------- Schemas ----------

class CameraCreate(BaseModel):
    name: str
    source_type: str = "webcam"
    stream_url: str = "0"
    substream_url: str | None = None
    location: str | None = None
    target_fps: float = 2.0
    enabled: bool = True


class CameraUpdate(BaseModel):
    name: str | None = None
    stream_url: str | None = None
    substream_url: str | None = None
    location: str | None = None
    target_fps: float | None = None
    enabled: bool | None = None


class ZoneCreate(BaseModel):
    camera_id: str
    name: str
    zone_type: str = "customer_area"
    geometry_type: str = "polygon"
    points: list[list[float]]
    direction_vector: list[float] | None = None
    color: str = "#38bdf8"
    dwell_threshold_sec: float = 30.0
    enabled: bool = True


class CalibrationCreate(BaseModel):
    camera_id: str
    image_points: list[list[float]]
    world_points: list[list[float]]


class DistanceMeasureRequest(BaseModel):
    p1: list[float]
    p2: list[float]


class EventReviewUpdate(BaseModel):
    review_status: str = Field(pattern="^(unreviewed|verified|dismissed|escalated)$")
    review_note: str | None = None
    reviewed_by: str = "operator"


class SettingsUpdate(BaseModel):
    active_profile_name: str | None = None
    pos_mode: str | None = Field(default=None, pattern="^(cctv_only|cctv_plus_pos)$")
    auth_required: bool | None = None


class PairingCreate(BaseModel):
    camera_name: str = "Mobile Camera"
    ttl_minutes: int = 15


class AuthCredentials(BaseModel):
    username: str
    password: str
    role: str = "operator"


# ---------- Helpers ----------

def _audit(db: Session, action: str, resource: str = "", details: dict[str, Any] | None = None, username: str = "operator") -> None:
    db.add(AuditLog(username=username, action=action, resource=resource, details_json=json.dumps(details) if details else None))
    db.commit()


def _serialize_camera(cam: Camera) -> dict[str, Any]:
    worker = camera_manager.get_worker(cam.id)
    telem = worker.get_telemetry() if worker else None
    return {
        "id": cam.id,
        "name": cam.name,
        "source_type": cam.source_type,
        "stream_url": mask_rtsp_url(cam.stream_url),
        "substream_url": mask_rtsp_url(cam.substream_url) if cam.substream_url else None,
        "location": cam.location,
        "enabled": cam.enabled,
        "status": telem["status"] if telem else cam.status,
        "target_fps": cam.target_fps,
        "last_frame_at": cam.last_frame_at.isoformat() if cam.last_frame_at else None,
        "last_error": (telem["last_error"] if telem else cam.last_error),
        "reconnect_count": cam.reconnect_count,
        "capture_fps": telem["capture_fps"] if telem else 0.0,
        "preview_fps": telem["preview_fps"] if telem else 0.0,
        "effective_fps": telem["effective_fps"] if telem else 0.0,
        "frame_age_ms": telem["frame_age_ms"] if telem else 0.0,
        "dropped_frames": telem["dropped_frames"] if telem else 0,
        "last_latency_ms": telem["last_latency_ms"] if telem else 0.0,
        "active_tracks": telem["active_tracks"] if telem else 0,
        "zone_counts": telem["zone_counts"] if telem else {},
        "created_at": cam.created_at.isoformat() if cam.created_at else None,
    }


def _serialize_zone(z: Zone) -> dict[str, Any]:
    return {
        "id": z.id,
        "camera_id": z.camera_id,
        "name": z.name,
        "zone_type": z.zone_type,
        "geometry_type": z.geometry_type,
        "points": json.loads(z.points_json) if z.points_json else [],
        "direction_vector": json.loads(z.direction_vector_json) if z.direction_vector_json else None,
        "color": z.color,
        "dwell_threshold_sec": z.dwell_threshold_sec,
        "enabled": z.enabled,
    }


def _serialize_event(e: Event) -> dict[str, Any]:
    return {
        "id": e.id,
        "timestamp": e.timestamp.isoformat() if e.timestamp else None,
        "camera_id": e.camera_id,
        "zone_id": e.zone_id,
        "zone_name": e.zone_name,
        "track_id": e.track_id,
        "visit_id": e.visit_id,
        "event_type": e.event_type,
        "severity": e.severity,
        "confidence": e.confidence,
        "uncertainty": e.uncertainty,
        "fact_level": e.fact_level,
        "summary": e.summary,
        "details": json.loads(e.details_json) if e.details_json else None,
        "evidence_image_url": f"/api/evidence/{e.evidence_image_path}" if e.evidence_image_path else None,
        "evidence_clip_url": f"/api/evidence/{e.evidence_clip_path}" if e.evidence_clip_path else None,
        "transaction_id": e.transaction_id,
        "review_status": e.review_status,
        "review_note": e.review_note,
        "reviewed_by": e.reviewed_by,
        "reviewed_at": e.reviewed_at.isoformat() if e.reviewed_at else None,
        "source_job_id": e.source_job_id,
    }


# ---------- Health & System ----------

@router.get("/health")
def health_check() -> dict[str, Any]:
    from backend.app.vision.pose import shared_pose_engine
    return {
        "status": "ok",
        "app": settings.app_name,
        "inference": shared_engine.status(),
        "pose": shared_pose_engine.status(),
        "system": get_system_snapshot(),
    }


@router.get("/system/status")
def system_status() -> dict[str, Any]:
    from backend.app.cameras.hw_decoder import detect_hw_decoders
    return {
        "hardware": get_system_snapshot(),
        "inference": shared_engine.status(),
        "hw_decoders": detect_hw_decoders(),
        "cameras": camera_manager.get_all_telemetry(),
        "settings": load_settings().model_dump(),
    }


@router.get("/profiles")
def get_profiles() -> dict[str, Any]:
    return {"active": load_settings().active_profile_name, "profiles": list_profiles()}


@router.get("/settings")
def get_settings_api() -> dict[str, Any]:
    return load_settings().model_dump()


@router.put("/settings")
def update_settings_api(payload: SettingsUpdate, db: Session = Depends(get_db)) -> dict[str, Any]:
    updated = save_runtime_settings(
        active_profile_name=payload.active_profile_name,
        pos_mode=payload.pos_mode,
        auth_required=payload.auth_required,
    )
    settings.active_profile_name = updated.active_profile_name
    settings.profile = updated.profile
    settings.pos_mode = updated.pos_mode
    settings.auth_required = updated.auth_required
    _audit(db, "settings_updated", "runtime.yaml", payload.model_dump(exclude_none=True))
    return updated.model_dump()


# ---------- Auth & Audit ----------

@router.post("/auth/register")
def register_user(payload: AuthCredentials, db: Session = Depends(get_db)) -> dict[str, Any]:
    if db.query(User).filter(User.username == payload.username).first():
        raise HTTPException(status_code=409, detail="Username already exists.")
    user = User(username=payload.username, password_hash=hash_password(payload.password), role=payload.role)
    db.add(user)
    db.commit()
    _audit(db, "user_registered", payload.username, username=payload.username)
    return {"id": user.id, "username": user.username, "role": user.role}


@router.post("/auth/login")
def login_user(payload: AuthCredentials, db: Session = Depends(get_db)) -> dict[str, Any]:
    user = db.query(User).filter(User.username == payload.username).first()
    if not user or not verify_password(payload.password, user.password_hash):
        raise HTTPException(status_code=401, detail="Invalid username or password.")
    token = create_access_token(user.username, user.role)
    _audit(db, "user_login", user.username, username=user.username)
    return {"access_token": token, "token_type": "bearer", "username": user.username, "role": user.role}


@router.get("/audit-logs")
def get_audit_logs(limit: int = Query(100, ge=1, le=500), db: Session = Depends(get_db)) -> list[dict[str, Any]]:
    rows = db.query(AuditLog).order_by(AuditLog.timestamp.desc()).limit(limit).all()
    return [
        {
            "id": r.id,
            "timestamp": r.timestamp.isoformat(),
            "username": r.username,
            "action": r.action,
            "resource": r.resource,
            "details": json.loads(r.details_json) if r.details_json else None,
        }
        for r in rows
    ]


# ---------- Cameras & Live Streams ----------

@router.get("/cameras")
def list_cameras(db: Session = Depends(get_db)) -> list[dict[str, Any]]:
    cams = db.query(Camera).order_by(Camera.created_at.desc()).all()
    return [_serialize_camera(c) for c in cams]


@router.post("/cameras")
def create_camera(payload: CameraCreate, db: Session = Depends(get_db)) -> dict[str, Any]:
    cam = Camera(
        name=payload.name,
        source_type=payload.source_type,
        stream_url=payload.stream_url,
        substream_url=payload.substream_url,
        location=payload.location,
        target_fps=payload.target_fps,
        enabled=payload.enabled,
        status="offline",
    )
    db.add(cam)
    db.commit()
    db.refresh(cam)
    if cam.enabled and cam.source_type in {"webcam", "rtsp", "onvif"}:
        camera_manager.start_camera(cam)
    _audit(db, "camera_created", cam.name, {"source_type": cam.source_type})
    return _serialize_camera(cam)


@router.put("/cameras/{camera_id}")
def update_camera(camera_id: str, payload: CameraUpdate, db: Session = Depends(get_db)) -> dict[str, Any]:
    cam = db.query(Camera).filter(Camera.id == camera_id).first()
    if not cam:
        raise HTTPException(status_code=404, detail="Camera not found.")
    for field_name, val in payload.model_dump(exclude_none=True).items():
        setattr(cam, field_name, val)
    db.commit()
    db.refresh(cam)
    if cam.enabled and cam.source_type in {"webcam", "rtsp", "onvif"}:
        camera_manager.start_camera(cam)
    else:
        camera_manager.stop_camera(cam.id)
    return _serialize_camera(cam)


@router.post("/cameras/{camera_id}/start")
def start_camera_endpoint(camera_id: str, db: Session = Depends(get_db)) -> dict[str, Any]:
    cam = db.query(Camera).filter(Camera.id == camera_id).first()
    if not cam:
        raise HTTPException(status_code=404, detail="Camera not found.")
    cam.enabled = True
    db.commit()
    camera_manager.start_camera(cam)
    return {"status": "starting", "camera_id": cam.id}


@router.post("/cameras/{camera_id}/stop")
def stop_camera_endpoint(camera_id: str, db: Session = Depends(get_db)) -> dict[str, Any]:
    cam = db.query(Camera).filter(Camera.id == camera_id).first()
    if not cam:
        raise HTTPException(status_code=404, detail="Camera not found.")
    cam.enabled = False
    cam.status = "offline"
    db.commit()
    camera_manager.stop_camera(cam.id)
    return {"status": "stopped", "camera_id": cam.id}


@router.delete("/cameras/{camera_id}")
def delete_camera(camera_id: str, db: Session = Depends(get_db)) -> dict[str, Any]:
    cam = db.query(Camera).filter(Camera.id == camera_id).first()
    if not cam:
        raise HTTPException(status_code=404, detail="Camera not found.")
    camera_manager.stop_camera(cam.id)
    db.delete(cam)
    db.commit()
    _audit(db, "camera_deleted", camera_id)
    return {"deleted": True}


@router.get("/cameras/{camera_id}/stream")
def stream_camera_mjpeg(camera_id: str) -> StreamingResponse:
    def generator():
        boundary = b"--frame\r\n"
        while True:
            worker = camera_manager.get_worker(camera_id)
            jpg = worker.get_latest_jpeg() if worker else None
            if jpg:
                yield boundary + b"Content-Type: image/jpeg\r\nContent-Length: " + str(len(jpg)).encode() + b"\r\n\r\n" + jpg + b"\r\n"
            time.sleep(0.15)

    return StreamingResponse(generator(), media_type="multipart/x-mixed-replace; boundary=frame")


@router.get("/cameras/{camera_id}/snapshot")
def camera_snapshot(camera_id: str):
    worker = camera_manager.get_worker(camera_id)
    jpg = worker.get_latest_jpeg() if worker else None
    if not jpg:
        raise HTTPException(status_code=404, detail="No live frame available yet for this camera.")
    return StreamingResponse(io.BytesIO(jpg), media_type="image/jpeg")


# ---------- Zones & Calibration ----------

@router.get("/zones")
def list_zones(camera_id: str | None = None, db: Session = Depends(get_db)) -> list[dict[str, Any]]:
    q = db.query(Zone)
    if camera_id:
        q = q.filter(Zone.camera_id == camera_id)
    return [_serialize_zone(z) for z in q.order_by(Zone.created_at.desc()).all()]


@router.post("/zones")
def create_zone(payload: ZoneCreate, db: Session = Depends(get_db)) -> dict[str, Any]:
    if not db.query(Camera).filter(Camera.id == payload.camera_id).first():
        raise HTTPException(status_code=404, detail="Camera not found.")
    z = Zone(
        camera_id=payload.camera_id,
        name=payload.name,
        zone_type=payload.zone_type,
        geometry_type=payload.geometry_type,
        points_json=json.dumps(payload.points),
        direction_vector_json=json.dumps(payload.direction_vector) if payload.direction_vector else None,
        color=payload.color,
        dwell_threshold_sec=payload.dwell_threshold_sec,
        enabled=payload.enabled,
    )
    db.add(z)
    db.commit()
    db.refresh(z)
    _audit(db, "zone_created", z.name, {"camera_id": z.camera_id, "zone_type": z.zone_type})
    return _serialize_zone(z)


@router.delete("/zones/{zone_id}")
def delete_zone(zone_id: str, db: Session = Depends(get_db)) -> dict[str, Any]:
    z = db.query(Zone).filter(Zone.id == zone_id).first()
    if not z:
        raise HTTPException(status_code=404, detail="Zone not found.")
    db.delete(z)
    db.commit()
    return {"deleted": True}


@router.get("/calibrations/{camera_id}")
def get_calibration(camera_id: str, db: Session = Depends(get_db)) -> dict[str, Any]:
    cal = db.query(CameraCalibration).filter(CameraCalibration.camera_id == camera_id).first()
    if not cal:
        return {"calibrated": False, "camera_id": camera_id}
    return {
        "calibrated": True,
        "camera_id": camera_id,
        "image_points": json.loads(cal.image_points_json),
        "world_points": json.loads(cal.world_points_json),
        "homography": json.loads(cal.homography_json),
        "reprojection_error_m": cal.reprojection_error_m,
        "unit": cal.unit,
        "updated_at": cal.updated_at.isoformat() if cal.updated_at else None,
    }


@router.post("/calibrations")
def save_calibration(payload: CalibrationCreate, db: Session = Depends(get_db)) -> dict[str, Any]:
    if not db.query(Camera).filter(Camera.id == payload.camera_id).first():
        raise HTTPException(status_code=404, detail="Camera not found.")
    try:
        res = compute_homography(payload.image_points, payload.world_points)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    cal = db.query(CameraCalibration).filter(CameraCalibration.camera_id == payload.camera_id).first()
    if cal:
        cal.image_points_json = json.dumps(payload.image_points)
        cal.world_points_json = json.dumps(payload.world_points)
        cal.homography_json = json.dumps(res["homography"])
        cal.reprojection_error_m = res["reprojection_error_m"]
    else:
        cal = CameraCalibration(
            camera_id=payload.camera_id,
            image_points_json=json.dumps(payload.image_points),
            world_points_json=json.dumps(payload.world_points),
            homography_json=json.dumps(res["homography"]),
            reprojection_error_m=res["reprojection_error_m"],
            unit="m",
        )
        db.add(cal)
    db.commit()
    return {"calibrated": True, "camera_id": payload.camera_id, **res}


@router.post("/calibrations/{camera_id}/measure")
def measure_on_calibration(camera_id: str, payload: DistanceMeasureRequest, db: Session = Depends(get_db)) -> dict[str, Any]:
    cal = db.query(CameraCalibration).filter(CameraCalibration.camera_id == camera_id).first()
    homography = json.loads(cal.homography_json) if cal else None
    return measure_distance_m(homography, (payload.p1[0], payload.p1[1]), (payload.p2[0], payload.p2[1]))


# ---------- Events & Evidence ----------

@router.get("/events")
def list_events(
    limit: int = Query(100, ge=1, le=500),
    camera_id: str | None = None,
    zone_id: str | None = None,
    event_type: str | None = None,
    severity: str | None = None,
    review_status: str | None = None,
    source_job_id: str | None = None,
    db: Session = Depends(get_db),
) -> list[dict[str, Any]]:
    q = db.query(Event)
    if camera_id:
        q = q.filter(Event.camera_id == camera_id)
    if zone_id:
        q = q.filter(Event.zone_id == zone_id)
    if event_type:
        q = q.filter(Event.event_type == event_type)
    if severity:
        q = q.filter(Event.severity == severity)
    if review_status:
        q = q.filter(Event.review_status == review_status)
    if source_job_id:
        q = q.filter(Event.source_job_id == source_job_id)
    rows = q.order_by(Event.timestamp.desc()).limit(limit).all()
    return [_serialize_event(e) for e in rows]


@router.patch("/events/{event_id}/review")
def review_event(event_id: str, payload: EventReviewUpdate, db: Session = Depends(get_db)) -> dict[str, Any]:
    evt = db.query(Event).filter(Event.id == event_id).first()
    if not evt:
        raise HTTPException(status_code=404, detail="Event not found.")
    evt.review_status = payload.review_status
    evt.review_note = payload.review_note
    evt.reviewed_by = payload.reviewed_by
    evt.reviewed_at = datetime.now(timezone.utc)
    db.commit()
    db.refresh(evt)
    _audit(db, "event_reviewed", event_id, {"status": payload.review_status}, username=payload.reviewed_by)
    return _serialize_event(evt)


@router.get("/evidence/{filename}")
def get_evidence_file(filename: str):
    safe_name = Path(filename).name
    path = EVIDENCE_DIR / safe_name
    if not path.exists():
        raise HTTPException(status_code=404, detail="Evidence file not found.")
    media_type = "video/mp4" if path.suffix.lower() == ".mp4" else "image/jpeg"
    return FileResponse(str(path), media_type=media_type)


# ---------- Analytics & Reports ----------

@router.get("/analytics/overview")
def analytics_overview(
    days: int = Query(7, ge=1, le=365),
    camera_id: str | None = None,
    zone_id: str | None = None,
    event_type: str | None = None,
    review_status: str | None = None,
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    return get_overview_analytics(
        db,
        days=days,
        camera_id=camera_id,
        zone_id=zone_id,
        event_type=event_type,
        review_status=review_status,
    )


@router.get("/reports/events.csv")
def export_events_csv(db: Session = Depends(get_db)) -> StreamingResponse:
    events = db.query(Event).order_by(Event.timestamp.desc()).limit(5000).all()
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["id", "timestamp", "event_type", "severity", "fact_level", "confidence", "camera_id", "zone_name", "track_id", "transaction_id", "review_status", "summary"])
    for e in events:
        writer.writerow([
            e.id, e.timestamp.isoformat() if e.timestamp else "", e.event_type, e.severity,
            e.fact_level, e.confidence, e.camera_id or "", e.zone_name or "", e.track_id or "",
            e.transaction_id or "", e.review_status, e.summary,
        ])
    buf.seek(0)
    return StreamingResponse(
        iter([buf.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": 'attachment; filename="edge_vision_events.csv"'},
    )


# ---------- POS Integration ----------

@router.get("/pos/transactions")
def list_pos_transactions(limit: int = Query(100, ge=1, le=500), db: Session = Depends(get_db)) -> list[dict[str, Any]]:
    rows = db.query(POSTransaction).order_by(POSTransaction.timestamp.desc()).limit(limit).all()
    return [
        {
            "id": t.id,
            "transaction_id": t.transaction_id,
            "timestamp": t.timestamp.isoformat() if t.timestamp else None,
            "counter_name": t.counter_name,
            "cashier_id": t.cashier_id,
            "amount": t.amount,
            "currency": t.currency,
            "payment_method": t.payment_method,
            "item_count": t.item_count,
            "is_refund": t.is_refund,
            "cash_drawer_opened": t.cash_drawer_opened,
            "source": t.source,
            "match_status": t.match_status,
            "matched_event_id": t.matched_event_id,
        }
        for t in rows
    ]


@router.post("/pos/import")
async def upload_pos_file(file: UploadFile = File(...), db: Session = Depends(get_db)) -> dict[str, Any]:
    content = await file.read()
    try:
        res = import_pos_file(db, file.filename or "import.csv", content)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    _audit(db, "pos_imported", file.filename or "import", res)
    return res


@router.post("/pos/simulate")
def simulate_pos(count: int = Query(10, ge=1, le=50), db: Session = Depends(get_db)) -> dict[str, Any]:
    res = simulate_pos_transactions(db, count=count)
    _audit(db, "pos_simulated", "mock_sim", res)
    return res


@router.post("/pos/correlate")
def correlate_pos(window_seconds: int = Query(120, ge=10, le=900), db: Session = Depends(get_db)) -> dict[str, int]:
    return correlate_pos_with_events(db, window_seconds=window_seconds)


# ---------- Uploaded Video Jobs ----------

@router.get("/videos/jobs")
def list_video_jobs(db: Session = Depends(get_db)) -> list[dict[str, Any]]:
    rows = db.query(VideoJob).order_by(VideoJob.created_at.desc()).all()
    return [
        {
            "id": j.id,
            "filename": j.filename,
            "camera_id": j.camera_id,
            "status": j.status,
            "progress_percent": j.progress_percent,
            "total_frames": j.total_frames,
            "processed_frames": j.processed_frames,
            "detections_count": j.detections_count,
            "events_count": j.events_count,
            "duration_seconds": j.duration_seconds,
            "fps": j.fps,
            "inference_engine": j.inference_engine,
            "avg_latency_ms": j.avg_latency_ms,
            "error_message": j.error_message,
            "report_url": f"/api/videos/jobs/{j.id}/report" if j.report_path else None,
            "created_at": j.created_at.isoformat() if j.created_at else None,
            "completed_at": j.completed_at.isoformat() if j.completed_at else None,
        }
        for j in rows
    ]


@router.post("/videos/upload")
async def upload_video(
    file: UploadFile = File(...),
    camera_id: str | None = Form(default=None),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    safe_name = f"{uuid.uuid4().hex[:8]}_{Path(file.filename or 'video.mp4').name}"
    dest = UPLOADS_DIR / safe_name
    with dest.open("wb") as out:
        shutil.copyfileobj(file.file, out)

    job = VideoJob(
        filename=file.filename or safe_name,
        file_path=str(dest),
        camera_id=camera_id or None,
        status="queued",
    )
    db.add(job)
    db.commit()
    db.refresh(job)
    video_job_manager.start_job(job.id)
    _audit(db, "video_uploaded", job.filename, {"job_id": job.id})
    return {"id": job.id, "filename": job.filename, "status": job.status}


@router.post("/videos/jobs/{job_id}/cancel")
def cancel_video_job(job_id: str) -> dict[str, Any]:
    ok = video_job_manager.cancel_job(job_id)
    return {"cancelled_signal_sent": ok}


@router.get("/videos/jobs/{job_id}/report")
def download_video_report(job_id: str, db: Session = Depends(get_db)):
    job = db.query(VideoJob).filter(VideoJob.id == job_id).first()
    if not job or not job.report_path:
        raise HTTPException(status_code=404, detail="Report not available yet.")
    path = REPORTS_DIR / Path(job.report_path).name
    if not path.exists():
        raise HTTPException(status_code=404, detail="Report file missing.")
    return FileResponse(str(path), media_type="application/json", filename=path.name)


@router.get("/videos/jobs/{job_id}/media")
def stream_video_job_media(job_id: str, db: Session = Depends(get_db)):
    """Serve the original uploaded video with HTTP Range seeking support."""
    job = db.query(VideoJob).filter(VideoJob.id == job_id).first()
    if not job or not Path(job.file_path).exists():
        raise HTTPException(status_code=404, detail="Original video file not found.")
    ext = Path(job.file_path).suffix.lower()
    media_type = "video/mp4" if ext == ".mp4" else ("video/webm" if ext == ".webm" else "application/octet-stream")
    return FileResponse(job.file_path, media_type=media_type)


@router.get("/videos/jobs/{job_id}/tracks")
def get_video_job_tracks(job_id: str):
    """Return stored timestamped detections & event markers for synchronized video playback."""
    path = REPORTS_DIR / f"tracks_{job_id}.json"
    if not path.exists():
        raise HTTPException(status_code=404, detail="Synchronized overlay timeline not available for this job.")
    return json.loads(path.read_text(encoding="utf-8"))


@router.post("/videos/jobs/{job_id}/generate-tracks")
def generate_video_job_tracks(job_id: str) -> dict[str, Any]:
    """Generate real synchronized overlay tracks_<job_id>.json for an existing uploaded video."""
    try:
        return video_job_manager.generate_tracks_sync(job_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@router.get("/meta/overlay-palette")
def get_overlay_palette() -> dict[str, str]:
    from backend.app.vision.coco_classes import OVERLAY_PALETTE_HEX
    return OVERLAY_PALETTE_HEX


@router.get("/pairing/cert.crt")
def download_local_tls_cert():
    from backend.app.cameras.tls import CERT_FILE, ensure_local_tls_cert
    from backend.app.cameras.pairing import detect_lan_ip
    if not CERT_FILE.exists():
        ensure_local_tls_cert(detect_lan_ip())
    return FileResponse(str(CERT_FILE), media_type="application/x-x509-ca-cert", filename="edge_vision_local.crt")


@router.get("/reports/summary.html", response_class=HTMLResponse)
def export_printable_summary_report(days: int = Query(7, ge=1, le=365), db: Session = Depends(get_db)) -> str:
    """Generate a printable / Save-as-PDF Owner Intelligence Report from real SQLite data."""
    ana = get_overview_analytics(db, days=days)
    k = ana["kpis"]
    recent_events = db.query(Event).order_by(Event.timestamp.desc()).limit(30).all()
    rows_html = "".join(
        f"<tr><td>{e.timestamp.strftime('%Y-%m-%d %H:%M:%S') if e.timestamp else ''}</td>"
        f"<td>{e.event_type}</td><td>{e.severity}</td><td>{e.fact_level}</td>"
        f"<td>{e.review_status}</td><td>{e.summary}</td></tr>"
        for e in recent_events
    ) or "<tr><td colspan='6'>No recorded events in this period.</td></tr>"
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>Edge Vision — Business Report ({days}d)</title>
<style>
body {{ font-family: system-ui, sans-serif; color:#0f172a; margin:32px; line-height:1.45; }}
h1 {{ margin:0 0 4px; }} .meta {{ color:#475569; font-size:13px; margin-bottom:18px; }}
.grid {{ display:grid; grid-template-columns:repeat(4,1fr); gap:12px; margin:18px 0; }}
.kpi {{ border:1px solid #cbd5e1; border-radius:8px; padding:12px; }}
.kpi .l {{ font-size:11px; color:#64748b; text-transform:uppercase; }}
.kpi .v {{ font-size:22px; font-weight:700; margin-top:4px; }}
.note {{ background:#f1f5f9; border-left:4px solid #0284c7; padding:10px 14px; margin:16px 0; font-size:13px; }}
table {{ width:100%; border-collapse:collapse; font-size:12px; margin-top:14px; }}
th, td {{ border:1px solid #cbd5e1; padding:6px 8px; text-align:left; }}
th {{ background:#f8fafc; }}
@media print {{ .no-print {{ display:none; }} }}
</style></head><body>
<button class="no-print" onclick="window.print()" style="float:right;padding:8px 14px;background:#0284c7;color:#fff;border:0;border-radius:6px;cursor:pointer;">Print / Save as PDF</button>
<h1>Edge Vision — Store Operations Report</h1>
<div class="meta">Window: Last {days} day(s) · Generated: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')} · Mode: {ana['pos_mode']}</div>
<div class="note"><strong>Data Quality &amp; Limitations:</strong> {ana['data_quality_note']} Unmatched events are flagged for human review and never represent automatic accusations.</div>
<div class="grid">
  <div class="kpi"><div class="l">Total Visits</div><div class="v">{k['total_visits']}</div></div>
  <div class="kpi"><div class="l">Entries / Exits</div><div class="v">{k['entries']} / {k['exits']}</div></div>
  <div class="kpi"><div class="l">Total Events</div><div class="v">{k['total_events']}</div></div>
  <div class="kpi"><div class="l">Unreviewed Alerts</div><div class="v">{k['unreviewed_alerts']}</div></div>
  <div class="kpi"><div class="l">Verified Purchases</div><div class="v">{k['verified_purchasing_visits']}</div></div>
  <div class="kpi"><div class="l">Unknown Outcomes</div><div class="v">{k['unknown_purchase_visits']}</div></div>
  <div class="kpi"><div class="l">POS Transactions</div><div class="v">{k['pos_transactions_total']}</div></div>
  <div class="kpi"><div class="l">Verified Revenue</div><div class="v">{('PKR ' + f"{k['pos_revenue_verified']:,.0f}") if k['pos_revenue_verified'] is not None else 'No POS'}</div></div>
</div>
<h2>Recent Activity &amp; Events (Latest 30)</h2>
<table><thead><tr><th>Timestamp</th><th>Type</th><th>Severity</th><th>Fact Level</th><th>Review</th><th>Summary</th></tr></thead><tbody>{rows_html}</tbody></table>
</body></html>"""


# ---------- QR Mobile Pairing ----------

@router.post("/pairing/create")
def create_pairing(payload: PairingCreate, db: Session = Depends(get_db)) -> dict[str, Any]:
    return create_pairing_session(db, camera_name=payload.camera_name, ttl_minutes=payload.ttl_minutes)


@router.get("/pairing/sessions")
def list_pairing_sessions(db: Session = Depends(get_db)) -> list[dict[str, Any]]:
    rows = db.query(PairingSession).order_by(PairingSession.created_at.desc()).limit(20).all()
    now = datetime.now(timezone.utc)
    out = []
    for s in rows:
        exp = s.expires_at if s.expires_at.tzinfo else s.expires_at.replace(tzinfo=timezone.utc)
        st = "expired" if (s.status == "pending" and exp < now) else s.status
        out.append({
            "id": s.id,
            "token": s.token,
            "camera_name": s.camera_name,
            "status": st,
            "lan_ip": s.lan_ip,
            "pairing_url": s.pairing_url,
            "expires_at": s.expires_at.isoformat(),
            "paired_camera_id": s.paired_camera_id,
        })
    return out


@router.post("/pairing/{token}/frame")
async def push_mobile_frame(token: str, file: UploadFile = File(...), db: Session = Depends(get_db)) -> dict[str, Any]:
    sess = db.query(PairingSession).filter(PairingSession.token == token).first()
    if not sess:
        raise HTTPException(status_code=404, detail="Invalid pairing token.")
    exp = sess.expires_at if sess.expires_at.tzinfo else sess.expires_at.replace(tzinfo=timezone.utc)
    if exp < datetime.now(timezone.utc):
        sess.status = "expired"
        db.commit()
        raise HTTPException(status_code=410, detail="Pairing session expired.")

    if not sess.paired_camera_id:
        cam = Camera(name=sess.camera_name, source_type="mobile", stream_url=f"mobile://{token}", status="online", enabled=True)
        db.add(cam)
        db.commit()
        db.refresh(cam)
        sess.paired_camera_id = cam.id
        sess.status = "paired"
        db.commit()

    data = await file.read()
    arr = np.frombuffer(data, dtype=np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if frame is None:
        raise HTTPException(status_code=400, detail="Invalid image frame.")

    worker = camera_manager.get_worker(sess.paired_camera_id)
    if not worker:
        cam = db.query(Camera).filter(Camera.id == sess.paired_camera_id).first()
        if cam:
            from backend.app.cameras.manager import CameraWorker
            worker = CameraWorker(cam.id, cam.name, "mobile", cam.stream_url)
            camera_manager._workers[cam.id] = worker
    sess.last_heartbeat_at = datetime.now(timezone.utc)
    db.commit()
    result = worker.push_external_frame(frame) if worker else {"detections": [], "tracks": []}
    return {"ok": True, "camera_id": sess.paired_camera_id, **result}


# ---------- Models ----------

@router.get("/models")
def get_models() -> dict[str, Any]:
    return {"registry": load_registry(), "engine_status": shared_engine.status()}

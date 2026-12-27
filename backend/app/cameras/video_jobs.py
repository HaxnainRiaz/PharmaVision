"""Asynchronous uploaded-video analysis jobs sharing the live inference & event pipeline."""

from __future__ import annotations

import json
import logging
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import cv2

from backend.app.core.config import REPORTS_DIR, settings
from backend.app.db.database import SessionLocal
from backend.app.db.models import Event, VideoJob, Zone
from backend.app.events.engine import event_engine
from backend.app.events.zones import ZoneSpec, ZoneStateTracker
from backend.app.vision.inference import shared_engine
from backend.app.vision.tracker import ByteTracker

logger = logging.getLogger(__name__)


class VideoJobManager:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._cancel_flags: dict[str, threading.Event] = {}

    def start_job(self, job_id: str) -> None:
        cancel = threading.Event()
        with self._lock:
            self._cancel_flags[job_id] = cancel
        t = threading.Thread(target=self._process, args=(job_id, cancel), name=f"job-{job_id[:8]}", daemon=True)
        t.start()

    def cancel_job(self, job_id: str) -> bool:
        with self._lock:
            flag = self._cancel_flags.get(job_id)
        if flag:
            flag.set()
            return True
        return False

    def _process(self, job_id: str, cancel: threading.Event) -> None:
        db = SessionLocal()
        try:
            job = db.query(VideoJob).filter(VideoJob.id == job_id).first()
            if not job:
                return
            job.status = "running"
            job.started_at = datetime.now(timezone.utc)
            db.commit()

            cap = cv2.VideoCapture(job.file_path)
            if not cap.isOpened():
                job.status = "failed"
                job.error_message = "Could not open video file with OpenCV/FFmpeg."
                db.commit()
                return

            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
            duration_s = (total_frames / fps) if fps > 0 else 0.0
            job.total_frames = total_frames
            job.fps = round(fps, 2)
            job.duration_seconds = round(duration_s, 2)
            db.commit()

            # Sample frames at profile base_detection_fps (at least every 1s)
            sample_fps = max(0.5, min(settings.profile.scheduler.base_detection_fps, 5.0))
            step = max(1, int(round(fps / sample_fps))) if fps > 0 else 1

            zones: list[ZoneSpec] = []
            if job.camera_id:
                z_rows = db.query(Zone).filter(Zone.camera_id == job.camera_id, Zone.enabled.is_(True)).all()
                zones = [ZoneSpec.from_orm(z) for z in z_rows]

            tracker = ByteTracker()
            zone_tracker = ZoneStateTracker(camera_id=job.camera_id or f"job-{job.id}")
            latencies: list[float] = []
            detections_total = 0
            events_total = 0
            frame_idx = 0
            start_ts = job.started_at or datetime.now(timezone.utc)

            while not cancel.is_set():
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                if frame_idx % step == 0:
                    dets, latency_ms = shared_engine.detect(frame)
                    latencies.append(latency_ms)
                    detections_total += len(dets)
                    tracks = tracker.update(dets)
                    video_sec = frame_idx / max(fps, 1.0)
                    evt_ts = start_ts + timedelta(seconds=video_sec)

                    if zones:
                        z_events = zone_tracker.evaluate(zones, tracks, frame.shape[1], frame.shape[0], evt_ts.timestamp())
                        for ze in z_events:
                            trk = ze.get("track")
                            rec = event_engine.record_event(
                                db,
                                event_type=ze["event_type"],
                                summary=f"[Video {video_sec:.1f}s] {ze['summary']}",
                                camera_id=job.camera_id,
                                zone_id=ze["zone"].id,
                                zone_name=ze["zone"].name,
                                track_id=trk.track_id if trk else ze.get("track_id"),
                                severity=ze["severity"],
                                confidence=trk.confidence if trk else 0.8,
                                fact_level=ze["fact_level"],
                                frame=frame,
                                bbox=tuple(trk.bbox) if trk else None,
                                source_job_id=job.id,
                                timestamp=evt_ts,
                                skip_cooldown=True,
                            )
                            if rec:
                                events_total += 1
                    elif tracks and frame_idx % (step * 5) == 0:
                        # Emit concise activity summary events even when no zones are drawn yet
                        classes = ", ".join(sorted({t.class_name for t in tracks}))
                        rec = event_engine.record_event(
                            db,
                            event_type="video_object_activity",
                            summary=f"[Video {video_sec:.1f}s] Detected {len(tracks)} object(s): {classes}",
                            camera_id=job.camera_id,
                            track_id=tracks[0].track_id,
                            severity="info",
                            confidence=max(t.confidence for t in tracks),
                            fact_level="detected",
                            details={"video_seconds": round(video_sec, 2), "tracks": [t.to_dict() for t in tracks]},
                            frame=frame,
                            bbox=tuple(tracks[0].bbox),
                            source_job_id=job.id,
                            timestamp=evt_ts,
                            skip_cooldown=True,
                        )
                        if rec:
                            events_total += 1

                    job.processed_frames = frame_idx + 1
                    job.detections_count = detections_total
                    job.events_count = events_total
                    if total_frames > 0:
                        job.progress_percent = round(min(99.0, ((frame_idx + 1) / total_frames) * 100.0), 1)
                    db.commit()
                frame_idx += 1

            cap.release()

            if cancel.is_set():
                job.status = "cancelled"
                job.completed_at = datetime.now(timezone.utc)
                db.commit()
                return

            avg_lat = round(sum(latencies) / len(latencies), 2) if latencies else None
            eng_status = shared_engine.status()
            job.status = "completed"
            job.progress_percent = 100.0
            job.processed_frames = frame_idx
            job.detections_count = detections_total
            job.events_count = events_total
            job.avg_latency_ms = avg_lat
            job.inference_engine = eng_status.get("engine")
            job.completed_at = datetime.now(timezone.utc)

            # Save downloadable JSON report
            REPORTS_DIR.mkdir(parents=True, exist_ok=True)
            report_path = REPORTS_DIR / f"video_report_{job.id}.json"
            job_events = db.query(Event).filter(Event.source_job_id == job.id).order_by(Event.timestamp.asc()).all()
            report: dict[str, Any] = {
                "job_id": job.id,
                "filename": job.filename,
                "duration_seconds": job.duration_seconds,
                "fps": job.fps,
                "total_frames": job.total_frames,
                "detections_count": job.detections_count,
                "events_count": job.events_count,
                "inference_engine": job.inference_engine,
                "avg_latency_ms": job.avg_latency_ms,
                "events": [
                    {
                        "id": e.id,
                        "timestamp": e.timestamp.isoformat() if e.timestamp else None,
                        "event_type": e.event_type,
                        "severity": e.severity,
                        "confidence": e.confidence,
                        "summary": e.summary,
                    }
                    for e in job_events
                ],
            }
            report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
            job.report_path = report_path.name
            db.commit()
        except Exception as exc:
            logger.exception("Video job %s failed", job_id)
            job = db.query(VideoJob).filter(VideoJob.id == job_id).first()
            if job:
                job.status = "failed"
                job.error_message = str(exc)
                db.commit()
        finally:
            with self._lock:
                self._cancel_flags.pop(job_id, None)
            db.close()


video_job_manager = VideoJobManager()

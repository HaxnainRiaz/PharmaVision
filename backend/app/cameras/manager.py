"""Unified multi-camera ingestion and processing worker manager."""

from __future__ import annotations

import logging
import queue
import threading
import time
from datetime import datetime, timezone
from typing import Any

import cv2
import numpy as np

from backend.app.core.config import settings
from backend.app.core.hardware import compute_adaptive_fps
from backend.app.db.database import SessionLocal
from backend.app.db.models import Camera, Zone
from backend.app.events.engine import event_engine
from backend.app.events.zones import ZoneSpec, ZoneStateTracker
from backend.app.vision.inference import shared_engine
from backend.app.vision.motion import MotionGate
from backend.app.vision.tracker import ByteTracker

logger = logging.getLogger(__name__)


def draw_overlays(frame: np.ndarray, tracks: list[Any], zones: list[ZoneSpec]) -> np.ndarray:
    """Draw zones, lines, and tracked bounding boxes onto a copy of the frame."""
    vis = frame.copy()
    h, w = vis.shape[:2]

    # Zones & lines
    for z in zones:
        if not z.enabled or not z.points:
            continue
        pts = np.array([[int(p[0] * w), int(p[1] * h)] for p in z.points], dtype=np.int32)
        color = (248, 189, 56)  # BGR cyan-ish default
        if z.zone_type == "restricted_area":
            color = (80, 80, 240)
        elif z.zone_type == "cash_counter":
            color = (80, 220, 120)
        elif z.zone_type == "queue":
            color = (240, 160, 60)

        if z.geometry_type == "line" and len(pts) >= 2:
            cv2.line(vis, tuple(pts[0]), tuple(pts[1]), color, 2)
            cv2.putText(vis, z.name, tuple(pts[0]), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        elif len(pts) >= 3:
            cv2.polylines(vis, [pts], isClosed=True, color=color, thickness=2)
            cv2.putText(vis, z.name, tuple(pts[0]), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

    # Tracked boxes
    for trk in tracks:
        x1, y1, x2, y2 = [int(v) for v in trk.bbox]
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 210, 140), 2)
        label = f"#{trk.track_id} {trk.class_name} {trk.confidence:.2f}"
        cv2.putText(vis, label, (x1, max(16, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 210, 140), 2)

    return vis


class CameraWorker:
    """Runs capture + motion-gated inference + tracking + zones for one camera."""

    def __init__(self, camera_id: str, name: str, source_type: str, stream_url: str, substream_url: str | None = None, target_fps: float = 2.0) -> None:
        self.camera_id = camera_id
        self.name = name
        self.source_type = source_type
        self.stream_url = stream_url
        self.substream_url = substream_url or stream_url
        self.target_fps = target_fps

        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._frame_lock = threading.Lock()
        self._latest_jpeg: bytes | None = None
        self._latest_tracks: list[dict[str, Any]] = []
        self._zone_counts: dict[str, int] = {}
        self._last_latency_ms: float = 0.0
        self._effective_fps: float = 0.0
        self._dropped_frames: int = 0
        self._status: str = "connecting"
        self._last_error: str | None = None
        self._frame_queue: queue.Queue[np.ndarray] = queue.Queue(maxsize=max(2, settings.profile.scheduler.queue_max_size))

        self.tracker = ByteTracker()
        self.motion_gate = MotionGate(threshold=settings.profile.scheduler.motion_threshold)
        self.zone_tracker = ZoneStateTracker(camera_id=camera_id)

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run, name=f"cam-{self.camera_id[:8]}", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=3.0)
        self._status = "offline"

    def _open_capture(self) -> cv2.VideoCapture:
        src: Any = self.substream_url
        if self.source_type == "webcam" or str(src).isdigit():
            src = int(src)
            cap = cv2.VideoCapture(src, cv2.CAP_DSHOW)
            if not cap.isOpened():
                cap = cv2.VideoCapture(src)
        else:
            cap = cv2.VideoCapture(str(src), cv2.CAP_FFMPEG)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap

    def _update_db_status(self, status: str, error: str | None = None, inc_reconnect: bool = False) -> None:
        db = SessionLocal()
        try:
            cam = db.query(Camera).filter(Camera.id == self.camera_id).first()
            if cam:
                cam.status = status
                cam.last_error = error
                if status == "online":
                    cam.last_frame_at = datetime.now(timezone.utc)
                if inc_reconnect:
                    cam.reconnect_count = (cam.reconnect_count or 0) + 1
                db.commit()
        finally:
            db.close()

    def _load_zones(self) -> list[ZoneSpec]:
        db = SessionLocal()
        try:
            rows = db.query(Zone).filter(Zone.camera_id == self.camera_id, Zone.enabled.is_(True)).all()
            return [ZoneSpec.from_orm(r) for r in rows]
        finally:
            db.close()

    def _run(self) -> None:
        backoff = 1.0
        last_zones_load = 0.0
        zones: list[ZoneSpec] = []
        last_infer_ts = 0.0
        frames_processed = 0
        fps_window_start = time.monotonic()

        while not self._stop_event.is_set():
            self._status = "connecting"
            self._update_db_status("connecting")
            cap = self._open_capture()
            if not cap.isOpened():
                self._status = "error"
                self._last_error = f"Unable to open camera source: {self.substream_url}"
                self._update_db_status("error", self._last_error, inc_reconnect=True)
                cap.release()
                time.sleep(min(backoff, 15.0))
                backoff = min(backoff * 1.5, 15.0)
                continue

            backoff = 1.0
            self._status = "online"
            self._last_error = None
            self._update_db_status("online")

            try:
                while not self._stop_event.is_set():
                    ok, frame = cap.read()
                    if not ok or frame is None:
                        self._dropped_frames += 1
                        time.sleep(0.05)
                        if self._dropped_frames > 30:
                            raise ConnectionError("Stream stopped returning frames.")
                        continue

                    self._dropped_frames = 0
                    now = time.monotonic()
                    if now - last_zones_load > 5.0:
                        zones = self._load_zones()
                        last_zones_load = now

                    sched = settings.profile.scheduler
                    adaptive_fps = compute_adaptive_fps(self.target_fps, sched.min_detection_fps)
                    min_interval = 1.0 / max(adaptive_fps, 0.1)

                    if now - last_infer_ts >= min_interval:
                        # Resize to substream target for fast CPU inference
                        sub_w, sub_h = sched.frame_substream_width, sched.frame_substream_height
                        if frame.shape[1] > sub_w:
                            scale = sub_w / frame.shape[1]
                            proc_frame = cv2.resize(frame, (sub_w, int(frame.shape[0] * scale)))
                        else:
                            proc_frame = frame

                        has_motion = True
                        if sched.motion_triggered:
                            has_motion, _ = self.motion_gate.has_motion(proc_frame)

                        tracks = []
                        if has_motion:
                            dets, latency_ms = shared_engine.detect(proc_frame)
                            self._last_latency_ms = latency_ms
                            tracks = self.tracker.update(dets)
                            z_events = self.zone_tracker.evaluate(zones, tracks, proc_frame.shape[1], proc_frame.shape[0], time.time())
                            if z_events:
                                db = SessionLocal()
                                try:
                                    for ze in z_events:
                                        trk = ze.get("track")
                                        event_engine.record_event(
                                            db,
                                            event_type=ze["event_type"],
                                            summary=ze["summary"],
                                            camera_id=self.camera_id,
                                            zone_id=ze["zone"].id,
                                            zone_name=ze["zone"].name,
                                            track_id=trk.track_id if trk else ze.get("track_id"),
                                            severity=ze["severity"],
                                            confidence=trk.confidence if trk else 0.8,
                                            fact_level=ze["fact_level"],
                                            details={"dwell_seconds": ze.get("dwell_seconds")} if ze.get("dwell_seconds") else None,
                                            frame=proc_frame,
                                            bbox=tuple(trk.bbox) if trk else None,
                                        )
                                finally:
                                    db.close()

                        last_infer_ts = now
                        frames_processed += 1
                        if now - fps_window_start >= 2.0:
                            self._effective_fps = round(frames_processed / (now - fps_window_start), 2)
                            frames_processed = 0
                            fps_window_start = now

                        vis = draw_overlays(proc_frame, tracks, zones)
                        ok_jpg, buf = cv2.imencode(".jpg", vis, [int(cv2.IMWRITE_JPEG_QUALITY), 72])
                        if ok_jpg:
                            with self._frame_lock:
                                self._latest_jpeg = buf.tobytes()
                                self._latest_tracks = [t.to_dict() for t in tracks]
                                self._zone_counts = self.zone_tracker.current_counts()
                    else:
                        time.sleep(0.02)
            except Exception as exc:
                self._status = "error"
                self._last_error = str(exc)
                self._update_db_status("error", self._last_error, inc_reconnect=True)
                logger.warning("Camera %s error: %s", self.name, exc)
            finally:
                cap.release()
            time.sleep(min(backoff, 10.0))

    def push_external_frame(self, frame: np.ndarray) -> dict[str, Any]:
        """Accept a single frame pushed from a mobile paired camera."""
        self._status = "online"
        dets, latency_ms = shared_engine.detect(frame)
        self._last_latency_ms = latency_ms
        tracks = self.tracker.update(dets)
        zones = self._load_zones()
        vis = draw_overlays(frame, tracks, zones)
        ok_jpg, buf = cv2.imencode(".jpg", vis, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
        if ok_jpg:
            with self._frame_lock:
                self._latest_jpeg = buf.tobytes()
                self._latest_tracks = [t.to_dict() for t in tracks]
        return {"detections": [d.to_dict() for d in dets], "tracks": [t.to_dict() for t in tracks], "latency_ms": round(latency_ms, 2)}

    def get_latest_jpeg(self) -> bytes | None:
        with self._frame_lock:
            return self._latest_jpeg

    def get_telemetry(self) -> dict[str, Any]:
        with self._frame_lock:
            return {
                "camera_id": self.camera_id,
                "name": self.name,
                "status": self._status,
                "last_error": self._last_error,
                "effective_fps": self._effective_fps,
                "last_latency_ms": round(self._last_latency_ms, 2),
                "active_tracks": len(self._latest_tracks),
                "zone_counts": dict(self._zone_counts),
            }


class CameraManager:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._workers: dict[str, CameraWorker] = {}

    def start_camera(self, cam: Camera) -> None:
        with self._lock:
            if cam.id in self._workers:
                self._workers[cam.id].stop()
            worker = CameraWorker(
                camera_id=cam.id,
                name=cam.name,
                source_type=cam.source_type,
                stream_url=cam.stream_url,
                substream_url=cam.substream_url,
                target_fps=cam.target_fps,
            )
            self._workers[cam.id] = worker
            worker.start()

    def stop_camera(self, camera_id: str) -> None:
        with self._lock:
            worker = self._workers.pop(camera_id, None)
        if worker:
            worker.stop()

    def stop_all(self) -> None:
        with self._lock:
            workers = list(self._workers.values())
            self._workers.clear()
        for w in workers:
            w.stop()

    def get_worker(self, camera_id: str) -> CameraWorker | None:
        with self._lock:
            return self._workers.get(camera_id)

    def get_all_telemetry(self) -> list[dict[str, Any]]:
        with self._lock:
            return [w.get_telemetry() for w in self._workers.values()]


camera_manager = CameraManager()

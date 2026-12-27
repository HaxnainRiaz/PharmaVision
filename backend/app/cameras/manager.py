"""Decoupled multi-camera ingestion, smooth live preview, and background AI inference workers."""

from __future__ import annotations

import logging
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
from backend.app.events.clips import RollingFrameBuffer, save_live_event_clip_async
from backend.app.events.engine import event_engine
from backend.app.events.interactions import detect_person_item_interactions
from backend.app.events.state_machines import StoreEventStateMachine, TrackObs
from backend.app.events.zones import ZoneSpec, ZoneStateTracker
from backend.app.vision.coco_classes import class_color_bgr
from backend.app.vision.inference import shared_engine
from backend.app.vision.motion import MotionGate
from backend.app.vision.pose import match_poses_to_observations, shared_pose_engine
from backend.app.vision.tracker import ByteTracker

logger = logging.getLogger(__name__)


def draw_overlays(
    frame: np.ndarray,
    tracks: list[dict[str, Any]],
    zones: list[ZoneSpec],
    scale_x: float = 1.0,
    scale_y: float = 1.0,
) -> np.ndarray:
    """Draw zones, lines, and color-coded tracked bounding boxes onto a frame copy."""
    vis = frame.copy()
    h, w = vis.shape[:2]

    for z in zones:
        if not z.enabled or not z.points:
            continue
        pts = np.array([[int(p[0] * w), int(p[1] * h)] for p in z.points], dtype=np.int32)
        color = (248, 189, 56)
        if z.zone_type == "restricted_area":
            color = (68, 68, 239)
        elif z.zone_type == "cash_counter":
            color = (94, 197, 34)
        elif z.zone_type == "queue":
            color = (60, 160, 240)
        if z.geometry_type == "line" and len(pts) >= 2:
            cv2.line(vis, tuple(pts[0]), tuple(pts[1]), color, 2)
            cv2.putText(vis, z.name, tuple(pts[0]), cv2.FONT_HERSHEY_SIMPLEX, 0.52, color, 2)
        elif len(pts) >= 3:
            cv2.polylines(vis, [pts], isClosed=True, color=color, thickness=2)
            cv2.putText(vis, z.name, tuple(pts[0]), cv2.FONT_HERSHEY_SIMPLEX, 0.52, color, 2)

    for trk in tracks:
        bbox = trk["bbox"]
        x1 = int(bbox[0] * scale_x)
        y1 = int(bbox[1] * scale_y)
        x2 = int(bbox[2] * scale_x)
        y2 = int(bbox[3] * scale_y)
        cname = trk["class_name"]
        color = class_color_bgr(cname)
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
        label = f"#{trk['track_id']} {cname} {int(trk['confidence'] * 100)}%"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
        ly1 = max(0, y1 - th - 6)
        cv2.rectangle(vis, (x1, ly1), (x1 + tw + 6, y1), color, -1)
        txt_color = (15, 23, 42) if cname == "cell phone" else (255, 255, 255)
        cv2.putText(vis, label, (x1 + 3, max(th + 2, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.48, txt_color, 1, cv2.LINE_AA)

    return vis


class CameraWorker:
    """Runs smooth preview capture on one thread and adaptive AI inference on a separate thread."""

    def __init__(
        self,
        camera_id: str,
        name: str,
        source_type: str,
        stream_url: str,
        substream_url: str | None = None,
        target_fps: float = 2.0,
        resolution_w: int = 640,
        resolution_h: int = 360,
    ) -> None:
        self.camera_id = camera_id
        self.name = name
        self.source_type = source_type
        self.stream_url = stream_url
        self.substream_url = substream_url or stream_url
        self.target_fps = target_fps
        self.resolution_w = resolution_w
        self.resolution_h = resolution_h

        self._stop_event = threading.Event()
        self._capture_thread: threading.Thread | None = None
        self._infer_thread: threading.Thread | None = None

        self._raw_lock = threading.Lock()
        self._latest_raw_frame: np.ndarray | None = None
        self._latest_raw_ts: float = 0.0
        self._latest_raw_seq: int = 0

        self._state_lock = threading.Lock()
        self._latest_jpeg: bytes | None = None
        self._latest_tracks: list[dict[str, Any]] = []
        self._tracks_frame_shape: tuple[int, int] = (360, 640)
        self._latest_zones: list[ZoneSpec] = []
        self._zone_counts: dict[str, int] = {}

        self._capture_fps: float = 0.0
        self._preview_fps: float = 0.0
        self._effective_fps: float = 0.0
        self._last_latency_ms: float = 0.0
        self._frame_age_ms: float = 0.0
        self._dropped_frames: int = 0
        self._status: str = "connecting"
        self._last_error: str | None = None
        self._seen_track_ids: set[int] = set()

        self.tracker = ByteTracker()
        self.motion_gate = MotionGate(threshold=settings.profile.scheduler.motion_threshold)
        self.zone_tracker = ZoneStateTracker(camera_id=camera_id)
        self.state_machine = StoreEventStateMachine(camera_id=camera_id, has_pos_feed=(settings.pos_mode == "cctv_plus_pos"))
        self.ring_buffer = RollingFrameBuffer(max_seconds=12.0, approx_fps=6.0)
        self._last_ring_ts: float = 0.0

    def start(self) -> None:
        if self._capture_thread and self._capture_thread.is_alive():
            return
        self._stop_event.clear()
        self._capture_thread = threading.Thread(target=self._capture_loop, name=f"cap-{self.camera_id[:8]}", daemon=True)
        self._infer_thread = threading.Thread(target=self._infer_loop, name=f"inf-{self.camera_id[:8]}", daemon=True)
        self._capture_thread.start()
        self._infer_thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        for t in (self._capture_thread, self._infer_thread):
            if t and t.is_alive():
                t.join(timeout=2.5)
        self._status = "offline"

    def _open_capture(self) -> cv2.VideoCapture:
        src: Any = self.substream_url
        if self.source_type == "webcam" or str(src).isdigit():
            src = int(src)
            cap = cv2.VideoCapture(src, cv2.CAP_DSHOW)
            if not cap.isOpened():
                cap = cv2.VideoCapture(src)
            # Request clean native-like resolution without digital zoom/cropping
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, max(320, self.resolution_w or 640))
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, max(240, self.resolution_h or 480))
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

    def _capture_loop(self) -> None:
        """Fast capture & smooth preview JPEG loop (~15 FPS) decoupled from AI inference."""
        backoff = 1.0
        cap_count = 0
        prev_count = 0
        win_start = time.monotonic()
        last_prev_ts = 0.0
        preview_interval = 1.0 / 15.0  # Smooth 15 FPS preview independent of AI FPS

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
                        time.sleep(0.03)
                        if self._dropped_frames > 40:
                            raise ConnectionError("Stream stopped returning frames.")
                        continue

                    self._dropped_frames = 0
                    now = time.monotonic()
                    cap_count += 1

                    # Publish latest frame to single-slot buffer for AI thread
                    with self._raw_lock:
                        self._latest_raw_frame = frame
                        self._latest_raw_ts = now
                        self._latest_raw_seq += 1

                    # Keep bounded 5s+ pre/post rolling clip buffer (~6 FPS, max 640px wide)
                    if now - self._last_ring_ts >= (1.0 / 6.0):
                        self.ring_buffer.push(frame, ts=time.time())
                        self._last_ring_ts = now

                    # Smooth preview encoding decoupled from AI FPS
                    if now - last_prev_ts >= preview_interval:
                        with self._state_lock:
                            tracks = list(self._latest_tracks)
                            zones = list(self._latest_zones)
                            th, tw = self._tracks_frame_shape
                        fh, fw = frame.shape[:2]
                        # Cap preview width to keep CPU low while preserving exact aspect ratio
                        max_prev_w = 854
                        if fw > max_prev_w:
                            sc = max_prev_w / fw
                            prev_frame = cv2.resize(frame, (max_prev_w, int(round(fh * sc))), interpolation=cv2.INTER_LINEAR)
                        else:
                            prev_frame = frame
                        ph, pw = prev_frame.shape[:2]
                        vis = draw_overlays(prev_frame, tracks, zones, scale_x=pw / max(tw, 1), scale_y=ph / max(th, 1))
                        ok_jpg, buf = cv2.imencode(".jpg", vis, [int(cv2.IMWRITE_JPEG_QUALITY), 72])
                        if ok_jpg:
                            with self._state_lock:
                                self._latest_jpeg = buf.tobytes()
                        last_prev_ts = now
                        prev_count += 1

                    if now - win_start >= 2.0:
                        elapsed = now - win_start
                        self._capture_fps = round(cap_count / elapsed, 1)
                        self._preview_fps = round(prev_count / elapsed, 1)
                        cap_count = 0
                        prev_count = 0
                        win_start = now
            except Exception as exc:
                self._status = "error"
                self._last_error = str(exc)
                self._update_db_status("error", self._last_error, inc_reconnect=True)
                logger.warning("Camera %s capture error: %s", self.name, exc)
            finally:
                cap.release()
            time.sleep(min(backoff, 10.0))

    def _infer_loop(self) -> None:
        """Adaptive-FPS background AI inference thread sharing the global engine."""
        last_seq = -1
        last_infer_ts = 0.0
        last_zones_ts = 0.0
        last_refresh_ts = 0.0
        zones: list[ZoneSpec] = []
        inf_count = 0
        fps_win = time.monotonic()

        while not self._stop_event.is_set():
            now = time.monotonic()
            if now - last_zones_ts > 5.0:
                zones = self._load_zones()
                with self._state_lock:
                    self._latest_zones = zones
                last_zones_ts = now

            sched = settings.profile.scheduler
            adaptive_fps = compute_adaptive_fps(self.target_fps, sched.min_detection_fps)
            min_interval = 1.0 / max(adaptive_fps, 0.1)
            if now - last_infer_ts < min_interval:
                time.sleep(0.03)
                continue

            with self._raw_lock:
                if self._latest_raw_frame is None or self._latest_raw_seq == last_seq:
                    time.sleep(0.03)
                    continue
                frame = self._latest_raw_frame.copy()
                frame_ts = self._latest_raw_ts
                last_seq = self._latest_raw_seq

            self._frame_age_ms = round((time.monotonic() - frame_ts) * 1000.0, 1)
            sub_w = max(320, sched.frame_substream_width)
            if frame.shape[1] > sub_w:
                scale = sub_w / frame.shape[1]
                proc_frame = cv2.resize(frame, (sub_w, int(round(frame.shape[0] * scale))), interpolation=cv2.INTER_AREA)
            else:
                proc_frame = frame

            has_motion = True
            if sched.motion_triggered and (now - last_refresh_ts) < 3.0:
                has_motion, _ = self.motion_gate.has_motion(proc_frame)

            if not has_motion:
                last_infer_ts = now
                continue

            dets, latency_ms = shared_engine.detect(proc_frame)
            self._last_latency_ms = latency_ms
            last_refresh_ts = now
            last_infer_ts = now
            tracks = self.tracker.update(dets)
            track_dicts = [t.to_dict() for t in tracks]

            with self._state_lock:
                self._latest_tracks = track_dicts
                self._tracks_frame_shape = (proc_frame.shape[0], proc_frame.shape[1])

            # Zone events
            now_wall = time.time()
            z_events = self.zone_tracker.evaluate(zones, tracks, proc_frame.shape[1], proc_frame.shape[0], now_wall)
            with self._state_lock:
                self._zone_counts = self.zone_tracker.current_counts()

            # Build normalized TrackObs & attach pose keypoints (wrists, hips/pockets, mouth)
            ph, pw = proc_frame.shape[:2]
            obs_list = [
                TrackObs(
                    track_id=t.track_id,
                    class_name=t.class_name,
                    confidence=t.confidence,
                    bbox_norm=(
                        float(t.bbox[0]) / max(pw, 1),
                        float(t.bbox[1]) / max(ph, 1),
                        float(t.bbox[2]) / max(pw, 1),
                        float(t.bbox[3]) / max(ph, 1),
                    ),
                    timestamp=now_wall,
                )
                for t in tracks
            ]
            if any(o.class_name == "person" for o in obs_list) and shared_pose_engine.ensure_loaded():
                poses = shared_pose_engine.estimate(proc_frame)
                match_poses_to_observations(obs_list, poses)

            sm_events = self.state_machine.step(obs_list, zones, now_wall)

            db_events: list[dict[str, Any]] = list(z_events)
            for se in sm_events:
                db_events.append({
                    "event_type": se["type"],
                    "zone": None,
                    "zone_id_override": se.get("zone_id"),
                    "zone_name_override": se.get("zone"),
                    "track": None,
                    "track_id": se.get("person_track_id") or se.get("object_track_id"),
                    "severity": se["severity"],
                    "fact_level": "inferred" if se["type"].startswith("possible_") else "detected",
                    "summary": se["rule_evidence"],
                    "review_status": se.get("review_status", "unreviewed"),
                    "save_clip": se["severity"] in {"warning", "alert"} or se["type"] in {"entered", "exited", "item_picked", "item_returned", "checkout", "possible_concealment", "weapon_alert"},
                    "cooldown_sec": 3.0,
                })

            # Live activity logs for newly confirmed objects/persons (deduplicated per track_id)
            for trk in tracks:
                if trk.track_id not in self._seen_track_ids:
                    self._seen_track_ids.add(trk.track_id)
                    if len(self._seen_track_ids) > 500:
                        self._seen_track_ids = {t.track_id for t in tracks}
                    db_events.append({
                        "event_type": "person_entered" if trk.class_name == "person" else "track_observed",
                        "zone": None,
                        "track": trk,
                        "severity": "warning" if trk.class_name in {"knife", "scissors"} else "info",
                        "fact_level": "detected",
                        "summary": f"Track #{trk.track_id} ({trk.class_name}) observed on {self.name}.",
                        "cooldown_sec": 6.0,
                    })

            # Person-item carrying/holding interactions
            for ie in detect_person_item_interactions(tracks):
                pt = ie["person_track"]
                it = ie["item_track"]
                db_events.append({
                    "event_type": ie["event_type"],
                    "zone": None,
                    "track": pt,
                    "severity": ie["severity"],
                    "fact_level": ie["fact_level"],
                    "summary": ie["summary"],
                    "cooldown_sec": 12.0,
                })

            if db_events:
                db = SessionLocal()
                try:
                    for ze in db_events:
                        trk = ze.get("track")
                        z = ze.get("zone")
                        rec = event_engine.record_event(
                            db,
                            event_type=ze["event_type"],
                            summary=ze["summary"],
                            camera_id=self.camera_id,
                            zone_id=z.id if z else ze.get("zone_id_override"),
                            zone_name=z.name if z else ze.get("zone_name_override"),
                            track_id=trk.track_id if trk else ze.get("track_id"),
                            severity=ze["severity"],
                            confidence=trk.confidence if trk else 0.8,
                            fact_level=ze["fact_level"],
                            details={
                                "class_name": trk.class_name if trk else None,
                                "dwell_seconds": ze.get("dwell_seconds"),
                            } if (trk or ze.get("dwell_seconds")) else None,
                            frame=proc_frame,
                            bbox=tuple(trk.bbox) if trk else None,
                            cooldown_sec=ze.get("cooldown_sec"),
                        )
                        if rec and ze.get("save_clip"):
                            def _attach_clip(eid: str, clip_name: str) -> None:
                                _db = SessionLocal()
                                try:
                                    from backend.app.db.models import Event as _Event
                                    _e = _db.query(_Event).filter(_Event.id == eid).first()
                                    if _e:
                                        _e.evidence_clip_path = clip_name
                                        _db.commit()
                                finally:
                                    _db.close()
                            save_live_event_clip_async(self.ring_buffer, rec.id, now_wall, pre_sec=5.0, post_sec=5.0, on_done=_attach_clip)
                finally:
                    db.close()

            inf_count += 1
            if now - fps_win >= 2.0:
                self._effective_fps = round(inf_count / (now - fps_win), 2)
                inf_count = 0
                fps_win = now

    def push_external_frame(self, frame: np.ndarray) -> dict[str, Any]:
        """Accept a single frame pushed from a paired HTTPS mobile camera."""
        self._status = "online"
        self._last_error = None
        sub_w = max(320, settings.profile.scheduler.frame_substream_width)
        if frame.shape[1] > sub_w:
            scale = sub_w / frame.shape[1]
            proc = cv2.resize(frame, (sub_w, int(round(frame.shape[0] * scale))), interpolation=cv2.INTER_AREA)
        else:
            proc = frame
        dets, latency_ms = shared_engine.detect(proc)
        self._last_latency_ms = latency_ms
        tracks = self.tracker.update(dets, return_unconfirmed=True)
        track_dicts = [t.to_dict() for t in tracks]
        zones = self._load_zones()
        vis = draw_overlays(proc, track_dicts, zones)
        ok_jpg, buf = cv2.imencode(".jpg", vis, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
        if ok_jpg:
            with self._state_lock:
                self._latest_jpeg = buf.tobytes()
                self._latest_tracks = track_dicts
                self._tracks_frame_shape = (proc.shape[0], proc.shape[1])
        return {"detections": [d.to_dict() for d in dets], "tracks": track_dicts, "latency_ms": round(latency_ms, 2)}

    def get_latest_jpeg(self) -> bytes | None:
        with self._state_lock:
            return self._latest_jpeg

    def get_latest_detections_meta(self) -> dict[str, Any]:
        """Return normalized detection metadata for decoupled WebSocket overlay rendering."""
        with self._state_lock:
            th, tw = self._tracks_frame_shape
            boxes = []
            for t in self._latest_tracks:
                x1, y1, x2, y2 = t["bbox"]
                boxes.append({
                    "track_id": t["track_id"],
                    "class_name": t["class_name"],
                    "confidence": t["confidence"],
                    "color": t.get("color", "#22d3ee"),
                    "bbox_norm": [
                        round(float(x1) / max(tw, 1), 4),
                        round(float(y1) / max(th, 1), 4),
                        round(float(x2) / max(tw, 1), 4),
                        round(float(y2) / max(th, 1), 4),
                    ],
                })
            return {
                "camera_id": self.camera_id,
                "timestamp": time.time(),
                "frame_age_ms": self._frame_age_ms,
                "ai_fps": self._effective_fps,
                "boxes": boxes,
            }

    def get_telemetry(self) -> dict[str, Any]:
        with self._state_lock:
            return {
                "camera_id": self.camera_id,
                "name": self.name,
                "status": self._status,
                "last_error": self._last_error,
                "capture_fps": self._capture_fps,
                "preview_fps": self._preview_fps,
                "effective_fps": self._effective_fps,
                "frame_age_ms": self._frame_age_ms,
                "dropped_frames": self._dropped_frames,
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
                resolution_w=cam.resolution_w or 640,
                resolution_h=cam.resolution_h or 480,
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

"""Asynchronous uploaded-video analysis jobs with resizing, deduplication & synced playback tracks."""

from __future__ import annotations

import json
import logging
import threading
import time
from datetime import datetime, timedelta, timezone
from typing import Any

import cv2

from backend.app.core.config import REPORTS_DIR, settings
from backend.app.db.database import SessionLocal
from backend.app.db.models import Event, VideoJob, Zone
from backend.app.events.clips import extract_video_clip
from backend.app.events.engine import event_engine
from backend.app.events.interactions import detect_person_item_interactions
from backend.app.events.state_machines import StoreEventStateMachine, TrackObs
from backend.app.events.zones import ZoneSpec, ZoneStateTracker
from backend.app.vision.inference import shared_engine
from backend.app.vision.pose import match_poses_to_observations, shared_pose_engine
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

            # Downscale 4K/HD frames to profile analysis width before inference (fixes 1647ms/frame!)
            max_w = max(480, settings.profile.scheduler.frame_substream_width)
            sample_fps = max(1.0, min(settings.profile.scheduler.base_detection_fps, 4.0))
            step = max(1, int(round(fps / sample_fps))) if fps > 0 else 1

            zones: list[ZoneSpec] = []
            if job.camera_id:
                z_rows = db.query(Zone).filter(Zone.camera_id == job.camera_id, Zone.enabled.is_(True)).all()
                zones = [ZoneSpec.from_orm(z) for z in z_rows]

            tracker = ByteTracker()
            zone_tracker = ZoneStateTracker(camera_id=job.camera_id or f"job-{job.id}")
            state_machine = StoreEventStateMachine(camera_id=job.camera_id or f"job-{job.id}", has_pos_feed=(settings.pos_mode == "cctv_plus_pos"))
            latencies: list[float] = []
            detections_total = 0
            events_total = 0
            frame_idx = 0
            start_ts = job.started_at or datetime.now(timezone.utc)
            seen_track_ids: set[int] = set()
            timeline_samples: list[dict[str, Any]] = []
            event_markers: list[dict[str, Any]] = []
            clips_saved = 0

            while not cancel.is_set():
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                if frame_idx % step == 0:
                    orig_h, orig_w = frame.shape[:2]
                    if orig_w > max_w:
                        sc = max_w / orig_w
                        proc_frame = cv2.resize(frame, (max_w, int(round(orig_h * sc))), interpolation=cv2.INTER_AREA)
                    else:
                        proc_frame = frame
                    ph, pw = proc_frame.shape[:2]

                    dets, latency_ms = shared_engine.detect(proc_frame)
                    latencies.append(latency_ms)
                    detections_total += len(dets)
                    tracks = tracker.update(dets)
                    video_sec = round(frame_idx / max(fps, 1.0), 2)
                    evt_ts = start_ts + timedelta(seconds=video_sec)

                    # Store normalized bboxes [0..1] for instant aspect-safe playback overlays
                    norm_tracks = [
                        {
                            "track_id": t.track_id,
                            "class_name": t.class_name,
                            "confidence": round(t.confidence, 2),
                            "bbox_norm": [
                                round(float(t.bbox[0]) / max(pw, 1), 4),
                                round(float(t.bbox[1]) / max(ph, 1), 4),
                                round(float(t.bbox[2]) / max(pw, 1), 4),
                                round(float(t.bbox[3]) / max(ph, 1), 4),
                            ],
                            "color": t.to_dict()["color"],
                        }
                        for t in tracks
                    ]
                    timeline_samples.append({"t": video_sec, "tracks": norm_tracks})

                    # Attach pose keypoints (wrists, hips/pockets, mouth) & run multi-frame state machine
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
                            timestamp=video_sec,
                        )
                        for t in tracks
                    ]
                    if any(o.class_name == "person" for o in obs_list) and shared_pose_engine.ensure_loaded():
                        poses = shared_pose_engine.estimate(proc_frame)
                        match_poses_to_observations(obs_list, poses)

                    sm_events = state_machine.step(obs_list, zones, video_sec)
                    for se in sm_events:
                        rec = event_engine.record_event(
                            db,
                            event_type=se["type"],
                            summary=f"[Video {video_sec:.1f}s] {se['rule_evidence']}",
                            camera_id=job.camera_id,
                            zone_id=se.get("zone_id"),
                            zone_name=se.get("zone"),
                            track_id=se.get("person_track_id") or se.get("object_track_id"),
                            severity=se["severity"],
                            confidence=se.get("confidence", 0.7),
                            fact_level="inferred" if se["type"].startswith("possible_") else "detected",
                            details={"video_seconds": video_sec, "rule_evidence": se["rule_evidence"], "model_version": se.get("model_version")},
                            frame=proc_frame,
                            source_job_id=job.id,
                            timestamp=evt_ts,
                            skip_cooldown=True,
                        )
                        if rec:
                            events_total += 1
                            if clips_saved < 12 and se["type"] in {"entered", "exited", "item_picked", "item_returned", "checkout", "possible_concealment", "possible_consumption_or_wearing", "weapon_alert", "restricted_zone_entry"}:
                                clip_name = extract_video_clip(job.file_path, video_sec, rec.id, pre_sec=5.0, post_sec=5.0)
                                if clip_name:
                                    rec.evidence_clip_path = clip_name
                                    db.commit()
                                    clips_saved += 1
                            event_markers.append({"id": rec.id, "t": video_sec, "event_type": rec.event_type, "summary": rec.summary, "severity": rec.severity})

                    if zones:
                        z_events = zone_tracker.evaluate(zones, tracks, pw, ph, evt_ts.timestamp())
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
                                details={"video_seconds": video_sec, "class_name": trk.class_name if trk else None},
                                frame=proc_frame,
                                bbox=tuple(trk.bbox) if trk else None,
                                source_job_id=job.id,
                                timestamp=evt_ts,
                                skip_cooldown=True,
                            )
                            if rec:
                                events_total += 1
                                event_markers.append({"id": rec.id, "t": video_sec, "event_type": rec.event_type, "summary": rec.summary, "severity": rec.severity})
                    else:
                        # Emit meaningful deduplicated events only when a confirmed track FIRST appears (capped)
                        for trk in tracks:
                            if trk.track_id not in seen_track_ids and events_total < 120:
                                seen_track_ids.add(trk.track_id)
                                rec = event_engine.record_event(
                                    db,
                                    event_type="track_observed",
                                    summary=f"[Video {video_sec:.1f}s] Track #{trk.track_id} ({trk.class_name}) entered view.",
                                    camera_id=job.camera_id,
                                    track_id=trk.track_id,
                                    severity="info",
                                    confidence=trk.confidence,
                                    fact_level="detected",
                                    details={"video_seconds": video_sec, "class_name": trk.class_name},
                                    frame=proc_frame,
                                    bbox=tuple(trk.bbox),
                                    source_job_id=job.id,
                                    timestamp=evt_ts,
                                    skip_cooldown=True,
                                )
                                if rec:
                                    events_total += 1
                                    event_markers.append({"id": rec.id, "t": video_sec, "event_type": rec.event_type, "summary": rec.summary, "severity": rec.severity})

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

            REPORTS_DIR.mkdir(parents=True, exist_ok=True)
            # Save synced overlay timeline for instant playback without re-running inference
            tracks_path = REPORTS_DIR / f"tracks_{job.id}.json"
            tracks_payload = {
                "job_id": job.id,
                "duration_seconds": job.duration_seconds,
                "sample_fps": sample_fps,
                "samples": timeline_samples,
                "markers": event_markers,
            }
            tracks_path.write_text(json.dumps(tracks_payload), encoding="utf-8")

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
                "tracks_file": tracks_path.name,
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


    def generate_tracks_sync(self, job_id: str) -> dict[str, Any]:
        """Generate synchronized tracks_<job_id>.json for an already-uploaded video job."""
        db = SessionLocal()
        try:
            job = db.query(VideoJob).filter(VideoJob.id == job_id).first()
            if not job:
                raise ValueError("Video job not found.")
            cap = cv2.VideoCapture(job.file_path)
            if not cap.isOpened():
                raise ValueError("Could not open uploaded video file.")

            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
            duration_s = (total_frames / fps) if fps > 0 else 0.0
            max_w = max(480, settings.profile.scheduler.frame_substream_width)
            sample_fps = 2.0
            step = max(1, int(round(fps / sample_fps))) if fps > 0 else 1

            tracker = ByteTracker(min_hits_to_confirm=1)
            timeline_samples: list[dict[str, Any]] = []
            event_markers: list[dict[str, Any]] = []
            seen_track_ids: set[int] = set()
            seen_interactions: set[tuple[int, int]] = set()
            frame_idx = 0
            det_total = 0

            while True:
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                if frame_idx % step == 0:
                    oh, ow = frame.shape[:2]
                    if ow > max_w:
                        sc = max_w / ow
                        proc = cv2.resize(frame, (max_w, int(round(oh * sc))), interpolation=cv2.INTER_AREA)
                    else:
                        proc = frame
                    ph, pw = proc.shape[:2]
                    dets, _lat = shared_engine.detect(proc)
                    det_total += len(dets)
                    tracks = tracker.update(dets, return_unconfirmed=True)
                    video_sec = round(frame_idx / max(fps, 1.0), 2)
                    norm_tracks = [
                        {
                            "track_id": t.track_id,
                            "class_name": t.class_name,
                            "confidence": round(t.confidence, 2),
                            "bbox_norm": [
                                round(float(t.bbox[0]) / max(pw, 1), 4),
                                round(float(t.bbox[1]) / max(ph, 1), 4),
                                round(float(t.bbox[2]) / max(pw, 1), 4),
                                round(float(t.bbox[3]) / max(ph, 1), 4),
                            ],
                            "color": t.to_dict()["color"],
                        }
                        for t in tracks
                    ]
                    timeline_samples.append({"t": video_sec, "tracks": norm_tracks})
                    for t in tracks:
                        if t.track_id not in seen_track_ids and len(event_markers) < 150:
                            seen_track_ids.add(t.track_id)
                            evt_type = "person_entered" if t.class_name == "person" else "object_detected"
                            event_markers.append({
                                "id": f"mk-{t.track_id}-{int(video_sec * 10)}",
                                "t": video_sec,
                                "event_type": evt_type,
                                "summary": f"Track #{t.track_id} ({t.class_name}, {int(t.confidence * 100)}%) appeared at {video_sec:.1f}s.",
                                "severity": "warning" if t.class_name in {"knife", "scissors"} else "info",
                            })
                    for ie in detect_person_item_interactions(tracks):
                        pair = (ie["person_track"].track_id, ie["item_track"].track_id)
                        if pair not in seen_interactions and len(event_markers) < 200:
                            seen_interactions.add(pair)
                            event_markers.append({
                                "id": f"int-{pair[0]}-{pair[1]}-{int(video_sec * 10)}",
                                "t": video_sec,
                                "event_type": ie["event_type"],
                                "summary": f"[{video_sec:.1f}s] {ie['summary']}",
                                "severity": ie["severity"],
                            })
                frame_idx += 1
            cap.release()

            REPORTS_DIR.mkdir(parents=True, exist_ok=True)
            tracks_path = REPORTS_DIR / f"tracks_{job.id}.json"
            payload = {
                "job_id": job.id,
                "duration_seconds": round(duration_s, 2),
                "sample_fps": sample_fps,
                "detections_count": det_total,
                "samples": timeline_samples,
                "markers": event_markers,
            }
            tracks_path.write_text(json.dumps(payload), encoding="utf-8")
            return {"ok": True, "samples": len(timeline_samples), "markers": len(event_markers), "detections_count": det_total}
        finally:
            db.close()


video_job_manager = VideoJobManager()

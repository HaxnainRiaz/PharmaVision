"""Bounded rolling frame buffer & 5s pre / 5s post MP4 evidence clip recorder."""

from __future__ import annotations

import logging
import subprocess
import threading
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np

from backend.app.core.config import EVIDENCE_DIR

logger = logging.getLogger(__name__)


class RollingFrameBuffer:
    """Thread-safe bounded ring buffer holding ~pre_seconds of recent frames in RAM."""

    def __init__(self, max_seconds: float = 6.0, approx_fps: float = 8.0) -> None:
        self.max_seconds = max_seconds
        self.approx_fps = approx_fps
        self._max_frames = max(10, int(max_seconds * approx_fps))
        self._lock = threading.Lock()
        self._frames: deque[tuple[float, np.ndarray]] = deque(maxlen=self._max_frames)

    def push(self, frame: np.ndarray, ts: float | None = None) -> None:
        now = time.time() if ts is None else ts
        # Downscale large frames before buffering to keep RAM tight on 8 GB laptops
        h, w = frame.shape[:2]
        if w > 640:
            sc = 640.0 / w
            small = cv2.resize(frame, (640, int(round(h * sc))), interpolation=cv2.INTER_AREA)
        else:
            small = frame.copy()
        with self._lock:
            self._frames.append((now, small))

    def snapshot_window(self, start_ts: float, end_ts: float) -> list[tuple[float, np.ndarray]]:
        with self._lock:
            return [(t, f) for (t, f) in self._frames if start_ts <= t <= end_ts]


def write_frames_to_mp4(frames: list[np.ndarray], out_path: Path, fps: float = 6.0) -> str | None:
    """Write a sequence of BGR frames to an MP4 clip (re-encodes H.264 if FFmpeg available)."""
    if not frames:
        return None
    out_path.parent.mkdir(parents=True, exist_ok=True)
    h, w = frames[0].shape[:2]
    tmp_path = out_path.with_suffix(".tmp.mp4")
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(tmp_path), fourcc, max(1.0, fps), (w, h))
    if not writer.isOpened():
        return None
    for f in frames:
        if f.shape[1] != w or f.shape[0] != h:
            f = cv2.resize(f, (w, h))
        writer.write(f)
    writer.release()

    # Convert to browser-playable H.264 yuv420p if ffmpeg exists
    try:
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-i", str(tmp_path), "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out_path)],
            check=True,
            timeout=20,
        )
        tmp_path.unlink(missing_ok=True)
    except Exception:
        tmp_path.replace(out_path)
    return out_path.name if out_path.exists() else None


def save_live_event_clip_async(
    ring: RollingFrameBuffer,
    event_id: str,
    event_ts: float,
    pre_sec: float = 5.0,
    post_sec: float = 5.0,
    on_done=None,
) -> None:
    """Capture [event_ts - pre_sec, event_ts + post_sec] asynchronously without blocking AI."""

    def _worker() -> None:
        time.sleep(max(0.5, post_sec))
        window = ring.snapshot_window(event_ts - pre_sec, event_ts + post_sec)
        if len(window) < 2:
            return
        span = max(0.5, window[-1][0] - window[0][0])
        est_fps = max(1.0, min(15.0, len(window) / span))
        out_path = EVIDENCE_DIR / f"clip_{event_id}.mp4"
        fname = write_frames_to_mp4([f for _, f in window], out_path, fps=est_fps)
        if fname and on_done:
            on_done(event_id, fname)

    threading.Thread(target=_worker, name=f"clip-{event_id[:8]}", daemon=True).start()


def extract_video_clip(video_path: str | Path, event_sec: float, event_id: str, pre_sec: float = 5.0, post_sec: float = 5.0) -> str | None:
    """Extract a 5s pre / 5s post MP4 evidence clip directly from an uploaded video via FFmpeg."""
    EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)
    start_s = max(0.0, event_sec - pre_sec)
    dur_s = pre_sec + post_sec
    out_path = EVIDENCE_DIR / f"clip_{event_id}.mp4"
    try:
        subprocess.run(
            [
                "ffmpeg", "-y", "-loglevel", "error",
                "-ss", f"{start_s:.2f}",
                "-i", str(video_path),
                "-t", f"{dur_s:.2f}",
                "-vf", "scale='min(640,iw)':-2",
                "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
                "-movflags", "+faststart", "-an",
                str(out_path),
            ],
            check=True,
            timeout=25,
        )
        return out_path.name if out_path.exists() else None
    except Exception as exc:
        logger.warning("Clip extraction failed for %s: %s", event_id, exc)
        return None

"""Temporal event intelligence engine with deduplication, cooldowns, and evidence saving."""

from __future__ import annotations

import json
import logging
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from sqlalchemy.orm import Session

from backend.app.core.config import EVIDENCE_DIR, settings
from backend.app.db.models import Event, StoreVisit

logger = logging.getLogger(__name__)


class TemporalEventEngine:
    """Converts raw detections/zone transitions into deduplicated, reviewable temporal events."""

    def __init__(self, default_cooldown_sec: float = 5.0) -> None:
        self.default_cooldown_sec = default_cooldown_sec
        self._last_event_ts: dict[tuple[str | None, str | None, str, int | None], float] = {}

    def _should_emit(
        self,
        camera_id: str | None,
        zone_id: str | None,
        event_type: str,
        track_id: int | None,
        cooldown_sec: float | None = None,
    ) -> bool:
        key = (camera_id, zone_id, event_type, track_id)
        now = time.monotonic()
        cd = self.default_cooldown_sec if cooldown_sec is None else cooldown_sec
        prev = self._last_event_ts.get(key, 0.0)
        if now - prev < cd:
            return False
        self._last_event_ts[key] = now
        return True

    def save_evidence_frame(self, frame: np.ndarray, event_id: str, bbox: tuple[float, float, float, float] | None = None, label: str = "") -> str | None:
        try:
            EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)
            img = frame.copy()
            if bbox is not None:
                x1, y1, x2, y2 = [int(v) for v in bbox]
                cv2.rectangle(img, (x1, y1), (x2, y2), (0, 195, 255), 2)
                if label:
                    cv2.putText(img, label, (x1, max(18, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 195, 255), 2)
            out_path = EVIDENCE_DIR / f"{event_id}.jpg"
            quality = settings.profile.evidence.jpeg_quality
            cv2.imwrite(str(out_path), img, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
            return out_path.name
        except Exception as exc:
            logger.warning("Failed to save evidence frame for %s: %s", event_id, exc)
            return None

    def record_event(
        self,
        db: Session,
        *,
        event_type: str,
        summary: str,
        camera_id: str | None = None,
        zone_id: str | None = None,
        zone_name: str | None = None,
        track_id: int | None = None,
        visit_id: str | None = None,
        severity: str = "info",
        confidence: float = 0.0,
        fact_level: str = "detected",
        details: dict[str, Any] | None = None,
        frame: np.ndarray | None = None,
        bbox: tuple[float, float, float, float] | None = None,
        source_job_id: str | None = None,
        timestamp: datetime | None = None,
        cooldown_sec: float | None = None,
        skip_cooldown: bool = False,
    ) -> Event | None:
        if not skip_cooldown and not self._should_emit(camera_id, zone_id, event_type, track_id, cooldown_sec):
            return None

        event_id = str(uuid.uuid4())
        evidence_img = None
        if frame is not None:
            evidence_img = self.save_evidence_frame(frame, event_id, bbox=bbox, label=event_type)

        ts = timestamp or datetime.now(timezone.utc)

        # Automatically start an anonymous store visit on person_entered if none supplied
        if visit_id is None and event_type == "person_entered" and camera_id:
            visit = StoreVisit(
                entry_camera_id=camera_id,
                entry_track_id=track_id,
                started_at=ts,
                purchase_outcome="unknown",
                is_mock=source_job_id is not None,
            )
            db.add(visit)
            db.flush()
            visit_id = visit.id

        evt = Event(
            id=event_id,
            timestamp=ts,
            camera_id=camera_id,
            zone_id=zone_id,
            zone_name=zone_name,
            track_id=track_id,
            visit_id=visit_id,
            event_type=event_type,
            severity=severity,
            confidence=round(float(confidence), 4),
            uncertainty=round(max(0.0, 1.0 - float(confidence)), 4) if confidence > 0 else 0.0,
            fact_level=fact_level,
            summary=summary,
            details_json=json.dumps(details) if details else None,
            evidence_image_path=evidence_img,
            source_job_id=source_job_id,
            review_status="unreviewed",
        )
        db.add(evt)
        db.commit()
        db.refresh(evt)
        return evt


event_engine = TemporalEventEngine()

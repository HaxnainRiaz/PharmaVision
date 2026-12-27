"""Lightweight ByteTrack-style multi-object tracker (two-stage high/low conf IoU association)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from backend.app.vision.inference import Detection


def _iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float32)
    xx1 = np.maximum(boxes_a[:, None, 0], boxes_b[None, :, 0])
    yy1 = np.maximum(boxes_a[:, None, 1], boxes_b[None, :, 1])
    xx2 = np.minimum(boxes_a[:, None, 2], boxes_b[None, :, 2])
    yy2 = np.minimum(boxes_a[:, None, 3], boxes_b[None, :, 3])
    w = np.maximum(0.0, xx2 - xx1)
    h = np.maximum(0.0, yy2 - yy1)
    inter = w * h
    area_a = np.maximum(0.0, boxes_a[:, 2] - boxes_a[:, 0]) * np.maximum(0.0, boxes_a[:, 3] - boxes_a[:, 1])
    area_b = np.maximum(0.0, boxes_b[:, 2] - boxes_b[:, 0]) * np.maximum(0.0, boxes_b[:, 3] - boxes_b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter + 1e-6
    return inter / union


def _greedy_match(iou: np.ndarray, thr: float) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    matches: list[tuple[int, int]] = []
    if iou.size == 0:
        return matches, list(range(iou.shape[0])), list(range(iou.shape[1]))
    used_rows: set[int] = set()
    used_cols: set[int] = set()
    flat = np.dstack(np.unravel_index(np.argsort(-iou.ravel()), iou.shape))[0]
    for r, c in flat:
        ri, ci = int(r), int(c)
        if ri in used_rows or ci in used_cols:
            continue
        if iou[ri, ci] < thr:
            break
        used_rows.add(ri)
        used_cols.add(ci)
        matches.append((ri, ci))
    unmatched_rows = [i for i in range(iou.shape[0]) if i not in used_rows]
    unmatched_cols = [j for j in range(iou.shape[1]) if j not in used_cols]
    return matches, unmatched_rows, unmatched_cols


@dataclass
class Track:
    track_id: int
    bbox: np.ndarray  # [x1, y1, x2, y2]
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(4, dtype=np.float32))
    class_id: int = 0
    class_name: str = "person"
    confidence: float = 0.0
    age: int = 1
    hits: int = 1
    time_since_update: int = 0
    last_center: tuple[float, float] = (0.0, 0.0)
    prev_center: tuple[float, float] | None = None

    def predict(self) -> np.ndarray:
        self.bbox = self.bbox + self.velocity * 0.5
        self.time_since_update += 1
        self.age += 1
        return self.bbox

    def update(self, det: Detection) -> None:
        new_box = np.array(det.bbox, dtype=np.float32)
        self.prev_center = self.center
        self.velocity = 0.6 * self.velocity + 0.4 * (new_box - self.bbox)
        self.bbox = new_box
        self.class_id = det.class_id
        self.class_name = det.class_name
        self.confidence = det.confidence
        self.hits += 1
        self.time_since_update = 0
        self.last_center = self.center

    @property
    def center(self) -> tuple[float, float]:
        return (float((self.bbox[0] + self.bbox[2]) * 0.5), float((self.bbox[1] + self.bbox[3]) * 0.5))

    @property
    def footpoint(self) -> tuple[float, float]:
        return (float((self.bbox[0] + self.bbox[2]) * 0.5), float(self.bbox[3]))

    def to_dict(self) -> dict[str, Any]:
        from backend.app.vision.coco_classes import class_color_hex

        return {
            "track_id": self.track_id,
            "bbox": [round(float(v), 1) for v in self.bbox],
            "class_id": self.class_id,
            "class_name": self.class_name,
            "confidence": round(self.confidence, 3),
            "age": self.age,
            "hits": self.hits,
            "confirmed": self.hits >= 2,
            "color": class_color_hex(self.class_name),
        }


class ByteTracker:
    """Two-stage ByteTrack tracker with class-aware matching, occlusion grace, and confirmation."""

    def __init__(
        self,
        track_high_thresh: float = 0.40,
        track_low_thresh: float = 0.18,
        match_thresh: float = 0.25,
        max_lost_frames: int = 18,
        min_hits_to_confirm: int = 2,
    ) -> None:
        self.track_high_thresh = track_high_thresh
        self.track_low_thresh = track_low_thresh
        self.match_thresh = match_thresh
        self.max_lost_frames = max_lost_frames
        self.min_hits_to_confirm = min_hits_to_confirm
        self._next_id = 1
        self.tracks: list[Track] = []

    def reset(self) -> None:
        self.tracks.clear()
        self._next_id = 1

    def update(self, detections: list[Detection], return_unconfirmed: bool = False) -> list[Track]:
        # Predict existing tracks
        for trk in self.tracks:
            trk.predict()

        high_dets = [d for d in detections if d.confidence >= self.track_high_thresh]
        low_dets = [d for d in detections if self.track_low_thresh <= d.confidence < self.track_high_thresh]

        active_boxes = np.array([t.bbox for t in self.tracks], dtype=np.float32) if self.tracks else np.zeros((0, 4), dtype=np.float32)
        high_boxes = np.array([d.bbox for d in high_dets], dtype=np.float32) if high_dets else np.zeros((0, 4), dtype=np.float32)

        # Stage 1: match existing tracks with high-confidence detections (prefer same class)
        iou_high = _iou_matrix(active_boxes, high_boxes)
        if iou_high.size > 0:
            for ti, trk in enumerate(self.tracks):
                for di, det in enumerate(high_dets):
                    if trk.class_name != det.class_name:
                        iou_high[ti, di] *= 0.25
        matched_1, unmatched_trks, unmatched_high = _greedy_match(iou_high, self.match_thresh)
        for ti, di in matched_1:
            self.tracks[ti].update(high_dets[di])

        # Stage 2: match remaining tracks with low-confidence detections (helps through occlusion)
        if unmatched_trks and low_dets:
            rem_boxes = np.array([self.tracks[i].bbox for i in unmatched_trks], dtype=np.float32)
            low_boxes = np.array([d.bbox for d in low_dets], dtype=np.float32)
            iou_low = _iou_matrix(rem_boxes, low_boxes)
            matched_2, still_unmatched_rel, _ = _greedy_match(iou_low, 0.22)
            for ri, di in matched_2:
                self.tracks[unmatched_trks[ri]].update(low_dets[di])
            unmatched_trks = [unmatched_trks[ri] for ri in still_unmatched_rel]

        # Spawn new tracks for unmatched high-confidence detections
        for di in unmatched_high:
            det = high_dets[di]
            box = np.array(det.bbox, dtype=np.float32)
            trk = Track(
                track_id=self._next_id,
                bbox=box,
                class_id=det.class_id,
                class_name=det.class_name,
                confidence=det.confidence,
            )
            trk.last_center = trk.center
            self._next_id += 1
            self.tracks.append(trk)

        # Prune tracks lost for too long
        self.tracks = [t for t in self.tracks if t.time_since_update <= self.max_lost_frames]

        # Return visible tracks (confirmed only by default to suppress 1-frame hand/glitch false positives)
        if return_unconfirmed:
            return [t for t in self.tracks if t.time_since_update == 0]
        return [t for t in self.tracks if t.time_since_update == 0 and (t.hits >= self.min_hits_to_confirm or t.confidence >= 0.78)]

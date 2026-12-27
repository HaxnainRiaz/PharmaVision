"""Zone geometry, polygon containment, and directional line-crossing utilities."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any


@dataclass
class ZoneSpec:
    id: str
    camera_id: str
    name: str
    zone_type: str
    geometry_type: str  # "polygon" or "line"
    points: list[tuple[float, float]]  # normalized [0..1]
    dwell_threshold_sec: float = 30.0
    enabled: bool = True
    color: str = "#38bdf8"
    direction_vector: tuple[float, float] | None = None

    @classmethod
    def from_orm(cls, z: Any) -> "ZoneSpec":
        pts_raw = json.loads(z.points_json) if z.points_json else []
        pts = [(float(p[0]), float(p[1])) for p in pts_raw]
        dvec = None
        if z.direction_vector_json:
            raw = json.loads(z.direction_vector_json)
            if isinstance(raw, list) and len(raw) == 2:
                dvec = (float(raw[0]), float(raw[1]))
        return cls(
            id=z.id,
            camera_id=z.camera_id,
            name=z.name,
            zone_type=z.zone_type,
            geometry_type=z.geometry_type,
            points=pts,
            dwell_threshold_sec=float(z.dwell_threshold_sec or 30.0),
            enabled=bool(z.enabled),
            color=z.color or "#38bdf8",
            direction_vector=dvec,
        )


def point_in_polygon(pt: tuple[float, float], polygon: list[tuple[float, float]]) -> bool:
    """Ray-casting point-in-polygon check in normalized [0..1] coordinates."""
    if len(polygon) < 3:
        return False
    x, y = pt
    inside = False
    n = len(polygon)
    j = n - 1
    for i in range(n):
        xi, yi = polygon[i]
        xj, yj = polygon[j]
        intersect = ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / ((yj - yi) + 1e-12) + xi)
        if intersect:
            inside = not inside
        j = i
    return inside


def _ccw(a: tuple[float, float], b: tuple[float, float], c: tuple[float, float]) -> bool:
    return (c[1] - a[1]) * (b[0] - a[0]) > (b[1] - a[1]) * (c[0] - a[0])


def segments_intersect(
    p1: tuple[float, float],
    p2: tuple[float, float],
    q1: tuple[float, float],
    q2: tuple[float, float],
) -> bool:
    return _ccw(p1, q1, q2) != _ccw(p2, q1, q2) and _ccw(p1, p2, q1) != _ccw(p1, p2, q2)


def line_crossing_direction(
    prev_pt: tuple[float, float],
    curr_pt: tuple[float, float],
    line_a: tuple[float, float],
    line_b: tuple[float, float],
    entry_hint: tuple[float, float] | None = None,
) -> str | None:
    """Return 'entry', 'exit', or None if track segment did not cross line_a->line_b."""
    if not segments_intersect(prev_pt, curr_pt, line_a, line_b):
        return None
    # Cross product sign determines which side of the line the track moved toward
    lx, ly = line_b[0] - line_a[0], line_b[1] - line_a[1]
    mx, my = curr_pt[0] - prev_pt[0], curr_pt[1] - prev_pt[1]
    # Normal to the line is (-ly, lx)
    dot = (-ly) * mx + lx * my
    if entry_hint is not None:
        hint_dot = entry_hint[0] * mx + entry_hint[1] * my
        return "entry" if hint_dot >= 0 else "exit"
    return "entry" if dot >= 0 else "exit"


@dataclass
class ZoneTrackState:
    entered_at: float
    last_seen_at: float
    dwell_alert_sent: bool = False


@dataclass
class ZoneStateTracker:
    """Tracks per-camera occupancy, entry/exit, line crossings, and dwell time."""

    camera_id: str
    occupancy: dict[str, dict[int, ZoneTrackState]] = field(default_factory=dict)  # zone_id -> track_id -> state
    crossed_cooldown: dict[tuple[str, int], float] = field(default_factory=dict)

    def evaluate(
        self,
        zones: list[ZoneSpec],
        tracks: list[Any],
        frame_w: int,
        frame_h: int,
        now_ts: float,
    ) -> list[dict[str, Any]]:
        """Evaluate active tracks against camera zones and return semantic transitions."""
        events: list[dict[str, Any]] = []
        active_zone_ids = {z.id for z in zones if z.enabled}
        # Drop stale zone states
        for zid in list(self.occupancy.keys()):
            if zid not in active_zone_ids:
                del self.occupancy[zid]

        for z in zones:
            if not z.enabled:
                continue
            if z.geometry_type == "line" and len(z.points) >= 2:
                a, b = z.points[0], z.points[1]
                for trk in tracks:
                    if trk.class_name != "person" or trk.prev_center is None:
                        continue
                    prev_norm = (trk.prev_center[0] / max(frame_w, 1), trk.prev_center[1] / max(frame_h, 1))
                    curr_norm = (trk.last_center[0] / max(frame_w, 1), trk.last_center[1] / max(frame_h, 1))
                    key = (z.id, trk.track_id)
                    if now_ts - self.crossed_cooldown.get(key, 0.0) < 3.0:
                        continue
                    direction = line_crossing_direction(prev_norm, curr_norm, a, b, z.direction_vector)
                    if direction:
                        self.crossed_cooldown[key] = now_ts
                        events.append({
                            "event_type": "person_entered" if direction == "entry" else "person_exited",
                            "zone": z,
                            "track": trk,
                            "severity": "info",
                            "fact_level": "detected",
                            "summary": f"Track #{trk.track_id} ({trk.class_name}) crossed {z.name} ({direction}).",
                        })
            elif z.geometry_type == "polygon" and len(z.points) >= 3:
                state_map = self.occupancy.setdefault(z.id, {})
                present_ids: set[int] = set()
                for trk in tracks:
                    fx, fy = trk.footpoint
                    pt_norm = (fx / max(frame_w, 1), fy / max(frame_h, 1))
                    if point_in_polygon(pt_norm, z.points):
                        present_ids.add(trk.track_id)
                        if trk.track_id not in state_map:
                            state_map[trk.track_id] = ZoneTrackState(entered_at=now_ts, last_seen_at=now_ts)
                            if z.zone_type == "restricted_area" and trk.class_name == "person":
                                events.append({
                                    "event_type": "restricted_zone_entry",
                                    "zone": z,
                                    "track": trk,
                                    "severity": "alert",
                                    "fact_level": "detected",
                                    "summary": f"Restricted zone entry: Track #{trk.track_id} entered {z.name}.",
                                })
                            elif z.zone_type == "queue" and trk.class_name == "person":
                                events.append({
                                    "event_type": "queue_joined",
                                    "zone": z,
                                    "track": trk,
                                    "severity": "info",
                                    "fact_level": "detected",
                                    "summary": f"Track #{trk.track_id} joined queue '{z.name}'.",
                                })
                            elif z.zone_type == "cash_counter" and trk.class_name == "person":
                                events.append({
                                    "event_type": "counter_occupied",
                                    "zone": z,
                                    "track": trk,
                                    "severity": "info",
                                    "fact_level": "detected",
                                    "summary": f"Counter '{z.name}' occupied by Track #{trk.track_id}.",
                                })
                            elif z.zone_type == "product_shelf" and trk.class_name in {"bottle", "backpack", "handbag", "book"}:
                                events.append({
                                    "event_type": "product_activity",
                                    "zone": z,
                                    "track": trk,
                                    "severity": "info",
                                    "fact_level": "inferred",
                                    "summary": f"Object '{trk.class_name}' (Track #{trk.track_id}) observed in shelf zone '{z.name}'.",
                                })
                        else:
                            st = state_map[trk.track_id]
                            st.last_seen_at = now_ts
                            dwell = now_ts - st.entered_at
                            if not st.dwell_alert_sent and dwell >= z.dwell_threshold_sec and z.zone_type in {"queue", "cash_counter", "product_shelf"}:
                                st.dwell_alert_sent = True
                                events.append({
                                    "event_type": "extended_dwell",
                                    "zone": z,
                                    "track": trk,
                                    "severity": "warning",
                                    "fact_level": "detected",
                                    "summary": f"Track #{trk.track_id} dwelled {dwell:.0f}s in '{z.name}'.",
                                    "dwell_seconds": round(dwell, 1),
                                })

                # Handle exits (brief grace period of 1.5s to prevent flicker)
                for tid in list(state_map.keys()):
                    if tid not in present_ids and (now_ts - state_map[tid].last_seen_at) > 1.5:
                        dwell = state_map[tid].last_seen_at - state_map[tid].entered_at
                        del state_map[tid]
                        if z.zone_type == "queue":
                            events.append({
                                "event_type": "queue_left",
                                "zone": z,
                                "track": None,
                                "track_id": tid,
                                "severity": "info",
                                "fact_level": "detected",
                                "summary": f"Track #{tid} left queue '{z.name}' after {dwell:.1f}s.",
                                "dwell_seconds": round(dwell, 1),
                            })
                        elif z.zone_type == "cash_counter" and len(state_map) == 0:
                            events.append({
                                "event_type": "counter_idle",
                                "zone": z,
                                "track": None,
                                "track_id": tid,
                                "severity": "info",
                                "fact_level": "detected",
                                "summary": f"Counter '{z.name}' became idle after {dwell:.1f}s.",
                                "dwell_seconds": round(dwell, 1),
                            })
        return events

    def current_counts(self) -> dict[str, int]:
        return {zid: len(tmap) for zid, tmap in self.occupancy.items()}

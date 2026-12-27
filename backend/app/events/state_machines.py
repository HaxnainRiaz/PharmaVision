"""Multi-frame temporal event state machines for Edge Vision (Phase 3).

Strict rules enforced by design:
- Never emit high-severity events from a single frame.
- Occlusion alone MUST NEVER trigger `possible_concealment`.
- Theft-type events are always labeled `review_status = "needs_review"`, never "theft".
- `purchase_status` is `"purchased"` ONLY with a matching POS transaction; no POS data = `"unknown"`.
- Counts are per anonymous visit, never unique biometric people.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import Any

from backend.app.events.zones import ZoneSpec, line_crossing_direction, point_in_polygon


@dataclass
class TrackObs:
    """Normalized observation of a tracked object or person in one frame."""

    track_id: int
    class_name: str
    confidence: float
    bbox_norm: tuple[float, float, float, float]  # x1, y1, x2, y2 in [0..1]
    timestamp: float
    keypoints: dict[str, tuple[float, float, float]] | None = None  # name -> (x_norm, y_norm, conf)

    @property
    def center(self) -> tuple[float, float]:
        return ((self.bbox_norm[0] + self.bbox_norm[2]) * 0.5, (self.bbox_norm[1] + self.bbox_norm[3]) * 0.5)

    @property
    def footpoint(self) -> tuple[float, float]:
        return ((self.bbox_norm[0] + self.bbox_norm[2]) * 0.5, self.bbox_norm[3])


@dataclass
class PersonVisitState:
    visit_id: str
    track_id: int
    entered_at: float
    last_seen_at: float
    prev_center: tuple[float, float] | None = None
    in_store: bool = True
    held_items: dict[int, dict[str, Any]] = field(default_factory=dict)  # item_track_id -> meta
    shelf_touch_ts: dict[str, float] = field(default_factory=dict)  # zone_id -> last ts
    checkout_ts: float | None = None
    pos_tx_id: str | None = None
    mouth_hold_frames: dict[int, int] = field(default_factory=dict)  # item_track_id -> consecutive frames


class StoreEventStateMachine:
    """Stateful multi-frame retail event engine shared by live cameras and uploaded videos."""

    def __init__(
        self,
        camera_id: str,
        model_version: str = "yolov8s.onnx+secondary_pending",
        has_pos_feed: bool = False,
        weapon_confirm_frames: int = 3,
        restricted_confirm_frames: int = 2,
        mouth_confirm_frames: int = 4,
    ) -> None:
        self.camera_id = camera_id
        self.model_version = model_version
        self.has_pos_feed = has_pos_feed
        self.weapon_confirm_frames = weapon_confirm_frames
        self.restricted_confirm_frames = restricted_confirm_frames
        self.mouth_confirm_frames = mouth_confirm_frames

        self.visits: dict[int, PersonVisitState] = {}
        self.total_entries: int = 0
        self.total_exits: int = 0
        self._last_centers: dict[int, tuple[float, float]] = {}
        self._line_cooldown: dict[tuple[str, int], float] = {}
        self._weapon_hits: dict[int, int] = {}
        self._weapon_emitted: set[int] = set()
        self._restricted_hits: dict[tuple[str, int], int] = {}
        self._restricted_emitted: set[tuple[str, int]] = set()
        self._carrying_hits: dict[tuple[int, int], int] = {}
        self._carrying_emitted: set[tuple[int, int]] = set()
        self._item_zone_history: dict[int, dict[str, Any]] = {}
        self._item_last_seen: dict[int, tuple[float, tuple[float, float], str]] = {}
        self._counter_still_hits: dict[tuple[str, int], int] = {}
        self._emitted_events: list[dict[str, Any]] = []

    @property
    def current_occupancy(self) -> int:
        return max(0, self.total_entries - self.total_exits)

    def _emit(
        self,
        event_type: str,
        timestamp: float,
        *,
        person_track_id: int | None = None,
        object_class: str | None = None,
        object_track_id: int | None = None,
        zone: ZoneSpec | None = None,
        confidence: float = 0.0,
        severity: str = "info",
        review_status: str = "unreviewed",
        rule_evidence: str = "",
        pos_transaction_id: str | None = None,
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        evt = {
            "event_id": str(uuid.uuid4()),
            "type": event_type,
            "camera_id": self.camera_id,
            "start_time": round(timestamp, 3),
            "end_time": round(timestamp, 3),
            "person_track_id": person_track_id,
            "object_class": object_class,
            "object_track_id": object_track_id,
            "zone": zone.name if zone else None,
            "zone_id": zone.id if zone else None,
            "confidence": round(confidence, 3),
            "severity": severity,
            "review_status": review_status,
            "rule_evidence": rule_evidence,
            "model_version": self.model_version,
            "pos_transaction_id": pos_transaction_id,
            "extra": extra or {},
        }
        self._emitted_events.append(evt)
        return evt

    def record_pos_transaction(self, person_track_id: int, transaction_id: str) -> None:
        v = self.visits.get(person_track_id)
        if v:
            v.pos_tx_id = transaction_id

    def purchase_status(self, person_track_id: int) -> str:
        """Strictly: purchased ONLY with a matching POS transaction; no POS data = unknown."""
        v = self.visits.get(person_track_id)
        if v and v.pos_tx_id:
            return "purchased"
        if not self.has_pos_feed:
            return "unknown"
        return "not_purchased"

    def _dist(self, a: tuple[float, float], b: tuple[float, float]) -> float:
        return ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5

    def _item_near_person(self, item: TrackObs, person: TrackObs, margin: float = 0.06) -> bool:
        px1, py1, px2, py2 = person.bbox_norm
        cx, cy = item.center
        return (px1 - margin <= cx <= px2 + margin) and (py1 - margin <= cy <= py2 + margin)

    def _hand_points(self, person: TrackObs) -> list[tuple[float, float]]:
        if not person.keypoints:
            return []
        pts = []
        for k in ("left_wrist", "right_wrist"):
            kp = person.keypoints.get(k)
            if kp and kp[2] >= 0.35:
                pts.append((kp[0], kp[1]))
        return pts

    def step(self, observations: list[TrackObs], zones: list[ZoneSpec], now_ts: float) -> list[dict[str, Any]]:
        """Process one frame's tracked observations through all retail state machines."""
        out: list[dict[str, Any]] = []
        persons = [o for o in observations if o.class_name == "person"]
        items = [o for o in observations if o.class_name != "person"]
        shelf_zones = [z for z in zones if z.enabled and z.geometry_type == "polygon" and z.zone_type == "product_shelf"]
        counter_zones = [z for z in zones if z.enabled and z.geometry_type == "polygon" and z.zone_type in {"cash_counter", "checkout"}]
        restricted_zones = [z for z in zones if z.enabled and z.geometry_type == "polygon" and z.zone_type == "restricted_area"]
        entry_lines = [z for z in zones if z.enabled and z.geometry_type == "line" and z.zone_type == "entrance_exit_line"]

        # 1. ENTRY / EXIT (directional line crossing)
        for p in persons:
            prev = self._last_centers.get(p.track_id)
            curr = p.center
            if prev is not None:
                for line in entry_lines:
                    if len(line.points) < 2:
                        continue
                    key = (line.id, p.track_id)
                    last_cross = self._line_cooldown.get(key)
                    if last_cross is not None and (now_ts - last_cross) < 2.0:
                        continue
                    direction = line_crossing_direction(prev, curr, line.points[0], line.points[1], line.direction_vector)
                    if direction == "entry":
                        self._line_cooldown[key] = now_ts
                        self.total_entries += 1
                        visit = PersonVisitState(visit_id=str(uuid.uuid4()), track_id=p.track_id, entered_at=now_ts, last_seen_at=now_ts)
                        self.visits[p.track_id] = visit
                        out.append(self._emit(
                            "entered",
                            now_ts,
                            person_track_id=p.track_id,
                            zone=line,
                            confidence=p.confidence,
                            rule_evidence=f"Track #{p.track_id} crossed '{line.name}' in entry direction.",
                            extra={"visit_id": visit.visit_id, "occupancy": self.current_occupancy},
                        ))
                    elif direction == "exit":
                        self._line_cooldown[key] = now_ts
                        self.total_exits += 1
                        p_status = self.purchase_status(p.track_id)
                        v = self.visits.get(p.track_id)
                        if v:
                            v.in_store = False
                        out.append(self._emit(
                            "exited",
                            now_ts,
                            person_track_id=p.track_id,
                            zone=line,
                            confidence=p.confidence,
                            pos_transaction_id=v.pos_tx_id if v else None,
                            rule_evidence=f"Track #{p.track_id} crossed '{line.name}' in exit direction (purchase_status={p_status}).",
                            extra={"purchase_status": p_status, "occupancy": self.current_occupancy},
                        ))
            self._last_centers[p.track_id] = curr
            if p.track_id in self.visits:
                self.visits[p.track_id].last_seen_at = now_ts

        # 2. RESTRICTED ZONE ENTRY (multi-frame confirmation)
        for p in persons:
            for rz in restricted_zones:
                key = (rz.id, p.track_id)
                if point_in_polygon(p.footpoint, rz.points):
                    self._restricted_hits[key] = self._restricted_hits.get(key, 0) + 1
                    if self._restricted_hits[key] >= self.restricted_confirm_frames and key not in self._restricted_emitted:
                        self._restricted_emitted.add(key)
                        out.append(self._emit(
                            "restricted_zone_entry",
                            now_ts,
                            person_track_id=p.track_id,
                            zone=rz,
                            confidence=p.confidence,
                            severity="alert",
                            review_status="needs_review",
                            rule_evidence=f"Track #{p.track_id} stayed in restricted zone '{rz.name}' for {self._restricted_hits[key]} frames.",
                        ))
                else:
                    self._restricted_hits[key] = 0

        # 3. WEAPON ALERT (confirmed across >= weapon_confirm_frames consecutive frames)
        seen_weapon_ids = set()
        for it in items:
            if it.class_name in {"pistol", "knife"}:
                seen_weapon_ids.add(it.track_id)
                self._weapon_hits[it.track_id] = self._weapon_hits.get(it.track_id, 0) + 1
                if self._weapon_hits[it.track_id] >= self.weapon_confirm_frames and it.track_id not in self._weapon_emitted:
                    self._weapon_emitted.add(it.track_id)
                    out.append(self._emit(
                        "weapon_alert",
                        now_ts,
                        object_class=it.class_name,
                        object_track_id=it.track_id,
                        confidence=it.confidence,
                        severity="alert",
                        review_status="needs_review",
                        rule_evidence=f"Weapon '{it.class_name}' (#{it.track_id}) confirmed across {self._weapon_hits[it.track_id]} frames.",
                    ))
        for wid in list(self._weapon_hits.keys()):
            if wid not in seen_weapon_ids:
                self._weapon_hits[wid] = 0

        # 4. CARRYING (bag/basket/cart/item linked to one person across >= 2 frames)
        for p in persons:
            for it in items:
                if it.class_name in {"backpack", "handbag", "suitcase", "plastic_bag", "basket", "cart", "bottle", "medicine_box", "blister_pack"}:
                    ckey = (p.track_id, it.track_id)
                    if self._item_near_person(it, p):
                        self._carrying_hits[ckey] = self._carrying_hits.get(ckey, 0) + 1
                        if self._carrying_hits[ckey] >= 2 and ckey not in self._carrying_emitted:
                            self._carrying_emitted.add(ckey)
                            out.append(self._emit(
                                "carrying",
                                now_ts,
                                person_track_id=p.track_id,
                                object_class=it.class_name,
                                object_track_id=it.track_id,
                                confidence=min(p.confidence, it.confidence),
                                rule_evidence=f"Item '{it.class_name}' (#{it.track_id}) stayed linked to person #{p.track_id} across {self._carrying_hits[ckey]} frames.",
                            ))
                    else:
                        self._carrying_hits[ckey] = 0

        # 5. PICKS, RETURNS & PLACED ON COUNTER
        for it in items:
            self._item_last_seen[it.track_id] = (now_ts, it.center, it.class_name)
            in_shelf = next((z for z in shelf_zones if point_in_polygon(it.center, z.points)), None)
            in_counter = next((z for z in counter_zones if point_in_polygon(it.center, z.points)), None)
            hist = self._item_zone_history.setdefault(it.track_id, {"was_in_shelf": None, "picked_by": None, "picked_at": None, "returned": False, "on_counter": False})

            if in_shelf:
                # If it was previously picked, returning to shelf emits item_returned
                if hist["picked_by"] is not None and not hist["returned"]:
                    hist["returned"] = True
                    hist["was_in_shelf"] = in_shelf
                    pid = hist["picked_by"]
                    if pid in self.visits:
                        self.visits[pid].held_items.pop(it.track_id, None)
                    out.append(self._emit(
                        "item_returned",
                        now_ts,
                        person_track_id=pid,
                        object_class=it.class_name,
                        object_track_id=it.track_id,
                        zone=in_shelf,
                        confidence=it.confidence,
                        rule_evidence=f"Picked '{it.class_name}' (#{it.track_id}) returned to shelf '{in_shelf.name}'.",
                    ))
                else:
                    hist["was_in_shelf"] = in_shelf
            else:
                # Item left shelf while near a person/hand -> item_picked
                if hist["was_in_shelf"] is not None and hist["picked_by"] is None:
                    picker = next((p for p in persons if self._item_near_person(it, p, margin=0.09)), None)
                    if picker is not None:
                        hist["picked_by"] = picker.track_id
                        hist["picked_at"] = now_ts
                        hist["returned"] = False
                        v = self.visits.setdefault(picker.track_id, PersonVisitState(visit_id=str(uuid.uuid4()), track_id=picker.track_id, entered_at=now_ts, last_seen_at=now_ts))
                        v.held_items[it.track_id] = {"class_name": it.class_name, "picked_at": now_ts, "shelf": hist["was_in_shelf"].name}
                        out.append(self._emit(
                            "item_picked",
                            now_ts,
                            person_track_id=picker.track_id,
                            object_class=it.class_name,
                            object_track_id=it.track_id,
                            zone=hist["was_in_shelf"],
                            confidence=min(picker.confidence, it.confidence),
                            rule_evidence=f"Item '{it.class_name}' (#{it.track_id}) moved out of shelf '{hist['was_in_shelf'].name}' with person #{picker.track_id}.",
                        ))

            # placed_on_counter: item sits still inside counter zone across >= 2 frames with no hand touching it
            if in_counter and not hist["on_counter"]:
                key = (in_counter.id, it.track_id)
                touched = any(self._item_near_person(it, p, margin=0.01) and p.keypoints and any(self._dist(hp, it.center) < 0.05 for hp in self._hand_points(p)) for p in persons)
                if not touched:
                    self._counter_still_hits[key] = self._counter_still_hits.get(key, 0) + 1
                    if self._counter_still_hits[key] >= 2:
                        hist["on_counter"] = True
                        pid = hist["picked_by"]
                        if pid and pid in self.visits:
                            self.visits[pid].held_items.pop(it.track_id, None)
                        out.append(self._emit(
                            "placed_on_counter",
                            now_ts,
                            person_track_id=pid,
                            object_class=it.class_name,
                            object_track_id=it.track_id,
                            zone=in_counter,
                            confidence=it.confidence,
                            rule_evidence=f"Item '{it.class_name}' (#{it.track_id}) stayed still in counter zone '{in_counter.name}'.",
                        ))

        # 6. CHECKOUT INTERACTION (two people or hands interacting in counter/checkout zone)
        for cz in counter_zones:
            at_checkout = [p for p in persons if point_in_polygon(p.footpoint, cz.points) or point_in_polygon(p.center, cz.points)]
            if len(at_checkout) >= 2:
                key = (cz.id, 0)
                last_co = self._line_cooldown.get(key)
                if last_co is None or (now_ts - last_co) >= 8.0:
                    self._line_cooldown[key] = now_ts
                    p0 = at_checkout[0]
                    v = self.visits.get(p0.track_id)
                    p_status = self.purchase_status(p0.track_id)
                    out.append(self._emit(
                        "checkout",
                        now_ts,
                        person_track_id=p0.track_id,
                        zone=cz,
                        confidence=min(p.confidence for p in at_checkout[:2]),
                        pos_transaction_id=v.pos_tx_id if v else None,
                        rule_evidence=f"{len(at_checkout)} people interacting at '{cz.name}' (purchase_status={p_status}).",
                        extra={"purchase_status": p_status, "participant_tracks": [p.track_id for p in at_checkout]},
                    ))

        # 7. POSSIBLE CONCEALMENT (ONLY when a SHELF-PICKED item moves to hip/pocket/bag and disappears — never occlusion alone!)
        visible_item_ids = {it.track_id for it in items}
        for p in persons:
            v = self.visits.get(p.track_id)
            if not v or not v.held_items:
                continue
            hip_pts = []
            if p.keypoints:
                for hk in ("left_hip", "right_hip"):
                    kp = p.keypoints.get(hk)
                    if kp and kp[2] >= 0.35:
                        hip_pts.append((kp[0], kp[1]))
            for iid, meta in list(v.held_items.items()):
                if iid in visible_item_ids:
                    # Check consumption/wearing via mouth keypoint proximity over consecutive frames
                    if p.keypoints and p.keypoints.get("mouth", (0, 0, 0))[2] >= 0.35:
                        it_obs = next(it for it in items if it.track_id == iid)
                        mouth_pt = (p.keypoints["mouth"][0], p.keypoints["mouth"][1])
                        if self._dist(it_obs.center, mouth_pt) < 0.08:
                            v.mouth_hold_frames[iid] = v.mouth_hold_frames.get(iid, 0) + 1
                            if v.mouth_hold_frames[iid] == self.mouth_confirm_frames:
                                out.append(self._emit(
                                    "possible_consumption_or_wearing",
                                    now_ts,
                                    person_track_id=p.track_id,
                                    object_class=meta["class_name"],
                                    object_track_id=iid,
                                    confidence=it_obs.confidence,
                                    severity="warning",
                                    review_status="needs_review",
                                    rule_evidence=f"Picked '{meta['class_name']}' (#{iid}) held near mouth across {self.mouth_confirm_frames} frames.",
                                ))
                        else:
                            v.mouth_hold_frames[iid] = 0
                else:
                    # Item disappeared: ONLY flag if last known position was near person's hips/pockets (NOT generic occlusion!)
                    last = self._item_last_seen.get(iid)
                    if last and hip_pts and (now_ts - last[0]) >= 0.5:
                        last_pos = last[1]
                        near_hip = any(self._dist(last_pos, hp) < 0.10 for hp in hip_pts)
                        if near_hip and not v.pos_tx_id:
                            del v.held_items[iid]
                            out.append(self._emit(
                                "possible_concealment",
                                now_ts,
                                person_track_id=p.track_id,
                                object_class=meta["class_name"],
                                object_track_id=iid,
                                confidence=p.confidence,
                                severity="alert",
                                review_status="needs_review",
                                rule_evidence=f"Shelf-picked '{meta['class_name']}' (#{iid}) moved to hip/pocket region, disappeared, and was not returned or billed.",
                            ))

        return out

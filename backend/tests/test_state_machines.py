"""Deterministic unit tests for Phase 3 multi-frame retail event state machines & lookalikes."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from backend.app.events.state_machines import StoreEventStateMachine, TrackObs
from backend.app.events.zones import ZoneSpec


def _make_zones() -> list[ZoneSpec]:
    return [
        ZoneSpec(id="z-entry", camera_id="cam1", name="Entrance", zone_type="entrance_exit_line", geometry_type="line", points=[(0.0, 0.5), (1.0, 0.5)]),
        ZoneSpec(id="z-shelf", camera_id="cam1", name="Shelf A", zone_type="product_shelf", geometry_type="polygon", points=[(0.1, 0.1), (0.4, 0.1), (0.4, 0.4), (0.1, 0.4)]),
        ZoneSpec(id="z-counter", camera_id="cam1", name="Counter 1", zone_type="cash_counter", geometry_type="polygon", points=[(0.6, 0.5), (0.95, 0.5), (0.95, 0.9), (0.6, 0.9)]),
        ZoneSpec(id="z-rest", camera_id="cam1", name="Backroom", zone_type="restricted_area", geometry_type="polygon", points=[(0.7, 0.05), (0.98, 0.05), (0.98, 0.35), (0.7, 0.35)]),
    ]


def test_entry_exit_and_pos_purchase_status():
    sm = StoreEventStateMachine(camera_id="cam1", has_pos_feed=False)
    zones = _make_zones()
    # Cross line downward -> entered
    sm.step([TrackObs(1, "person", 0.9, (0.4, 0.2, 0.6, 0.45), 1.0)], zones, 1.0)
    evts = sm.step([TrackObs(1, "person", 0.9, (0.4, 0.55, 0.6, 0.8), 1.5)], zones, 1.5)
    assert any(e["type"] == "entered" for e in evts)
    assert sm.current_occupancy == 1
    assert sm.purchase_status(1) == "unknown"  # No POS feed -> strictly unknown!

    # Now with POS transaction recorded
    sm.record_pos_transaction(1, "TX-100")
    assert sm.purchase_status(1) == "purchased"


def test_weapon_alert_requires_multi_frame_confirmation():
    sm = StoreEventStateMachine(camera_id="cam1", weapon_confirm_frames=3)
    zones = _make_zones()
    assert not any(e["type"] == "weapon_alert" for e in sm.step([TrackObs(9, "pistol", 0.85, (0.2, 0.2, 0.3, 0.3), 1.0)], zones, 1.0))
    assert not any(e["type"] == "weapon_alert" for e in sm.step([TrackObs(9, "pistol", 0.85, (0.2, 0.2, 0.3, 0.3), 1.2)], zones, 1.2))
    evts3 = sm.step([TrackObs(9, "pistol", 0.85, (0.2, 0.2, 0.3, 0.3), 1.4)], zones, 1.4)
    w = [e for e in evts3 if e["type"] == "weapon_alert"]
    assert len(w) == 1 and w[0]["review_status"] == "needs_review"


def test_pick_return_and_counter_placement():
    sm = StoreEventStateMachine(camera_id="cam1")
    zones = _make_zones()
    # Frame 1: bottle on shelf
    sm.step([
        TrackObs(1, "person", 0.9, (0.2, 0.2, 0.45, 0.7), 1.0),
        TrackObs(50, "bottle", 0.8, (0.25, 0.25, 0.30, 0.32), 1.0),
    ], zones, 1.0)
    # Frame 2: bottle leaves shelf near person -> item_picked
    evts_pick = sm.step([
        TrackObs(1, "person", 0.9, (0.35, 0.2, 0.55, 0.7), 1.5),
        TrackObs(50, "bottle", 0.8, (0.45, 0.35, 0.50, 0.42), 1.5),
    ], zones, 1.5)
    assert any(e["type"] == "item_picked" for e in evts_pick)

    # Frame 3: bottle placed back on shelf -> item_returned
    evts_ret = sm.step([
        TrackObs(1, "person", 0.9, (0.2, 0.2, 0.45, 0.7), 2.0),
        TrackObs(50, "bottle", 0.8, (0.25, 0.25, 0.30, 0.32), 2.0),
    ], zones, 2.0)
    assert any(e["type"] == "item_returned" for e in evts_ret)


def test_lookalike_occlusion_does_not_trigger_concealment():
    sm = StoreEventStateMachine(camera_id="cam1")
    zones = _make_zones()
    # Picked from shelf, NO hip keypoint proximity -> disappears behind shelf (occlusion)
    sm.step([
        TrackObs(1, "person", 0.9, (0.2, 0.2, 0.45, 0.7), 1.0),
        TrackObs(51, "bottle", 0.8, (0.25, 0.25, 0.30, 0.32), 1.0),
    ], zones, 1.0)
    sm.step([
        TrackObs(1, "person", 0.9, (0.35, 0.2, 0.55, 0.7), 1.5),
        TrackObs(51, "bottle", 0.8, (0.45, 0.35, 0.50, 0.42), 1.5),
    ], zones, 1.5)
    # Disappears with no hip/pocket proximity -> MUST NOT trigger possible_concealment
    evts_occ = sm.step([TrackObs(1, "person", 0.9, (0.4, 0.2, 0.6, 0.7), 3.0)], zones, 3.0)
    assert not any(e["type"] == "possible_concealment" for e in evts_occ)


def test_lookalike_pocketing_own_phone_not_concealment():
    sm = StoreEventStateMachine(camera_id="cam1")
    zones = _make_zones()
    kps = {"left_hip": (0.45, 0.50, 0.9), "right_hip": (0.55, 0.50, 0.9)}
    # Phone was NEVER in a shelf zone -> disappears near hip
    sm.step([
        TrackObs(1, "person", 0.9, (0.4, 0.2, 0.6, 0.8), 1.0, keypoints=kps),
        TrackObs(99, "cell_phone", 0.85, (0.43, 0.47, 0.47, 0.53), 1.0),
    ], zones, 1.0)
    evts = sm.step([TrackObs(1, "person", 0.9, (0.4, 0.2, 0.6, 0.8), 2.5, keypoints=kps)], zones, 2.5)
    assert not any(e["type"] == "possible_concealment" for e in evts)


def test_shelf_picked_item_to_hip_triggers_needs_review_concealment():
    sm = StoreEventStateMachine(camera_id="cam1")
    zones = _make_zones()
    kps = {"left_hip": (0.45, 0.50, 0.9), "right_hip": (0.55, 0.50, 0.9)}
    # Frame 1: bottle on shelf
    sm.step([
        TrackObs(1, "person", 0.9, (0.2, 0.2, 0.45, 0.8), 1.0, keypoints=kps),
        TrackObs(77, "bottle", 0.8, (0.25, 0.25, 0.30, 0.32), 1.0),
    ], zones, 1.0)
    # Frame 2: picked and moved to hip/pocket
    sm.step([
        TrackObs(1, "person", 0.9, (0.4, 0.2, 0.6, 0.8), 1.5, keypoints=kps),
        TrackObs(77, "bottle", 0.8, (0.43, 0.47, 0.47, 0.53), 1.5),
    ], zones, 1.5)
    # Frame 3: disappeared after >= 0.5s with no POS tx -> possible_concealment (needs_review, NOT theft!)
    evts = sm.step([TrackObs(1, "person", 0.9, (0.4, 0.2, 0.6, 0.8), 2.5, keypoints=kps)], zones, 2.5)
    c = [e for e in evts if e["type"] == "possible_concealment"]
    assert len(c) == 1 and c[0]["review_status"] == "needs_review"


def test_consumption_near_mouth_multi_frame():
    sm = StoreEventStateMachine(camera_id="cam1", mouth_confirm_frames=3)
    zones = _make_zones()
    kps = {"mouth": (0.50, 0.28, 0.9)}
    sm.step([
        TrackObs(1, "person", 0.9, (0.3, 0.2, 0.6, 0.8), 1.0, keypoints=kps),
        TrackObs(60, "bottle", 0.8, (0.25, 0.25, 0.30, 0.32), 1.0),
    ], zones, 1.0)
    sm.step([
        TrackObs(1, "person", 0.9, (0.4, 0.2, 0.6, 0.8), 1.3, keypoints=kps),
        TrackObs(60, "bottle", 0.8, (0.48, 0.26, 0.52, 0.31), 1.3),
    ], zones, 1.3)
    sm.step([
        TrackObs(1, "person", 0.9, (0.4, 0.2, 0.6, 0.8), 1.6, keypoints=kps),
        TrackObs(60, "bottle", 0.8, (0.48, 0.26, 0.52, 0.31), 1.6),
    ], zones, 1.6)
    evts = sm.step([
        TrackObs(1, "person", 0.9, (0.4, 0.2, 0.6, 0.8), 1.9, keypoints=kps),
        TrackObs(60, "bottle", 0.8, (0.48, 0.26, 0.52, 0.31), 1.9),
    ], zones, 1.9)
    assert any(e["type"] == "possible_consumption_or_wearing" and e["review_status"] == "needs_review" for e in evts)


def test_pose_decode_and_rolling_buffer():
    import numpy as np
    from backend.app.events.clips import RollingFrameBuffer
    from backend.app.vision.pose import decode_yolov8_pose, match_poses_to_observations

    # Synthetic [1, 56, 2] pose output: 1 valid person with wrists, hips, nose
    raw = np.zeros((1, 56, 2), dtype=np.float32)
    raw[0, 0:4, 0] = [320, 320, 200, 400]  # cx, cy, w, h
    raw[0, 4, 0] = 0.92
    # nose (0)
    raw[0, 5:8, 0] = [320, 180, 0.95]
    # left/right shoulder (5,6)
    raw[0, 5 + 5 * 3: 5 + 6 * 3, 0] = [280, 240, 0.9]
    raw[0, 5 + 6 * 3: 5 + 7 * 3, 0] = [360, 240, 0.9]
    # left/right wrist (9,10)
    raw[0, 5 + 9 * 3: 5 + 10 * 3, 0] = [260, 340, 0.88]
    raw[0, 5 + 10 * 3: 5 + 11 * 3, 0] = [380, 340, 0.88]
    # left/right hip (11,12)
    raw[0, 5 + 11 * 3: 5 + 12 * 3, 0] = [290, 400, 0.9]
    raw[0, 5 + 12 * 3: 5 + 13 * 3, 0] = [350, 400, 0.9]

    poses = decode_yolov8_pose(raw, ratio=1.0, orig_shape=(640, 640))
    assert len(poses) == 1
    assert set(poses[0]["keypoints"].keys()) == {"left_wrist", "right_wrist", "left_hip", "right_hip", "mouth"}
    assert poses[0]["keypoints"]["mouth"][2] > 0.5

    obs = [TrackObs(1, "person", 0.9, (220 / 640, 120 / 640, 420 / 640, 520 / 640), 1.0)]
    match_poses_to_observations(obs, poses)
    assert obs[0].keypoints is not None and obs[0].keypoints["left_wrist"][2] > 0.5

    ring = RollingFrameBuffer(max_seconds=5.0, approx_fps=4.0)
    for i in range(6):
        ring.push(np.zeros((180, 320, 3), dtype=np.uint8), ts=100.0 + i)
    win = ring.snapshot_window(101.0, 104.0)
    assert len(win) == 4

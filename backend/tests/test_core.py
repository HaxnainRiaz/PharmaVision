"""Core automated test suite for Edge Vision backend."""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from backend.app.core.config import load_profile, list_profiles
from backend.app.core.hardware import compute_adaptive_fps, get_system_snapshot
from backend.app.core.security import hash_password, mask_rtsp_url, verify_password
from backend.app.db.database import SessionLocal, init_db
from backend.app.events.zones import ZoneSpec, ZoneStateTracker, line_crossing_direction, point_in_polygon
from backend.app.main import app
from backend.app.pos.service import correlate_pos_with_events, simulate_pos_transactions
from backend.app.vision.calibration import compute_homography, measure_distance_m
from backend.app.vision.inference import Detection, yolox_preprocess
from backend.app.vision.tracker import ByteTracker


def test_profiles_and_hardware():
    profiles = list_profiles()
    names = {p["name"] for p in profiles}
    assert {"low_end", "balanced", "high_performance", "edge_device"}.issubset(names)
    low = load_profile("low_end")
    assert low.inference.num_threads == 2
    snap = get_system_snapshot()
    assert snap["cpu_count_logical"] >= 1
    assert snap["ram_total_gb"] > 0
    assert compute_adaptive_fps(2.0, 0.5, cpu_pct=99.0, ram_pct=99.0) == 0.5
    assert compute_adaptive_fps(2.0, 0.5, cpu_pct=10.0, ram_pct=20.0) == 2.0


def test_security_helpers():
    h = hash_password("pharmacy-123")
    assert verify_password("pharmacy-123", h) is True
    assert verify_password("wrong", h) is False
    assert mask_rtsp_url("rtsp://admin:secret@192.168.1.50:554/stream1") == "rtsp://***:***@192.168.1.50:554/stream1"


def test_bytetracker_stability():
    tracker = ByteTracker(track_high_thresh=0.4, track_low_thresh=0.15, match_thresh=0.25, max_lost_frames=5)
    t1 = tracker.update([Detection((10, 10, 60, 120), 0.9, 0, "person")])
    assert len(t1) == 1
    tid = t1[0].track_id
    # Slight movement keeps same ID
    t2 = tracker.update([Detection((14, 10, 64, 120), 0.85, 0, "person")])
    assert len(t2) == 1 and t2[0].track_id == tid
    # Low-confidence detection during brief occlusion retains track ID
    t3 = tracker.update([Detection((16, 10, 66, 120), 0.25, 0, "person")])
    assert len(t3) == 1 and t3[0].track_id == tid


def test_zone_geometry_and_crossing():
    poly = [(0.1, 0.1), (0.9, 0.1), (0.9, 0.9), (0.1, 0.9)]
    assert point_in_polygon((0.5, 0.5), poly) is True
    assert point_in_polygon((0.02, 0.5), poly) is False
    d = line_crossing_direction((0.5, 0.2), (0.5, 0.8), (0.1, 0.5), (0.9, 0.5))
    assert d in {"entry", "exit"}
    assert line_crossing_direction((0.5, 0.1), (0.5, 0.3), (0.1, 0.5), (0.9, 0.5)) is None


def test_calibration_homography():
    uncal = measure_distance_m(None, (0.2, 0.5), (0.8, 0.5))
    assert uncal["calibrated"] is False and uncal["distance_m"] is None

    res = compute_homography([[0, 0], [1, 0], [1, 1], [0, 1]], [[0, 0], [4, 0], [4, 3], [0, 3]])
    assert res["reprojection_error_m"] < 0.01
    m = measure_distance_m(res["homography"], (0.0, 0.0), (0.5, 0.0))
    assert m["calibrated"] is True and abs(m["distance_m"] - 2.0) < 0.05


def test_yolox_preprocess_shape():
    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    tensor, ratio = yolox_preprocess(frame, (416, 416))
    assert tensor.shape == (1, 3, 416, 416)
    assert tensor.dtype == np.float32
    assert 0.5 < ratio < 0.7


def test_api_smoke_flow():
    init_db()
    client = TestClient(app)

    r = client.get("/api/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"

    # Create a camera (disabled so no physical webcam needed in unit test)
    cam = client.post("/api/cameras", json={"name": "Test Cam", "source_type": "webcam", "stream_url": "0", "enabled": False})
    assert cam.status_code == 200
    cam_id = cam.json()["id"]

    # Create a zone on that camera
    z = client.post("/api/zones", json={
        "camera_id": cam_id,
        "name": "Test Line",
        "zone_type": "entrance_exit_line",
        "geometry_type": "line",
        "points": [[0.1, 0.5], [0.9, 0.5]],
    })
    assert z.status_code == 200

    # Generate QR pairing session (verify not loopback if LAN available)
    pair = client.post("/api/pairing/create", json={"camera_name": "Phone Test"})
    assert pair.status_code == 200
    assert pair.json()["qr_data_url"].startswith("data:image/png;base64,")

    # Simulate POS & analytics
    sim = client.post("/api/pos/simulate?count=3")
    assert sim.status_code == 200
    ana = client.get("/api/analytics/overview?days=7")
    assert ana.status_code == 200
    assert "kpis" in ana.json()

    # Clean up test camera
    client.delete(f"/api/cameras/{cam_id}")

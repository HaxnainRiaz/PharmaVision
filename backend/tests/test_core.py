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
    tracker = ByteTracker(track_high_thresh=0.4, track_low_thresh=0.15, match_thresh=0.25, max_lost_frames=5, min_hits_to_confirm=2)
    # Single-frame medium-confidence glitch must NOT be confirmed immediately
    t1 = tracker.update([Detection((10, 10, 60, 120), 0.55, 0, "person")])
    assert len(t1) == 0
    # Second consecutive frame confirms the track with a stable ID
    t2 = tracker.update([Detection((14, 10, 64, 120), 0.60, 0, "person")])
    assert len(t2) == 1
    tid = t2[0].track_id
    # Low-confidence detection during brief occlusion retains track ID
    t3 = tracker.update([Detection((16, 10, 66, 120), 0.25, 0, "person")])
    assert len(t3) == 1 and t3[0].track_id == tid


def test_color_palette_and_false_person_guard():
    from backend.app.vision.coco_classes import class_color_hex
    from backend.app.vision.inference import _box_sanity_ok, _multiclass_nms

    assert class_color_hex("person") == "#3b82f6"  # blue
    assert class_color_hex("cell phone") == "#facc15"  # yellow
    assert class_color_hex("bottle") == "#ef4444"  # red
    assert class_color_hex("medicine_box") == "#ef4444"  # red
    assert class_color_hex("handbag") == "#a855f7"  # purple

    # Tiny hand-sized low-confidence blob rejected as false person
    assert _box_sanity_ok("person", 100, 100, 120, 120, 640, 360, 0.52) is False
    # Valid full-height person accepted
    assert _box_sanity_ok("person", 100, 40, 220, 340, 640, 360, 0.60) is True

    # Class-aware NMS keeps overlapping phone AND person
    boxes = np.array([[10, 10, 200, 300], [50, 80, 100, 150]], dtype=np.float32)
    scores = np.array([0.8, 0.7], dtype=np.float32)
    cls_ids = np.array([0, 67], dtype=np.int32)
    keep = _multiclass_nms(boxes, scores, cls_ids, 0.45)
    assert len(keep) == 2


def test_portrait_and_landscape_letterbox():
    # Landscape 1280x720 -> 416x416
    t_land, r_land = yolox_preprocess(np.zeros((720, 1280, 3), dtype=np.uint8), (416, 416))
    assert t_land.shape == (1, 3, 416, 416)
    assert abs(r_land - (416 / 1280)) < 1e-4
    # Portrait 720x1280 -> 416x416
    t_port, r_port = yolox_preprocess(np.zeros((1280, 720, 3), dtype=np.uint8), (416, 416))
    assert t_port.shape == (1, 3, 416, 416)
    assert abs(r_port - (416 / 1280)) < 1e-4


def test_lan_ip_and_local_tls_cert():
    from backend.app.cameras.pairing import detect_lan_ip
    from backend.app.cameras.tls import ensure_local_tls_cert

    ip = detect_lan_ip()
    assert not ip.startswith("169.254.")
    assert not ip.startswith("172.23.") and not ip.startswith("172.26.")
    cert_path, key_path = ensure_local_tls_cert(ip)
    assert cert_path.exists() and key_path.exists()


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

    # Generate QR pairing session (verify HTTPS URL & not loopback/virtual NIC)
    pair = client.post("/api/pairing/create", json={"camera_name": "Phone Test"})
    assert pair.status_code == 200
    assert pair.json()["pairing_url"].startswith("https://")
    assert pair.json()["qr_data_url"].startswith("data:image/png;base64,")

    # Overlay palette & printable business report
    pal = client.get("/api/meta/overlay-palette")
    assert pal.status_code == 200 and pal.json()["person"] == "#3b82f6"
    rep = client.get("/api/reports/summary.html?days=7")
    assert rep.status_code == 200 and "Edge Vision — Store Operations Report" in rep.text

    # Simulate POS & analytics
    sim = client.post("/api/pos/simulate?count=3")
    assert sim.status_code == 200
    ana = client.get("/api/analytics/overview?days=7")
    assert ana.status_code == 200
    assert "kpis" in ana.json()

    # Clean up test camera
    client.delete(f"/api/cameras/{cam_id}")

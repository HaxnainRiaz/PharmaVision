# Edge Vision — Test Report

## Backend (`pytest backend/tests/test_core.py -v`)
Result: **7 passed, 0 failed** (1 warning: Starlette deprecation notice on `TestClient`).

- `test_profiles_and_hardware` — PASSED
- `test_security_helpers` — PASSED
- `test_bytetracker_stability` — PASSED
- `test_zone_geometry_and_crossing` — PASSED
- `test_calibration_homography` — PASSED
- `test_yolox_preprocess_shape` — PASSED
- `test_api_smoke_flow` — PASSED (health, camera CRUD, zone creation, QR pairing session, POS simulate, overview analytics)

## Dataset Validation (`scripts/dataset/`)
- `generate_synthetic_pharmacy.py --count 10` — Generated 10 images, 54 COCO bounding boxes.
- `validate_coco.py` — `valid: true`, 0 errors, splits `train: 7, val: 2, test: 1`.

## Frontend (`vitest run`)
Result: **3 passed, 0 failed** (`src/api.test.ts`).

## Not Yet Run / Hardware-Dependent
- Live physical RTSP/DVR/NVR stream soak test (requires CCTV hardware).
- Custom pharmacy model training & evaluation (requires labeled/real pharmacy dataset and GPU).
- Sustained 24-hour runtime benchmark on the target i5-7300U / 8 GB RAM laptop.

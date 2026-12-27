# Edge Vision — Test Report

## Backend (`pytest backend/tests/test_core.py -v`)
Result: **10 passed, 0 failed** (7.25s).

- `test_profiles_and_hardware` — PASSED
- `test_security_helpers` — PASSED
- `test_bytetracker_stability` — PASSED (confirms `min_hits_to_confirm=2` suppresses 1-frame glitches and retains track IDs through low-conf occlusion)
- `test_color_palette_and_false_person_guard` — PASSED (person=blue, phone=yellow, bottle/medicine=red, bag=purple; rejects tiny hand-sized person blob; class-aware NMS keeps overlapping phone & person)
- `test_portrait_and_landscape_letterbox` — PASSED (1280×720 & 720×1280 aspect ratios preserved)
- `test_lan_ip_and_local_tls_cert` — PASSED (excludes WSL/Hyper-V/APIPA adapters; generates valid local X.509 cert)
- `test_zone_geometry_and_crossing` — PASSED
- `test_calibration_homography` — PASSED
- `test_yolox_preprocess_shape` — PASSED
- `test_api_smoke_flow` — PASSED (health, camera CRUD, zone, HTTPS QR pairing, overlay palette, printable HTML/PDF report, POS simulate, analytics)

## Frontend (`vitest run` + `tsc -b && vite build`)
- Vitest: **3 passed, 0 failed** (`src/api.test.ts`)
- Production build: **0 errors** (`dist/assets/index-DxlRQyFZ.js`)

## Hardware / Data Blockers (Honest Status)
- **Physical mobile phone HTTPS pairing**: Server-side TLS cert, IP filtering, and `:8443` listener are implemented and unit-tested; end-to-end phone verification requires testing on your Wi-Fi phone.
- **Custom pharmacy model fine-tuning**: Dataset preparation and validation scripts exist; actual training of medicine boxes, blister packs, Pakistani banknotes, and cash drawers requires labeled external datasets and a GPU workstation.
- **Live RTSP/DVR/NVR cameras**: Requires physical CCTV stream URLs.

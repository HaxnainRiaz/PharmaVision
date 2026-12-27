# Edge Vision — Requirements Traceability Matrix

| Area | Requirement | Implementation | Status |
|---|---|---|---|
| Performance | Decoupled smooth preview vs AI FPS | `CameraWorker._capture_loop` (15 FPS) + `_infer_loop` (adaptive FPS) | Implemented & verified |
| Aspect / Zoom | Preserve native aspect ratio, no digital zoom | `object-fit: contain` CSS, 16:9 container, letterbox preprocessing (portrait/landscape tested) | Implemented & tested |
| Detection | Fix false person / hand / phone errors | Class-aware NMS, class-specific thresholds, `_box_sanity_ok`, ByteTrack `min_hits=2` | Implemented & tested |
| Color Overlays | Color-coded classes | Person=Blue, Phone=Yellow, Medicine/Bottle=Red, Bags=Purple, Cash=Green, Other=Cyan | Implemented & tested |
| Mobile QR | Offline HTTPS pairing + real LAN IP | Virtual/APIPA NIC exclusion, `cryptography` X.509 IP-SAN cert, `:8443` HTTPS server in `start.bat` | Implemented & tested (phone E2E needs user device) |
| Live Activity Log | Real-time readable log beside each camera | `track_observed` + zone events, filterable/clickable log panel under every live camera | Implemented |
| Video Playback | Play analyzed video with synced overlays | `/api/videos/jobs/{id}/media` (Range), `/tracks`, `VideoAnalyzerPlayer.tsx` | Implemented |
| 4K Video Speed | Avoid 1647ms/frame bottleneck & event spam | Downscale to `frame_substream_width`, deduplicate per track | Implemented |
| Reports | Printable/PDF + CSV business reports | `/api/reports/summary.html` + `/api/reports/events.csv` | Implemented & tested |
| Custom Fine-Tuning | Pharmacy-specific fine-tuned model | Dataset prep scripts + synthetic generator + COCO validator verified; **real GPU training still blocked by lack of labeled pharmacy dataset & GPU** | Scripts ready; training pending data/GPU |

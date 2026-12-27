# Edge Vision — Performance Report

Actual measured results running `scripts/optimization/benchmark_inference.py` on the current development host (`Windows-11-10.0.26300-SP0`, 12 logical CPUs, Python `3.12.10`).

> Note: Your target pharmacy laptop (`Intel Core i5-7300U`, 2C/4T, 8 GB RAM, Intel HD Graphics 620) will have higher per-frame latency than this 12-thread host. The `low_end.yaml` profile defaults to 2 threads, 416×416 input, motion-gated inference, and adaptive 0.5–2.0 FPS to leave CPU/RAM headroom for billing software. Re-run `benchmark_inference.py` on the target laptop to measure its exact figures.

## Measured YOLOX-Nano Benchmark (`yolox_nano.onnx`, 3.49 MB, 416×416, 30 runs)

| Engine | Threads | Avg (ms) | p50 (ms) | p95 (ms) | Min / Max (ms) | Effective FPS | Process RAM (MB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| OpenVINO (`CPU`) | 2 | 78.35 | 58.33 | 178.17 | 47.83 / 184.35 | 12.76 | 127.8 |
| OpenVINO (`CPU`) | 4 | 47.36 | 41.68 | 71.54 | 33.85 / 89.25 | 21.11 | 128.3 |
| ONNX Runtime (`CPU`) | 2 | 52.81 | 49.95 | 70.30 | 41.84 / 73.16 | 18.94 | 124.2 |
| ONNX Runtime (`CPU`) | 4 | 40.88 | 39.64 | 51.16 | 27.64 / 88.78 | 24.46 | 124.8 |

Raw JSON saved to `data/reports/benchmark_latest.json`.

## Key Observations
- Both **OpenVINO** and **ONNX Runtime** run YOLOX-Nano cleanly in ~124–128 MB RSS — well within an 8 GB RAM budget.
- On this host without OpenVINO IR/INT8 conversion yet, ONNX Runtime slightly outperformed raw ONNX-in-OpenVINO on both latency and p95 stability. Converting to OpenVINO IR FP16/INT8 via NNCF (`.venv-opt`) is the recommended next optimization step.
- Single shared `SharedInferenceEngine` prevents duplicating that ~125 MB per camera.

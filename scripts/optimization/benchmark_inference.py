"""Benchmark YOLOX-Nano inference latency, throughput, CPU, and RAM on this machine."""

from __future__ import annotations

import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
import psutil

BASE_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BASE_DIR))

from backend.app.vision.inference import OnnxRuntimeBackend, OpenVINOBackend, yolox_preprocess


def bench_backend(backend, model_path: Path, frame: np.ndarray, threads: int, warmup: int = 5, runs: int = 30) -> dict:
    proc = psutil.Process(os.getpid())
    ram_before = proc.memory_info().rss / (1024 * 1024)
    backend.load(model_path, (416, 416), threads, "CPU")
    tensor, _ = yolox_preprocess(frame, (416, 416))

    for _ in range(warmup):
        backend.infer(tensor)

    psutil.cpu_percent(interval=None)
    latencies = []
    t_start = time.perf_counter()
    for _ in range(runs):
        t0 = time.perf_counter()
        backend.infer(tensor)
        latencies.append((time.perf_counter() - t0) * 1000.0)
    total_s = time.perf_counter() - t_start
    cpu_pct = psutil.cpu_percent(interval=None)
    ram_after = proc.memory_info().rss / (1024 * 1024)

    arr = np.array(latencies)
    return {
        "engine": backend.engine_name,
        "threads": threads,
        "runs": runs,
        "avg_latency_ms": round(float(np.mean(arr)), 2),
        "p50_latency_ms": round(float(np.percentile(arr, 50)), 2),
        "p95_latency_ms": round(float(np.percentile(arr, 95)), 2),
        "min_latency_ms": round(float(np.min(arr)), 2),
        "max_latency_ms": round(float(np.max(arr)), 2),
        "effective_fps": round(runs / max(total_s, 1e-6), 2),
        "system_cpu_percent": round(cpu_pct, 1),
        "process_ram_mb": round(ram_after, 1),
        "ram_delta_mb": round(ram_after - ram_before, 1),
    }


def main() -> int:
    model_path = BASE_DIR / "models" / "weights" / "yolox_nano.onnx"
    if not model_path.exists():
        print("Model not found. Run scripts/download_models.py first.", file=sys.stderr)
        return 1

    rng = np.random.default_rng(42)
    frame = rng.integers(0, 255, size=(360, 640, 3), dtype=np.uint8)
    size_mb = round(model_path.stat().st_size / (1024 * 1024), 2)

    results = []
    for engine_cls in (OpenVINOBackend, OnnxRuntimeBackend):
        for threads in (2, 4):
            try:
                res = bench_backend(engine_cls(), model_path, frame, threads=threads)
                results.append(res)
                print(json.dumps(res))
            except Exception as exc:
                print(f"Benchmark failed for {engine_cls.engine_name} threads={threads}: {exc}")

    report = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "platform": platform.platform(),
        "logical_cpus": os.cpu_count(),
        "model": "yolox_nano.onnx",
        "model_size_mb": size_mb,
        "input_size": [416, 416],
        "results": results,
    }
    out_json = BASE_DIR / "data" / "reports" / "benchmark_latest.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved benchmark JSON to {out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

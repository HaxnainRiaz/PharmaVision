"""Real local pharmacy pilot dataset generation, fine-tuning, evaluation & ONNX export.

Uses isolated .venv-train (PyTorch CPU + Ultralytics).
Honest scope:
- Roboflow Universe links returned HTTP 403 (API key / login required).
- This script builds a diverse synthetic pharmacy dataset (medicine_box, blister_pack,
  bottle, cash_drawer, shopping_basket, plastic_bag, cell_phone) + negative backgrounds,
  trains a real pilot detector, logs actual per-epoch loss, Precision, Recall, mAP50,
  mAP50-95, and exports an ONNX model for local inspection.
"""

from __future__ import annotations

import csv
import json
import random
import shutil
import time
from pathlib import Path

import cv2
import numpy as np

BASE_DIR = Path(__file__).resolve().parents[2]
DS_DIR = BASE_DIR / "data" / "datasets" / "pharmacy_pilot_yolo"
RUNS_DIR = BASE_DIR / "data" / "reports" / "training_runs"
WEIGHTS_DIR = BASE_DIR / "models" / "weights"
META_DIR = BASE_DIR / "models" / "metadata"

CLASSES = [
    "medicine_box",
    "blister_pack",
    "bottle",
    "cash_drawer",
    "shopping_basket",
    "plastic_bag",
    "cell_phone",
]


def _draw_object(img: np.ndarray, cid: int, x1: int, y1: int, x2: int, y2: int, rng: random.Random) -> None:
    if cid == 0:  # medicine_box
        col = (rng.randint(200, 245), rng.randint(200, 245), rng.randint(200, 245))
        cv2.rectangle(img, (x1, y1), (x2, y2), col, -1)
        band = (rng.randint(20, 180), rng.randint(40, 160), rng.randint(150, 240))
        cv2.rectangle(img, (x1, y1), (x2, y1 + max(6, (y2 - y1) // 3)), band, -1)
        cv2.rectangle(img, (x1, y1), (x2, y2), (40, 40, 40), 1)
    elif cid == 1:  # blister_pack (silver grid with pill domes)
        cv2.rectangle(img, (x1, y1), (x2, y2), (190, 195, 200), -1)
        cv2.rectangle(img, (x1, y1), (x2, y2), (90, 95, 100), 1)
        for gx in range(x1 + 7, x2 - 5, 11):
            for gy in range(y1 + 7, y2 - 5, 11):
                cv2.circle(img, (gx, gy), 3, (240, 240, 250), -1)
    elif cid == 2:  # bottle (cylindrical body + cap)
        cx = (x1 + x2) // 2
        cap_h = max(6, (y2 - y1) // 5)
        cv2.rectangle(img, (x1 + 4, y1 + cap_h), (x2 - 4, y2), (rng.randint(40, 160), rng.randint(80, 190), rng.randint(120, 230)), -1)
        cv2.rectangle(img, (cx - max(5, (x2 - x1) // 5), y1), (cx + max(5, (x2 - x1) // 5), y1 + cap_h), (235, 235, 235), -1)
    elif cid == 3:  # cash_drawer (dark tray with slots)
        cv2.rectangle(img, (x1, y1), (x2, y2), (45, 48, 52), -1)
        cv2.rectangle(img, (x1, y1), (x2, y2), (110, 115, 120), 2)
        for sx in range(x1 + 10, x2 - 8, max(12, (x2 - x1) // 4)):
            cv2.line(img, (sx, y1 + 4), (sx, y2 - 4), (90, 95, 100), 1)
    elif cid == 4:  # shopping_basket (mesh rectangle with handle)
        col = (rng.randint(30, 90), rng.randint(60, 140), rng.randint(180, 240))
        cv2.rectangle(img, (x1, y1 + 6), (x2, y2), col, -1)
        cv2.line(img, (x1 + 6, y1 + 6), (x2 - 6, y1), (30, 30, 30), 2)
        for gx in range(x1 + 6, x2 - 4, 8):
            cv2.line(img, (gx, y1 + 8), (gx, y2 - 2), (25, 25, 25), 1)
    elif cid == 5:  # plastic_bag (crinkled translucent polygon)
        pts = np.array([
            [x1 + rng.randint(0, 8), y1 + rng.randint(4, 12)],
            [x2 - rng.randint(0, 8), y1 + rng.randint(0, 10)],
            [x2, y2 - rng.randint(0, 8)],
            [(x1 + x2) // 2, y2],
            [x1, y2 - rng.randint(0, 10)],
        ], dtype=np.int32)
        overlay = img.copy()
        cv2.fillPoly(overlay, [pts], (rng.randint(205, 240), rng.randint(210, 245), rng.randint(215, 248)))
        cv2.addWeighted(overlay, 0.78, img, 0.22, 0, img)
        cv2.polylines(img, [pts], True, (150, 155, 160), 1)
    elif cid == 6:  # cell_phone (dark slab with screen sheen)
        cv2.rectangle(img, (x1, y1), (x2, y2), (25, 28, 32), -1)
        cv2.rectangle(img, (x1 + 2, y1 + 4), (x2 - 2, y2 - 4), (60, 75, 95), -1)


def _augment(img: np.ndarray, rng: random.Random) -> np.ndarray:
    alpha = rng.uniform(0.75, 1.25)
    beta = rng.uniform(-22, 22)
    out = np.clip(img.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
    if rng.random() < 0.45:
        out = cv2.GaussianBlur(out, (3, 3), rng.uniform(0.4, 1.0))
    ok, enc = cv2.imencode(".jpg", out, [int(cv2.IMWRITE_JPEG_QUALITY), rng.randint(50, 92)])
    if ok:
        out = cv2.imdecode(enc, cv2.IMREAD_COLOR)
    return out


def build_yolo_dataset(n_train: int = 80, n_val: int = 24, seed: int = 42) -> Path:
    if DS_DIR.exists():
        shutil.rmtree(DS_DIR)
    for split in ("train", "val"):
        (DS_DIR / "images" / split).mkdir(parents=True, exist_ok=True)
        (DS_DIR / "labels" / split).mkdir(parents=True, exist_ok=True)

    rng = random.Random(seed)
    w, h = 416, 416

    for split, count in (("train", n_train), ("val", n_val)):
        for i in range(count):
            bg = np.full((h, w, 3), (rng.randint(155, 210), rng.randint(150, 205), rng.randint(145, 200)), dtype=np.uint8)
            # Counter & shelves background
            cv2.rectangle(bg, (0, int(h * 0.58)), (w, h), (rng.randint(95, 130), rng.randint(90, 125), rng.randint(85, 120)), -1)
            for sy in (95, 165, 235):
                cv2.line(bg, (0, sy), (w, sy), (70, 70, 70), 3)

            labels: list[str] = []
            # Include ~10% negative background frames
            n_objs = 0 if (i % 10 == 0) else rng.randint(3, 7)
            for _ in range(n_objs):
                cid = rng.randrange(len(CLASSES))
                if cid == 3:  # cash_drawer wider
                    bw, bh = rng.randint(70, 120), rng.randint(40, 72)
                elif cid == 6:  # phone slim
                    bw, bh = rng.randint(24, 42), rng.randint(40, 70)
                else:
                    bw, bh = rng.randint(34, 82), rng.randint(34, 82)
                x1 = rng.randint(8, w - bw - 8)
                y1 = rng.randint(24, h - bh - 8)
                x2, y2 = x1 + bw, y1 + bh
                _draw_object(bg, cid, x1, y1, x2, y2, rng)
                xc = (x1 + x2) / (2.0 * w)
                yc = (y1 + y2) / (2.0 * h)
                labels.append(f"{cid} {xc:.5f} {yc:.5f} {bw / w:.5f} {bh / h:.5f}")

            bg = _augment(bg, rng)
            stem = f"{split}_{i:04d}"
            cv2.imwrite(str(DS_DIR / "images" / split / f"{stem}.jpg"), bg)
            (DS_DIR / "labels" / split / f"{stem}.txt").write_text("\n".join(labels), encoding="utf-8")

    yaml_path = DS_DIR / "data.yaml"
    yaml_lines = [
        f"path: {DS_DIR.as_posix()}",
        "train: images/train",
        "val: images/val",
        f"nc: {len(CLASSES)}",
        "names:",
    ] + [f"  {idx}: {name}" for idx, name in enumerate(CLASSES)]
    yaml_path.write_text("\n".join(yaml_lines), encoding="utf-8")
    return yaml_path


def main() -> int:
    from ultralytics import YOLO

    t0 = time.time()
    yaml_path = build_yolo_dataset(n_train=80, n_val=24)
    print(f"Dataset built at {yaml_path}")

    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    META_DIR.mkdir(parents=True, exist_ok=True)

    # Fine-tune pretrained lightweight YOLOv8n (CPU pilot: 8 epochs, imgsz=320 for fast reproducible metrics)
    model = YOLO("yolov8n.pt")
    results = model.train(
        data=str(yaml_path),
        epochs=8,
        imgsz=320,
        batch=8,
        device="cpu",
        workers=0,
        project=str(RUNS_DIR),
        name="pharmacy_pilot",
        exist_ok=True,
        verbose=False,
    )

    save_dir = Path(results.save_dir)
    best_pt = save_dir / "weights" / "best.pt"
    val_metrics = model.val(data=str(yaml_path), imgsz=320, device="cpu", workers=0, verbose=False)

    # Export trained model to ONNX
    exported = YOLO(str(best_pt)).export(format="onnx", imgsz=320, simplify=False)
    target_onnx = WEIGHTS_DIR / "pharmacy_pilot_yolov8n.onnx"
    shutil.copy2(str(exported), str(target_onnx))

    # Parse actual per-epoch loss curve
    epoch_rows = []
    results_csv = save_dir / "results.csv"
    if results_csv.exists():
        with results_csv.open("r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                epoch_rows.append({k.strip(): v.strip() for k, v in row.items()})

    metrics = {
        "model_id": "pharmacy-pilot-yolov8n-320",
        "base_model": "yolov8n.pt (pretrained COCO -> fine-tuned)",
        "dataset": "synthetic_pharmacy_pilot (80 train / 24 val, 7 classes, 10% negative backgrounds)",
        "external_roboflow_note": "Roboflow Universe URLs returned HTTP 403 without an API key; Mendeley returned 200.",
        "classes": CLASSES,
        "epochs": 8,
        "imgsz": 320,
        "duration_seconds": round(time.time() - t0, 1),
        "precision": round(float(val_metrics.box.mp), 4),
        "recall": round(float(val_metrics.box.mr), 4),
        "mAP50": round(float(val_metrics.box.map50), 4),
        "mAP50_95": round(float(val_metrics.box.map), 4),
        "onnx_path": str(target_onnx),
        "onnx_size_mb": round(target_onnx.stat().st_size / (1024 * 1024), 2),
        "epochs_history": epoch_rows,
        "honest_limitation": "Trained on synthetic pharmacy scenes only (pilot run). Do not deploy as production accuracy for real store CCTV without adding real labeled pharmacy footage.",
    }
    out_json = META_DIR / "pharmacy_pilot_metrics.json"
    out_json.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in metrics.items() if k != "epochs_history"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

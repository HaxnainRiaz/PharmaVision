"""Train the secondary specialist detector (pill, knife, pistol, wallet, banknote, card).

Designed to run on a GPU (Colab/Kaggle/RTX) with full 50-100 epochs, or CPU pilot test.
Exports best checkpoint to ONNX and saves per-class Precision, Recall, mAP50, mAP50-95,
and Ultralytics confusion matrix PNG/SVG.
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]
DATA_YAML = BASE_DIR / "data" / "datasets" / "edgevision_secondary_v2" / "data.yaml"
RUNS_DIR = BASE_DIR / "data" / "reports" / "training_runs"
WEIGHTS_DIR = BASE_DIR / "models" / "weights"
META_DIR = BASE_DIR / "models" / "metadata"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="yolov8n.pt")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default="0", help="Use '0' for GPU or 'cpu' for CPU pilot")
    args = ap.parse_args()

    from ultralytics import YOLO

    t0 = time.time()
    model = YOLO(args.model)
    results = model.train(
        data=str(DATA_YAML),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        project=str(RUNS_DIR),
        name="secondary_v2",
        exist_ok=True,
        plots=True,
    )
    save_dir = Path(results.save_dir)
    best_pt = save_dir / "weights" / "best.pt"
    val_res = model.val(data=str(DATA_YAML), imgsz=args.imgsz, device=args.device, plots=True)

    exported = YOLO(str(best_pt)).export(format="onnx", imgsz=args.imgsz, simplify=False)
    dst_onnx = WEIGHTS_DIR / "secondary_v2_yolov8.onnx"
    shutil.copy2(str(exported), str(dst_onnx))

    per_class = {}
    names = val_res.names
    for i, cid in enumerate(val_res.box.ap_class_index):
        per_class[names[int(cid)]] = {
            "precision": round(float(val_res.box.p[i]), 4),
            "recall": round(float(val_res.box.r[i]), 4),
            "mAP50": round(float(val_res.box.ap50[i]), 4),
            "mAP50_95": round(float(val_res.box.ap[i]), 4),
        }

    metrics = {
        "model_id": "secondary-v2-specialist",
        "base_model": args.model,
        "dataset": str(DATA_YAML),
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "device": args.device,
        "duration_seconds": round(time.time() - t0, 1),
        "overall": {
            "precision": round(float(val_res.box.mp), 4),
            "recall": round(float(val_res.box.mr), 4),
            "mAP50": round(float(val_res.box.map50), 4),
            "mAP50_95": round(float(val_res.box.map), 4),
        },
        "per_class": per_class,
        "confusion_matrix_path": str(save_dir / "confusion_matrix.png"),
        "onnx_path": str(dst_onnx),
    }
    (META_DIR / "secondary_v2_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

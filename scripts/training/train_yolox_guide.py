"""Guide & config generator for custom YOLOX-Nano fine-tuning in isolated .venv-train.

NOTE: Training is NOT run automatically on the i5-7300U CPU laptop. Use a GPU workstation
or notebook, then export the fine-tuned weights back to models/weights/ as ONNX/OpenVINO.
"""

from __future__ import annotations

import json
from pathlib import Path

CONFIG = {
    "base_model": "yolox_nano",
    "pretrained_weights": "models/weights/yolox_nano.onnx",
    "input_size": [416, 416],
    "num_classes": 5,
    "classes": ["medicine_box", "blister_pack", "bottle", "cash_drawer", "shopping_basket"],
    "epochs": 60,
    "batch_size": 16,
    "learning_rate": 0.001,
    "dataset_manifest": "data/datasets/synthetic_pharmacy/annotations_coco.json",
    "status": "not_yet_trained",
    "export_format": "onnx",
}


if __name__ == "__main__":
    out = Path("configs/training_yolox_pharmacy.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(CONFIG, indent=2), encoding="utf-8")
    print(f"Wrote training config template to {out}")

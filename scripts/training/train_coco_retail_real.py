"""Fine-tune YOLOv8n on REAL COCO128 photographs filtered to retail/pharmacy-relevant classes.

Unlike the synthetic pilot, every training and validation image in this run is a real-world
photograph from COCO 2017 with human-verified bounding box annotations.
"""

from __future__ import annotations

import json
import random
import shutil
import time
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]
SRC_DIR = BASE_DIR / "data" / "datasets" / "coco128"
OUT_DS = BASE_DIR / "data" / "datasets" / "coco_retail_real"
RUNS_DIR = BASE_DIR / "data" / "reports" / "training_runs"
WEIGHTS_DIR = BASE_DIR / "models" / "weights"
META_DIR = BASE_DIR / "models" / "metadata"

# Mapping from COCO 80 class IDs to our compact retail/pharmacy taxonomy
COCO_TO_RETAIL: dict[int, tuple[int, str]] = {
    0: (0, "person"),
    24: (1, "backpack"),
    26: (2, "handbag"),
    28: (3, "suitcase"),
    39: (4, "bottle"),
    41: (5, "cup"),
    43: (6, "knife"),
    45: (7, "bowl"),
    56: (8, "chair"),
    63: (9, "laptop"),
    67: (10, "cell_phone"),
    73: (11, "book"),
    76: (12, "scissors"),
}
CLASS_NAMES = [name for _, name in sorted(COCO_TO_RETAIL.values(), key=lambda x: x[0])]


def prepare_real_split(seed: int = 42, val_ratio: float = 0.2) -> tuple[Path, dict]:
    if OUT_DS.exists():
        shutil.rmtree(OUT_DS)
    for split in ("train", "val"):
        (OUT_DS / "images" / split).mkdir(parents=True, exist_ok=True)
        (OUT_DS / "labels" / split).mkdir(parents=True, exist_ok=True)

    src_imgs = sorted((SRC_DIR / "images" / "train2017").glob("*.jpg"))
    src_lbls = SRC_DIR / "labels" / "train2017"

    kept: list[tuple[Path, list[str]]] = []
    class_counts: dict[str, int] = {n: 0 for n in CLASS_NAMES}

    for img_path in src_imgs:
        lbl_path = src_lbls / f"{img_path.stem}.txt"
        if not lbl_path.exists():
            continue
        remapped_lines: list[str] = []
        for line in lbl_path.read_text(encoding="utf-8").splitlines():
            parts = line.strip().split()
            if len(parts) != 5:
                continue
            orig_cid = int(parts[0])
            if orig_cid in COCO_TO_RETAIL:
                new_cid, cname = COCO_TO_RETAIL[orig_cid]
                remapped_lines.append(f"{new_cid} {' '.join(parts[1:])}")
                class_counts[cname] += 1
        # Keep images with relevant objects plus ~15% negative background images
        if remapped_lines or (hash(img_path.stem) % 7 == 0):
            kept.append((img_path, remapped_lines))

    rng = random.Random(seed)
    rng.shuffle(kept)
    n_val = max(10, int(len(kept) * val_ratio))
    val_items = kept[:n_val]
    train_items = kept[n_val:]

    for split, items in (("train", train_items), ("val", val_items)):
        for img_path, lines in items:
            shutil.copy2(img_path, OUT_DS / "images" / split / img_path.name)
            (OUT_DS / "labels" / split / f"{img_path.stem}.txt").write_text("\n".join(lines), encoding="utf-8")

    yaml_path = OUT_DS / "data.yaml"
    yaml_lines = [
        f"path: {OUT_DS.as_posix()}",
        "train: images/train",
        "val: images/val",
        f"nc: {len(CLASS_NAMES)}",
        "names:",
    ] + [f"  {i}: {n}" for i, n in enumerate(CLASS_NAMES)]
    yaml_path.write_text("\n".join(yaml_lines), encoding="utf-8")

    stats = {
        "source": "COCO128 (real-world COCO 2017 photographs)",
        "total_images": len(kept),
        "train_images": len(train_items),
        "val_images": len(val_items),
        "class_instances": class_counts,
    }
    return yaml_path, stats


def main() -> int:
    from ultralytics import YOLO

    t0 = time.time()
    yaml_path, stats = prepare_real_split()
    print("Prepared real COCO retail dataset:", json.dumps(stats, indent=2), flush=True)

    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    META_DIR.mkdir(parents=True, exist_ok=True)

    model = YOLO("yolov8n.pt")
    results = model.train(
        data=str(yaml_path),
        epochs=10,
        imgsz=320,
        batch=8,
        device="cpu",
        workers=0,
        project=str(RUNS_DIR),
        name="coco_retail_real",
        exist_ok=True,
        verbose=False,
    )

    save_dir = Path(results.save_dir)
    best_pt = save_dir / "weights" / "best.pt"
    val_metrics = model.val(data=str(yaml_path), imgsz=320, device="cpu", workers=0, verbose=False)

    exported = YOLO(str(best_pt)).export(format="onnx", imgsz=320, simplify=False)
    target_onnx = WEIGHTS_DIR / "coco_retail_real_yolov8n.onnx"
    shutil.copy2(str(exported), str(target_onnx))

    metrics = {
        "model_id": "coco-retail-real-yolov8n-320",
        "base_model": "yolov8n.pt (pretrained COCO -> fine-tuned on real COCO retail subset)",
        "dataset": f"COCO128 real photos ({stats['train_images']} train / {stats['val_images']} val, 13 retail classes)",
        "dataset_type": "real_world_photographs",
        "classes": CLASS_NAMES,
        "class_instances": stats["class_instances"],
        "epochs": 10,
        "imgsz": 320,
        "duration_seconds": round(time.time() - t0, 1),
        "precision": round(float(val_metrics.box.mp), 4),
        "recall": round(float(val_metrics.box.mr), 4),
        "mAP50": round(float(val_metrics.box.map50), 4),
        "mAP50_95": round(float(val_metrics.box.map), 4),
        "onnx_path": str(target_onnx),
        "onnx_size_mb": round(target_onnx.stat().st_size / (1024 * 1024), 2),
        "honest_limitation": "Real-world COCO retail subset only (no Roboflow pharmacy boxes/blister packs/Pakistani notes yet because Roboflow returned 403 without an API key and Mendeley file downloads returned 403).",
    }
    (META_DIR / "coco_retail_real_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

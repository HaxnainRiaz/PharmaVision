"""Generate synthetic pharmacy counter/shelf scenes with exact COCO bounding boxes & CCTV augmentations."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import cv2
import numpy as np

CLASSES = [
    {"id": 1, "name": "medicine_box"},
    {"id": 2, "name": "blister_pack"},
    {"id": 3, "name": "bottle"},
    {"id": 4, "name": "cash_drawer"},
    {"id": 5, "name": "shopping_basket"},
]


def apply_cctv_augmentations(img: np.ndarray, rng: random.Random) -> np.ndarray:
    out = img.copy()
    # Brightness / contrast jitter
    alpha = rng.uniform(0.75, 1.25)
    beta = rng.uniform(-22, 22)
    out = np.clip(out.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
    # Slight blur
    if rng.random() < 0.5:
        out = cv2.GaussianBlur(out, (3, 3), rng.uniform(0.4, 1.1))
    # JPEG compression artifacts
    q = rng.randint(45, 90)
    ok, enc = cv2.imencode(".jpg", out, [int(cv2.IMWRITE_JPEG_QUALITY), q])
    if ok:
        out = cv2.imdecode(enc, cv2.IMREAD_COLOR)
    return out


def generate_dataset(output_dir: Path, num_images: int = 20, seed: int = 42) -> dict:
    rng = random.Random(seed)
    images_dir = output_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    coco = {"images": [], "annotations": [], "categories": CLASSES}
    ann_id = 1
    w, h = 640, 360

    for i in range(1, num_images + 1):
        img = np.full((h, w, 3), (rng.randint(185, 220), rng.randint(185, 220), rng.randint(180, 215)), dtype=np.uint8)
        # Draw counter band
        cv2.rectangle(img, (0, 210), (w, h), (130, 120, 110), -1)
        # Shelf lines
        for sy in (75, 140, 195):
            cv2.line(img, (0, sy), (w, sy), (80, 80, 80), 3)

        fname = f"synth_{i:04d}.jpg"
        coco["images"].append({"id": i, "file_name": fname, "width": w, "height": h})

        n_objs = rng.randint(3, 8)
        for _ in range(n_objs):
            cls = rng.choice(CLASSES)
            bw = rng.randint(35, 95)
            bh = rng.randint(25, 75)
            x1 = rng.randint(10, w - bw - 10)
            y1 = rng.randint(30, h - bh - 10)
            x2, y2 = x1 + bw, y1 + bh
            color = (rng.randint(40, 230), rng.randint(40, 230), rng.randint(40, 230))
            cv2.rectangle(img, (x1, y1), (x2, y2), color, -1)
            cv2.rectangle(img, (x1, y1), (x2, y2), (30, 30, 30), 2)
            if cls["name"] == "blister_pack":
                for gx in range(x1 + 8, x2 - 6, 12):
                    for gy in range(y1 + 8, y2 - 6, 12):
                        cv2.circle(img, (gx, gy), 3, (240, 240, 240), -1)
            cv2.putText(img, cls["name"][:5], (x1 + 4, y1 + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1)

            coco["annotations"].append({
                "id": ann_id,
                "image_id": i,
                "category_id": cls["id"],
                "bbox": [x1, y1, bw, bh],
                "area": bw * bh,
                "iscrowd": 0,
            })
            ann_id += 1

        img = apply_cctv_augmentations(img, rng)
        cv2.imwrite(str(images_dir / fname), img)

    ann_path = output_dir / "annotations_coco.json"
    ann_path.write_text(json.dumps(coco, indent=2), encoding="utf-8")
    return {"images": num_images, "annotations": ann_id - 1, "annotations_file": str(ann_path)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/datasets/synthetic_pharmacy")
    ap.add_argument("--count", type=int, default=20)
    args = ap.parse_args()
    res = generate_dataset(Path(args.out), num_images=args.count)
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

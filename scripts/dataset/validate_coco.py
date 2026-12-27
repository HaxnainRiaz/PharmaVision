"""Validate COCO annotation JSON integrity and create deterministic train/val/test splits."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path


def validate_and_split(coco_path: Path, seed: int = 42, train_ratio: float = 0.7, val_ratio: float = 0.2) -> dict:
    data = json.loads(coco_path.read_text(encoding="utf-8"))
    images = data.get("images", [])
    anns = data.get("annotations", [])
    cats = data.get("categories", [])

    img_map = {im["id"]: im for im in images}
    cat_ids = {c["id"] for c in cats}
    errors = []
    for a in anns:
        im = img_map.get(a["image_id"])
        if not im:
            errors.append(f"Ann {a['id']} references missing image {a['image_id']}")
            continue
        if a["category_id"] not in cat_ids:
            errors.append(f"Ann {a['id']} references missing category {a['category_id']}")
        x, y, w, h = a["bbox"]
        if w <= 0 or h <= 0 or x < 0 or y < 0 or x + w > im["width"] + 1 or y + h > im["height"] + 1:
            errors.append(f"Ann {a['id']} invalid bbox {a['bbox']} for {im['width']}x{im['height']}")

    rng = random.Random(seed)
    shuffled = list(images)
    rng.shuffle(shuffled)
    n = len(shuffled)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)
    splits = {
        "train": [im["id"] for im in shuffled[:n_train]],
        "val": [im["id"] for im in shuffled[n_train : n_train + n_val]],
        "test": [im["id"] for im in shuffled[n_train + n_val :]],
    }
    out = {
        "valid": len(errors) == 0,
        "images": len(images),
        "annotations": len(anns),
        "categories": len(cats),
        "errors": errors[:20],
        "split_counts": {k: len(v) for k, v in splits.items()},
    }
    (coco_path.parent / "splits.json").write_text(json.dumps(splits, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("coco_json", type=Path)
    args = ap.parse_args()
    print(json.dumps(validate_and_split(args.coco_json), indent=2))

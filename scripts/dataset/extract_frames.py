"""Extract non-duplicate frames from consent-based mock store recordings for annotation."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np


def extract(video_path: Path, out_dir: Path, every_seconds: float = 1.5, min_diff: float = 4.0) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    step = max(1, int(round(fps * every_seconds)))
    idx = 0
    saved = 0
    prev_gray = None
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % step == 0:
            gray = cv2.cvtColor(cv2.resize(frame, (160, 90)), cv2.COLOR_BGR2GRAY)
            if prev_gray is None or float(np.mean(cv2.absdiff(prev_gray, gray))) >= min_diff:
                cv2.imwrite(str(out_dir / f"{video_path.stem}_{saved:05d}.jpg"), frame)
                prev_gray = gray
                saved += 1
        idx += 1
    cap.release()
    return saved


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("video", type=Path)
    ap.add_argument("--out", type=Path, default=Path("data/datasets/extracted_frames"))
    ap.add_argument("--every", type=float, default=1.5)
    args = ap.parse_args()
    n = extract(args.video, args.out, args.every)
    print(f"Extracted {n} frames to {args.out}")

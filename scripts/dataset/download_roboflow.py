"""Download Roboflow Universe pharmacy/retail datasets using a user-supplied ROBOFLOW_API_KEY.

Note: Roboflow Universe returns HTTP 403 for unauthenticated automated downloads.
Set environment variable ROBOFLOW_API_KEY and install `roboflow` in .venv-train to fetch them.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

DATASETS = [
    ("medicine-packages-ocr", "medicine-packages-2-zoyqb", 1, "medicine_packages_2"),
    ("blisterpackages2", "testing-detection-pills", 1, "blister_packages"),
    ("workspace-dcju6", "medicine-box-detection-25jxw", 1, "medicine_box_detection"),
    ("littlefish-qbbgg", "medicine-bottle-bdfhz", 1, "medicine_bottle"),
    ("notes-uadgu", "pakistani-notes-detector", 1, "pakistani_notes"),
    ("inzhprak", "cash-drawer-ytxdi", 1, "cash_drawer"),
    ("receipts-r6do1", "receipts-am6k8", 1, "receipts"),
    ("cacique", "retail-interaction-signals-clean", 1, "retail_interaction_signals"),
]


def main() -> int:
    api_key = os.environ.get("ROBOFLOW_API_KEY", "").strip()
    if not api_key:
        print("ROBOFLOW_API_KEY is not set. Export it and re-run this script.", file=sys.stderr)
        print("Example (PowerShell): $env:ROBOFLOW_API_KEY='your_key'; .\\.venv-train\\Scripts\\python.exe scripts\\dataset\\download_roboflow.py", file=sys.stderr)
        return 1

    try:
        from roboflow import Roboflow
    except ImportError:
        print("Install roboflow first: .\\.venv-train\\Scripts\\python.exe -m pip install roboflow", file=sys.stderr)
        return 1

    out_root = Path("data/datasets/roboflow")
    out_root.mkdir(parents=True, exist_ok=True)
    rf = Roboflow(api_key=api_key)

    for ws, proj_slug, version, local_name in DATASETS:
        print(f"Downloading {ws}/{proj_slug} v{version} -> {out_root / local_name} ...")
        try:
            proj = rf.workspace(ws).project(proj_slug)
            proj.version(version).download("yolov8", location=str(out_root / local_name))
        except Exception as exc:
            print(f"  WARN failed for {ws}/{proj_slug}: {exc}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

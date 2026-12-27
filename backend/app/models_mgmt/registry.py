"""Model registry metadata management and SHA-256 verification."""

from __future__ import annotations

import hashlib
import json
from typing import Any

from backend.app.core.config import METADATA_DIR, WEIGHTS_DIR
from backend.app.vision.coco_classes import CUSTOM_PHARMACY_CLASSES, RETAIL_SUPPORTED_COCO_CLASSES

REGISTRY_PATH = METADATA_DIR / "registry.json"


def compute_sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def load_registry() -> dict[str, Any]:
    data: dict[str, Any] = {"models": []}
    if REGISTRY_PATH.exists():
        try:
            data = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
        except Exception:
            data = {"models": []}

    for m in data.get("models", []):
        fname = m.get("filename")
        fpath = WEIGHTS_DIR / fname if fname else None
        exists = bool(fpath and fpath.exists())
        m["downloaded"] = exists
        m["file_size_mb"] = round(fpath.stat().st_size / (1024 * 1024), 2) if exists else None
        if exists and m.get("sha256"):
            try:
                m["checksum_verified"] = compute_sha256(fpath).lower() == str(m["sha256"]).lower()
            except Exception:
                m["checksum_verified"] = False
        else:
            m["checksum_verified"] = None

    data["supported_coco_classes"] = sorted(RETAIL_SUPPORTED_COCO_CLASSES)
    data["custom_pharmacy_classes"] = CUSTOM_PHARMACY_CLASSES

    pilot_metrics_path = METADATA_DIR / "pharmacy_pilot_metrics.json"
    if pilot_metrics_path.exists():
        try:
            pilot = json.loads(pilot_metrics_path.read_text(encoding="utf-8"))
            data["training_runs"] = [pilot]
        except Exception:
            data["training_runs"] = []
    else:
        data["training_runs"] = []
    return data

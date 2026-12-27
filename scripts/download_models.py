"""Download official pretrained YOLOX-Nano ONNX weights and record metadata + SHA-256."""

from __future__ import annotations

import hashlib
import json
import sys
import urllib.request
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
WEIGHTS_DIR = BASE_DIR / "models" / "weights"
METADATA_DIR = BASE_DIR / "models" / "metadata"
REGISTRY_PATH = METADATA_DIR / "registry.json"

YOLOX_NANO_URL = "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_nano.onnx"
YOLOX_NANO_FILE = WEIGHTS_DIR / "yolox_nano.onnx"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    METADATA_DIR.mkdir(parents=True, exist_ok=True)

    if not YOLOX_NANO_FILE.exists() or YOLOX_NANO_FILE.stat().st_size < 100_000:
        print(f"Downloading YOLOX-Nano from {YOLOX_NANO_URL} ...")
        try:
            urllib.request.urlretrieve(YOLOX_NANO_URL, str(YOLOX_NANO_FILE))
        except Exception as exc:
            print(f"ERROR downloading model: {exc}", file=sys.stderr)
            return 1
    else:
        print(f"Reusing existing {YOLOX_NANO_FILE}")

    digest = sha256_file(YOLOX_NANO_FILE)
    size_mb = round(YOLOX_NANO_FILE.stat().st_size / (1024 * 1024), 2)

    registry = {
        "schema_version": "1.0",
        "models": [
            {
                "id": "yolox-nano-416",
                "name": "YOLOX-Nano (COCO 80)",
                "filename": "yolox_nano.onnx",
                "format": "onnx",
                "input_size": [416, 416],
                "version": "0.1.1rc0",
                "license": "Apache-2.0",
                "source_url": YOLOX_NANO_URL,
                "sha256": digest,
                "size_mb": size_mb,
                "status": "baseline_verified_pending_bench",
                "custom_pharmacy_trained": False,
                "notes": "Official pretrained COCO weights. Does NOT natively include medicine boxes, blister packs, cash drawers, or currency.",
            },
            {
                "id": "nanodet-plus-m-416",
                "name": "NanoDet-Plus-m (Optional Benchmark)",
                "filename": "nanodet_plus_m_416.onnx",
                "format": "onnx",
                "input_size": [416, 416],
                "version": "1.0.0",
                "license": "Apache-2.0",
                "source_url": "https://github.com/RangiLyu/nanodet",
                "sha256": None,
                "size_mb": None,
                "status": "optional_not_downloaded",
                "custom_pharmacy_trained": False,
                "notes": "Optional comparison detector for future benchmarking.",
            },
        ],
    }
    REGISTRY_PATH.write_text(json.dumps(registry, indent=2), encoding="utf-8")
    print(f"OK: yolox_nano.onnx ({size_mb} MB) SHA256={digest}")
    print(f"Registry saved to {REGISTRY_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

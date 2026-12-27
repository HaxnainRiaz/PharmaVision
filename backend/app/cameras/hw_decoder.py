"""Check hardware-accelerated video decoder availability (FFmpeg/OpenCV) and log actual decoder."""

from __future__ import annotations

import logging
import subprocess
from typing import Any

logger = logging.getLogger(__name__)


def detect_hw_decoders() -> dict[str, Any]:
    """Probe FFmpeg hwaccels and report what this host actually supports."""
    available: list[str] = []
    try:
        out = subprocess.check_output(["ffmpeg", "-hide_banner", "-hwaccels"], text=True, timeout=5)
        for line in out.splitlines():
            s = line.strip().lower()
            if s and not s.startswith("hardware"):
                available.append(s)
    except Exception as exc:
        logger.warning("Could not query ffmpeg -hwaccels: %s", exc)

    preferred = "software"
    for candidate in ("d3d11va", "qsv", "dxva2", "vaapi", "cuda"):
        if candidate in available:
            preferred = candidate
            break

    return {
        "available_hwaccels": available,
        "selected_decoder": preferred,
        "fallback": "software (libopenh264 / h264 CPU)",
    }

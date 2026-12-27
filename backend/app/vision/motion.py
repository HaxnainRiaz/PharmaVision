"""Lightweight motion gating to skip AI inference on static CCTV frames."""

from __future__ import annotations

import cv2
import numpy as np


class MotionGate:
    """Computes fraction of changed pixels on a tiny grayscale thumbnail."""

    def __init__(self, threshold: float = 0.015, blur_ksize: int = 9) -> None:
        self.threshold = threshold
        self.blur_ksize = blur_ksize
        self._prev_gray: np.ndarray | None = None

    def reset(self) -> None:
        self._prev_gray = None

    def has_motion(self, frame: np.ndarray) -> tuple[bool, float]:
        small = cv2.resize(frame, (160, 90), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (self.blur_ksize, self.blur_ksize), 0)
        if self._prev_gray is None:
            self._prev_gray = gray
            return True, 1.0
        diff = cv2.absdiff(self._prev_gray, gray)
        _, mask = cv2.threshold(diff, 22, 255, cv2.THRESH_BINARY)
        ratio = float(np.count_nonzero(mask)) / float(mask.size)
        self._prev_gray = gray
        return ratio >= self.threshold, ratio

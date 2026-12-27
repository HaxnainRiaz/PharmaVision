"""Lightweight shared pose estimator (yolov8n-pose.onnx) for wrists, hips/pockets & mouth.

Uses the same OpenVINO -> ONNX Runtime hardware-independent pattern as SharedInferenceEngine.
Output layout for Ultralytics YOLOv8-pose ONNX: [1, 56, N]
  - 0..3: cx, cy, w, h (in letterboxed input pixels)
  - 4:    person confidence
  - 5..55: 17 COCO keypoints * 3 (x, y, conf)

COCO keypoint indices used for retail event intelligence:
  - 0: nose (used with shoulders to estimate mouth position)
  - 5, 6: left/right shoulder
  - 9, 10: left/right wrist (hand position)
  - 11, 12: left/right hip (pocket/waistband region)
"""

from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import Any

import numpy as np

from backend.app.core.config import WEIGHTS_DIR, settings
from backend.app.vision.inference import InferenceBackend, OnnxRuntimeBackend, OpenVINOBackend, _nms, yolov8_preprocess

logger = logging.getLogger(__name__)


def decode_yolov8_pose(
    raw_output: np.ndarray,
    ratio: float,
    orig_shape: tuple[int, int],
    conf_thr: float = 0.35,
    nms_thr: float = 0.45,
) -> list[dict[str, Any]]:
    """Decode [1, 56, N] pose tensor into normalized person boxes + keypoint dicts."""
    preds = np.squeeze(raw_output, axis=0)
    if preds.shape[0] == 56 and preds.shape[1] != 56:
        preds = preds.T  # -> [N, 56]
    if preds.shape[1] < 56:
        return []

    scores = preds[:, 4]
    valid = scores >= conf_thr
    if not np.any(valid):
        return []

    preds = preds[valid]
    scores = scores[valid]
    h_orig, w_orig = orig_shape
    inv_r = 1.0 / max(ratio, 1e-6)

    boxes = preds[:, :4]
    xyxy = np.empty_like(boxes)
    xyxy[:, 0] = (boxes[:, 0] - boxes[:, 2] * 0.5) * inv_r
    xyxy[:, 1] = (boxes[:, 1] - boxes[:, 3] * 0.5) * inv_r
    xyxy[:, 2] = (boxes[:, 0] + boxes[:, 2] * 0.5) * inv_r
    xyxy[:, 3] = (boxes[:, 1] + boxes[:, 3] * 0.5) * inv_r

    keep = _nms(xyxy, scores, nms_thr)
    results: list[dict[str, Any]] = []
    for idx in keep:
        x1, y1, x2, y2 = xyxy[idx]
        norm_box = (
            float(np.clip(x1 / max(w_orig, 1), 0.0, 1.0)),
            float(np.clip(y1 / max(h_orig, 1), 0.0, 1.0)),
            float(np.clip(x2 / max(w_orig, 1), 0.0, 1.0)),
            float(np.clip(y2 / max(h_orig, 1), 0.0, 1.0)),
        )
        kps_raw = preds[idx, 5:56].reshape(17, 3)

        def _kp(i: int) -> tuple[float, float, float]:
            kx = float(np.clip((kps_raw[i, 0] * inv_r) / max(w_orig, 1), 0.0, 1.0))
            ky = float(np.clip((kps_raw[i, 1] * inv_r) / max(h_orig, 1), 0.0, 1.0))
            kc = float(kps_raw[i, 2])
            return (round(kx, 4), round(ky, 4), round(kc, 3))

        nose = _kp(0)
        l_sh = _kp(5)
        r_sh = _kp(6)
        l_wr = _kp(9)
        r_wr = _kp(10)
        l_hip = _kp(11)
        r_hip = _kp(12)

        # Estimate mouth slightly below nose toward shoulder midpoint
        if nose[2] >= 0.30:
            if l_sh[2] >= 0.25 and r_sh[2] >= 0.25:
                sh_y = (l_sh[1] + r_sh[1]) * 0.5
                mouth_y = nose[1] + (sh_y - nose[1]) * 0.28
                mouth_c = min(nose[2], max(l_sh[2], r_sh[2]))
            else:
                mouth_y = min(1.0, nose[1] + (norm_box[3] - norm_box[1]) * 0.05)
                mouth_c = nose[2] * 0.85
            mouth = (round(nose[0], 4), round(float(np.clip(mouth_y, 0.0, 1.0)), 4), round(mouth_c, 3))
        else:
            mouth = (0.0, 0.0, 0.0)

        results.append({
            "bbox_norm": norm_box,
            "confidence": round(float(scores[idx]), 3),
            "keypoints": {
                "left_wrist": l_wr,
                "right_wrist": r_wr,
                "left_hip": l_hip,
                "right_hip": r_hip,
                "mouth": mouth,
            },
        })
    return results


def _box_iou_norm(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    xx1 = max(a[0], b[0])
    yy1 = max(a[1], b[1])
    xx2 = min(a[2], b[2])
    yy2 = min(a[3], b[3])
    inter = max(0.0, xx2 - xx1) * max(0.0, yy2 - yy1)
    aa = max(1e-6, (a[2] - a[0]) * (a[3] - a[1]))
    ab = max(1e-6, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / (aa + ab - inter + 1e-6)


def match_poses_to_observations(observations: list[Any], poses: list[dict[str, Any]], min_iou: float = 0.25) -> None:
    """Attach wrist, hip/pocket & mouth keypoints onto matching person TrackObs in place."""
    if not poses:
        return
    for obs in observations:
        if obs.class_name != "person":
            continue
        best_iou = min_iou
        best_pose = None
        for pose in poses:
            iou = _box_iou_norm(obs.bbox_norm, pose["bbox_norm"])
            if iou >= best_iou:
                best_iou = iou
                best_pose = pose
        if best_pose is not None:
            obs.keypoints = best_pose["keypoints"]


class SharedPoseEngine:
    """Thread-safe singleton pose estimator shared across all cameras & video jobs."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._backend: InferenceBackend | None = None
        self._model_path: Path = WEIGHTS_DIR / "yolov8n-pose.onnx"
        self._input_size: tuple[int, int] = (640, 640)

    def ensure_loaded(self) -> bool:
        with self._lock:
            if self._backend is not None and self._backend.is_loaded:
                return True
            if not self._model_path.exists():
                return False
            inf_cfg = settings.profile.inference
            for engine_name in (inf_cfg.engine, "onnxruntime"):
                try:
                    backend: InferenceBackend = OpenVINOBackend() if engine_name == "openvino" else OnnxRuntimeBackend()
                    backend.load(self._model_path, self._input_size, inf_cfg.num_threads, inf_cfg.device)
                    self._backend = backend
                    self._input_size = backend.input_shape
                    logger.info("SharedPoseEngine loaded %s via %s", self._model_path.name, engine_name)
                    return True
                except Exception as exc:
                    logger.warning("Pose load failed with %s: %s", engine_name, exc)
            return False

    def estimate(self, frame: np.ndarray, conf_thr: float = 0.35) -> list[dict[str, Any]]:
        if not self.ensure_loaded():
            return []
        tensor, ratio = yolov8_preprocess(frame, self._input_size)
        with self._lock:
            assert self._backend is not None
            raw = self._backend.infer(tensor)
        return decode_yolov8_pose(raw, ratio, (frame.shape[0], frame.shape[1]), conf_thr=conf_thr)

    def status(self) -> dict[str, Any]:
        return {
            "loaded": bool(self._backend and self._backend.is_loaded),
            "engine": self._backend.engine_name if self._backend else None,
            "model_exists": self._model_path.exists(),
            "model_path": str(self._model_path),
            "input_size": list(self._input_size),
        }


shared_pose_engine = SharedPoseEngine()

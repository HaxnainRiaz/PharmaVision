"""Hardware-independent shared inference engine (OpenVINO primary, ONNX Runtime fallback).

Supports BOTH:
- YOLOv8 / YOLO11 ONNX models (RGB [0..1] NCHW, output shape [1, 4+C, N])
- YOLOX-Nano ONNX models (BGR [0..255] NCHW, output shape [1, N, 5+C])
"""

from __future__ import annotations

import logging
import threading
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from backend.app.core.config import WEIGHTS_DIR, settings
from backend.app.vision.coco_classes import CLASS_CONFIDENCE_THRESHOLDS, COCO_CLASSES, class_color_hex

logger = logging.getLogger(__name__)


@dataclass
class Detection:
    bbox: tuple[float, float, float, float]  # x1, y1, x2, y2 in original image pixels
    confidence: float
    class_id: int
    class_name: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "bbox": [round(float(v), 1) for v in self.bbox],
            "confidence": round(float(self.confidence), 4),
            "class_id": int(self.class_id),
            "class_name": self.class_name,
            "color": class_color_hex(self.class_name),
        }


def yolox_preprocess(image: np.ndarray, input_size: tuple[int, int] = (416, 416)) -> tuple[np.ndarray, float]:
    """Letterbox image (top-left aligned, BGR [0..255]) for YOLOX and return CHW float32 + ratio."""
    h_in, w_in = input_size[1], input_size[0]
    padded = np.full((h_in, w_in, 3), 114, dtype=np.uint8) if image.ndim == 3 else np.full((h_in, w_in), 114, dtype=np.uint8)
    ratio = min(h_in / image.shape[0], w_in / image.shape[1])
    resized = cv2.resize(
        image,
        (int(round(image.shape[1] * ratio)), int(round(image.shape[0] * ratio))),
        interpolation=cv2.INTER_LINEAR,
    )
    padded[: resized.shape[0], : resized.shape[1]] = resized
    tensor = np.ascontiguousarray(padded.transpose((2, 0, 1)), dtype=np.float32)
    return np.expand_dims(tensor, axis=0), ratio


def yolov8_preprocess(image: np.ndarray, input_size: tuple[int, int] = (640, 640)) -> tuple[np.ndarray, float]:
    """Letterbox image (top-left aligned, RGB [0..1]) for Ultralytics YOLOv8/11 ONNX."""
    h_in, w_in = input_size[1], input_size[0]
    padded = np.full((h_in, w_in, 3), 114, dtype=np.uint8)
    ratio = min(h_in / image.shape[0], w_in / image.shape[1])
    rw = max(1, int(round(image.shape[1] * ratio)))
    rh = max(1, int(round(image.shape[0] * ratio)))
    resized = cv2.resize(image, (rw, rh), interpolation=cv2.INTER_LINEAR)
    padded[:rh, :rw] = resized
    rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
    tensor = np.ascontiguousarray(rgb.transpose((2, 0, 1)), dtype=np.float32) / 255.0
    return np.expand_dims(tensor, axis=0), ratio


def _yolox_decode(outputs: np.ndarray, input_size: tuple[int, int], p6: bool = False) -> np.ndarray:
    strides = [8, 16, 32] if not p6 else [8, 16, 32, 64]
    grids = []
    expanded_strides = []
    hsize = [input_size[1] // s for s in strides]
    wsize = [input_size[0] // s for s in strides]
    for hs, ws, stride in zip(hsize, wsize, strides):
        xv, yv = np.meshgrid(np.arange(ws), np.arange(hs))
        grid = np.stack((xv, yv), 2).reshape(1, -1, 2)
        grids.append(grid)
        expanded_strides.append(np.full((1, grid.shape[1], 1), stride))
    grids_arr = np.concatenate(grids, 1)
    strides_arr = np.concatenate(expanded_strides, 1)
    outputs = outputs.copy()
    outputs[..., :2] = (outputs[..., :2] + grids_arr) * strides_arr
    outputs[..., 2:4] = np.exp(outputs[..., 2:4]) * strides_arr
    return outputs


def _nms(boxes: np.ndarray, scores: np.ndarray, nms_thr: float) -> list[int]:
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1 + 1) * np.maximum(0.0, y2 - y1 + 1)
    order = scores.argsort()[::-1]
    keep: list[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        w = np.maximum(0.0, xx2 - xx1 + 1)
        h = np.maximum(0.0, yy2 - yy1 + 1)
        inter = w * h
        ovr = inter / (areas[i] + areas[order[1:]] - inter + 1e-6)
        inds = np.where(ovr <= nms_thr)[0]
        order = order[inds + 1]
    return keep


def _multiclass_nms(boxes: np.ndarray, scores: np.ndarray, class_ids: np.ndarray, nms_thr: float) -> list[int]:
    """Class-aware NMS so a person overlapping a phone/bag/bottle doesn't suppress the object."""
    keep_all: list[int] = []
    for cid in np.unique(class_ids):
        idxs = np.where(class_ids == cid)[0]
        local_keep = _nms(boxes[idxs], scores[idxs], nms_thr)
        keep_all.extend(int(idxs[i]) for i in local_keep)
    keep_all.sort(key=lambda i: float(scores[i]), reverse=True)
    return keep_all


def _box_sanity_ok(class_name: str, x1: float, y1: float, x2: float, y2: float, w_orig: int, h_orig: int, conf: float) -> bool:
    """Reject tiny degenerate noise while preserving distant overhead CCTV shoppers."""
    bw = x2 - x1
    bh = y2 - y1
    if bw < 6 or bh < 6:
        return False
    frame_area = max(float(w_orig * h_orig), 1.0)
    area_ratio = (bw * bh) / frame_area
    if class_name == "person":
        # Allow distant overhead CCTV shoppers (>= 0.25% of frame), reject tiny hand/glove noise
        if area_ratio < 0.0025 and conf < 0.65:
            return False
        aspect = bh / max(bw, 1.0)
        if aspect < 0.25 and conf < 0.72:
            return False
    return True


def yolox_postprocess(
    raw_output: np.ndarray,
    ratio: float,
    orig_shape: tuple[int, int],
    input_size: tuple[int, int] = (416, 416),
    conf_thr: float = 0.30,
    nms_thr: float = 0.45,
    class_names: list[str] = COCO_CLASSES,
    use_class_thresholds: bool = True,
) -> list[Detection]:
    preds = _yolox_decode(raw_output, input_size)[0]
    boxes = preds[:, :4]
    scores = preds[:, 4:5] * preds[:, 5:]

    boxes_xyxy = np.ones_like(boxes)
    boxes_xyxy[:, 0] = boxes[:, 0] - boxes[:, 2] / 2.0
    boxes_xyxy[:, 1] = boxes[:, 1] - boxes[:, 3] / 2.0
    boxes_xyxy[:, 2] = boxes[:, 0] + boxes[:, 2] / 2.0
    boxes_xyxy[:, 3] = boxes[:, 1] + boxes[:, 3] / 2.0
    boxes_xyxy /= max(ratio, 1e-6)

    class_ids = scores.argmax(axis=1)
    class_scores = scores[np.arange(scores.shape[0]), class_ids]
    min_pre_thr = min(conf_thr, 0.20) if use_class_thresholds else conf_thr
    valid = class_scores >= min_pre_thr
    if not np.any(valid):
        return []

    boxes_xyxy = boxes_xyxy[valid]
    class_scores = class_scores[valid]
    class_ids = class_ids[valid]
    keep = _multiclass_nms(boxes_xyxy, class_scores, class_ids, nms_thr)

    h_orig, w_orig = orig_shape
    results: list[Detection] = []
    for idx in keep:
        cid = int(class_ids[idx])
        cname = class_names[cid] if 0 <= cid < len(class_names) else f"class_{cid}"
        score = float(class_scores[idx])
        req_thr = CLASS_CONFIDENCE_THRESHOLDS.get(cname, conf_thr) if use_class_thresholds else conf_thr
        if score < req_thr:
            continue
        x1, y1, x2, y2 = boxes_xyxy[idx]
        x1 = float(np.clip(x1, 0, w_orig))
        y1 = float(np.clip(y1, 0, h_orig))
        x2 = float(np.clip(x2, 0, w_orig))
        y2 = float(np.clip(y2, 0, h_orig))
        if not _box_sanity_ok(cname, x1, y1, x2, y2, w_orig, h_orig, score):
            continue
        results.append(Detection(bbox=(x1, y1, x2, y2), confidence=score, class_id=cid, class_name=cname))
    return results


def yolov8_postprocess(
    raw_output: np.ndarray,
    ratio: float,
    orig_shape: tuple[int, int],
    conf_thr: float = 0.28,
    nms_thr: float = 0.45,
    class_names: list[str] = COCO_CLASSES,
    use_class_thresholds: bool = True,
) -> list[Detection]:
    """Decode Ultralytics YOLOv8/11 ONNX output [1, 4+C, N] into Detection objects."""
    preds = np.squeeze(raw_output, axis=0)
    if preds.shape[0] < preds.shape[1]:
        preds = preds.T  # -> [N, 4+C]
    boxes = preds[:, :4]  # cx, cy, w, h in letterboxed input pixels
    scores = preds[:, 4:]

    class_ids = scores.argmax(axis=1)
    class_scores = scores[np.arange(scores.shape[0]), class_ids]
    min_pre_thr = min(conf_thr, 0.20) if use_class_thresholds else conf_thr
    valid = class_scores >= min_pre_thr
    if not np.any(valid):
        return []

    boxes = boxes[valid]
    class_scores = class_scores[valid]
    class_ids = class_ids[valid]

    boxes_xyxy = np.empty_like(boxes)
    boxes_xyxy[:, 0] = (boxes[:, 0] - boxes[:, 2] * 0.5) / max(ratio, 1e-6)
    boxes_xyxy[:, 1] = (boxes[:, 1] - boxes[:, 3] * 0.5) / max(ratio, 1e-6)
    boxes_xyxy[:, 2] = (boxes[:, 0] + boxes[:, 2] * 0.5) / max(ratio, 1e-6)
    boxes_xyxy[:, 3] = (boxes[:, 1] + boxes[:, 3] * 0.5) / max(ratio, 1e-6)

    keep = _multiclass_nms(boxes_xyxy, class_scores, class_ids, nms_thr)
    h_orig, w_orig = orig_shape
    results: list[Detection] = []
    for idx in keep:
        cid = int(class_ids[idx])
        cname = class_names[cid] if 0 <= cid < len(class_names) else f"class_{cid}"
        score = float(class_scores[idx])
        req_thr = CLASS_CONFIDENCE_THRESHOLDS.get(cname, conf_thr) if use_class_thresholds else conf_thr
        if score < req_thr:
            continue
        x1, y1, x2, y2 = boxes_xyxy[idx]
        x1 = float(np.clip(x1, 0, w_orig))
        y1 = float(np.clip(y1, 0, h_orig))
        x2 = float(np.clip(x2, 0, w_orig))
        y2 = float(np.clip(y2, 0, h_orig))
        if not _box_sanity_ok(cname, x1, y1, x2, y2, w_orig, h_orig, score):
            continue
        results.append(Detection(bbox=(x1, y1, x2, y2), confidence=score, class_id=cid, class_name=cname))
    return results


class InferenceBackend(ABC):
    engine_name: str = "abstract"
    input_shape: tuple[int, int] = (416, 416)

    @abstractmethod
    def load(self, model_path: Path, input_size: tuple[int, int], num_threads: int, device: str) -> None:
        ...

    @abstractmethod
    def infer(self, tensor: np.ndarray) -> np.ndarray:
        ...

    @property
    @abstractmethod
    def is_loaded(self) -> bool:
        ...


class OpenVINOBackend(InferenceBackend):
    engine_name = "openvino"

    def __init__(self) -> None:
        self._compiled_model = None
        self._output_layer = None
        self.input_shape = (416, 416)

    def load(self, model_path: Path, input_size: tuple[int, int], num_threads: int, device: str = "CPU") -> None:
        import openvino as ov

        core = ov.Core()
        model = core.read_model(str(model_path))
        in_shape = model.input(0).get_partial_shape()
        if len(in_shape) == 4 and in_shape[2].is_static and in_shape[3].is_static:
            self.input_shape = (int(in_shape[3].get_length()), int(in_shape[2].get_length()))
        else:
            self.input_shape = input_size
        config: dict[str, Any] = {}
        if device.upper() == "CPU":
            config["INFERENCE_NUM_THREADS"] = max(1, int(num_threads))
            config["PERFORMANCE_HINT"] = "LATENCY"
        self._compiled_model = core.compile_model(model, device.upper(), config)
        self._output_layer = self._compiled_model.output(0)
        logger.info("OpenVINO loaded %s (input=%s, device=%s, threads=%d)", model_path.name, self.input_shape, device, num_threads)

    def infer(self, tensor: np.ndarray) -> np.ndarray:
        if self._compiled_model is None:
            raise RuntimeError("OpenVINO backend is not loaded")
        return np.asarray(self._compiled_model([tensor])[self._output_layer])

    @property
    def is_loaded(self) -> bool:
        return self._compiled_model is not None


class OnnxRuntimeBackend(InferenceBackend):
    engine_name = "onnxruntime"

    def __init__(self) -> None:
        self._session = None
        self._input_name: str | None = None
        self.input_shape = (416, 416)

    def load(self, model_path: Path, input_size: tuple[int, int], num_threads: int, device: str = "CPU") -> None:
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = max(1, int(num_threads))
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self._session = ort.InferenceSession(str(model_path), sess_options=opts, providers=["CPUExecutionProvider"])
        inp = self._session.get_inputs()[0]
        self._input_name = inp.name
        if len(inp.shape) == 4 and isinstance(inp.shape[2], int) and isinstance(inp.shape[3], int):
            self.input_shape = (inp.shape[3], inp.shape[2])
        else:
            self.input_shape = input_size
        logger.info("ONNX Runtime loaded %s (input=%s, threads=%d)", model_path.name, self.input_shape, num_threads)

    def infer(self, tensor: np.ndarray) -> np.ndarray:
        if self._session is None or self._input_name is None:
            raise RuntimeError("ONNX Runtime backend is not loaded")
        return np.asarray(self._session.run(None, {self._input_name: tensor})[0])

    @property
    def is_loaded(self) -> bool:
        return self._session is not None


class SharedInferenceEngine:
    """Thread-safe singleton inference engine shared across all cameras.

    Automatically prefers the strongest available COCO 80-class model:
    yolov8s.onnx -> yolov8n.onnx -> yolox_nano.onnx
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._backend: InferenceBackend | None = None
        self._model_path: Path | None = None
        self._model_format: str = "yolox"
        self._input_size: tuple[int, int] = (416, 416)
        self._last_latency_ms: float = 0.0
        self._total_inferences: int = 0
        self._avg_latency_ms: float = 0.0

    def resolve_model_path(self) -> Path:
        candidates = [
            WEIGHTS_DIR / "yolov8s.onnx",
            WEIGHTS_DIR / "yolov8n.onnx",
            WEIGHTS_DIR / "yolox_nano.xml",
            WEIGHTS_DIR / "yolox_nano.onnx",
        ]
        for path in candidates:
            if path.exists() and path.stat().st_size > 100_000:
                return path
        return WEIGHTS_DIR / "yolox_nano.onnx"

    def ensure_loaded(self, force_engine: str | None = None, model_override: Path | None = None) -> bool:
        with self._lock:
            if self._backend is not None and self._backend.is_loaded and force_engine is None and model_override is None:
                return True
            model_path = model_override or self.resolve_model_path()
            if not model_path.exists():
                logger.warning("Model file not found at %s", model_path)
                return False

            inf_cfg = settings.profile.inference
            self._model_format = "yolov8" if ("yolov8" in model_path.name.lower() or "yolo11" in model_path.name.lower()) else "yolox"
            default_sz = (640, 640) if self._model_format == "yolov8" else (inf_cfg.input_width, inf_cfg.input_height)
            preferred = force_engine or inf_cfg.engine
            order = [preferred]
            if inf_cfg.fallback_engine not in order:
                order.append(inf_cfg.fallback_engine)
            if "onnxruntime" not in order:
                order.append("onnxruntime")

            for engine_name in order:
                try:
                    backend: InferenceBackend = OpenVINOBackend() if engine_name == "openvino" else OnnxRuntimeBackend()
                    backend.load(model_path, default_sz, inf_cfg.num_threads, inf_cfg.device)
                    self._backend = backend
                    self._model_path = model_path
                    self._input_size = backend.input_shape
                    return True
                except Exception as exc:
                    logger.warning("Failed to load model %s with %s: %s", model_path.name, engine_name, exc)
            return False

    def detect(
        self,
        frame: np.ndarray,
        conf_thr: float | None = None,
        nms_thr: float | None = None,
    ) -> tuple[list[Detection], float]:
        if not self.ensure_loaded():
            return [], 0.0
        inf_cfg = settings.profile.inference
        c_thr = 0.28 if conf_thr is None else conf_thr
        n_thr = inf_cfg.nms_threshold if nms_thr is None else nms_thr

        if self._model_format == "yolov8":
            tensor, ratio = yolov8_preprocess(frame, self._input_size)
        else:
            tensor, ratio = yolox_preprocess(frame, self._input_size)

        t0 = time.perf_counter()
        with self._lock:
            assert self._backend is not None
            raw = self._backend.infer(tensor)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        self._last_latency_ms = latency_ms
        self._total_inferences += 1
        self._avg_latency_ms += (latency_ms - self._avg_latency_ms) / self._total_inferences

        if self._model_format == "yolov8":
            dets = yolov8_postprocess(raw, ratio, (frame.shape[0], frame.shape[1]), c_thr, n_thr)
        else:
            dets = yolox_postprocess(raw, ratio, (frame.shape[0], frame.shape[1]), self._input_size, c_thr, n_thr)
        return dets, latency_ms

    def status(self) -> dict[str, Any]:
        model_path = self._model_path or self.resolve_model_path()
        return {
            "loaded": bool(self._backend and self._backend.is_loaded),
            "engine": self._backend.engine_name if self._backend else None,
            "model_format": self._model_format,
            "model_name": model_path.name if model_path else None,
            "model_path": str(model_path) if model_path else None,
            "model_exists": model_path.exists() if model_path else False,
            "input_size": list(self._input_size),
            "total_inferences": self._total_inferences,
            "last_latency_ms": round(self._last_latency_ms, 2),
            "avg_latency_ms": round(self._avg_latency_ms, 2),
        }


shared_engine = SharedInferenceEngine()

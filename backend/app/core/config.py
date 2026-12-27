"""Configuration and hardware-profile management for Edge Vision."""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

# Project root: .../EdgeVisionProject
BASE_DIR = Path(__file__).resolve().parents[3]
CONFIGS_DIR = BASE_DIR / "configs"
PROFILES_DIR = CONFIGS_DIR / "profiles"
DATA_DIR = BASE_DIR / "data"
UPLOADS_DIR = DATA_DIR / "uploads"
EVIDENCE_DIR = DATA_DIR / "evidence"
REPORTS_DIR = DATA_DIR / "reports"
DATASETS_DIR = DATA_DIR / "datasets"
MODELS_DIR = BASE_DIR / "models"
WEIGHTS_DIR = MODELS_DIR / "weights"
METADATA_DIR = MODELS_DIR / "metadata"
DB_PATH = DATA_DIR / "edge_vision.db"
RUNTIME_CONFIG_PATH = CONFIGS_DIR / "runtime.yaml"


class InferenceConfig(BaseModel):
    engine: Literal["openvino", "onnxruntime"] = "openvino"
    fallback_engine: Literal["openvino", "onnxruntime"] = "onnxruntime"
    device: str = "CPU"
    model_id: str = "yolox-nano-416"
    input_width: int = 416
    input_height: int = 416
    confidence_threshold: float = 0.35
    nms_threshold: float = 0.45
    num_threads: int = 2
    num_streams: int = 1


class SchedulerConfig(BaseModel):
    max_cameras: int = 2
    base_detection_fps: float = 2.0
    min_detection_fps: float = 0.5
    motion_triggered: bool = True
    motion_threshold: float = 0.015
    queue_max_size: int = 4
    cpu_throttle_percent: float = 75.0
    ram_throttle_percent: float = 80.0
    frame_substream_width: int = 640
    frame_substream_height: int = 360


class EvidenceConfig(BaseModel):
    pre_event_seconds: int = 3
    post_event_seconds: int = 5
    jpeg_quality: int = 75
    retention_days: int = 7
    max_disk_gb: float = 5.0


class SqliteConfig(BaseModel):
    journal_mode: str = "WAL"
    cache_size_kb: int = 16384
    synchronous: str = "NORMAL"


class ProfileConfig(BaseModel):
    name: str = "low_end"
    description: str = ""
    inference: InferenceConfig = Field(default_factory=InferenceConfig)
    scheduler: SchedulerConfig = Field(default_factory=SchedulerConfig)
    evidence: EvidenceConfig = Field(default_factory=EvidenceConfig)
    sqlite: SqliteConfig = Field(default_factory=SqliteConfig)


class AppSettings(BaseModel):
    app_name: str = "Edge Vision"
    host: str = "0.0.0.0"
    port: int = 8000
    secret_key: str = Field(default_factory=lambda: os.environ.get("EDGE_VISION_SECRET", "edge-vision-local-dev-secret-change-in-prod"))
    access_token_expire_minutes: int = 720
    pos_mode: Literal["cctv_only", "cctv_plus_pos"] = "cctv_only"
    auth_required: bool = False  # Optional local auth gate; toggleable in Settings
    active_profile_name: str = "low_end"
    profile: ProfileConfig = Field(default_factory=ProfileConfig)


def ensure_directories() -> None:
    """Create required runtime directories if missing."""
    for d in (DATA_DIR, UPLOADS_DIR, EVIDENCE_DIR, REPORTS_DIR, DATASETS_DIR, WEIGHTS_DIR, METADATA_DIR, CONFIGS_DIR):
        d.mkdir(parents=True, exist_ok=True)


def list_profiles() -> list[dict[str, Any]]:
    """Return all available configuration profiles."""
    profiles: list[dict[str, Any]] = []
    if not PROFILES_DIR.exists():
        return profiles
    for path in sorted(PROFILES_DIR.glob("*.yaml")):
        try:
            raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
            prof = ProfileConfig(**raw)
            profiles.append(prof.model_dump())
        except Exception as exc:
            logger.warning("Failed to parse profile %s: %s", path.name, exc)
    return profiles


def load_profile(name: str) -> ProfileConfig:
    """Load a named YAML configuration profile."""
    path = PROFILES_DIR / f"{name}.yaml"
    if not path.exists():
        logger.warning("Profile %s not found, falling back to low_end", name)
        path = PROFILES_DIR / "low_end.yaml"
    if not path.exists():
        return ProfileConfig()
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return ProfileConfig(**raw)


def load_settings() -> AppSettings:
    """Load runtime settings combined with the active hardware profile."""
    ensure_directories()
    runtime: dict[str, Any] = {}
    if RUNTIME_CONFIG_PATH.exists():
        try:
            runtime = yaml.safe_load(RUNTIME_CONFIG_PATH.read_text(encoding="utf-8")) or {}
        except Exception as exc:
            logger.warning("Could not read runtime config: %s", exc)
    profile_name = runtime.get("active_profile_name", os.environ.get("EDGE_VISION_PROFILE", "low_end"))
    profile = load_profile(profile_name)
    return AppSettings(
        active_profile_name=profile.name,
        pos_mode=runtime.get("pos_mode", "cctv_only"),
        auth_required=bool(runtime.get("auth_required", False)),
        profile=profile,
    )


def save_runtime_settings(active_profile_name: str | None = None, pos_mode: str | None = None, auth_required: bool | None = None) -> AppSettings:
    """Persist mutable runtime settings to configs/runtime.yaml."""
    ensure_directories()
    current = load_settings()
    data = {
        "active_profile_name": active_profile_name or current.active_profile_name,
        "pos_mode": pos_mode or current.pos_mode,
        "auth_required": current.auth_required if auth_required is None else auth_required,
    }
    RUNTIME_CONFIG_PATH.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return load_settings()


settings = load_settings()

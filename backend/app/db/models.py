"""SQLAlchemy ORM models for Edge Vision."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone

from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import relationship

from backend.app.db.database import Base


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def new_uuid() -> str:
    return str(uuid.uuid4())


class User(Base):
    __tablename__ = "users"

    id = Column(String(36), primary_key=True, default=new_uuid)
    username = Column(String(64), unique=True, nullable=False, index=True)
    password_hash = Column(String(256), nullable=False)
    role = Column(String(32), nullable=False, default="operator")  # admin, manager, operator, viewer
    is_active = Column(Boolean, default=True, nullable=False)
    created_at = Column(DateTime(timezone=True), default=utcnow, nullable=False)


class AuditLog(Base):
    __tablename__ = "audit_logs"

    id = Column(Integer, primary_key=True, autoincrement=True)
    timestamp = Column(DateTime(timezone=True), default=utcnow, nullable=False, index=True)
    username = Column(String(64), nullable=False, default="system")
    action = Column(String(128), nullable=False)
    resource = Column(String(128), nullable=True)
    details_json = Column(Text, nullable=True)


class Camera(Base):
    __tablename__ = "cameras"

    id = Column(String(36), primary_key=True, default=new_uuid)
    name = Column(String(128), nullable=False)
    source_type = Column(String(32), nullable=False, default="webcam")  # rtsp, webcam, mobile, upload, onvif
    stream_url = Column(String(512), nullable=False, default="0")  # main stream / evidence
    substream_url = Column(String(512), nullable=True)  # lower-res AI inference stream
    location = Column(String(128), nullable=True)
    enabled = Column(Boolean, default=True, nullable=False)
    status = Column(String(32), default="offline", nullable=False)  # online, offline, connecting, error
    target_fps = Column(Float, default=2.0, nullable=False)
    resolution_w = Column(Integer, default=640, nullable=False)
    resolution_h = Column(Integer, default=360, nullable=False)
    last_frame_at = Column(DateTime(timezone=True), nullable=True)
    last_error = Column(Text, nullable=True)
    reconnect_count = Column(Integer, default=0, nullable=False)
    created_at = Column(DateTime(timezone=True), default=utcnow, nullable=False)

    zones = relationship("Zone", back_populates="camera", cascade="all, delete-orphan")
    calibration = relationship("CameraCalibration", back_populates="camera", uselist=False, cascade="all, delete-orphan")


class Zone(Base):
    __tablename__ = "zones"

    id = Column(String(36), primary_key=True, default=new_uuid)
    camera_id = Column(String(36), ForeignKey("cameras.id", ondelete="CASCADE"), nullable=False, index=True)
    name = Column(String(128), nullable=False)
    zone_type = Column(String(48), nullable=False, default="customer_area")
    # entrance_exit_line, employee_area, customer_area, cash_counter, cash_drawer,
    # product_shelf, queue, waiting_area, restricted_area
    geometry_type = Column(String(16), nullable=False, default="polygon")  # polygon | line
    points_json = Column(Text, nullable=False)  # normalized [[x, y], ...] in [0, 1]
    direction_vector_json = Column(Text, nullable=True)  # optional entry direction hint for lines
    color = Column(String(16), default="#38bdf8", nullable=False)
    enabled = Column(Boolean, default=True, nullable=False)
    dwell_threshold_sec = Column(Float, default=30.0, nullable=False)
    created_at = Column(DateTime(timezone=True), default=utcnow, nullable=False)

    camera = relationship("Camera", back_populates="zones")


class CameraCalibration(Base):
    __tablename__ = "camera_calibrations"

    id = Column(String(36), primary_key=True, default=new_uuid)
    camera_id = Column(String(36), ForeignKey("cameras.id", ondelete="CASCADE"), unique=True, nullable=False)
    image_points_json = Column(Text, nullable=False)  # 4+ points in normalized [0..1] image coords
    world_points_json = Column(Text, nullable=False)  # matching points in meters [[x_m, y_m], ...]
    homography_json = Column(Text, nullable=False)  # 3x3 matrix
    unit = Column(String(16), default="m", nullable=False)
    reprojection_error_m = Column(Float, nullable=True)
    updated_at = Column(DateTime(timezone=True), default=utcnow, onupdate=utcnow, nullable=False)

    camera = relationship("Camera", back_populates="calibration")


class StoreVisit(Base):
    __tablename__ = "store_visits"

    id = Column(String(36), primary_key=True, default=new_uuid)
    entry_camera_id = Column(String(36), nullable=True, index=True)
    entry_track_id = Column(Integer, nullable=True)
    started_at = Column(DateTime(timezone=True), default=utcnow, nullable=False, index=True)
    ended_at = Column(DateTime(timezone=True), nullable=True)
    dwell_seconds = Column(Float, nullable=True)
    queue_wait_seconds = Column(Float, nullable=True)
    service_seconds = Column(Float, nullable=True)
    purchase_outcome = Column(String(32), default="unknown", nullable=False)  # verified_purchase, non_purchase, unknown
    transaction_id = Column(String(64), nullable=True)
    multi_cam_status = Column(String(24), default="single_cam", nullable=False)  # single_cam, confirmed, unconfirmed
    is_mock = Column(Boolean, default=False, nullable=False)


class Event(Base):
    __tablename__ = "events"

    id = Column(String(36), primary_key=True, default=new_uuid)
    timestamp = Column(DateTime(timezone=True), default=utcnow, nullable=False, index=True)
    camera_id = Column(String(36), ForeignKey("cameras.id", ondelete="SET NULL"), nullable=True, index=True)
    zone_id = Column(String(36), ForeignKey("zones.id", ondelete="SET NULL"), nullable=True, index=True)
    zone_name = Column(String(128), nullable=True)
    track_id = Column(Integer, nullable=True)
    visit_id = Column(String(36), ForeignKey("store_visits.id", ondelete="SET NULL"), nullable=True)
    asset_id = Column(String(64), nullable=True)
    event_type = Column(String(64), nullable=False, index=True)
    severity = Column(String(16), default="info", nullable=False)  # info, warning, alert
    confidence = Column(Float, default=0.0, nullable=False)
    uncertainty = Column(Float, default=0.0, nullable=False)
    fact_level = Column(String(24), default="detected", nullable=False)  # verified_fact, detected, inferred
    summary = Column(String(512), nullable=False)
    details_json = Column(Text, nullable=True)
    evidence_image_path = Column(String(512), nullable=True)
    evidence_clip_path = Column(String(512), nullable=True)
    transaction_id = Column(String(64), nullable=True, index=True)
    review_status = Column(String(24), default="unreviewed", nullable=False, index=True)
    # unreviewed, verified, dismissed, escalated
    review_note = Column(Text, nullable=True)
    reviewed_by = Column(String(64), nullable=True)
    reviewed_at = Column(DateTime(timezone=True), nullable=True)
    source_job_id = Column(String(36), nullable=True, index=True)


class POSTransaction(Base):
    __tablename__ = "pos_transactions"

    id = Column(String(36), primary_key=True, default=new_uuid)
    transaction_id = Column(String(64), unique=True, nullable=False, index=True)
    timestamp = Column(DateTime(timezone=True), nullable=False, index=True)
    counter_name = Column(String(64), nullable=True)
    cashier_id = Column(String(64), nullable=True)
    amount = Column(Float, nullable=True)
    currency = Column(String(8), default="PKR", nullable=False)
    payment_method = Column(String(32), nullable=True)  # cash, card, other
    item_count = Column(Integer, nullable=True)
    is_refund = Column(Boolean, default=False, nullable=False)
    cash_drawer_opened = Column(Boolean, default=False, nullable=False)
    source = Column(String(32), default="csv_import", nullable=False)  # csv_import, excel_import, mock_sim, api
    matched_event_id = Column(String(36), nullable=True)
    match_status = Column(String(24), default="unmatched", nullable=False)  # matched, unmatched
    raw_json = Column(Text, nullable=True)
    created_at = Column(DateTime(timezone=True), default=utcnow, nullable=False)


class VideoJob(Base):
    __tablename__ = "video_jobs"

    id = Column(String(36), primary_key=True, default=new_uuid)
    filename = Column(String(256), nullable=False)
    file_path = Column(String(512), nullable=False)
    camera_id = Column(String(36), nullable=True)
    status = Column(String(24), default="queued", nullable=False, index=True)  # queued, running, completed, cancelled, failed
    progress_percent = Column(Float, default=0.0, nullable=False)
    total_frames = Column(Integer, default=0, nullable=False)
    processed_frames = Column(Integer, default=0, nullable=False)
    detections_count = Column(Integer, default=0, nullable=False)
    events_count = Column(Integer, default=0, nullable=False)
    duration_seconds = Column(Float, default=0.0, nullable=False)
    fps = Column(Float, default=0.0, nullable=False)
    inference_engine = Column(String(32), nullable=True)
    avg_latency_ms = Column(Float, nullable=True)
    error_message = Column(Text, nullable=True)
    report_path = Column(String(512), nullable=True)
    started_at = Column(DateTime(timezone=True), nullable=True)
    completed_at = Column(DateTime(timezone=True), nullable=True)
    created_at = Column(DateTime(timezone=True), default=utcnow, nullable=False)


class PairingSession(Base):
    __tablename__ = "pairing_sessions"

    id = Column(String(36), primary_key=True, default=new_uuid)
    token = Column(String(64), unique=True, nullable=False, index=True)
    camera_name = Column(String(128), nullable=False, default="Mobile Camera")
    status = Column(String(24), default="pending", nullable=False)  # pending, paired, expired, revoked
    lan_ip = Column(String(64), nullable=False)
    pairing_url = Column(String(512), nullable=False)
    expires_at = Column(DateTime(timezone=True), nullable=False)
    paired_camera_id = Column(String(36), nullable=True)
    last_heartbeat_at = Column(DateTime(timezone=True), nullable=True)
    created_at = Column(DateTime(timezone=True), default=utcnow, nullable=False)


class CameraTopology(Base):
    __tablename__ = "camera_topology"
    __table_args__ = (UniqueConstraint("from_camera_id", "to_camera_id", name="uq_topology_edge"),)

    id = Column(Integer, primary_key=True, autoincrement=True)
    from_camera_id = Column(String(36), ForeignKey("cameras.id", ondelete="CASCADE"), nullable=False)
    to_camera_id = Column(String(36), ForeignKey("cameras.id", ondelete="CASCADE"), nullable=False)
    min_transition_sec = Column(Float, default=1.0, nullable=False)
    max_transition_sec = Column(Float, default=20.0, nullable=False)
    enabled = Column(Boolean, default=True, nullable=False)

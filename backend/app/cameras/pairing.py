"""Mobile camera QR pairing with reliable LAN IP detection and session expiry."""

from __future__ import annotations

import base64
import io
import secrets
import socket
from datetime import datetime, timedelta, timezone
from typing import Any

import qrcode
from sqlalchemy.orm import Session

from backend.app.core.config import settings
from backend.app.db.models import PairingSession


def detect_lan_ip() -> str:
    """Detect the primary LAN IPv4 address (avoiding loopback 127.0.0.1)."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            ip = s.getsockname()[0]
            if ip and not ip.startswith("127."):
                return ip
    except Exception:
        pass
    try:
        hostname = socket.gethostname()
        for info in socket.getaddrinfo(hostname, None, socket.AF_INET):
            ip = info[4][0]
            if ip and not ip.startswith("127."):
                return ip
    except Exception:
        pass
    return "127.0.0.1"


def generate_qr_data_url(url: str) -> str:
    qr = qrcode.QRCode(version=1, box_size=6, border=2)
    qr.add_data(url)
    qr.make(fit=True)
    img = qr.make_image(fill_color="black", back_color="white")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def create_pairing_session(db: Session, camera_name: str = "Mobile Camera", ttl_minutes: int = 15, port: int | None = None) -> dict[str, Any]:
    lan_ip = detect_lan_ip()
    srv_port = port or settings.port
    token = secrets.token_urlsafe(18)
    pairing_url = f"http://{lan_ip}:{srv_port}/mobile-pair/{token}"
    expires_at = datetime.now(timezone.utc) + timedelta(minutes=max(1, min(ttl_minutes, 120)))

    sess = PairingSession(
        token=token,
        camera_name=camera_name,
        status="pending",
        lan_ip=lan_ip,
        pairing_url=pairing_url,
        expires_at=expires_at,
    )
    db.add(sess)
    db.commit()
    db.refresh(sess)

    return {
        "id": sess.id,
        "token": sess.token,
        "camera_name": sess.camera_name,
        "lan_ip": lan_ip,
        "pairing_url": pairing_url,
        "qr_data_url": generate_qr_data_url(pairing_url),
        "expires_at": sess.expires_at.isoformat(),
        "status": sess.status,
        "notes": [
            "Ensure phone and laptop are on the same Wi-Fi/LAN.",
            f"Allow inbound TCP port {srv_port} in Windows Firewall if unreachable.",
            "Mobile browsers require HTTPS for live WebRTC getUserMedia; on plain HTTP, use the snapshot/upload capture fallback on the pairing page.",
        ],
    }

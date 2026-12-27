"""Mobile camera QR pairing with virtual-NIC filtering and offline HTTPS support."""

from __future__ import annotations

import base64
import io
import secrets
import socket
from datetime import datetime, timedelta, timezone
from typing import Any

import psutil
import qrcode
from sqlalchemy.orm import Session

from backend.app.cameras.tls import CERT_FILE, ensure_local_tls_cert
from backend.app.db.models import PairingSession

HTTPS_PAIRING_PORT = 8443

_VIRTUAL_KEYWORDS = ("vethernet", "wsl", "hyper-v", "virtualbox", "vmware", "docker", "loopback", "bluetooth")


def detect_lan_ip() -> str:
    """Detect the real LAN IPv4 address while excluding virtual, WSL, Hyper-V & APIPA interfaces."""
    candidates: list[tuple[int, str]] = []
    for name, addrs in psutil.net_if_addrs().items():
        low = name.lower()
        if any(k in low for k in _VIRTUAL_KEYWORDS):
            continue
        for addr in addrs:
            if addr.family != socket.AF_INET:
                continue
            ip = addr.address
            if ip.startswith("127.") or ip.startswith("169.254."):
                continue
            # Prefer Wi-Fi / Ethernet private LAN ranges
            priority = 0 if ("wi-fi" in low or "wlan" in low) else (1 if "ethernet" in low else 2)
            if ip.startswith("192.168."):
                priority -= 1
            candidates.append((priority, ip))

    if candidates:
        candidates.sort(key=lambda x: x[0])
        return candidates[0][1]

    # Fallback via UDP socket route lookup
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            ip = s.getsockname()[0]
            if ip and not ip.startswith(("127.", "169.254.")):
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


def create_pairing_session(db: Session, camera_name: str = "Mobile Camera", ttl_minutes: int = 15, use_https: bool = True) -> dict[str, Any]:
    lan_ip = detect_lan_ip()
    ensure_local_tls_cert(lan_ip)
    scheme = "https" if use_https else "http"
    port = HTTPS_PAIRING_PORT if use_https else 8000
    token = secrets.token_urlsafe(18)
    pairing_url = f"{scheme}://{lan_ip}:{port}/mobile-pair/{token}"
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
        "scheme": scheme,
        "port": port,
        "pairing_url": pairing_url,
        "http_fallback_url": f"http://{lan_ip}:8000/mobile-pair/{token}",
        "cert_available": CERT_FILE.exists(),
        "qr_data_url": generate_qr_data_url(pairing_url),
        "expires_at": sess.expires_at.isoformat(),
        "status": sess.status,
        "notes": [
            f"Detected LAN IP: {lan_ip} (virtual WSL/Hyper-V/APIPA adapters excluded).",
            f"HTTPS pairing runs on port {HTTPS_PAIRING_PORT} so Android/iOS browsers allow live camera access.",
            "First time on your phone: tap 'Advanced -> Proceed' (or download & trust /api/pairing/cert.crt on Android/iOS).",
            f"Allow inbound TCP port {HTTPS_PAIRING_PORT} (and 8000) in Windows Defender Firewall on Private Wi-Fi.",
        ],
    }

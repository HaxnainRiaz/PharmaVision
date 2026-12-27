"""Offline local TLS certificate generation for secure HTTPS mobile camera pairing."""

from __future__ import annotations

import datetime
import ipaddress
import logging
from pathlib import Path

from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.x509.oid import NameOID

from backend.app.core.config import DATA_DIR

logger = logging.getLogger(__name__)

CERTS_DIR = DATA_DIR / "certs"
CERT_FILE = CERTS_DIR / "edge_vision_local.crt"
KEY_FILE = CERTS_DIR / "edge_vision_local.key"
IP_MARKER = CERTS_DIR / "last_ip.txt"


def ensure_local_tls_cert(lan_ip: str) -> tuple[Path, Path]:
    """Generate (or regenerate on IP change/expiry) a self-signed local TLS cert with IP SAN."""
    CERTS_DIR.mkdir(parents=True, exist_ok=True)
    need_regen = not (CERT_FILE.exists() and KEY_FILE.exists())
    if not need_regen and IP_MARKER.exists():
        if IP_MARKER.read_text(encoding="utf-8").strip() != lan_ip:
            need_regen = True
    if not need_regen:
        try:
            cert = x509.load_pem_x509_certificate(CERT_FILE.read_bytes())
            if cert.not_valid_after_utc < datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(days=7):
                need_regen = True
        except Exception:
            need_regen = True

    if not need_regen:
        return CERT_FILE, KEY_FILE

    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    subject = issuer = x509.Name([
        x509.NameAttribute(NameOID.COMMON_NAME, "Edge Vision Local HTTPS"),
        x509.NameAttribute(NameOID.ORGANIZATION_NAME, "Edge Vision Local"),
    ])

    sans: list[x509.GeneralName] = [
        x509.DNSName("localhost"),
        x509.IPAddress(ipaddress.IPv4Address("127.0.0.1")),
    ]
    try:
        ip_obj = ipaddress.IPv4Address(lan_ip)
        if ip_obj not in (ipaddress.IPv4Address("127.0.0.1"),):
            sans.append(x509.IPAddress(ip_obj))
    except ValueError:
        pass

    now = datetime.datetime.now(datetime.timezone.utc)
    cert = (
        x509.CertificateBuilder()
        .subject_name(subject)
        .issuer_name(issuer)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(days=1))
        .not_valid_after(now + datetime.timedelta(days=365))
        .add_extension(x509.SubjectAlternativeName(sans), critical=False)
        .add_extension(x509.BasicConstraints(ca=True, path_length=None), critical=True)
        .sign(key, hashes.SHA256())
    )

    KEY_FILE.write_bytes(
        key.private_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PrivateFormat.TraditionalOpenSSL,
            encryption_algorithm=serialization.NoEncryption(),
        )
    )
    CERT_FILE.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    IP_MARKER.write_text(lan_ip, encoding="utf-8")
    logger.info("Generated local HTTPS TLS certificate for %s at %s", lan_ip, CERT_FILE)
    return CERT_FILE, KEY_FILE

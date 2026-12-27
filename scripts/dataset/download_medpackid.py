"""Download the official MedPackID dataset (Mendeley DOI 10.17632/d23kndp3sv.1).

Real-world clinical medicine packaging and pill photos (1,444 annotated images).
Also creates a manifest with license info and SHA-256 checksums.
"""

from __future__ import annotations

import hashlib
import json
import sys
import zipfile
from pathlib import Path

import httpx

BASE_DIR = Path(__file__).resolve().parents[2]
OUT_DIR = BASE_DIR / "data" / "datasets" / "medpackid"
API_URL = "https://data.mendeley.com/public-api/datasets/d23kndp3sv"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    meta = httpx.get(API_URL, timeout=30, follow_redirects=True).json()
    manifest = {
        "name": meta.get("name"),
        "doi": meta.get("doi", {}).get("id"),
        "data_licence": meta.get("data_licence"),
        "source": "https://data.mendeley.com/datasets/d23kndp3sv/1",
        "files": [],
    }

    for f in meta.get("files", []):
        fn = f["filename"]
        dest = OUT_DIR / fn
        expected_size = int(f.get("size") or 0)
        url = f["content_details"]["download_url"]

        if dest.exists() and (expected_size == 0 or dest.stat().st_size == expected_size):
            print(f"Reusing {fn} ({dest.stat().st_size} bytes)")
        else:
            print(f"Downloading {fn} ({expected_size / (1024*1024):.1f} MB) ...", flush=True)
            with httpx.stream("GET", url, timeout=None, follow_redirects=True) as r:
                r.raise_for_status()
                downloaded = 0
                last_pct = -5
                with dest.open("wb") as out:
                    for chunk in r.iter_bytes(chunk_size=1024 * 1024):
                        out.write(chunk)
                        downloaded += len(chunk)
                        if expected_size > 0:
                            pct = int(downloaded * 100 / expected_size)
                            if pct >= last_pct + 10:
                                print(f"  {fn}: {pct}% ({downloaded / (1024*1024):.1f}/{expected_size / (1024*1024):.1f} MB)", flush=True)
                                last_pct = pct
            print(f"Saved {fn} ({dest.stat().st_size} bytes)", flush=True)

        manifest["files"].append({
            "filename": fn,
            "size": dest.stat().st_size,
            "sha256": sha256_file(dest) if dest.stat().st_size < 100_000_000 else "skipped_large_archive_pending",
        })

    # Extract labels.zip if not extracted
    labels_zip = OUT_DIR / "labels.zip"
    if labels_zip.exists() and not (OUT_DIR / "labels").exists():
        with zipfile.ZipFile(labels_zip, "r") as zf:
            zf.extractall(OUT_DIR)
        print("Extracted labels.zip", flush=True)

    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("Manifest written to", OUT_DIR / "manifest.json", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

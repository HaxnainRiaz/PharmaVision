"""Prepare the secondary specialist model dataset from data/datasets/edgevision_dataset_v2/starter.

Architecture per user spec:
- Primary model (COCO-pretrained YOLOv8s): person, backpack, handbag, suitcase, bottle, bowl, cell phone
- Secondary model (this dataset): pill, knife, pistol, wallet, banknote, card

Why separate? SOHAS and medical-pills are only partly labeled — keeping them in a
separate specialist model prevents unlabeled people/bags/bottles from being treated as background.
Also removes exact duplicate image hashes and writes a complete audit manifest.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from collections import Counter
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]
SRC = BASE_DIR / "data" / "datasets" / "edgevision_dataset_v2" / "starter"
DST = BASE_DIR / "data" / "datasets" / "edgevision_secondary_v2"

# Original IDs in starter/data.yaml -> Secondary model IDs
ORIG_TO_SEC: dict[int, tuple[int, str]] = {
    7: (0, "pill"),
    4: (1, "knife"),
    8: (2, "pistol"),
    9: (3, "wallet"),
    10: (4, "banknote"),
    11: (5, "card"),
}
SEC_NAMES = [name for _, name in sorted(ORIG_TO_SEC.values(), key=lambda x: x[0])]


def _md5(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for ch in iter(lambda: f.read(65536), b""):
            h.update(ch)
    return h.hexdigest()


def main() -> int:
    if DST.exists():
        shutil.rmtree(DST)
    seen_hashes: set[str] = set()
    dup_count = 0
    stats: dict[str, dict] = {}

    for split in ("train", "val"):
        (DST / "images" / split).mkdir(parents=True, exist_ok=True)
        (DST / "labels" / split).mkdir(parents=True, exist_ok=True)
        kept = 0
        class_counts: Counter[str] = Counter()
        for lbl_path in sorted((SRC / "labels" / split).glob("*.txt")):
            new_lines: list[str] = []
            for line in lbl_path.read_text(encoding="utf-8").splitlines():
                parts = line.strip().split()
                if len(parts) != 5:
                    continue
                ocid = int(parts[0])
                if ocid in ORIG_TO_SEC:
                    ncid, cname = ORIG_TO_SEC[ocid]
                    new_lines.append(f"{ncid} {' '.join(parts[1:])}")
                    class_counts[cname] += 1
            if not new_lines:
                continue
            img_path = None
            for ext in (".jpg", ".jpeg", ".png", ".webp"):
                cand = SRC / "images" / split / f"{lbl_path.stem}{ext}"
                if cand.exists():
                    img_path = cand
                    break
            if img_path is None:
                continue
            digest = _md5(img_path)
            if digest in seen_hashes:
                dup_count += 1
                continue
            seen_hashes.add(digest)
            shutil.copy2(img_path, DST / "images" / split / img_path.name)
            (DST / "labels" / split / lbl_path.name).write_text("\n".join(new_lines), encoding="utf-8")
            kept += 1
        stats[split] = {"images": kept, "class_instances": dict(class_counts.most_common())}

    yaml_lines = [
        f"path: {DST.as_posix()}",
        "train: images/train",
        "val: images/val",
        f"nc: {len(SEC_NAMES)}",
        "names:",
    ] + [f"  {i}: {n}" for i, n in enumerate(SEC_NAMES)]
    (DST / "data.yaml").write_text("\n".join(yaml_lines), encoding="utf-8")

    manifest = {
        "source": str(SRC),
        "destination": str(DST),
        "classes": SEC_NAMES,
        "duplicates_removed": dup_count,
        "splits": stats,
        "note": "Use COCO-pretrained YOLOv8s for person/backpack/handbag/suitcase/bottle/bowl/cell_phone; fine-tune this separate secondary model for pill/knife/pistol/wallet/banknote/card on a GPU.",
    }
    (DST / "audit_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

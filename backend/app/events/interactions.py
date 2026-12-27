"""Object-to-person interaction detector (carrying bags, holding phones/bottles/items)."""

from __future__ import annotations

from typing import Any

CARRIED_ITEM_CLASSES: set[str] = {
    "backpack",
    "handbag",
    "suitcase",
    "bottle",
    "cell phone",
    "book",
    "cup",
    "bowl",
    "laptop",
    "knife",
    "scissors",
    "umbrella",
}


def _box_intersection_over_item(person_box: Any, item_box: Any) -> float:
    px1, py1, px2, py2 = [float(v) for v in person_box]
    ix1, iy1, ix2, iy2 = [float(v) for v in item_box]
    # Expand person box slightly to catch held/carried items right next to the body
    pw, ph = px2 - px1, py2 - py1
    px1 -= pw * 0.12
    px2 += pw * 0.12
    py1 -= ph * 0.05
    py2 += ph * 0.05

    xx1 = max(px1, ix1)
    yy1 = max(py1, iy1)
    xx2 = min(px2, ix2)
    yy2 = min(py2, iy2)
    inter = max(0.0, xx2 - xx1) * max(0.0, yy2 - yy1)
    item_area = max(1.0, (ix2 - ix1) * (iy2 - iy1))
    return inter / item_area


def detect_person_item_interactions(tracks: list[Any], min_overlap: float = 0.30) -> list[dict[str, Any]]:
    """Return observable carrying/holding pairs between confirmed person and item tracks."""
    persons = [t for t in tracks if t.class_name == "person"]
    items = [t for t in tracks if t.class_name in CARRIED_ITEM_CLASSES]
    if not persons or not items:
        return []

    events: list[dict[str, Any]] = []
    for item in items:
        best_person = None
        best_score = min_overlap
        for person in persons:
            score = _box_intersection_over_item(person.bbox, item.bbox)
            if score >= best_score:
                best_score = score
                best_person = person
        if best_person is not None:
            verb = "carrying" if item.class_name in {"backpack", "handbag", "suitcase", "umbrella"} else "holding"
            events.append({
                "event_type": "carrying_item",
                "person_track": best_person,
                "item_track": item,
                "overlap": round(best_score, 2),
                "severity": "warning" if item.class_name in {"knife", "scissors"} else "info",
                "fact_level": "inferred",
                "summary": f"Track #{best_person.track_id} (person) observed {verb} {item.class_name} (#{item.track_id}).",
            })
    return events

"""Official COCO 80 class labels and honest pharmacy/retail coverage mapping."""

from __future__ import annotations

COCO_CLASSES: list[str] = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
    "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack",
    "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball",
    "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket",
    "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair",
    "couch", "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator",
    "book", "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush",
]

# Pretrained COCO classes directly relevant to retail/pharmacy monitoring
RETAIL_SUPPORTED_COCO_CLASSES: set[str] = {
    "person",
    "backpack",
    "handbag",
    "suitcase",
    "cell phone",
    "bottle",
    "cup",
    "bowl",
    "knife",
    "scissors",
    "book",
    "laptop",
    "chair",
    "umbrella",
}

# Custom pharmacy classes NOT natively supported by pretrained COCO models
CUSTOM_PHARMACY_CLASSES: list[dict[str, object]] = [
    {"name": "medicine_box", "supported_by_pretrained": False, "requires_custom_training": True},
    {"name": "blister_pack", "supported_by_pretrained": False, "requires_custom_training": True},
    {"name": "medicine_packet", "supported_by_pretrained": False, "requires_custom_training": True},
    {"name": "shopping_basket", "supported_by_pretrained": False, "requires_custom_training": True},
    {"name": "cash_drawer", "supported_by_pretrained": False, "requires_custom_training": True},
    {"name": "currency", "supported_by_pretrained": False, "requires_custom_training": True},
    {"name": "receipt", "supported_by_pretrained": False, "requires_custom_training": True},
]

# Class-aware confidence thresholds to reduce false positives
# (e.g., raised hands or phones briefly misclassified as low-confidence "person").
CLASS_CONFIDENCE_THRESHOLDS: dict[str, float] = {
    "person": 0.48,
    "cell phone": 0.36,
    "bottle": 0.34,
    "backpack": 0.38,
    "handbag": 0.38,
    "suitcase": 0.38,
    "book": 0.40,
    "cup": 0.38,
    "bowl": 0.40,
    "knife": 0.45,
    "scissors": 0.45,
    "medicine_box": 0.35,
    "blister_pack": 0.35,
    "medicine_packet": 0.35,
    "cash_drawer": 0.40,
    "currency": 0.40,
    "receipt": 0.40,
}

# Color-coded overlay palette (OpenCV BGR and UI Hex)
# Person = Blue, Phone = Yellow, Medicine/Bottle/Product = Red, Bags = Purple, Other = Cyan
OVERLAY_PALETTE_HEX: dict[str, str] = {
    "person": "#3b82f6",
    "phone": "#facc15",
    "medicine_product": "#ef4444",
    "bag": "#a855f7",
    "cash": "#22c55e",
    "other": "#22d3ee",
}


def class_group(class_name: str) -> str:
    cname = class_name.lower()
    if cname == "person":
        return "person"
    if cname in {"cell phone", "phone"}:
        return "phone"
    if cname in {"bottle", "medicine_box", "blister_pack", "medicine_packet", "book", "cup", "bowl", "medicine_bottle"}:
        return "medicine_product"
    if cname in {"backpack", "handbag", "suitcase", "shopping_bag", "shopping_basket"}:
        return "bag"
    if cname in {"cash_drawer", "currency", "receipt"}:
        return "cash"
    return "other"


def class_color_hex(class_name: str) -> str:
    return OVERLAY_PALETTE_HEX.get(class_group(class_name), OVERLAY_PALETTE_HEX["other"])


def class_color_bgr(class_name: str) -> tuple[int, int, int]:
    hx = class_color_hex(class_name).lstrip("#")
    r, g, b = int(hx[0:2], 16), int(hx[2:4], 16), int(hx[4:6], 16)
    return (b, g, r)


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

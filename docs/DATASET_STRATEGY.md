# Edge Vision — Dataset Strategy

Because no custom pharmacy dataset currently exists, Edge Vision includes reproducible offline-ready scripts under `scripts/dataset/` and `scripts/training/` to build one safely and legally:

1. **Public Dataset Subsets** (`scripts/dataset/prepare_coco_subset.py`):
   - Extract only relevant COCO classes (`person`, `backpack`, `handbag`, `cell phone`, `bottle`, `cup`, `suitcase`, `book`, `scissors`, `knife`).
   - Records source URL, license, and SHA-256 manifest.
   - Open Images / SKU-110K should only be used within their stated academic/commercial license restrictions (SKU-110K is non-commercial research only unless licensed separately).

2. **Synthetic Pharmacy Data Generator** (`scripts/dataset/generate_synthetic_pharmacy.py`):
   - Procedurally generates top-down / angled pharmacy counter, shelf, medicine box, blister pack, bottle, bag, and cash drawer scenes with **exact automatic COCO-format bounding boxes**.
   - Applies CCTV-specific augmentations: Gaussian/motion blur, brightness/contrast shifts, JPEG compression artifacts, partial occlusion rectangles, scale variation, and noise.

3. **Frame Extraction from Consent-Based Mock Footage** (`scripts/dataset/extract_frames.py`):
   - Samples frames at configurable intervals from mock store recordings (skipping near-duplicate frames via MSE difference).

4. **Dataset Validation & Splitting** (`scripts/dataset/validate_coco.py`):
   - Validates COCO JSON integrity, bounding box bounds, class balance, and creates deterministic train/val/test splits.

5. **Custom Fine-Tuning Workflow** (`scripts/training/train_yolox_guide.py`):
   - Uses isolated `.venv-train` with PyTorch.
   - Designed to run on a capable GPU workstation/cloud notebook (not on the i5-7300U laptop) initialized from pretrained YOLOX-Nano weights.
   - Exports back to ONNX and OpenVINO IR for local deployment.

> **Status**: Scripts are scaffolded and validated on synthetic data. No custom pharmacy model has been trained or claimed as validated yet.

# Edge Vision — Model Strategy

## Baseline Detector: YOLOX-Nano

- **Model**: YOLOX-Nano (`yolox_nano.onnx`, 416×416 input, COCO 80 classes)
- **Source**: Official Megvii-BaseDetection YOLOX releases (Apache-2.0 License)
- **Size**: ~3.6 MB (FP32 ONNX)
- **Why chosen**: Anchor-free, ultra-lightweight (~0.91M params, ~1.08 GFLOPs), Apache-2.0 license, excellent CPU inference latency with OpenVINO and ONNX Runtime.

## Optional Benchmark Alternative: NanoDet-Plus

- **Model**: NanoDet-Plus-m-416 (Apache-2.0 License)
- **Purpose**: Registered as an optional benchmark comparison target in the model registry (`models/metadata/registry.json`).

## Inference Engine Hierarchy

1. **OpenVINO** (primary on Intel x86_64 CPUs and Intel HD/UHD/Iris integrated GPUs).
2. **ONNX Runtime** (portable fallback for Windows CPU, Linux, ARM64/Raspberry Pi, AMD).
3. **Future adapters**: TensorRT/Jetson, CoreML, etc., via the shared `InferenceBackend` ABC.

## Honest Class Coverage

Pretrained COCO 80 classes natively support relevant retail classes including:
- `person`, `backpack`, `handbag`, `suitcase`, `cell phone`, `bottle`, `cup`, `bowl`, `chair`, `laptop`, `scissors`, `knife`, `book` (proxy for box testing).

Pretrained COCO models do **NOT** natively support custom pharmacy classes such as:
- `medicine_box`, `blister_pack`, `medicine_packet`, `shopping_basket`, `cash_drawer`, `currency`, `receipt`.

These classes are explicitly marked as `requires_custom_training: true` in the model registry and dataset strategy.

## Optimization & Quantization

- Quantization target: INT8 Post-Training Quantization via NNCF (`.venv-opt`) using calibration frames from the target store.
- Runtime optimizations already enabled in `low_end.yaml`: single shared model instance across cameras, 416×416 input, motion-gated inference, adaptive FPS, bounded queues, CPU thread capping (2 threads on i5-7300U).

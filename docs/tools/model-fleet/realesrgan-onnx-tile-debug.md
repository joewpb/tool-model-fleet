# RealESRGAN ONNX Tile-Size Debugging

## The Problem

RealESRGAN ONNX models can be exported with either **dynamic** or **fixed** input shapes. When a model has a fixed input shape (e.g., `[1, 3, 64, 64]`), the tiling logic must produce tiles that exactly match those dimensions — otherwise ONNX Runtime rejects them with:

```
[ONNXRuntimeError] INVALID_ARGUMENT: Got invalid dimensions for input.
index: 2 Got: 272 Expected: 64
index: 3 Got: 272 Expected: 64
```

`Got: 272` = `tile (256) + tile_pad (16)`. The model expects exactly 64×64 per tile.

## The Fix

Change the model config to match the exported input shape:

```python
# Before (broken — tile doesn't match fixed ONNX input)
"realesrgan-x4plus": {
    "tile": 256,
    "tile_pad": 16,  # → 272×272 tiles, ONNX expects 64×64
}

# After (fixed)
"realesrgan-x4plus": {
    "tile": 64,
    "tile_pad": 0,   # → exactly 64×64 tiles
}
```

## Detection

To determine if an ONNX model has fixed vs dynamic input shapes:

```python
import onnxruntime as ort
session = ort.InferenceSession("RealESRGAN_x4plus.onnx")
input_shape = session.get_inputs()[0].shape
# Dynamic:  [1, 3, "height", "width"]  (strings indicate dynamic dims)
# Fixed:    [1, 3, 64, 64]             (all integers)
```

## Joe's Instance

- **API:** `http://100.117.93.67:7860` (FastAPI, uvicorn on Ubuntu)
- **Code:** `/home/joe/realsrgan-api/app/model.py`
- **Models:** `RealESRGAN_x2plus.onnx` (dynamic, tile=512 works) and `RealESRGAN_x4plus.onnx` (fixed 64×64, tile=64 required)
- **Restart:** `ssh joe@ubuntu "cd /home/joe/realsrgan-api && nohup python3 main.py > /tmp/realsrgan-api.log 2>&1 &"`

## General Pattern

This isn't RealESRGAN-specific. Any ONNX model exported with `torch.onnx.export(..., dynamic_axes={...})` gets dynamic shapes; models exported without `dynamic_axes` get fixed shapes. The same debugging approach applies to any ONNX-based inference pipeline.

# Gaze Redirector Bootstrap

Location: `/home/joe/gaze-redirector/` on Jetson AGX Orin (ubuntu @ 100.117.93.67).

## Architecture

Camera → YuNet Face Detect (OpenCV DNN CUDA) → L2CS-Net Gaze Estimate (TensorRT FP16) → Eye Crop → CUDA Warp & Blend → H.264 UDP → Pop!_OS v4l2loopback virtual webcam.

## Bootstrap Steps

```bash
ssh joe@ubuntu
cd /home/joe/gaze-redirector
export PATH=$HOME/.local/bin:$PATH
```

### 1. Download YuNet face detector

```bash
wget -O models/face_detection_yunet_2023mar.onnx \
  https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx
```

### 2. Get L2CS-Net ONNX gaze model

Uses MobileGaze ResNet-50 from yakhyo/gaze-estimation (MIT license):

```bash
wget -O models/l2cs_gaze.onnx \
  https://github.com/yakhyo/gaze-estimation/releases/download/weights/resnet50_gaze.onnx
```

**Critical:** This model uses **448×448 input**, not 224×224. The config must be updated.

### 3. Compile TensorRT FP16 engine

```bash
/usr/src/tensorrt/bin/trtexec \
    --onnx=models/l2cs_gaze.onnx \
    --saveEngine=models/gaze_estimation_l2cs.engine \
    --fp16
```

**Pitfall — TensorRT 10.x:** The `--workspace` flag was removed. Static-shape ONNX models don't need `--minShapes/--optShapes/--maxShapes`.

Performance: 420 FPS, 2.5ms latency (GPU compute: 2.4ms).

### 4. Fix config.py input size

```python
gaze_input_size: Tuple[int, int] = (448, 448)  # was 224
```

### 5. CUDA runtime fix (Jetson-specific)

The Jetson has CUDA 12.6 system libraries. The venv must use matching cuda-python:

```bash
source .venv/bin/activate
uv pip install 'cuda-python>=12.6,<13'
```

**Pitfall — cuda-python 13.x:** PyPI installs 13.x by default, which fails with `cudaErrorInsufficientDriver: 35` because the L4T kernel driver is CUDA 12.6.

**Pitfall — cudaMemcpy enum API change:** In cuda-python 12.x, memcpy direction enums moved into a proper enum class:
- `runtime.cudaMemcpyHostToDevice` → `runtime.cudaMemcpyKind.cudaMemcpyHostToDevice`
- `runtime.cudaMemcpyDeviceToHost` → `runtime.cudaMemcpyKind.cudaMemcpyDeviceToHost`

Patch `src/trt_gaze_engine.py` accordingly.

## Running

```bash
cd /home/joe/gaze-redirector
source .venv/bin/activate
uv run python src/main.py
```

On Pop!_OS receiver:
```bash
cd /home/joe/gaze-redirector
./scripts/receive_orin_stream.sh
```

This creates `/dev/video10` ("Orin-Gaze-Cam") via v4l2loopback — usable in OBS, Discord, Chrome.

## Config

`config.py` tunables:
- `target_ip` / `target_port` — UDP destination (default 192.168.1.100:5004)
- `camera_source` — "v4l2" | "csi" | "file"
- `camera_device` — e.g. `/dev/video0`
- `redirect_scale: 0.40` — pupil shift magnitude (0..1)
- `eye_roi_scale: 1.6` — eye patch crop multiplier

## Model Details

- **Face:** YuNet 2023mar (OpenCV Zoo), 320×320 input, CUDA-accelerated
- **Gaze:** MobileGaze ResNet-50 L2CS-Net, 92 MB ONNX → TensorRT engine, output: yaw[1,90] + pitch[1,90] classification bins, mapped to [-90°, +90°]

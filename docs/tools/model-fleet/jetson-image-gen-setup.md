# Setting Up Image Generation on Jetson AGX Orin

The Orin runs JetPack 6.2 (L4T 36.5, CUDA 12.6, TensorRT 10.3) with 64GB unified memory.

## PyTorch with CUDA (Critical)

**All pre-built PyTorch wheels for JetPack 6.2 are CPU-only.** The jetson-ai-lab index, NVIDIA redist, and PyPI all ship CUDA-disabled builds. The ONLY known working CUDA wheel is from `Shattered217/Jetson-Orin-Nano-Wheels`:

```bash
# Download and install
wget https://github.com/Shattered217/Jetson-Orin-Nano-Wheels/releases/download/6.2.1rc1/torch-2.3.0a0+git97ff6cf-cp310-cp310-linux_aarch64.whl
pip3 install --force-reinstall torch-2.3.0a0+git97ff6cf-cp310-cp310-linux_aarch64.whl
```

**⚠️ Never use `--index-url https://pypi.jetson-ai-lab.io/jp6/cu126`** — all wheels there trigger `CUBLAS_STATUS_ALLOC_FAILED` because cuBLAS can't initialize.

### cuDSS dependency

The cuDSS library (`libcudss.so.0`) is already installed via pip package `nvidia-cudss-cu12` but is NOT in the default library path. Fix:

```bash
export LD_LIBRARY_PATH=$HOME/.local/lib/python3.10/site-packages/nvidia/cu12/lib:$LD_LIBRARY_PATH
# Add to ~/.bashrc for persistence
echo 'export LD_LIBRARY_PATH=$HOME/.local/lib/python3.10/site-packages/nvidia/cu12/lib:$LD_LIBRARY_PATH' >> ~/.bashrc
```

Verify: `python3 -c "import torch; print(torch.cuda.is_available())"` → `True`

## Dependencies for SDXL

```bash
# Use uv where possible, but the PyTorch CUDA wheel requires pip (uv needs a venv)
uv pip install diffusers transformers accelerate safetensors --system
uv pip install --upgrade Pillow scipy --system
```

If any import fails with `ModuleNotFoundError`, check `pip3 list` for version conflicts with system packages (common: Pillow, scipy, numpy).

## Prompt Engineering Pitfalls

### CLIP 77-token limit

SDXL's CLIP text encoder silently truncates prompts beyond 77 tokens.
The tail of your prompt is simply dropped — no error, no warning.
You only see it in the console log:

```
Token indices sequence length is longer than the specified maximum
sequence length for this model (134 > 77).
The following part of your input was truncated because CLIP can only
handle sequences up to 77 tokens: ['... everything after token 77 ...']
```

**Mitigation:**
- Keep prompts under 77 tokens (~50-60 words). Use `python3 -c "print(len('your prompt here'.split()))"` to check.
- Put the most important visual elements FIRST — they survive truncation.
- Details, style descriptors, and background elements go at the end (may be dropped).
- If you absolutely need a longer prompt, split into two images or use SDXL's dual text encoder feature (not available in base).

### Text rendering

SDXL cannot reliably render text in images. "CEASEFIRE" on a floating paper,
labels on maps, speech bubble text — these will be garbled. Plan for text to
be added in post-processing or rely on purely visual storytelling.

### Political/editorial cartoon style

SDXL has limited understanding of "editorial cartoon" as a style. The ink-wash
look often drifts toward painterly or semi-photorealistic. Use style anchors:
"bold ink lines, The Economist editorial cartoon, satirical illustration, ink wash"
early in the prompt. Add "cartoon" late as a fallback anchor, but expect it may
not survive CLIP truncation.

For the full editorial cartoon workflow (article extraction → prompt distillation → Orin deployment → delivery), see the `editorial-cartoon` skill.

## Original: SDXL Memory

The Orin has 65.9GB unified VRAM. SDXL in float16 at 1024×1024 with CPU offloading and attention slicing should fit comfortably. If OOM errors persist, these are the flags to tune:

```python
pipe.enable_model_cpu_offload()        # Moves components between CPU/GPU
pipe.enable_attention_slicing()         # Reduces peak attention memory
pipe.vae.enable_slicing()               # Tile-based VAE decoding  
pipe.vae.enable_tiling()                # Tile-based VAE encoding
```

For 2048×2048 generation, switch to SDXL Turbo (1-4 steps instead of 20-50).

## Alternative: TensorRT Stable Diffusion

If PyTorch is unstable, the Orin has TensorRT 10.3 working (verified at 420 FPS for gaze estimation). NVIDIA's TensorRT Stable Diffusion demo runs in Docker:

```bash
jetson-containers run $(jetson-containers list | grep diffusers | head -1 | awk '{print $1}')
```

But the docker container needs `--runtime=nvidia` and GPU passthrough which may require sudo.

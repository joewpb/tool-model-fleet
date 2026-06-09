# model-fleet

Query Joe's Tailnet model fleet. Search by capability, size, context window, device, or tag. Use this before routing inference tasks to find the right model.

---

## Narrative

# Model Fleet Query

Joe has 12 AI models (11 LLMs + 1 CV pipeline) across 2 Tailnet devices, plus the RealESRGAN API and Gaze Redirector vision services. Model cards live at `~/.hermes/model-cards/` with YAML frontmatter — machine-parseable metadata so any AI can route to the right model.

## Quick Reference

| Task | Best Model | Fallback |
|---|---|---|
| General chat | `qwen3-abliterated:32b` | `gemma4:31b` |
| Code generation | `qwen2.5-coder-abliterate:32b` | `gemma4:26b` |
| Deep reasoning | `deepseek-r1-abliterated:32b` | `qwen3-abliterated:32b` |
| Vision / multimodal | `gemma4:26b` | `gemma4:31b` |
| Creative writing | `supergemma4-26b-uncensored` | `qwen3-abliterated:32b` |
| Tool-heavy workflows | `gemma4:31b` | `qwen3-abliterated:32b` |
| Embeddings / RAG | `nomic-embed-text` | (only option) |
| Quick/cpu-friendly | `llama3.2-abliterate:3b` | `qwen2.5-coder:1.5b` |
| Eye contact / video gaze | **Gaze Redirector** (CV pipeline) | — |
| Photo upscaling | **RealESRGAN x4plus** | x2plus |

## Query Tool

```bash
cd ~/.hermes/model-cards
python3 query.py "vision + tools"              # Find multimodal tool-users
python3 query.py "code, uncensored"            # Code + uncensored
python3 query.py "embedding"                   # Embedding-only models
python3 query.py "128k"                        # 128K+ context models
python3 query.py "" --uncensored-only          # All uncensored models
python3 query.py "" --max-size 5 --sort size   # Under 5GB
python3 query.py "" --device ubuntu --json     # JSON output for programmatic use
python3 query.py "vision" --count              # Just the count
```

## Device Layout

- **ubuntu** (100.117.93.67): **NVIDIA Jetson AGX Orin 64GB** (JetPack 6.x, CUDA 12.6, TensorRT 10.3) — the workhorse. 10 Ollama models + RealESRGAN API + Gaze Redirector. Unified memory architecture. SSH: `ssh joe@ubuntu`
- **pop-os** (100.95.23.85): 1 model (qwen2.5-coder:1.5b). Ollama bound to `0.0.0.0:11434`. SSH: `ssh joe@pop-os`
- **hermes** (100.103.42.109): no local Ollama, routes inference to ubuntu and pop-os via custom_providers

## Related Services on Ubuntu

- **RealESRGAN API** — image super-resolution at `http://100.117.93.67:7860`. Two ONNX models (x2plus, x4plus). See `realsrgan-upscaling` skill for usage and tile-size debugging.
- **Gaze Redirector** — real-time eye-contact correction pipeline. L2CS-Net (ResNet-50) via TensorRT FP16 at 420 FPS / 2.5ms. Outputs H.264 UDP stream → Pop!_OS virtual webcam. See `references/gaze-redirector-bootstrap.md` for setup details.
- **SDXL Image Generation** — Stable Diffusion XL on the Orin via diffusers + PyTorch 2.3 CUDA. See `references/jetson-image-gen-setup.md` for the critical PyTorch CUDA workaround (all JetPack 6.2 pre-built wheels are CPU-only — use the Shattered217 wheel). See `references/editorial-cartoon-workflow.md` for the end-to-end news→cartoon pipeline.

## Routing to a Model

### Via Hermes (direct model switching)

All 11 Ollama models are registered as custom providers in `~/.hermes/config.yaml`:

```yaml
custom_providers:
  - name: "Ollama Ubuntu"
    base_url: "http://100.117.93.67:11434/v1"
    env_vars: {}
    models:
      gemma4:31b:
        context_length: 262144
      gemma4:31b-32k:
        context_length: 32768
      gemma4:26b:
        context_length: 262144
      gemma4-26b-32k:latest:
        context_length: 32768
      "hf.co/Jiunsong/supergemma4-26b-uncensored-gguf-v2:latest":
        context_length: 262144
        display_name: supergemma4-26b-uncensored
      huihui_ai/qwen3-abliterated:32b:
        context_length: 40960
      huihui_ai/qwen2.5-coder-abliterate:32b:
        context_length: 32768
      huihui_ai/deepseek-r1-abliterated:32b:
        context_length: 131072
      huihui_ai/llama3.2-abliterate:3b:
        context_length: 131072
      nomic-embed-text:latest:
        context_length: 8192
        api_mode: embeddings

  - name: "Ollama Pop-OS"
    base_url: "http://100.95.23.85:11434/v1"
    env_vars: {}
    models:
      qwen2.5-coder:1.5b:
        context_length: 32768
```

After adding/removing models from this list, restart the gateway or start a new session. Then `/model` in chat or `hermes model` in CLI to switch.

**Pitfall — tag suffixes:** Always match the exact Ollama tag. Some models use `:latest` (e.g., `gemma4-26b-32k:latest`), others don't. Run `ssh joe@ubuntu "ollama list"` to verify names before adding.

**Pitfall — YAML quoting:** Model names with `/` or `:` that aren't the final `:tag` must be quoted in YAML (e.g., `"hf.co/Jiunsong/supergemma4-26b-uncensored-gguf-v2:latest"`). Without quotes YAML interprets the first `:` as a key-value separator.

**Pitfall — Ollama bind address:** On devices with `OLLAMA_HOST=127.0.0.1`, Ollama is inaccessible from the Tailnet. Fix by changing to `0.0.0.0:11434` in the systemd unit file (user-level: `~/.config/systemd/user/ollama.service`) and restarting:
```bash
sed -i 's/OLLAMA_HOST=127.0.0.1:11434/OLLAMA_HOST=0.0.0.0:11434/' ~/.config/systemd/user/ollama.service
systemctl --user daemon-reload && systemctl --user restart ollama
```

### Via Ollama CLI (raw)

```bash
ssh joe@ubuntu "ollama run qwen3-abliterated:32b 'Summarize this...'"
```

### Via OpenAI-compatible API

```bash
curl http://100.117.93.67:11434/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"gemma4:26b","messages":[{"role":"user","content":"..."}]}'
```

## Updating Cards

When adding/removing models, update the individual `.md` card files AND the `fleet.md` summary. Run `python3 query.py ""` to verify all cards parse correctly.

To add a new model: copy any existing `.md`, edit the YAML frontmatter and description, save. The query tool auto-discovers all `.md` files in the directory.

**Known issue — query.py sort bug**: Running `query.py ""` or `query.py "" --json` crashes with `TypeError: '<' not supported between instances of 'int' and 'str'` when the default sort key is used. Workaround: always pass an explicit `--sort` flag (e.g., `--sort size`).

## Cloud Image Gen Fallback

Hermes `image_generate()` is configured to use xAI (Grok Imagine Image) via `image_gen.provider: xai` in config.yaml. **The xAI API key is currently invalid** — generation will fail with a 400 error. Do not attempt cloud image generation.

**Fallback**: Route all image generation to the Orin SDXL pipeline (see `references/editorial-cartoon-workflow.md`). If the user asks for an image, go directly to Orin — do not try `image_generate()` first.

## Hermes Integration

Models are configured as `custom_providers` in `~/.hermes/config.yaml`. See `references/hermes-custom-providers.md` for the full config format, Ollama API matching, and verification steps.

---

## Architecture

### Inputs

### Outputs

### Dependencies
_None specified_

### Data Flow

```mermaid
flowchart LR
    subgraph Inputs
    end

    subgraph Processing
        P[model-fleet]
    end

    subgraph Outputs
    end

```


---

## Provenance

| Field | Value |
|-------|-------|
| Hermes Run ID | discovery |
| Payload Hash | f835bf2ba1ff010b7d7176887f52193640631d2a91bd649606516e45048fdc6d |
| Source Path | /home/hermes/.hermes/skills/mlops/model-fleet |
| Published At | 2026-06-08T23:56:32Z |
| Kind | tool |
| Destination | new_repo |
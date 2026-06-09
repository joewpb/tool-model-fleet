# Hermes Custom Providers: Adding Ollama Models

How to add Ollama models from Tailnet devices to Hermes Agent's `custom_providers`.

## Config Format

In `~/.hermes/config.yaml`, add a `custom_providers` list:

```yaml
custom_providers:
  - name: "Ollama Ubuntu"
    base_url: "http://100.117.93.67:11434/v1"
    env_vars: {}
    models:
      gemma4:31b:
        context_length: 262144
      qwen3-abliterated:32b:
        context_length: 40960
      nomic-embed-text:latest:
        context_length: 8192
        api_mode: embeddings
```

## Key Points

- **base_url** must end with `/v1` for Ollama's OpenAI-compatible API
- Model names MUST match `ollama list` EXACTLY, including `:latest` tags
- Use `display_name` for ugly HF model names: `hf.co/.../model:latest` → `supergemma4-26b-uncensored`
- `api_mode: embeddings` for embedding-only models (nomic-embed-text)
- Changes take effect after gateway restart (`/restart` in chat)

## Verification

```python
import yaml, requests
with open('~/.hermes/config.yaml') as f:
    config = yaml.safe_load(f)
models = set(config['custom_providers'][0]['models'].keys())
r = requests.get("http://100.117.93.67:11434/api/tags")
ollama = {m['name'] for m in r.json()['models']}
print(f"Missing: {models - ollama}")
print(f"Extra: {ollama - models}")
```

## Device Addresses

| Device | Tailscale IP | Ollama Port |
|--------|-------------|-------------|
| Ubuntu (Jetson Orin) | 100.117.93.67 | 11434 |
| Pop-OS | 100.95.23.85 | 11434 |

Ollama must be bound to `0.0.0.0` (not `127.0.0.1`) for Tailscale access. Check with `systemctl --user show ollama | grep OLLAMA_HOST`.

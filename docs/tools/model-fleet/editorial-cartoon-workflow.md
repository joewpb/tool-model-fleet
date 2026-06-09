# Editorial Cartoon Workflow

End-to-end pipeline: news article → editorial cartoon → delivery. Run on the Jetson Orin.

## Step-by-Step

1. **Extract article** with `web_extract(url)`. Get the key players, conflict, and outcome.
2. **Craft a cartoon prompt** following the design rules below.
3. **Send script to Orin**: `scp` the script, `ssh` to run it.
4. **Pull back**: `scp` the PNG to `/tmp/` and deliver via `MEDIA:`.

## Prompt Design Rules

Follow these rules to produce effective editorial cartoons:

- **Style directive**: Always start with `"editorial political cartoon, bold ink lines, satirical illustration"` or `"editorial political cartoon in bold ink-and-wash style, dramatic illustration"`. This pushes SDXL toward the right aesthetic.
- **Scene composition**: Use clear visual metaphors — phone calls for diplomatic tension, maps for geography, bombs with X marks for stopped actions, speech bubbles for key quotes.
- **Censor profanity**: Replace curse words with innocuous versions (e.g., "YOURE CRAZY" instead of "You're fucking crazy"). SDXL may refuse profanity.
- **Include the resolution**: Always show the outcome — a ceasefire paper, a crossed-out bomb, a dove. News cartoons tell what *didn't* happen as much as what did.
- **Hidden third parties**: If a country/actor is watching from the sidelines (e.g., Iran during US-Israel talks), put them in the background peeking.
- **SDXL parameters**: `num_inference_steps=30`, `guidance_scale=8.0`, `height=1024`, `width=1024`. `attention_slicing()` and VAE `enable_tiling()` are mandatory for Orin memory.
- **Negative prompt**: Always use `"photograph, realistic, photo, blurry, low quality, text, watermark, signature, 3D render, anime, cute, deformed"`

## Critical Pitfall: CLIP Token Limit

**SDXL's CLIP text encoder truncates at 77 tokens.** If your prompt is too long, the last third gets silently dropped. Symptoms:
- Key elements from the end of the prompt don't appear
- The background/secondary characters are missing
- The prompt log shows: `"Token indices sequence length is longer than the specified maximum sequence length"`

**Fix**: Keep the prompt under ~70 words. Put the most important scene elements first. Background detail, secondary characters, and style directives go at the end (will be truncated if unavoidable).

## Critical Pitfall: Tailscale SSH Re-auth

Tailscale SSH may demand periodic re-authentication:
```
# Tailscale SSH requires an additional check.
# To authenticate, visit: https://login.tailscale.com/a/...
```
When this happens, send the auth URL to the user and wait. Retry `ssh joe@ubuntu "echo ok"` to confirm.

## Script Template

Use the template at `templates/sdxl-generate.py`. Copy it, replace the prompt and output filename, scp to `/home/joe/` on the Orin, and run.

## Performance

| Metric | Value |
|---|---|
| Resolution | 1024×1024 |
| Inference steps | 30 |
| Time per step | ~1.18s |
| Total time | ~35s |
| Output size | ~1.7 MB PNG |
| GPU memory | Unified (Orin 64GB), attention_slicing required |

import torch
from diffusers import StableDiffusionXLPipeline

pipe = StableDiffusionXLPipeline.from_pretrained(
    "stabilityai/stable-diffusion-xl-base-1.0",
    torch_dtype=torch.float16,
    use_safetensors=True,
    variant="fp16",
).to("cuda")
pipe.enable_attention_slicing()
pipe.vae.enable_tiling()

prompt = "REPLACE_WITH_YOUR_PROMPT"
negative_prompt = "photograph, realistic, photo, blurry, low quality, text, watermark, signature, 3D render, anime, cute, deformed"

image = pipe(
    prompt=prompt,
    negative_prompt=negative_prompt,
    num_inference_steps=30,
    guidance_scale=8.0,
    height=1024,
    width=1024,
).images[0]

output_path = "/home/joe/REPLACE_WITH_OUTPUT_FILENAME.png"
image.save(output_path)
print(f"DONE: {output_path}")

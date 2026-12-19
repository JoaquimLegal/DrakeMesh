"""An isolated text-to-image stage. Its process releases GPU memory before 3D."""
import sys
from pathlib import Path

from .setup import prepare as prepare_checkout


def prepare(root):
    return prepare_checkout(
        root, "ssd-1b", None, "60987f37e94cd59c36b1cba832b9f97b57395a10",
        ("diffusers==0.33.1", "transformers==4.48.3", "huggingface-hub==0.30.2",
         "accelerate==1.1.1", "safetensors>=0.4.3"),
    )


def render(job):
    import json

    import torch
    from diffusers import StableDiffusionXLPipeline

    request = json.loads((job / "request.json").read_text())
    pipe = StableDiffusionXLPipeline.from_pretrained(
        "segmind/SSD-1B", revision="60987f37e94cd59c36b1cba832b9f97b57395a10",
        torch_dtype=torch.float16, variant="fp16", use_safetensors=True, token=False,
    )
    pipe.enable_model_cpu_offload()
    pipe.enable_vae_slicing()
    prompt = ("Single isolated 3D asset reference, centered, full object visible, three-quarter view, "
              "plain light gray background, neutral studio lighting. " + request["prompt"])
    with torch.inference_mode():
        result = pipe(prompt, width=768, height=768, num_inference_steps=24, guidance_scale=7,
                      generator=torch.Generator(device="cpu").manual_seed(request["seed"]))
    result.images[0].save(job / "input.png")


if __name__ == "__main__":
    render(Path(sys.argv[1]))

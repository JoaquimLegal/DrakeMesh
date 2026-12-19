import os
from pathlib import Path

from .setup import prepare as prepare_checkout


SOURCE = "ff21fc491b4dc5314bf6734c7c0dabd86b5f5bb2"
WEIGHTS = "f0c9a8ffd62cb1bbc8a7a53c9f87a0be1b6be778"
PACKAGES = (
    "einops==0.7.0", "jaxtyping==0.2.31", "omegaconf==2.3.0",
    "transformers==4.48.3", "open_clip_torch==2.24.0", "trimesh==5.2.2",
    "numpy>=1.26,<2.3", "huggingface-hub==0.30.2", "rembg[cpu]==2.0.65",
    "pynanoinstantmeshes==0.0.3", "gpytoolbox==0.3.7",
)


def prepare(root, engine):
    identity = Path(os.environ.get("HF_HOME", "~/.cache/huggingface")).expanduser()
    token_file = Path(os.environ.get("HF_TOKEN_PATH", identity / "token"))
    token = os.environ.get("HF_TOKEN") or (token_file.read_text().strip() if token_file.is_file() else None)
    # A lightweight request tests the account before compiling the native modules.
    if not token:
        raise ValueError("Set HF_TOKEN in the runtime after accepting the Stable Fast 3D weight license.")
    return prepare_checkout(
        root, engine.id, "https://github.com/stability-ai/stable-fast-3d.git",
        SOURCE, PACKAGES, ("./texture_baker", "./uv_unwrapper"),
    )


def generate(engine, job, request, output):
    from huggingface_hub import snapshot_download
    from PIL import Image
    import rembg
    import torch
    from sf3d.system import SF3D
    from sf3d.utils import remove_background, resize_foreground

    weights = snapshot_download(engine.weights, revision=WEIGHTS,
                                allow_patterns=["config.yaml", "model.safetensors"])
    model = SF3D.from_pretrained(weights, config_name="config.yaml", weight_name="model.safetensors")
    model.to("cuda").eval()
    with Image.open(job / "input.png") as source:
        image = source.convert("RGBA")
    if image.getchannel("A").getextrema() == (255, 255):
        session = rembg.new_session(providers=["CPUExecutionProvider"])
        image = remove_background(image, session)
    if image.getchannel("A").getbbox() is None:
        raise ValueError("No foreground detected in the image.")
    image.save(job / "foreground.png")
    image = resize_foreground(image, 0.85)
    options = request["options"]
    with torch.inference_mode(), torch.autocast(
        "cuda", dtype=torch.float16, enabled=request["precision"] == "fp16",
    ):
        mesh, _ = model.run_image(image, bake_resolution=min(options["texture_resolution"] or 1024, 2048),
                                  remesh=options.get("remesh", "none"),
                                  vertex_count=options.get("target_vertices", -1))
    if not len(mesh.faces):
        raise ValueError("Stable Fast 3D returned an empty mesh.")
    mesh.export(output, file_type="glb", include_normals=True)

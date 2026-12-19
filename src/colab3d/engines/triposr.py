import os
import sys
import time
from types import ModuleType

from .setup import prepare as prepare_checkout


PACKAGES = (
    "omegaconf==2.3.0", "einops==0.7.0", "transformers==4.48.3", "trimesh==5.2.2",
    "rembg[cpu]==2.0.65", "huggingface-hub==0.30.2", "imageio", "scikit-image>=0.25,<1",
)


def prepare(root, engine):
    return prepare_checkout(
        root, engine.id, "https://github.com/VAST-AI-Research/TripoSR.git",
        "107cefdc244c39106fa830359024f6a2f1c78871", PACKAGES,
    )


def install_surface_adapter():
    import numpy as np
    import torch
    from skimage.measure import marching_cubes

    def extract(volume, level):
        vertices, faces, _, _ = marching_cubes(
            volume.to(device="cpu", dtype=torch.float32).numpy(),
            level=level, gradient_direction="ascent", allow_degenerate=False,
        )
        # TripoSR reverses the axes returned by torchmcubes.
        return (torch.from_numpy(vertices[:, ::-1].copy()),
                torch.from_numpy(np.ascontiguousarray(faces, dtype=np.int64)))

    surface = ModuleType("torchmcubes")
    surface.marching_cubes = extract
    sys.modules["torchmcubes"] = surface


def generate(engine, job, request, output):
    os.environ.setdefault("USE_TF", "0")
    import numpy as np
    from PIL import Image
    import rembg
    import torch
    from huggingface_hub import snapshot_download
    install_surface_adapter()
    from tsr.system import TSR
    from tsr.utils import remove_background, resize_foreground, to_gradio_3d_orientation

    device = request.get("device", "cuda")
    phases = {}
    started = time.monotonic()
    weights = snapshot_download(engine.weights, revision="5b521936b01fbe1890f6f9baed0254ab6351c04a",
                                allow_patterns=["config.yaml", "model.ckpt"], token=False)
    phases["weights_seconds"] = round(time.monotonic() - started, 2)
    started = time.monotonic()
    model = TSR.from_pretrained(weights, config_name="config.yaml", weight_name="model.ckpt")
    model.renderer.set_chunk_size(4096)
    model.to(device).eval()
    if device == "cuda":
        torch.cuda.synchronize()
    phases["load_seconds"] = round(time.monotonic() - started, 2)
    with Image.open(job / "input.png") as source:
        image = source.convert("RGBA")
    if image.getchannel("A").getextrema() == (255, 255):
        session = rembg.new_session(providers=["CPUExecutionProvider"])
        image = remove_background(image, session)
    if image.getchannel("A").getbbox() is None:
        raise ValueError("No foreground detected in the image.")
    image.save(job / "foreground.png")
    image = np.asarray(resize_foreground(image, 0.85), dtype=np.float32) / 255
    rgb = image[:, :, :3] * image[:, :, 3:] + 0.5 * (1 - image[:, :, 3:])
    started = time.monotonic()
    with torch.inference_mode():
        with torch.autocast("cuda", dtype=torch.float16, enabled=device == "cuda" and request["precision"] == "fp16"):
            latent = model([rgb], device=device)
        if device == "cuda":
            torch.cuda.synchronize()
        phases["network_seconds"] = round(time.monotonic() - started, 2)
        started = time.monotonic()
        resolution = request["options"].get("surface_resolution", 192)
        mesh = model.extract_mesh(latent.float(), True, resolution=resolution)[0]
        if device == "cuda":
            torch.cuda.synchronize()
        phases["surface_seconds"] = round(time.monotonic() - started, 2)
    mesh = to_gradio_3d_orientation(mesh)
    mesh.export(output, file_type="glb")
    return phases

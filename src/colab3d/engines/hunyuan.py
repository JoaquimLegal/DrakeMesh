"""Hunyuan 2.0 Turbo shape models, pinned to the T4 adapter tested previously."""
from .setup import prepare as prepare_checkout


VARIANTS = {
    "hunyuan-2-mini-turbo": (
        "Hunyuan3D-2", "f8db63096c8282cb27354314d896feba5ba6ff8a",
        "f90a0f7df7d5e6f71109cf333f6a95a0ae3194a6", "hunyuan3d-dit-v2-mini-turbo", 5,
    ),
    "hunyuan-2-mv-turbo": (
        "Hunyuan3D-2", "f8db63096c8282cb27354314d896feba5ba6ff8a",
        "3a761b539b29fe4ff64714813aa9560fd66f5de0", "hunyuan3d-dit-v2-mv-turbo", 5,
    ),
}
PACKAGES = (
    "transformers==4.48.3", "diffusers==0.30.0", "accelerate==1.1.1",
    "huggingface-hub==0.30.2", "safetensors>=0.4.4", "omegaconf==2.3.0",
    "einops>=0.7,<1", "trimesh>=4.4,<5", "scikit-image", "opencv-python-headless",
    "pymeshlab", "tqdm", "rembg[cpu]==2.0.65", "xatlas", "pygltflib",
)


def prepare(root, engine):
    repo, commit, *_ = VARIANTS[engine.id]
    return prepare_checkout(root, engine.id, f"https://github.com/Tencent-Hunyuan/{repo}.git",
                            commit, PACKAGES)


def generate(engine, job, request, output):
    import os
    import time

    os.environ.setdefault("USE_TF", "0")
    import torch
    from PIL import Image
    from huggingface_hub import snapshot_download

    from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline

    _, _, revision, subfolder, steps = VARIANTS[engine.id]
    filename = "model.fp16.safetensors"
    start = time.monotonic()
    weights = snapshot_download(engine.weights, revision=revision, token=False,
                                allow_patterns=[f"{subfolder}/config.yaml", f"{subfolder}/{filename}"])
    download = round(time.monotonic() - start, 2)
    start = time.monotonic()
    pipeline = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(
        weights, subfolder=subfolder, device="cuda", dtype=torch.float16, use_safetensors=True,
    )
    torch.cuda.synchronize()
    loading = round(time.monotonic() - start, 2)
    background_session = None

    def prepare_image(path):
        nonlocal background_session
        with Image.open(path) as source:
            image = source.convert("RGBA")
        if image.getchannel("A").getextrema() == (255, 255):
            import rembg
            if background_session is None:
                background_session = rembg.new_session(providers=["CPUExecutionProvider"])
            image = rembg.remove(image, session=background_session)
        if image.getchannel("A").getbbox() is None:
            raise ValueError("No foreground detected in the image.")
        if path.name == "input.png" or path.name == "front.png":
            image.save(job / "foreground.png")
        return image

    if request.get("view_sha256"):
        image = {view: prepare_image(job / f"{view}.png") for view in request["view_sha256"]}
    else:
        image = prepare_image(job / "input.png")
    generator = torch.Generator(device="cuda").manual_seed(request["seed"])
    start = time.monotonic()
    with torch.inference_mode():
        mesh = pipeline(image=image, generator=generator, num_inference_steps=steps,
                        octree_resolution=256, num_chunks=4096)[0]
    torch.cuda.synchronize()
    generation = round(time.monotonic() - start, 2)
    mesh.export(output, file_type="glb")
    return {"weights_seconds": download, "load_seconds": loading, "shape_seconds": generation}

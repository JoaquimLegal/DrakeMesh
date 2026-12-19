"""Experimental TripoSG shape inference with the upstream CPU mesh extraction path."""
import os
import sys
import time
from types import ModuleType

from .setup import prepare as prepare_checkout


REVISION = "2c1c516d22d58db486a058d98d31bb6177344e06"
PACKAGES = (
    "diffusers==0.33.1", "transformers==4.48.3", "huggingface-hub==0.30.2",
    "trimesh==5.2.2", "scikit-image>=0.25,<1", "einops==0.7.0",
    "omegaconf==2.3.0", "peft==0.15.2", "jaxtyping==0.2.38",
    "typeguard==4.4.2", "rembg[cpu]==2.0.65", "accelerate==1.1.1",
)


def prepare(root, engine):
    python, source = prepare_checkout(
        root, engine.id, "https://github.com/VAST-AI-Research/TripoSG.git",
        "fc5c40990181e2a756c4e0b1c2f4d6b5202faf8c", PACKAGES,
    )

    extraction = source / "triposg/inference_utils.py"
    code = extraction.read_text()
    original = "high_res_occupancy[indices[:, 0], indices[:, 1], indices[:, 2]] = values"
    patched = original + ".to(high_res_occupancy.dtype)"
    if patched not in code:
        if code.count(original) != 1:
            raise RuntimeError("The pinned TripoSG hierarchical extraction code changed.")
        target = extraction.with_suffix(".tmp")
        target.write_text(code.replace(original, patched, 1), encoding="utf-8")
        target.replace(extraction)
    return python, source


def generate(engine, job, request, output):
    os.environ.setdefault("USE_TF", "0")
    from PIL import Image
    import rembg
    import torch
    from huggingface_hub import snapshot_download

    # The upstream module imports DiffDMC even for its independent Lewiner path.
    # Fail explicitly if a future change attempts to invoke that CUDA extension.
    def unavailable(*args, **kwargs):
        raise RuntimeError("DiffDMC is unavailable for CPU surface extraction.")

    if "diso" not in sys.modules:
        module = ModuleType("diso")
        module.DiffDMC = unavailable
        sys.modules["diso"] = module

    from triposg.pipelines.pipeline_triposg import TripoSGPipeline

    started = time.monotonic()
    weights = snapshot_download(engine.weights, revision=REVISION, token=False)
    download = round(time.monotonic() - started, 2)
    started = time.monotonic()
    pipeline = TripoSGPipeline.from_pretrained(weights, torch_dtype=torch.float16)
    pipeline.model_cpu_offload_seq = "image_encoder_dinov2->transformer->vae"
    pipeline.enable_model_cpu_offload(device="cuda")
    load = round(time.monotonic() - started, 2)
    with Image.open(job / "input.png") as source:
        reference = source.convert("RGBA")
    alpha = reference.getchannel("A")
    if alpha.getextrema() == (255, 255):
        session = rembg.new_session(providers=["CPUExecutionProvider"])
        reference = rembg.remove(reference, session=session)
        alpha = reference.getchannel("A")
    box = alpha.getbbox()
    if not box:
        raise ValueError("No foreground detected in the image.")
    reference.save(job / "foreground.png")
    reference = reference.crop(box)
    side = round(max(reference.size) * 1.18)
    white = Image.new("RGBA", (side, side), (255, 255, 255, 255))
    white.alpha_composite(reference, ((side - reference.width) // 2, (side - reference.height) // 2))
    started = time.monotonic()
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        result = pipeline(
            white.convert("RGB"), num_inference_steps=25,
            generator=torch.Generator(device="cuda").manual_seed(request["seed"]),
            use_flash_decoder=False, dense_octree_depth=7, hierarchical_octree_depth=8,
        ).meshes[0]
    torch.cuda.synchronize()
    generation = round(time.monotonic() - started, 2)
    result.export(output, file_type="glb")
    return {"weights_seconds": download, "load_seconds": load, "shape_seconds": generation}

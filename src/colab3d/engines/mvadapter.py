"""Texture an existing mesh with MV-Adapter SD2.1."""
import gc
import os
import sys
from pathlib import Path
import time

from .setup import prepare as prepare_checkout

SOURCE = "4277e0018232bac82bb2c103caf0893cedb711be"
BASE = "sd-research/stable-diffusion-2-1-base"
BASE_REVISION = "0708cecd370b4d1c3a6ff3f7332f5e9aea78896f"
ADAPTER_REVISION = "6de4033df6b53366f3c009d22f5ec434bb55e59f"
PACKAGES = (
    "diffusers==0.33.1", "transformers==4.48.3", "huggingface-hub==0.30.2",
    "peft==0.15.2", "accelerate==1.1.1", "trimesh==5.2.5", "einops", "omegaconf",
    "jaxtyping==0.2.38", "typeguard==4.4.2", "controlnet_aux==0.0.10", "sentencepiece", "timm", "kornia==0.9.2",
    "gltflib==1.0.13", "pymeshlab==2025.7.post1", "spandrel==0.4.1", "open3d==0.20.0", "cvcuda-cu12==0.20.0",
)
RASTERIZER = "git+https://github.com/NVlabs/nvdiffrast.git@253ac4fcea7de5f396371124af597e6cc957bfae"


def prepare(root, engine):
    return prepare_checkout(root, engine.id, "https://github.com/huanngzh/MV-Adapter.git",
                            SOURCE, PACKAGES, (RASTERIZER,))


def materialize_fp16(snapshot, target):
    """Give the upstream loader default basenames, backed by pinned FP16 files."""
    target.mkdir(exist_ok=True)
    for source in snapshot.rglob("*"):
        if source.is_file():
            name = str(source.relative_to(snapshot)).replace(".fp16.safetensors", ".safetensors")
            path = target / name
            path.parent.mkdir(parents=True, exist_ok=True)
            if not path.is_file():
                path.symlink_to(source.resolve())


def generate(engine, job, request, output):
    os.environ.setdefault("USE_TF", "0")
    os.environ.setdefault("MAX_JOBS", "2")
    os.environ["PATH"] = str(Path(sys.executable).parent) + os.pathsep + os.environ.get("PATH", "")
    from huggingface_hub import snapshot_download
    from scripts.inference_ig2mv_sd import prepare_pipeline, run_pipeline
    from mvadapter.utils import make_image_grid
    import torch
    import pymeshlab

    # The pinned upstream adapter uses the old name even when preprocessing is disabled.
    if not hasattr(pymeshlab, "Percentage"):
        pymeshlab.Percentage = pymeshlab.PercentageValue
    from mvadapter.pipelines.pipeline_texture import ModProcessConfig, TexturePipeline

    start = time.monotonic()
    snapshot = Path(snapshot_download(
        BASE, revision=BASE_REVISION, token=False,
        allow_patterns=["model_index.json", "*/*.json", "tokenizer/*", "*/*.fp16.safetensors"],
    ))
    adapter = snapshot_download(engine.weights, revision=ADAPTER_REVISION, token=False,
                                allow_patterns=["mvadapter_ig2mv_sd21.safetensors"])
    staged = job / "base-sd21"
    materialize_fp16(snapshot, staged)
    prepare_seconds = round(time.monotonic() - start, 2)
    start = time.monotonic()
    pipeline = prepare_pipeline(str(staged), None, None, None, adapter, None, 6, "cuda", torch.float16)
    with torch.inference_mode():
        images, _, _, _ = run_pipeline(
            pipeline, str(job / "mesh.glb"), 6, request.get("texture_prompt") or "high quality detailed material",
            str(job / "input.png"), 512, 512, 25, 3., request["seed"], device="cuda",
        )
    views = job / "synthesized.png"
    make_image_grid(images, rows=1).save(views)
    del pipeline, images
    gc.collect()
    torch.cuda.empty_cache()
    synthesis = round(time.monotonic() - start, 2)
    start = time.monotonic()
    painting = TexturePipeline(None, None, "cuda")
    with torch.inference_mode():
        result = painting(
            mesh_path=str(job / "mesh.glb"), save_dir=str(job), save_name="mvadapter",
            uv_unwarp=True, preprocess_mesh=False, uv_size=1024, rgb_path=str(views),
            rgb_process_config=ModProcessConfig(view_upscale=False, inpaint_mode="none"),
            camera_azimuth_deg=[0, 90, 180, 270, 180, 180],
        )
    if not result.shaded_model_save_path:
        raise RuntimeError("MV-Adapter did not return a textured GLB.")
    Path(result.shaded_model_save_path).replace(output)
    return {"weights_seconds": prepare_seconds, "synthesized_views_seconds": synthesis,
            "paint_seconds": round(time.monotonic() - start, 2)}

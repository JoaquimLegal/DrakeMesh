"""Isolated tools for deriving surface maps from a color texture."""
import os
import shutil
import subprocess
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

from .common import digest, write_json

DEEPBUMP_REVISION = "fad19ba87daed12b1d0410a57e74f3d79e82f78d"
DEEPBUMP_ARCHIVE = f"https://codeload.github.com/HugoTini/DeepBump/zip/{DEEPBUMP_REVISION}"
DEEPBUMP_SHA256 = "8b82be533a725bb59b97a43f6da91272a6e2256f9dc8f0da4e1fb8ebc7acdc73"
DEPENDENCIES = ("numpy==2.2.6", "onnxruntime==1.23.2", "imageio==2.37.2", "pillow==12.0.0")


def prepare():
    from .jobs import locked, root

    directory = root() / "texture-engines" / f"deepbump-{DEEPBUMP_REVISION[:12]}"
    directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    with locked(directory / "setup.lock"):
        source = directory / "source"
        cli = source / "cli.py"
        python = directory / "venv/bin/python"
        marker = directory / "ready.json"
        if cli.is_file() and python.is_file() and marker.is_file():
            return python, cli
        uv = shutil.which("uv")
        if not uv:
            raise RuntimeError("uv is required to set up the isolated DeepBump environment.")
        marker.unlink(missing_ok=True)
        if not cli.is_file():
            with tempfile.TemporaryDirectory(dir=directory) as temporary:
                work = Path(temporary)
                archive = work / "deepbump.zip"
                request = urllib.request.Request(DEEPBUMP_ARCHIVE, headers={"User-Agent": "DrakeMesh"})
                with urllib.request.urlopen(request, timeout=40) as response, archive.open("wb") as out:
                    shutil.copyfileobj(response, out)
                if digest(archive) != DEEPBUMP_SHA256:
                    raise ValueError("DeepBump source archive SHA-256 mismatch.")
                with zipfile.ZipFile(archive) as package:
                    # The archive hash pins the complete listing and executables.
                    package.extractall(work)
                extracted = work / f"DeepBump-{DEEPBUMP_REVISION}"
                extracted.rename(source)
        if not python.is_file():
            subprocess.run([uv, "venv", "--python", sys.executable, directory / "venv"],
                           check=True, timeout=140, stdout=sys.stderr)
        subprocess.run([uv, "pip", "install", "--python", python, *DEPENDENCIES],
                       check=True, timeout=180, stdout=sys.stderr)
        write_json(marker, {"revision": DEEPBUMP_REVISION, "archive_sha256": DEEPBUMP_SHA256,
                            "dependencies": DEPENDENCIES})
        return python, cli


def generate(source, output, detail_size=1024, upscale=0, name="surface", prepared=None):
    """Call the separately licensed DeepBump command without importing its code."""
    from PIL import Image, ImageOps

    if detail_size not in (256, 512, 1024, 2048) or upscale not in (0, 2, 4):
        raise ValueError("Unsupported texture size or upscale factor.")
    if upscale * detail_size > 4096:
        raise ValueError("Upscaled textures are limited to 4096 px.")
    source = Path(source).expanduser().resolve()
    output = Path(output).expanduser().resolve()
    filenames = {"normal": f"{name}-normal.png", "height": f"{name}-height.png"}
    if upscale:
        filenames["upscaled_color"] = f"{name}-color-{upscale}x.png"
    if any((output / file).exists() for file in filenames.values()):
        raise ValueError("Texture maps already exist at this destination.")
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".materials-", dir=output) as temporary:
        work = Path(temporary)
        prepared_color = work / "color.png"
        with Image.open(source, formats=["PNG", "JPEG", "WEBP"]) as opened:
            if opened.width * opened.height > 24_000_000 or min(opened.size) < 4:
                raise ValueError("Texture source must have 4 px per side and at most 24 megapixels.")
            image = ImageOps.exif_transpose(opened).convert("RGB")
            image.thumbnail((detail_size, detail_size), Image.Resampling.LANCZOS)
            image.save(prepared_color)
        python, cli = prepared or prepare()

        def run(stage_input, result, operation, *arguments):
            command = [python, cli, stage_input, result, operation, *arguments]
            taskset = shutil.which("taskset")
            if taskset and hasattr(os, "sched_getaffinity"):
                cpus = sorted(os.sched_getaffinity(0))[:4]
                command = [taskset, "-c", ",".join(map(str, cpus)), *command]
            proc = subprocess.run(command, cwd=Path(cli).parent, timeout=240, capture_output=True, text=True)
            if proc.returncode:
                raise RuntimeError(f"DeepBump {operation} failed. {proc.stderr[-1000:]}")
            with Image.open(result, formats=["PNG"]) as data:
                scale = upscale if operation == "lowres_to_highres" else 1
                if data.size != tuple(edge * scale for edge in image.size):
                    raise ValueError(f"DeepBump returned unexpected dimensions for {operation}.")
                data.verify()

        normal = work / filenames["normal"]
        run(prepared_color, normal, "color_to_normals", "--color_to_normals-overlap", "MEDIUM")
        run(normal, work / filenames["height"], "normals_to_height")
        if upscale:
            run(prepared_color, work / filenames["upscaled_color"], "lowres_to_highres",
                "--lowres_to_highres-scale_factor", f"x{upscale}")
        for filename in filenames.values():
            (work / filename).replace(output / filename)

    return {"engine": "deepbump", "model_revision": DEEPBUMP_REVISION, "size": list(image.size),
            "files": {key: str(output / name) for key, name in filenames.items()},
            "maps_inferred_from_color": True}


def main():
    # Called by Blender in the original DrakeMesh Python environment.
    source, output, detail_size, name, python, cli = sys.argv[1:]
    import json

    print(json.dumps(generate(source, output, int(detail_size), name=name, prepared=(python, cli))))


if __name__ == "__main__":
    main()

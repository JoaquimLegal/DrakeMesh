"""Local finishing and optional delivery to the current Blender scene."""
import json
import os
import shutil
import subprocess
import tempfile
import sys
import urllib.error
import urllib.request
from pathlib import Path

from .common import read_json, verify_glb, write_json


def executable():
    return shutil.which(os.environ.get("COLAB3D_BLENDER", "blender"))


def finish(raw, destination, options, formats, views, material=None, photos=None):
    binary = executable()
    if not binary:
        return None
    destination.mkdir(exist_ok=True)
    request = destination / "blender-request.json"
    material_runtime = None
    if options.get("surface_maps") == "deepbump":
        from .materials import prepare
        engine_python, engine_cli = prepare()
        material_runtime = [sys.executable, str(engine_python), str(engine_cli)]
    write_json(request, {"input": str(raw), "destination": str(destination), "options": options,
                         "formats": formats, "views": views, "material": str(material) if material else None,
                         "photos": photos, "material_runtime": material_runtime})
    run_worker(binary, request)
    report = read_json(destination / "report.json")
    verify_glb(destination / "asset.glb")
    return report


def render_views(asset, destination, views):
    binary = executable()
    if not binary:
        raise RuntimeError("Blender is required to render views.")
    request = destination / "blender-request.json"
    write_json(request, {"input": str(asset), "destination": str(destination), "views": views,
                         "preview_only": True})
    run_worker(binary, request)


def run_worker(binary, request):
    script = Path(__file__).with_name("blender_worker.py")
    with (tempfile.TemporaryDirectory(prefix="drakemesh-") as home,
          (request.parent.parent / "blender.log").open("a", encoding="utf-8") as output):
        result = subprocess.run(
            [binary, "--background", "--factory-startup", "--python-exit-code", "12",
             "--python", str(script), "--", str(request)],
            stdout=output, stderr=subprocess.STDOUT, timeout=900,
            env=dict(os.environ, HOME=home),
        )
    if result.returncode:
        raise RuntimeError(f"Blender failed ({result.returncode}). See blender.log.")


def sheet(paths, target):
    from PIL import Image, ImageDraw

    cell = 265
    canvas = Image.new("RGB", (cell * min(4, len(paths)), (cell + 24) * ((len(paths) + 3) // 4)), (36, 37, 42))
    draw = ImageDraw.Draw(canvas)
    for index, path in enumerate(paths):
        offset = index % 4 * cell, index // 4 * (cell + 24)
        with Image.open(path) as image:
            image.thumbnail((cell - 10, cell - 10))
            canvas.paste(image.convert("RGB"), (offset[0] + 5, offset[1] + 5))
        draw.text((offset[0] + 9, offset[1] + cell), path.stem, fill="white")
    canvas.save(target)


def import_live(path, job_id, variant="finished"):
    # The bridge is local and its script only imports the chosen verified file.
    port = int(os.environ.get("COLAB3D_BLENDER_PORT", "8765"))
    base_url = f"http://127.0.0.1:{port}"
    try:
        with urllib.request.urlopen(base_url + "/health", timeout=2) as response:
            json.load(response)
    except (OSError, ValueError):
        return {"opened": False, "path": str(path), "reason": "Blender bridge unavailable."}

    collection_name = f"DrakeMesh {job_id[:12]}" + (" raw" if variant == "raw" else "")
    code = f"""
import bpy
name = {collection_name!r}
asset_path = {str(path)!r}
collection = next((c for c in bpy.context.scene.collection.children_recursive
                   if c.get("colab3d_asset") == asset_path), None)
if collection is None:
    before = set(bpy.data.objects)
    selected = list(bpy.context.selected_objects)
    active = bpy.context.view_layer.objects.active
    try:
        bpy.ops.import_scene.gltf(filepath=asset_path)
        added = set(bpy.data.objects) - before
        if not added:
            raise RuntimeError('GLB import added no objects.')
        collection = bpy.data.collections.new(name)
        collection["colab3d_asset"] = asset_path
        bpy.context.scene.collection.children.link(collection)
        for obj in added:
            collection.objects.link(obj)
            for original in list(obj.users_collection):
                if original != collection:
                    original.objects.unlink(obj)
    finally:
        for obj in list(bpy.context.selected_objects):
            obj.select_set(False)
        for obj in selected:
            obj.select_set(True)
        bpy.context.view_layer.objects.active = active
print(collection.name)
"""
    request = urllib.request.Request(
        base_url + "/command", data=json.dumps({"action": "run_python", "params": {"code": code,
                                             "timeout_seconds": 120}}).encode(),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=125) as response:
            result = json.load(response)
        if not result.get("ok") or (isinstance(result.get("result"), dict)
                                    and result["result"].get("ok") is False):
            return {"opened": False, "path": str(path), "reason": result.get("error", "Import rejected.")}
    except (OSError, ValueError) as exc:
        return {"opened": False, "path": str(path), "reason": str(exc)}
    return {"opened": True, "path": str(path), "collection": result.get("stdout", "").strip() or collection_name}

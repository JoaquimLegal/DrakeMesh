"""Durable local job library. Artifacts are written atomically and referenced by ID."""
import fcntl
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
import zipfile
from contextlib import contextmanager
from pathlib import Path

from . import blender
from .catalog import DEFAULT_PROFILE, FORMATS, PROJECTION_VIEWS, REFERENCE_VIEWS, VIEWS, plan
from .common import digest, read_json, verify_glb, write_json
from .transport import resolve_allocation, runner_bundle
from .engines import get_engine

JOB_ID = re.compile(r"[0-9a-f]{32}")
END = {"completed", "failed", "cancelled"}
MAX_IMAGE = 24 * 2**20
MAX_ASSET = 512 * 2**20


def root():
    return Path(os.environ.get("COLAB3D_STATE", "~/.local/state/colab3d-bridge")).expanduser().resolve()


def directory(job_id):
    if not JOB_ID.fullmatch(job_id):
        raise ValueError("Invalid job ID.")
    job = root() / "jobs" / job_id
    if not (job / "request.json").is_file():
        raise ValueError(f"Unknown job {job_id}.")
    return job


@contextmanager
def locked(path, cancel_check=None):
    with path.open("a") as handle:
        if cancel_check is None:
            fcntl.flock(handle, fcntl.LOCK_EX)
        else:
            while True:
                cancel_check()
                try:
                    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    time.sleep(0.5)
        yield


def update(job, **changes):
    current = read_json(job / "job.json")
    now = time.time()
    if changes.get("stage", current["stage"]) != current["stage"]:
        timing = dict(current.get("stage_seconds", {}))
        previous = current["stage"]
        duration = now - current.get("stage_started", current["updated"])
        timing[previous] = round(timing.get(previous, 0) + max(0, duration), 2)
        changes.update(stage_seconds=timing, stage_started=now)
    current.update(changes, updated=now)
    write_json(job / "job.json", current)
    return current


def status(job_id, compact=False):
    job = directory(job_id)
    current = read_json(job / "job.json")
    if (job / "cancel.request").exists() and current["status"] not in END:
        current["cancel_requested"] = True
    if current["status"] not in END | {"paused"}:
        from .timing import remaining

        current["remaining"] = remaining(current, read_json(job / "request.json"))
    if compact:
        keys = ("id", "status", "stage", "engine", "remaining", "error", "error_kind", "artifact",
                "views", "formats", "postprocess_error", "blender", "cache_hit", "cancel_requested", "next_action")
        return {key: current[key] for key in keys if key in current}
    return current


def list_jobs(query="", limit=20):
    matches = []
    for entry in (root() / "jobs").glob("*/job.json"):
        if not JOB_ID.fullmatch(entry.parent.name):
            continue
        state = read_json(entry)
        fields = (state["id"], state["profile"], state["engine"], state.get("label", ""), state["status"])
        if query.casefold() in " ".join(fields).casefold():
            matches.append({key: state[key] for key in ("id", "profile", "engine", "status", "stage", "label", "updated")})
    return sorted(matches, key=lambda state: state["updated"], reverse=True)[:max(1, min(100, limit))]


def normalize_image(source, dest, max_side=1536):
    from PIL import Image, ImageOps

    if not source.is_file() or source.stat().st_size > MAX_IMAGE:
        raise ValueError("Image missing or larger than 24 MiB.")
    with Image.open(source, formats=["JPEG", "PNG", "WEBP"]) as opened:
        if opened.width * opened.height > 24_000_000:
            raise ValueError("Image exceeds 24 megapixels.")
        image = ImageOps.exif_transpose(opened).convert("RGBA")
        image.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        if image.getchannel("A").getbbox() is None:
            raise ValueError("Fully transparent image.")
        image.save(dest, "PNG")


def validate_projection(appearance, existing_asset, photo_texture, projection_view, photo_textures):
    if projection_view not in PROJECTION_VIEWS:
        raise ValueError("Unknown projection view.")
    if photo_texture and photo_textures:
        raise ValueError("Use a single projection photo or labeled projection photos.")
    if photo_textures is not None and not isinstance(photo_textures, dict):
        raise ValueError("Projection photos must map view names to paths.")
    if set(photo_textures or {}) - (set(PROJECTION_VIEWS) - {"auto"}):
        raise ValueError("Unknown view in projection photos.")
    if appearance == "projected":
        if existing_asset and not (photo_texture or photo_textures):
            raise ValueError("Supply a projection photo when projecting on an existing GLB.")
    elif photo_texture or photo_textures or projection_view != "auto":
        raise ValueError("Photo projection options require projected appearance.")


def submit(image=None, prompt=None, profile=DEFAULT_PROFILE, engine="auto", backend="colab", session=None,
           allocate=None, accept_model_terms=False, target_faces=None, texture_size=None,
           formats=("glb",), views=(), open_blender=False, seed=42, time_limit=2400, label="",
           reuse=True, existing_asset=None, account=None, references=None, asset_kind="prop", lods=None, collision="none",
           start=True, batch_id=None, device="cuda", appearance="auto", editable=True,
           material_image=None, scale=None, rotation=None, offset=None, parent_job=None,
           photo_texture=None, projection_view="auto", photo_textures=None, surface_maps="none", detail_size=1024,
           texture_fallback="mirror", texture_engine=None, texture_prompt=""):
    texturing = bool(texture_engine)
    prompt = (prompt or "").strip()
    if references and (image or existing_asset or "front" not in references
                       or not 2 <= len(references) <= 4 or set(references) - set(REFERENCE_VIEWS)):
        raise ValueError("Provide 2–4 views including front. Other views can be back, left and right.")
    if not (image or prompt or existing_asset or references):
        raise ValueError("Provide an image, prompt or GLB.")
    if prompt and (references or image):
        raise ValueError("Choose a prompt or image input. Use label to name an image job.")
    if len(prompt) > 2000 or len(label) > 160:
        raise ValueError("Maximum length is 2000 characters for prompts and 160 for labels.")
    if texturing:
        descriptor = get_engine(texture_engine)
        if descriptor.input_kind != "mesh_photo" or not existing_asset or not image or references or prompt:
            raise ValueError("Mesh texturing requires one existing GLB and one reference image.")
        if backend not in ("colab", "local") or device != "cuda":
            raise ValueError("Mesh texturing requires a CUDA Colab or local backend.")
        if not accept_model_terms:
            raise ValueError(f"Confirm acceptance of the weight and dependency terms for {descriptor.label}.")
        if len(texture_prompt) > 500:
            raise ValueError("Texture prompts are limited to 500 characters.")
    elif existing_asset:
        if image or prompt or references:
            raise ValueError("Use a GLB by itself when adopting an asset.")
        backend = "asset"
    if backend not in ("colab", "local", "notebook", "asset"):
        raise ValueError("Unknown backend.")
    if backend == "asset" and not existing_asset:
        raise ValueError("Use adopt to process an existing GLB.")
    if account and backend != "colab":
        raise ValueError("Account profiles require the Colab backend.")
    allocate = resolve_allocation(backend, session, allocate)
    if backend == "colab":
        from .transport import Colab
        Colab(session, account)
    photo_textures = photo_textures or {}
    if material_image and appearance not in ("auto", "textured"):
        raise ValueError("Choose auto or textured when supplying a texture.")
    transforms = {"scale": scale, "rotation": rotation, "offset": offset}
    for name, vector in transforms.items():
        if vector is not None and (len(vector) != 3 or any(
                not math.isfinite(v) or abs(v) > 1_000_000 or (name == "scale" and v <= 0) for v in vector)):
            raise ValueError(f"Invalid {name}. Use three finite numbers and positive scale.")
    if not 0 <= seed < 2**32 or not 60 <= time_limit <= 7200:
        raise ValueError("Seed or time limit out of range.")
    if set(formats) - set(FORMATS) or set(views) - set(VIEWS):
        raise ValueError("Invalid format or view.")
    if device == "cpu" and (backend != "local" or not image):
        raise ValueError("CPU mode requires the local backend and one image.")
    routing = plan(profile, engine, bool(prompt and not (image or references)), accept_model_terms,
                   target_faces, texture_size, asset_kind, lods, bool(references), collision,
                   appearance, device, bool(existing_asset), material_image, surface_maps, detail_size, texture_fallback)
    appearance = routing["appearance"]
    validate_projection(appearance, existing_asset and not texturing, photo_texture, projection_view, photo_textures)
    selected = routing["engine"]["id"]
    if existing_asset:
        selected = texture_engine if texturing else "existing-glb"
    if texturing:
        routing["estimate"]["warm_gpu_seconds"] = list(descriptor.warm_seconds)
    options = routing["options"]
    options["generated"] = not existing_asset
    options["appearance"] = appearance
    if appearance == "projected":
        options["projection_view"] = (
            "back" if selected == "triposr" else "front"
        ) if projection_view == "auto" else projection_view
    options["transforms"] = {name: vector for name, vector in transforms.items() if vector is not None}
    base = root() / "jobs"
    base.mkdir(parents=True, exist_ok=True, mode=0o700)
    job_id = uuid.uuid4().hex
    with tempfile.TemporaryDirectory(prefix=".submit-", dir=base) as stage:
        work = Path(stage)
        checksum = None
        if image:
            normalize_image(Path(image).expanduser().resolve(), work / "input.png")
            checksum = digest(work / "input.png")
        view_hashes = {}
        if references:
            for view, source_path in sorted(references.items()):
                normalized = work / f"{view}.png"
                normalize_image(Path(source_path).expanduser().resolve(), normalized)
                view_hashes[view] = digest(normalized)
            shutil.copyfile(work / "front.png", work / "input.png")
            checksum = digest(work / "input.png")
        mesh_checksum = None
        if existing_asset:
            source = Path(existing_asset).expanduser().resolve()
            if source.stat().st_size > MAX_ASSET:
                raise ValueError("GLB exceeds 512 MiB.")
            verify_glb(source)
            target = work / ("mesh.glb" if texturing else "raw.glb")
            shutil.copyfile(source, target)
            if texturing:
                mesh_checksum = digest(target)
            else:
                checksum = digest(target)
        material_hash = None
        if material_image:
            normalize_image(Path(material_image).expanduser().resolve(), work / "material.png", max_side=4096)
            material_hash = digest(work / "material.png")
        original_photo_hash = None
        if image and appearance == "projected" and not (photo_texture or photo_textures):
            normalize_image(Path(image).expanduser().resolve(), work / "photo-original.png", max_side=4096)
            original_photo_hash = digest(work / "photo-original.png")
        photo_hash = None
        if photo_texture:
            normalize_image(Path(photo_texture).expanduser().resolve(), work / "photo.png", max_side=4096)
            photo_hash = digest(work / "photo.png")
        projection_hashes = {}
        for view, source_path in sorted(photo_textures.items()):
            source = work / f"photo-{view}.png"
            normalize_image(Path(source_path).expanduser().resolve(), source, max_side=4096)
            projection_hashes[view] = digest(source)
        bundle = runner_bundle()
        request = {"engine": selected, "profile": profile, "seed": seed, "precision": "fp32" if device == "cpu" else "fp16", "device": device,
                   "image_sha256": checksum if image or references else None, "prompt": prompt,
                   "view_sha256": view_hashes, "source_mesh_sha256": mesh_checksum, "texture_prompt": texture_prompt,
                   "options": options, "time_limit": time_limit,
                   "formats": list(dict.fromkeys(["glb", *(["blend"] if editable else []), *formats])),
                   "views": list(dict.fromkeys(views)),
                   "backend": backend, "session": session or (f"colab3d-{job_id[:12]}" if allocate else None),
                   "allocate": allocate, "open_blender": open_blender, "account": account,
                   "batch_id": batch_id, "material_sha256": material_hash, "projection_sha256": photo_hash, "projection_view_sha256": projection_hashes,
                   "original_photo_sha256": original_photo_hash, "parent_job": parent_job}
        worker_version = [digest(Path(blender.__file__).with_name(name))
                          for name in ("blender_worker.py", "projection.py", "materials.py")]
        key = hashlib.sha256(json.dumps([hashlib.sha256(bundle).hexdigest(), worker_version, selected, profile,
                                         checksum, view_hashes, mesh_checksum, texture_prompt, prompt if not (image or references) else "", seed, device, routing["options"], request["formats"],
                                         request["views"], open_blender, backend == "asset", material_hash, photo_hash, projection_hashes, original_photo_hash, parent_job],
                                        sort_keys=True).encode()).hexdigest()
        can_reuse = reuse and backend != "notebook" and backend != "asset"
        raw_options = {"surface_resolution": routing["options"]["surface_resolution"]}
        if selected == "stable-fast-3d":
            raw_options["texture_resolution"] = routing["options"]["texture_resolution"]
        # External adapters can consume arbitrary options during generation.
        if routing["engine"]["module"].split(".")[:2] != ["colab3d", "engines"]:
            raw_options = routing["options"]
        raw_key = hashlib.sha256(json.dumps([
            hashlib.sha256(bundle).hexdigest(), selected, checksum, view_hashes, mesh_checksum, texture_prompt,
            prompt if not (image or references) else "", seed, device, raw_options,
        ], sort_keys=True).encode()).hexdigest()
        reused_raw = None
        if reuse and backend != "notebook":
            for item in list_jobs("completed", limit=100):
                if item["status"] != "completed":
                    continue
                candidate = directory(item["id"])
                previous = read_json(candidate / "job.json")
                result = previous.get("artifact", {})
                if (not batch_id and not open_blender and previous.get("cache_key") == key
                        and not previous.get("postprocess_error") and result):
                    path = candidate / result["path"]
                    if (path.is_file() and digest(path) == result["sha256"]
                            and all((candidate / name).is_file() for name in previous.get("formats", {}).values())
                            and all((candidate / "finished" / f"{view}.png").is_file() for view in request["views"])):
                        return dict(previous, cache_hit=True)
                record = previous.get("raw")
                if can_reuse and previous.get("raw_cache_key") == raw_key and record:
                    path = candidate / record["path"]
                    reference = candidate / "input.png"
                    if (path.is_file() and digest(path) == record["sha256"] and reference.is_file()
                            and (checksum or digest(reference) == previous.get("generation", {}).get("reference_sha256"))):
                        shutil.copyfile(path, work / "raw.glb")
                        if not checksum:
                            shutil.copyfile(reference, work / "input.png")
                        foreground = candidate / "foreground.png"
                        expected = previous.get("generation", {}).get("foreground_sha256")
                        if expected and foreground.is_file() and digest(foreground) == expected:
                            shutil.copyfile(foreground, work / "foreground.png")
                        reused_raw = previous["id"]
                        break
        write_json(work / "request.json", request)
        (work / "runner.zip").write_bytes(bundle)
        now = time.time()
        job = base / job_id
        current = {"id": job_id, "label": label or prompt[:100] or Path(image or existing_asset or references["front"]).name,
                   "status": "waiting_notebook" if backend == "notebook" else "queued",
                   "stage": "input", "profile": profile, "engine": selected, "backend": backend,
                   "session": request["session"], "account": account, "batch_id": batch_id, "parent_job": parent_job,
                   "created": now, "updated": now, "stage_started": now,
                   "estimate": ({"compute": "CPU", "warm_gpu_seconds": None}
                                if device == "cpu" else routing["estimate"])
                               if backend != "asset" and not reused_raw else None,
                   "cache_key": key, "raw_cache_key": raw_key, "reused_raw_from": reused_raw}
        write_json(work / "job.json", current)
        work.rename(job)
    if backend == "notebook" and not batch_id:
        from .notebook import create
        return dict(current, **create(job))
    if start and backend != "notebook":
        spawn(job)
    return status(job_id)


def texture_mesh(path, image, engine="mv-adapter", texture_prompt="", backend="colab", session=None,
                 accept_model_terms=False, appearance="projected", projection_view="front",
                 texture_size=2048, surface_maps="none", detail_size=1024, formats=("glb",),
                 views=("front", "back"), seed=42, time_limit=2400, label="", open_blender=False,
                 editable=True, target_faces=0, account=None):
    """Texture an existing mesh and use generated colors under the real photo."""
    if appearance not in ("projected", "original"):
        raise ValueError("Choose projected or original appearance for a retextured GLB.")
    return submit(existing_asset=path, image=image, texture_engine=engine, texture_prompt=texture_prompt,
                  backend=backend, session=session, accept_model_terms=accept_model_terms,
                  appearance=appearance, texture_fallback="existing" if appearance == "projected" else "mirror",
                  texture_size=texture_size if appearance == "projected" else None,
                  projection_view=projection_view if appearance == "projected" else "auto",
                  surface_maps=surface_maps, detail_size=detail_size, formats=formats, views=views, seed=seed,
                  time_limit=time_limit, label=label, open_blender=open_blender, editable=editable,
                  target_faces=target_faces, account=account)


def spawn(job):
    with (job / "worker.log").open("ab") as log:
        subprocess.Popen([sys.executable, "-m", "colab3d.worker", job.name], stdout=log, stderr=log,
                         stdin=subprocess.DEVNULL, start_new_session=True)


def cancel(job_id):
    job = directory(job_id)
    current = status(job_id)
    if current["status"] not in END:
        (job / "cancel.request").touch()
        if current["status"] == "waiting_notebook":
            with locked(job / "job.lock"):
                if status(job_id)["status"] == "waiting_notebook":
                    return update(job, status="cancelled", stage="cancelled")
        elif current.get("batch_id"):
            if current["status"] in {"queued", "paused"}:
                with locked(job / "job.lock"):
                    if status(job_id)["status"] in {"queued", "paused"}:
                        return update(job, status="cancelled", stage="cancelled")
        else:
            spawn(job)
    return status(job_id)


def recover(job_id):
    job = directory(job_id)
    current = status(job_id)
    if current["status"] not in END | {"waiting_notebook"}:
        if current.get("batch_id") and current["backend"] != "notebook":
            from .batch import resume

            resume(current["batch_id"])
        else:
            spawn(job)
    return current


def wait(job_id, seconds=30, compact=False):
    deadline = time.monotonic() + min(3600, max(0, seconds))
    while True:
        state = status(job_id, compact=compact)
        left = deadline - time.monotonic()
        if state["status"] in END | {"waiting_notebook", "paused"} or left <= 0:
            return state
        time.sleep(min(1, left))


def artifact(job_id, variant="finished"):
    job = directory(job_id)
    if variant not in ("raw", "finished"):
        raise ValueError("Invalid variant.")
    record = status(job_id).get("raw" if variant == "raw" else "artifact")
    if not record:
        raise ValueError("Asset not yet available.")
    result = job / record["path"]
    if not result.is_file() or digest(result) != record["sha256"]:
        raise ValueError("Local artifact missing or modified.")
    verify_glb(result)
    return result


def exported_file(job_id, format_name="glb", variant="finished"):
    if format_name == "glb":
        return artifact(job_id, variant)
    if format_name not in FORMATS or variant != "finished":
        raise ValueError("Unavailable export format or variant.")
    job = directory(job_id)
    relative = status(job_id).get("formats", {}).get(format_name)
    path = (job / relative).resolve() if relative else None
    if not path or not path.is_relative_to(job) or not path.is_file():
        raise ValueError(f"Export {format_name} unavailable.")
    return path


def preview(job_id, view="sheet"):
    if view not in (*VIEWS, "sheet", "reference"):
        raise ValueError("Unknown view.")
    job = directory(job_id)
    candidates = ([job / name for name in ("photo.png", "photo-front.png", "input.png")]
                  + sorted(job.glob("photo-*.png")) if view == "reference"
                  else [job / folder / f"{view}.png" for folder in ("previews", "finished")])
    for path in candidates:
        if path.is_file():
            return path
    raise ValueError("View unavailable. Use render-views to create it from the GLB.")


def render_views(job_id, views=("perspective",)):
    job = directory(job_id)
    requested = list(dict.fromkeys(views))
    if requested == ["all"]:
        requested = list(VIEWS)
    if not requested or set(requested) - set(VIEWS):
        raise ValueError("Choose at least one valid view.")
    with locked(job / "job.lock"):
        asset = artifact(job_id)
        state = status(job_id)
        cached = {}
        for view in state.get("views", []):
            try:
                cached[view] = preview(job_id, view)
            except ValueError:
                continue
        pending = [view for view in requested if view not in cached]
        if pending or not any((job / folder / "sheet.png").is_file() for folder in ("finished", "previews")):
            target = job / "previews"
            target.mkdir(exist_ok=True)
            with tempfile.TemporaryDirectory(prefix=".views-", dir=job) as tmp:
                work = Path(tmp)
                if pending:
                    blender.render_views(asset, work, pending)
                for view in pending:
                    rendered = work / f"{view}.png"
                    cached[view] = target / rendered.name
                    rendered.replace(cached[view])
                blender.sheet(list(cached.values()), work / "sheet.png")
                (work / "sheet.png").replace(target / "sheet.png")
            update(job, views=list(cached))
        return {"job_id": job_id, "views": {view: str(cached[view]) for view in requested},
                "sheet": str(preview(job_id))}


def mesh_info(job_id, compact=False):
    state = status(job_id)
    result = state.get("mesh")
    if not result:
        raise ValueError("The report requires a Blender finishing pass.")
    if compact:
        keys = ("triangles_in", "triangles_out", "requested_triangles", "textures", "lods", "collision", "checks", "photo_projection", "surface_maps")
        data = {key: result[key] for key in keys if key in result}
        if "after" in result:
            fields = ("objects", "vertices", "edges", "polygons", "materials", "objects_with_uv",
                      "bounds", "boundary_edges", "edges_with_3_plus_faces")
            data["after"] = {key: result["after"][key] for key in fields}
        return data
    return result


def revise(job_id, variant="raw", profile="balanced", target_faces=None, texture_size=None,
           appearance="auto", material_image=None, scale=None, rotation=None, offset=None,
           formats=(), views=("perspective",), open_blender=False, label="", editable=True,
           asset_kind="prop", lods=None, collision="none", photo_texture=None, projection_view="auto", photo_textures=None, surface_maps="none", detail_size=1024,
           texture_fallback="mirror"):
    original = artifact(job_id, variant)
    if appearance == "projected":
        parent = directory(job_id)
        request = read_json(parent / "request.json")
        if not photo_texture and not photo_textures:
            if request.get("projection_view_sha256"):
                photo_textures = {view: str(parent / f"photo-{view}.png")
                                  for view in request["projection_view_sha256"]}
            elif request.get("view_sha256") and not (parent / "photo.png").is_file():
                photo_textures = {view: str(parent / f"{view}.png") for view in request["view_sha256"]}
        if not photo_texture and not photo_textures:
            photo_texture = next((str(parent / name) for name in ("photo.png", "texture-reference.png", "photo-original.png", "input.png")
                                  if (parent / name).is_file()), None)
        if projection_view == "auto":
            projection_view = request["options"].get("projection_view") or (
                "back" if request["engine"] == "triposr" else "front")
    return submit(
        existing_asset=str(original), parent_job=job_id, profile=profile, target_faces=target_faces,
        texture_size=texture_size, appearance=appearance, material_image=material_image, scale=scale,
        rotation=rotation, offset=offset, formats=formats, views=views, open_blender=open_blender,
        label=label or f"{status(job_id)['label'][:147]} · revision", editable=editable,
        asset_kind=asset_kind, lods=lods, collision=collision,
        photo_texture=photo_texture, projection_view=projection_view, photo_textures=photo_textures,
        surface_maps=surface_maps, detail_size=detail_size, texture_fallback=texture_fallback,
    )


def import_asset(job_id, variant="finished"):
    return blender.import_live(artifact(job_id, variant), job_id, variant)


def package(job_id, destination=None):
    job = directory(job_id)
    glb = artifact(job_id)
    state = status(job_id)
    dest = Path(destination).expanduser().resolve() if destination else job / "asset-package.zip"
    if dest.suffix != ".zip" or dest.exists() and dest != job / "asset-package.zip":
        raise ValueError("Choose a new .zip destination.")
    if not dest.parent.is_dir():
        raise ValueError("Destination directory must exist.")
    included = {"asset.glb": glb}
    for folder in ("finished", "previews"):
        if (job / folder).is_dir():
            extensions = {".glb", ".blend", ".fbx", ".obj", ".mtl", ".ply", ".stl", ".png", ".jpg", ".jpeg", ".webp"}
            included.update({p.name: p for p in (job / folder).iterdir()
                             if p.is_file() and not p.is_symlink()
                             and (p.suffix.lower() in extensions or p.name == "report.json")})
    try:
        with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as temp:
            temporary = Path(temp.name)
        with zipfile.ZipFile(temporary, "w", zipfile.ZIP_DEFLATED, compresslevel=4) as archive:
            for name, path in sorted(included.items()):
                archive.write(path, name)
            public = {k: state[k] for k in ("engine", "profile", "backend", "id")}
            public["files"] = {name: {"bytes": path.stat().st_size, "sha256": digest(path)}
                               for name, path in included.items()}
            archive.writestr("asset-manifest.json", json.dumps(public, indent=2))
        if destination:
            os.link(temporary, dest)
        else:
            temporary.replace(dest)
    finally:
        if "temporary" in locals():
            temporary.unlink(missing_ok=True)
    return {"path": str(dest), "files": sorted(included)}


def upload_release(job_id, repo, tag):
    """Attach a verified package to an existing GitHub release on explicit request."""
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9-]*/[A-Za-z0-9_.-]+", repo):
        raise ValueError("Specify a repository as OWNER/REPO.")
    if not tag or tag.startswith("-") or len(tag) > 180 or any(ord(c) < 32 for c in tag):
        raise ValueError("Invalid release tag.")
    directory(job_id)
    gh = shutil.which("gh")
    if not gh:
        raise RuntimeError("GitHub CLI unavailable. Install gh or use the local ZIP.")
    with tempfile.TemporaryDirectory(prefix="colab3d-release-") as temporary:
        bundle = Path(temporary) / f"drakemesh-{job_id}.zip"
        package(job_id, str(bundle))
        result = subprocess.run([gh, "release", "upload", "--repo", repo, tag, bundle],
                                stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=180,
                                env=dict(os.environ, GH_PROMPT_DISABLED="1"))
        if result.returncode:
            raise RuntimeError(result.stderr.strip() or f"GitHub CLI exited with status {result.returncode}.")
    return {"repo": repo, "tag": tag, "file": bundle.name, "output": result.stdout.strip()}

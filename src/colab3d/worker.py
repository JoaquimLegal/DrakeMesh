"""Background dispatcher. Inference and local postprocessing have separate results."""
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from . import blender, remote
from .common import digest, read_json, verify_glb, write_json
from .jobs import END, MAX_ASSET, MAX_IMAGE, directory, locked, root, update
from .transport import Colab, ColabError, copy_checked


class Cancelled(Exception):
    pass


def check_cancel(job):
    if (job / "cancel.request").exists():
        raise Cancelled()


def poll(job, call, time_limit):
    deadline = time.monotonic() + time_limit + 60
    previous_stage = None
    next_check = 0
    while time.monotonic() < deadline:
        if (job / "cancel.request").exists():
            call("cancel")
            raise Cancelled()
        if time.monotonic() < next_check:
            time.sleep(1)
            continue
        state = call("status")
        stage = state.get("stage", "remote")
        if stage != previous_stage:
            update(job, stage=stage, gpu=state.get("gpu"))
            previous_stage = stage
        if state["status"] == "completed":
            return state
        if state["status"] == "cancelled":
            raise Cancelled()
        if state["status"] != "running":
            raise RuntimeError(state.get("error") or "The job is no longer running.")
        next_check = time.monotonic() + (15 if stage in {"setup", "reference_setup"} else 7)
    call("cancel")
    raise TimeoutError("The job timed out.")


def release_colab(job, colab):
    try:
        colab.command("stop", timeout=60)
        update(job, session_released=True, session_cleanup_error=None)
    except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
        update(job, session_cleanup_error=str(exc)[:500])


def colab_generation(job, request, session_checked=False):
    colab = Colab(request["session"], request.get("account"))
    worker = directory_name = None
    try:
        existing = session_checked or colab.status()
        if request["allocate"] and not existing:
            update(job, stage="allocating", session_started=True, session_released=False)
            colab.command("new", "--gpu", "T4", timeout=180)
        elif not existing:
            raise ColabError("status", 1, f"Session not found: {request['session']}.")
        update(job, stage="upload")
        worker, directory_name = colab.prepare(job)
        check_cancel(job)
        colab.action(worker, directory_name, "launch")
        result = poll(job, lambda operation: colab.action(worker, directory_name, operation), request["time_limit"])
        if result.get("request_sha256") != digest(job / "request.json"):
            raise ValueError("Colab response does not match the local request.")
        update(job, stage="download", generation=result)
        if not request["image_sha256"]:
            colab.fetch(directory_name, "input.png", job / "input.png",
                        result["reference_bytes"], result["reference_sha256"], MAX_IMAGE)
        if result.get("foreground_sha256"):
            colab.fetch(directory_name, "foreground.png", job / "foreground.png",
                        result["foreground_bytes"], result["foreground_sha256"], MAX_IMAGE)
        colab.fetch(directory_name, "asset.glb", job / "raw.glb", result["bytes"], result["sha256"], MAX_ASSET)
    except Exception:
        if worker and directory_name:
            try:
                if colab.action(worker, directory_name, "status").get("status") == "running":
                    colab.action(worker, directory_name, "cancel")
                colab.command("download", directory_name + "/remote.log", job / "remote.log", timeout=25)
            except (OSError, ValueError, RuntimeError, subprocess.SubprocessError):
                pass
        raise
    finally:
        if request["allocate"] and read_json(job / "job.json").get("session_started"):
            release_colab(job, colab)


def local_generation(job, request):
    runtime = root() / "local-runtime" / "jobs" / job.name
    runtime.mkdir(parents=True, exist_ok=True)
    if not (runtime / "remote.json").exists():
        names = ["request.json", "input.png", "mesh.glb"]
        names.extend(f"{view}.png" for view in request.get("view_sha256", {}))
        for name in names:
            if (job / name).is_file():
                shutil.copyfile(job / name, runtime / name)
        remote.launch(runtime, job / "runner.zip", python=os.environ.get("COLAB3D_LOCAL_PYTHON"))
    try:
        generation = poll(job, lambda action: getattr(remote, action)(runtime), request["time_limit"])
    finally:
        if (runtime / "remote.log").exists():
            shutil.copyfile(runtime / "remote.log", job / "remote.log")
    if generation.get("request_sha256") != digest(job / "request.json"):
        raise ValueError("Local response does not match the request.")
    update(job, stage="download", generation=generation)
    if not request["image_sha256"]:
        copy_checked(runtime / "input.png", job / "input.png", generation["reference_bytes"],
                     generation["reference_sha256"], MAX_IMAGE)
    if generation.get("foreground_sha256"):
        copy_checked(runtime / "foreground.png", job / "foreground.png", generation["foreground_bytes"],
                     generation["foreground_sha256"], MAX_IMAGE)
    copy_checked(runtime / "asset.glb", job / "raw.glb", generation["bytes"], generation["sha256"], MAX_ASSET)


def record(job, path):
    return {"path": str(path.relative_to(job)), "bytes": path.stat().st_size, "sha256": digest(path)}


def projection_photos(job, request):
    labeled = request.get("projection_view_sha256") or {}
    references = request.get("view_sha256") or {}
    explicit = request.get("projection_sha256")
    if labeled:
        entries = {view: (job / f"photo-{view}.png", sha) for view, sha in labeled.items()}
    elif references and not explicit:
        entries = {view: (job / f"{view}.png", sha) for view, sha in references.items()}
    else:
        generation = read_json(job / "job.json").get("generation") or {}
        if explicit:
            path, expected = job / "photo.png", explicit
        elif request.get("original_photo_sha256"):
            path, expected = job / "photo-original.png", request["original_photo_sha256"]
        else:
            path, expected = job / "input.png", request.get("image_sha256") or generation.get("reference_sha256")
        entries = {request["options"]["projection_view"]: (path, expected)}
    for view, (path, checksum) in entries.items():
        if not path.is_file() or (checksum and digest(path) != checksum):
            raise ValueError(f"Projection photo for {view} is missing or has been modified.")
    result = {view: str(path) for view, (path, _) in entries.items()}
    if not (labeled or references or explicit) and (job / "foreground.png").is_file():
        from PIL import Image
        view = next(iter(result))
        with Image.open(result[view]) as source, Image.open(job / "foreground.png") as foreground:
            photo = source.convert("RGBA")
            alpha = foreground.convert("RGBA").getchannel("A")
            if photo.getchannel("A").getextrema() == (255, 255) and alpha.getextrema()[0] < 255:
                photo.putalpha(alpha.resize(photo.size, Image.Resampling.LANCZOS))
                target = job / "texture-reference.png"
                photo.save(target)
                result[view] = str(target)
    return result


def finalize(job, request):
    raw = job / "raw.glb"
    verify_glb(raw)
    raw_record = record(job, raw)
    update(job, stage="blender", raw=raw_record)
    result = {"raw": raw_record, "artifact": raw_record, "formats": {"glb": "raw.glb"}, "views": []}
    try:
        with tempfile.TemporaryDirectory(prefix=".finish-", dir=job) as tmp:
            stage = Path(tmp)
            material = job / "material.png" if request.get("material_sha256") else None
            if material and digest(material) != request["material_sha256"]:
                raise ValueError("Local texture changed before finishing.")
            photos = None
            if request["options"].get("appearance") == "projected":
                photos = projection_photos(job, request)
            report = blender.finish(raw, stage, request["options"], request["formats"], request["views"], material, photos)
            if report:
                if report["views"]:
                    blender.sheet([stage / (view + ".png") for view in report["views"]], stage / "sheet.png")
                check_cancel(job)
                target = job / "finished"
                if target.exists():
                    shutil.rmtree(target)
                stage.rename(target)
                result.update(artifact=record(job, target / "asset.glb"), mesh=report,
                              formats={k: "finished/" + v for k, v in report["formats"].items()},
                              views=report["views"])
            else:
                result["postprocess_error"] = "Blender unavailable. The original GLB is ready."
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        result["postprocess_error"] = str(exc)
    check_cancel(job)
    if request["open_blender"]:
        result["blender"] = blender.import_live(job / result["artifact"]["path"], job.name)
    return update(job, status="completed", stage="ready", **result)


def notify(state):
    command = shutil.which("notify-send")
    if command and os.environ.get("COLAB3D_NOTIFY", "1") != "0":
        label = state["status"]
        if state.get("postprocess_error"):
            label = "GLB ready · finishing failed"
        try:
            subprocess.run([command, "DrakeMesh", f"{label} · {state['engine']} · {state['id'][:12]}"],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=4)
        except (OSError, subprocess.SubprocessError):
            pass


def run(job_id, notify_completion=True, session_checked=False):
    job = directory(job_id)
    request = read_json(job / "request.json")
    with locked(job / "job.lock"):
        if read_json(job / "job.json")["status"] in END | {"waiting_notebook"}:
            return
        try:
            check_cancel(job)
            update(job, status="running", stage="queued_for_gpu", error=None, error_kind=None, next_action=None)
            backend = request["backend"]
            missing_raw = not (job / "raw.glb").exists()
            missing_reference = bool(request["prompt"] and not request["image_sha256"]
                                     and not (job / "input.png").exists())
            if missing_raw or missing_reference:
                with locked(root() / "gpu-queue.lock", cancel_check=lambda: check_cancel(job)):
                    check_cancel(job)
                    if backend == "colab":
                        colab_generation(job, request, session_checked=session_checked)
                    elif backend == "local":
                        local_generation(job, request)
            elif (backend == "colab" and request["allocate"] and read_json(job / "job.json").get("session_started")
                  and not read_json(job / "job.json").get("session_released")):
                release_colab(job, Colab(request["session"], request.get("account")))
            check_cancel(job)
            update(job, stage="queued_for_blender")
            with locked(root() / "blender-queue.lock", cancel_check=lambda: check_cancel(job)):
                check_cancel(job)
                state = finalize(job, request)
        except Cancelled:
            state = update(job, status="cancelled", stage="cancelled")
        except ColabError as exc:
            can_resume = exc.kind in ("capacity", "session_unavailable", "auth")
            state = update(job, status="paused" if can_resume else "failed",
                           stage="paused" if can_resume else read_json(job / "job.json")["stage"], error=str(exc),
                           error_kind=exc.kind,
                           next_action="Check quota and session access for the chosen account. Local GPU and notebook backends are also available.")
        except Exception as exc:
            state = update(job, status="failed", error=f"{type(exc).__name__}: {str(exc)[:1500]}")
        if notify_completion:
            notify(state)


if __name__ == "__main__":
    run(sys.argv[1])

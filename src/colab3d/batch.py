"""Persistent batches share one selected account and one named GPU session."""
import inspect
import tempfile
import zipfile
from pathlib import Path
import shutil
import subprocess
import sys
import time
import uuid
from collections import Counter

from . import jobs
from .catalog import DEFAULT_PROFILE, VIEWS, plan as plan_asset
from .common import read_json, write_json
from .transport import Colab, ColabError, resolve_allocation

MAX_ITEMS = 100
ITEM_OPTIONS = set(inspect.signature(jobs.submit).parameters) - {
    "account", "backend", "session", "allocate", "start", "batch_id", "parent_job", "texture_engine", "texture_prompt",
}
TERMINAL = {"completed", "completed_with_errors", "cancelled", "failed"}


def directory(batch_id):
    if not jobs.JOB_ID.fullmatch(batch_id):
        raise ValueError("Invalid batch ID.")
    folder = jobs.root() / "batches" / batch_id
    if not (folder / "batch.json").is_file():
        raise ValueError("Unknown batch.")
    return folder


def update(folder, **values):
    data = read_json(folder / "batch.json")
    data.update(values, updated=time.time())
    write_json(folder / "batch.json", data)


def status(batch_id, detail=False):
    folder = directory(batch_id)
    batch = read_json(folder / "batch.json")
    items = [jobs.status(item, compact=True) for item in batch["items"]]
    counts = Counter(it["status"] for it in items)
    degraded = sum(bool(item.get("postprocess_error")) for item in items)
    cancel_requested = (folder / "cancel.request").exists()
    state = "cancelling" if cancel_requested and batch["status"] not in TERMINAL else batch["status"]
    if state == "waiting_notebook" and not (
        counts["waiting_notebook"] or counts["running"] or counts["queued"]
    ):
        state = "completed_with_errors" if counts["failed"] or counts["cancelled"] or degraded else "completed"
    output = {key: batch[key] for key in ("id", "backend", "session", "account")}
    output.update(status=state, total=len(items), counts=dict(counts), allocate=batch["allocate"])
    for key in ("error", "error_kind", "next_action", "cleanup_error"):
        if batch.get(key):
            output[key] = batch[key]
    active = next((it for it in items if it["status"] == "running"), None)
    if active:
        output["active"] = {key: active[key] for key in ("id", "stage", "remaining") if key in active}
    if degraded:
        output["degraded"] = degraded
    if batch["backend"] == "notebook":
        output["notebook_failed"] = len(batch.get("notebook_failures", {}))
    if detail:
        output["items"] = items
        if batch.get("notebook_failures"):
            output["notebook_failures"] = batch["notebook_failures"]
    return output


def item_options(items, defaults, backend):
    if not isinstance(items, list) or not 1 <= len(items) <= MAX_ITEMS:
        raise ValueError(f"Supply 1 to {MAX_ITEMS} items.")
    if defaults is not None and not isinstance(defaults, dict):
        raise ValueError("defaults must be a JSON object.")
    for item in items:
        if not isinstance(item, dict):
            raise ValueError("Each batch item must be a JSON object.")
        options = {**(defaults or {}), **item}
        unknown = options.keys() - ITEM_OPTIONS
        if unknown:
            raise ValueError(f"Unknown item options {', '.join(sorted(unknown))}.")
        if bool(options.get("existing_asset")) != (backend == "asset"):
            raise ValueError("Use existing_asset only for the asset backend and for every item in that batch.")
        if options.get("views") == ["all"]:
            options["views"] = VIEWS
        yield options


def plan(items, defaults=None, backend="colab", session=None, account=None, allocate=None, detail=False):
    allocate = resolve_allocation(backend, session, allocate)
    if backend not in ("colab", "local", "notebook", "asset") or (account and backend != "colab"):
        raise ValueError("Invalid batch backend or account.")
    selected = []
    for item in item_options(items, defaults, backend):
        asset = item.get("existing_asset")
        if sum(bool(item.get(key)) for key in ("image", "references", "prompt", "existing_asset")) != 1:
            raise ValueError("Each item requires exactly one input.")
        if item.get("device") == "cpu" and (backend != "local" or not item.get("image")):
            raise ValueError("CPU mode requires the local backend and one image.")
        result = plan_asset(
            profile=item.get("profile", DEFAULT_PROFILE), engine=item.get("engine", "auto"),
            prompt_only=bool(item.get("prompt") and not (item.get("image") or item.get("references"))),
            accept_model_terms=bool(asset or item.get("accept_model_terms")),
            target_faces=item.get("target_faces"), texture_size=item.get("texture_size"),
            asset_kind=item.get("asset_kind", "prop"), lods=item.get("lods"),
            multiview=bool(item.get("references")), collision=item.get("collision", "none"),
            appearance=item.get("appearance", "auto"), device=item.get("device", "cuda"),
            existing_asset=bool(asset), material_image=item.get("material_image"),
            surface_maps=item.get("surface_maps", "none"), detail_size=item.get("detail_size", 1024),
            texture_fallback=item.get("texture_fallback", "mirror"),
        )
        jobs.validate_projection(result["appearance"], asset, item.get("photo_texture"),
                                 item.get("projection_view", "auto"), item.get("photo_textures"))
        selected.append({"engine": "existing-glb" if asset else result["engine"]["id"],
                         "warm_gpu_seconds": [0, 0] if asset else (result["estimate"]["warm_gpu_seconds"] or [0, 0]),
                         "options": result["options"]})
    summary = {"total": len(selected), "backend": backend, "session": session, "account": account,
               "allocate": allocate, "engines": dict(Counter(it["engine"] for it in selected)),
               "warm_gpu_seconds": [sum(it["warm_gpu_seconds"][i] for it in selected) for i in (0, 1)],
               "excludes": ["queue", "cold_setup", "transfer", "blender", "cache_hits"]}
    if detail:
        summary["items"] = selected
    return summary


def submit(items, defaults=None, backend="colab", session=None, account=None, allocate=None):
    if backend not in ("colab", "local", "notebook", "asset"):
        raise ValueError("Invalid batch backend.")
    if account and backend != "colab":
        raise ValueError("Account profiles require the Colab backend.")
    allocate = resolve_allocation(backend, session, allocate)
    batch_id = uuid.uuid4().hex
    selected = session or (f"colab3d-batch-{batch_id[:12]}" if allocate else None)
    if backend == "colab":
        Colab(selected, account)
    folder = jobs.root() / "batches" / batch_id
    folder.mkdir(parents=True)
    prepared = []
    try:
        for options in item_options(items, defaults, backend):
            job = jobs.submit(**options, backend=backend, session=selected, account=account, start=False,
                              batch_id=batch_id)
            prepared.append(job["id"])
        initial = "waiting_notebook" if backend == "notebook" else "queued"
        write_json(folder / "batch.json", {"id": batch_id, "items": prepared, "backend": backend,
                                          "session": selected, "account": account, "allocate": allocate,
                                          "status": initial, "updated": time.time()})
        handoff = create_notebook(folder, prepared) if backend == "notebook" else {}
    except BaseException:
        for job_id in prepared:
            shutil.rmtree(jobs.directory(job_id))
        shutil.rmtree(folder)
        raise
    if backend != "notebook":
        spawn(folder)
    return dict(status(batch_id), items=prepared, **handoff)


MAX_NOTEBOOK_BATCH = 1500 * 2**20


def create_notebook(folder, items):
    from .common import digest
    from .notebook import notebook_file

    envelope = folder / f"{folder.name}-request.zip"
    size = 0
    with zipfile.ZipFile(envelope, "w", zipfile.ZIP_DEFLATED) as archive:
        for job_id in items:
            job = jobs.directory(job_id)
            request = read_json(job / "request.json")
            names = ["request.json", "input.png", "runner.zip"]
            names.extend(f"{view}.png" for view in request.get("view_sha256", {}))
            for name in names:
                path = job / name
                if path.is_file():
                    size += path.stat().st_size
                    if size > MAX_NOTEBOOK_BATCH:
                        raise ValueError("Batch exceeds 1500 MiB. Submit a smaller batch.")
                    archive.write(path, f"{job_id}/{name}")
    upload_code = f"""import hashlib, io, json, os, sys, time, zipfile
from pathlib import Path
from google.colab import files

root = Path('/content/colab3d-v01')
ids = {items!r}
uploaded = files.upload()
data = uploaded[{envelope.name!r}]
assert hashlib.sha256(data).hexdigest() == {digest(envelope)!r}
allowed = {{'request.json', 'input.png', 'runner.zip', 'front.png', 'back.png', 'left.png', 'right.png'}}
with zipfile.ZipFile(io.BytesIO(data)) as archive:
    for name in archive.namelist():
        job_id, filename = name.split('/')
        assert job_id in ids and filename in allowed
        folder = root / 'jobs' / job_id
        folder.mkdir(parents=True, exist_ok=True)
        (folder / filename).write_bytes(archive.read(name))
del data, uploaded
sys.path.insert(0, str(root / 'jobs' / ids[0] / 'runner.zip'))
from colab3d import remote
print(remote.gpu_info())
"""
    run_code = f"""failures = {{}}
result_root = root / 'batch-results' / {folder.name!r}
result_root.mkdir(parents=True, exist_ok=True)
for job_id in ids:
    job = root / 'jobs' / job_id
    request = json.loads((job / 'request.json').read_text())
    try:
        if request['engine'] == 'stable-fast-3d':
            from google.colab import userdata
            os.environ['HF_TOKEN'] = userdata.get('HF_TOKEN')
        remote.launch(job, job / 'runner.zip')
        stage = None
        while True:
            result = remote.status(job)
            if result.get('stage') != stage:
                stage = result.get('stage')
                print(job_id[:10], stage, flush=True)
            if result['status'] != 'running':
                break
            time.sleep(5)
        if result['status'] == 'completed':
            with zipfile.ZipFile(result_root / (job_id + '-result.zip'), 'w', zipfile.ZIP_DEFLATED) as archive:
                for name in ('asset.glb', 'input.png', 'remote.json', 'foreground.png'):
                    if (job / name).is_file():
                        archive.write(job / name, name)
        else:
            failures[job_id] = result.get('error') or result['status']
    except KeyboardInterrupt:
        remote.cancel(job)
        raise
    except Exception as error:
        failures[job_id] = repr(error)[:500]
print('Completed', len(list(result_root.glob('*-result.zip'))), 'Failed', len(failures))
"""
    download_code = f"""output = root / {f"{folder.name}-result.zip"!r}
with zipfile.ZipFile(output, 'w', zipfile.ZIP_STORED) as archive:
    for path in sorted(result_root.glob('*-result.zip')):
        archive.write(path, path.name)
    archive.writestr('batch-report.json', json.dumps(failures))
files.download(str(output))
"""
    filename = folder / "DrakeMesh-Batch.ipynb"
    notebook_file(filename, "# DrakeMesh Batch\n\nSelect a GPU and upload the batch ZIP in the first cell.\n",
                  upload_code, run_code, download_code)
    return {"notebook": str(filename), "request_archive": str(envelope)}


def collect(batch_id, source):
    from .notebook import collect as collect_job

    folder = directory(batch_id)
    source = Path(source).expanduser().resolve()
    path_size = source.stat().st_size
    if path_size > MAX_NOTEBOOK_BATCH:
        raise ValueError("Result ZIP exceeds 1500 MiB.")
    with jobs.locked(folder / "batch.lock"), zipfile.ZipFile(source) as archive:
        data = read_json(folder / "batch.json")
        if data["backend"] != "notebook" or (folder / "cancel.request").exists():
            raise ValueError("Batch is not waiting for notebook results.")
        allowed = {f"{job_id}-result.zip": job_id for job_id in data["items"]}
        entries = archive.infolist()
        names = [entry.filename for entry in entries]
        total = sum(entry.file_size for entry in entries)
        if len(names) != len(set(names)) or set(names) - (set(allowed) | {"batch-report.json"}) or total > MAX_NOTEBOOK_BATCH:
            raise ValueError("Unexpected content in batch ZIP.")
        failures = dict(data.get("notebook_failures", {}))
        if "batch-report.json" in names:
            if archive.getinfo("batch-report.json").file_size > 200_000:
                raise ValueError("Batch report exceeds size limit.")
            import json

            reported = json.loads(archive.read("batch-report.json"))
            if not isinstance(reported, dict):
                raise ValueError("Invalid batch report format.")
            failures.update({key: str(value)[:500] for key, value in reported.items() if key in data["items"]})
        for name in names:
            job_id = allowed.get(name)
            if not job_id or jobs.status(job_id, compact=True)["status"] != "waiting_notebook":
                continue
            with tempfile.TemporaryDirectory(dir=folder) as temp:
                target = Path(temp) / name
                with archive.open(name) as stream, target.open("wb") as output:
                    shutil.copyfileobj(stream, output)
                try:
                    collect_job(job_id, target)
                    failures.pop(job_id, None)
                except (OSError, ValueError, zipfile.BadZipFile) as exc:
                    failures[job_id] = str(exc)[:500]
        update(folder, notebook_failures=failures)
    return status(batch_id, detail=True)


def spawn(folder):
    with (folder / "worker.log").open("ab") as log:
        subprocess.Popen([sys.executable, "-m", "colab3d.batch", folder.name], stdout=log, stderr=log,
                         stdin=subprocess.DEVNULL, start_new_session=True)


def resume(batch_id):
    folder = directory(batch_id)
    current = status(batch_id)
    if current["status"] not in TERMINAL | {"waiting_notebook"}:
        spawn(folder)
    return current


def cancel(batch_id):
    folder = directory(batch_id)
    data = read_json(folder / "batch.json")
    if status(batch_id)["status"] not in TERMINAL:
        (folder / "cancel.request").touch()
        for job_id in data["items"]:
            jobs.cancel(job_id)
        if data["backend"] == "notebook":
            update(folder, status="cancelled")
        else:
            spawn(folder)
    return status(batch_id)


def wait(batch_id, seconds=30):
    deadline = time.monotonic() + max(0, min(seconds, 45))
    while True:
        state = status(batch_id)
        left = deadline - time.monotonic()
        if state["status"] in TERMINAL | {"paused", "waiting_notebook"} or left <= 0:
            return state
        time.sleep(min(1, left))


def run(batch_id):
    from .worker import notify, run as run_job

    folder = directory(batch_id)
    with jobs.locked(folder / "batch.lock"):
        data = read_json(folder / "batch.json")
        if data["status"] in TERMINAL:
            return
        colab = None
        update(folder, status="running", error=None, error_kind=None, next_action=None, cleanup_error=None)
        outcome = {}
        try:
            cancelled = (folder / "cancel.request").exists()
            needs_gpu = not cancelled and any(
                jobs.status(item, compact=True)["status"] not in jobs.END
                and not (jobs.directory(item) / "raw.glb").is_file()
                for item in data["items"]
            )
            if data["backend"] == "colab" and (needs_gpu or data.get("session_started")):
                colab = Colab(data["session"], data["account"])
            if needs_gpu and colab and not colab.status():
                if not data["allocate"]:
                    raise ColabError("status", 1, "Session not found.")
                update(folder, session_started=True)
                colab.command("new", "--gpu", "T4", timeout=180)
            failures = False
            for job_id in data["items"]:
                if (folder / "cancel.request").exists():
                    break
                before = jobs.status(job_id, compact=True)
                if before["status"] not in jobs.END:
                    run_job(job_id, notify_completion=False, session_checked=bool(colab))
                job = jobs.status(job_id, compact=True)
                if job.get("status") == "paused":
                    raise ColabError("job", 1, job.get("error", "capacity"))
                failures |= job["status"] in {"failed", "cancelled"} or bool(job.get("postprocess_error"))
            terminal = "completed_with_errors" if failures else "completed"
            outcome = {"status": "cancelled" if (folder / "cancel.request").exists() else terminal}
        except (ValueError, OSError, RuntimeError, subprocess.SubprocessError) as exc:
            outcome = {"status": "paused", "error": str(exc)[:700],
                       "error_kind": getattr(exc, "kind", "transport"),
                       "next_action": "Resume on the same account when capacity is available or use a local GPU."}
        finally:
            if colab and data["allocate"] and read_json(folder / "batch.json").get("session_started"):
                try:
                    colab.command("stop", timeout=60)
                    update(folder, session_started=False)
                except (ColabError, OSError, subprocess.SubprocessError) as exc:
                    update(folder, cleanup_error=str(exc)[:500])
            if (folder / "cancel.request").exists():
                outcome["status"] = "cancelled"
            if outcome:
                update(folder, **outcome)
            summary = status(batch_id)
            notify({"id": batch_id, "status": summary["status"], "engine": f"batch · {summary['total']} items"})


if __name__ == "__main__":
    run(sys.argv[1])

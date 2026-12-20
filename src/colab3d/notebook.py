"""Portable Colab UI handoff generated from the same reviewed runtime source."""
import base64
import hashlib
import json
import os
import shutil
import tempfile
import zipfile
from pathlib import Path

from .common import digest, read_json, verify_glb, write_json
from .jobs import MAX_ASSET, MAX_IMAGE, directory, locked, spawn, status, update

REMOTE_FILES = {"asset.glb": MAX_ASSET, "input.png": MAX_IMAGE, "remote.json": 128 * 1024}
OPTIONAL_FILES = {"foreground.png": MAX_IMAGE}


def notebook_file(path, intro, *codes):
    cells = [{"cell_type": "markdown", "id": "intro", "metadata": {}, "source": intro.splitlines(keepends=True)}]
    for index, code in enumerate(codes, 1):
        cells.append({"cell_type": "code", "id": f"step-{index}", "metadata": {}, "execution_count": None,
                      "outputs": [], "source": code.splitlines(keepends=True)})
    write_json(path, {"nbformat": 4, "nbformat_minor": 5, "cells": cells,
                      "metadata": {"accelerator": "GPU", "colab": {"gpuType": "T4"}, "kernelspec": {
                          "display_name": "Python 3", "language": "python", "name": "python3"}}})


def create(job):
    envelope = job / f"{job.name}-request.zip"
    input_names = ["request.json", "input.png"]
    input_names.extend(f"{view}.png" for view in read_json(job / "request.json").get("view_sha256", {}))
    with zipfile.ZipFile(envelope, "w", zipfile.ZIP_DEFLATED) as archive:
        for name in input_names:
            path = job / name
            if path.is_file():
                archive.write(path, name)
    source = (job / "runner.zip").read_bytes()
    checksum = digest(envelope)
    upload_code = f"""import base64, hashlib, io, json, sys, zipfile
from pathlib import Path
from google.colab import files

root = Path('/content/colab3d-v01')
job = root / 'jobs' / {job.name!r}
job.mkdir(parents=True, exist_ok=True)
bundle = job / 'runner.zip'
payload = base64.b64decode({base64.b64encode(source).decode()!r})
assert hashlib.sha256(payload).hexdigest() == {hashlib.sha256(source).hexdigest()!r}
bundle.write_bytes(payload)
uploaded = files.upload()
data = uploaded[{envelope.name!r}]
assert hashlib.sha256(data).hexdigest() == {checksum!r}, 'Wrong or altered request package'
with zipfile.ZipFile(io.BytesIO(data)) as archive:
    for name in {input_names!r}:
        if name in archive.namelist():
            (job / name).write_bytes(archive.read(name))
sys.path.insert(0, str(bundle))
from colab3d import remote
print(remote.gpu_info())
"""
    run_code = """import time
request = json.loads((job / 'request.json').read_text())
if request['engine'] == 'stable-fast-3d':
    import os
    from google.colab import userdata
    os.environ['HF_TOKEN'] = userdata.get('HF_TOKEN')
remote.launch(job, bundle)
last = None
try:
    while True:
        result = remote.status(job)
        stage = result.get('stage')
        if stage != last:
            print(stage, flush=True)
            last = stage
        if result['status'] != 'running':
            print(result)
            break
        time.sleep(5)
except KeyboardInterrupt:
    remote.cancel(job)
    raise
"""
    download_code = f"""result = remote.status(job)
assert result['status'] == 'completed', result
output = root / {f"{job.name}-result.zip"!r}
with zipfile.ZipFile(output, 'w', zipfile.ZIP_DEFLATED) as archive:
    for name in ('asset.glb', 'input.png', 'remote.json', 'foreground.png'):
        if (job / name).is_file():
            archive.write(job / name, name)
files.download(str(output))
"""
    intro = ("# DrakeMesh\n\nSelect a GPU runtime in Colab. "
             "Upload the request ZIP in the first cell. Run cells in order. "
             "The result may contain the reference image. Disconnect the runtime after downloading the ZIP.\n")
    notebook = job / "DrakeMesh.ipynb"
    notebook_file(notebook, intro, upload_code, run_code, download_code)
    return {"notebook": str(notebook), "request_archive": str(envelope)}


def collect(job_id, source):
    job = directory(job_id)
    with locked(job / "job.lock"):
        if status(job_id)["status"] != "waiting_notebook":
            raise ValueError("Job must be waiting for notebook results.")
        source = Path(source).expanduser().resolve()
        if source.stat().st_size > MAX_ASSET + 2 * MAX_IMAGE + 128 * 1024:
            raise ValueError("Result file too large.")
        with zipfile.ZipFile(source) as archive, tempfile.TemporaryDirectory(dir=job) as tmp:
            work = Path(tmp)
            names = set(archive.namelist())
            limits = {**REMOTE_FILES, **OPTIONAL_FILES}
            if len(archive.infolist()) != len(names) or not REMOTE_FILES.keys() <= names <= limits.keys():
                raise ValueError("Unexpected files in result.")
            for name in names:
                limit = limits[name]
                info = archive.getinfo(name)
                if not 0 < info.file_size <= limit:
                    raise ValueError("Result exceeds size limit.")
                with archive.open(info) as stream, (work / name).open("wb") as output:
                    shutil.copyfileobj(stream, output)
            remote = read_json(work / "remote.json")
            request = read_json(job / "request.json")
            if (remote.get("status") != "completed" or remote.get("request_sha256") != digest(job / "request.json")
                    or digest(work / "asset.glb") != remote.get("sha256")
                    or digest(work / "input.png") != remote.get("reference_sha256")
                    or (request["image_sha256"] and digest(work / "input.png") != request["image_sha256"])):
                raise ValueError("Result does not match this job or contains modified files.")
            foreground = work / "foreground.png"
            foreground_hash = remote.get("foreground_sha256")
            if (foreground_hash or foreground.is_file()) and (
                    not foreground.is_file() or digest(foreground) != foreground_hash):
                raise ValueError("Foreground mask does not match the notebook result.")
            verify_glb(work / "asset.glb")
            if foreground_hash:
                os.replace(foreground, job / "foreground.png")
            os.replace(work / "asset.glb", job / "raw.glb")
            os.replace(work / "input.png", job / "input.png")
            update(job, status="queued", stage="collected", generation=remote)
    spawn(job)
    return status(job_id)

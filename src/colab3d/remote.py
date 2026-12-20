"""This module runs directly from a source zip in the Colab kernel or local GPU host."""
import fcntl
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

from .common import digest, read_json, verify_glb, write_json
from .engines import get_engine


def gpu_info():
    import torch

    result = {"cuda": torch.cuda.is_available(), "torch": torch.__version__, "cuda_build": torch.version.cuda}
    if not result["cuda"]:
        return result
    free, total = torch.cuda.mem_get_info()
    capability = torch.cuda.get_device_capability()
    a = torch.ones((16, 16), device="cuda", dtype=torch.float16)
    return dict(result, name=torch.cuda.get_device_name(), capability=list(capability),
                free_mib=free // 2**20, total_mib=total // 2**20,
                budget_mib=max(0, min(13312, free // 2**20 - 768)),
                fp16=bool((a @ a)[0, 0].item() == 16), bf16_native=capability[0] >= 8)


def update(job, **changes):
    result = dict(read_json(job / "remote.json"), **changes, updated=time.time())
    write_json(job / "remote.json", result)
    return result


def status(job):
    manifest = job / "remote.json"
    if not manifest.is_file():
        return {"status": "missing"}
    data = read_json(manifest)
    if data["status"] != "running":
        return data
    with (job / "remote.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            if time.time() - data["started"] > data["time_limit"]:
                try:
                    os.killpg(data["pid"], signal.SIGKILL)
                except ProcessLookupError:
                    pass
            return data
        if read_json(manifest)["status"] == "running":
            cancelled = (job / "remote.cancel").exists()
            return update(job, status="cancelled" if cancelled else "failed",
                          error=None if cancelled else "Remote process stopped or timed out.")
        return read_json(manifest)


def launch(job, bundle, python=None):
    with (job / "remote.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return {"status": "running", "stage": "gpu"}
        if (job / "remote.json").is_file():
            return read_json(job / "remote.json")
        limit = read_json(job / "request.json")["time_limit"]
        env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONPATH=str(bundle))
        with (job / "remote.log").open("ab") as log:
            child = subprocess.Popen(
                [python or sys.executable, "-m", "colab3d.remote", "run", str(job), str(lock.fileno())],
                env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                start_new_session=True, pass_fds=(lock.fileno(),),
            )
        try:
            write_json(job / "remote.json", {"status": "running", "stage": "gpu", "pid": child.pid,
                                             "started": time.time(), "time_limit": limit})
        except BaseException:
            child.terminate()
            child.wait()
            raise
        threading.Thread(target=child.wait, daemon=True).start()
        return read_json(job / "remote.json")


def cancel(job):
    (job / "remote.cancel").touch()
    data = status(job)
    if data["status"] == "running":
        try:
            os.killpg(data["pid"], signal.SIGTERM)
        except ProcessLookupError:
            pass
    return data


def run(job, lock_fd):
    # The parent publishes the manifest after it obtains the new process ID.
    for _ in range(200):
        if (job / "remote.json").is_file():
            break
        time.sleep(0.05)
    request = read_json(job / "request.json")
    limit = request["time_limit"]
    with (job.parents[1] / "gpu.lock").open("a") as gpu_lock:
        try:
            fcntl.flock(gpu_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            engine = get_engine(request["engine"])
            use_cpu = request.get("device") == "cpu"
            if use_cpu:
                if engine.id != "triposr" or not request.get("image_sha256") or request.get("view_sha256"):
                    raise ValueError("Local CPU mode supports one image with TripoSR.")
                gpu = None
            else:
                gpu = gpu_info()
                if not gpu.get("fp16") or gpu["budget_mib"] < engine.minimum_free_mib:
                    raise RuntimeError(f"CUDA FP16 unavailable or insufficient VRAM on {gpu}. Requires {engine.minimum_free_mib} MiB.")
                os.environ["COLAB3D_TORCH_MEMORY_CAP_MIB"] = str(gpu["budget_mib"])
            # The process tree shares a session so a timeout or cancellation stops pip and inference together.
            cache = job.parents[1] / "cache"
            cache.mkdir(exist_ok=True)
            os.environ.setdefault("HF_HUB_CACHE", str(cache / "weights"))
            os.environ.setdefault("U2NET_HOME", str(cache / "rembg"))
            for view, sha in request.get("view_sha256", {}).items():
                if view not in ("front", "back", "left", "right") or digest(job / f"{view}.png") != sha:
                    raise ValueError("Invalid or altered multiview reference.")
            if request.get("source_mesh_sha256"):
                if digest(job / "mesh.glb") != request["source_mesh_sha256"]:
                    raise ValueError("Source mesh SHA-256 mismatch.")
                verify_glb(job / "mesh.glb")
            if request["image_sha256"]:
                if digest(job / "input.png") != request["image_sha256"]:
                    raise ValueError("Input image SHA-256 mismatch.")
            else:
                from .engines import reference

                update(job, stage="reference_setup", gpu=gpu)
                python, cwd = reference.prepare(cache)
                update(job, stage="reference")
                subprocess.run([python, "-m", "colab3d.engines.reference", job], cwd=cwd,
                               check=True, timeout=limit, pass_fds=(lock_fd, gpu_lock.fileno()))
            update(job, stage="setup", gpu=gpu)
            python, cwd = engine.load().prepare(cache, engine)
            update(job, stage="inference")
            subprocess.run([python, "-m", "colab3d.remote", "infer", job], cwd=cwd,
                           check=True, timeout=limit, pass_fds=(lock_fd, gpu_lock.fileno()))
            asset = job / "asset.glb"
            image = job / "input.png"
            extras = {}
            foreground = job / "foreground.png"
            if foreground.is_file():
                extras = {"foreground_sha256": digest(foreground), "foreground_bytes": foreground.stat().st_size}
            update(job, status="completed", stage="ready", sha256=digest(asset), bytes=asset.stat().st_size,
                   request_sha256=digest(job / "request.json"),
                   reference_sha256=digest(image), reference_bytes=image.stat().st_size,
                   metrics=read_json(job / "metrics.json"),
                   duration_seconds=round(time.time() - read_json(job / "remote.json")["started"], 2), **extras)
        except Exception as exc:
            error = str(exc)
            if isinstance(exc, BlockingIOError):
                error = "Another DrakeMesh job is using this GPU."
            elif isinstance(exc, subprocess.CalledProcessError):
                detail = job / "inference-error"
                error = detail.read_text() if detail.is_file() else "Remote step failed. See remote.log."
            update(job, status="failed", error=error[:600])
            raise


def infer(job):
    import torch

    request = read_json(job / "request.json")
    engine = get_engine(request["engine"])
    torch.manual_seed(request["seed"])
    use_cpu = request.get("device") == "cpu"
    if use_cpu:
        torch.set_num_threads(min(4, os.cpu_count() or 1))
        torch.set_num_interop_threads(1)
    else:
        if torch.cuda.get_device_capability()[0] < 8:
            torch.backends.cuda.enable_flash_sdp(False)
        cap = int(os.environ["COLAB3D_TORCH_MEMORY_CAP_MIB"])
        torch.cuda.set_per_process_memory_fraction(min(1.0, cap * 2**20 / torch.cuda.get_device_properties(0).total_memory))
        torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    try:
        asset = job / "asset.glb"
        metrics = engine.load().generate(engine, job, request, asset) or {}
        if not use_cpu:
            torch.cuda.synchronize()
            metrics["peak_reserved_mib"] = round(torch.cuda.max_memory_reserved() / 2**20, 2)
        verify_glb(asset)
        write_json(job / "metrics.json", dict(metrics, device="cpu" if use_cpu else "cuda",
                                              inference_seconds=round(time.monotonic() - start, 2)))
    except Exception as exc:
        (job / "inference-error").write_text(f"{type(exc).__name__}: {str(exc)[:450]}", encoding="utf-8")
        raise


if __name__ == "__main__":
    operation, directory, *args = sys.argv[1:]
    if operation == "run":
        run(Path(directory), int(args[0]))
    elif operation == "infer":
        infer(Path(directory))

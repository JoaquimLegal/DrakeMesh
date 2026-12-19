"""Compact ETA from observed stage durations, with initial profile estimates."""
import statistics
import time

from .common import read_json

GPU_STAGES = ("reference_setup", "reference", "setup", "inference", "download")
UNCERTAIN = {"input", "allocating", "upload", "gpu", "queued_for_gpu"}


def remaining(state, request):
    if state["status"] == "waiting_notebook":
        return {"seconds": None, "basis": "notebook"}
    if state["status"] == "queued" or state["stage"] in {"queued_for_gpu", "queued_for_blender", "allocating"}:
        return {"seconds": None, "basis": "queue_or_allocation"}
    stage = state["stage"]
    if stage in UNCERTAIN:
        return {"seconds": None, "basis": "runtime"}
    from .jobs import root

    stages = ("blender",) if stage == "blender" else (*GPU_STAGES, "blender")
    if stage in stages:
        stages = stages[stages.index(stage):]
    observations = {name: [] for name in stages}
    prompt_only = bool(request.get("prompt") and not request.get("image_sha256"))
    files = []
    for file in (root() / "jobs").glob("*/job.json"):
        try:
            files.append((file.stat().st_mtime, file))
        except FileNotFoundError:
            continue
    for _, file in sorted(files, reverse=True)[:60]:
        try:
            sample = read_json(file)
        except FileNotFoundError:
            continue
        if (sample["status"] != "completed" or sample["engine"] != state["engine"]
                or sample["backend"] != state["backend"] or sample["profile"] != state["profile"]):
            continue
        for name in stages:
            sample_seconds = sample.get("stage_seconds", {}).get(name, 0)
            if sample_seconds:
                observations[name].append(sample_seconds)
    stage_elapsed = max(0, time.time() - state.get("stage_started", state["updated"]))
    historical = observations.get(stage) or []
    if historical and all(observations[name] for name in stages if prompt_only or not name.startswith("reference")):
        prediction = sum(statistics.median(values) for values in observations.values() if values)
        if stage_elapsed >= statistics.median(historical) * 1.5:
            return {"seconds": None, "basis": "stage_overrun", "elapsed_seconds": round(stage_elapsed)}
        left = max(0, prediction - stage_elapsed)
        return {"seconds": [round(left * 0.65), round(left * 1.6 + 5)], "basis": "observed",
                "stage_samples": len(historical)}
    if stage == "inference" and request.get("device") == "cpu":
        return {"seconds": None, "basis": "cpu_inference", "elapsed_seconds": round(stage_elapsed)}
    if stage in ("reference_setup", "setup"):
        return {"seconds": None, "basis": "cold_setup", "elapsed_seconds": round(stage_elapsed)}
    if stage == "blender":
        textures = request["options"].get("texture_resolution", 0)
        complexity = len(request.get("views", [])) * 4 + len(request["options"].get("lods", [])) * 5
        high = 30 + complexity + (textures // 32)
        return {"seconds": [0, max(0, high - round(stage_elapsed))] if stage_elapsed < high else None,
                "basis": "blender_heuristic", "elapsed_seconds": round(stage_elapsed)}
    warm = (state.get("estimate") or {}).get("warm_gpu_seconds")
    if warm and stage in ("reference", "inference"):
        if stage_elapsed >= warm[1]:
            return {"seconds": None, "basis": "stage_overrun", "elapsed_seconds": round(stage_elapsed)}
        a, b = warm
        return {"seconds": [max(0, round(a - stage_elapsed)), round(b - stage_elapsed)],
                "basis": "warm_gpu_heuristic"}
    return {"seconds": None, "basis": "transfer"}

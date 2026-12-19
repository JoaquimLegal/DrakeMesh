import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import sysconfig


def run(*args, cwd=None, env=None):
    subprocess.run([str(arg) for arg in args], check=True, cwd=cwd, env=env, timeout=1800)


def prepare(root, key, repo, revision, packages, extensions=()):
    import torch

    root = root / key
    root.mkdir(parents=True, exist_ok=True)
    source = root / "source"
    venv = root / "venv"
    python = venv / "bin/python"
    marker = root / "ready.json"
    identity = {
        "revision": revision, "packages": list(packages), "extensions": list(extensions),
        "python": sys.version, "torch": torch.__version__, "cuda": torch.version.cuda,
        "capability": list(torch.cuda.get_device_capability()) if torch.cuda.is_available() else None,
    }
    if marker.exists() and python.exists() and source.exists():
        if json.loads(marker.read_text()) == identity:
            return python, source
    marker.unlink(missing_ok=True)
    source.mkdir(exist_ok=True)
    if repo:
        if not (source / ".git").is_dir():
            run("git", "init", "-q", cwd=source)
        run("git", "fetch", "--depth", "1", repo, revision, cwd=source)
        run("git", "checkout", "--detach", "FETCH_HEAD", cwd=source)
    if venv.exists():
        shutil.rmtree(venv)
    run(sys.executable, "-m", "venv", "--without-pip", "--system-site-packages", venv)
    site_path = Path(subprocess.check_output(
        [python, "-c", "import sysconfig; print(sysconfig.get_path('purelib'))"], text=True,
    ).strip())
    if sys.prefix != sys.base_prefix:
        (site_path / "colab3d-runtime.pth").write_text(sysconfig.get_path("purelib") + "\n", encoding="utf-8")
    if subprocess.run([python, "-m", "pip", "--version"], stdout=subprocess.DEVNULL,
                      stderr=subprocess.DEVNULL).returncode:
        run(python, "-m", "ensurepip")
    constraints = root / "constraints.txt"
    constraints.write_text("\n".join(
        f"{name}=={importlib.metadata.version(name)}"
        for name in ("torch", "torchvision")
    ) + "\n")
    pip = (python, "-m", "pip", "install", "--disable-pip-version-check", "--constraint", constraints)
    run(*pip, "setuptools>=77.0.3", "wheel", "ninja", *packages, cwd=source)
    if extensions:
        if identity["capability"] is None:
            raise RuntimeError("Extensions for this engine require CUDA.")
        env = dict(os.environ, TORCH_CUDA_ARCH_LIST=".".join(map(str, identity["capability"])),
                   MAX_JOBS="2", USE_NATIVE_ARCH="0")
        run(*pip, "--no-build-isolation", "--no-deps", *extensions, cwd=source, env=env)
    run(python, "-c", "import torch, torchvision")
    from colab3d.common import write_json
    write_json(marker, identity)
    return python, source

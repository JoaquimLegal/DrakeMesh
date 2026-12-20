"""Official Colab CLI transport. The control plane only exchanges small JSON records."""
import io
import json
import os
import re
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path

from .common import digest, read_json

ROOT = "/content/colab3d-v01"
MARKER = "COLAB3D_RESPONSE="
SESSION = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,47}")


def resolve_allocation(backend, session, allocate):
    if backend != "colab":
        if allocate or session:
            raise ValueError("Session and allocation options require the Colab backend.")
        return False
    if session and allocate is True:
        raise ValueError("Use an existing session or request a new T4.")
    if not session and allocate is False:
        raise ValueError("Without automatic allocation, supply an existing Colab session.")
    return not session


def runner_bundle():
    package = Path(__file__).parent
    sources = [package / name for name in ("__init__.py", "common.py", "remote.py")]
    sources.extend(sorted((package / "engines").glob("*.py")))
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w", zipfile.ZIP_DEFLATED) as archive:
        for source in sources:
            # A stable timestamp makes the cache key independent of submission time.
            info = zipfile.ZipInfo("colab3d/" + source.relative_to(package).as_posix())
            archive.writestr(info, source.read_bytes(), compress_type=zipfile.ZIP_DEFLATED)
    return data.getvalue()


class ColabError(RuntimeError):
    def __init__(self, operation, code, details):
        message = details.casefold()
        if any(key in message for key in ("quota", "entitlement", "compute unit", "precondition failed", "capacity")):
            self.kind = "capacity"
        elif any(key in message for key in ("invalid_grant", "consent", "authentication", "credentials", "oauth")):
            self.kind = "auth"
        elif "not found" in message:
            self.kind = "session_unavailable"
        else:
            self.kind = "transport"
        super().__init__(f"Colab {operation} failed ({code}). {details[-650:]}")


class Colab:
    def __init__(self, session=None, account=None):
        if session is not None and not SESSION.fullmatch(session):
            raise ValueError("Invalid Colab session name.")
        self.session = session
        self.prefix = [os.environ.get("COLAB3D_COLAB", "colab")]
        self.env = None
        if account and account != "default":
            from .accounts import resolve

            flags, self.env = resolve(account)
            self.prefix.extend(flags)
            return
        for flag, name in (("--auth", "COLAB3D_COLAB_AUTH"), ("--config", "COLAB3D_COLAB_CONFIG")):
            if os.environ.get(name):
                self.prefix.extend((flag, os.environ[name]))

    def command(self, operation, *args, timeout=120, check=True, input_data=None):
        command = [*self.prefix, operation]
        if self.session and operation not in ("sessions", "usage", "version"):
            command.extend(("-s", self.session))
        result = subprocess.run(
            [*command, *map(str, args)], input=input_data, text=True,
            stdin=subprocess.DEVNULL if input_data is None else None,
            capture_output=True, timeout=timeout, env=self.env,
        )
        if check and result.returncode:
            details = "\n".join(stream.strip() for stream in (result.stderr, result.stdout) if stream.strip())
            # Discard browser consent URLs and terminal formatting.
            details = re.sub(r"https?://\S+", "[URL]", details)
            details = re.sub(r"\x1b\[[0-9;]*[mGKHF]", "", details)
            raise ColabError(operation, result.returncode, details)
        return result

    def control(self, code):
        # -f exercises the CLI's explicit Colab/Jupyter file execution entry point.
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", suffix=".py") as script:
            script.write(code)
            script.flush()
            data = self.command("exec", "-f", script.name, "--timeout", "45", timeout=90)
        for line in reversed(data.stdout.splitlines()):
            if line.startswith(MARKER):
                return json.loads(line[len(MARKER):])
        raise RuntimeError("Colab returned an unexpected response.")

    def status(self):
        output = self.command("status").stdout.strip()
        if f"Session '{self.session}' not found." in output:
            return None
        return output or None

    def probe(self):
        return self.control("import json, subprocess\n"
                            "r = subprocess.run(['nvidia-smi', '--query-gpu=name,memory.total', "
                            "'--format=csv,noheader'], capture_output=True, text=True)\n"
                            f"print({MARKER!r} + json.dumps(dict(cuda=r.returncode == 0, gpu=r.stdout.strip())))")

    def prepare(self, job):
        bundle = job / "runner.zip"
        sha = digest(bundle)
        worker = f"{ROOT}/bundles/{sha}.zip"
        directory = f"{ROOT}/jobs/{job.name}"
        present = self.control(
            "from pathlib import Path\nimport json\n"
            f"p = Path({worker!r})\np.parent.mkdir(parents=True, exist_ok=True)\n"
            f"d = Path({directory!r})\nd.mkdir(parents=True, exist_ok=True)\n"
            f"print({MARKER!r} + json.dumps(dict(bundle=p.is_file(), active=(d/'remote.json').is_file())))"
        )
        if not present["bundle"]:
            upload = worker + f".{job.name}.part"
            self.command("upload", bundle, upload)
            self.control(
                "from pathlib import Path\nimport hashlib, json\n"
                f"p = Path({upload!r})\n"
                f"assert hashlib.sha256(p.read_bytes()).hexdigest() == {sha!r}, 'Runner ZIP checksum mismatch'\n"
                f"p.replace({worker!r})\nprint({MARKER!r} + json.dumps(True))"
            )
        if not present["active"]:
            request = read_json(job / "request.json")
            names = ["request.json"]
            if request.get("source_mesh_sha256"):
                names.append("mesh.glb")
            if request.get("image_sha256"):
                names.append("input.png")
            names.extend(f"{view}.png" for view in request.get("view_sha256", {}))
            for name in names:
                self.command("upload", job / name, f"{directory}/{name}")
        return worker, directory

    def action(self, worker, directory, operation):
        if operation not in ("status", "launch", "cancel"):
            raise ValueError("Invalid Colab action.")
        extra = f", Path({worker!r})" if operation == "launch" else ""
        # Reload only this project's zip modules when its content changes on the notebook kernel.
        return self.control(
            "import json, sys, importlib\nfrom pathlib import Path\n"
            f"_c3d_worker = {worker!r}\n"
            "if globals().get('_c3d_previous') != _c3d_worker:\n"
            "    if globals().get('_c3d_previous') in sys.path:\n"
            "        sys.path.remove(_c3d_previous)\n"
            "    sys.path.insert(0, _c3d_worker)\n"
            "    for key in list(sys.modules):\n"
            "        if key == 'colab3d' or key.startswith('colab3d.'):\n"
            "            del sys.modules[key]\n"
            "    importlib.invalidate_caches()\n"
            "    _c3d_previous = _c3d_worker\n"
            "from colab3d import remote\n"
            f"print({MARKER!r} + json.dumps(remote.{operation}(Path({directory!r}){extra})))"
        )

    def fetch(self, directory, name, target, expected_size, expected_hash, max_bytes):
        if not 0 < expected_size <= max_bytes:
            raise ValueError(f"Invalid size for {name}.")
        part = target.with_name(target.name + ".transfer")
        try:
            self.command("download", f"{directory}/{name}", part, timeout=240)
            if part.stat().st_size != expected_size or digest(part) != expected_hash:
                raise ValueError(f"Incomplete transfer or SHA-256 mismatch for {name}.")
            part.replace(target)
        finally:
            part.unlink(missing_ok=True)


def copy_checked(source, target, size, sha, max_bytes):
    if not 0 < size <= max_bytes or source.stat().st_size != size or digest(source) != sha:
        raise ValueError(f"Integrity check failed for {source.name}.")
    temporary = target.with_name(target.name + ".transfer")
    try:
        shutil.copyfile(source, temporary)
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)

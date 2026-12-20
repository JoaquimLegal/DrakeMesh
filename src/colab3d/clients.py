"""Print configuration examples without editing user settings or running a client."""
import shlex
import subprocess
from importlib.metadata import PackageNotFoundError, version
from importlib.util import find_spec
import shutil
import sys
from pathlib import Path


REPOSITORY = "https://github.com/JoaquimLegal/DrakeMesh.git"


def package_version():
    try:
        return version("drakemesh")
    except PackageNotFoundError:
        return None


def configuration(client, portable=False):
    if portable:
        release = package_version()
        if not release:
            raise ValueError("Install DrakeMesh to identify the matching release.")
        server = {"command": "uvx", "args": ["--from", f"drakemesh[mcp] @ git+{REPOSITORY}@v{release}", "drakemesh-mcp"]}
    else:
        sibling = Path(sys.executable).with_name("drakemesh-mcp")
        binary = str(sibling) if sibling.is_file() else shutil.which("drakemesh-mcp")
        if not binary or find_spec("mcp") is None:
            raise ValueError("Install DrakeMesh with the mcp extra or use --portable.")
        server = {"command": binary, "args": []}
    argv = [server["command"], *server["args"]]
    if client in ("codex", "claude-code"):
        command = ["codex", "mcp", "add"] if client == "codex" else ["claude", "mcp", "add", "--transport", "stdio"]
        return {"command": shlex.join([*command, "drakemesh", "--", *argv])}
    if client == "vscode":
        return {"servers": {"drakemesh": {"type": "stdio", **server}}}
    if client == "opencode":
        return {"mcp": {"drakemesh": {"type": "local", "command": argv, "enabled": True}}}
    if client == "stdio":
        return server
    return {"mcpServers": {"drakemesh": server}}


def doctor():
    from .blender import executable
    from .transport import Colab

    def probe(command, arguments):
        path = shutil.which(command) if command else None
        if not path:
            return {"available": False}
        try:
            result = subprocess.run([path, *arguments], stdin=subprocess.DEVNULL, capture_output=True,
                                    text=True, timeout=12)
            lines = result.stdout.splitlines()
            return {"available": result.returncode == 0, "path": path,
                    "version": lines[0].strip() if lines else None}
        except (OSError, subprocess.SubprocessError):
            return {"available": False, "path": path}

    checks = {
        "drakemesh": package_version(),
        "colab": probe(Colab().prefix[0], ("version",)),
        "blender": probe(executable(), ("--version",)),
        "uv": probe("uv", ("--version",)),
        "mcp": find_spec("mcp") is not None,
    }
    checks["default_route"] = {"gpu": "T4", "engine": "triposg"}
    checks["checks_login_or_allocates"] = False
    return checks

"""Print configuration examples without editing user settings or running a client."""
import shlex
import shutil
import sys
from pathlib import Path


def configuration(client):
    sibling = Path(sys.executable).with_name("drakemesh-mcp")
    binary = str(sibling) if sibling.is_file() else shutil.which("drakemesh-mcp")
    if not binary:
        raise ValueError("Install DrakeMesh with the mcp extra first.")
    from importlib.util import find_spec
    if find_spec("mcp") is None:
        raise ValueError("Install DrakeMesh with the mcp extra first.")
    server = {"command": binary, "args": []}
    if client in ("codex", "claude-code"):
        command = ["codex", "mcp", "add"] if client == "codex" else ["claude", "mcp", "add", "--transport", "stdio"]
        return {"command": shlex.join([*command, "drakemesh", "--", binary])}
    if client == "vscode":
        return {"servers": {"drakemesh": {"type": "stdio", **server}}}
    if client == "opencode":
        return {"mcp": {"drakemesh": {"type": "local", "command": [binary], "enabled": True}}}
    if client == "stdio":
        return server
    return {"mcpServers": {"drakemesh": server}}

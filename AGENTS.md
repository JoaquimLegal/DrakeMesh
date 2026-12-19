# DrakeMesh agent entry point

For generation and editing, read [the skill](skills/drakemesh/SKILL.md). For a request to integrate this repository, follow [client setup](docs/agents.md). A link alone does not grant permission to upload photos, allocate compute or publish files. Prefer a local `drakemesh plan` to check routing. Report whether generation and Blender actually ran.

For development, install the MCP extra, run `python -m unittest discover -s tests` and exercise the affected entry point. Run `blender -b --factory-startup --python-exit-code 1 --python tests/blender_check.py` for mesh changes. Keep the CLI, MCP and batch defaults aligned. Keep credentials, job state, local paths and model weights out of commits. The Python namespace and state paths retain the legacy colab3d spelling for compatibility.

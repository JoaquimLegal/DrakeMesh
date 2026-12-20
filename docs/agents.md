# Connect an agent

Give a coding agent this message with the repository link.

> Set up https://github.com/JoaquimLegal/DrakeMesh for my current client. Read AGENTS.md and skills/drakemesh/SKILL.md first. Check the existing installation. Use a project-scoped MCP registration if supported, keep other servers intact and verify the default plan. Stop before GPU work or uploads.

## Install

Use Linux with Python 3.11 or later, Git and [uv](https://docs.astral.sh/uv/). On Windows use a Linux environment with its own executables. The queue uses POSIX locks. Install Blender locally for the finishing step. A Blender 5.3 background process was tested on Linux.

```sh
uv tool install 'drakemesh[mcp] @ git+https://github.com/JoaquimLegal/DrakeMesh.git@v0.5.0'
uv tool install google-colab-cli
drakemesh doctor
drakemesh plan
colab sessions
```

Complete Google's sign-in locally. Never paste authorization codes into an agent chat. For a source checkout use `uv venv`, `uv pip install -e '.[mcp]'` and `source .venv/bin/activate`. Run from the repository root for example paths. The CLI and MCP share the same job library.

## Clients

```sh
codex mcp add drakemesh -- drakemesh-mcp
claude mcp add --transport stdio drakemesh -- drakemesh-mcp
```

Use the command for your client. For an absolute executable path, run `drakemesh agent-config CLIENT`. It prints configuration. Add `--portable` to use uvx with a pinned release instead of a preinstalled server. Merge the returned server entry with existing settings. Make sure the agent can find the Colab CLI and Blender on its PATH.

| CLIENT | Where to use the output |
| --- | --- |
| codex, claude-code | Run the printed command in your shell, then check the client's MCP list |
| claude-desktop | Claude Desktop configuration under `mcpServers` |
| cursor | Project `.cursor/mcp.json` or user MCP settings |
| gemini | Gemini CLI `.gemini/settings.json` |
| vscode | Project `.vscode/mcp.json` under `servers` |
| opencode | Project `opencode.json` under `mcp` |
| stdio | Generic MCP command and arguments |

For skill-aware clients, install [skills/drakemesh](../skills/drakemesh/SKILL.md) in the client's skill directory. For a shell-only client use the CLI. Restart or reload clients that cache tools. Ask the agent to call `model_catalog` and `plan_asset`. Expect quality, TripoSG and projected appearance at 4096 px. The stdio server exposes 27 tools. Client formats are setup examples. Desktop clients and their permission prompts depend on version.

## Project a photo onto a mesh

For `submit_asset` or `revise_asset`, use `appearance="projected"` to use the generation reference. For `adopt_asset`, also send `photo_texture="/absolute/path.png"` and the corresponding `projection_view`. For multiple registered photos send `photo_textures={"front": "/path/front.png", "back": "/path/back.png"}`. Check `mesh_report` for coverage and inspect front and rear renders. See the [photo projection guide](photo-texture.md).

Set `surface_maps="deepbump"` on a projected job for inferred normal and height. Use `generate_texture_maps` for a standalone base-color image. Use `texture_existing_mesh` for the optional CUDA route after checking its terms and the user's requested use. See the [texture model guide](texture-models.md).

## Workflow

| Step | MCP | CLI |
| --- | --- | --- |
| Discover | model_catalog, list_assets, plan_asset | catalog --compact, library, plan |
| Texture | generate_texture_maps, texture_existing_mesh | texture-maps, texture-mesh |
| Runtime | runtime_info, colab_profiles | runtime list, runtime probe --session NAME, accounts list |
| Generate | submit_asset, wait_asset, asset_status | submit, wait, status --compact |
| Control | cancel_asset, recover_asset | cancel, recover |
| Inspect | mesh_report, inspect_view, render_asset_views | mesh-info, preview, render-views |
| Edit | adopt_asset, revise_asset, open_in_blender | adopt, revise, open-blender |
| Deliver | asset_path, package_asset, upload_github_release_asset | artifact, package, github-upload |
| Batch | plan_batch, submit_batch, batch_progress, batch_control | batch plan, submit, status, wait, cancel, resume |
| Notebook | collect_notebook_asset, collect_notebook_batch | collect, batch collect |

Request absolute local paths through MCP. Store the ID, wait with compact replies and inspect one contact sheet. Large meshes stay on disk. A compact ETA may be unknown while allocating, loading weights or waiting in a queue. On Linux, notifications use notify-send when available.

## Local configuration

- State defaults to `~/.local/state/colab3d-bridge`. Override with `COLAB3D_STATE`. Disable notifications with `COLAB3D_NOTIFY=0`.
- Use `COLAB3D_COLAB`, `COLAB3D_BLENDER` and `COLAB3D_LOCAL_PYTHON` for executable paths. A local inference Python needs compatible PyTorch and torchvision plus venv, pip and Git. Engine environments download code and weights on first use.
- Optional live delivery expects a trusted Blender bridge on loopback port 8765 with GET /health and POST /command supporting run_python. Set `COLAB3D_BLENDER_PORT` to change the port. Without the bridge, open the saved BLEND or import the GLB manually. Headless finishing requires only the Blender executable.
- For a separate authorized Google identity use `drakemesh accounts add studio --adc /absolute/path/to/adc.json` and `--account studio`. Only the path is recorded locally. Google tools manage credentials. Jobs pause on quota errors and retain the chosen account. Respect [Colab usage limits](https://research.google.com/colaboratory/faq.html).
- For a notebook, submit with `--backend notebook`, open the generated notebook in Colab, upload the matching request ZIP, run in order and disconnect after downloading. Run `drakemesh collect JOB_ID result.zip`. The batch equivalent uses `batch collect`.
- For local delivery use `drakemesh package JOB_ID`. Inspect the ZIP, including embedded texture rights and metadata, before sharing. With an existing release and authenticated GitHub CLI run `drakemesh github-upload JOB_ID --repo OWNER/REPO --tag TAG` only with authorization.

## Extending engines

An installed `colab3d.engines` entry point must return an Engine instance with a unique matching ID. Implement prepare and generate using the [built-in adapters](../src/colab3d/engines) as examples. Remote bundles include only built-in source files. External plugins must also be installed in the execution environments. Review code and weight licenses before enabling them.

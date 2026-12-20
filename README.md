<div align="center">
  <img src="docs/assets/mark.svg" width="64" alt="">
  <h1>DrakeMesh</h1>
  <p><strong>From a reference image to an editable Blender asset, with your agent in the loop.</strong></p>
  <p><a href="https://joaquimlegal.github.io/DrakeMesh/">Interactive demo</a> · <a href="#quick-start">Quick start</a> · <a href="docs/models.md">Models</a> · <a href="docs/agents.md">Agent setup</a> · <a href="https://github.com/JoaquimLegal/DrakeMesh/releases/tag/v0.4.0">Downloads</a></p>
</div>

| Input image | TripoSG shape | 4K photo projection |
| :---: | :---: | :---: |
| <img src="docs/assets/ruby.png" width="285" alt="Ruby Drake reference"> | <img src="docs/assets/clay.png" width="285" alt="TripoSG geometry"> | <img src="docs/assets/aligned-preview.png" width="285" alt="4K photo projection on the generated shape"> |

DrakeMesh runs 3D reconstruction on a **Google Colab T4** or your own machine. Use the Python CLI or connect an agent through **27 MCP tools**. Blender handles cleanup, UV baking, previews and exports locally. You keep the raw GLB and can make new versions without another inference run.

[Rotate Ruby Drake in your browser](https://joaquimlegal.github.io/DrakeMesh/#demo) or download the [434,920-triangle sculpture](docs/assets/ruby-drake.glb), [textured game asset](docs/assets/ruby-game.glb) and [3,984-triangle mesh](docs/assets/ruby-low.glb). The red and brass finish comes from a [separate Blender script](examples/dragon/studio.py).

## Quick start

Use Linux with Python 3.11+, Git and [uv](https://docs.astral.sh/uv/). Install Blender locally for editable BLEND files, conversion and previews. Without Blender, DrakeMesh keeps the original GLB.

```sh
uv tool install 'drakemesh[mcp] @ git+https://github.com/JoaquimLegal/DrakeMesh.git@v0.5.0'
uv tool install google-colab-cli
colab sessions
drakemesh plan
```

Complete the Google login locally. Planning uses no GPU. When ready, replace the filename with your own photo. A transparent PNG of one unobstructed object works well.

```sh
drakemesh submit --image dragon.png --view all
drakemesh wait JOB_ID --compact --seconds 30
drakemesh mesh-info JOB_ID --compact
drakemesh artifact JOB_ID --format blend
```

Use the returned ID in place of JOB_ID. Repeat the wait until the job ends. Check `postprocess_error` before assuming that Blender finished. New, uncached Colab jobs request a T4 by default and release the runtime after download. **Availability and costs depend on Google Colab.** A named session stays open for reuse. A quota pause keeps the selected account.

## Try it without a GPU

From a checkout, run the following command on the bundled sculpture. This only uses Blender.

```sh
drakemesh adopt docs/assets/ruby-drake.glb --profile low-poly --view all --format fbx
```

## Change the model or the finish

| Want | Add to submit | What changes |
| --- | --- | --- |
| Fine geometry | `--profile quality` | TripoSG geometry plus source-photo projection at 4K |
| Direct photo color | `--appearance projected` | Bake visible source pixels into the UVs. Use a lower `--texture-size` for smaller files |
| UV color | `--appearance textured` | TripoSR plus a local 2048 px bake |
| Small game asset | `--profile mobile-game --collision convex` | 3k prop target, 512 px map, two LODs and a collision proxy |
| Fast shape check | `--profile draft --appearance clay` | TripoSR with a 5k target and no material |
| Specific engine | `--engine triposr` | Override automatic routing |
| Local processing | `--backend local --device cpu` | Single-image TripoSR on a prepared PyTorch host |

```sh
drakemesh submit --prompt "A carved stone owl on a round plinth" --view perspective
drakemesh revise JOB_ID --appearance clay --scale 1 1 1.12 --target-faces 12000
drakemesh render-views JOB_ID front back top bottom
drakemesh open-blender JOB_ID
drakemesh package JOB_ID
```

Revisions get a new ID. Use `--variant finished` to revise the processed mesh. Export GLB, BLEND, OBJ, FBX, STL or PLY. Live import uses an optional local bridge. The [model guide](docs/models.md) explains texture options, experimental prompt and multiview routes, hardware requirements and weight licenses.

## Project the source photograph

Use projected appearance when preserving the reference's colors and markings matters. The default keeps the TripoSG shape and bakes a 4096 px color map in Blender. It uses the foreground mask from reconstruction and compares silhouettes to fit the projection angle. Use `--appearance clay` for untextured meshes. For an existing job or GLB the bake is local.

```sh
drakemesh submit --image dragon.png --appearance projected --view all
drakemesh revise JOB_ID --appearance projected --texture-size 4096 --view front --view back
drakemesh adopt dragon.glb --appearance projected --photo-texture dragon.png --projection-view front
```

Use a tightly framed transparent PNG and the same angle as the reconstruction. Add registered photos with `--projection-photo front=front.png --projection-photo back=back.png` when you have the real views. The bake preserves visible pixels, including shadows in the input. Unseen surfaces are approximated. Use `mesh-info` for the estimated directly covered share. A 4K UV map can retain more sampled detail when it exists in the source photo.

[Photo-projection guide](docs/photo-texture.md) · [Textured GLB](docs/assets/ruby-projected.glb) · [Editable 4K Blender scene and PNG](https://github.com/JoaquimLegal/DrakeMesh/releases/tag/v0.4.1)

For the 4K Ruby Drake example and the optional DeepBump material variants, see the [latest release](https://github.com/JoaquimLegal/DrakeMesh/releases/latest).

## Generate material maps

Add `--surface-maps deepbump` to a projected job for locally inferred normal and height maps. Use `texture-maps` on a standalone color image or an existing UV atlas, with optional neural upscaling. For a textured donor GLB, `--texture-fallback existing` retains donor color in areas the photo does not cover.

```sh
drakemesh doctor
drakemesh revise JOB_ID --appearance projected --surface-maps deepbump --view front
drakemesh texture-maps color.png --output ./maps --upscale 2
```

The optional `texture-mesh` route synthesizes color for an existing GLB with MV-Adapter and a Colab or local GPU. Read [the model comparison and licenses](docs/texture-models.md).

## Inspect before delivery

![Actual Blender views of the TripoSR game asset](docs/assets/game.png)

The agent can check triangle counts, dimensions, open edges, UVs, texture sizes and LODs. These seven views come from one mesh. Read the [T4 benchmark](examples/dragon/README.md) for the two reconstruction engines, measured runtimes and a full-body dragon.

For a batch, start with [the example manifest](examples/dragon/benchmark-notebook.json). Use `drakemesh batch plan FILE --detail` to inspect budgets and `drakemesh batch submit FILE` to queue up to 100 items. The example uses a notebook. Set its backend to `colab` to share one CLI runtime.

## For agents

Paste this into a coding agent with repository access.

> Set up https://github.com/JoaquimLegal/DrakeMesh for my current client. Read AGENTS.md and skills/drakemesh/SKILL.md. Keep other MCP servers intact, verify the default plan and stop before uploading files or requesting a GPU.

[Agent guide](docs/agents.md) · [Agent skill](skills/drakemesh/SKILL.md) · [Codex instructions](AGENTS.md) · [Claude Code instructions](CLAUDE.md)

```sh
drakemesh agent-config codex
drakemesh agent-config claude-code
drakemesh agent-config cursor
```

The commands print setup instructions. Other targets include Claude Desktop, Gemini CLI, VS Code, OpenCode and generic stdio. The JSON CLI works independently of MCP.

## Development

```sh
uv venv
uv pip install -e '.[mcp]'
.venv/bin/python -m unittest discover -s tests
blender -b --factory-startup --python-exit-code 1 --python tests/blender_check.py
```

Built by [JoaquimLegal](https://github.com/JoaquimLegal) with development assistance from OpenAI Codex (GPT). The dragon references were generated with OpenAI ImageGen. Code is [MIT licensed](LICENSE). Models retain their [own licenses](docs/models.md). The site uses [Space Grotesk](docs/assets/OFL.txt).

## Repository activity

[![GitHub stars](https://img.shields.io/github/stars/JoaquimLegal/DrakeMesh?style=flat-square&color=e84b40)](https://github.com/JoaquimLegal/DrakeMesh/stargazers)
[![Forks](https://img.shields.io/github/forks/JoaquimLegal/DrakeMesh?style=flat-square)](https://github.com/JoaquimLegal/DrakeMesh/forks)
[![Issues](https://img.shields.io/github/issues/JoaquimLegal/DrakeMesh?style=flat-square)](https://github.com/JoaquimLegal/DrakeMesh/issues)
[![Checks](https://github.com/JoaquimLegal/DrakeMesh/actions/workflows/checks.yml/badge.svg)](https://github.com/JoaquimLegal/DrakeMesh/actions/workflows/checks.yml)

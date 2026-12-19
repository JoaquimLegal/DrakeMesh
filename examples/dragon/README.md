# Ruby Drake benchmark

The two reference images were created with OpenAI ImageGen. The GLBs were reconstructed separately on a real Google Colab Tesla T4 with 14,912 MiB, PyTorch 2.14.1 and CUDA 13.0, seed 42. Blender 5.3 on Linux finished the raw outputs locally. The timed runs used one named session. The table measures remote wall time and peak PyTorch memory reserved by the inference process. It excludes the queue, local Blender and network transfers between the workstation and Colab.

| Reference | Engine | Remote time | Peak reserved | Triangles after finishing |
| --- | --- | ---: | ---: | ---: |
| [Winged dragon](dragon-reference.png) | TripoSG, first run | 258.81 s | 3,338 MiB | 174,482 |
| [Ruby Drake](../../docs/assets/ruby.png) | TripoSG, weights cached | 89.35 s | 3,338 MiB | 434,920 |
| Ruby Drake | TripoSR, first run | 116.50 s | 2,914 MiB | 39,986 |

The TripoSG runs used the realistic profile, which shares the default geometry settings. The shapes alone took 31.55 and 38.77 seconds. The TripoSR game asset started at 154,310 triangles. Its baked color map is 2048 × 2048. The two additional LODs have 19,990 and 9,994 triangles. The separate low-poly sculpture comes from reducing the TripoSG mesh to 3,984 triangles. All four reduced meshes reported zero boundary edges before export. This check alone cannot establish printability or animation-ready edge flow.

## Compare the outputs

[Detailed sculpture](../../docs/assets/ruby-drake.glb) · [Game asset](../../docs/assets/ruby-game.glb) · [Low poly](../../docs/assets/ruby-low.glb) · [Editable files and LODs](https://github.com/JoaquimLegal/DrakeMesh/releases/tag/v0.4.0)

**TripoSG geometry**

![Seven Blender views of the sculpture](../../docs/assets/views.png)

**TripoSR color baked in Blender**

![Seven views of the textured game asset](../../docs/assets/game.png)

**Winged dragon**

![Seven views of the full-body dragon](../../docs/assets/winged.png)

## Reproduce

Run these commands from a source checkout. The notebook manifest adds a draft for comparison. It asks for one manual handoff. Change the backend to colab to submit directly with the CLI.

```sh
drakemesh batch plan examples/dragon/benchmark-notebook.json --detail
drakemesh batch submit examples/dragon/benchmark-notebook.json
drakemesh adopt docs/assets/ruby-drake.glb --profile low-poly --appearance clay --view front
blender -b --factory-startup --python-exit-code 1 --python examples/dragon/studio.py -- ./build/studio
```

The last command applies a custom material study to the shipped geometry, saves an editable scene and renders a transparent PNG. The brass, lacquer, lighting and camera are part of [studio.py](studio.py). The input photograph's exact eye, fine scales and paint pattern are absent from the reconstructed shape.

## Ruby Drake reference prompt

> Create one premium, striking collector's dragon sculpture as a clean transparent PNG cutout. Square product photo 1:1, full sculpt including the base fits in frame with breathing room, no floor, no shadow outside silhouette. A richly detailed hand-finished fantasy dragon bust, turned toward the viewer's left in a strong three-quarter near-profile. It has a tall arched muscular serpentine neck gracefully curling in an S into a broad, low oval black basalt plinth, a majestic long angular muzzle, closed mouth, two very pronounced sweeping warm ivory horns tipped in antique gold, carved cheek plates, pointed coral-like crown spines receding down its neck. Strong, elegant, visually iconic silhouette. Make it beautiful, powerful and regal. Deep luminous crimson lacquer dragon scales, a gradient into near-black ruby along back, three tiny veins of gold leaf in some scale crevices, antique brass belly plates, one prominent blazing golden amber eye, sharply expressive. Sculptural armored texture and hand-painted material, strong separation of planes. Bright soft studio key from top left with crisp rim light that separates the horns and scales, beautifully lit shadows and exceptional detail across the entire object. Suitable for 3D reconstruction from a single photo. No smoke, no wings, no limbs, no extra props, no glow outside the figure, no typography or logos. Centered sculpture.

## Photo projection comparison

[Photo-projected Ruby Drake](../../docs/assets/ruby-projected.glb) uses the TripoSG shape and the original foreground pixels. Blender baked the color directly into the sculpture's UV atlas. The 2K GLB is included here. The [4K editable scene and map](https://github.com/JoaquimLegal/DrakeMesh/releases/tag/v0.4.1) are separate downloads.

![Ruby Drake with projected photo colors](../../docs/assets/projected.png)

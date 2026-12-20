# Choosing texture models

A photo provides visible pixels. Complete mesh textures also require views or estimates of surfaces hidden in the photograph. Separate the color you want to preserve from maps you want a model to infer. Photos can already contain lighting and shadows, which stay in a projected color map.

| Method | Works on an existing mesh | Output and hardware | Status |
| --- | --- | --- | --- |
| DrakeMesh photo projection | Yes | Original visible RGB projected to UV. CPU Blender, no model weights | Verified with Ruby Drake and two independently colored views. Best fit when preserving a logo, colors or markings takes priority. |
| [DeepBump](https://github.com/HugoTini/DeepBump) | Yes, via a UV color map | Tangent-space normal, approximate height, optional neural 2×/4× upscale. CPU ONNX | Verified. Pinned external GPL-3.0 CLI and weights are downloaded separately on first use. |
| [MV-Adapter SD2.1](https://github.com/huanngzh/MV-Adapter#usage-texture-generation) | Yes | Synthesized views projected to an RGB texture. Upstream lists a lower-memory SD2.1 route for under 10 GB VRAM | Verified on a T4 with a prepared environment. Apache-2.0 adapter, OpenRAIL++ base weights and NVIDIA rasterizer terms. |
| [Stable Fast 3D](https://github.com/Stability-AI/stable-fast-3d) | Produces a new mesh | Native UV, color with reduced baked-in lighting, material estimates. Upstream reports about 6 GB for a single image by default | Optional shape engine. Gated Stability AI Community License. |
| [SPAR3D](https://github.com/Stability-AI/stable-point-aware-3d) | Produces a new mesh with optional point control | Image and point-guided reconstruction with a UV texture. Upstream reports a low-memory mode around 7 GB | Candidate for independent validation. Gated Stability AI Community License. |
| [Paint3D](https://github.com/OpenTexture/Paint3D) | Yes | Lighting-less 2K UV color with multiple diffusion and raster stages | Candidate. Apache-2.0 source. Packages and independently distributed weight terms need verification. |
| [Hunyuan3D-Paint 2.0 / Turbo](https://github.com/Tencent-Hunyuan/Hunyuan3D-2) | Yes | RGB texture. Upstream says 16 GB total for the combined shape and texture path | Candidate for texture-only measurement. Tencent Community License. |
| [Hunyuan3D-Paint 2.1](https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1) | Yes | PBR maps, 21 GB for texture only according to its documentation | Outside the default T4 budget. Tencent Community License. |
| [TRELLIS.2](https://github.com/microsoft/TRELLIS.2#2-pbr-texture-generation) | Yes | Shape-conditioned PBR generation, 24 GB minimum for the upstream project | Outside the default T4 budget. MIT code and weights with separate dependency terms. |
| [Material Anything](https://github.com/3DTopia/MaterialAnything) | Yes | Albedo, metallic, roughness and bump estimation and refinement | Candidate for larger GPU evaluation. MIT upstream source. |
| [TEXGen](https://github.com/CVMI-Lab/TEXGen) | Yes | UV-space texture diffusion. Upstream reports 24 GB for inference | Outside the default T4 budget. Verify permission and weight terms before integration. |
| [InstantMesh](https://github.com/TencentARC/InstantMesh) | Produces a new mesh | Single image to geometry with optional UV map | Candidate alternative for end-to-end reconstruction. Apache-2.0 code, dependent models have separate terms. |

These are hardware and workflow comparisons with current upstream documentation. The entries use different datasets and report different metrics. They provide no common ranking for reproduction of a particular photo. [SAM 3D Objects](https://github.com/facebookresearch/sam-3d-objects/blob/main/doc/setup.md) lists a 32 GB GPU in its setup. [UltraShape 1.0](https://github.com/PKU-YuanGroup/UltraShape-1.0) adds a shape refinement pass with separate dependencies and BF16 in its upstream inference script. Neither replaces the tested T4 default.

## Local workflow

```sh
drakemesh doctor
drakemesh submit --image dragon.png --appearance projected --surface-maps deepbump --view all
drakemesh revise JOB_ID --appearance projected --surface-maps deepbump --detail-size 1024
```

The new normal map is connected in tangent space and stored in GLB and BLEND. The height map remains a separate PNG for authoring. DeepBump infers relief from color. It can mistake shadows, outlines and paint for bumps. Gloss, metalness and surface depth remain estimates or authoring decisions. Use consistent light and several registered source photos when available.

For a standalone color image or atlas, this writes normal, height and an optional enlarged color copy to a new output folder.

```sh
drakemesh texture-maps base-color.png --output ./material-maps --detail-size 1024 --upscale 2
```

The upscaler estimates fine detail. DrakeMesh keeps it as a separate file. The integrated projection uses the original color map.

![Ruby Drake with projected color and DeepBump normal](assets/material-preview.png)

Ruby Drake uses a 2048 × 2048 source projection with a 1024 × 1024 normal map. The [release](https://github.com/JoaquimLegal/DrakeMesh/releases/tag/v0.5.0) includes the GLB, editable BLEND, and separate color, normal and height PNGs.

## CUDA workflow for hidden surfaces

```sh
drakemesh texture-mesh sculpture.glb --image dragon.png --projection-view front \
  --accept-model-terms --view all
```

MV-Adapter creates a color atlas on the mesh with image- and shape-conditioned diffusion. On the Ruby Drake test it reserved 6,164 MiB and spent 147 seconds in inference on a warmed T4. The generated reverse side had visible artifacts, so it remains an explicit option. The default reprojects the real photo over that atlas. Use `--appearance original` to inspect the generated atlas on its own. The source GLB stays intact. CUDA setup downloads pinned source and weights and builds nvdiffrast. Expect a slower first run. Use Photoshop-style editing or additional registered photos for areas where generated colors or markings diverge.

To use the color from an existing single-material UV donor without inference, call `adopt` on that textured GLB with `--appearance projected --texture-fallback existing --photo-texture dragon.png`. The projected image covers visible portions. The donor atlas contributes to the rest.

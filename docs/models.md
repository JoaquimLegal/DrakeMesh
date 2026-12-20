# Choosing a model

For a single image or prompt, DrakeMesh defaults to **TripoSG on a Colab T4**. The quality profile preserves the detailed shape and projects source color into a 4K UV map in Blender. Use clay appearance for geometry-only work. Reconstruction quality varies with the subject. A single view leaves the back, thin parts and hidden surfaces up to the model.

| Goal | Selection | Result and license |
| --- | --- | --- |
| Detailed sculpture | `--profile quality` or `--engine triposg` | [TripoSG](https://huggingface.co/VAST-AI/TripoSG), MIT, geometry at a 256³ extraction grid. DrakeMesh applies photo color by default |
| Project the original photo | `--appearance projected` | Keep TripoSG and bake registered photo pixels into UVs. [Photo guide](photo-texture.md) |
| Color from one image | `--appearance textured` with default routing | [TripoSR](https://huggingface.co/stabilityai/TripoSR), MIT, vertex color baked to a 2048 px UV map in Blender |
| Fast preview | `--profile draft` | TripoSR, up to roughly 5,000 triangles and vertex color |
| Small asset | `--profile low-poly` | TripoSR, 4,000 target and 512 px texture |
| General prop | `--profile balanced` | TripoSR, 24,000 target and 1024 px texture |
| Game assets | `mobile-game`, `game-prop`, `hero-game` | TripoSR, prop budgets of 3k, 12k and 40k with 512, 1024 and 2048 px maps. Two additional LODs at 50% and 25% |
| Alternative geometry | `--engine hunyuan-2-mini-turbo` | [Hunyuan Mini](https://huggingface.co/tencent/Hunyuan3D-2mini). Review Tencent terms and regional restrictions |
| Two to four photos | `--reference front=a.png --reference back=b.png` | [Hunyuan Multiview](https://huggingface.co/tencent/Hunyuan3D-2mv), also supports left and right. Same Tencent restrictions |
| Native UV generation | `--profile textured` | [Stable Fast 3D](https://huggingface.co/stabilityai/stable-fast-3d). Gated weights with the Stability AI Community License |
| Text input | `--prompt "a carved oak compass"` | [SSD-1B](https://huggingface.co/segmind/SSD-1B) creates a 768 px reference first. Its process exits before 3D generation |

Only use `--accept-model-terms` after checking eligibility and accepting the relevant license. For Stable Fast 3D configure a Hugging Face token inside the runtime or a notebook secret called HF_TOKEN. The default routes need no gated token. The two Hunyuan adapters, Stable Fast 3D and the prompt stage were not validated in the release benchmark. These are experimental routes.

## Change one decision at a time

```sh
drakemesh plan
drakemesh plan --engine triposr --target-faces 16000 --texture-size 1024
drakemesh plan --profile hero-game --asset-kind character --collision convex
drakemesh submit --image docs/assets/ruby.png --profile hero-game --view all
drakemesh submit --image docs/assets/ruby.png --backend local --device cpu --profile draft
```

A game profile multiplies its target by 1.5 for characters and 2 for environments. Use `--target-faces 0` to skip reduction. Targets are approximate. Use one `--lod` per ratio. Inspect the finished asset with `mesh-info` before importing it. UV baking captures the available color. It cannot recover hidden details or separate photographed lighting from albedo. Clay strips color. Original preserves the source appearance. A custom `--material-image` should match the UV layout. Blender can generate UVs for an unmapped mesh.

## Runtime choices

The default requests a T4 on demand for uncached generation and releases it after download. [Google’s FAQ](https://research.google.com/colaboratory/faq.html#gpu-availability) describes variable availability for free resources and access to premium GPUs on paid plans. TPU runtimes are incompatible with the CUDA engines. A named `--session` stays under your control. Use `drakemesh runtime start --session studio`, `runtime probe --session studio` and `runtime stop --session studio`. For multiple inputs a batch shares one runtime. Use `--backend local` for a prepared CUDA host, or `--backend notebook` for manual transfer. Only TripoSR with one photo supports local CPU inference.

The runtime checks FP16 and free memory. It reserves 768 MiB of headroom and caps PyTorch's allocator at 13,312 MiB. NVIDIA's T4 lacks native BF16. Estimates exclude queuing, first-time setup and local finishing. Model downloads and optional native extensions can dominate the first run.

## Alternatives considered

[TRELLIS.2](https://github.com/microsoft/TRELLIS.2) lists at least 24 GB of VRAM. [Hunyuan3D 2.1](https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1) lists 29 GB for the full shape and texture pipeline. Both exceed the tested T4 budget. [PartPacker](https://github.com/NVlabs/PartPacker) and [Hunyuan3D Omni](https://github.com/Tencent-Hunyuan/Hunyuan3D-Omni) are candidates for future testing. Only engines listed by `drakemesh catalog --compact` are selectable.

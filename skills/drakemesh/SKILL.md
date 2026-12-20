---
name: drakemesh
description: Generate 3D assets from a photo or prompt using Colab T4, finish or revise an existing GLB in Blender, inspect topology and textures, and export game assets. Use for DrakeMesh CLI or MCP requests.
---

# DrakeMesh

Use the DrakeMesh MCP server or the equivalent JSON CLI. Read the [setup guide](https://github.com/JoaquimLegal/DrakeMesh/blob/main/docs/agents.md) when the tools are missing. Check the project's installation first. For a setup-only task, stop after a local plan and the requested client verification.

1. Search with `list_assets` or `drakemesh library`. For a GLB use `adopt_asset`. For changes to a prior result use `revise_asset` and retain its parent. Both avoid inference.
2. Use `plan_asset` or `drakemesh plan`. Default to quality on a Colab T4 for new generation. TripoSG produces detailed geometry and quality mode automatically projects photo color at 4K. Request `appearance="textured"` for TripoSR color or `profile="hero-game"` for baked UVs and two LODs. Choose `draft` or `low-poly` for smaller meshes. For photo fidelity use `appearance="projected"`. Keep TripoSG for the shape. Choose `photo_texture` for a single photo or `photo_textures` for registered views. Use `material_image` for an existing UV atlas.
3. For local material detail, add `surface_maps="deepbump"` to a projected job or call `generate_texture_maps` on a standalone atlas. Explain that relief is inferred. For a mesh with no usable hidden-side color, check [texture engines and terms](https://github.com/JoaquimLegal/DrakeMesh/blob/main/docs/texture-models.md) before using `texture_existing_mesh`.
4. For a generation request send one local image path OR a prompt to `submit_asset`. Use real front plus back, left or right images for a multiview request. Only enable restricted engines after the user accepts the applicable terms. The Colab backend transfers inputs to Google and requests a T4 when no session is supplied. Respect quota pauses. Never collect credentials in chat.
5. Keep the ID. Use `wait_asset` with compact results and bounded waits. If interrupted, check status before `recover_asset`. Inspect errors and session cleanup. Use `plan_batch` and `submit_batch` for a shared runtime. Monitor `batch_progress`.
6. Check `postprocess_error`, `mesh_report` and `inspect_view`. Request one sheet first, then individual angles as needed. Use `render_asset_views` for missing views. A raw GLB can survive a failed Blender pass. Report actual counts, UV and material status, open edges and any unfinished work. With projected appearance, report direct coverage and call out approximated surfaces.
7. Return verified paths from `asset_path`. Import through `open_in_blender` when requested. Preserve unrelated scene content. Use `package_asset` for a local ZIP. Upload only to an explicitly authorized release and review the contents first.

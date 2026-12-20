"""MCP stdio tools. Images are attached only when the agent requests a view."""
from typing_extensions import TypedDict

from mcp.server.fastmcp import FastMCP, Image

from . import accounts, batch, jobs, notebook
from .catalog import DEFAULT_PROFILE, VIEWS, capabilities, plan
from .cli import runtime

server = FastMCP("DrakeMesh")


@server.tool()
def model_catalog(compact: bool = True) -> dict:
    """List generation engines, profiles, licensing, formats and render views."""
    return capabilities(compact)


@server.tool()
def plan_asset(profile: str = DEFAULT_PROFILE, engine: str = "auto", prompt_only: bool = False,
               accept_model_terms: bool = False, target_faces: int | None = None,
               texture_size: int | None = None, asset_kind: str = "prop", lods: list[float] | None = None,
               multiview: bool = False, collision: str = "none", appearance: str = "auto",
               device: str = "cuda", surface_maps: str = "none", detail_size: int = 1024,
               texture_fallback: str = "mirror") -> dict:
    """Choose an engine and inspect footprint and estimated time without allocating compute."""
    return plan(profile, engine, prompt_only, accept_model_terms, target_faces, texture_size,
                asset_kind, lods, multiview, collision, appearance, device,
                surface_maps=surface_maps, detail_size=detail_size, texture_fallback=texture_fallback)


@server.tool()
def runtime_info(session: str | None = None, gpu: bool = False, account: str | None = None) -> dict:
    """List Colab sessions, inspect a named session, or probe its allocated GPU."""
    return runtime("list" if not session else ("probe" if gpu else "status"), session, account)


@server.tool()
def submit_asset(image: str | None = None, prompt: str | None = None, profile: str = DEFAULT_PROFILE,
                 engine: str = "auto", backend: str = "colab", session: str | None = None,
                 allocate: bool | None = None, accept_model_terms: bool = False, target_faces: int | None = None,
                 texture_size: int | None = None, formats: list[str] | None = None,
                 views: list[str] | None = None, open_blender: bool = False, seed: int = 42,
                 time_limit: int = 2400, label: str = "", reuse: bool = True,
                 account: str | None = None, references: dict[str, str] | None = None, device: str = "cuda",
                 asset_kind: str = "prop", lods: list[float] | None = None, collision: str = "none",
                 appearance: str = "auto", editable: bool = True, material_image: str | None = None,
                 scale: list[float] | None = None, rotation: list[float] | None = None,
                 offset: list[float] | None = None, photo_texture: str | None = None,
                 projection_view: str = "auto", photo_textures: dict[str, str] | None = None,
                 surface_maps: str = "none", detail_size: int = 1024, texture_fallback: str = "mirror") -> dict:
    """Queue asynchronously. Colab requests and releases a T4 by default unless a named session is supplied."""
    return jobs.submit(image=image, prompt=prompt, profile=profile, engine=engine, backend=backend, session=session,
                       allocate=allocate, accept_model_terms=accept_model_terms, target_faces=target_faces,
                       texture_size=texture_size, formats=formats or ("glb",),
                       views=VIEWS if views == ["all"] else (views or ()), open_blender=open_blender,
                       seed=seed, time_limit=time_limit, label=label, reuse=reuse, account=account,
                       references=references, asset_kind=asset_kind, lods=lods, collision=collision, device=device,
                       appearance=appearance, editable=editable, material_image=material_image,
                       scale=scale, rotation=rotation, offset=offset, photo_texture=photo_texture,
                       projection_view=projection_view, photo_textures=photo_textures,
                       surface_maps=surface_maps, detail_size=detail_size, texture_fallback=texture_fallback)


@server.tool()
def adopt_asset(path: str, profile: str = "balanced", target_faces: int | None = None,
                texture_size: int | None = None, formats: list[str] | None = None,
                views: list[str] | None = None, open_blender: bool = False, asset_kind: str = "prop",
                lods: list[float] | None = None, collision: str = "none", appearance: str = "auto",
                material_image: str | None = None, scale: list[float] | None = None,
                rotation: list[float] | None = None, offset: list[float] | None = None,
                editable: bool = True, label: str = "", photo_texture: str | None = None,
                projection_view: str = "auto", photo_textures: dict[str, str] | None = None,
                 surface_maps: str = "none", detail_size: int = 1024, texture_fallback: str = "mirror") -> dict:
    """Finish an existing local GLB through Blender without GPU generation."""
    return jobs.submit(existing_asset=path, profile=profile, target_faces=target_faces, texture_size=texture_size,
                       formats=formats or ("glb",), views=VIEWS if views == ["all"] else (views or ()),
                       open_blender=open_blender, asset_kind=asset_kind, lods=lods, collision=collision,
                       appearance=appearance, material_image=material_image, scale=scale, rotation=rotation,
                       offset=offset, editable=editable, label=label, photo_texture=photo_texture,
                       projection_view=projection_view, photo_textures=photo_textures,
                       surface_maps=surface_maps, detail_size=detail_size, texture_fallback=texture_fallback)


@server.tool()
def revise_asset(job_id: str, variant: str = "raw", profile: str = "balanced",
                 appearance: str = "auto", material_image: str | None = None,
                 scale: list[float] | None = None, rotation: list[float] | None = None,
                 offset: list[float] | None = None, target_faces: int | None = None,
                 texture_size: int | None = None, formats: list[str] | None = None,
                 views: list[str] | None = None, open_blender: bool = False, label: str = "",
                 editable: bool = True, asset_kind: str = "prop", lods: list[float] | None = None,
                 collision: str = "none", photo_texture: str | None = None,
                 projection_view: str = "auto", photo_textures: dict[str, str] | None = None,
                 surface_maps: str = "none", detail_size: int = 1024, texture_fallback: str = "mirror") -> dict:
    """Create a separate editable Blender version from an existing job without recomputing inference."""
    return jobs.revise(
        job_id=job_id, variant=variant, profile=profile, appearance=appearance, material_image=material_image,
        scale=scale, rotation=rotation, offset=offset, target_faces=target_faces, texture_size=texture_size,
        formats=formats or (), views=VIEWS if views == ["all"] else (("perspective",) if views is None else views),
        open_blender=open_blender, label=label, editable=editable, asset_kind=asset_kind, lods=lods, collision=collision,
        photo_texture=photo_texture, projection_view=projection_view, photo_textures=photo_textures,
        surface_maps=surface_maps, detail_size=detail_size, texture_fallback=texture_fallback,
    )


@server.tool()
def texture_existing_mesh(path: str, image: str, accept_model_terms: bool = False,
                          engine: str = "mv-adapter", texture_prompt: str = "", backend: str = "colab",
                          session: str | None = None, appearance: str = "projected", projection_view: str = "front",
                          texture_size: int = 2048, surface_maps: str = "none", detail_size: int = 1024,
                          views: list[str] | None = None) -> dict:
    """Queue MV-Adapter for a local GLB and photo. The default keeps source pixels over generated fill."""
    return jobs.texture_mesh(
        path, image, engine=engine, accept_model_terms=accept_model_terms, texture_prompt=texture_prompt,
        backend=backend, session=session, appearance=appearance, projection_view=projection_view,
        texture_size=texture_size, surface_maps=surface_maps, detail_size=detail_size,
        views=VIEWS if views == ["all"] else views if views is not None else ("front", "back"),
    )


@server.tool()
def generate_texture_maps(source: str, output: str, detail_size: int = 1024, upscale: int = 0) -> dict:
    """Generate inferred normal and height maps locally with DeepBump. Can upscale base color."""
    from .materials import generate

    return generate(source, output, detail_size, upscale)


@server.tool()
def asset_status(job_id: str, compact: bool = True) -> dict:
    """Get persistent stage, timing, GPU, errors and available artifacts."""
    return jobs.status(job_id, compact=compact)


@server.tool()
def wait_asset(job_id: str, seconds: int = 25, compact: bool = True) -> dict:
    """Wait for completion, cancellation or failure for up to 45 seconds."""
    return jobs.wait(job_id, min(seconds, 45), compact=compact)


@server.tool()
def recover_asset(job_id: str) -> dict:
    """Reconnect a nonterminal job to its runtime after a local worker interruption."""
    return jobs.recover(job_id)


@server.tool()
def cancel_asset(job_id: str) -> dict:
    """Request cancellation of queued or running inference."""
    return jobs.cancel(job_id)


@server.tool()
def list_assets(query: str = "", limit: int = 12) -> list[dict]:
    """Search the local library by label, profile, engine, status or job ID."""
    return jobs.list_jobs(query, limit)


@server.tool()
def asset_path(job_id: str, variant: str = "finished", format_name: str = "glb") -> dict:
    """Get a local GLB, editable BLEND, or another requested export path."""
    return {"path": str(jobs.exported_file(job_id, format_name, variant))}


@server.tool()
def inspect_view(job_id: str, view: str = "sheet") -> Image:
    """Return just one requested render, a contact sheet, or the original reference."""
    return Image(path=jobs.preview(job_id, view))


@server.tool()
def render_asset_views(job_id: str, views: list[str]) -> dict:
    """Render additional directional views from the downloaded GLB without rerunning generation."""
    return jobs.render_views(job_id, views)


@server.tool()
def open_in_blender(job_id: str, variant: str = "finished") -> dict:
    """Import into a dedicated collection through the local Blender bridge or return the GLB path."""
    return jobs.import_asset(job_id, variant)


@server.tool()
def package_asset(job_id: str, destination: str | None = None) -> dict:
    """Write a portable ZIP with exports and integrity manifest, optionally inside a local Git checkout."""
    return jobs.package(job_id, destination)


@server.tool()
def upload_github_release_asset(job_id: str, repo: str, tag: str) -> dict:
    """Attach the asset ZIP to an existing GitHub release. Only call when the user has authorized that upload."""
    return jobs.upload_release(job_id, repo, tag)


@server.tool()
def collect_notebook_asset(job_id: str, source: str) -> dict:
    """Verify a result ZIP downloaded from a hosted Colab notebook and run local finishing."""
    return notebook.collect(job_id, source)


class BatchItem(TypedDict, total=False):
    image: str
    existing_asset: str
    prompt: str
    references: dict[str, str]
    label: str
    profile: str
    asset_kind: str
    engine: str
    accept_model_terms: bool
    target_faces: int
    texture_size: int
    lods: list[float]
    collision: str
    device: str
    appearance: str
    editable: bool
    material_image: str
    photo_texture: str
    projection_view: str
    photo_textures: dict[str, str]
    surface_maps: str
    detail_size: int
    texture_fallback: str
    scale: list[float]
    rotation: list[float]
    offset: list[float]
    formats: list[str]
    views: list[str]
    open_blender: bool
    seed: int
    time_limit: int
    reuse: bool


@server.tool()
def plan_batch(items: list[BatchItem], defaults: BatchItem | None = None,
               backend: str = "colab", detail: bool = False) -> dict:
    """Preview per-item budgets and estimated warm GPU time without enqueueing."""
    return batch.plan(items, defaults, backend, detail=detail)


@server.tool()
def submit_batch(items: list[BatchItem], defaults: BatchItem | None = None, backend: str = "colab",
                 session: str | None = None, account: str | None = None, allocate: bool | None = None) -> dict:
    """Queue up to 100 assets in one named runtime. Use asset backend to batch existing GLBs."""
    return batch.submit(items, defaults, backend, session, account, allocate)


@server.tool()
def batch_progress(batch_id: str, wait_seconds: int = 0, detail: bool = False) -> dict:
    """Read compact job counts or expand item statuses. Optionally wait for a terminal state."""
    if wait_seconds:
        batch.wait(batch_id, min(wait_seconds, 45))
    return batch.status(batch_id, detail=detail)


@server.tool()
def batch_control(batch_id: str, action: str) -> dict:
    """Use cancel or resume. Resume retains the original runtime account."""
    if action == "cancel":
        return batch.cancel(batch_id)
    if action == "resume":
        return batch.resume(batch_id)
    raise ValueError("Invalid batch action.")


@server.tool()
def mesh_report(job_id: str, compact: bool = True) -> dict:
    """Return measured Blender geometry, bounds, textures, and LOD statistics."""
    return jobs.mesh_info(job_id, compact)


@server.tool()
def colab_profiles() -> list[dict]:
    """List named Colab identities configured locally, with no credential contents or paths."""
    return accounts.list_profiles()


@server.tool()
def collect_notebook_batch(batch_id: str, source: str) -> dict:
    """Collect one result ZIP from a hosted notebook batch."""
    return batch.collect(batch_id, source)



def main():
    server.run(transport="stdio")


if __name__ == "__main__":
    main()

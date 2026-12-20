"""JSON CLI for agents and terminals."""
import argparse
import json
import subprocess
import sys
import zipfile
from pathlib import Path

from . import accounts, batch, jobs, notebook
from .catalog import APPEARANCES, DEFAULT_PROFILE, FORMATS, PROFILES, PROJECTION_VIEWS, VIEWS, capabilities, plan
from .common import read_json
from .transport import Colab


def generation_options(parser, engine=True):
    parser.add_argument("--profile", choices=PROFILES, default=DEFAULT_PROFILE)
    if engine:
        parser.add_argument("--engine", default="auto")
    parser.add_argument("--target-faces", type=int)
    parser.add_argument("--texture-size", type=int)
    if engine:
        parser.add_argument("--accept-model-terms", action="store_true")
    parser.add_argument("--asset-kind", choices=("prop", "character", "environment", "sculpture"), default="prop")
    parser.add_argument("--lod", dest="lods", type=float, action="append")
    parser.add_argument("--collision", choices=("none", "convex"), default="none")


def surface_options(parser):
    parser.add_argument("--surface-maps", choices=("none", "deepbump"), default="none")
    parser.add_argument("--detail-size", type=int, default=1024, choices=(256, 512, 1024, 2048))
    parser.add_argument("--texture-fallback", choices=("mirror", "existing"), default="mirror")


def output_options(parser):
    surface_options(parser)
    parser.add_argument("--format", dest="formats", action="append", choices=FORMATS, default=[])
    parser.add_argument("--view", dest="views", action="append", choices=(*VIEWS, "all"), default=[])
    parser.add_argument("--open-blender", action="store_true")
    parser.add_argument("--label", default="")
    parser.add_argument("--appearance", choices=APPEARANCES, default="auto")
    parser.add_argument("--material-image", help="UV atlas matching the mesh's UV layout.")
    parser.add_argument("--photo-texture", help="Photo to project. Defaults to the generation input.")
    parser.add_argument("--projection-view", choices=PROJECTION_VIEWS, default="auto")
    parser.add_argument("--projection-photo", dest="photo_args", action="append", default=[],
                        help="Repeat view=path.png for registered photos from multiple directions.")
    parser.add_argument("--no-editable", dest="editable", action="store_false")
    for transform in ("scale", "rotation", "offset"):
        parser.add_argument(f"--{transform}", type=float, nargs=3, metavar=("X", "Y", "Z"))


def parser():
    app = argparse.ArgumentParser(prog="drakemesh")
    sub = app.add_subparsers(dest="command", required=True)
    clients = sub.add_parser("agent-config")
    clients.add_argument("client", choices=(
        "codex", "claude-code", "claude-desktop", "cursor", "gemini", "vscode", "opencode", "stdio"))
    clients.add_argument("--portable", action="store_true", help="Use a pinned GitHub release with uvx.")
    sub.add_parser("doctor", help="Check installed binaries without logging in or asking Colab for a GPU.")
    paint = sub.add_parser("texture-mesh", help="Use an optional CUDA model to color an existing GLB.")
    paint.add_argument("path")
    paint.add_argument("--image", required=True)
    paint.add_argument("--engine", choices=("mv-adapter",), default="mv-adapter")
    paint.add_argument("--texture-prompt", default="")
    paint.add_argument("--accept-model-terms", action="store_true")
    paint.add_argument("--backend", choices=("colab", "local"), default="colab")
    paint.add_argument("--session")
    paint.add_argument("--account")
    paint.add_argument("--appearance", choices=("projected", "original"), default="projected")
    paint.add_argument("--projection-view", choices=PROJECTION_VIEWS, default="front")
    paint.add_argument("--texture-size", type=int, default=2048)
    paint.add_argument("--surface-maps", choices=("none", "deepbump"), default="none")
    paint.add_argument("--detail-size", type=int, default=1024)
    paint.add_argument("--target-faces", type=int, default=0)
    paint.add_argument("--format", dest="formats", action="append", choices=FORMATS, default=[])
    paint.add_argument("--view", dest="views", action="append", choices=(*VIEWS, "all"), default=[])
    paint.add_argument("--seed", type=int, default=42)
    paint.add_argument("--time-limit", type=int, default=2400)
    paint.add_argument("--label", default="")
    paint.add_argument("--open-blender", action="store_true")
    paint.add_argument("--no-editable", dest="editable", action="store_false")
    maps = sub.add_parser("texture-maps", help="Generate normal and height maps from a color image.")
    maps.add_argument("source")
    maps.add_argument("--output", required=True)
    maps.add_argument("--detail-size", type=int, default=1024, choices=(256, 512, 1024, 2048))
    maps.add_argument("--upscale", type=int, default=0, choices=(0, 2, 4))
    sub.add_parser("catalog").add_argument("--compact", action="store_true")
    choose = sub.add_parser("plan")
    generation_options(choose)
    surface_options(choose)
    choose.add_argument("--appearance", choices=APPEARANCES, default="auto")
    choose.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    choose.add_argument("--prompt-only", action="store_true")
    choose.add_argument("--multiview", action="store_true")
    submit = sub.add_parser("submit")
    generation_options(submit)
    output_options(submit)
    submit.add_argument("--image")
    submit.add_argument("--prompt")
    submit.add_argument("--backend", choices=("colab", "local", "notebook"), default="colab")
    submit.add_argument("--session")
    submit.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    submit.add_argument("--account")
    submit.add_argument("--reference", dest="reference_args", action="append", default=[],
                        help="Provide front=path.png, back=..., left=... or right=...")
    allocation = submit.add_mutually_exclusive_group()
    allocation.add_argument("--allocate", dest="allocate", action="store_true",
                            help="Request a T4. Default for Colab without --session.")
    allocation.add_argument("--no-allocate", dest="allocate", action="store_false",
                            help="Require an existing Colab session.")
    submit.set_defaults(allocate=None)
    submit.add_argument("--seed", type=int, default=42)
    submit.add_argument("--time-limit", type=int, default=2400)
    submit.add_argument("--no-reuse", dest="reuse", action="store_false")
    asset = sub.add_parser("adopt")
    generation_options(asset)
    output_options(asset)
    asset.add_argument("existing_asset")
    asset.set_defaults(profile="balanced")
    revision = sub.add_parser("revise")
    generation_options(revision, engine=False)
    output_options(revision)
    revision.add_argument("job_id")
    revision.add_argument("--variant", choices=("raw", "finished"), default="raw")
    revision.set_defaults(profile="balanced", views=["perspective"])
    for name in ("status", "wait", "cancel", "recover", "artifact", "preview", "open-blender", "package",
                 "notebook", "collect", "mesh-info"):
        cmd = sub.add_parser(name)
        cmd.add_argument("job_id")
        if name in ("wait", "status", "mesh-info"):
            cmd.add_argument("--compact", action="store_true")
        if name == "wait":
            cmd.add_argument("--seconds", type=int, default=30)
        elif name in ("artifact", "open-blender"):
            cmd.add_argument("--variant", choices=("raw", "finished"), default="finished")
            if name == "artifact":
                cmd.add_argument("--format", dest="format_name", choices=FORMATS, default="glb")
        elif name == "preview":
            cmd.add_argument("--view", choices=(*VIEWS, "sheet", "reference"), default="sheet")
        elif name == "package":
            cmd.add_argument("--destination")
        elif name == "collect":
            cmd.add_argument("source")
    library = sub.add_parser("library")
    library.add_argument("--query", default="")
    library.add_argument("--limit", type=int, default=20)
    render = sub.add_parser("render-views")
    render.add_argument("job_id")
    render.add_argument("views", nargs="+", choices=(*VIEWS, "all"))
    github = sub.add_parser("github-upload")
    github.add_argument("job_id")
    github.add_argument("--repo", required=True)
    github.add_argument("--tag", required=True)
    runtime = sub.add_parser("runtime")
    runtime.add_argument("action", choices=("list", "start", "status", "probe", "stop", "usage"))
    runtime.add_argument("--session")
    runtime.add_argument("--account")
    profile = sub.add_parser("accounts").add_subparsers(dest="account_action", required=True)
    profile.add_parser("list")
    add = profile.add_parser("add")
    add.add_argument("name")
    add.add_argument("--adc", required=True)
    batches = sub.add_parser("batch").add_subparsers(dest="batch_action", required=True)
    configure = batches.add_parser("submit")
    configure.add_argument("manifest")
    estimate = batches.add_parser("plan")
    estimate.add_argument("manifest")
    estimate.add_argument("--detail", action="store_true")
    for action in ("status", "wait", "cancel", "resume", "collect"):
        op = batches.add_parser(action)
        op.add_argument("batch_id")
        if action == "collect":
            op.add_argument("source")
        if action == "status":
            op.add_argument("--detail", action="store_true")
        if action == "wait":
            op.add_argument("--seconds", type=int, default=30)
    return app


def runtime(action, session, account=None):
    colab = Colab(session, account)
    if action in ("start", "stop", "status", "probe") and not session:
        raise ValueError("Supply --session.")
    if action == "probe":
        if not colab.status():
            raise ValueError("Colab session unavailable.")
        return colab.probe()
    if action == "status":
        result = colab.status()
        return {"session": session, "active": bool(result), "output": result}
    command, args = {"start": ("new", ("--gpu", "T4")), "list": ("sessions", ()),
                     "stop": ("stop", ()), "status": ("status", ()), "usage": ("usage", ())}[action]
    if action == "start":
        existing = colab.status()
        if existing:
            return {"session": session, "status": existing, "reused": True}
    return {"session": session, "output": colab.command(command, *args, timeout=180).stdout.strip()}


def dispatch(command, args):
    if command == "texture-mesh":
        args["views"] = VIEWS if "all" in args["views"] else args["views"] or ("front", "back")
        return jobs.texture_mesh(**args)
    if command == "texture-maps":
        from .materials import generate
        return generate(**args)
    if command == "agent-config":
        from .clients import configuration
        return configuration(**args)
    if command == "doctor":
        from .clients import doctor
        return doctor()
    if command == "accounts":
        action = args.pop("account_action")
        return accounts.list_profiles() if action == "list" else accounts.add(**args)
    if command == "batch":
        action = args.pop("batch_action")
        if action in ("submit", "plan"):
            manifest = read_json(Path(args["manifest"]).expanduser())
            if not isinstance(manifest, dict):
                raise ValueError("Batch manifest must be a JSON object.")
            if set(manifest) - {"items", "defaults", "backend", "session", "account", "allocate"}:
                raise ValueError("Unknown keys in batch manifest.")
            if "items" not in manifest:
                raise ValueError("The batch manifest must include items.")
            return batch.submit(**manifest) if action == "submit" else batch.plan(**manifest, detail=args["detail"])
        return {"status": batch.status, "wait": batch.wait, "cancel": batch.cancel, "resume": batch.resume, "collect": batch.collect}[action](**args)
    if command in ("submit", "adopt", "revise"):
        references = {}
        for argument in args.pop("reference_args", []):
            view, separator, path = argument.partition("=")
            if not separator or not path or view in references:
                raise ValueError("Use --reference view=path once per view.")
            references[view] = path
        if references:
            args["references"] = references
        photos = {}
        for argument in args.pop("photo_args", []):
            view, separator, path = argument.partition("=")
            if not separator or not path or view in photos or view not in PROJECTION_VIEWS[1:]:
                raise ValueError("Use --projection-photo view=path once per valid direction.")
            photos[view] = path
        if photos:
            args["photo_textures"] = photos
        if "all" in args["views"]:
            args["views"] = VIEWS
        return jobs.revise(**args) if command == "revise" else jobs.submit(**args)
    if command == "artifact":
        return {"path": str(jobs.exported_file(**args))}
    if command == "preview":
        return {"path": str(jobs.preview(**args))}
    if command == "notebook":
        job = jobs.directory(args["job_id"])
        if jobs.status(args["job_id"])["status"] != "waiting_notebook":
            raise ValueError("The job must be waiting for a notebook.")
        return notebook.create(job)
    handler = {"catalog": capabilities, "plan": plan, "status": jobs.status, "wait": jobs.wait,
               "cancel": jobs.cancel, "recover": jobs.recover, "open-blender": jobs.import_asset,
               "package": jobs.package, "library": jobs.list_jobs, "collect": notebook.collect, "runtime": runtime,
               "github-upload": jobs.upload_release, "render-views": jobs.render_views, "mesh-info": jobs.mesh_info}
    return handler[command](**args)


def main():
    args = vars(parser().parse_args())
    command = args.pop("command")
    try:
        result = dispatch(command, args)
        print(json.dumps(result, ensure_ascii=False, indent=2))
    except (ValueError, OSError, RuntimeError, subprocess.SubprocessError, zipfile.BadZipFile) as exc:
        print(json.dumps({"error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()

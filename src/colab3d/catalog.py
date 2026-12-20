"""Route by asset needs before provisioning a GPU."""
from dataclasses import asdict

from .engines import catalog, get_engine

DEFAULT_PROFILE = "quality"
APPEARANCES = ("auto", "original", "textured", "projected", "clay")
PROJECTION_VIEWS = ("auto", "front", "back", "left", "right", "top", "bottom")
PROFILES = {
    "quality": {"engine": "triposg", "surface_resolution": 256, "target_faces": 0, "texture_resolution": 4096},
    "draft": {"engine": "triposr", "surface_resolution": 128, "target_faces": 5000, "texture_resolution": 0},
    "low-poly": {"engine": "triposr", "surface_resolution": 192, "target_faces": 4000, "texture_resolution": 512},
    "balanced": {"engine": "triposr", "surface_resolution": 192, "target_faces": 24000, "texture_resolution": 1024},
    "realistic": {"engine": "triposg", "surface_resolution": 256, "target_faces": 0, "texture_resolution": 0},
    "textured": {"engine": "stable-fast-3d", "surface_resolution": 192, "target_faces": 0, "texture_resolution": 1024},
    "mobile-game": {"engine": "triposr", "surface_resolution": 192, "target_faces": 3000, "texture_resolution": 512},
    "game-prop": {"engine": "triposr", "surface_resolution": 256, "target_faces": 12000, "texture_resolution": 1024},
    "hero-game": {"engine": "triposr", "surface_resolution": 256, "target_faces": 40000, "texture_resolution": 2048},
}
GAME_PROFILES = {"mobile-game", "game-prop", "hero-game"}
FORMATS = ("glb", "blend", "obj", "fbx", "stl", "ply")
VIEWS = ("front", "back", "left", "right", "top", "bottom", "perspective")
REFERENCE_VIEWS = ("front", "back", "left", "right")
TEXT_MODEL = "segmind/SSD-1B"

RESEARCH_MODELS = {
    "partpacker": {"use": "part-based geometry", "reported_vram_gb": 10,
                   "status": "candidate, unverified on Colab T4",
                   "source": "https://github.com/NVlabs/PartPacker"},
    "hunyuan-omni": {"use": "shape control", "reported_vram_gb": 10,
                    "status": "candidate, custom terms and unverified on T4",
                    "source": "https://github.com/Tencent-Hunyuan/Hunyuan3D-Omni"},
    "trellis-2": {"use": "materials and appearance", "reported_vram_gb": 24,
                  "status": "exceeds the T4 memory budget",
                  "source": "https://github.com/microsoft/TRELLIS.2"},
    "hunyuan-2.1-full": {"use": "geometry and PBR textures", "reported_vram_gb": 29,
                         "status": "full pipeline exceeds the T4 memory budget",
                         "source": "https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1"},
}



def plan(profile=DEFAULT_PROFILE, engine="auto", prompt_only=False, accept_model_terms=False,
         target_faces=None, texture_size=None, asset_kind="prop", lods=None, multiview=False, collision="none",
         appearance="auto", device="cuda", existing_asset=False, material_image=None,
         surface_maps="none", detail_size=1024, texture_fallback="mirror"):
    if profile not in PROFILES:
        raise ValueError(f"Unknown profile {profile}. Choose from {', '.join(PROFILES)}.")
    if asset_kind not in ("prop", "character", "environment", "sculpture"):
        raise ValueError("Choose prop, character, environment or sculpture.")
    options = dict(PROFILES[profile])
    default = options.pop("engine")
    if (appearance == "auto" and profile == DEFAULT_PROFILE and engine in ("auto", "triposg")
            and device == "cuda" and not (existing_asset or multiview or material_image)
            and texture_size != 0):
        appearance = "projected"
    if appearance not in APPEARANCES:
        raise ValueError("Choose auto, original, textured, projected or clay for appearance.")
    if device not in ("cuda", "cpu"):
        raise ValueError("Choose cuda or cpu.")
    if device == "cpu" and (prompt_only or multiview):
        raise ValueError("CPU mode needs a single image.")
    if material_image and appearance not in ("auto", "textured"):
        raise ValueError("Choose auto or textured when supplying a texture.")
    if surface_maps not in ("none", "deepbump") or detail_size not in (256, 512, 1024, 2048):
        raise ValueError("Unsupported surface-map model or detail size.")
    if texture_fallback not in ("mirror", "existing"):
        raise ValueError("Unsupported photo projection fallback.")
    if appearance != "projected" and (surface_maps != "none" or texture_fallback != "mirror"):
        raise ValueError("Surface maps and texture fallback require projected appearance.")
    if surface_maps != "none":
        options.update(surface_maps=surface_maps, detail_size=detail_size)
    if texture_fallback != "mirror":
        options["texture_fallback"] = texture_fallback
    if texture_size and appearance in ("clay", "original"):
        raise ValueError("A texture size requires auto, textured or projected appearance.")
    if appearance in ("textured", "projected") and texture_size == 0:
        raise ValueError("Textured appearance needs a nonzero texture size.")
    wants_color = bool(texture_size or appearance == "textured") and not material_image and appearance != "projected"
    if engine == "auto":
        if multiview:
            engine = "hunyuan-2-mv-turbo"
        elif device == "cpu" or (profile == DEFAULT_PROFILE and wants_color):
            engine = "triposr"
    if existing_asset:
        # Local finishing needs no model credentials, even for a geometry-only profile.
        engine = "triposr"
    selected = get_engine(default if engine == "auto" else engine)
    if device == "cpu" and selected.id != "triposr":
        raise ValueError("The CPU backend supports TripoSR only.")
    if selected.input_kind == "mesh_photo":
        raise ValueError("Use texture-mesh to run a mesh texturing engine.")
    if multiview != (selected.input_kind == "multiview"):
        raise ValueError("Choose an engine that supports this number of references.")
    if (selected.gated or selected.terms_required) and not accept_model_terms:
        access = " and runtime access to its weights" if selected.gated else ""
        raise ValueError(f"{selected.label} requires acceptance of {selected.license}{access}.")
    if profile in GAME_PROFILES:
        scale = {"prop": 1, "character": 1.5, "environment": 2, "sculpture": 1}[asset_kind]
        options["target_faces"] = int(options["target_faces"] * scale)
    if target_faces is not None:
        if target_faces != 0 and not 4 <= target_faces <= 2_000_000:
            raise ValueError("Set target triangles to 0 or a value from 4 to 2000000.")
        options["target_faces"] = target_faces
    if texture_size is not None:
        if texture_size not in (0, 256, 512, 1024, 2048, 4096):
            raise ValueError("Use a texture size of 0, 256, 512, 1024, 2048 or 4096.")
        options["texture_resolution"] = texture_size
    if selected.appearance == "geometry" and wants_color:
        raise ValueError("This engine generates geometry only. Use TripoSR or Stable Fast 3D for color.")
    if selected.appearance == "geometry" and not material_image and appearance != "projected":
        options["texture_resolution"] = 0
    if appearance in ("original", "clay"):
        options["texture_resolution"] = 0
    elif appearance == "projected":
        options["texture_resolution"] = texture_size or (4096 if profile == DEFAULT_PROFILE else 2048)
    elif appearance == "textured" and profile == DEFAULT_PROFILE and texture_size is None:
        options["texture_resolution"] = 2048
    elif (appearance == "textured" or material_image) and not options["texture_resolution"]:
        options["texture_resolution"] = 1024
    if lods is None:
        lods = [0.5, 0.25] if profile in GAME_PROFILES else []
    if len(lods) > 4 or any(not 0.05 <= ratio <= 0.95 for ratio in lods):
        raise ValueError("Choose up to four LOD ratios between 0.05 and 0.95.")
    options["lods"] = sorted(set(lods), reverse=True)
    if collision not in ("none", "convex"):
        raise ValueError("Choose none or convex for collision.")
    options["collision"] = collision
    low, high = selected.warm_seconds
    return {
        "profile": profile,
        "asset_kind": asset_kind,
        "engine": asdict(selected),
        "device": device,
        "appearance": appearance,
        "options": options,
        "reference_generator": TEXT_MODEL if prompt_only else None,
        "estimate": {
            "warm_gpu_seconds": None if device == "cpu" else [low + (45 if prompt_only else 0), high + (240 if prompt_only else 0)],
            "cold_setup": "Variable, includes installation and weight downloads.",
            "blender": "Depends on geometry, baking, views and LODs.",
        },
    }


def capabilities(compact=False):
    if compact:
        return {"version": 4, "default_profile": DEFAULT_PROFILE, "profiles": list(PROFILES), "engines": list(catalog()),
                "formats": FORMATS, "backends": ["colab", "local", "notebook"], "batch": True,
                "reference_views": REFERENCE_VIEWS, "colab_default_gpu": "T4", "appearances": APPEARANCES,
                "projection_views": PROJECTION_VIEWS, "surface_maps": ["deepbump"]}
    return {"version": 4, "default_profile": DEFAULT_PROFILE, "profiles": PROFILES, "engines": [asdict(engine) for engine in catalog().values()],
            "formats": FORMATS, "views": VIEWS, "reference_views": REFERENCE_VIEWS,
            "text_to_image": TEXT_MODEL, "backends": ["colab", "local", "notebook"], "batch": True,
            "research": RESEARCH_MODELS, "colab_default_gpu": "T4", "appearances": APPEARANCES,
            "projection_views": PROJECTION_VIEWS, "surface_maps": ["deepbump"]}

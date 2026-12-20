"""Engine contract shared by the catalog and runtime."""
from dataclasses import dataclass
from importlib import import_module
from importlib.metadata import entry_points


@dataclass(frozen=True)
class Engine:
    id: str
    label: str
    module: str
    weights: str
    license: str
    minimum_free_mib: int
    appearance: str
    warm_seconds: tuple[int, int]
    gated: bool = False
    terms_required: bool = False
    input_kind: str = "image"

    def load(self):
        return import_module(self.module)


BUILTINS = {
    engine.id: engine for engine in (
        Engine("triposr", "TripoSR", "colab3d.engines.triposr", "stabilityai/TripoSR",
               "MIT", 7000, "vertex_color", (40, 100)),
        Engine("triposg", "TripoSG", "colab3d.engines.triposg", "VAST-AI/TripoSG",
               "MIT", 9000, "geometry", (85, 220)),
        Engine("hunyuan-2-mini-turbo", "Hunyuan3D 2 Mini Turbo", "colab3d.engines.hunyuan",
               "tencent/Hunyuan3D-2mini", "Tencent Hunyuan Community License",
               7000, "geometry", (60, 160), terms_required=True),
        Engine("hunyuan-2-mv-turbo", "Hunyuan3D 2 Multiview Turbo", "colab3d.engines.hunyuan",
               "tencent/Hunyuan3D-2mv", "Tencent Hunyuan Community License",
               10000, "geometry", (120, 260), terms_required=True, input_kind="multiview"),
        Engine("mv-adapter", "MV-Adapter SD2.1", "colab3d.engines.mvadapter",
               "huanngzh/mv-adapter", "Apache-2.0 adapter, OpenRAIL++ base, NVIDIA rasterizer license",
               10000, "uv_texture", (90, 320), terms_required=True, input_kind="mesh_photo"),
        Engine("stable-fast-3d", "Stable Fast 3D", "colab3d.engines.sf3d",
               "stabilityai/stable-fast-3d", "Stability AI Community License",
               7000, "uv_texture", (40, 140), gated=True),
    )
}


def catalog():
    installed = dict(BUILTINS)
    for entry in entry_points(group="colab3d.engines"):
        engine = entry.load()
        if not isinstance(engine, Engine) or engine.id != entry.name or engine.id in installed:
            raise ValueError(f"Invalid or duplicate engine registration {entry.name}")
        installed[engine.id] = engine
    return installed


def get_engine(engine_id):
    try:
        return BUILTINS[engine_id]
    except KeyError:
        try:
            return catalog()[engine_id]
        except KeyError:
            raise ValueError(f"Unknown engine {engine_id}") from None

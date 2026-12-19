"""Run with blender -b --factory-startup --python-exit-code 1 --python tests/blender_check.py."""
import sys
import tempfile
from pathlib import Path

import bpy

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from colab3d.blender_worker import decimate, mesh_stats


def check(path, expected=None):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    if path.suffix == ".blend":
        bpy.ops.wm.open_mainfile(filepath=str(path))
    else:
        bpy.ops.import_scene.gltf(filepath=str(path))
    objects = [obj for obj in bpy.context.scene.objects if obj.type == "MESH"]
    stats = mesh_stats(objects)
    if expected:
        assert stats["triangles"] == expected, stats
    if path.name == "ruby-game.glb":
        assert stats["objects_with_uv"] == 1
        assert any(tuple(im.size) == (2048, 2048) for im in bpy.data.images)
    obj = objects[0]
    point = obj.data.vertices[0]
    old = point.co.copy()
    point.co.x += 0.01
    assert abs(point.co.x - old.x - 0.01) < 1e-5
    point.co = old
    print("Verified", path.name, stats["triangles"], flush=True)
    return obj


if not bpy.app.background:
    raise RuntimeError("Run the test in an isolated background session.")
for filename, count in [("ruby-game.glb", 39986), ("ruby-low.glb", 3984), ("ruby-drake.glb", 434920)]:
    mesh = check(ROOT / "docs/assets" / filename, count)
decimate(mesh, 4000 / 434920)
mesh.data.validate()
stats = mesh_stats([mesh])
assert 0 < stats["triangles"] <= 4000 and not stats["boundary_edges"], stats
with tempfile.TemporaryDirectory() as temp:
    output = Path(temp) / "edit.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(output))
    check(output, stats["triangles"])
if "--" in sys.argv:
    for path in sys.argv[sys.argv.index("--") + 1:]:
        check(Path(path).resolve())

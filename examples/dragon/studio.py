"""Render the included TripoSG bust in a separate Blender background process."""
import sys
from pathlib import Path

import bpy
from mathutils import Vector


def finish(name, color, metal, roughness):
    material = bpy.data.materials.new(name)
    material.use_nodes = True
    shader = material.node_tree.nodes.get("Principled BSDF")
    shader.inputs["Base Color"].default_value = (*color, 1)
    shader.inputs["Metallic"].default_value = metal
    shader.inputs["Roughness"].default_value = roughness
    shader.inputs["Coat Weight"].default_value = 0.28
    return material


def light(name, position, energy, size, color):
    bpy.ops.object.light_add(type="AREA", location=position)
    obj = bpy.context.object
    obj.name = name
    obj.data.energy, obj.data.size, obj.data.color = energy, size, color
    obj.rotation_euler = (-obj.location).to_track_quat("-Z", "Y").to_euler()


if not bpy.app.background:
    raise RuntimeError("Run studio.py in background mode in a separate process.")
output = Path(sys.argv[-1]).resolve()
output.mkdir(parents=True, exist_ok=True)
source = Path(__file__).resolve().parents[2] / "docs/assets/ruby-drake.glb"
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=str(source))
dragon = next(obj for obj in bpy.context.scene.objects if obj.type == "MESH")
dragon.name = "Ruby Drake"
dragon.data.materials.clear()
for material in (
    finish("Oxide red lacquer", (0.29, 0.009, 0.016), 0.43, 0.31),
    finish("Blackened bronze", (0.028, 0.020, 0.018), 0.65, 0.32),
    finish("Pale brass", (0.68, 0.37, 0.12), 0.85, 0.27),
):
    dragon.data.materials.append(material)
for face in dragon.data.polygons:
    x, y, z = dragon.matrix_world @ face.center
    if z < -0.77:
        face.material_index = 2 if -0.801 < z < -0.787 else 1
    elif z > 0.66 + 0.27 * x and x > -0.36 and abs(y) > 0.06:
        face.material_index = 2
scene = bpy.context.scene
scene.world = bpy.data.worlds.new("Dark studio")
scene.world.color = (0.008, 0.008, 0.008)
scene.render.engine = "CYCLES"
scene.cycles.samples = 32
scene.cycles.use_denoising = True
scene.render.film_transparent = True
scene.render.use_stamp_filename = False
scene.render.image_settings.file_format = "PNG"
scene.render.resolution_x = scene.render.resolution_y = 1080
scene.render.resolution_percentage = 100
scene.view_settings.view_transform = "AgX"
scene.view_settings.look = "AgX - Medium High Contrast"
light("Softbox", (-3, -4, 4), 850, 3.2, (1, 0.85, 0.74))
light("Contour", (2, 2.5, 3), 1250, 2, (1, 0.53, 0.32))
light("Silver", (-2, 1, 1.6), 360, 1.6, (0.72, 0.85, 1))
light("Fill", (2, -3, 0.25), 150, 3, (0.92, 0.91, 1))
bpy.ops.object.camera_add(location=(-2.7, -6, 1.1))
camera = bpy.context.object
scene.camera = camera
camera.rotation_euler = (Vector((0, 0, -0.02)) - camera.location).to_track_quat("-Z", "Y").to_euler()
camera.data.type = "ORTHO"
camera.data.ortho_scale = 2.26
scene.render.filepath = "//studio.png"
bpy.ops.wm.save_as_mainfile(filepath=str(output / "ruby-studio.blend"), relative_remap=False)
bpy.ops.render.render(write_still=True)

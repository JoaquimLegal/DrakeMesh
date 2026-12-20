"""Blender background script. All editing occurs in an isolated scene."""
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

import bmesh
import bpy
from mathutils import Euler, Matrix, Vector

VIEWS = {
    "front": (0, -1, 0), "back": (0, 1, 0), "left": (-1, 0, 0), "right": (1, 0, 0),
    "top": (0, 0, 1), "bottom": (0, 0, -1), "perspective": (1, -2.3, 1.2),
}


def activate(obj):
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj


def triangle_count(obj):
    obj.data.calc_loop_triangles()
    return len(obj.data.loop_triangles)


def decimate(obj, ratio):
    activate(obj)
    modifier = obj.modifiers.new("Triangle budget", "DECIMATE")
    modifier.ratio = ratio
    modifier.use_collapse_triangulate = True
    bpy.ops.object.modifier_apply(modifier=modifier.name)
    # Tiny closed islands can collapse to two opposite triangles sharing all
    # three edges. The exporter drops one face, leaving a detached open triangle.
    # Remove only these zero-volume pairs. Preserve intentional open surfaces.
    topology = bmesh.new()
    try:
        topology.from_mesh(obj.data)
        debris = set()
        for face in topology.faces:
            if len(face.verts) != 3 or any(len(v.link_faces) != 2 for v in face.verts):
                continue
            if all(edge.is_manifold for edge in face.edges):
                debris.update(face.verts)
        if debris and len(debris) < len(topology.verts):
            bmesh.ops.delete(topology, geom=list(debris), context="VERTS")
            topology.to_mesh(obj.data)
            obj.data.update()
    finally:
        topology.free()


def mesh_stats(objects):
    corners = [obj.matrix_world @ Vector(corner) for obj in objects for corner in obj.bound_box]
    low = [min(corner[i] for corner in corners) for i in range(3)]
    high = [max(corner[i] for corner in corners) for i in range(3)]
    material_names = set()
    stats = {"objects": len(objects), "vertices": 0, "edges": 0, "polygons": 0, "triangles": 0,
             "boundary_edges": 0, "edges_with_3_plus_faces": 0, "loose_edges": 0,
             "objects_with_uv": 0, "objects_with_vertex_colors": 0,
             "bounds": {"min": low, "max": high, "dimensions": [b - a for a, b in zip(low, high)]}}
    for obj in objects:
        data = obj.data
        stats["vertices"] += len(data.vertices)
        stats["edges"] += len(data.edges)
        stats["polygons"] += len(data.polygons)
        stats["triangles"] += triangle_count(obj)
        stats["objects_with_uv"] += bool(data.uv_layers)
        stats["objects_with_vertex_colors"] += bool(data.color_attributes)
        material_names.update(mat.name for mat in data.materials if mat is not None)
        topology = bmesh.new()
        try:
            topology.from_mesh(data)
            for edge in topology.edges:
                uses = len(edge.link_faces)
                if uses == 0:
                    stats["loose_edges"] += 1
                elif uses == 1:
                    stats["boundary_edges"] += 1
                elif uses > 2:
                    stats["edges_with_3_plus_faces"] += 1
        finally:
            topology.free()
    stats["materials"] = len(material_names)
    return stats


def used_images(objects):
    return {node.image for obj in objects for material in obj.data.materials
            if material and material.node_tree
            for node in material.node_tree.nodes if node.type == "TEX_IMAGE" and node.image}


def resize_textures(objects, resolution, output):
    if not resolution:
        return
    for image in used_images(objects):
        width, height = image.size
        largest = max(width, height)
        if largest > resolution and width and height and image.source != "TILED":
            image.scale(max(1, round(width * resolution / largest)), max(1, round(height * resolution / largest)))
            image.update()
            target = Path(image.filepath_raw)
            if target.is_absolute() and target.is_relative_to(output):
                image.save()
            image.pack()


def create_lods(objects, ratios, output):
    lods = []
    for index, ratio in enumerate(ratios, 1):
        copies = []
        try:
            for original in objects:
                obj = original.copy()
                obj.data = original.data.copy()
                bpy.context.collection.objects.link(obj)
                obj.parent = None
                obj.matrix_world = original.matrix_world.copy()
                copies.append(obj)
                triangles = triangle_count(obj)
                if triangles > 4:
                    decimate(obj, max(4 / triangles, ratio))
            bpy.ops.object.select_all(action="DESELECT")
            for obj in copies:
                obj.select_set(True)
            path = f"asset-lod{index}.glb"
            bpy.ops.export_scene.gltf(filepath=str(output / path), export_format="GLB", use_selection=True)
            stats = mesh_stats(copies)
            lods.append({"level": index, "ratio": ratio, "path": path, "triangles": stats["triangles"],
                         "boundary_edges": stats["boundary_edges"],
                         "edges_with_3_plus_faces": stats["edges_with_3_plus_faces"]})
        finally:
            for obj in copies:
                data = obj.data
                bpy.data.objects.remove(obj, do_unlink=True)
                if not data.users:
                    bpy.data.meshes.remove(data)
    return lods


def create_collision(objects, output):
    hull = bmesh.new()
    data = None
    obj = None
    try:
        # Use the finished detail mesh to keep collision coordinates in GLB space.
        for original in objects:
            for vertex in original.data.vertices:
                hull.verts.new(original.matrix_world @ vertex.co)
        bmesh.ops.remove_doubles(hull, verts=list(hull.verts), dist=1e-7)
        if len(hull.verts) < 4:
            return {"kind": "convex", "warning": "Geometry does not define a convex volume."}
        result = bmesh.ops.convex_hull(hull, input=list(hull.verts), use_existing_faces=False)
        unused = [element for element in result["geom_unused"] + result["geom_interior"]
                  if isinstance(element, bmesh.types.BMVert) and element.is_valid]
        if unused:
            bmesh.ops.delete(hull, geom=list(set(unused)), context="VERTS")
        if not hull.faces or abs(hull.calc_volume(signed=True)) < 1e-12:
            return {"kind": "convex", "warning": "Geometry does not define a convex volume."}
        data = bpy.data.meshes.new("Collision convex")
        hull.to_mesh(data)
        obj = bpy.data.objects.new("Collision convex", data)
        bpy.context.collection.objects.link(obj)
        activate(obj)
        path = "asset-collision.glb"
        bpy.ops.export_scene.gltf(filepath=str(output / path), export_format="GLB", use_selection=True)
        return {"kind": "convex", "path": path, "triangles": triangle_count(obj)}
    finally:
        hull.free()
        if obj is not None:
            bpy.data.objects.remove(obj, do_unlink=True)
        if data is not None and not data.users:
            bpy.data.meshes.remove(data)


def quality_checks(after, textures, target, resolution):
    return {
        "within_triangle_target": after["triangles"] <= target if target else None,
        "within_texture_limit": all(max(size) <= resolution for size in textures.values()) if resolution else None,
        "all_meshes_have_uv": after["objects_with_uv"] == after["objects"],
        "has_image_textures": bool(textures),
        "has_open_boundary": bool(after["boundary_edges"]),
        "has_edges_shared_by_3_plus_faces": bool(after["edges_with_3_plus_faces"]),
    }


def repair(obj):
    mesh = bmesh.new()
    try:
        mesh.from_mesh(obj.data)
        bmesh.ops.dissolve_degenerate(mesh, dist=1e-8, edges=list(mesh.edges))
        # Flip individual watertight components with negative signed volume.
        unseen = set(mesh.faces)
        while unseen:
            component = [unseen.pop()]
            for face in component:
                for edge in face.edges:
                    for adjacent in edge.link_faces:
                        if adjacent in unseen:
                            unseen.remove(adjacent)
                            component.append(adjacent)
            if not all(edge.is_manifold for face in component for edge in face.edges):
                continue
            points = [vert.co for vert in component[0].verts]
            origin = points[0]
            volume = 0.0
            for face in component:
                a, *others = [vert.co - origin for vert in face.verts]
                volume += sum(a.dot(b.cross(c)) for b, c in zip(others, others[1:]))
            if volume < 0:
                bmesh.ops.reverse_faces(mesh, faces=component)
        if not mesh.faces:
            raise ValueError("No faces remain after cleanup.")
        mesh.to_mesh(obj.data)
        obj.data.update()
    finally:
        mesh.free()


def unwrap(obj, force=False):
    if obj.data.uv_layers and not force:
        return
    activate(obj)
    bpy.ops.object.mode_set(mode="EDIT")
    try:
        bpy.ops.mesh.select_all(action="SELECT")
        bpy.ops.uv.smart_project(island_margin=0.02, area_weight=0.2)
    finally:
        bpy.ops.object.mode_set(mode="OBJECT")


def clear_appearance(obj):
    obj.data.materials.clear()
    for layer in list(obj.data.color_attributes):
        obj.data.color_attributes.remove(layer)


def assign_image_material(obj, material):
    unwrap(obj)
    clear_appearance(obj)
    obj.data.materials.append(material)
    for face in obj.data.polygons:
        face.material_index = 0


def make_image_material(source, output):
    # Load the copy from the final relative filename so OBJ/MTL can reference it.
    destination = output / "custom-base-color.png"
    shutil.copyfile(source, destination)
    image = bpy.data.images.load(str(destination), check_existing=False)
    image.pack()
    material = bpy.data.materials.new("DrakeMesh Base Color")
    material.use_nodes = True
    nodes = material.node_tree.nodes
    texture = nodes.new("ShaderNodeTexImage")
    texture.image = image
    material.node_tree.links.new(texture.outputs["Color"], nodes.get("Principled BSDF").inputs["Base Color"])
    return material


def asset_transform(settings):
    scale = Matrix.Diagonal((*settings.get("scale", (1, 1, 1)), 1))
    rotation = Euler(tuple(math.radians(degrees) for degrees in settings.get("rotation", (0, 0, 0))), "XYZ")
    offset = Matrix.Translation(settings.get("offset", (0, 0, 0)))
    return offset @ rotation.to_matrix().to_4x4() @ scale


def bake_vertex_color(obj, resolution, scene, output, index):
    data = obj.data
    colors = data.color_attributes.active_color
    if not colors:
        return False
    color_name = colors.name
    activate(obj)
    unwrap(obj)
    material = bpy.data.materials.new(obj.name + " Base Color")
    material.use_nodes = True
    data.materials.clear()
    data.materials.append(material)
    for polygon in data.polygons:
        polygon.material_index = 0
    nodes, links = material.node_tree.nodes, material.node_tree.links
    attribute = nodes.new("ShaderNodeVertexColor")
    attribute.layer_name = color_name
    emission = nodes.new("ShaderNodeEmission")
    surface = nodes.get("Material Output").inputs["Surface"]
    principled = nodes.get("Principled BSDF")
    links.new(attribute.outputs["Color"], emission.inputs["Color"])
    links.new(emission.outputs[0], surface)
    image = bpy.data.images.new(obj.name + "_basecolor", width=resolution, height=resolution, alpha=False)
    texture = nodes.new("ShaderNodeTexImage")
    texture.image = image
    nodes.active = texture
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 8
    bpy.ops.object.bake(type="EMIT", margin=max(4, resolution // 100))
    image.file_format = "PNG"
    image.filepath_raw = str(output / f"base-color-{index + 1}.png")
    image.save()
    image.pack()
    links.new(texture.outputs["Color"], principled.inputs["Base Color"])
    links.new(principled.outputs[0], surface)
    nodes.remove(attribute)
    nodes.remove(emission)
    for layer in list(data.color_attributes):
        data.color_attributes.remove(layer)
    return True


def attach_surface_maps(objects, runtime, output, detail_size):
    python, engine_python, engine_cli = runtime
    import numpy as np

    generated = []
    for index, obj in enumerate(objects, 1):
        result = subprocess.run(
            [python, "-m", "colab3d.materials", str(output / f"projected-base-color-{index}.png"),
             str(output), str(detail_size), f"surface-{index}", engine_python, engine_cli],
            capture_output=True, text=True, timeout=520,
        )
        if result.returncode:
            raise RuntimeError(result.stderr[-1100:] or "Surface map generation failed.")
        report = json.loads(result.stdout)
        material = obj.data.materials[0]
        nodes, links = material.node_tree.nodes, material.node_tree.links
        target = next(node for node in nodes if node.type == "TEX_IMAGE")
        image = bpy.data.images.load(report["files"]["normal"], check_existing=False)
        image.colorspace_settings.name = "Non-Color"
        # Save a packed generated copy with no local staging path.
        pixels = np.empty(image.size[0] * image.size[1] * 4, dtype=np.float32)
        image.pixels.foreach_get(pixels)
        normal = bpy.data.images.new(f"Photo normal {index}", width=image.size[0], height=image.size[1])
        normal.colorspace_settings.name = "Non-Color"
        normal.pixels.foreach_set(pixels)
        normal.filepath_raw = "//" + Path(report["files"]["normal"]).name
        normal.pack()
        bpy.data.images.remove(image)
        texture = nodes.new("ShaderNodeTexImage")
        texture.image = normal
        links.new(target.inputs["Vector"].links[0].from_socket, texture.inputs["Vector"])
        normal_node = nodes.new("ShaderNodeNormalMap")
        normal_node.uv_map = target.inputs["Vector"].links[0].from_node.uv_map
        normal_node.inputs["Strength"].default_value = 0.45
        links.new(texture.outputs["Color"], normal_node.inputs["Color"])
        links.new(normal_node.outputs["Normal"], nodes.get("Principled BSDF").inputs["Normal"])
        report["files"] = {kind: Path(path).name for kind, path in report["files"].items()}
        generated.append(report)
    return generated


def orthographic_renders(objects, output, views, scene):
    corners = [obj.matrix_world @ Vector(corner) for obj in objects for corner in obj.bound_box]
    low = Vector(tuple(min(corner[i] for corner in corners) for i in range(3)))
    high = Vector(tuple(max(corner[i] for corner in corners) for i in range(3)))
    center = (high + low) / 2
    size = max((high - low).length, 0.01)
    bpy.ops.object.camera_add()
    camera = bpy.context.object
    scene.camera = camera
    camera.data.type = "ORTHO"
    camera.data.clip_end = size * 20 + 100
    # Fit each angle to the projected vertices. A bounding sphere leaves long
    # assets tiny when seen head-on. Keep camera transforms out of the export.
    import numpy as np
    points = []
    for obj in objects:
        vertices = obj.data.vertices
        if len(vertices):
            xyz = np.empty(len(vertices) * 3, dtype=np.float32)
            vertices.foreach_get("co", xyz)
            matrix = np.asarray(obj.matrix_world, dtype=np.float32)
            points.append(xyz.reshape(-1, 3) @ matrix[:3, :3].T + matrix[:3, 3])
    points = np.concatenate(points)
    camera.data.clip_start = size / 1000
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 12
    scene.cycles.use_denoising = True
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.look = "AgX - Medium High Contrast"
    scene.render.resolution_x = scene.render.resolution_y = 512
    scene.render.resolution_percentage = 100
    scene.render.use_stamp_filename = False
    scene.render.image_settings.file_format = "PNG"
    scene.world.use_nodes = True
    scene.world.node_tree.nodes.get("Background").inputs[0].default_value = (0.018, 0.018, 0.023, 1)
    for coords, power in (((-2, -3, 4), 235), ((2, 2, 2), 105), ((1, -1, -3), 32)):
        bpy.ops.object.light_add(type="AREA", location=center + Vector(coords) * size)
        light = bpy.context.object
        light.rotation_euler = (center - light.location).to_track_quat("-Z", "Y").to_euler()
        light.data.energy = power * size**2
        light.data.shape = "DISK"
        light.data.size = size * 2
    for view in views:
        axis = Vector(VIEWS[view]).normalized()
        camera.location = center + axis * size * 2
        if view in ("top", "bottom"):
            camera.rotation_euler = (0 if view == "top" else math.pi, 0, 0)
        else:
            camera.rotation_euler = (-axis).to_track_quat("-Z", "Y").to_euler()
        axes = np.asarray(camera.rotation_euler.to_matrix(), dtype=np.float32)[:, :2]
        projected = (points - np.asarray(center)) @ axes
        lo, hi = projected.min(axis=0), projected.max(axis=0)
        camera.data.ortho_scale = max(0.001, float(max(hi - lo)) * 1.14)
        camera.location += Vector(axes @ ((hi + lo) * 0.5))
        scene.render.filepath = str(output / f"{view}.png")
        bpy.ops.render.render(write_still=True)


def main():
    request = json.loads(Path(sys.argv[-1]).read_text(encoding="utf-8"))
    output = Path(request["destination"])
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    if not scene.world:
        scene.world = bpy.data.worlds.new("World")
    bpy.ops.import_scene.gltf(filepath=request["input"])
    objects = [obj for obj in scene.objects if obj.type == "MESH"]
    if not objects:
        raise ValueError("No mesh imported.")
    if request.get("preview_only"):
        orthographic_renders(objects, output, request["views"], scene)
        return
    options = request["options"]
    before = mesh_stats(objects)
    textures = 0
    photo_report = None
    surface_report = None
    appearance = options.get("appearance", "auto")
    transforms = options.get("transforms", {})
    transform = asset_transform(transforms)
    projecting = appearance == "projected"
    material = make_image_material(request["material"], output) if request.get("material") else None
    for index, obj in enumerate(objects):
        if obj.data.users > 1:
            obj.data = obj.data.copy()
        if transforms and not projecting:
            local = obj.matrix_world.inverted_safe() @ transform @ obj.matrix_world
            obj.data.transform(local)
            obj.data.update()
        repair(obj)
        if options.get("generated"):
            # Marching cubes has no authored sharp edges. Smooth normals also
            # prevent splitting every triangle corner on GLB export.
            obj.data.polygons.foreach_set("use_smooth", [True] * len(obj.data.polygons))
            obj.data.update()
        faces = triangle_count(obj)
        limit = options["target_faces"]
        if limit and before["triangles"] > limit and faces > 4:
            decimate(obj, max(4 / faces, limit / before["triangles"]))
        if appearance == "clay":
            clear_appearance(obj)
        elif material:
            assign_image_material(obj, material)
        elif (appearance not in ("original", "projected") and options["texture_resolution"]
              and obj.data.color_attributes.active_color and not used_images([obj])):
            textures += int(bake_vertex_color(obj, options["texture_resolution"], scene, output, index))
    if projecting:
        sys.path.insert(0, str(Path(__file__).parent))
        from projection import bake_photos

        photo_report = bake_photos(objects, request["photos"], options["texture_resolution"],
                                  scene, output, activate, unwrap, options.get("texture_fallback", "mirror"))
        textures += len(objects)
        if request.get("material_runtime"):
            surface_report = attach_surface_maps(objects, request["material_runtime"], output, options["detail_size"])
        for obj in objects:
            if transforms:
                local = obj.matrix_world.inverted_safe() @ transform @ obj.matrix_world
                obj.data.transform(local)
                obj.data.update()
    if appearance not in ("original", "clay"):
        resize_textures(objects, options["texture_resolution"], output)
    if appearance == "textured" and not used_images(objects):
        raise ValueError("No texture or vertex color available for baking. Provide a material image.")
    bpy.ops.object.select_all(action="DESELECT")
    for obj in objects:
        obj.select_set(True)
    bpy.context.view_layer.objects.active = objects[0]
    exports = {"glb": "asset.glb"}
    bpy.ops.export_scene.gltf(filepath=str(output / exports["glb"]), export_format="GLB", use_selection=True)
    for format_name in request["formats"]:
        if format_name == "glb":
            continue
        exports[format_name] = "asset." + format_name
        path = str(output / exports[format_name])
        if format_name == "blend":
            bpy.ops.file.pack_all()
            for image in used_images(objects):
                if image.packed_file:
                    image.filepath_raw = "//" + Path(image.filepath_raw or image.name).name
                    for packed in image.packed_files:
                        packed.filepath = "//" + Path(packed.filepath).name
            bpy.ops.wm.save_as_mainfile(filepath=path, relative_remap=False)
        elif format_name == "obj":
            bpy.ops.wm.obj_export(filepath=path, export_selected_objects=True, path_mode="COPY")
        elif format_name == "fbx":
            bpy.ops.export_scene.fbx(filepath=path, use_selection=True, embed_textures=True, path_mode="COPY")
        elif format_name == "stl":
            bpy.ops.wm.stl_export(filepath=path, export_selected_objects=True)
        elif format_name == "ply":
            bpy.ops.wm.ply_export(filepath=path, export_selected_objects=True)
    lods = create_lods(objects, options.get("lods", []), output)
    collision = create_collision(objects, output) if options.get("collision") == "convex" else None
    texture_sizes = {image.name: list(image.size) for image in used_images(objects) if all(image.size)}
    after = mesh_stats(objects)
    if request["views"]:
        orthographic_renders(objects, output, request["views"], scene)
    report = {"objects": len(objects), "triangles_in": before["triangles"], "triangles_out": after["triangles"],
              "before": before, "after": after, "requested_triangles": options["target_faces"],
              "baked_base_color_maps": textures, "textures": texture_sizes,
              "appearance": appearance, "transforms": transforms,
              "formats": exports, "views": request["views"], "lods": lods, "collision": collision,
              "checks": quality_checks(after, texture_sizes, options["target_faces"], options["texture_resolution"])}
    if photo_report:
        report["photo_projection"] = photo_report
    if surface_report:
        report["surface_maps"] = surface_report
    (output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

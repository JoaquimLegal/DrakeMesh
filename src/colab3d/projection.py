"""Bake registered orthographic photographs into an editable UV atlas."""
import math

import bpy
import numpy as np
from mathutils import Quaternion, Vector
from mathutils.bvhtree import BVHTree

AXES = {
    "front": (0, -1, 0),
    "back": (0, 1, 0),
    "left": (-1, 0, 0),
    "right": (1, 0, 0),
    "top": (0, 0, 1),
    "bottom": (0, 0, -1),
}


def world_geometry(objects):
    vertices, faces, spans = [], [], []
    for obj in objects:
        start = len(vertices)
        vertices.extend(obj.matrix_world @ v.co for v in obj.data.vertices)
        faces.extend(tuple(start + i for i in face.vertices) for face in obj.data.polygons)
        spans.append(slice(start, len(vertices)))
    points = np.array(vertices)
    return points, spans, BVHTree.FromPolygons(vertices, faces), float(max(np.ptp(points, axis=0))) * 2


def fit_view(points, tree, distance, base_direction, foreground):
    """Select a nearby orthographic view by silhouette overlap on a small ray grid."""
    base_rotation = base_direction.to_track_quat("Z", "Y")
    if foreground.all():
        return base_rotation.to_matrix(), {"method": "axis", "reason": "opaque_input"}

    grid = 38
    samples = (np.arange(grid) + 0.5) / grid
    target = foreground[np.ix_((samples * foreground.shape[0]).astype(int),
                              (samples * foreground.shape[1]).astype(int))].ravel()
    if np.count_nonzero(target) < grid:
        return base_rotation.to_matrix(), {"method": "axis", "reason": "small_silhouette"}

    def candidate(yaw, pitch):
        rotation = (Quaternion(base_rotation @ Vector((0, 1, 0)), math.radians(yaw))
                    @ base_rotation @ Quaternion((1, 0, 0), math.radians(pitch)))
        basis = rotation.to_matrix()
        coordinates = points @ np.array(basis)
        low, high = coordinates.min(axis=0), coordinates.max(axis=0)
        if min(high[:2] - low[:2]) < 1e-8:
            return 0., basis
        directions = (basis.col[0], basis.col[1], basis.col[2])
        direction = -directions[2]
        offset = directions[2] * (high[2] + distance)
        xs = [directions[0] * x for x in low[0] + samples * (high[0] - low[0])]
        ys = [directions[1] * y for y in low[1] + samples * (high[1] - low[1])]
        hits = np.fromiter((tree.ray_cast(offset + x + y, direction, 2 * distance)[0] is not None
                            for y in ys for x in xs), dtype=bool, count=grid**2)
        return np.count_nonzero(hits & target) / max(1, np.count_nonzero(hits | target)), basis

    axis_score, basis = candidate(0, 0)
    best = (axis_score, 0, 0, basis)
    for yaw in (-18, -9, 0, 9, 18):
        for pitch in (-12, 0, 12):
            if not (yaw or pitch):
                continue
            score, rotation = candidate(yaw, pitch)
            if score > best[0]:
                best = (score, yaw, pitch, rotation)
    _, yaw_center, pitch_center, _ = best
    for dy in (-4, 0, 4):
        for dp in (-4, 0, 4):
            if not (dy or dp):
                continue
            yaw, pitch = yaw_center + dy, pitch_center + dp
            score, rotation = candidate(yaw, pitch)
            if score > best[0]:
                best = (score, yaw, pitch, rotation)
    chosen = best if best[0] - axis_score >= 0.018 else (axis_score, 0, 0, basis)
    score, yaw, pitch, rotation = chosen
    return rotation, {"method": "silhouette", "yaw_degrees": yaw, "pitch_degrees": pitch,
                      "axis_iou": round(axis_score, 3), "fitted_iou": round(score, 3)}


def register_photo(points, tree, distance, path, view):
    photo = bpy.data.images.load(str(path), check_existing=False)
    photo.alpha_mode = "STRAIGHT"
    width, height = photo.size
    pixels = np.empty(width * height * 4, dtype=np.float32)
    photo.pixels.foreach_get(pixels)
    pixels = pixels.reshape(height, width, 4)
    mask = pixels[:, :, 3] >= 0.5
    rows, cols = np.nonzero(mask)
    if not len(rows):
        raise ValueError("The photo has no opaque foreground to project.")
    lower = np.array([cols.min(), rows.min()])
    upper = np.array([cols.max(), rows.max()]) + 1
    stride = max(1, len(rows) // 32000)
    rgb = np.median(pixels[rows[::stride], cols[::stride], :3], axis=0)
    # Blender byte image pixels are in sRGB. Shader inputs use linear RGB.
    linear = np.where(rgb <= .04045, rgb / 12.92, ((rgb + .055) / 1.055) ** 2.4)
    cropped = mask[lower[1]:upper[1], lower[0]:upper[0]]
    orientation, fit = fit_view(points, tree, distance, Vector(AXES[view]), cropped)
    direction = orientation.col[2]
    coordinates = points @ np.array(orientation)[:, :2]
    lo, hi = coordinates.min(axis=0), coordinates.max(axis=0)
    if np.any(hi - lo < 1e-8):
        raise ValueError(f"The mesh is edge-on to the {view} photo. Choose another projection view.")
    uv = (lower + (coordinates - lo) / (hi - lo) * (upper - lower)) / (width, height)
    cols = np.clip((uv[:, 0] * width).astype(int), 0, width - 1)
    rows = np.clip((uv[:, 1] * height).astype(int), 0, height - 1)
    return photo, uv, direction, linear, pixels[rows, cols, 3].copy(), bool(mask.all()), fit


def visibility(tree, point, direction, distance):
    tolerance = max(1e-7, distance * 0.000075)
    hit, _, _, length = tree.ray_cast(point + direction * distance, -direction, distance + tolerance)
    return hit is not None and abs(length - distance) < tolerance


def layer(nodes, links, obj, tree, point_data, span, registration, mirror):
    photo, uv, direction, _, alpha, _, _ = registration
    data = obj.data
    loops = [loop.vertex_index for loop in data.loops]
    projection = data.uv_layers.new(name="Photo Projection")
    if projection is None:
        raise ValueError("No temporary UV slot for this photo. Remove unused source UV maps.")
    projection.uv.foreach_set("vector", uv[span][loops].astype("f").ravel())
    visibility_map = data.attributes.new("Photo Visibility", "FLOAT", "POINT")
    distance, points, normals = point_data
    weights, direct_weights = [], []
    for point, normal, opacity in zip(points, normals, alpha[span]):
        facing = normal.dot(direction)
        direct = min(1., max(0., facing) * 4)
        mirrored = min(0.92, max(0., -facing) * 3.6) if mirror else 0.
        if direct and not visibility(tree, point, direction, distance):
            direct = 0.
        if mirrored and not visibility(tree, point, -direction, distance):
            mirrored = 0.
        weights.append(max(direct, mirrored))
        direct_weights.append(direct * float(opacity))
    visibility_map.data.foreach_set("value", weights)
    map_node = nodes.new("ShaderNodeUVMap")
    map_node.uv_map = projection.name
    texture = nodes.new("ShaderNodeTexImage")
    texture.image = photo
    texture.extension = "CLIP"
    links.new(map_node.outputs["UV"], texture.inputs["Vector"])
    attribute = nodes.new("ShaderNodeAttribute")
    attribute.attribute_name = visibility_map.name
    weight = nodes.new("ShaderNodeMath")
    weight.operation = "MULTIPLY"
    links.new(attribute.outputs["Fac"], weight.inputs[0])
    links.new(texture.outputs["Alpha"], weight.inputs[1])
    return projection.name, visibility_map.name, texture.outputs["Color"], weight.outputs[0], direct_weights


def math_node(nodes, links, operation, *inputs, vector=False):
    node = nodes.new("ShaderNodeVectorMath" if vector else "ShaderNodeMath")
    node.operation = operation
    for index, value in inputs:
        if isinstance(value, (tuple, float)):
            node.inputs[index].default_value = value
        else:
            links.new(value, node.inputs[index])
    return node.outputs[0]


def existing_atlas(obj):
    materials = [material for material in obj.data.materials if material]
    if len(materials) != 1 or not materials[0].node_tree or not obj.data.uv_layers.active:
        raise ValueError("Existing texture fallback requires one UV-mapped material per mesh.")
    shader = next((node for node in materials[0].node_tree.nodes if node.type == "BSDF_PRINCIPLED"), None)
    links = shader.inputs["Base Color"].links if shader else []
    node = links[0].from_node if links else None
    if not node or node.type != "TEX_IMAGE" or not node.image:
        raise ValueError("Existing texture fallback needs an image connected directly to Base Color.")
    inputs = node.inputs["Vector"].links
    uv_node = inputs[0].from_node if inputs else None
    if uv_node and uv_node.type not in ("UVMAP", "TEX_COORD"):
        raise ValueError("Existing texture fallback requires untransformed UV coordinates.")
    if uv_node and uv_node.type == "TEX_COORD" and inputs[0].from_socket.name != "UV":
        raise ValueError("Existing texture fallback needs UV coordinates.")
    uv_name = (uv_node.uv_map if uv_node and uv_node.type == "UVMAP" else "") or next(
        (uv.name for uv in obj.data.uv_layers if uv.active_render), obj.data.uv_layers.active.name)
    return node.image, uv_name


def connect_projection(obj, output, index, resolution, layers, tree, span, distance, donor):
    data = obj.data
    atlas = data.uv_layers.active
    atlas_name = atlas.name
    material = bpy.data.materials.new("Projected photo")
    material.use_nodes = True
    data.materials.clear()
    data.materials.append(material)
    for face in data.polygons:
        face.material_index = 0
    nodes, links = material.node_tree.nodes, material.node_tree.links
    normal_transform = obj.matrix_world.to_3x3().inverted_safe().transposed()
    points = [obj.matrix_world @ vertex.co for vertex in data.vertices]
    normals = [(normal_transform @ vertex.normal).normalized() for vertex in data.vertices]
    point_data = distance, points, normals
    baked_layers = [layer(nodes, links, obj, tree, point_data, span, photo, len(layers) == 1 and donor is None) for photo in layers]
    uv_names, masks, colors, weights, direct = zip(*baked_layers)
    data.uv_layers[atlas_name].active_render = True
    data.uv_layers.active = data.uv_layers[atlas_name]

    weighted_color = math_node(nodes, links, "SCALE", (0, colors[0]), (3, weights[0]), vector=True)
    weight = weights[0]
    for color, factor in zip(colors[1:], weights[1:]):
        contributing = math_node(nodes, links, "SCALE", (0, color), (3, factor), vector=True)
        weighted_color = math_node(nodes, links, "ADD", (0, weighted_color), (1, contributing), vector=True)
        weight = math_node(nodes, links, "ADD", (0, weight), (1, factor))
    # Normalize where photographs overlap and fade to sampled foreground colors
    # wherever the total contribution is weak.
    divisor = math_node(nodes, links, "MAXIMUM", (0, weight), (1, 1.))
    reciprocal = math_node(nodes, links, "DIVIDE", (0, 1.), (1, divisor))
    result = math_node(nodes, links, "SCALE", (0, weighted_color), (3, reciprocal), vector=True)
    missing = math_node(nodes, links, "SUBTRACT", (0, 1.), (1, math_node(nodes, links, "MINIMUM", (0, 1.), (1, weight))))
    if donor:
        source_image, source_uv = donor
        uv_node = nodes.new("ShaderNodeUVMap")
        uv_node.uv_map = source_uv
        source = nodes.new("ShaderNodeTexImage")
        source.image = source_image
        links.new(uv_node.outputs["UV"], source.inputs["Vector"])
        fallback = source.outputs["Color"]
    else:
        fallback = tuple(np.median([photo[3] for photo in layers], axis=0))
    fill = math_node(nodes, links, "SCALE", (0, fallback), (3, missing), vector=True)
    emission = nodes.new("ShaderNodeEmission")
    links.new(math_node(nodes, links, "ADD", (0, result), (1, fill), vector=True), emission.inputs[0])
    links.new(emission.outputs[0], nodes.get("Material Output").inputs["Surface"])

    image = bpy.data.images.new(f"Photo base color {index + 1}", width=resolution, height=resolution, alpha=False)
    texture = nodes.new("ShaderNodeTexImage")
    texture.image = image
    nodes.active = texture
    bpy.ops.object.bake(type="EMIT", uv_layer=atlas_name, margin=max(4, resolution // 100))
    image.file_format = "PNG"
    filename = f"projected-base-color-{index + 1}.png"
    # Saving a copy keeps the temporary absolute path out of the Blender ID.
    image.save(filepath=str(output / filename), save_copy=True)
    image.filepath_raw = "//" + filename
    image.pack()
    shader = nodes.get("Principled BSDF")
    for node in list(nodes):
        if node not in (texture, shader, nodes.get("Material Output")):
            nodes.remove(node)
    atlas_node = nodes.new("ShaderNodeUVMap")
    atlas_node.uv_map = atlas_name
    links.new(atlas_node.outputs["UV"], texture.inputs["Vector"])
    links.new(texture.outputs["Color"], shader.inputs["Base Color"])
    links.new(shader.outputs[0], nodes.get("Material Output").inputs["Surface"])
    shader.inputs["Roughness"].default_value = 0.59
    for name in uv_names:
        data.uv_layers.remove(data.uv_layers[name])
    for name in masks:
        data.attributes.remove(data.attributes[name])
    for color in list(data.color_attributes):
        data.color_attributes.remove(color)
    # Sampled, area-weighted estimate on mesh vertices. This is not a screen
    # pixel or texture fidelity score.
    coverage = np.minimum(1, np.sum(direct, axis=0))
    total_area, photo_area = 0., 0.
    for face in data.polygons:
        total_area += face.area
        photo_area += face.area * sum(coverage[i] for i in face.vertices) / len(face.vertices)
    return total_area, photo_area


def bake_photos(objects, sources, resolution, scene, output, activate, unwrap, fallback="mirror"):
    points, spans, tree, distance = world_geometry(objects)
    layers = [register_photo(points, tree, distance, path, view) for view, path in sources.items()]
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 8
    areas = []
    for index, (obj, span) in enumerate(zip(objects, spans)):
        activate(obj)
        donor = existing_atlas(obj) if fallback == "existing" else None
        # An imported UV map may tile or overlap. Allocate a new atlas for the bake.
        uv = obj.data.uv_layers.new(name="Photo Atlas", do_init=False)
        if uv is None:
            raise ValueError("No UV slot available for the photo atlas.")
        obj.data.uv_layers.active = uv
        unwrap(obj, force=True)
        areas.append(connect_projection(obj, output, index, resolution, layers, tree, span, distance, donor))
    for photo, *_ in layers:
        bpy.data.images.remove(photo)
    return {
        "views": list(sources),
        "baked_size": resolution,
        "estimated_direct_surface_percent": round(100 * sum(b for _, b in areas) / max(sum(a for a, _ in areas), 1e-10), 1),
        "hidden_surfaces": ("existing UV base color" if fallback == "existing"
                            else "mirrored photo and foreground color" if len(layers) == 1
                            else "foreground color"),
        "opaque_inputs": [view for view, photo in zip(sources, layers) if photo[-2]],
        "camera_alignment": {view: photo[-1] for view, photo in zip(sources, layers)},
    }

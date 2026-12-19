"""Bake registered orthographic photographs into an editable UV atlas."""
import bpy
import numpy as np
from mathutils import Vector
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


def register_photo(points, path, view):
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
    direction = Vector(AXES[view])
    orientation = direction.to_track_quat("Z", "Y").to_matrix()
    coordinates = points @ np.array(orientation)[:, :2]
    lo, hi = coordinates.min(axis=0), coordinates.max(axis=0)
    if np.any(hi - lo < 1e-8):
        raise ValueError(f"The mesh is edge-on to the {view} photo. Choose another projection view.")
    uv = (lower + (coordinates - lo) / (hi - lo) * (upper - lower)) / (width, height)
    cols = np.clip((uv[:, 0] * width).astype(int), 0, width - 1)
    rows = np.clip((uv[:, 1] * height).astype(int), 0, height - 1)
    return photo, uv, direction, linear, pixels[rows, cols, 3].copy(), bool(mask.all())


def visibility(tree, point, direction, distance):
    tolerance = max(1e-7, distance * 0.000075)
    hit, _, _, length = tree.ray_cast(point + direction * distance, -direction, distance + tolerance)
    return hit is not None and abs(length - distance) < tolerance


def layer(nodes, links, obj, tree, point_data, span, registration, mirror):
    photo, uv, direction, _, alpha, _ = registration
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


def connect_projection(obj, scene, output, index, resolution, layers, tree, span, distance):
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
    baked_layers = [layer(nodes, links, obj, tree, point_data, span, photo, len(layers) == 1) for photo in layers]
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


def bake_photos(objects, sources, resolution, scene, output, activate, unwrap):
    points, spans, tree, distance = world_geometry(objects)
    layers = [register_photo(points, path, view) for view, path in sources.items()]
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 8
    areas = []
    for index, (obj, span) in enumerate(zip(objects, spans)):
        activate(obj)
        # An imported UV map may tile or overlap. Allocate a new atlas for the bake.
        uv = obj.data.uv_layers.new(name="Photo Atlas", do_init=False)
        if uv is None:
            raise ValueError("No UV slot available for the photo atlas.")
        obj.data.uv_layers.active = uv
        unwrap(obj, force=True)
        areas.append(connect_projection(obj, scene, output, index, resolution, layers, tree, span, distance))
    for photo, *_ in layers:
        bpy.data.images.remove(photo)
    return {
        "views": list(sources),
        "baked_size": resolution,
        "estimated_direct_surface_percent": round(100 * sum(b for _, b in areas) / max(sum(a for a, _ in areas), 1e-10), 1),
        "hidden_surfaces": "mirrored photo and foreground color" if len(layers) == 1 else "foreground color",
        "opaque_inputs": [view for view, photo in zip(sources, layers) if photo[-1]],
    }

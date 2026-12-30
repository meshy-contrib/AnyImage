"""Upload a Cutout selection and place a generated textured mesh."""

import bpy
import numpy as np

from ...common.color_image import create_crop_color_image, linear_color_rgba, save_color_png
from ...common.color_space import linear_rgb_to_srgb
from ...common.conversion import build_image_plane_matrix
from ...common.depth_geometry import load_geometry_image
from ...common.image import ImageFormat, byte_pixels, image_rgba
from ...common.image_input import limited_image_size, resize_ai_input
from ...common.material import create_image_material, create_image_shader, create_image_texture
from ...common.selection import ImageEditWarning, visible_pixel_bounds
from .operators import read_image_selection


def save_generation_selection(source, path, target, destination):
    """Preserve partial opacity and clear fully transparent pixels before upload."""
    rgba, selection = read_image_selection(source, path, alpha_threshold=0, scene_frame=target.scene_frame)
    left, top, right, bottom = visible_pixel_bounds(selection.values > 0)
    x, y = selection.bounds[:2]
    bounds = (x + left, y + top, x + right, y + bottom)
    crop = rgba[y + top:y + bottom, x + left:x + right]
    if source.data.is_float:
        crop = linear_color_rgba(source.data, crop)
        crop[..., :3] = linear_rgb_to_srgb(crop[..., :3])
    else:
        crop = crop.copy()
    crop[..., 3] = selection.values[top:bottom, left:right]
    size = limited_image_size(crop.shape[1::-1], 2048)
    if size != crop.shape[1::-1]:
        crop[crop[..., 3] == 0] = 0
        crop = resize_ai_input(crop, size)
    pixels = byte_pixels(crop)
    if not pixels[..., 3].any():
        raise ImageEditWarning("The Cutout selection contains no visible image pixels")
    pixels[pixels[..., 3] == 0] = 0
    save_color_png(pixels, destination)
    return target.crop_bounds(bounds, rgba.shape[1::-1])


def create_generated_material(imported, name, compensation, folder, provider):
    """Use the glTF importer's texture roles, independent of vendor filenames."""
    if imported is None or imported.node_tree is None:
        raise ValueError(f"The {provider} model has no material")
    textures = {
        node.label.upper(): node.image for node in imported.node_tree.nodes
        if node.type == "TEX_IMAGE" and node.image
    }
    color = textures.get("BASE COLOR")
    if color is None:
        raise ValueError(f"The {provider} model has no color texture")
    space, factor = compensation
    if space == "sRGB" or not factor:
        color.name = f"{name}_color.{color.file_format.lower()}"
        color.colorspace_settings.name = "sRGB"
        color.alpha_mode = "STRAIGHT"
    else:
        color = create_crop_color_image(name, ImageFormat.capture(color), image_rgba(color), compensation)
    normal = textures.get("NORMAL MAP")
    if normal:
        normal.name = f"{name}_normal.{normal.file_format.lower()}"
        normal.colorspace_settings.is_data = True
    packed = textures.get("METALLIC ROUGHNESS")
    if packed is None:
        return create_image_material(color, normal_image=normal, material_name=name)

    import OpenImageIO as oiio

    material = bpy.data.materials.new(name)
    shader = create_image_shader(material)
    tree = material.node_tree
    color_node = create_image_texture(tree.nodes, color, 300)
    tree.links.new(color_node.outputs["Color"], shader.inputs["Base Color"])
    tree.links.new(color_node.outputs["Alpha"], shader.inputs["Alpha"])
    pixels = image_rgba(packed)
    for channel, role, y in ((2, "Metallic", 0), (1, "Roughness", -300)):
        path = folder / f"{role.lower()}.png"
        buffer = oiio.ImageBuf(byte_pixels(pixels[..., channel:channel + 1]))
        if not buffer.write(str(path)):
            raise OSError(buffer.geterror())
        image = load_geometry_image(path, f"{name}_{path.name}")
        texture = create_image_texture(tree.nodes, image, y)
        tree.links.new(texture.outputs["Color"], shader.inputs[role])
    if normal:
        texture = create_image_texture(tree.nodes, normal, -600)
        normal_map = tree.nodes.new("ShaderNodeNormalMap")
        normal_map.location = (-300, -600)
        tree.links.new(texture.outputs["Color"], normal_map.inputs["Color"])
        tree.links.new(normal_map.outputs["Normal"], shader.inputs["Normal"])
    tree.nodes.active = color_node
    return material


def import_generated_model(target, model, bounds, name, image_name, *, provider, front_rotation, delight):
    """Isolate the glTF importer from the user's current scene and selection."""
    from mathutils import Matrix, Vector

    collection = target.require_collection()
    # Only clean up unused data created by this import, in dependency order.
    existing = [(items, set(items)) for items in (bpy.data.meshes, bpy.data.materials, bpy.data.images)]
    scene = bpy.data.scenes.new(f"{provider} Import")
    try:
        with bpy.context.temp_override(
            scene=scene, view_layer=scene.view_layers[0], collection=scene.collection, mode="OBJECT",
        ):
            bpy.ops.import_scene.gltf(
                filepath=str(model), import_pack_images=True, import_select_created_objects=False,
                import_scene_as_collection=False, import_scene_extras=False,
            )
            scene.view_layers[0].update()
        meshes = [obj for obj in scene.objects if obj.type == "MESH"]
        if len(meshes) != 1:
            raise ValueError(f"Expected a single {provider} mesh")
        obj = meshes[0]
        if len(obj.material_slots) != 1:
            raise ValueError(f"Expected a single {provider} material")
        # Cutout faces -Y with Z up.
        obj.data.transform(Matrix.Rotation(front_rotation, 4, "Z") @ obj.matrix_world)
        obj.parent = None
        points = np.empty((len(obj.data.vertices), 3), dtype=np.float32)
        obj.data.vertices.foreach_get("co", points.ravel())
        low, high = points.min(axis=0), points.max(axis=0)
        width, _, height = high - low
        if width <= 0 or height <= 0:
            raise ValueError(f"Invalid {provider} mesh dimensions")
        x_min, x_max, y_min, y_max = bounds
        scale = min((x_max - x_min) / width, (y_max - y_min) / height)
        obj.data.transform(Matrix.Scale(scale, 4) @ Matrix.Translation(-Vector((low + high) / 2)))
        obj.matrix_world = build_image_plane_matrix(target.matrix_world, bounds)
        obj.name = obj.data.name = name
        if "name" in obj.data:
            del obj.data["name"]
        compensation = ("sRGB", 0.0) if delight else target.compensation
        obj.active_material = create_generated_material(
            obj.active_material, image_name, compensation, model.parent, provider,
        )
        collection.objects.link(obj)
    finally:
        for item in list(scene.objects):
            if item.users_collection == (scene.collection,):
                bpy.data.objects.remove(item, do_unlink=True)
        bpy.data.scenes.remove(scene)
        for items, original in existing:
            for item in set(items) - original:
                if item.users == 0:
                    items.remove(item)
    layers = target.scene.view_layers[:]
    layer = target.view_layer if target.view_layer in layers else layers[0]
    layer.update()
    return obj

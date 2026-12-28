"""Run by rdr_model_pictures in a second, hidden Blender: import each model of a job and save a
small picture of it. Nothing here touches the Blender the user is working in.

    blender -b --factory-startup --python rdr_picture_worker.py -- <job.json>

It has its own user settings folder (BLENDER_USER_RESOURCES), so the add-on in it starts with
default settings; what it needs to reach the game comes with the job.
"""
import importlib
import json
import math
import os
import sys
import traceback

import addon_utils
import bpy
from mathutils import Vector

SIZE = 256


def clear():
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj)
    for collection in list(bpy.data.collections):
        bpy.data.collections.remove(collection)
    bpy.data.orphans_purge(do_recursive=True)


def stage():
    scene = bpy.context.scene
    camera = bpy.data.objects.new("camera", bpy.data.cameras.new("camera"))
    camera.data.lens = 70
    camera.data.clip_end = 5000
    scene.collection.objects.link(camera)
    scene.camera = camera
    for name, energy, turn in (("sun", 3.0, (0.8, 0.1, 0.7)), ("fill", 1.0, (1.1, -0.2, -1.4))):
        light = bpy.data.objects.new(name, bpy.data.lights.new(name, "SUN"))
        light.data.energy = energy
        light.rotation_euler = turn
        scene.collection.objects.link(light)
    world = scene.world or bpy.data.worlds.new("world")
    scene.world = world
    world.use_nodes = True
    background = world.node_tree.nodes["Background"]
    background.inputs[0].default_value = (0.6, 0.62, 0.66, 1.0)
    scene.render.engine = "BLENDER_EEVEE" if bpy.app.version >= (5, 0, 0) else "BLENDER_EEVEE_NEXT"
    scene.render.film_transparent = True
    scene.render.resolution_x = scene.render.resolution_y = SIZE
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.view_settings.view_transform = "Standard"
    return camera


def shown() -> list:
    """The meshes that make up the model's look: no collision shapes, nothing hidden."""
    return [o for o in bpy.context.view_layer.objects
            if o.type == "MESH" and len(o.data.polygons) and not o.sollum_type.startswith("sollumz_bound")
            and o.visible_get()]


def frame(camera, meshes):
    bpy.context.view_layer.update()
    depsgraph = bpy.context.evaluated_depsgraph_get()
    low, high = Vector((1e9,) * 3), Vector((-1e9,) * 3)
    for obj in meshes:
        evaluated = obj.evaluated_get(depsgraph)
        for corner in evaluated.bound_box:
            point = evaluated.matrix_world @ Vector(corner)
            low = Vector(map(min, low, point))
            high = Vector(map(max, high, point))
    middle = (low + high) / 2
    towards = Vector((0.8, -1.3, 0.6)).normalized()
    rotation = (-towards).to_track_quat("-Z", "Y")
    camera.rotation_euler = rotation.to_euler()
    # far enough for every corner of the box to be inside the picture
    half = camera.data.angle / 2
    tangent = math.tan(half) * 0.95
    inverse = rotation.inverted()
    distance = 0.1
    for x in (low.x, high.x):
        for y in (low.y, high.y):
            for z in (low.z, high.z):
                local = inverse @ (Vector((x, y, z)) - middle)
                distance = max(distance, local.z + max(abs(local.x), abs(local.y)) / tangent)
    camera.location = middle + towards * distance
    camera.data.clip_start = max(0.01, distance / 1000)


def set_preview(block, picture: str):
    """The pixels are written straight in: Blender 4.4 does not keep a custom preview that a
    hidden Blender loads from a file."""
    image = bpy.data.images.load(picture)
    preview = block.preview_ensure()
    preview.image_size = tuple(image.size)
    preview.image_pixels_float.foreach_set(list(image.pixels))
    image.scale(32, 32)
    preview.icon_size = (32, 32)
    preview.icon_pixels_float.foreach_set(list(image.pixels))
    bpy.data.images.remove(image)


def save_asset(entry: dict, objects: list, picture: str, path: str, package: str):
    """One .blend holding the model as an asset: a collection, its picture, textures packed."""
    library = importlib.import_module(package + ".ydd.rdr_asset_library")
    pack = importlib.import_module(package + ".ydr.rdr_pack")
    collection = bpy.data.collections.new(entry["name"])
    bpy.context.scene.collection.children.link(collection)
    for obj in objects:
        for old in list(obj.users_collection):
            old.objects.unlink(obj)
        collection.objects.link(obj)
    pack.pack([image for image in bpy.data.images if image.users])
    collection[library.MARK] = True
    collection.asset_mark()
    collection.asset_data.catalog_id = library.CATALOGS[entry["kind"]][0]
    collection.asset_data.description = f"RDR2 {entry['kind']} from {entry['mod'] or 'the game'}"
    for tag in ("RDR2", entry["kind"]):
        collection.asset_data.tags.new(tag, skip_if_exists=True)
    if os.path.isfile(picture):
        set_preview(collection, picture)
    for obj in list(bpy.data.objects):
        if obj not in objects:      # the camera and lights the picture was taken with
            bpy.data.objects.remove(obj)
    # a whole file, not libraries.write: Blender 4.4 loses the picture that way
    os.makedirs(os.path.dirname(path), exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=path + ".part.blend", compress=True, copy=True, relative_remap=False)
    os.replace(path + ".part.blend", path)


def main(job_path: str):
    with open(job_path, encoding="utf-8") as f:
        job = json.load(f)
    package = job["package"]
    addon_utils.enable(package, default_set=True)
    game = importlib.import_module(package + ".ydd.rdr_import_game")
    preferences = importlib.import_module(package + ".sollumz_preferences")
    settings = preferences.get_import_settings()
    for name, value in job["settings"].items():
        setattr(settings, name, value)

    for entry in job["models"]:
        picture = entry.pop("picture")
        asset = entry.pop("asset", "")
        try:
            clear()
            model = game.Model(**entry)
            try:
                game.import_model(bpy.context, model)
            except (ValueError, RuntimeError):
                traceback.print_exc()
            meshes = shown()
            if not meshes:
                raise ValueError("nothing to see")
            objects = list(bpy.data.objects)      # the model, before the camera and lights
            if not (asset and os.path.isfile(picture)):
                camera = stage()
                frame(camera, meshes)
                bpy.context.scene.render.filepath = picture + ".part.png"
                bpy.ops.render.render(write_still=True)
                os.replace(picture + ".part.png", picture)
            if asset:
                save_asset(entry, objects, picture, asset, package)
        except Exception:
            traceback.print_exc()
            if not os.path.isfile(picture):
                with open(picture + ".failed", "w", encoding="utf-8") as f:
                    f.write(traceback.format_exc())
        print("PICTURE", entry["name"], flush=True)


# only when run as the script: the add-on also imports every module it holds
if __name__ == "__main__":
    main(sys.argv[sys.argv.index("--") + 1])

"""Models in Blender's Asset Browser. Each one is its own .blend (made by the hidden Blender of
rdr_picture_worker, textures packed inside) in a library the add-on registers as "RDR2 (Sollumz)".
Dropping one into the scene gives the real objects, ready to edit and export."""

import os

import bpy

from .. import logger
from ..ydr import rdr_textures
from . import rdr_model_pictures

LIBRARY_NAME = "RDR2 (Sollumz)"
MARK = "sz_rdr_asset"      # on the collection of each asset
CATALOG_FILE = "blender_assets.cats.txt"
CATALOGS = {"ydd": ("7d1f0c52-6f55-4f0e-9a53-52d2c1b7a001", "RDR2/Clothing"),
            "ydr": ("7d1f0c52-6f55-4f0e-9a53-52d2c1b7a002", "RDR2/Props"),
            "yft": ("7d1f0c52-6f55-4f0e-9a53-52d2c1b7a003", "RDR2/Vehicles")}


def folder() -> str:
    # beside the texture cache, not inside it: clearing the textures keeps the assets
    return os.path.join(os.path.dirname(rdr_textures.default_cache_dir()), "AssetLibrary")


def asset_path(model) -> str:
    stem = os.path.splitext(os.path.basename(rdr_model_pictures.picture_path(model)))[0]
    return os.path.join(folder(), stem + ".blend")


def has_asset(model) -> bool:
    path = asset_path(model)
    try:
        return os.path.isfile(path) and not (model.mod and os.path.getmtime(model.path) > os.path.getmtime(path))
    except OSError:
        return True


def _same_folder(a: str, b: str) -> bool:
    return os.path.normcase(os.path.abspath(bpy.path.abspath(a))) == os.path.normcase(os.path.abspath(b))


def register_library():
    """Make sure Blender's Asset Browser knows the library."""
    target = folder()
    os.makedirs(target, exist_ok=True)
    catalogs = os.path.join(target, CATALOG_FILE)
    if not os.path.isfile(catalogs):
        with open(catalogs, "w", encoding="utf-8") as f:
            f.write("VERSION 1\n\n" + "".join(f"{uid}:{path}:{path.replace('/', '-')}\n"
                                              for uid, path in CATALOGS.values()))
    libraries = bpy.context.preferences.filepaths.asset_libraries
    if not any(_same_folder(lib.path, target) for lib in libraries):
        library = libraries.new(name=LIBRARY_NAME, directory=target)
        library.import_method = "APPEND"
        bpy.context.preferences.is_dirty = True


def add(models: list) -> int:
    """Start adding the models that are not in the library yet. Returns how many."""
    register_library()
    return rdr_model_pictures.make_assets([m for m in models if not has_asset(m)])


def refresh_browsers():
    for window in getattr(bpy.context.window_manager, "windows", []):
        for area in window.screen.areas:
            if area.ui_type != "ASSETS":
                continue
            region = next((r for r in area.regions if r.type == "WINDOW"), None)
            try:
                with bpy.context.temp_override(window=window, area=area, region=region):
                    bpy.ops.asset.library_refresh()
            except RuntimeError as e:
                logger.warning(f"Refresh the Asset Browser to see the new models: {e}")


# ---- dropping into the scene -------------------------------------------------------------

def _copy(objects: list) -> list:
    """Copies with their own data, linked among themselves the way the originals are."""
    made = {o: o.copy() for o in objects}
    for original, copy in made.items():
        if original.data is not None:
            copy.data = original.data.copy()
    for copy in made.values():
        if copy.parent in made:
            inverse = copy.matrix_parent_inverse.copy()
            copy.parent = made[copy.parent]
            copy.matrix_parent_inverse = inverse
        for holder in list(copy.modifiers) + list(copy.constraints):
            for name in ("object", "target"):
                if getattr(holder, name, None) in made:
                    setattr(holder, name, made[getattr(holder, name)])
    return list(made.values())


def make_real(scene, instance) -> list:
    """Turn a dropped asset (an instance of its collection) into the objects themselves."""
    collection = instance.instance_collection
    matrix = instance.matrix_world.copy()
    target = instance.users_collection[0]
    objects = list(collection.all_objects)
    if any(o.name in scene.objects for o in objects):
        # the same asset is in the scene already: this one gets objects of its own
        objects = _copy(objects)
        collection = bpy.data.collections.new(collection.name)
        for obj in objects:
            collection.objects.link(obj)
    bpy.data.objects.remove(instance)
    if collection.name not in target.children:
        target.children.link(collection)
    members = set(objects)
    roots = [o for o in objects if o.parent not in members]
    for obj in roots:
        obj.matrix_basis = matrix @ obj.matrix_basis

    view_layer = bpy.context.view_layer
    view_layer.update()      # until then the view layer still lists what was removed
    for obj in view_layer.objects:
        obj.select_set(False)
    for obj in roots:
        if obj.name in view_layer.objects:
            obj.select_set(True)
            view_layer.objects.active = obj
    return objects


def _dropped() -> list:
    return [o for o in bpy.context.scene.objects
            if o.instance_type == "COLLECTION" and o.instance_collection is not None
            and o.instance_collection.get(MARK) and o.instance_collection.library is None]


def _make_dropped_real():
    for instance in _dropped():
        make_real(bpy.context.scene, instance)
    return None


@bpy.app.handlers.persistent
def _on_change(scene, depsgraph):
    for update in depsgraph.updates:
        obj = update.id
        if (isinstance(obj, bpy.types.Object) and obj.instance_type == "COLLECTION"
                and obj.instance_collection is not None and obj.instance_collection.get(MARK)):
            if not bpy.app.timers.is_registered(_make_dropped_real):
                bpy.app.timers.register(_make_dropped_real, first_interval=0.0)
            return


def register():
    bpy.app.handlers.depsgraph_update_post.append(_on_change)


def unregister():
    if _on_change in bpy.app.handlers.depsgraph_update_post:
        bpy.app.handlers.depsgraph_update_post.remove(_on_change)
    if bpy.app.timers.is_registered(_make_dropped_real):
        bpy.app.timers.unregister(_make_dropped_real)

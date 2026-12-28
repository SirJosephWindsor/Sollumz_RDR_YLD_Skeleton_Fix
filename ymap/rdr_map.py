"""RDR2 map editor: a game .ymap in Blender with its real models, moved, added to and saved again.

A game map holds far more than the add-on can show (grass, lights, probes, LOD links), so nothing is
rebuilt from the scene. The map keeps its own XML, and saving changes only the entities that were
touched: moved ones get a new position, deleted ones are taken out and new ones are added.

Each entity is an empty that shows its model as a collection instance, so a model used fifty times
is loaded once.
"""
import copy
import json
import lzma
import os
import uuid
import xml.etree.ElementTree as ET
from functools import lru_cache

import bpy
from bpy.props import BoolProperty, CollectionProperty, FloatProperty, IntProperty, PointerProperty, StringProperty
from bpy.types import Operator, Panel, PropertyGroup, UIList
from mathutils import Quaternion, Vector

from .. import logger
from ..sollumz_properties import SollumType
from ..ydr import rdr_textures

INDEX_FILE = os.path.join(rdr_textures.DATA_DIR, "rdr_maps.json.xz")
MODELS_COLLECTION = "RDR2 Map Models"
MOST_RESULTS = 200
# How far a removed entity goes down when taking it out of the list would break the game's LOD links.
SINK = 1000.0

_XML = "sz_rdr_map_xml"         # on the map: the file as it was read
_ITEM = "sz_rdr_map_item"       # on an entity: its <Item>
_MODEL = "sz_rdr_map_model"     # on an entity: the model it shows
_AT = "sz_rdr_map_at"           # on an entity: where it was (position, rotation, scale)
_NAME = "sz_rdr_map_name"       # on an entity: its name when it was made, to tell it from its copies


# ---- the game's maps -----------------------------------------------------------------
@lru_cache(maxsize=1)
def game_maps() -> dict:
    """{map name: archive path}"""
    try:
        with lzma.open(INDEX_FILE, "rt", encoding="utf-8") as f:
            data = json.load(f)
        return {name: f"{data['folders'][i]}\\{name}.ymap" for name, i in data["maps"].items()}
    except (OSError, KeyError, ValueError):
        logger.warning("Map Editor: the map index of the add-on could not be read")
        return {}


def search_maps(text: str, limit: int = MOST_RESULTS) -> list:
    words = text.lower().split()
    if not words:
        return []
    names = [n for n in game_maps() if all(w in n for w in words)]
    names.sort(key=lambda n: (n != words[0], not n.startswith(words[0]), n))
    return names[:limit]


def fetch_map(name: str) -> str:
    """The XML of a game map. Raises ValueError with a message."""
    from ..ydd import rdr_outfit

    path = game_maps().get(name.lower())
    if path is None:
        raise ValueError(f"there is no game map called '{name}'")
    xml = rdr_outfit.fetch_game_files([path]).get(path)
    if xml is None:
        raise ValueError(f"'{name}' could not be read. Check that CodeX or OpenRDR2 and the game folder are set "
                         f"in the Sollumz import settings.")
    return xml


# ---- models ----------------------------------------------------------------------------
def find_model(name: str):
    """The model of an archetype: an installed mod's first, then the game's. None if there is none."""
    from ..ydd import rdr_import_game as game

    name = name.lower()
    mine = [m for m in game.mod_models() if m.name == name]
    if mine:
        return sorted(mine, key=lambda m: ("yft", "ydr", "ydd").index(m.kind))[0]
    for kind in ("yft", "ydr", "ydd"):
        path = game.game_models()[kind].get(name)
        if path is not None:
            return game.Model(name, kind, path)
    return None


def _layer_collection(root, collection):
    if root.collection == collection:
        return root
    for child in root.children:
        found = _layer_collection(child, collection)
        if found is not None:
            return found
    return None


def _models_root(context):
    """The collection that holds the loaded models, out of sight: only their instances are seen."""
    root = bpy.data.collections.get(MODELS_COLLECTION)
    if root is None:
        root = bpy.data.collections.new(MODELS_COLLECTION)
    if root.name not in context.scene.collection.children:
        context.scene.collection.children.link(root)
    layer = _layer_collection(context.view_layer.layer_collection, root)
    if layer is not None:
        layer.exclude = True
    return root


def model_collection(context, name: str):
    """The collection with the model in it, loading it the first time. None if it cannot be had."""
    from ..ydd import rdr_import_game as game

    root = _models_root(context)
    key = f"map:{name.lower()}"
    for child in root.children:
        if child.get("sz_rdr_map_key") == key:
            return child
    model = find_model(name)
    if model is None:
        return None
    context.view_layer.active_layer_collection = context.view_layer.layer_collection
    before = set(bpy.data.objects)
    try:
        new = game.import_model(context, model)
    except ValueError as e:
        logger.warning(f"Map Editor: {e}")
        for obj in [o for o in bpy.data.objects if o not in before]:
            bpy.data.objects.remove(obj)      # what a failed import left behind
        return None
    collection = bpy.data.collections.new(key)
    collection["sz_rdr_map_key"] = key
    # collision shapes would be drawn as boxes over every instance
    bounds = [o for o in new if o.sollum_type.startswith("sollumz_bound")]
    for obj in new:
        if obj in bounds:
            continue
        for old in list(obj.users_collection):
            old.objects.unlink(obj)
        collection.objects.link(obj)
    for obj in bounds:
        bpy.data.objects.remove(obj)
    root.children.link(collection)
    return collection


def _preload(context, names: list):
    """Take all the model files out of the game in one go: one start of the tool, not one per model."""
    from ..ydd import rdr_outfit

    have = {c.get("sz_rdr_map_key") for c in _models_root(context).children}
    paths = []
    for name in names:
        if f"map:{name}" in have:
            continue
        model = find_model(name)
        if model is not None and not model.mod:
            paths.append(model.path)
    if paths:
        rdr_outfit.fetch_game_files(paths)


# ---- XML <-> scene ---------------------------------------------------------------------
def _value(item, tag: str, default: str = "0") -> str:
    node = item.find(tag)
    return default if node is None else node.get("value", default)


def _set_value(item, tag: str, value):
    node = item.find(tag)
    if node is None:
        node = ET.SubElement(item, tag)
    node.set("value", value)


def _number(number: float) -> str:
    text = f"{number:.8f}".rstrip("0").rstrip(".")
    return "0" if text in ("", "-0") else text


def _vector(item, tag: str, default=(0.0, 0.0, 0.0)) -> Vector:
    node = item.find(tag)
    if node is None:
        return Vector(default)
    return Vector((float(node.get("x", 0)), float(node.get("y", 0)), float(node.get("z", 0))))


def _set_vector(item, tag: str, values):
    node = item.find(tag)
    if node is None:
        node = ET.SubElement(item, tag)
    for axis, number in zip("xyzw", values):
        node.set(axis, _number(number))


def _transform(item):
    position = _vector(item, "position")
    node = item.find("rotation")
    stored = Quaternion() if node is None else Quaternion(
        (float(node.get("w", 1)), float(node.get("x", 0)), float(node.get("y", 0)), float(node.get("z", 0))))
    # the file holds the inverse of the entity's rotation
    rotation = stored.conjugated().normalized()
    xy, z = float(_value(item, "scaleXY", "1")), float(_value(item, "scaleZ", "1"))
    return position, rotation, Vector((xy, xy, z))


def _now(obj):
    bpy.context.view_layer.update()
    return obj.matrix_world.decompose()


def _flat(position, rotation, scale) -> list:
    return [*position, *rotation, *scale]


def _moved(obj, transform) -> tuple:
    """(position changed, rotation changed, scale changed) since the object was made."""
    at = list(obj.get(_AT, []))
    if len(at) != 10:
        return True, True, True
    position, rotation, scale = transform
    turned = abs(Quaternion(at[3:7]).dot(rotation)) < 1.0 - 1e-6
    return ((position - Vector(at[:3])).length > 2e-4, turned, (scale - Vector(at[7:])).length > 1e-4)


def _make_entity(context, group, item, collection):
    name = item.findtext("archetypeName", "")
    obj = bpy.data.objects.new(name, None)
    group.users_collection[0].objects.link(obj)
    obj.parent = group
    position, rotation, scale = _transform(item)
    obj.location = position
    obj.rotation_mode = "QUATERNION"
    obj.rotation_quaternion = rotation
    obj.scale = scale
    if collection is not None:
        obj.instance_type = "COLLECTION"
        obj.instance_collection = collection
    else:
        obj.empty_display_type = "CUBE"
        obj.empty_display_size = 0.3
    obj[_ITEM] = ET.tostring(item, encoding="unicode")
    obj[_MODEL] = name
    obj[_NAME] = obj.name
    return obj


def import_map(context, filepath: str, load_models: bool = True):
    """Returns (map object, entities, names of models that could not be loaded)."""
    with open(filepath, "r", encoding="utf-8-sig") as f:
        text = f.read()
    try:
        root = ET.fromstring(text.encode("utf-8"))
    except ET.ParseError as e:
        raise ValueError(f"'{os.path.basename(filepath)}' is not readable XML: {e}")
    if root.tag != "CMapData":
        raise ValueError(f"'{os.path.basename(filepath)}' is not a map (.ymap) file")
    name = root.findtext("name") or os.path.basename(filepath).split(".")[0]
    for obj in context.scene.objects:
        if obj.sollum_type == SollumType.YMAP and obj.name == name:
            raise ValueError(f"the map '{name}' is already in the scene")

    if context.object is not None and context.object.mode != "OBJECT":
        bpy.ops.object.mode_set(mode="OBJECT")
    items = root.findall("entities/Item")
    names = sorted({i.findtext("archetypeName", "").lower() for i in items} - {""})
    collections, missing = {}, []
    if load_models and names:
        wm = context.window_manager
        wm.progress_begin(0, len(names))
        try:
            _preload(context, names)
            for number, model in enumerate(names):
                collections[model] = model_collection(context, model)
                if collections[model] is None:
                    missing.append(model)
                wm.progress_update(number)
        finally:
            wm.progress_end()

    map_obj = bpy.data.objects.new(name, None)
    context.scene.collection.objects.link(map_obj)
    map_obj.sollum_type = SollumType.YMAP
    group = bpy.data.objects.new("Entities", None)
    context.scene.collection.objects.link(group)
    group.sollum_type = SollumType.YMAP_ENTITY_GROUP
    group.parent = map_obj
    for obj in (map_obj, group):
        obj.lock_location = obj.lock_rotation = obj.lock_scale = (True, True, True)
    map_obj[_XML] = text
    map_obj.ymap_properties.parent = root.findtext("parent") or ""

    entities = [_make_entity(context, group, item, collections.get(item.findtext("archetypeName", "").lower()))
                for item in items]
    context.view_layer.update()
    for obj in entities:
        obj[_AT] = _flat(*obj.matrix_world.decompose())

    for obj in context.view_layer.objects:
        obj.select_set(False)
    for obj in entities:
        obj.select_set(True)
    if entities:
        context.view_layer.objects.active = entities[0]
    return map_obj, entities, missing


def map_of(obj):
    """The imported RDR2 map an object belongs to, or None."""
    while obj is not None:
        if _XML in obj:
            return obj
        obj = obj.parent
    return None


def scene_maps(context) -> list:
    return [o for o in context.scene.objects if _XML in o]


def entities_of(map_obj) -> list:
    return [o for group in map_obj.children if group.sollum_type == SollumType.YMAP_ENTITY_GROUP
            for o in group.children]


def add_entity(context, map_obj, name: str, lod_distance: float):
    """A new entity of a model at the 3D cursor. Raises ValueError."""
    name = name.strip().lower()
    if not name:
        raise ValueError("type the name of a model first")
    collection = model_collection(context, name)
    if collection is None:
        raise ValueError(f"there is no model called '{name}' in the game or your mods")
    group = next((c for c in map_obj.children if c.sollum_type == SollumType.YMAP_ENTITY_GROUP), None)
    if group is None:
        raise ValueError("the map has lost its Entities group")
    item = _new_item(name, lod_distance)
    obj = _make_entity(context, group, item, collection)
    obj.location = context.scene.cursor.location
    for other in context.view_layer.objects:
        other.select_set(False)
    obj.select_set(True)
    context.view_layer.objects.active = obj
    return obj


def _new_item(name: str, lod_distance: float):
    item = ET.Element("Item", {"type": "CEntityDef"})
    ET.SubElement(item, "archetypeName").text = name
    _set_value(item, "flags", "1572865")
    _set_value(item, "id", "0x0000000000000000")
    _set_vector(item, "position", (0.0, 0.0, 0.0))
    _set_vector(item, "rotation", (0.0, 0.0, 0.0, 1.0))
    for tag, value in (("scaleXY", "1"), ("scaleZ", "1"), ("parentIndex", "-1"),
                       ("lodDist", _number(lod_distance)), ("childLodDist", "0")):
        _set_value(item, tag, value)
    ET.SubElement(item, "lodLevel").text = "LODTYPES_DEPTH_ORPHANHD"
    _set_value(item, "numChildren", "0")
    ET.SubElement(item, "priorityLevel").text = "PRI_REQUIRED"
    ET.SubElement(item, "extensions")
    for tag, value in (("powerGridId", "0"), ("tintValue", "0"), ("blendAgeLayer", "255"), ("blendAgeDirt", "255")):
        _set_value(item, tag, value)
    return item


def _fresh_id(used: set) -> str:
    while True:
        new = f"0x{uuid.uuid4().int >> 64:016X}"
        if new not in used:
            used.add(new)
            return new


def _write_transform(item, position, rotation, scale, changed):
    if changed[0]:
        _set_vector(item, "position", position)
    if changed[1]:
        stored = rotation.normalized().conjugated()
        _set_vector(item, "rotation", (stored.x, stored.y, stored.z, stored.w))
    if changed[2]:
        _set_value(item, "scaleXY", _number((scale.x + scale.y) / 2))
        _set_value(item, "scaleZ", _number(scale.z))


def _widen(root, positions: list):
    """Make the map's boxes hold the new positions. They only ever grow."""
    for tag, position_margin in (("entitiesExtents", 5.0), ("streamingExtents", None)):
        low, high = root.find(tag + "Min"), root.find(tag + "Max")
        if low is None or high is None:
            continue
        lows, highs = _vector(root, tag + "Min"), _vector(root, tag + "Max")
        for position, lod in positions:
            margin = position_margin if position_margin is not None else max(lod, 20.0)
            for axis in range(3):
                lows[axis] = min(lows[axis], position[axis] - margin)
                highs[axis] = max(highs[axis], position[axis] + margin)
        _set_vector(root, tag + "Min", lows)
        _set_vector(root, tag + "Max", highs)


def build_xml(map_obj) -> tuple:
    """(XML of the map as it is in the scene, {"moved", "added", "removed", "sunk"})."""
    root = ET.fromstring(map_obj[_XML].encode("utf-8"))
    holder = root.find("entities")
    if holder is None:
        holder = ET.SubElement(root, "entities")
    items = holder.findall("Item")
    by_id = {_value(i, "id", ""): i for i in items}
    used = set(by_id)
    counts = {"moved": 0, "added": 0, "removed": 0, "sunk": 0}
    bpy.context.view_layer.update()

    # an entity and its copies share an id: the one that kept its name is the original
    claims = {}
    for obj in entities_of(map_obj):
        if _ITEM in obj:
            identity = _value(ET.fromstring(obj[_ITEM]), "id", "")
            if identity in by_id and (identity not in claims or obj.name == obj.get(_NAME)):
                claims[identity] = obj
    originals = {obj: identity for identity, obj in claims.items()}

    changed_places, new_items = [], []
    for obj in sorted(entities_of(map_obj), key=lambda o: o.name):
        transform = obj.matrix_world.decompose()
        model = obj.get(_MODEL) or obj.name.split(".")[0].lower()
        if obj in originals:
            item = by_id[originals[obj]]
            changed = _moved(obj, transform)
            renamed = item.findtext("archetypeName", "").lower() != model.lower()
            if renamed:
                item.find("archetypeName").text = model
            if any(changed) or renamed:
                _write_transform(item, *transform, changed)
                counts["moved"] += 1
                changed_places.append((transform[0], float(_value(item, "lodDist", "100"))))
        else:
            item = ET.fromstring(obj[_ITEM]) if _ITEM in obj else _new_item(model, 100.0)
            item.find("archetypeName").text = model
            _set_value(item, "id", _fresh_id(used))
            # a new entity is on its own, outside the LOD links of the one it was copied from
            _set_value(item, "parentIndex", "-1")
            _set_value(item, "numChildren", "0")
            _set_value(item, "childLodDist", "0")
            item.find("lodLevel").text = "LODTYPES_DEPTH_ORPHANHD"
            _write_transform(item, *transform, (True, True, True))
            new_items.append(item)
            counts["added"] += 1
            changed_places.append((transform[0], float(_value(item, "lodDist", "100"))))

    # Other entries point at entities by their place in the list (LOD parents), here or in another
    # map. Where taking one out would shift such a link, the entity is moved far under the ground.
    own_links = not (root.findtext("parent") or "")
    gone = [n for n, item in enumerate(items) if _value(item, "id", "") not in claims]
    removable = []
    for n in gone:
        item = items[n]
        linked = int(_value(item, "numChildren")) > 0
        linked |= not own_links and int(_value(item, "parentIndex", "-1")) >= 0
        linked |= any(int(_value(other, "numChildren")) > 0 for other in items[n + 1:])
        if linked:
            position = _vector(item, "position")
            position.z -= SINK
            _set_vector(item, "position", position)
            counts["sunk"] += 1
        else:
            removable.append(n)
    if own_links and removable:
        for n in removable:
            parent = int(_value(items[n], "parentIndex", "-1"))
            if 0 <= parent < len(items):
                _set_value(items[parent], "numChildren", str(max(0, int(_value(items[parent], "numChildren")) - 1)))
        for n, item in enumerate(items):
            parent = int(_value(item, "parentIndex", "-1"))
            if parent >= 0 and n not in removable:
                _set_value(item, "parentIndex", str(parent - sum(1 for r in removable if r < parent)))
    for n in removable:
        holder.remove(items[n])
    counts["removed"] = len(removable)
    for item in new_items:
        holder.append(item)

    if changed_places:
        _widen(root, changed_places)
    ET.indent(root, space=" ")
    return '<?xml version="1.0" encoding="UTF-8"?>\n' + ET.tostring(root, encoding="unicode") + "\n", counts


def save_map(map_obj, filepath: str) -> dict:
    text, counts = build_xml(map_obj)
    with open(filepath, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    if counts["sunk"]:
        logger.warning(f"{counts['sunk']} deleted entities are part of the map's LOD links, so they were moved "
                       f"{int(SINK)} m under the ground instead of being taken out of the list.")
    return counts


# ---- UI --------------------------------------------------------------------------------
class RDRMapResult(PropertyGroup):
    name: StringProperty()


def _search_changed(self, context):
    self.results.clear()
    for name in search_maps(self.text):
        self.results.add().name = name
    self.index = 0


class RDRMapEditor(PropertyGroup):
    text: StringProperty(name="Map", description="Part of a map's name, such as: val objects",
                         update=_search_changed, options={"TEXTEDIT_UPDATE"})
    results: CollectionProperty(type=RDRMapResult)
    index: IntProperty()
    load_models: BoolProperty(name="Load Models", default=True,
                              description="Show each entity with its model. Off: boxes only, which is much faster "
                                          "for a large map")
    model: StringProperty(name="Model", description="Exact name of a model, such as p_barrel05b")
    lod_distance: FloatProperty(name="Visible From", default=100.0, min=1.0, max=10000.0, subtype="DISTANCE",
                                description="How close the camera must be for a new entity to be drawn")
    build: BoolProperty(name="Build .ymap", default=True,
                        description="Also make the game's .ymap with CodeX or OpenRDR2")


class SOLLUMZ_UL_rdr_maps(UIList):
    def draw_item(self, context, layout, data, item, icon, active_data, active_propname, index):
        layout.label(text=item.name, icon="WORLD", translate=False)


def _frame(context):
    """Point the 3D views at what is selected: a map is far from the origin."""
    if bpy.app.background or context.window is None:
        return
    for area in context.window.screen.areas:
        if area.type != "VIEW_3D":
            continue
        region = next((r for r in area.regions if r.type == "WINDOW"), None)
        area.spaces.active.clip_end = max(area.spaces.active.clip_end, 10000.0)
        if region is not None:
            with context.temp_override(area=area, region=region):
                bpy.ops.view3d.view_selected()


class SOLLUMZ_OT_rdr_map_import(Operator):
    bl_idname = "sollumz.rdr_map_import"
    bl_label = "Import Map"
    bl_description = "Take the chosen map out of the game and show it"
    bl_options = {"REGISTER", "UNDO"}

    name: StringProperty(options={"HIDDEN", "SKIP_SAVE"})

    def execute(self, context):
        settings = context.scene.sz_rdr_maps
        name = self.name
        if not name and 0 <= settings.index < len(settings.results):
            name = settings.results[settings.index].name
        if not name:
            self.report({"ERROR"}, "Search for a map and pick one first")
            return {"CANCELLED"}
        if context.window:
            context.window.cursor_set("WAIT")
        try:
            with logger.use_operator_logger(self):
                _, entities, missing = import_map(context, fetch_map(name), settings.load_models)
        except ValueError as e:
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}
        finally:
            if context.window:
                context.window.cursor_set("DEFAULT")
        if not entities:
            self.report({"WARNING"}, f"'{name}' has no entities (it may hold only grass, lights or LOD data)")
        else:
            _frame(context)
            extra = f"; {len(missing)} models shown as boxes" if missing else ""
            self.report({"INFO"}, f"Imported '{name}': {len(entities)} entities{extra}")
        return {"FINISHED"}


class SOLLUMZ_OT_rdr_map_add(Operator):
    bl_idname = "sollumz.rdr_map_add"
    bl_label = "Add at 3D Cursor"
    bl_description = "Place this model on the map, where the 3D cursor is"
    bl_options = {"REGISTER", "UNDO"}

    replace: BoolProperty(options={"HIDDEN", "SKIP_SAVE"})
    name: StringProperty(options={"HIDDEN", "SKIP_SAVE"})     # the pictures' own add buttons

    def execute(self, context):
        settings = context.scene.sz_rdr_maps
        if self.name:
            settings.model = self.name
        map_obj = map_of(context.active_object) or next(iter(scene_maps(context)), None)
        if map_obj is None:
            self.report({"ERROR"}, "Import a map first")
            return {"CANCELLED"}
        try:
            with logger.use_operator_logger(self):
                if self.replace:
                    name = settings.model.strip().lower()
                    chosen = [o for o in context.selected_objects if _MODEL in o]
                    if not chosen:
                        raise ValueError("select the entities to change first")
                    collection = model_collection(context, name) if name else None
                    if collection is None:
                        raise ValueError(f"there is no model called '{name}' in the game or your mods")
                    for obj in chosen:
                        obj[_MODEL] = name
                        obj.instance_type = "COLLECTION"
                        obj.instance_collection = collection
                else:
                    add_entity(context, map_obj, settings.model, settings.lod_distance)
        except ValueError as e:
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}
        return {"FINISHED"}


class SOLLUMZ_OT_rdr_map_save(Operator):
    bl_idname = "sollumz.rdr_map_save"
    bl_label = "Save Map"
    bl_description = "Write the map with your changes. The game is not touched"

    directory: StringProperty(subtype="DIR_PATH")
    filter_folder: BoolProperty(default=True, options={"HIDDEN"})

    @classmethod
    def poll(cls, context):
        return bool(scene_maps(context))

    def invoke(self, context, event):
        context.window_manager.fileselect_add(self)
        return {"RUNNING_MODAL"}

    def execute(self, context):
        settings = context.scene.sz_rdr_maps
        map_obj = map_of(context.active_object) or scene_maps(context)[0]
        folder = bpy.path.abspath(self.directory)
        filepath = os.path.join(folder, map_obj.name.split(".")[0] + ".ymap.xml")
        with logger.use_operator_logger(self):
            try:
                counts = save_map(map_obj, filepath)
            except (OSError, ET.ParseError) as e:
                self.report({"ERROR"}, f"The map was not saved: {e}")
                return {"CANCELLED"}
            built = []
            if settings.build:
                from ..ydr import rdr_build_files
                built = rdr_build_files.build([filepath])
        said = ", ".join(f"{n} {what}" for what, n in counts.items() if n) or "no changes"
        ending = " and built the .ymap" if built else ""
        self.report({"INFO"}, f"Saved '{map_obj.name}' ({said}){ending}")
        return {"FINISHED"}


class SOLLUMZ_PT_rdr_map(Panel):
    bl_idname = "SOLLUMZ_PT_rdr_map"
    bl_label = "RDR2 Map Editor"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_options = {"DEFAULT_CLOSED"}
    bl_parent_id = "SOLLUMZ_PT_rdr_fork"
    bl_order = 1

    def draw_header(self, context):
        self.layout.label(text="", icon="WORLD")

    def draw(self, context):
        layout = self.layout
        settings = context.scene.sz_rdr_maps
        layout.prop(settings, "text", icon="VIEWZOOM", text="", placeholder="Map name, such as: val objects")
        if settings.results:
            layout.template_list("SOLLUMZ_UL_rdr_maps", "", settings, "results", settings, "index", rows=6)
            if len(settings.results) >= MOST_RESULTS:
                layout.label(text=f"First {MOST_RESULTS} shown: type more of the name", icon="INFO")
        elif settings.text:
            layout.label(text="Nothing by that name", icon="INFO")
        layout.prop(settings, "load_models")
        row = layout.row()
        row.enabled = bool(settings.results)
        row.operator(SOLLUMZ_OT_rdr_map_import.bl_idname, icon="IMPORT")

        maps = scene_maps(context)
        if not maps:
            return
        map_obj = map_of(context.active_object) or maps[0]
        box = layout.box()
        box.label(text=f"{map_obj.name}: {len(entities_of(map_obj))} entities", icon="WORLD", translate=False)
        box.label(text="Edit as usual, Shift+D copies")
        obj = context.active_object
        if obj is not None and _MODEL in obj:
            box.label(text=f"Selected: {obj[_MODEL]}", icon="OBJECT_DATA", translate=False)
        box.prop(settings, "model", text="", placeholder="Model name, such as p_barrel05b")
        box.prop(settings, "lod_distance")
        col = box.column(align=True)
        col.operator(SOLLUMZ_OT_rdr_map_add.bl_idname, icon="ADD").replace = False
        col.operator(SOLLUMZ_OT_rdr_map_add.bl_idname, text="Change Selected", icon="FILE_REFRESH").replace = True
        box.prop(settings, "build")
        row = box.row()
        row.scale_y = 1.4
        row.operator(SOLLUMZ_OT_rdr_map_save.bl_idname, icon="EXPORT")


def register():
    bpy.types.Scene.sz_rdr_maps = PointerProperty(type=RDRMapEditor)


def unregister():
    del bpy.types.Scene.sz_rdr_maps

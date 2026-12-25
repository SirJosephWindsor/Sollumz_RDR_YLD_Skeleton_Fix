"""Sollumz Tools > Sir Joseph's Fork Options > RDR2 Guns.

A gun of the game is a drawable (.ydr) with a skeleton, and its barrel, grip, sights and magazine
are drawables of their own that the game puts on the gun's WAP bones. This shows them on the gun
(with a constraint, so each still exports at its own origin), and puts a mesh of the user's own
into a game gun or part: the game item keeps its name, bones, collision and shaders, the mesh is
weighted rigidly piece by piece to the bone the game's gun has there (trigger, hammer, cylinder),
and gets the vertex colours, UV maps, materials and detail levels the game's has.
"""

import os
import re
from collections import Counter

import bpy
import numpy as np
from bpy.props import BoolProperty, StringProperty
from bpy.types import Operator, Panel
from mathutils.kdtree import KDTree

from .. import logger
from ..lods import LODLevel
from ..sollumz_properties import SollumType
from . import rdr_textures
from . import rdr_wizard as wizard

SNAP = "RDR Gun Part"                        # the constraint that holds a part on the gun
MESH_PROP = "sz_rdr_gun_mesh"                # on a drawable that has the user's mesh in it
BONE_ATTR = "sz_gun_bone"
PART = re.compile(r"(barrel|grip|sight|clip|mag|wrap|scope)0*(\d*)")
CATEGORIES = (("barrel", "Barrel"), ("grip", "Grip / Stock"), ("sight", "Sights"), ("clip", "Magazine"),
              ("mag", "Magazine"), ("wrap", "Wrap"), ("scope", "Scope"))
# textures of the game that do not depend on the game gun's UV maps
NEUTRAL = {"controltexturetex": "w_blank_ct", "engravingtexturetex": "w_blank_eg",
           "albedopalettetex": "givemechecker"}


# ---- what is selected ------------------------------------------------------------------

def drawable_of(obj):
    while obj is not None and obj.sollum_type != SollumType.DRAWABLE:
        obj = obj.parent
    return obj


def _bones(drawable) -> list:
    return [b.name for b in drawable.data.bones] if drawable.type == "ARMATURE" else []


def part_bone(drawable) -> str:
    """The root bone of a part (AAPGrip, WAPSight1...; a magazine has its bullets' below), or ""."""
    bones = _bones(drawable)
    return bones[0] if bones and bones[0][1:3] == "AP" else ""


def is_gun(drawable) -> bool:
    bones = _bones(drawable)
    return not part_bone(drawable) and ("Gun_Root" in bones or any(n.startswith("WAP") for n in bones))


def snap_of(part):
    return part.constraints.get(SNAP)


def gun_of(obj):
    """The gun the object belongs to: itself, or the one its part is on."""
    drawable = drawable_of(obj)
    if drawable is None:
        return None
    if is_gun(drawable):
        return drawable
    snap = snap_of(drawable)
    return snap.target if snap is not None else None


def parts_on(gun) -> list:
    return [o for o in bpy.data.objects if o.type == "ARMATURE" and (c := snap_of(o)) is not None and c.target == gun]


# ---- the game's parts ------------------------------------------------------------------

def part_models(gun) -> dict:
    """{category: [(number, Model)]} of the parts that fit the gun by name; a mod's replaces the game's."""
    from ..ydd import rdr_import_game as game

    base = wizard.drawable_name(gun)
    bones = set(_bones(gun))
    models = {name: game.Model(name, "ydr", path) for name, path in game.game_models()["ydr"].items()
              if name.startswith(base + "_") or ("WAPScope" in bones and name.startswith("w_rifle_scope"))}
    for model in game.mod_models():
        if model.kind == "ydr" and (model.name.startswith(base + "_")
                                    or ("WAPScope" in bones and model.name.startswith("w_rifle_scope"))):
            models[model.name] = model
    found: dict = {}
    for name, model in models.items():
        tail = name[len(base) + 1:] if name.startswith(base + "_") else name[len("w_rifle_"):]
        match = PART.fullmatch(tail)
        if match:
            found.setdefault(match[1], []).append((int(match[2] or 1), model))
    for items in found.values():
        items.sort(key=lambda item: item[0])
    return found


def category_of(part) -> str:
    match = re.search(r"(barrel|grip|sight|clip|mag|wrap|scope)0*\d*$", wizard.drawable_name(part))
    return match[1] if match else ""


def set_shown(part, shown: bool):
    for obj in [part, *part.children_recursive]:
        wizard.set_hidden(obj, not shown)


def is_shown(part) -> bool:
    return part.name in bpy.context.view_layer.objects and not part.hide_get()


def snap(part, gun) -> bool:
    """Put the part on the gun's bone for it, or at the gun's origin if it has none (some wraps are
    modelled in the gun's own space). False if the object is not a part."""
    bone = part_bone(part)
    if not bone:
        return False
    constraint = snap_of(part) or part.constraints.new("COPY_TRANSFORMS")
    constraint.name = SNAP
    constraint.target = gun
    constraint.subtarget = next((n for n in ("W" + bone[1:], bone) if n in gun.data.bones), "")
    return True


def toggle_part(context, gun, name: str) -> str:
    """Show the part on the gun (importing it the first time) in place of its category's others, or
    hide it if it is shown. Returns what happened. Raises ValueError."""
    from ..ydd import rdr_import_game as game

    model = next((m for items in part_models(gun).values() for _, m in items if m.name == name), None)
    if model is None:
        raise ValueError(f"'{name}' is not a part of '{wizard.drawable_name(gun)}'")
    part = next((p for p in parts_on(gun) if wizard.drawable_name(p) == name), None)
    if part is not None and is_shown(part):
        set_shown(part, False)
        return f"Hid {name}"
    if part is None:
        new = game.import_model(context, model)
        part = next((o for o in new if o.sollum_type == SollumType.DRAWABLE), None)
        if part is None or not snap(part, gun):
            raise ValueError(f"'{name}' was imported, but it is not a gun part")
    category = category_of(part)
    for other in parts_on(gun):
        if other != part and category_of(other) == category:
            set_shown(other, False)
    set_shown(part, True)
    context.view_layer.update()
    return f"Put {name} on the gun"


# ---- the user's mesh -------------------------------------------------------------------

def own_meshes(context, drawable) -> list:
    """The selected meshes that are not part of a game drawable."""
    return [o for o in context.selected_objects
            if o.type == "MESH" and len(o.data.polygons) and drawable_of(o) is None
            and not o.get(wizard.REFERENCE_PROP) and not o.sollum_type.startswith("sollumz_bound")]


def _donor_bones(reference):
    """A nearest-point search of the game's mesh, and the bone each of its vertices follows."""
    mesh = reference.data
    names = [g.name for g in reference.vertex_groups]
    bone = [names[max(v.groups, key=lambda g: g.weight).group] if v.groups else "" for v in mesh.vertices]
    tree = KDTree(len(mesh.vertices))
    for v in mesh.vertices:
        tree.insert(v.co, v.index)
    tree.balance()
    return tree, bone


def _islands(mesh) -> list:
    """The loose pieces, as lists of vertex indices; vertices at the same spot count as joined."""
    parent = list(range(len(mesh.vertices)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    spots: dict = {}
    for v in mesh.vertices:
        first = spots.setdefault((round(v.co.x, 5), round(v.co.y, 5), round(v.co.z, 5)), v.index)
        parent[root(v.index)] = root(first)
    for edge in mesh.edges:
        parent[root(edge.vertices[0])] = root(edge.vertices[1])
    islands: dict = {}
    for i in range(len(parent)):
        islands.setdefault(root(i), []).append(i)
    return list(islands.values())


def _joined(context, model, sources, bones: list):
    """The user's meshes as one, in the model's space. A vertex in a vertex group named like a bone
    of the game item keeps that bone (BONE_ATTR: its index, else -1)."""
    temps = []
    try:
        for source in sources:
            mesh = wizard._placed(context, source, model)
            temps.append(bpy.data.objects.new("sz_gun_temp", mesh))
            context.scene.collection.objects.link(temps[-1])
            temps[-1].matrix_world = model.matrix_world
            wizard._name_layers(mesh)      # raises without a UV map
            names = [g.name for g in source.vertex_groups]
            chosen = np.full(len(mesh.vertices), -1, dtype=np.int32)
            for v in mesh.vertices:
                weights = [(g.weight, bones.index(names[g.group])) for g in v.groups
                           if g.group < len(names) and names[g.group] in bones and g.weight > 0.0]
                if weights:
                    chosen[v.index] = max(weights)[1]
            mesh.attributes.new(BONE_ATTR, "INT", "POINT").data.foreach_set("value", chosen)
        for o in context.selected_objects:
            o.select_set(False)
        for temp in temps:
            temp.select_set(True)
        context.view_layer.objects.active = temps[0]
        if len(temps) > 1:
            bpy.ops.object.join()
        mesh = temps[0].data
        temps[0].data = bpy.data.meshes.new("sz_gun_empty")
        return mesh
    finally:
        for obj in [o for o in bpy.data.objects if o.name.startswith("sz_gun_temp")]:
            data = obj.data
            bpy.data.objects.remove(obj)
            if data is not None and data.users == 0:
                bpy.data.meshes.remove(data)


def _game_image(name: str):
    """A texture of the game from the cache, fetched if needed; None if that is not possible."""
    path = os.path.join(rdr_textures.cache_dir(), f"{name}.dds")
    if not os.path.isfile(path):
        rdr_textures.fetch_missing_textures([name], [], lambda t: False)
    return bpy.data.images.load(path, check_existing=True) if os.path.isfile(path) else None


def _use_game_texture(node, name: str):
    node.texture_properties.embedded = False
    for key in ("sz_outfit_image", "sz_outfit_original"):
        if key in node:
            del node[key]
    image = _game_image(name)
    if image is not None:
        node.image = image
    elif node.image is not None:     # not at hand: the node keeps showing what it did, and names this one
        node["sz_outfit_image"] = os.path.splitext(bpy.path.basename(node.image.filepath))[0]
        node["sz_outfit_original"] = name


def _materials(mesh, template, name: str) -> list:
    """Each of the user's materials becomes the game gun's shader with the user's textures in it.
    Returns the textures the mod has to ship."""
    folder = os.path.join(rdr_textures.cache_dir(), "wizard", name)
    ship: list = []
    if not len(mesh.materials):
        mesh.materials.append(None)
    for slot, own in enumerate(list(mesh.materials)):
        if own is not None and own.node_tree is not None and own.node_tree.nodes.get("lyr0diffusetex"):
            continue        # already a gun shader, set up by the user or copied from the game's
        base = wizard._linked_image(own, "Base Color")
        normal = wizard._linked_image(own, "Normal")
        if base is None and own is not None and own.node_tree is not None:
            images = [n.image for n in own.node_tree.nodes
                      if n.type == "TEX_IMAGE" and n.image is not None and n.image != normal]
            base = images[0] if len(images) == 1 else None
        material = template.copy()
        material.name = own.name if own is not None else f"{name}_{slot}"
        nodes = material.node_tree.nodes
        for node_name, image, what in (("lyr0diffusetex", base, "colour"), ("lyr0normaltex", normal, "normal map")):
            node = nodes.get(node_name)
            if node is None:
                continue
            if image is None:
                if node_name == "lyr0normaltex":
                    _use_game_texture(node, "w_blank_nm")     # the game gun's fits only its own UV maps
                continue
            image = wizard._on_disk(image, folder)
            node.image = image
            node.texture_properties.embedded = False
            for key in ("sz_outfit_image", "sz_outfit_original"):
                if key in node:
                    del node[key]
            line = f"{os.path.splitext(bpy.path.basename(image.filepath))[0]}  ({what})"
            if line not in ship:
                ship.append(line)
        for node_name, neutral in NEUTRAL.items():
            node = nodes.get(node_name)
            if node is not None:
                _use_game_texture(node, neutral)
        mesh.materials[slot] = material
    return ship


def put_mesh_in(context, drawable, sources, lower_lods: bool = True) -> dict:
    """Swap the geometry of a game gun or part for the user's meshes. Raises ValueError."""
    if drawable.get(MESH_PROP):
        raise ValueError("your mesh is already in this item: undo (Ctrl+Z) or import it again")
    models = wizard.models_of(drawable)
    if not models:
        raise ValueError("the game item has no drawable model")
    if not sources:
        raise ValueError("select your mesh (or meshes), then the game gun last")
    for source in sources:
        if not source.data.uv_layers:
            raise ValueError(f"'{source.name}' has no UV map: unwrap it first")
    if context.object is not None and context.object.mode != "OBJECT":
        bpy.ops.object.mode_set(mode="OBJECT")

    name = wizard.drawable_name(drawable)
    model = max(models, key=lambda o: len(wizard.top_mesh(o).vertices))
    lods = wizard.lod_meshes(model)
    top = next(iter(lods), LODLevel.HIGH)
    model.sz_lods.active_lod_level = top
    wizard.set_hidden(model, False)
    template = wizard._game_material(model)

    bones = [g.name for g in model.vertex_groups]
    if not bones:
        raise ValueError("the game item's mesh is not rigged: import it again")
    mesh = _joined(context, model, sources, bones)

    reference = model.copy()
    reference.data = model.data.copy()
    reference.name = f"{name}_game_reference"
    context.scene.collection.objects.link(reference)
    for level in LODLevel:
        if level != top:
            reference.sz_lods.get_lod(level).mesh = None
    reference.sollum_type = SollumType.NONE
    matrix = model.matrix_world.copy()
    reference.parent = None
    reference.constraints.clear()
    reference.modifiers.clear()
    reference.matrix_world = matrix
    reference[wizard.REFERENCE_PROP] = True

    # rigid pieces: each goes to the bone most of the game's mesh around it follows
    tree, donor = _donor_bones(reference)
    chosen = np.empty(len(mesh.vertices), dtype=np.int32)
    mesh.attributes[BONE_ATTR].data.foreach_get("value", chosen)
    bone_of = [bones[i] if i >= 0 else "" for i in chosen]
    pieces: Counter = Counter()
    for island in _islands(mesh):
        free = [i for i in island if not bone_of[i]]
        if not free:
            continue
        votes = Counter(donor[tree.find(mesh.vertices[i].co)[1]] for i in free)
        votes.pop("", None)
        bone = votes.most_common(1)[0][0] if votes else bones[0]
        pieces[bone] += 1
        for i in free:
            bone_of[i] = bone
    mesh.attributes.remove(mesh.attributes[BONE_ATTR])

    wizard._take_colours(mesh, reference)
    ship = _materials(mesh, template, name)

    old_meshes = dict(lods)
    mesh.name = old_meshes.get(top, model.data).name
    for level in LODLevel:
        if level != top:
            model.sz_lods.get_lod(level).mesh = None
    model.data = mesh
    for modifier in [m for m in model.modifiers if m.type == "NODES"]:     # the game's tint preview
        model.modifiers.remove(modifier)
    for key in [k for k in model.keys() if k.startswith(("sz_orig_", "sz_rdr_bone_mapping"))]:
        del model[key]
    model.vertex_groups.clear()
    for bone in dict.fromkeys(bone_of):
        model.vertex_groups.new(name=bone).add([i for i, b in enumerate(bone_of) if b == bone], 1.0, "REPLACE")
    for extra in [o for o in models if o != model]:
        matrix = extra.matrix_world.copy()
        extra.sollum_type = SollumType.NONE
        extra.parent = None
        extra.matrix_world = matrix
        wizard.set_hidden(extra, True)

    made = []
    if lower_lods:
        full = len(mesh.vertices)
        game_full = len(old_meshes[top].vertices) if top in old_meshes else full
        for level, old in old_meshes.items():
            if level == top:
                continue
            ratio = min(1.0, len(old.vertices) / max(game_full, 1), len(old.vertices) / full)
            lower = wizard._decimated(context, model, mesh, ratio)
            lower.name = old.name
            model.sz_lods.get_lod(level).mesh = lower
            made.append(len(lower.vertices))

    wizard.set_hidden(reference, True)
    for source in sources:
        wizard.set_hidden(source, True)
    drawable[MESH_PROP] = True
    for o in context.selected_objects:
        o.select_set(False)
    model.select_set(True)
    context.view_layer.objects.active = model
    for line in ship:
        logger.info(f"RDR2 Guns: put in your mod's .ytd: {line}")
    return {"model": model, "vertices": len(mesh.vertices), "pieces": dict(pieces), "lods": made, "ship": ship}


# ---- UI --------------------------------------------------------------------------------

class SOLLUMZ_OT_rdr_gun_part(Operator):
    bl_idname = "sollumz.rdr_gun_part"
    bl_label = "Gun Part"
    bl_description = "Put this part on the gun in place of the one of its kind; click again to hide it"
    bl_options = {"REGISTER", "UNDO"}

    name: StringProperty(options={"HIDDEN", "SKIP_SAVE"})

    def execute(self, context):
        active = context.view_layer.objects.active
        gun = gun_of(active)
        if gun is None:
            self.report({"ERROR"}, "Select a gun first")
            return {"CANCELLED"}
        try:
            with logger.use_operator_logger(self):
                message = toggle_part(context, gun, self.name)
        except ValueError as e:
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}
        for o in context.selected_objects:
            o.select_set(False)
        gun.select_set(True)
        context.view_layer.objects.active = gun
        self.report({"INFO"}, message)
        return {"FINISHED"}


class SOLLUMZ_OT_rdr_gun_snap(Operator):
    bl_idname = "sollumz.rdr_gun_snap"
    bl_label = "Snap Selected Parts"
    bl_description = "Put the selected parts on the active gun's bones for them"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        gun = gun_of(context.view_layer.objects.active)
        parts = {d for o in context.selected_objects if (d := drawable_of(o)) is not None and part_bone(d)}
        if gun is None or not parts:
            self.report({"ERROR"}, "Select the parts, then the gun last")
            return {"CANCELLED"}
        done = [p.name for p in parts if snap(p, gun)]
        self.report({"INFO"} if done else {"ERROR"}, f"Snapped {len(done)} of {len(parts)} parts")
        return {"FINISHED"} if done else {"CANCELLED"}


class SOLLUMZ_OT_rdr_gun_mesh(Operator):
    bl_idname = "sollumz.rdr_gun_mesh"
    bl_label = "Put My Mesh In"
    bl_description = ("Replace the mesh of the active game gun or part with your selected meshes. It keeps the "
                      "game's name, bones, collision and shaders; each loose piece follows the bone the game's "
                      "mesh has there (trigger, hammer, cylinder). Line your mesh up over the game's first. Pieces "
                      "that touch move together: a vertex group named like a bone of the gun decides instead")
    bl_options = {"REGISTER", "UNDO"}

    lower_lods: BoolProperty(name="Lower Detail Levels", default=True,
                             description="Make the lower detail levels the game item has from your mesh")

    def execute(self, context):
        drawable = drawable_of(context.view_layer.objects.active)
        if drawable is None:
            self.report({"ERROR"}, "Select your mesh, then the game gun last")
            return {"CANCELLED"}
        try:
            with logger.use_operator_logger(self):
                done = put_mesh_in(context, drawable, own_meshes(context, drawable), self.lower_lods)
        except ValueError as e:
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}
        pieces = ", ".join(f"{count} on {bone}" for bone, count in sorted(done["pieces"].items()))
        self.report({"INFO"}, f"Your mesh is in '{wizard.drawable_name(drawable)}': {done['vertices']} vertices, "
                              f"pieces: {pieces or 'kept your vertex groups'}. "
                              f"Textures to ship: {len(done['ship'])} (see the console)")
        return {"FINISHED"}


class SOLLUMZ_PT_rdr_guns(Panel):
    bl_idname = "SOLLUMZ_PT_rdr_guns"
    bl_label = "RDR2 Guns"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_options = {"DEFAULT_CLOSED"}
    bl_parent_id = "SOLLUMZ_PT_rdr_fork"
    bl_order = 3

    def draw_header(self, context):
        self.layout.label(text="", icon="TOOL_SETTINGS")

    def draw(self, context):
        layout = self.layout
        active = context.view_layer.objects.active
        drawable = drawable_of(active)
        gun = gun_of(active)
        if drawable is None or (gun is None and not part_bone(drawable)):
            layout.label(text="Select a game gun or gun part", icon="INFO")
            layout.label(text="Get one: RDR2 Import From Game, w_...")
            return

        if gun is not None:
            box = layout.box()
            box.label(text=f"Parts of {wizard.drawable_name(gun)}", icon="MODIFIER", translate=False)
            found = part_models(gun)
            shown = {wizard.drawable_name(p) for p in parts_on(gun) if is_shown(p)}
            for category, label in CATEGORIES:
                if category not in found:
                    continue
                split = box.split(factor=0.34)
                split.label(text=label)
                row = split.grid_flow(row_major=True, columns=6, even_columns=True, align=True)
                for number, model in found[category]:
                    row.operator(SOLLUMZ_OT_rdr_gun_part.bl_idname, text=str(number),
                                 depress=model.name in shown).name = model.name
            if not found:
                box.label(text="No parts by this name")
            if any(part_bone(d) and snap_of(d) is None for o in context.selected_objects
                   if (d := drawable_of(o)) is not None):
                box.operator(SOLLUMZ_OT_rdr_gun_snap.bl_idname, icon="SNAP_ON")

        box = layout.box()
        box.label(text=f"Your mesh into {wizard.drawable_name(drawable)}", icon="MESH_DATA", translate=False)
        if drawable.get(MESH_PROP):
            box.label(text="Your mesh is in: ready to export", icon="CHECKMARK")
            return
        count = len(own_meshes(context, drawable))
        if count:
            box.label(text=f"{count} selected mesh{'es' if count > 1 else ''} of yours")
        else:
            box.label(text="Line your mesh up, select it,")
            box.label(text="then Ctrl+click the gun last")
        box.label(text="Loose pieces are rigged by position")
        row = box.row()
        row.scale_y = 1.3
        row.enabled = bool(count)
        row.operator(SOLLUMZ_OT_rdr_gun_mesh.bl_idname, icon="IMPORT")

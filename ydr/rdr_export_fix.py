"""The repairs behind the Fix buttons of the RDR2 Export Check (rdr_export_check.py).

Only what has one right answer is repaired. Nothing here moves a vertex or changes a face:
it edits weights, material slots, UV maps and colour layers, and one export setting.

slots    faces the export would leave out get the material of the nearest face that is
         exported; empty slots and second slots of a material are removed
split    a material with more vertices than one geometry can index is split over copies
fill     unweighted vertices get the weights of the nearest weighted vertex
nobone   weights on groups with no bone are removed, the rest normalised (a vertex with
         nothing left is filled)
limit    only the 8 strongest weights of a vertex are kept, normalised
stored   the blend data kept from import is dropped, so the vertex groups are exported
uv       missing UV maps are copied from the first one
colour   missing colour layers are added with the values game clothing has
rebind   Cloth Binding is set to Auto
"""

import bpy
import numpy as np
from bpy.props import IntProperty
from bpy.types import Operator
from mathutils import kdtree

from .. import logger
from ..lods import operates_on_lod_level
from ..sollumz_properties import SollumzGame
from ..tools.meshhelper import STORED_WEIGHTS_SIGNATURE_PROP, create_color_attr, get_color_attr_name, \
    get_mesh_used_colors_indices, get_mesh_used_texcoords_indices, get_uv_map_name
from . import rdr_export_check as chk

# Median colours of the game's clothing meshes; layers not listed are zero
TYPICAL_COLOUR = {0: (0.11, 1.0, 0.09, 1.0)}
SPLIT_VERTICES = 60000       # below the limit: the exporter also splits at hard edges
# Material slots first (they decide what is exported), weights before the 8 limit
ORDER = ("slots", "split", "uv", "colour", "stored", "nobone", "fill", "limit", "rebind")


def _bone_groups(obj, armature) -> set:
    """Indices of the vertex groups the export resolves to a bone."""
    bones = armature.data.bones if armature else []
    names = {b.name for b in bones}
    tags = {b.bone_properties.tag for b in bones}
    out = set()
    for i, group in enumerate(obj.vertex_groups):
        name = group.name
        if name in names or name.startswith(("UNKNOWN_BONE.", "CLOTH_")):
            out.add(i)
        elif name.startswith("BONE.#") and name[6:].isdecimal() and int(name[6:]) in tags:
            out.add(i)
    return out


def _set_weights(obj, index: int, weights: dict):
    """Give the vertex exactly these {group index: weight}, normalised."""
    vertex = obj.data.vertices[index]
    for group in [g.group for g in vertex.groups]:
        if group not in weights:
            obj.vertex_groups[group].remove([index])
    total = sum(weights.values())
    for group, weight in weights.items():
        obj.vertex_groups[group].add([index], weight / total if total > 0 else 0.0, "REPLACE")


def _weights(vertex, groups: set) -> dict:
    return {g.group: g.weight for g in vertex.groups if g.weight > 0.0 and g.group in groups}


def _fill(obj, vertices: list, armature) -> int:
    """Copy the weights of the nearest weighted vertex to these."""
    mesh = obj.data
    good = _bone_groups(obj, armature)
    wanted = set(vertices)
    donors = [(v.index, w) for v in mesh.vertices if v.index not in wanted and (w := _weights(v, good))
              and sum(w.values()) > 1e-5]
    if not donors:
        return 0
    tree = kdtree.KDTree(len(donors))
    for i, (index, _) in enumerate(donors):
        tree.insert(mesh.vertices[index].co, i)
    tree.balance()
    for index in vertices:
        _, i, _ = tree.find(mesh.vertices[index].co)
        _set_weights(obj, index, donors[i][1])
    return len(vertices)


def _fix_fill(obj, problem, armature) -> str:
    n = _fill(obj, problem.elements, armature)
    return f"{n} vertices weighted like their neighbours" if n else ""


def _fix_nobone(obj, problem, armature) -> str:
    good = _bone_groups(obj, armature)
    empty = []
    for index in problem.elements:
        keep = _weights(obj.data.vertices[index], good)
        if keep and sum(keep.values()) > 1e-5:
            _set_weights(obj, index, keep)
        else:
            empty.append(index)
    filled = _fill(obj, empty, armature) if empty else 0
    text = f"weights on groups with no bone removed from {len(problem.elements)} vertices"
    return text + (f" ({filled} then weighted like their neighbours)" if filled else "")


def _fix_limit(obj, problem, armature) -> str:
    for index in problem.elements:
        used = [(g.weight, g.group) for g in obj.data.vertices[index].groups if g.weight > 0.0]
        _set_weights(obj, index, {group: weight for weight, group in
                                  sorted(used, reverse=True)[:chk.MAX_INFLUENCES]})
    return f"{len(problem.elements)} vertices kept their 8 strongest weights"


def _fix_stored(obj, problem, armature) -> str:
    key = str(problem.lod).split(".")[-1].lower()
    for prop in (f"sz_orig_blend_weights_{key}", f"sz_orig_blend_indices_{key}",
                 f"sz_orig_blend_weights2_{key}", f"sz_orig_blend_indices2_{key}",
                 f"{STORED_WEIGHTS_SIGNATURE_PROP}_{key}", f"sz_rdr_bone_mapping_{key}"):
        if prop in obj:
            del obj[prop]
    return "the blend data from import was dropped; the vertex groups are exported"


def _fix_slots(obj, problem, armature) -> str:
    mesh = obj.data
    materials = list(mesh.materials)
    kept, slot_of = [], {}
    for i, material in enumerate(materials):
        if material is None:
            continue
        if material not in kept:
            kept.append(material)
        slot_of[i] = kept.index(material)
    exported = {i for i, m in enumerate(kept) if chk._is_sollumz_material(m)}
    if not exported:
        return ""
    old = np.empty(len(mesh.polygons), dtype=np.int32)
    mesh.polygons.foreach_get("material_index", old)
    new = np.array([slot_of.get(int(i), -1) for i in old], dtype=np.int32)
    lost = [i for i, slot in enumerate(new) if int(slot) not in exported]
    good = [i for i, slot in enumerate(new) if int(slot) in exported]
    if lost and good:
        tree = kdtree.KDTree(len(good))
        for i in good:
            tree.insert(mesh.polygons[i].center, i)
        tree.balance()
        donors = [tree.find(mesh.polygons[i].center)[1] for i in lost]
        for i, donor in zip(lost, donors):
            new[i] = new[donor]
    elif lost:
        new[lost] = min(exported)
    mesh.materials.clear()
    for material in kept:
        mesh.materials.append(material)
    mesh.polygons.foreach_set("material_index", new)
    mesh.update()
    parts = []
    if lost:
        parts.append(f"{len(lost)} faces got the material next to them")
    if len(kept) != len(materials):
        parts.append(f"{len(materials) - len(kept)} extra material slots removed")
    return ", ".join(parts)


def _fix_split(obj, problem, armature) -> str:
    mesh = obj.data
    if not problem.elements:
        return ""
    slot = mesh.polygons[problem.elements[0]].material_index
    material = mesh.materials[slot]
    uv = mesh.uv_layers.active
    index = np.empty(len(mesh.polygons), dtype=np.int32)
    mesh.polygons.foreach_get("material_index", index)
    keys, part = set(), slot
    copies = 0
    for face in problem.elements:
        polygon = mesh.polygons[face]
        mine = set()
        for loop in polygon.loop_indices:
            t = uv.data[loop].uv if uv else (0.0, 0.0)
            mine.add((mesh.loops[loop].vertex_index, round(t[0], 5), round(t[1], 5)))
        if len(keys | mine) > SPLIT_VERTICES:
            copy = material.copy()
            copies += 1
            copy.name = f"{material.name}.part{copies + 1}"
            mesh.materials.append(copy)
            part = len(mesh.materials) - 1
            keys = set()
        keys |= mine
        index[face] = part
    mesh.polygons.foreach_set("material_index", index)
    mesh.update()
    return f"'{material.name}' split into {copies + 1} materials" if copies else ""


def _fix_uv(obj, problem, armature) -> str:
    mesh = obj.data
    added = []
    for i in get_mesh_used_texcoords_indices(mesh):
        name = get_uv_map_name(i)
        if name in mesh.uv_layers:
            continue
        values = None
        if mesh.uv_layers:
            values = np.empty(len(mesh.loops) * 2, dtype=np.float32)
            mesh.uv_layers[0].data.foreach_get("uv", values)
        layer = mesh.uv_layers.new(name=name, do_init=False)
        if layer is None:
            continue                  # Blender allows eight
        if values is not None:
            mesh.uv_layers[name].data.foreach_set("uv", values)
        added.append(name)
    mesh.update()
    return f"added {', '.join(added)}" if added else ""


def _fix_colour(obj, problem, armature) -> str:
    mesh = obj.data
    added = []
    for i in get_mesh_used_colors_indices(mesh):
        name = get_color_attr_name(i)
        if name in mesh.color_attributes:
            continue
        values = np.tile(np.array(TYPICAL_COLOUR.get(i, (0.0, 0.0, 0.0, 0.0)), dtype=np.float32), len(mesh.loops))
        create_color_attr(mesh, i, initial_values=values)
        added.append(name)
    mesh.update()
    return f"added {', '.join(added)}" if added else ""


def _fix_rebind(obj, problem, armature) -> str:
    from ..sollumz_preferences import get_export_settings
    get_export_settings().rdr_cloth_rebind = "AUTO"
    return "Cloth Binding set to Auto"


_FIXES = {"slots": _fix_slots, "split": _fix_split, "uv": _fix_uv, "colour": _fix_colour, "stored": _fix_stored,
          "nobone": _fix_nobone, "fill": _fix_fill, "limit": _fix_limit, "rebind": _fix_rebind}


@operates_on_lod_level
def _on_lod(obj, lod_level, problem, armature) -> str:
    return _FIXES[problem.fix](obj, problem, armature)


def apply(target, problems: list) -> list[str]:
    """Run the repairs of these problems (of rdr_export_check.check). Returns what was done."""
    armatures = {}
    for drawable in chk._drawables(target):
        armature = chk._armature_for(target, drawable)
        for obj in [drawable, *drawable.children_recursive]:
            armatures[obj.name] = armature
    done = []
    for problem in sorted((p for p in problems if p.fix), key=lambda p: ORDER.index(p.fix)):
        obj = bpy.data.objects.get(problem.object)
        if obj is None or obj.type != "MESH":
            continue
        if obj.data.users > 1:
            done.append(f"{obj.name}: not changed, its mesh is shared with other objects")
            continue
        text = _on_lod(obj, problem.lod, problem, armatures.get(obj.name))
        if text:
            done.append(f"{obj.name} ({chk._lod_label(problem.lod)}): {text}")
    return done


class SOLLUMZ_OT_rdr_export_fix(Operator):
    bl_idname = "sollumz.rdr_export_fix"
    bl_label = "Fix"
    bl_description = ("Repair what has one right answer: weights (8 per vertex, none on missing bones, no "
                      "unweighted vertices), material slots, missing UV maps and colour layers. Ctrl+Z undoes it")
    bl_options = {"REGISTER", "UNDO"}

    index: IntProperty(default=-1, options={"SKIP_SAVE"})

    def execute(self, context):
        from ..sollumz_preferences import get_export_settings

        wm = context.window_manager
        target = bpy.data.objects.get(wm.sz_rdr_check_target)
        if target is None:
            self.report({"WARNING"}, "Run the check again")
            return {"CANCELLED"}
        wanted = None
        if 0 <= self.index < len(wm.sz_rdr_check_problems):
            item = wm.sz_rdr_check_problems[self.index]
            wanted = (item.title, item.object_name, item.lod, item.fix)
        if context.object is not None and context.object.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")

        done = []
        # a repair can bring another to light (groups removed leave a vertex bare): look again
        for _ in range(3):
            problems = chk.check(target, getattr(get_export_settings(), "rdr_cloth_rebind", "AUTO"))
            if wanted is not None:
                problems = [p for p in problems if (p.title, p.object, p.lod, p.fix) == wanted]
            made = apply(target, problems)
            done += made
            if wanted is not None or not made:
                break

        for line in done:
            logger.info(f"Fix: {line}")
        context.view_layer.objects.active = target if target.name in context.view_layer.objects else None
        bpy.ops.sollumz.rdr_export_check()
        if not done:
            self.report({"WARNING"}, "Nothing could be repaired automatically")
            return {"CANCELLED"}
        self.report({"INFO"}, done[0] if len(done) == 1 else f"{len(done)} repairs made (see the console)")
        return {"FINISHED"}

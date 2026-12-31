"""Check an RDR2 drawable or drawable dictionary before exporting it.

Looks for the things the export does not stop for but that break in the game: weights on
vertex groups that have no bone, unweighted vertices, faces the export leaves out, cloth
that lost its binding, textures the game will not find. Each problem can select the
vertices or faces it is about, and the safe ones can be repaired (rdr_export_fix.py).

The checks follow what the exporter itself does (ydr/vertex_buffer_builder.py and
ydr/ydrexport.py), so a mesh whose weights are exported as imported is not reported for
its vertex groups.
"""

import os
from dataclasses import dataclass, field
from typing import Optional

import bpy
import numpy as np
from bpy.props import CollectionProperty, IntProperty, StringProperty
from bpy.types import Operator, Panel, PropertyGroup

from .. import logger
from ..lods import operates_on_lod_level
from ..sollumz_helper import find_sollumz_parent
from . import rdr_item_compare
from ..sollumz_properties import LODLevel, MaterialType, SollumType, SollumzGame, SOLLUMZ_UI_NAMES, \
    set_import_export_current_game

ERROR, WARNING, INFO = "ERROR", "WARNING", "INFO"      # INFO: a figure to know, nothing wrong

# Vertices one exported geometry can index: the game's index buffers are 16-bit.
MAX_GEOMETRY_VERTICES = 65535
MAX_BONES_PER_MODEL = 255
MAX_INFLUENCES = 8

TEXTURE_PARAMS = {"diffusetex": "albedo", "bumptex": "normal map", "speculartex": "material map",
                  "speculartex2": "material map"}
IGNORED_TEXTURES = {"", "none", "givemechecker"}


@dataclass
class Problem:
    severity: str
    title: str
    detail: str
    object: str = ""
    lod: str = ""
    domain: str = ""                     # "VERT", "FACE" or "" (nothing to select)
    elements: list = field(default_factory=list)
    fix: str = ""                        # the repair rdr_export_fix has for it; "" for none


# ---- what to check ---------------------------------------------------------------------

def check_target(context) -> Optional[bpy.types.Object]:
    """The drawable dictionary (or lone drawable) the active object belongs to."""
    obj = context.active_object
    if obj is None:
        return None
    # The topmost one: a merged import keeps helper skeletons of the same type under it.
    ydd, parent = None, obj
    while parent is not None:
        if parent.sollum_type == SollumType.DRAWABLE_DICTIONARY:
            ydd = parent
        parent = parent.parent
    if ydd is not None:
        return ydd
    drawable = find_sollumz_parent(obj, SollumType.DRAWABLE)
    if drawable is not None:
        return drawable
    # The armature of a merged import is the dictionary itself; a sim mesh sits beside it.
    ydds = [o for o in context.view_layer.objects
            if o.sollum_type == SollumType.DRAWABLE_DICTIONARY and o.parent is None]
    return ydds[0] if len(ydds) == 1 else None


def _drawables(target) -> list[bpy.types.Object]:
    if target.sollum_type == SollumType.DRAWABLE:
        return [target]
    return [c for c in target.children if c.sollum_type == SollumType.DRAWABLE]


def _armature_for(target, drawable) -> Optional[bpy.types.Object]:
    from ..ydd.yddexport import find_ydd_armature

    if drawable.type == "ARMATURE":
        return drawable
    if target.type == "ARMATURE":
        return target
    if target.sollum_type == SollumType.DRAWABLE_DICTIONARY:
        return find_ydd_armature(target)
    return None


# ---- mesh helpers ----------------------------------------------------------------------

def _faces_of_slots(mesh, slots: set) -> list[int]:
    idx = np.empty(len(mesh.polygons), dtype=np.int32)
    mesh.polygons.foreach_get("material_index", idx)
    return [int(i) for i in np.nonzero(np.isin(idx, list(slots)))[0]]


def _is_sollumz_material(mat) -> bool:
    return mat is not None and mat.sollum_type != MaterialType.NONE


def _lod_label(lod_level) -> str:
    return SOLLUMZ_UI_NAMES.get(lod_level, str(lod_level))


def _count(n: int, one: str, many: str) -> str:
    return f"{n} {one if n == 1 else many}"


# ---- the checks ------------------------------------------------------------------------

def _check_materials(add, model, mesh) -> bool:
    """False when nothing of the mesh would be exported."""
    if not len(mesh.polygons):
        add(WARNING, "No faces", "This mesh has no faces and is left out of the export.")
        return False

    used = np.empty(len(mesh.polygons), dtype=np.int32)
    mesh.polygons.foreach_get("material_index", used)
    used_slots = {int(i) for i in np.unique(used)}

    empty = [i for i, m in enumerate(mesh.materials) if m is None]
    if empty:
        add(ERROR, "Empty material slot",
            f"Slot {empty[0] + 1} has no material: the export stops with an error.",
            "FACE", _faces_of_slots(mesh, set(empty)),
            fix="slots" if any(_is_sollumz_material(m) for m in mesh.materials) else "")

    dropped = {i for i in used_slots
               if i >= len(mesh.materials) or (mesh.materials[i] is not None
                                               and not _is_sollumz_material(mesh.materials[i]))}
    if not mesh.materials or not any(_is_sollumz_material(m) for m in mesh.materials):
        add(ERROR, "No Sollumz material", "The whole mesh is left out of the export.",
            "FACE", list(range(len(mesh.polygons))))
        return False
    if dropped:
        faces = _faces_of_slots(mesh, dropped)
        add(ERROR, "Faces without a Sollumz material",
            f"{_count(len(faces), 'face is', 'faces are')} left out of the export (a hole in game).",
            "FACE", faces, fix="slots")

    slots_of: dict = {}
    for i in sorted(used_slots):
        if i < len(mesh.materials) and mesh.materials[i] is not None:
            slots_of.setdefault(mesh.materials[i], []).append(i)
    for mat, slots in slots_of.items():
        if len(slots) > 1:
            faces = _faces_of_slots(mesh, set(slots[:-1]))
            add(ERROR, "Material in two slots",
                f"'{mat.name}' is used by {len(slots)} slots: only one slot's faces are exported.",
                "FACE", faces, fix="slots")
    return True


def _check_attributes(add, mesh):
    """UV maps and colour layers the shaders read."""
    from ..tools.meshhelper import (get_color_attr_name, get_mesh_used_colors_indices,
                                    get_mesh_used_texcoords_indices, get_uv_map_name)

    uvs = [n for n in (get_uv_map_name(i) for i in get_mesh_used_texcoords_indices(mesh))
           if n not in mesh.uv_layers]
    if uvs:
        add(WARNING, "UV map missing", f"The shader reads {', '.join(uvs)}: textures will be wrong.", fix="uv")
    colors = [n for n in (get_color_attr_name(i) for i in get_mesh_used_colors_indices(mesh))
              if n not in mesh.color_attributes]
    if colors:
        add(WARNING, "Colour layer missing", f"The shader reads {', '.join(colors)}: shading may be wrong.",
            fix="colour")


def _check_size(add, mesh):
    """Geometry per material must fit 16-bit indices; RDR2 export does not split it."""
    if len(mesh.loops) <= MAX_GEOMETRY_VERTICES:
        return
    uv = mesh.uv_layers.active
    for slot, mat in enumerate(mesh.materials):
        keys = set()
        faces = []
        for poly in mesh.polygons:
            if poly.material_index != slot:
                continue
            faces.append(poly.index)
            for li in poly.loop_indices:
                t = uv.data[li].uv if uv else (0.0, 0.0)
                keys.add((mesh.loops[li].vertex_index, round(t[0], 5), round(t[1], 5)))
        if len(keys) > MAX_GEOMETRY_VERTICES:
            add(ERROR, "Too many vertices for one material",
                f"'{mat.name if mat else slot}' needs about {len(keys)} vertices; the game allows "
                f"{MAX_GEOMETRY_VERTICES}. Split these faces over two materials or reduce the mesh.",
                "FACE", faces, fix="split" if mat is not None else "")


def _check_weights(add, model, mesh, armature, lod_key: str, in_dictionary: bool, materials):
    from .vertex_buffer_builder import (VGROUP_RAW_INDEX_BASE, get_rdr_effective_bone_mapping,
                                        rdr_cloth_driven_vertex_mask, rdr_stored_weights_state,
                                        try_get_bone_tag_by_vgroup)

    if armature is None:
        if model.vertex_groups:
            add(ERROR, "No armature",
                "The mesh has vertex groups but there is no skeleton to resolve them: it is exported "
                "without skinning.")
        return
    if not model.vertex_groups:
        add(ERROR, "Not skinned", "No vertex groups: the mesh will not move with the ped.")
        return

    n = len(mesh.vertices)
    bones = armature.data.bones
    by_group = try_get_bone_tag_by_vgroup(model, armature)
    if by_group is None:
        return
    cloth = rdr_cloth_driven_vertex_mask(mesh, model, lod_key)
    if cloth is None:
        cloth = np.zeros(n, dtype=bool)

    state = rdr_stored_weights_state(mesh, model, lod_key)
    as_imported = in_dictionary and state in ("match", "legacy")
    mapping = get_rdr_effective_bone_mapping(mesh, model, by_group, bones, lod_key) if in_dictionary else []

    if len(mapping) > MAX_BONES_PER_MODEL:
        add(ERROR, "Too many bones",
            f"The model is weighted to {len(mapping)} bones; blend indices only reach "
            f"{MAX_BONES_PER_MODEL}. Remove weights from some bones.")

    if as_imported:
        # The stored blend data is written back as it is: only its indices can be wrong.
        orig_w = np.array(list(model[f"sz_orig_blend_weights_{lod_key}"]), dtype=np.int64).reshape((n, 4))
        orig_i = np.array(list(model[f"sz_orig_blend_indices_{lod_key}"]), dtype=np.int64).reshape((n, 4))
        if mapping:
            bad = ((orig_i >= len(mapping)) & (orig_w > 0)).any(axis=1) & ~cloth & (orig_i[:, 0] != 255)
            if bad.any():
                add(ERROR, "Blend indices out of range",
                    f"{_count(int(bad.sum()), 'vertex points', 'vertices point')} past the end of the "
                    f"model's bone list.", "VERT", np.nonzero(bad)[0].tolist(), fix="stored")
        return

    valid_tags = {b.bone_properties.tag for b in bones}
    bone_names = {b.name for b in bones}
    unknown, foreign = set(), set()
    for i, group in enumerate(model.vertex_groups):
        name = group.name
        if name in bone_names or name.startswith(("UNKNOWN_BONE.", "CLOTH_")):
            continue
        if name.startswith("BONE.#") and name[6:].isdecimal():
            if int(name[6:]) not in valid_tags:
                foreign.add(i)
        else:
            unknown.add(i)

    unweighted, wrong, elsewhere, crowded = [], [], [], []
    wrong_names, elsewhere_names = set(), set()
    for v in mesh.vertices:
        if cloth[v.index]:
            continue
        used = [g for g in v.groups if g.weight > 0.0]
        if not used or sum(g.weight for g in used) <= 1e-5:
            unweighted.append(v.index)
            continue
        if len(used) > MAX_INFLUENCES:
            crowded.append(v.index)
        for g in used:
            if g.group in unknown:
                wrong.append(v.index)
                wrong_names.add(model.vertex_groups[g.group].name)
                break
        for g in used:
            if g.group in foreign:
                elsewhere.append(v.index)
                elsewhere_names.add(model.vertex_groups[g.group].name)
                break

    def names(s):
        s = sorted(s)
        return ", ".join(s[:4]) + (f" and {len(s) - 4} more" if len(s) > 4 else "")

    if unweighted:
        add(ERROR, "Unweighted vertices",
            f"{_count(len(unweighted), 'vertex has', 'vertices have')} no weight and will be left "
            f"behind in game.", "VERT", unweighted, fix="fill")
    if wrong:
        add(ERROR, "Weights on groups with no bone",
            f"{_count(len(wrong), 'vertex is', 'vertices are')} weighted to {names(wrong_names)}, which "
            f"the skeleton does not have; that weight goes to the root bone.", "VERT", wrong, fix="nobone")
    if elsewhere:
        add(WARNING, "Bones not in this skeleton",
            f"{_count(len(elsewhere), 'vertex uses', 'vertices use')} {names(elsewhere_names)}. Fine if "
            f"the ped's skeleton has these bones.", "VERT", elsewhere)
    if crowded:
        add(WARNING, "More than 8 bones on a vertex",
            f"{_count(len(crowded), 'vertex', 'vertices')}: only the 8 strongest are exported.",
            "VERT", crowded, fix="limit")


def _check_cloth(add, model, mesh, drawable, armature, lod_level, lod_key: str, materials, rebind_mode: str):
    from .rdr_cloth_binding import CLOTH_DRIVEN_ATTR, find_cloth_sim_for_drawable
    from .vertex_buffer_builder import (SAVED_SIM_TRIS_PROP, SAVED_SIM_VERTS_PROP, VBBuilderDomain,
                                        VertexBufferBuilder, rdr_cloth_driven_vertex_mask)

    if lod_key not in ("high", "veryhigh"):
        return                       # only the high level follows the cloth; the others are skinned
    mesh.calc_loop_triangles()
    builder = VertexBufferBuilder(mesh, {}, VBBuilderDomain.VERTEX, materials, None,
                                  armature.data.bones if armature else None, True, model, lod_key)
    had_cloth = builder._had_cloth_at_import() or (SAVED_SIM_VERTS_PROP in model and SAVED_SIM_TRIS_PROP in model)
    if not had_cloth:
        return
    n = len(mesh.vertices)
    mask = rdr_cloth_driven_vertex_mask(mesh, model, lod_key)
    if mask is None:
        add(WARNING, "Cloth binding lost",
            f"This item was imported with cloth, but no vertex here is marked as cloth-driven "
            f"('{CLOTH_DRIVEN_ATTR}'), so none of it will move as cloth. Ignore this if the cloth is "
            f"in another mesh.")
        return

    stored = builder._stored_cloth_bindings(n)
    have_sim = find_cloth_sim_for_drawable(drawable) is not None or builder._saved_cloth_sim() is not None
    can_rebind = have_sim and rebind_mode != "OFF"
    if stored is None:
        orig = model.get(f"sz_orig_blend_indices_{lod_key}")
        if orig is not None and len(orig) != n * 4 and not can_rebind:
            add(ERROR, "Cloth binding lost",
                "The vertex count changed and there is no cloth simulation mesh to bind to again.",
                "VERT", np.nonzero(mask)[0].tolist())
        return
    lost = mask & ~stored[0]
    if lost.any() and not can_rebind:
        why = "Cloth Binding is Off" if rebind_mode == "OFF" else "the cloth simulation mesh is missing"
        add(ERROR, "Cloth binding lost",
            f"{_count(int(lost.sum()), 'cloth vertex has', 'cloth vertices have')} no binding and {why}: "
            f"they will not follow the cloth.", "VERT", np.nonzero(lost)[0].tolist(),
            fix="rebind" if rebind_mode == "OFF" and have_sim else "")


def _texture_index():
    from . import rdr_textures
    try:
        return set(rdr_textures._index()["tex"]) | {p.lower() for p in rdr_textures._index().get("palettes", [])}
    except (OSError, KeyError, ValueError):
        return set()


def _image_file(image) -> str:
    if image is None:
        return ""
    if image.packed_file is not None:
        return "packed"
    path = bpy.path.abspath(image.filepath) if image.filepath else ""
    return path if path and os.path.isfile(path) else ""


def _is_game_drawable(name: str) -> bool:
    """A drawable the game has: its outfits give it textures, whatever names its file holds."""
    from . import rdr_textures
    name = name.split(".")[0].lower()
    try:
        if name in rdr_textures._index().get("outfit", {}):
            return True
        from ..ydd import rdr_skeleton_library as library
        return name in library._index()["drawables"]
    except (OSError, KeyError, ValueError):
        return False


def _check_textures(add, mesh, in_game: set, seen: set, game_item: bool):
    for slot, mat in enumerate(mesh.materials):
        if not _is_sollumz_material(mat) or mat.node_tree is None or mat in seen:
            continue
        seen.add(mat)
        layouts = {p.name: p.texture_name for p in mat.shader_properties.parameter_layout if p.type == "Texture"}
        for node in mat.node_tree.nodes:
            if not isinstance(node, bpy.types.ShaderNodeTexImage) or node.name not in TEXTURE_PARAMS:
                continue
            role = TEXTURE_PARAMS[node.name]
            name = (node.sollumz_texture_name or "").strip()
            faces = _faces_of_slots(mesh, {slot})
            if name.lower() in IGNORED_TEXTURES:
                if node.name == "diffusetex":
                    add(WARNING, "No albedo", f"'{mat.name}' has no colour texture set.", "FACE", faces)
                continue
            if "sz_outfit_image" in node:
                continue        # an outfit loader preview: the game's outfit gives this texture
            path = _image_file(node.image)
            if node.texture_properties.embedded:
                if not path:
                    add(ERROR, "Embedded texture file missing",
                        f"'{mat.name}': the {role} '{name}' is set to embedded but has no file.",
                        "FACE", faces)
                continue
            if name.lower() in in_game:
                continue
            as_imported = (layouts.get(node.name) or "").lower() == name.lower()
            if path:
                if not as_imported or not _in_texture_cache(path):
                    add(WARNING, "Custom texture",
                        f"'{name}' ({role}) is not a game texture: ship it in your mod's .ytd.", "FACE", faces)
            elif as_imported:
                if not game_item:
                    add(WARNING, "Texture not found",
                        f"'{name}' ({role}) is not a game texture and there is no file for it: make sure "
                        f"your mod's .ytd has it.", "FACE", faces)
            else:
                add(ERROR, "Missing texture",
                    f"'{name}' ({role}) is not in the game and has no file: it will show blank.",
                    "FACE", faces)


def _in_texture_cache(path: str) -> bool:
    from . import rdr_textures
    cache = os.path.normcase(os.path.abspath(rdr_textures.cache_dir()))
    return os.path.normcase(os.path.abspath(path)).startswith(cache + os.sep)


@operates_on_lod_level
def _check_lod(model, lod_level, problems: list, state: dict):
    mesh = model.data
    if model.mode == "EDIT":
        model.update_from_editmode()
    lod_key = str(lod_level).split(".")[-1].lower()
    label = _lod_label(lod_level)

    def add(severity, title, detail, domain="", elements=None, fix=""):
        problems.append(Problem(severity, title, detail, model.name, lod_level, domain, elements or [], fix))

    if not _check_materials(add, model, mesh):
        return
    _check_attributes(add, mesh)
    _check_size(add, mesh)
    _check_weights(add, model, mesh, state["armature"], lod_key, state["in_dictionary"], state["materials"])
    _check_cloth(add, model, mesh, state["drawable"], state["armature"], lod_level, lod_key,
                 state["materials"], state["rebind"])
    _check_textures(add, mesh, state["textures"], state["seen_materials"],
                    _is_game_drawable(state["drawable"].name))


def check(target: bpy.types.Object, rebind_mode: str = "AUTO", compare: bool = False) -> list[Problem]:
    """Every problem found in the drawable or dictionary, errors first. compare: also set each item's
    weight beside the game's (rdr_item_compare)."""
    from .ydrexport import get_model_objs

    set_import_export_current_game(SollumzGame.RDR)
    problems: list[Problem] = []
    drawables = _drawables(target)
    if not drawables:
        problems.append(Problem(ERROR, "Nothing to export", f"'{target.name}' has no drawable under it."))
    textures = _texture_index()
    seen_materials: set = set()
    for drawable in drawables:
        armature = _armature_for(target, drawable)
        models = get_model_objs(drawable)
        if not models:
            problems.append(Problem(ERROR, "No model", f"'{drawable.name}' has no drawable model.", drawable.name))
        materials = []
        for model in models:
            for lod_level in LODLevel:
                lod_mesh = model.sz_lods.get_lod(lod_level).mesh
                if lod_mesh is not None:
                    materials += [m for m in lod_mesh.materials
                                  if _is_sollumz_material(m) and m not in materials]
        state = dict(drawable=drawable, armature=armature, materials=materials, rebind=rebind_mode,
                     in_dictionary=target.sollum_type == SollumType.DRAWABLE_DICTIONARY,
                     textures=textures, seen_materials=seen_materials)
        for model in models:
            for lod_level in LODLevel:
                if lod_level == LODLevel.VERYHIGH or model.sz_lods.get_lod(lod_level).mesh is None:
                    continue
                _check_lod(model, lod_level, problems, state)
        if compare and models:
            for heavy, title, detail in rdr_item_compare.compare(drawable.name, models):
                problems.append(Problem(WARNING if heavy else INFO, title, detail, models[0].name))
    problems.sort(key=lambda p: (ERROR, WARNING, INFO).index(p.severity))
    return problems


# ---- selecting -------------------------------------------------------------------------

def select_elements(context, obj, lod_level: str, domain: str, elements: list) -> int:
    """Show the object's LOD in edit mode with just these vertices or faces selected."""
    if context.object is not None and context.object.mode != "OBJECT":
        bpy.ops.object.mode_set(mode="OBJECT")
    for other in context.selected_objects:
        other.select_set(False)
    if lod_level and obj.sz_lods.get_lod(lod_level).mesh is not None:
        obj.sz_lods.active_lod_level = lod_level
    obj.hide_set(False)
    obj.select_set(True)
    context.view_layer.objects.active = obj
    if domain not in ("VERT", "FACE"):
        return 0

    mesh = obj.data
    count = len(mesh.vertices) if domain == "VERT" else len(mesh.polygons)
    wanted = np.zeros(count, dtype=bool)
    valid = [i for i in elements if 0 <= i < count]
    wanted[valid] = True
    verts = np.zeros(len(mesh.vertices), dtype=bool)
    edges = np.zeros(len(mesh.edges), dtype=bool)
    faces = np.zeros(len(mesh.polygons), dtype=bool)
    if domain == "VERT":
        verts = wanted
        for e in mesh.edges:
            edges[e.index] = wanted[e.vertices[0]] and wanted[e.vertices[1]]
        for p in mesh.polygons:
            faces[p.index] = all(wanted[v] for v in p.vertices)
    else:
        faces = wanted
        for p in mesh.polygons:
            if wanted[p.index]:
                verts[list(p.vertices)] = True
                for li in p.loop_indices:
                    edges[mesh.loops[li].edge_index] = True
    mesh.vertices.foreach_set("hide", np.zeros(len(mesh.vertices), dtype=bool))
    mesh.edges.foreach_set("hide", np.zeros(len(mesh.edges), dtype=bool))
    mesh.polygons.foreach_set("hide", np.zeros(len(mesh.polygons), dtype=bool))
    mesh.vertices.foreach_set("select", verts)
    mesh.edges.foreach_set("select", edges)
    mesh.polygons.foreach_set("select", faces)
    mesh.update()
    context.tool_settings.mesh_select_mode = (domain == "VERT", False, domain == "FACE")
    bpy.ops.object.mode_set(mode="EDIT")
    return len(valid)


# ---- UI --------------------------------------------------------------------------------

# The elements of each problem, by its position in the list (too many for ID properties).
_ELEMENTS: list = []


class RDRCheckProblem(PropertyGroup):
    severity: StringProperty()
    title: StringProperty()
    detail: StringProperty()
    object_name: StringProperty()
    lod: StringProperty()
    domain: StringProperty()
    count: IntProperty()
    fix: StringProperty()


class SOLLUMZ_OT_rdr_export_check(Operator):
    bl_idname = "sollumz.rdr_export_check"
    bl_label = "Check Before Export"
    bl_description = ("Look for what would break in the game without the export saying so: weights with no "
                      "bone, unweighted vertices, faces left out, lost cloth binding, missing textures")
    bl_options = {"REGISTER"}

    @classmethod
    def poll(cls, context):
        obj = check_target(context)
        return obj is not None and obj.sollum_game_type == SollumzGame.RDR

    def execute(self, context):
        from ..sollumz_preferences import get_export_settings

        target = check_target(context)
        settings = get_export_settings()
        problems = check(target, getattr(settings, "rdr_cloth_rebind", "AUTO"), settings.rdr_check_compare)
        wm = context.window_manager
        wm.sz_rdr_check_problems.clear()
        _ELEMENTS.clear()
        for p in problems:
            item = wm.sz_rdr_check_problems.add()
            item.severity, item.title, item.detail = p.severity, p.title, p.detail
            item.object_name, item.lod, item.domain = p.object, p.lod, p.domain
            item.count = len(p.elements)
            item.fix = p.fix
            _ELEMENTS.append(p.elements)
            logger.info(f"Check: {p.severity} {p.object} {p.title}: {p.detail}")
        wm.sz_rdr_check_target = target.name
        wm.sz_rdr_check_index = 0

        errors = sum(p.severity == ERROR for p in problems)
        found = sum(p.severity != INFO for p in problems)
        if not found:
            self.report({"INFO"}, f"'{target.name}': no problems found")
        else:
            self.report({"WARNING"}, f"'{target.name}': {_count(errors, 'error', 'errors')}, "
                                     f"{_count(found - errors, 'warning', 'warnings')} "
                                     f"(see RDR2 Export Check)")
        return {"FINISHED"}


class SOLLUMZ_OT_rdr_export_check_select(Operator):
    bl_idname = "sollumz.rdr_export_check_select"
    bl_label = "Show"
    bl_description = "Select the vertices or faces this problem is about"
    bl_options = {"REGISTER", "UNDO"}

    index: IntProperty()

    @classmethod
    def description(cls, context, properties):
        items = context.window_manager.sz_rdr_check_problems
        if 0 <= properties.index < len(items):
            return items[properties.index].detail
        return cls.bl_description

    def execute(self, context):
        wm = context.window_manager
        if not (0 <= self.index < len(wm.sz_rdr_check_problems)):
            return {"CANCELLED"}
        item = wm.sz_rdr_check_problems[self.index]
        wm.sz_rdr_check_index = self.index
        obj = bpy.data.objects.get(item.object_name)
        if obj is None:
            self.report({"WARNING"}, "That object is gone. Run the check again")
            return {"CANCELLED"}
        domain = item.domain if obj.type == "MESH" else ""
        elements = _ELEMENTS[self.index] if self.index < len(_ELEMENTS) else []
        n = select_elements(context, obj, item.lod, domain, elements)
        if domain:
            self.report({"INFO"}, f"Selected {n} {'vertices' if domain == 'VERT' else 'faces'} in {obj.name}")
        return {"FINISHED"}


def _wrap(layout, text: str, width: int):
    words, line = text.split(), ""
    for word in words:
        if line and len(line) + len(word) + 1 > width:
            layout.label(text=line)
            line = word
        else:
            line = f"{line} {word}" if line else word
    if line:
        layout.label(text=line)


class SOLLUMZ_PT_rdr_export_check(Panel):
    bl_idname = "SOLLUMZ_PT_rdr_export_check"
    bl_label = "RDR2 Export Check"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_options = {"DEFAULT_CLOSED"}
    bl_parent_id = "SOLLUMZ_PT_rdr_fork"
    bl_order = 4

    def draw_header(self, context):
        self.layout.label(text="", icon="CHECKMARK")

    def draw(self, context):
        from ..sollumz_preferences import get_export_settings

        layout = self.layout
        wm = context.window_manager
        row = layout.row()
        row.scale_y = 1.2
        row.operator(SOLLUMZ_OT_rdr_export_check.bl_idname, icon="CHECKMARK")
        layout.prop(get_export_settings(), "rdr_check_compare")
        if not wm.sz_rdr_check_target:
            layout.label(text="Select part of an RDR2 item, then check it.", icon="INFO")
            return
        items = wm.sz_rdr_check_problems
        layout.label(text=f"Checked: {wm.sz_rdr_check_target}")
        if not items:
            layout.label(text="No problems found.", icon="CHECKMARK")
            return
        fixable = sum(bool(item.fix) for item in items)
        if fixable:
            layout.operator("sollumz.rdr_export_fix", text=f"Fix All Safe Problems ({fixable})",
                            icon="TOOL_SETTINGS").index = -1
        col = layout.column(align=True)
        for i, item in enumerate(items):
            box = col.box()
            head = box.row()
            head.label(text=item.title, icon={ERROR: "CANCEL", INFO: "INFO"}.get(item.severity, "ERROR"))
            if item.object_name:
                head.operator(SOLLUMZ_OT_rdr_export_check_select.bl_idname,
                              text=f"Show ({item.count})" if item.count else "Show").index = i
            if item.fix:
                head.operator("sollumz.rdr_export_fix", text="Fix").index = i
            if i == wm.sz_rdr_check_index:
                sub = box.column(align=True)
                sub.scale_y = 0.8
                if item.object_name:
                    where = item.object_name
                    if item.lod:
                        where += f" · {SOLLUMZ_UI_NAMES.get(item.lod, item.lod)}"
                    sub.label(text=where, icon="MESH_DATA")
                _wrap(sub, item.detail, max(30, int(context.region.width / 7.5)))


def register():
    bpy.types.WindowManager.sz_rdr_check_problems = CollectionProperty(type=RDRCheckProblem)
    bpy.types.WindowManager.sz_rdr_check_index = IntProperty()
    bpy.types.WindowManager.sz_rdr_check_target = StringProperty()


def unregister():
    del bpy.types.WindowManager.sz_rdr_check_problems
    del bpy.types.WindowManager.sz_rdr_check_index
    del bpy.types.WindowManager.sz_rdr_check_target

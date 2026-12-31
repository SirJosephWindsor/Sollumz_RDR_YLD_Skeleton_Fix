"""RDR2 Expressions > Body Shape Weights: make clothing that ignores the body sliders follow them.

The body sliders (belly, chest, arms...) act through SCALE_ bones. The game's player, online and
NPC clothes are weighted to them; cutscene clothes and clothes brought in from elsewhere are not.
The button adds the SCALE_ bones the skeleton lacks and moves part of each vertex's weight from
an animated bone to its SCALE_ child. Those children are never animated, so the item moves
exactly as before; only the sliders tell the difference.

How much to move comes from rdr_data/rdr_body_shape.npz, a map around the body of what the game's
own shirts, trousers and boots do there (Sollumz Test Files/_harness/_build_body_shape.py). Every
layer of an outfit reads the same map, so they grow together.

Cloth simulation: the sim mesh is skinned to bones itself (Controller/BoneWeightsInds), so it gets
the same split and export writes it into the .yld. The drawable's cloth vertices only get it for
posing; export keeps the cloth binding they were imported with.
"""

import json
import os
from contextlib import contextmanager

import numpy as np

import bpy
from bpy.props import EnumProperty, FloatProperty
from bpy.types import Operator, Panel

from . import rdr_expressions_ui as expressions
from .rdr_hat_hair_ui import (
    MAX_INFLUENCES,
    UNNAMED_PREFIX,
    _cloth_vertices,
    _each_lod,
    _forget_old_weights,
    _is_bone_group,
    _write,
    armature_of,
)
from .rdr_cloth_sim_build import item_armature
from .vertex_buffer_builder import rdr_cloth_driven_vertex_mask, rdr_stored_weights_state
from ..tools.meshhelper import STORED_WEIGHTS_SIGNATURE_PROP, vertex_weights_signature
from ..yft import rdr_skeleton_ui as skeletons

DATA_FILE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "rdr_data",
                         "rdr_body_shape.npz")
MARK = "sz_rdr_body_shape"              # on a mesh: its SCALE_ weights came from the button
ADDED_BONE = "sz_rdr_body_shape_bone"   # on a bone: the button added it
STEPS = 255                             # a game weight is a whole number of 1/255ths

_data = None


class _Field:
    """One bone family's map, as a filled box for quick reading."""

    def __init__(self, cells: np.ndarray, shares: np.ndarray, cell: float):
        cells = cells.astype(np.int64)
        self.cell = cell
        self.low = cells.min(0) - 1
        size = cells.max(0) - self.low + 2
        self.grid = np.zeros((*size, shares.shape[1]), np.float32)
        self.grid[tuple((cells - self.low).T)] = shares / 255.0

    def __call__(self, points: np.ndarray) -> np.ndarray:
        """(n, bones) shares at the points, 0 away from the body."""
        at = points / self.cell - self.low
        base = np.floor(at).astype(np.int64)
        part = at - base
        out = np.zeros((len(points), self.grid.shape[3]), np.float32)
        top = np.array(self.grid.shape[:3]) - 1
        for corner in np.ndindex(2, 2, 2):
            index = base + corner
            inside = ((index >= 0) & (index <= top)).all(1)
            weight = np.where(corner, part, 1.0 - part).prod(1)
            i = index[inside]
            out[inside] += self.grid[i[:, 0], i[:, 1], i[:, 2]] * weight[inside, None]
        return out


def data() -> dict:
    """{sex: {animated bone: (its SCALE_ bones, field)}}"""
    global _data
    if _data is None:
        with np.load(DATA_FILE) as f:
            info = json.loads(str(f["info"]))
            cell = float(f["cell"])
            _data = {sex: {base: (scales, _Field(f[f"{sex}/{base}/cells"], f[f"{sex}/{base}/shares"], cell))
                           for base, scales in bases.items()}
                     for sex, bases in info.items()}
    return _data


def _scale_names() -> set:
    return {name for bases in data().values() for scales, _field in bases.values() for name in scales}


def _donor_tags(sex: str) -> dict:
    return {b.name: b.tag for b in skeletons._donor_bones(f"meta_base_{sex}")}


# ---- what to work on --------------------------------------------------------------------

def is_sim(obj) -> bool:
    return bool(obj.get("sz_rdr_cloth_sim"))


def skeleton_of(obj):
    return item_armature(obj) if is_sim(obj) else armature_of(obj)


def targets(context) -> list:
    """The meshes the selection stands for that hang on a skeleton."""
    chosen = list(context.selected_objects) or [context.active_object]
    chosen = [o.get("sz_rdr_cloth_drawable") if o is not None and is_sim(o) else o for o in chosen]
    meshes = []
    for obj in chosen:
        if obj is None:
            continue
        found = [obj, *obj.children_recursive]
        if obj.type == "ARMATURE":
            found += [o for o in context.view_layer.objects if o.type == "MESH" and skeleton_of(o) == obj]
        for o in found:
            if (o.type == "MESH" and o not in meshes and len(o.data.vertices) and o.vertex_groups
                    and armature_of(o) is not None and not is_sim(o)
                    and not o.get("sz_rdr_clipping") and not o.sz_rdr_capsule.is_capsule):
                meshes.append(o)
    return meshes


def cloth_sims(context, meshes: list) -> dict:
    """{cloth simulation mesh: the chosen meshes it drives}"""
    out = {}
    for sim in context.view_layer.objects:
        if sim.type != "MESH" or not is_sim(sim) or not sim.vertex_groups or skeleton_of(sim) is None:
            continue
        drawable = sim.get("sz_rdr_cloth_drawable")
        family = {drawable, *drawable.children_recursive}
        driven = [o for o in meshes if o in family]
        if driven:
            out[sim] = driven
    return out


def sex_of(obj, arm) -> str:
    names = " ".join(n.lower() for n in (obj.name, arm.name, *(m.name for m in obj.data.materials if m)))
    return "female" if any(mark in names for mark in ("_fr", "_fs", "female")) else "male"


def _shape_groups(obj, sex: str) -> dict:
    """{vertex group index: SCALE_ name} of the object's groups that are body shape bones, by name or
    (after a reimport on a skeleton without them) by tag."""
    names = _scale_names()
    by_tag = {tag: name for name, tag in _donor_tags(sex).items() if name in names}
    out = {}
    for group in obj.vertex_groups:
        name = group.name
        if name.startswith(UNNAMED_PREFIX) and name[len(UNNAMED_PREFIX):].isdecimal():
            name = by_tag.get(int(name[len(UNNAMED_PREFIX):]), name)
        if name in names:
            out[group.index] = name
    return out


def follows_already(obj, sex: str) -> bool:
    groups = _shape_groups(obj, sex)
    return bool(groups) and any(e.group in groups and e.weight > 1.0 / STEPS
                                for _key, mesh in _each_lod(obj) for v in mesh.vertices for e in v.groups)


# ---- the skeleton ------------------------------------------------------------------------

@contextmanager
def _selection_kept(context):
    """Working on the skeleton selects it: put the user's selection back, so that pressing a button
    again works on the same things."""
    view_layer = context.view_layer
    active, selected = view_layer.objects.active, list(context.selected_objects)
    try:
        yield
    finally:
        for obj in list(context.selected_objects):
            obj.select_set(False)
        for obj in selected:
            obj.select_set(True)
        view_layer.objects.active = active


def _add_bones(context, arm, sex: str) -> int:
    """Add the SCALE_ bones whose animated bone this skeleton has. Returns how many."""
    have = arm.data.bones
    wanted = {name for base, (scales, _field) in data()[sex].items() if base in have
              for name in scales if name not in have}
    if not wanted:
        return 0
    hidden, hidden_viewport = arm.hide_get(), arm.hide_viewport
    with _selection_kept(context):
        arm.hide_viewport = False
        arm.hide_set(False)
        context.view_layer.objects.active = arm
        added, skipped = skeletons.add_bones_from(context, arm, f"meta_base_{sex}", wanted, False)
    arm.hide_set(hidden)
    arm.hide_viewport = hidden_viewport
    for name in added:
        arm.data.bones[name][ADDED_BONE] = True
    return len(added)


def _name_groups(obj, sex: str) -> None:
    """Give weights on a body shape bone the skeleton lacked until now that bone's name."""
    arm = skeleton_of(obj)
    for index, name in _shape_groups(obj, sex).items():
        if obj.vertex_groups[index].name != name and name in arm.data.bones and name not in obj.vertex_groups:
            obj.vertex_groups[index].name = name


# ---- the weights -------------------------------------------------------------------------

def _fit(new: dict, added: dict, name_of) -> None:
    """A game vertex holds 8 bones. While there are more, fold the smallest share of an animated
    bone and its SCALE_ bones into the largest of them: a vertex with no room to spare follows
    the sliders wholly or not at all, whichever is nearer."""
    families: dict = {}
    for scale, (base, _moved) in added.items():
        families.setdefault(base, [base]).append(scale)

    def order(group):
        return round(new.get(group, 0.0) * STEPS), name_of(group)
    while sum(w > 0.0 for w in new.values()) > MAX_INFLUENCES:
        options = []
        for family in families.values():
            live = [g for g in family if new.get(g, 0.0) > 0.0]
            if len(live) > 1:
                small = min(live, key=order)
                options.append((order(small), small, max((g for g in live if g != small), key=order)))
        if not options:
            return
        _order, small, large = min(options)
        new[large] += new[small]
        new[small] = 0.0


def _weights(obj, arm) -> list:
    """[{group index: weight}] of the bone groups of each vertex of the active mesh."""
    bones = {g.index for g in obj.vertex_groups if _is_bone_group(g.name, arm)}
    return [{e.group: e.weight for e in v.groups if e.group in bones and e.weight > 0.0} for v in obj.data.vertices]


def _driven(obj, mesh, key: str) -> np.ndarray:
    """Vertices the cloth simulation moves: their exported blend data is not bone weights."""
    if is_sim(obj):
        return np.zeros(len(mesh.vertices), dtype=bool)
    driven = _cloth_vertices(obj, mesh)
    mask = rdr_cloth_driven_vertex_mask(mesh, obj, key)
    return driven if mask is None else driven | mask


def _keep_stored(obj, mesh, key: str, driven: np.ndarray):
    """For a mesh with cloth vertices that exports its imported weights: a check to run after our
    edits. When only cloth vertices changed (posing), the fingerprint is taken again, as import
    does, so this does not count as a weight edit."""
    if not driven.any() or rdr_stored_weights_state(mesh, obj, key) != "match":
        return lambda changed_bones: None

    def retake(changed_bones: bool):
        if not changed_bones:
            obj[f"{STORED_WEIGHTS_SIGNATURE_PROP}_{key}"] = vertex_weights_signature(mesh)
    return retake


def apply_to(obj, sex: str, strength: float = 1.0, cloth_too: bool = False) -> tuple[int, int]:
    """Weight every level of detail. cloth_too: its cloth simulation is weighted too, so give the
    cloth vertices the same for posing. Returns (vertices changed, cloth vertices left alone)
    of the highest level."""
    arm = skeleton_of(obj)
    fields = data()[sex]
    to_arm = np.array(arm.matrix_world.inverted() @ obj.matrix_world)
    report = None
    for key, mesh in _each_lod(obj):
        n = len(mesh.vertices)
        if not n:
            continue
        for base, (scales, _field) in fields.items():
            if base in obj.vertex_groups:
                for name in scales:
                    if name in arm.data.bones and name not in obj.vertex_groups:
                        obj.vertex_groups.new(name=name)
        co = np.empty(n * 3, dtype=np.float32)
        mesh.vertices.foreach_get("co", co)
        points = co.reshape((n, 3)) @ to_arm[:3, :3].T + to_arm[:3, 3]
        driven = _driven(obj, mesh, key)
        retake = _keep_stored(obj, mesh, key, driven)
        skip = np.zeros(n, dtype=bool) if cloth_too else driven
        weights = _weights(obj, arm)
        added: list = [{} for _ in range(n)]          # vertex -> {scale group: (base group, steps)}
        for base, (scales, field) in fields.items():
            group = obj.vertex_groups.get(base)
            if group is None:
                continue
            verts = [i for i in range(n) if group.index in weights[i] and not skip[i]]
            if not verts:
                continue
            here = [(b, obj.vertex_groups[name].index) for b, name in enumerate(scales)
                    if name in obj.vertex_groups]
            shares = field(points[verts]) * strength
            for row, i in enumerate(verts):
                # in the game's own steps of weight, so that a second run lands on the same ones
                have = round(weights[i][group.index] * STEPS)
                free = have
                for b, scale in here:
                    moved = min(int(shares[row, b] * have + 0.5), free)
                    if moved > 0:
                        added[i][scale] = (group.index, moved)
                        free -= moved
        values: dict = {}
        changed = 0
        bones_changed = False      # of vertices that export from their vertex groups
        for i in range(n):
            if not added[i]:
                continue
            new = dict(weights[i])
            for scale, (base, moved) in added[i].items():
                new[scale] = moved / STEPS
                new[base] -= moved / STEPS
            # no slivers left behind: each would take up one of the vertex's bones
            for base in {b for b, _moved in added[i].values()}:
                if new[base] < 0.5 / STEPS:
                    children = [s for s, (b, _moved) in added[i].items() if b == base]
                    new[max(children, key=new.get)] += new[base]
                    new[base] = 0.0
            if not driven[i]:      # cloth vertices are only posed with these, export never writes them
                _fit(new, added[i], lambda g: obj.vertex_groups[g].name)
            different = {g: max(w, 0.0) for g, w in new.items() if w != weights[i].get(g, 0.0)}
            if different:
                changed += 1
                bones_changed = bones_changed or not driven[i]
                for group, weight in different.items():
                    values.setdefault(group, {})[i] = weight
        for group, wanted in values.items():
            _write(obj.vertex_groups[group], wanted)
        for base, (scales, _field) in fields.items():      # groups that got nothing
            for name in scales:
                group = obj.vertex_groups.get(name)
                if group is not None and not any(e.group == group.index for v in mesh.vertices for e in v.groups):
                    obj.vertex_groups.remove(group)
        if changed:
            mesh[MARK] = 1
            retake(bones_changed)
            if not driven.any() and not is_sim(obj):
                _forget_old_weights(obj, key)
        mesh.update()
        if report is None or key == "high":
            report = (changed, int(skip.sum()))
    obj.data.update_tag()
    return report or (0, 0)


def remove_from(obj) -> bool:
    """Give the added weights back to the animated bones. True if there were any."""
    arm = skeleton_of(obj)
    families: dict = {}      # of both bodies: it may have been added as either
    for bases in data().values():
        for base, (scales, _field) in bases.items():
            families.setdefault(base, set()).update(scales)
    found = False
    for key, mesh in _each_lod(obj):
        if not mesh.get(MARK):
            continue
        found = True
        driven = _driven(obj, mesh, key)
        retake = _keep_stored(obj, mesh, key, driven)
        weights = _weights(obj, arm)
        values: dict = {}
        bones_changed = False
        for base, scales in families.items():
            group = obj.vertex_groups.get(base)
            children = [obj.vertex_groups[name].index for name in scales if name in obj.vertex_groups]
            if group is None or not children:
                continue
            for i, w in enumerate(weights):
                back = sum(w.get(c, 0.0) for c in children)
                if back > 0.0:
                    values.setdefault(group.index, {})[i] = w.get(group.index, 0.0) + back
                    bones_changed = bones_changed or not driven[i]
        for group, wanted in values.items():
            _write(obj.vertex_groups[group], wanted)
        for scales in families.values():
            for name in scales:
                group = obj.vertex_groups.get(name)
                if group is not None:
                    obj.vertex_groups.remove(group)
        del mesh[MARK]
        retake(bones_changed)
        if not driven.any() and not is_sim(obj):
            _forget_old_weights(obj, key)
        mesh.update()
    obj.data.update_tag()
    return found


def _drop_unused_bones(context, arm) -> None:
    """Take the bones the button added off a skeleton nothing is weighted to any more."""
    added = [b.name for b in arm.data.bones if b.get(ADDED_BONE)]
    if not added:
        return
    for obj in bpy.data.objects:
        if obj.type == "MESH" and skeleton_of(obj) == arm:
            for _key, mesh in _each_lod(obj):
                if any(name in obj.vertex_groups for name in added):
                    return
    hidden = arm.hide_get()
    with _selection_kept(context):
        arm.hide_set(False)
        context.view_layer.objects.active = arm
        bpy.ops.object.mode_set(mode="EDIT")
        try:
            edit = arm.data.edit_bones
            for name in sorted(added, key=lambda n: -len(edit[n].parent_recursive)):
                if not edit[name].children:
                    edit.remove(edit[name])
        finally:
            bpy.ops.object.mode_set(mode="OBJECT")
    arm.hide_set(hidden)


def _repose(arms) -> None:
    """Sliders that are already set reach the new bones at once."""
    for arm in arms:
        if len(arm.sz_rdr_expr.values) and arm.sz_rdr_expr.live:
            expressions.apply(arm)


# ---- UI ----------------------------------------------------------------------------------

class SOLLUMZ_OT_rdr_body_shape_add(Operator):
    bl_idname = "sollumz.rdr_body_shape_add"
    bl_label = "Add Body Shape Weights"
    bl_description = ("Make the selected clothing follow the body sliders, the way the game's own clothes do. "
                      "Animation is unchanged, and the new weights are exported")
    bl_options = {"REGISTER", "UNDO"}

    sex: EnumProperty(name="Body", default="AUTO",
                      items=(("AUTO", "From the Name", "Female for _fr / _fs items, male otherwise"),
                             ("male", "Male", ""), ("female", "Female", "")))
    strength: FloatProperty(name="How Much", min=0.05, max=1.0, default=1.0, subtype="FACTOR",
                            description="Lower it if an outer layer lets an inner one poke through")

    def execute(self, context):
        if context.object is not None and context.object.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")
        meshes = targets(context)
        if not meshes:
            self.report({"ERROR"}, "Select the clothing first (meshes on a skeleton, or the skeleton itself)")
            return {"CANCELLED"}
        sims = cloth_sims(context, meshes)
        driven_by_sim = {obj for driven in sims.values() for obj in driven}
        items = vertices = cloth = already = simulations = 0
        arms = set()
        for obj in [*meshes, *sims]:
            arm = skeleton_of(obj)
            sex = sex_of(obj, arm) if self.sex == "AUTO" else self.sex
            # our own weights are worked out afresh, so How Much can be changed
            redo = remove_from(obj)
            if not redo and follows_already(obj, sex):
                _add_bones(context, arm, sex)
                _name_groups(obj, sex)
                arms.add(arm)
                already += not is_sim(obj)
                continue
            _add_bones(context, arm, sex)
            changed, left = apply_to(obj, sex, self.strength, obj in driven_by_sim)
            cloth += left
            if changed:
                arms.add(arm)
                if is_sim(obj):
                    simulations += 1
                else:
                    items += 1
                    vertices += changed
        _repose(arms)
        parts = []
        if items or simulations:
            parts.append(f"Body shape weights added to {items} item{'s' if items != 1 else ''} "
                         f"({vertices:,} vertices)" + (" and their cloth physics" if simulations else ""))
        if already:
            parts.append(f"{already} already had them")
        if cloth:
            parts.append(f"{cloth:,} cloth vertices left as they were: import the item with its .yld "
                         f"to include them")
        if not items and not simulations and not already:
            self.report({"WARNING"}, "Nothing to add: the selection is not weighted to body bones")
            return {"CANCELLED"}
        self.report({"WARNING"} if cloth else {"INFO"}, ". ".join(parts))
        return {"FINISHED"}


class SOLLUMZ_OT_rdr_body_shape_remove(Operator):
    bl_idname = "sollumz.rdr_body_shape_remove"
    bl_label = "Remove"
    bl_description = "Take the added body shape weights off the selected clothing again"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        if context.object is not None and context.object.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")
        items = 0
        arms = set()
        meshes = targets(context)
        for obj in [*meshes, *cloth_sims(context, meshes)]:
            if remove_from(obj):
                items += not is_sim(obj)
                arms.add(skeleton_of(obj))
        if not arms:
            self.report({"WARNING"}, "The selection has no weights this button added")
            return {"CANCELLED"}
        for arm in arms:
            _drop_unused_bones(context, arm)
        _repose(arms)
        self.report({"INFO"}, f"Body shape weights removed from {items} item{'s' if items != 1 else ''}")
        return {"FINISHED"}


class SOLLUMZ_PT_rdr_body_shape(Panel):
    bl_idname = "SOLLUMZ_PT_rdr_body_shape"
    bl_label = "Body Shape Weights"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_options = {"DEFAULT_CLOSED"}
    bl_parent_id = "SOLLUMZ_PT_rdr_expressions"

    def draw(self, context):
        layout = self.layout
        col = layout.column(align=True)
        col.label(text="For clothes the body sliders skip:")
        col.label(text="select them, then add.")
        row = layout.row(align=True)
        row.operator(SOLLUMZ_OT_rdr_body_shape_add.bl_idname, text="Add", icon="ADD")
        row.operator(SOLLUMZ_OT_rdr_body_shape_remove.bl_idname, icon="TRASH")

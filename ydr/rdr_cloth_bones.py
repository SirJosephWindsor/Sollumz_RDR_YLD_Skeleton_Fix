"""Editing which bones the RDR2 cloth simulation follows.

The simulation is itself skinned (Controller/BoneWeightsInds, up to 8 bones per point): pinned
points move with these bones, and the free points hang from them. In Blender each bone is a vertex
group of the physics grid. The groups are made from the game's own values the first time, and the
.ydd export writes the .yld's skinning from them when they differ (see rdr_cloth_sim_build.SKIN).
"""
from typing import Optional

import bmesh
import bpy
from bpy.props import FloatProperty, StringProperty
from bpy.types import Operator

from . import rdr_cloth_sim_build as build
from .rdr_cloth_binding import find_cloth_sim_for_drawable

_MOST_LISTED = 24


def sim_of(obj) -> Optional[bpy.types.Object]:
    """The cloth grid belonging to the object: itself, or its item's."""
    from .rdr_cloth_tools import drawable_of

    if obj is None:
        return None
    if obj.get("sz_rdr_cloth_sim"):
        return obj
    drawable = drawable_of(obj)
    return find_cloth_sim_for_drawable(drawable) if drawable is not None else None


def _bone_names(armature) -> dict:
    return {int(b.bone_properties.tag): b.name for b in armature.data.bones} if armature else {}


def bone_groups(sim) -> list:
    """The grid's vertex groups that stand for bones."""
    armature = build.item_armature(sim)
    names = set(armature.data.bones.keys()) if armature else set()
    return [g for g in sim.vertex_groups
            if g.name in names or (g.name.startswith("BONE.#") and g.name[6:].isdecimal())]


def load_game_groups(sim) -> int:
    """(Re)make the grid's bone groups from the .yld it came from. Returns the number of bones.
    Raises ValueError."""
    ctrl = build.template_controller(sim)
    if ctrl is None:
        raise ValueError("The cloth's .yld data is not available: import the item with its .yld.xml")
    old = build.OldSim(ctrl)
    if len(sim.data.vertices) != old.n:
        raise ValueError("The grid has other points than the game's cloth: use Sim Weights From Mesh")
    weights = old.skin_by_tag()
    names = _bone_names(build.item_armature(sim))
    for group in bone_groups(sim):
        sim.vertex_groups.remove(group)
    count = 0
    for column, tag in enumerate(old.bone_ids):
        if not weights[:, column].any():
            continue
        group = sim.vertex_groups.new(name=names.get(tag, f"BONE.#{tag}"))
        for point in range(old.n):
            if weights[point, column] > 0:
                group.add((point,), float(weights[point, column]), "REPLACE")
        count += 1
    return count


class _Grid:
    """Object mode on the grid for the length of an edit, then back."""

    def __init__(self, context, sim):
        self.context, self.sim = context, sim

    def __enter__(self):
        active = self.context.view_layer.objects.active
        self.mode = active.mode if active is not None else "OBJECT"
        if self.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")
        self.active = active
        return self.sim

    def __exit__(self, *_):
        if self.mode != "OBJECT" and self.active is not None:
            self.context.view_layer.objects.active = self.active
            bpy.ops.object.mode_set(mode=self.mode)


def _show(context, sim, mode: str):
    if context.view_layer.objects.active is not None and context.view_layer.objects.active.mode != "OBJECT":
        bpy.ops.object.mode_set(mode="OBJECT")
    for obj in context.view_layer.objects:
        obj.select_set(False)
    sim.hide_viewport = False
    sim.hide_set(False)
    if not sim.visible_get():
        raise ValueError(f"'{sim.name}' is in a hidden collection: turn the collection on")
    sim.select_set(True)
    sim.show_in_front = True
    context.view_layer.objects.active = sim
    bpy.ops.object.mode_set(mode=mode)


class _Operator:
    @classmethod
    def poll(cls, context):
        return sim_of(context.active_object) is not None


class SOLLUMZ_OT_rdr_cloth_bones_start(_Operator, Operator):
    bl_idname = "sollumz.rdr_cloth_bones_start"
    bl_label = "Edit Which Bones It Follows"
    bl_description = ("Show the bones each point of the physics grid follows, as they are in the game, "
                      "and select points to give them another bone")
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        sim = sim_of(context.active_object)
        try:
            if context.object is not None and context.object.mode != "OBJECT":
                bpy.ops.object.mode_set(mode="OBJECT")
            if not bone_groups(sim):
                load_game_groups(sim)
            _show(context, sim, "EDIT")
        except ValueError as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        context.tool_settings.mesh_select_mode = (True, False, False)
        self.report({"INFO"}, "Select grid points, pick a bone and press Assign")
        return {"FINISHED"}


class SOLLUMZ_OT_rdr_cloth_bones_pick(_Operator, Operator):
    bl_idname = "sollumz.rdr_cloth_bones_pick"
    bl_label = "Show Bone"
    bl_description = "Select the grid points that follow this bone"
    bl_options = {"REGISTER", "UNDO"}

    bone: StringProperty()

    def execute(self, context):
        sim = sim_of(context.active_object)
        group = sim.vertex_groups.get(self.bone)
        if group is None:
            return {"CANCELLED"}
        sim.vertex_groups.active_index = group.index
        sim.sz_rdr_cloth_bone = self.bone
        if sim.mode == "EDIT":
            bm = bmesh.from_edit_mesh(sim.data)
            layer = bm.verts.layers.deform.verify()
            for items in (bm.verts, bm.edges, bm.faces):
                for element in items:
                    element.select = False
            for v in bm.verts:
                v.select = v[layer].get(group.index, 0.0) > 0
            bm.select_mode = {"VERT"}
            bm.select_flush_mode()
            bmesh.update_edit_mesh(sim.data)
        return {"FINISHED"}


class SOLLUMZ_OT_rdr_cloth_bones_assign(_Operator, Operator):
    bl_idname = "sollumz.rdr_cloth_bones_assign"
    bl_label = "Assign To Selected Points"
    bl_description = ("Make the selected grid points follow the bone by this much; the rest of each point "
                      "stays shared between the bones it already follows")
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        sim = sim_of(context.active_object)
        if sim.mode != "EDIT":
            self.report({"ERROR"}, "Select points on the grid in Edit Mode first")
            return {"CANCELLED"}
        name = sim.sz_rdr_cloth_bone
        armature = build.item_armature(sim)
        if not name or (sim.vertex_groups.get(name) is None and (armature is None or name not in armature.data.bones)):
            self.report({"ERROR"}, "Pick a bone first")
            return {"CANCELLED"}
        amount = context.scene.sz_rdr_cloth_bone_amount
        group = sim.vertex_groups.get(name) or sim.vertex_groups.new(name=name)
        bones = [g.index for g in bone_groups(sim)]
        bm = bmesh.from_edit_mesh(sim.data)
        layer = bm.verts.layers.deform.verify()
        chosen = [v for v in bm.verts if v.select]
        if not chosen:
            self.report({"WARNING"}, "Select some grid points first")
            return {"CANCELLED"}
        most = 0
        for v in chosen:
            weights = v[layer]
            others = {i: weights[i] for i in bones if i != group.index and weights.get(i, 0.0) > 0}
            total = sum(others.values())
            share = amount if others else 1.0       # a point has to follow something
            for i in bones:
                if i in weights and i != group.index:
                    del weights[i]
            for i, weight in others.items():
                if share < 1.0:
                    weights[i] = weight / total * (1.0 - share)
            if share > 0:
                weights[group.index] = share
            elif group.index in weights:
                del weights[group.index]
            most = max(most, sum(1 for i in bones if weights.get(i, 0.0) > 0))
        bmesh.update_edit_mesh(sim.data)
        if most > build.MAX_SKIN_BONES:
            self.report({"WARNING"}, f"Some points follow {most} bones: only the {build.MAX_SKIN_BONES} "
                                     f"strongest are exported")
        else:
            self.report({"INFO"}, f"{len(chosen)} point(s) follow '{name}' by {round(amount * 100)}%")
        return {"FINISHED"}


class SOLLUMZ_OT_rdr_cloth_bones_paint(_Operator, Operator):
    bl_idname = "sollumz.rdr_cloth_bones_paint"
    bl_label = "Paint"
    bl_description = ("Weight paint the picked bone on the physics grid. Each point's bones are scaled to add "
                      "up to 100% when exported")
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        sim = sim_of(context.active_object)
        group = sim.vertex_groups.get(sim.sz_rdr_cloth_bone)
        if group is None:
            armature = build.item_armature(sim)
            if armature is None or sim.sz_rdr_cloth_bone not in armature.data.bones:
                self.report({"ERROR"}, "Pick a bone first")
                return {"CANCELLED"}
        try:
            if context.object is not None and context.object.mode != "OBJECT":
                bpy.ops.object.mode_set(mode="OBJECT")
            if group is None:
                group = sim.vertex_groups.new(name=sim.sz_rdr_cloth_bone)
            sim.vertex_groups.active_index = group.index
            _show(context, sim, "WEIGHT_PAINT")
        except ValueError as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        return {"FINISHED"}


class SOLLUMZ_OT_rdr_cloth_bones_reset(_Operator, Operator):
    bl_idname = "sollumz.rdr_cloth_bones_reset"
    bl_label = "Reset To The Game's"
    bl_description = "Put back the bones every grid point follows in the .yld the item came with"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        sim = sim_of(context.active_object)
        try:
            with _Grid(context, sim):
                count = load_game_groups(sim)
        except ValueError as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        self.report({"INFO"}, f"The grid follows the game's {count} bone(s) again")
        return {"FINISHED"}


def _selected_share(sim) -> list:
    """[(bone, share)] of the selected points together, strongest first."""
    bm = bmesh.from_edit_mesh(sim.data)
    layer = bm.verts.layers.deform.active
    if layer is None:
        return []
    bones = {g.index: g.name for g in bone_groups(sim)}
    sums, points = {}, 0
    for v in bm.verts:
        if not v.select:
            continue
        own = {i: w for i, w in v[layer].items() if i in bones and w > 0}
        total = sum(own.values())
        if total <= 0:
            continue
        points += 1
        for i, w in own.items():
            sums[i] = sums.get(i, 0.0) + w / total
    return sorted(((bones[i], s / points) for i, s in sums.items()), key=lambda x: -x[1]) if points else []


def draw(layout, context, sim):
    box = layout.box()
    box.label(text="Bones the grid follows", icon="BONE_DATA")
    groups = bone_groups(sim)
    if not groups:
        box.operator(SOLLUMZ_OT_rdr_cloth_bones_start.bl_idname, icon="VIEWZOOM")
        return
    if sim.mode == "OBJECT":
        box.operator(SOLLUMZ_OT_rdr_cloth_bones_start.bl_idname, icon="EDITMODE_HLT")
    grid = box.grid_flow(columns=2, align=True, even_columns=True)
    for group in groups[:_MOST_LISTED]:
        grid.operator(SOLLUMZ_OT_rdr_cloth_bones_pick.bl_idname, text=group.name.removeprefix("BONE."),
                      depress=group.name == sim.sz_rdr_cloth_bone).bone = group.name
    if len(groups) > _MOST_LISTED:
        box.label(text=f"... and {len(groups) - _MOST_LISTED} more (see Vertex Groups)")
    if any(g.name.startswith("BONE.#") for g in groups):
        box.label(text="# = a bone this skeleton does not have")
    armature = build.item_armature(sim)
    col = box.column(align=True)
    if armature is not None:
        col.prop_search(sim, "sz_rdr_cloth_bone", armature.data, "bones", text="Bone")
    else:
        col.label(text="No skeleton: only the bones above can be picked")
    col.prop(context.scene, "sz_rdr_cloth_bone_amount", slider=True)
    col.operator(SOLLUMZ_OT_rdr_cloth_bones_assign.bl_idname, icon="CHECKMARK")
    if sim.mode == "EDIT":
        share = _selected_share(sim)
        if share:
            info = box.column(align=True)
            info.label(text="Selected points follow:")
            for name, part in share[:6]:
                info.label(text=f"{round(part * 100)}%  {name.removeprefix('BONE.')}")
    row = box.row(align=True)
    row.operator(SOLLUMZ_OT_rdr_cloth_bones_paint.bl_idname, icon="BRUSH_DATA")
    row.operator(SOLLUMZ_OT_rdr_cloth_bones_reset.bl_idname, text="Reset", icon="LOOP_BACK")


def register():
    bpy.types.Object.sz_rdr_cloth_bone = StringProperty(
        name="Bone", description="The bone the selected grid points are given")
    bpy.types.Scene.sz_rdr_cloth_bone_amount = FloatProperty(
        name="Amount", description="How much the selected points follow the bone", default=1.0, min=0.0, max=1.0)


def unregister():
    del bpy.types.Scene.sz_rdr_cloth_bone_amount
    del bpy.types.Object.sz_rdr_cloth_bone

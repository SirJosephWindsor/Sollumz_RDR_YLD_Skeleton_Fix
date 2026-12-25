"""Wear It Like In Game: pose the armature the way the game fits what is on it (rdr_fit).

The switch is on the armature (sz_rdr_fit) and its buttons are in the RDR2 Outfit Loader panel.
What is worn is every drawable on the armature that is shown: hide the hat and switch again, or
press Refit. Only the pose changes, so exports are not touched. The expression sliders keep
working on top (rdr_expressions_ui.apply calls refit).
"""

import json

import bpy
from mathutils import Matrix, Quaternion, Vector
from bpy.props import BoolProperty, StringProperty
from bpy.types import Operator, PropertyGroup

from .. import logger
from ..sollumz_properties import SollumType
from . import rdr_expressions as rx
from . import rdr_fit
from .rdr_expressions_ui import _basis, _bones_by_tag, guess_set, target_armature, values_of


def worn_names(arm) -> list:
    """The drawables on the armature that are shown, in name order."""
    out = []
    for child in arm.children:
        if child.sollum_type != SollumType.DRAWABLE:
            continue
        meshes = [o for o in child.children_recursive if o.type == "MESH" and not o.get("sz_rdr_cloth_sim")]
        if any(not o.hide_get() for o in meshes if o.name in bpy.context.view_layer.objects):
            out.append(child.name.split(".")[0].lower())
    if not out and arm.sollum_type == SollumType.DRAWABLE:
        out.append(arm.name.split(".")[0].lower())
    return sorted(out)


def rig_of(arm) -> dict:
    """{bone tag: rdr_fit.Bone} of the armature at rest."""
    by_tag = _bones_by_tag(arm)
    tag_of = {pb.name: tag for tag, pb in by_tag.items()}
    rig = {}
    for tag, pb in by_tag.items():
        bone = pb.bone
        local = bone.parent.matrix_local.inverted() @ bone.matrix_local if bone.parent else bone.matrix_local
        position, rotation, _ = local.decompose()
        place, facing, _ = bone.matrix_local.decompose()
        rig[tag] = rdr_fit.Bone(tag_of.get(bone.parent.name) if bone.parent else None,
                                (*position, 0.0), (rotation.x, rotation.y, rotation.z, rotation.w),
                                (*place, 0.0), (facing.x, facing.y, facing.z, facing.w))
    return rig


def _slider_offsets(arm) -> dict:
    settings = arm.sz_rdr_expr
    if not settings.values or not settings.live:
        return {}
    return rx.offsets(settings.expression_set, values_of(settings))


def refit(arm) -> int:
    """Put the sliders' pose and the clothes' fit on the bones. Returns how many the fit moves."""
    fit = arm.sz_rdr_fit
    sliders = _slider_offsets(arm)
    by_tag = _bones_by_tag(arm)
    found = {}
    names = worn_names(arm) if fit.on else []
    if names:
        settings = arm.sz_rdr_expr
        female = guess_set(arm) == "female" or any("_fr" in n or "_fs" in n for n in names)
        online = arm.name.lower().startswith("mp_") or all(n.startswith("mp_") for n in names)
        found = rdr_fit.changes(names, rig_of(arm), values_of(settings) if settings.values else {},
                                female, online)
    try:
        before = json.loads(fit.posed or "{}")
    except ValueError:
        before = {}
    posed = {}
    for tag, pb in by_tag.items():
        change = found.get(tag)
        if change is None and pb.name not in before:
            continue
        basis = _basis(pb.bone, sliders[tag]) if tag in sliders else Matrix.Identity(4)
        if change is not None:
            move, turn, grow = change
            bone = pb.bone
            rest = bone.parent.matrix_local.inverted() @ bone.matrix_local if bone.parent else bone.matrix_local
            position, rotation, _ = rest.decompose()
            clean = Matrix.Translation(position) @ rotation.to_matrix().to_4x4()
            now_at, now_turned, now_grown = (clean @ basis).decompose()
            turned = now_turned @ Quaternion((turn[3], turn[0], turn[1], turn[2]))
            grown = Vector(max(0.001, now_grown[i] * grow[i]) for i in range(3))
            basis = clean.inverted() @ Matrix.LocRotScale(now_at + Vector(move), turned, grown)
            posed[pb.name] = tag
        pb.matrix_basis = basis
    fit.posed = json.dumps(posed)
    fit.worn = ", ".join(names)
    return len(posed)


class RDRFit(PropertyGroup):
    on: BoolProperty()
    posed: StringProperty()
    worn: StringProperty()


class SOLLUMZ_OT_rdr_fit(Operator):
    bl_idname = "sollumz.rdr_fit"
    bl_label = "Wear It Like In Game"
    bl_description = ("Sit every shown item the way the game does: each hat at its own height and tilt, the "
                      "hair pressed flat under it, coats and belts fitted. Only the pose changes, so exports "
                      "stay as they are. Run again after showing or hiding items")
    bl_options = {"REGISTER", "UNDO"}

    on: BoolProperty(default=True, options={"SKIP_SAVE"})

    @classmethod
    def poll(cls, context):
        return target_armature(context) is not None

    def execute(self, context):
        arm = target_armature(context)
        arm.sz_rdr_fit.on = self.on
        try:
            moved = refit(arm)
        except (OSError, KeyError, ValueError) as e:
            self.report({"ERROR"}, f"Wear It Like In Game: {e}")
            return {"CANCELLED"}
        if not self.on:
            self.report({"INFO"}, "Back to the pose without the game's fit")
            return {"FINISHED"}
        logger.info(f"Game fit for {arm.sz_rdr_fit.worn}: {moved} bones")
        if not moved:
            self.report({"INFO"}, "The game moves nothing for what is worn here")
        else:
            self.report({"INFO"}, f"Fitted like in game: {moved} bones moved")
        return {"FINISHED"}


def draw(layout, context):
    """The buttons, for the outfit loader's panel."""
    arm = target_armature(context)
    row = layout.row(align=True)
    row.operator(SOLLUMZ_OT_rdr_fit.bl_idname, icon="MOD_ARMATURE",
                 text="Refit" if arm is not None and arm.sz_rdr_fit.on else "Wear It Like In Game").on = True
    if arm is not None and arm.sz_rdr_fit.on:
        row.operator(SOLLUMZ_OT_rdr_fit.bl_idname, text="", icon="X").on = False


def register():
    bpy.types.Object.sz_rdr_fit = bpy.props.PointerProperty(type=RDRFit)


def unregister():
    del bpy.types.Object.sz_rdr_fit

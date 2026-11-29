"""Retarget an animation from any armature (Mixamo, GTA V, Rigify, another RDR2 ped...) onto
an RDR2 ped skeleton, baked into a new Action on the RDR2 armature.

How: every mapped RDR2 bone takes the source bone's rotation in world space, measured from
each skeleton's own rest pose (so the rest poses do not have to be identical):

    target(f) = F * (source(f) * source_rest^-1) * F^-1 * A * target_rest

F turns the source character's facing onto the target's (both measured from the thighs), so a
Mixamo character facing -Y drives an RDR2 ped facing the other way correctly. A lines the
target's rest bone up with the source's rest bone for the arms and fingers, where a T-pose
source and an A-pose target differ. Spine and neck chains of different lengths: the mapped
bones get the source's world rotation, the RDR2 bones in between stay at rest.
The source's hip movement is scaled by the hip-height ratio and put on SKEL_ROOT, where the
game's own animations have it; its travel can be kept, removed (in place) or turned into
root motion (the mover).
"""

import math
import re

import bpy
from bpy.types import Operator
from mathutils import Matrix, Quaternion, Vector

from .. import logger

# RDR2 bone -> source bone names, per preset (first one found wins)
_SIDES = (("L", "Left", "l", ".L", "_L"), ("R", "Right", "r", ".R", "_R"))


def _mixamo():
    m = {
        "SKEL_Pelvis": ["Hips"], "SKEL_Spine_Root": ["Hips"],
        "SKEL_Spine0": ["Spine"], "SKEL_Spine3": ["Spine1"], "SKEL_Spine6": ["Spine2"],
        "SKEL_Neck0": ["Neck"], "SKEL_Head": ["Head"],
    }
    for s, side, *_ in _SIDES:
        m.update({
            f"SKEL_{s}_Clavicle": [f"{side}Shoulder"], f"SKEL_{s}_UpperArm": [f"{side}Arm"],
            f"SKEL_{s}_Forearm": [f"{side}ForeArm"], f"SKEL_{s}_Hand": [f"{side}Hand"],
            f"SKEL_{s}_Thigh": [f"{side}UpLeg"], f"SKEL_{s}_Calf": [f"{side}Leg"],
            f"SKEL_{s}_Foot": [f"{side}Foot"], f"SKEL_{s}_Toe0": [f"{side}ToeBase"],
        })
        for finger, name in enumerate(("Thumb", "Index", "Middle", "Ring", "Pinky")):
            for joint in range(3):
                m[f"SKEL_{s}_Finger{finger}{joint}"] = [f"{side}Hand{name}{joint + 1}"]
    return m


def _gta5():
    m = {"SKEL_ROOT": ["SKEL_ROOT"], "SKEL_Pelvis": ["SKEL_Pelvis"], "SKEL_Spine_Root": ["SKEL_Spine_Root"],
         "SKEL_Spine0": ["SKEL_Spine0"], "SKEL_Spine2": ["SKEL_Spine1"], "SKEL_Spine4": ["SKEL_Spine2"],
         "SKEL_Spine6": ["SKEL_Spine3"], "SKEL_Neck0": ["SKEL_Neck_1"], "SKEL_Head": ["SKEL_Head"]}
    for s, *_ in _SIDES:
        for b in ("Clavicle", "UpperArm", "Forearm", "Hand", "Thigh", "Calf", "Foot", "Toe0"):
            m[f"SKEL_{s}_{b}"] = [f"SKEL_{s}_{b}"]
        for finger in range(5):
            for joint in range(3):
                m[f"SKEL_{s}_Finger{finger}{joint}"] = [f"SKEL_{s}_Finger{finger}{joint}"]
    return m


def _rigify():
    m = {"SKEL_Pelvis": ["spine", "hips"], "SKEL_Spine_Root": ["spine", "hips"], "SKEL_Spine0": ["spine.001"],
         "SKEL_Spine3": ["spine.002"], "SKEL_Spine6": ["spine.003"], "SKEL_Neck0": ["spine.004", "neck"],
         "SKEL_Head": ["spine.006", "head"]}
    for s, _, _, dot, _ in _SIDES:
        m.update({
            f"SKEL_{s}_Clavicle": [f"shoulder{dot}"], f"SKEL_{s}_UpperArm": [f"upper_arm{dot}"],
            f"SKEL_{s}_Forearm": [f"forearm{dot}"], f"SKEL_{s}_Hand": [f"hand{dot}"],
            f"SKEL_{s}_Thigh": [f"thigh{dot}"], f"SKEL_{s}_Calf": [f"shin{dot}"],
            f"SKEL_{s}_Foot": [f"foot{dot}"], f"SKEL_{s}_Toe0": [f"toe{dot}"],
        })
        for finger, name in enumerate(("thumb", "f_index", "f_middle", "f_ring", "f_pinky")):
            for joint in range(3):
                m[f"SKEL_{s}_Finger{finger}{joint}"] = [f"{name}.{joint + 1:02d}{dot}"]
    return m


def _rdr():
    return {}   # same bone names: matched one to one


PRESETS = {"AUTO": None, "MIXAMO": _mixamo, "GTA5": _gta5, "RIGIFY": _rigify, "RDR2": _rdr}
ARM_WORDS = ("Clavicle", "UpperArm", "Forearm", "Hand", "Finger")


def _strip(name: str) -> str:
    """Compare names without rig prefixes: 'mixamorig:LeftArm', 'DEF-upper_arm.L', 'Bip01 L UpperArm'."""
    name = name.split(":")[-1]
    return re.sub(r"^(DEF-|ORG-|MCH-)", "", name)


def build_map(source: bpy.types.Object, target: bpy.types.Object, preset: str) -> dict:
    """RDR2 bone name -> source bone name."""
    src_names = {_strip(b.name): b.name for b in source.data.bones}
    src_lower = {k.lower(): v for k, v in src_names.items()}
    tgt_names = [b.name for b in target.data.bones]
    if preset == "AUTO":
        found = {}
        for key, table in (("MIXAMO", _mixamo()), ("RIGIFY", _rigify()), ("GTA5", _gta5())):
            mapping = _apply(table, src_names, src_lower, tgt_names)
            if len(mapping) > len(found):
                found = mapping
        same = {n: src_names[n] for n in tgt_names if n in src_names}
        return same if len(same) > len(found) else found
    if preset == "RDR2":
        return {n: src_names[n] for n in tgt_names if n in src_names}
    return _apply(PRESETS[preset](), src_names, src_lower, tgt_names)


def _apply(table, src_names, src_lower, tgt_names) -> dict:
    mapping = {}
    for tgt, candidates in table.items():
        if tgt not in tgt_names:
            continue
        for c in candidates:
            hit = src_names.get(c) or src_lower.get(c.lower())
            if hit:
                mapping[tgt] = hit
                break
    return mapping


def _rot(m: Matrix) -> Quaternion:
    return m.to_3x3().normalized().to_quaternion()


def _facing(obj: bpy.types.Object, left: str, right: str) -> Vector:
    """Horizontal forward direction of a character in its rest pose, from its thighs."""
    l = obj.matrix_world @ obj.data.bones[left].head_local
    r = obj.matrix_world @ obj.data.bones[right].head_local
    lateral = l - r
    forward = lateral.cross(Vector((0, 0, 1)))
    forward.z = 0
    return forward.normalized() if forward.length > 1e-6 else Vector((0, -1, 0))


def _depth_order(target):
    def depth(b):
        d = 0
        while b.parent:
            d += 1
            b = b.parent
        return d
    return sorted(target.data.bones, key=depth)


def retarget(context, source: bpy.types.Object, target: bpy.types.Object, mapping: dict,
             frame_start: int, frame_end: int, travel: str = "ROOT", align: str = "ARMS") -> bpy.types.Action:
    """Bake the source's motion onto the target as a new Action. Returns the Action."""
    if not mapping:
        raise ValueError("No bones of the source match the RDR2 skeleton. Pick the right bone map preset.")
    scene = context.scene
    # facing and size, from the rest poses
    src_l, src_r = mapping.get("SKEL_L_Thigh"), mapping.get("SKEL_R_Thigh")
    if src_l and src_r and "SKEL_L_Thigh" in target.data.bones and "SKEL_R_Thigh" in target.data.bones:
        f_src = _facing(source, src_l, src_r)
        f_tgt = _facing(target, "SKEL_L_Thigh", "SKEL_R_Thigh")
        # a turn about the vertical axis (rotation_difference of opposite vectors picks any axis)
        turn = math.atan2(f_tgt.y, f_tgt.x) - math.atan2(f_src.y, f_src.x)
        facing = Quaternion((0.0, 0.0, 1.0), turn)
    else:
        facing = Quaternion()
    hips_t = "SKEL_Pelvis" if "SKEL_Pelvis" in mapping else next(iter(mapping))
    hips_s = mapping[hips_t]
    src_hips_rest = source.matrix_world @ source.data.bones[hips_s].head_local
    tgt_hips_rest = target.matrix_world @ target.data.bones[hips_t].head_local
    src_floor = min((source.matrix_world @ b.head_local).z for b in source.data.bones)
    tgt_floor = min((target.matrix_world @ b.head_local).z for b in target.data.bones)
    src_height = max(src_hips_rest.z - src_floor, 1e-6)
    tgt_height = max(tgt_hips_rest.z - tgt_floor, 1e-6)
    scale = tgt_height / src_height

    tw = target.matrix_world
    tw_rot = _rot(tw)
    rest_w = {b.name: _rot(tw @ b.matrix_local) for b in target.data.bones}
    src_rest_w = {name: _rot(source.matrix_world @ source.data.bones[name].matrix_local) for name in set(mapping.values())}
    # Rest alignment: lines the target's rest bone up with the (facing-turned) source rest bone.
    # Down a chain each bone starts from its parent's alignment and adds only the swing still
    # needed, so a whole arm that is rotated at the shoulder (T-pose against A-pose) is undone
    # exactly for the forearm, hand and fingers too, not just for the upper arm.
    align_q = {}
    for b in _depth_order(target):
        tgt = b.name
        parent_q = Quaternion()
        p = b.parent
        while p is not None:
            if p.name in align_q:
                parent_q = align_q[p.name]
                break
            p = p.parent
        if tgt not in mapping:
            continue
        use = align == "ALL" or (align == "ARMS" and any(w in tgt for w in ARM_WORDS))
        if not use:
            align_q[tgt] = Quaternion()
            continue
        src = mapping[tgt]
        t_dir = parent_q @ (rest_w[tgt] @ Vector((0, 1, 0)))
        s_dir = facing @ (src_rest_w[src] @ Vector((0, 1, 0)))
        align_q[tgt] = t_dir.rotation_difference(s_dir) @ parent_q

    order = _depth_order(target)
    rel_rest = {b.name: (b.parent.matrix_local.inverted() @ b.matrix_local) if b.parent else b.matrix_local.copy()
                for b in target.data.bones}
    root_name = "SKEL_ROOT" if "SKEL_ROOT" in target.data.bones else (order[0].name if order else None)

    action = bpy.data.actions.new(f"{(source.animation_data.action.name if source.animation_data and source.animation_data.action else source.name)}_rdr")
    target.animation_data_create()
    old_action = target.animation_data.action
    target.animation_data.action = action
    # The solve assumes unmapped bones at rest: clear any pose left on the target, and key the
    # unmapped bones between the root and the mapped ones at rest so playback never depends on it.
    for pb in target.pose.bones:
        pb.matrix_basis = Matrix.Identity(4)
    chain = set()
    for name in mapping:
        b = target.data.bones[name].parent
        while b is not None:
            if b.name not in mapping:
                chain.add(b.name)
            b = b.parent
    for name in list(mapping) + sorted(chain):
        target.pose.bones[name].rotation_mode = "QUATERNION"
    if root_name:
        target.pose.bones[root_name].rotation_mode = "QUATERNION"

    keys = {}            # bone -> list of (frame, quaternion)
    root_locs = []       # (frame, location basis of the root bone)
    mover = []           # (frame, world travel in the target object's space)
    original_frame = scene.frame_current
    prev_q = {}
    first_travel = None
    try:
        for frame in range(frame_start, frame_end + 1):
            scene.frame_set(frame)
            src = source.evaluated_get(context.evaluated_depsgraph_get())
            # source world rotations and hips position
            src_w = {name: _rot(source.matrix_world @ src.pose.bones[name].matrix) for name in set(mapping.values())}
            hips_now = source.matrix_world @ src.pose.bones[hips_s].head
            # hip movement in the target's world, scaled
            move = facing @ ((hips_now - src_hips_rest) * scale)
            if first_travel is None:
                first_travel = Vector((move.x, move.y, 0.0))
            travel_xy = Vector((move.x, move.y, 0.0))
            if travel == "INPLACE":
                move = Vector((0, 0, move.z))
            elif travel == "MOVER":
                mover.append((frame, tw.inverted().to_3x3() @ (travel_xy - first_travel)))
                move = Vector((first_travel.x, first_travel.y, move.z))
            # target armature-space matrices, parents first
            arm = {}
            for b in order:
                parent = arm[b.parent.name] if b.parent else Matrix.Identity(4)
                base = parent @ rel_rest[b.name]
                if b.name in mapping:
                    s = mapping[b.name]
                    delta = src_w[s] @ src_rest_w[s].inverted()
                    world = facing @ delta @ facing.inverted() @ align_q[b.name] @ rest_w[b.name]
                    want = tw_rot.inverted() @ world
                    basis_rot = base.to_quaternion().inverted() @ want
                    q = basis_rot.normalized()
                    if b.name in prev_q and prev_q[b.name].dot(q) < 0:
                        q.negate()
                    prev_q[b.name] = q
                    keys.setdefault(b.name, []).append((frame, q))
                    m = Matrix.LocRotScale(base.to_translation(), want, Vector((1, 1, 1)))
                else:
                    m = base
                if b.name == root_name:
                    loc = tw.inverted().to_3x3() @ move
                    basis_loc = b.matrix_local.to_3x3().inverted() @ loc
                    root_locs.append((frame, basis_loc))
                    m = Matrix.Translation(loc) @ m
                arm[b.name] = m
    finally:
        scene.frame_set(original_frame)

    def _curve(path, index, group):
        if bpy.app.version >= (5, 0, 0):
            from bpy_extras import anim_utils
            slot = action.slots[0] if len(action.slots) else action.slots.new("OBJECT", "Slot")
            bag = anim_utils.action_ensure_channelbag_for_slot(action, slot)
            return bag.fcurves.find(path, index=index) or bag.fcurves.new(path, index=index, group_name=group)
        return action.fcurves.find(path, index=index) or action.fcurves.new(path, index=index, action_group=group)

    def _write(path, group, samples, size):
        for i in range(size):
            fc = _curve(path, i, group)
            fc.keyframe_points.add(len(samples))
            fc.keyframe_points.foreach_set("co", [v for f, val in samples for v in (f, val[i])])
            fc.keyframe_points.foreach_set("interpolation", [1] * len(samples))
            fc.update()

    for name, samples in keys.items():
        _write(f'pose.bones["{name}"].rotation_quaternion', name, samples, 4)
    rest_q = Quaternion()
    for name in sorted(chain):
        _write(f'pose.bones["{name}"].rotation_quaternion', name,
               [(frame_start, rest_q), (frame_end, rest_q)], 4)
    if root_name and any(v.length > 1e-5 for _, v in root_locs):
        _write(f'pose.bones["{root_name}"].location', root_name, root_locs, 3)
    if travel == "MOVER" and any(v.length > 1e-4 for _, v in mover):
        _write("delta_location", "Object Transforms", mover, 3)
    # Blender 4.4+ plays an Action only through a slot assigned to the object
    if hasattr(target.animation_data, "action_slot"):
        if target.animation_data.action != action:
            target.animation_data.action = action
        if len(action.slots):
            target.animation_data.action_slot = action.slots[0]
    logger.info(f"Retargeted {len(keys)} bones from '{source.name}' onto '{target.name}' "
                f"(frames {frame_start}-{frame_end}) into Action '{action.name}'")
    return action


def _armature_items(self, context):
    return [(o.name, o.name, "") for o in bpy.data.objects if o.type == "ARMATURE"] or [("", "(no armature)", "")]


class SOLLUMZ_OT_rdr_retarget(Operator):
    bl_idname = "sollumz.rdr_retarget"
    bl_label = "Retarget Animation to RDR2 Ped"
    bl_description = ("Bake the animation of another armature (Mixamo, GTA V, Rigify, another ped...) onto the "
                      "selected RDR2 armature as a new Action, ready for a Sollumz clip dictionary")
    bl_options = {"REGISTER", "UNDO"}

    source: bpy.props.EnumProperty(name="Source Armature", items=_armature_items,
                                   description="The armature whose animation is copied")
    preset: bpy.props.EnumProperty(
        name="Bone Map",
        items=[("AUTO", "Automatic", "Pick the map that matches the most bones"),
               ("MIXAMO", "Mixamo", "mixamorig:Hips, LeftArm, LeftHandIndex1..."),
               ("GTA5", "GTA V", "SKEL_ bones of a GTA V ped"),
               ("RIGIFY", "Rigify", "Rigify meta-rig or DEF- bones"),
               ("RDR2", "RDR2", "Another RDR2 skeleton: same bone names")],
        default="AUTO")
    travel: bpy.props.EnumProperty(
        name="Hip Travel",
        items=[("ROOT", "Keep", "The hips move as in the source (on SKEL_ROOT)"),
               ("INPLACE", "In Place", "Remove forward and sideways travel; keep the up and down"),
               ("MOVER", "Root Motion", "Forward and sideways travel becomes root motion (moves the ped in game)")],
        default="ROOT")
    align: bpy.props.EnumProperty(
        name="Rest Pose Alignment",
        items=[("ARMS", "Arms", "Line up arms and fingers between the two rest poses (T-pose vs A-pose)"),
               ("ALL", "All Bones", "Line up every bone's rest direction"),
               ("NONE", "None", "The rest poses are the same pose")],
        default="ARMS")
    frame_start: bpy.props.IntProperty(name="Start", default=0)
    frame_end: bpy.props.IntProperty(name="End", default=0, description="0 uses the source Action's range")

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        return obj is not None and obj.type == "ARMATURE"

    def invoke(self, context, event):
        others = [o for o in bpy.data.objects if o.type == "ARMATURE" and o != context.active_object
                  and o.animation_data and o.animation_data.action]
        if others:
            self.source = others[0].name
        return context.window_manager.invoke_props_dialog(self, width=360)

    def execute(self, context):
        target = context.active_object
        source = bpy.data.objects.get(self.source)
        if source is None or source == target:
            self.report({"ERROR"}, "Pick a source armature other than the RDR2 ped")
            return {"CANCELLED"}
        if not (source.animation_data and source.animation_data.action):
            self.report({"ERROR"}, f"'{source.name}' has no Action to copy")
            return {"CANCELLED"}
        mapping = build_map(source, target, self.preset)
        if not mapping:
            self.report({"ERROR"}, "No source bones match the RDR2 skeleton. Try another Bone Map")
            return {"CANCELLED"}
        start, end = (int(x) for x in source.animation_data.action.frame_range)
        if self.frame_end > self.frame_start:
            start, end = self.frame_start, self.frame_end
        try:
            action = retarget(context, source, target, mapping, start, end, self.travel, self.align)
        except ValueError as ex:
            self.report({"ERROR"}, str(ex))
            return {"CANCELLED"}
        self.report({"INFO"}, f"Retargeted {len(mapping)} bones into '{action.name}' (frames {start}-{end})")
        return {"FINISHED"}

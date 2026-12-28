"""Sollumz Tools > Sir Joseph's Fork Options > RDR2 Animation Player: play the game's clips, or your own, on an
RDR2 armature.

An outfit imported piece by piece has one copy of the ped's skeleton per piece, so a clip is
put on every ped skeleton standing where the chosen one stands, not just on that one.

A clip is read by rdr_player_data and written into an Action on those armatures: the bones it
moves and, for face clips, the bones the game's face program (the expression programs, see
ydr/rdr_expressions) moves for the clip's face controls, frame by frame. Outfit slider values
set on the armature stay applied. A body clip and a face clip can play together.

It is a preview: nothing is exported from it. Stop takes the Action off, puts the pose back and
restores the frame range and whatever animation the armature had before.
"""

import json
import os
import uuid
from typing import Optional

import bpy
import numpy as np
from bpy.app.handlers import persistent
from bpy.props import BoolProperty, CollectionProperty, FloatProperty, IntProperty, PointerProperty, StringProperty
from bpy.types import Operator, Panel, PropertyGroup, UIList
from mathutils import Euler, Matrix, Quaternion, Vector

from .. import logger
from ..tools.animationhelper import get_scene_fps
from ..ydr.vertex_buffer_builder import VGROUP_CLOTH_RAW_PREFIX
from ..ydd import rdr_face_bones
from ..ydr import rdr_expressions as rx
from ..ydr import rdr_expressions_ui as sliders
from . import rdr_player_data as data
from . import rdr_player_props as props

ACTION_PREFIX = "SZ Player "
STATE_PROP = "sz_rdr_player"         # on the armature: what to put back on Stop
ROLL_BONES = (("RB_L_ThighRoll", "SKEL_L_Thigh"), ("RB_R_ThighRoll", "SKEL_R_Thigh"))
ROLL_CONSTRAINT = "SZ Player Roll"

_BAKED: dict = {}       # armature name -> (layers it was made from, frames, [(path, index, group, values)])
_IDENTITY = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0], [1.0, 1.0, 1.0]]     # an unposed bone
_SUSPENDED = False


# ---- which armature --------------------------------------------------------------------

def is_ped(arm) -> bool:
    return "SKEL_ROOT" in arm.data.bones


def armature_of(context) -> Optional[bpy.types.Object]:
    """The selected ped armature, else the one last played on, else the scene's largest ped
    skeleton (an import can leave drawables' own small skeletons lying around)."""
    arm = sliders.target_armature(context)
    if arm is not None and is_ped(arm):
        return arm
    last = context.scene.sz_rdr_anim.target
    if last is not None and last.name in context.scene.objects:
        return last
    peds = [o for o in context.scene.objects if o.type == "ARMATURE" and is_ped(o) and o.visible_get()]
    return max(peds, key=lambda o: len(o.data.bones), default=arm)


def _state(arm) -> dict:
    try:
        return json.loads(arm.get(STATE_PROP, "{}") or "{}")
    except ValueError:
        return {}


def layers_of(arm) -> dict:
    """{"body": [xml path, clip], "face": [xml path, clip]} now playing."""
    return _state(arm).get("layers", {})


def _place(obj) -> Matrix:
    """Where the object stands, leaving out the delta transforms root motion uses."""
    if obj.rotation_mode == "QUATERNION":
        rotation = obj.rotation_quaternion
    elif obj.rotation_mode == "AXIS_ANGLE":
        rotation = Quaternion(obj.rotation_axis_angle[1:], obj.rotation_axis_angle[0])
    else:
        rotation = obj.rotation_euler
    local = Matrix.LocRotScale(obj.location, rotation, obj.scale)
    return obj.parent.matrix_world @ obj.matrix_parent_inverse @ local if obj.parent else local


def members(context, arm) -> list:
    """arm and the armatures posed with it: the other ped skeletons that deform a mesh and stand
    in the same place (one per piece of an outfit), and those already playing with it."""
    objects = context.scene.objects
    group = _state(arm).get("group")
    deforming = {m.object for o in objects if o.type == "MESH" for m in o.modifiers
                 if m.type == "ARMATURE" and m.object is not None}
    here = _place(arm)
    out = [arm]
    for other in objects:
        if other == arm or other.type != "ARMATURE" or not is_ped(other):
            continue
        playing = _state(other).get("group")
        if playing:
            if playing == group:
                out.append(other)
        elif other in deforming and all(abs(a - b) < 0.01 for r, s in zip(_place(other), here) for a, b in zip(r, s)):
            out.append(other)
    return out


def _skeleton_above(obj):
    """The ped armature the mesh is parented under, or None."""
    while obj is not None and not (obj.type == "ARMATURE" and is_ped(obj)):
        obj = obj.parent
    return obj


def _left_behind(context) -> list:
    """[(mesh, why)] for the visible meshes a clip cannot move fully: "unbound", the Armature
    modifier has no object; "bones", vertices are weighted only to bones the armature lacks
    (eyes and the like imported without their head)."""
    out = []
    for obj in context.scene.objects:
        if obj.type != "MESH" or not obj.visible_get():
            continue
        mods = [m for m in obj.modifiers if m.type == "ARMATURE"]
        if not mods:
            continue
        armature = next((m.object for m in mods if m.object is not None), None)
        if armature is None:
            if _skeleton_above(obj) is not None:
                out.append((obj, "unbound"))
            continue
        # stand-in groups of unloaded cloth are reported on their own
        lacking = {g.index for g in obj.vertex_groups if g.name not in armature.data.bones
                   and not g.name.startswith(VGROUP_CLOTH_RAW_PREFIX)}
        if lacking and any(v.groups and all(g.group in lacking or g.weight <= 0 for g in v.groups)
                           for v in obj.data.vertices):
            out.append((obj, "bones"))
    return out


def _item_name(obj) -> str:
    top = _skeleton_above(obj)
    return (top or obj).name


def _borrow_bones(context, armature, meshes):
    """Copy the bones these meshes are weighted to, and the armature lacks, from the skeleton in
    the scene that has most of them (the head's, for eyes)."""
    tags = rdr_face_bones._missing_tags(meshes, armature)
    names = {g.name for obj in meshes for g in obj.vertex_groups
             if rdr_face_bones.unnamed_tag(g.name) is None and g.name not in armature.data.bones}
    if not tags and not names:
        return
    donor, found = None, []
    for other in context.scene.objects:
        if other.type == "ARMATURE" and other != armature and is_ped(other):
            has = [b for b in other.data.bones if b.name in names or (tags and b.bone_properties.tag in tags)]
            if len(has) > len(found):
                donor, found = other, has
    if donor is None:
        return
    have = {b.bone_properties.tag: b.name for b in armature.data.bones}
    # donor bone name -> (length, rest matrix, tag, its parent's name here), parents first. Plain values:
    # a selected donor goes into Edit Mode along with the armature, which frees its Bone structs
    new: dict = {}

    def need(bone):
        if bone.name in new:
            return
        parent, parent_name = bone.parent, None
        if parent is not None:
            parent_name = have.get(parent.bone_properties.tag)
            if parent_name is None:
                need(parent)
                parent_name = parent.name
        new[bone.name] = (max(bone.length, 1e-3), bone.matrix_local.copy(), bone.bone_properties.tag, parent_name)

    for bone in found:
        if bone.name not in armature.data.bones and bone.bone_properties.tag not in have:
            need(bone)
    if not new:
        return

    view_layer = context.view_layer
    hidden, hidden_viewport, active = armature.hide_get(), armature.hide_viewport, view_layer.objects.active
    armature.hide_viewport = False
    armature.hide_set(False)
    view_layer.objects.active = armature
    made = {}
    try:
        bpy.ops.object.mode_set(mode="EDIT")
        for name, (length, matrix, _, parent_name) in new.items():
            edit = armature.data.edit_bones.new(name)
            edit.head, edit.tail = (0.0, 0.0, 0.0), (0.0, length, 0.0)
            edit.matrix = matrix
            if parent_name is not None:
                edit.parent = armature.data.edit_bones.get(made.get(parent_name, parent_name))
            made[name] = edit.name
    finally:
        if context.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")
        armature.hide_set(hidden)
        armature.hide_viewport = hidden_viewport
        view_layer.objects.active = active
    for name, (_, _, tag, _) in new.items():
        armature.data.bones[made[name]].bone_properties.tag = tag


def fix_parts(context) -> list:
    """Bind the unbound meshes to the skeleton they are under and give eyes and the like the
    bones they are weighted to. Returns the meshes still left behind."""
    for obj, why in _left_behind(context):
        if why == "unbound":
            next(m for m in obj.modifiers if m.type == "ARMATURE").object = _skeleton_above(obj)
    context.view_layer.update()
    meshes = [obj for obj, why in _left_behind(context) if why == "bones"]
    if meshes:
        by_armature: dict = {}
        for obj in meshes:
            by_armature.setdefault(obj.find_armature(), []).append(obj)
        for armature, objs in by_armature.items():
            _borrow_bones(context, armature, objs)
        # renames BONE.#<tag> groups after the bones, adding the built-in face rig if still short
        rdr_face_bones.fix_face_bones(meshes)
        context.view_layer.update()
    return _left_behind(context)


# ---- building the action ---------------------------------------------------------------

def _rest_local(bone) -> tuple[Vector, Quaternion]:
    rest = bone.parent.matrix_local.inverted() @ bone.matrix_local if bone.parent else bone.matrix_local
    t, q, _ = rest.decompose()
    return t, q


def _slider_values(arm) -> tuple[str, dict]:
    settings = arm.sz_rdr_expr
    if len(settings.values) == 0:
        return sliders.guess_set(arm), {}
    return settings.expression_set, (sliders.values_of(settings) if settings.live else {})


def _sample_layer(layer) -> Optional[data.Sample]:
    if not layer:
        return None
    path, clip = layer
    return data.sample(data.load(path), clip)


def _loop_to(values: np.ndarray, frames: int) -> np.ndarray:
    return values[np.arange(frames) % len(values)]


def bake(arms: list, layers: dict, root_motion: bool, faces: bool) -> tuple[int, list, dict]:
    """(frames, [[(data path, index, group, values)] for each armature], counts) for the layers.
    Armatures with the same rest pose for a bone get the same values arrays for it."""
    body = _sample_layer(layers.get("body"))
    face = _sample_layer(layers.get("face")) if faces else None
    if body is None and face is None:
        return 0, [[] for _ in arms], {}
    frames = body.frames if body is not None else face.frames
    tracks: dict = {}           # (tag, track) -> array (frames, n)
    if body is not None:
        tracks.update(body.bones)
    if face is not None:
        for key, values in face.bones.items():
            if key not in tracks and key[1] in (data.POSITION, data.ROTATION, data.SCALE):
                tracks[key] = _loop_to(values, frames)
    animated = {tag for tag, track in tracks if track in (data.POSITION, data.ROTATION, data.SCALE)}

    per_frame = None
    if face is not None and face.face and rx.available():
        # one face for all the pieces: with the sliders of whichever armature has them set
        source = next((a for a in arms if len(a.sz_rdr_expr.values) and a.sz_rdr_expr.live), arms[0])
        set_name, values = _slider_values(source)
        controls = {k: _loop_to(v, frames) for k, v in face.face.items()}
        inputs = [{k: (round(float(v[i, 0]), 4), round(float(v[i, 1]), 4)) for k, v in controls.items()}
                  for i in range(frames)]
        per_frame = rx.animated_offsets(set_name, values, inputs)

    done: dict = {}             # bone name -> [(rest_t, rest_q, its slider offsets, channels)]
    statics: dict = {}
    motions: list = []          # [(turn, rotation mode, channels)]
    out, bones, missing, face_bones = [], 0, set(), 0
    for arm in arms:
        by_tag = sliders._bones_by_tag(arm)
        static = {}
        if per_frame is None:
            set_name, values = _slider_values(arm)
            if values and rx.available():
                key = (set_name, tuple(sorted(values.items())))
                if key not in statics:
                    statics[key] = rx.offsets(set_name, values)
                static = statics[key]
        moved: dict = {}        # tag -> channels the expressions move in any frame
        for offsets in (per_frame if per_frame is not None else [static]):
            for tag, channels in offsets.items():
                moved.setdefault(tag, set()).update(channels)
        # bones only the sliders move are already posed by the slider panel
        expression_bones = set(moved) if per_frame is not None else set(moved) & animated
        if per_frame is not None:
            face_bones = max(face_bones, len(set(moved) & set(by_tag)))

        own = []
        for tag in sorted(animated | expression_bones):
            pose = by_tag.get(tag)
            if pose is None:
                if tag in animated:
                    missing.add(tag)
                continue
            rest_t, rest_q = _rest_local(pose.bone)
            fixed = repr(static.get(tag))
            cached = done.setdefault(pose.name, [])
            channels = next((c for t, q, s, c in cached
                             if s == fixed and (t - rest_t).length < 1e-4 and abs(q.dot(rest_q)) > 1 - 1e-6), None)
            if channels is None:
                channels = _bone_channels(pose.name, tag, rest_t, rest_q, frames, tracks,
                                          moved.get(tag, set()) if tag in expression_bones else set(),
                                          per_frame, static)
                cached.append((rest_t, rest_q, fixed, channels))
            own += channels

        if root_motion and body is not None:
            turn = arm.matrix_basis.to_quaternion() if arm.parent is None else Quaternion()
            motion = next((c for t, mode, c in motions
                           if mode == arm.rotation_mode and abs(t.dot(turn)) > 1 - 1e-7), None)
            if motion is None:
                motion = _root_motion(arm, body, frames)
                motions.append((turn, arm.rotation_mode, motion))
            own += motion
        bones = max(bones, len({g for _, _, g, _ in own}))
        out.append(own)

    counts = {"bones": bones, "missing": len(missing), "face": 0 if face is None else len(face.face),
              "face bones": face_bones}
    return frames, out, counts


def _bone_channels(name: str, tag: int, rest_t, rest_q, frames: int, tracks: dict, channels: set,
                   per_frame: Optional[list], static: dict) -> list:
    """One bone's curves. channels: what the expressions move on it."""
    inverse = rest_q.inverted()
    is_root = tag == 0      # the root is stored as its change from the rest pose
    position = tracks.get((tag, data.POSITION))
    rotation = tracks.get((tag, data.ROTATION))
    scale = tracks.get((tag, data.SCALE))
    want_t = position is not None or rx.TRANSLATION in channels
    want_q = rotation is not None or rx.ROTATION in channels
    want_s = scale is not None or rx.SCALE in channels
    t_out, q_out, s_out = np.zeros((frames, 3)), np.zeros((frames, 4)), np.ones((frames, 3))
    previous = None
    for i in range(frames):
        offsets = (per_frame[i] if per_frame is not None else static).get(tag, {}) if channels else {}
        if want_t:
            d = Vector(offsets.get(rx.TRANSLATION, (0.0, 0.0, 0.0)))
            if is_root:
                t_out[i] = (Vector(position[i]) if position is not None else Vector()) + d
            else:
                t_out[i] = inverse @ ((Vector(position[i]) if position is not None else rest_t) + d - rest_t)
        if want_q:
            if rotation is not None:
                q = Quaternion(rotation[i])
            else:
                q = Quaternion() if is_root else rest_q.copy()
            turn = offsets.get(rx.ROTATION)
            if turn:
                q = q @ Euler(turn, "XYZ").to_quaternion()
            if not is_root:
                q = inverse @ q
            if previous is not None and previous.dot(q) < 0:
                q.negate()
            previous = q
            q_out[i] = q
        if want_s:
            d = offsets.get(rx.SCALE, (0.0, 0.0, 0.0))
            base = scale[i] if scale is not None else (1.0, 1.0, 1.0)
            s_out[i] = [base[a] * (1.0 + d[a]) for a in range(3)]
    path = f'pose.bones["{bpy.utils.escape_identifier(name)}"].'
    out = []
    for wanted, prop, array in ((want_t, "location", t_out), (want_q, "rotation_quaternion", q_out),
                                (want_s, "scale", s_out)):
        if wanted:
            out += [(path + prop, a, name, array[:, a].copy()) for a in range(array.shape[1])]
    return out


def _root_motion(arm, body, frames: int) -> list:
    """The clip's mover as delta transforms of the armature object, from where it starts."""
    position = body.bones.get((0, data.MOVER_POSITION))
    rotation = body.bones.get((0, data.MOVER_ROTATION))
    if position is None and rotation is None:
        return []

    def at(i):
        t = Vector(position[i]) if position is not None else Vector()
        q = Quaternion(rotation[i]) if rotation is not None else Quaternion()
        return Matrix.Translation(t) @ q.to_matrix().to_4x4()

    start = at(0).inverted()
    turn = arm.matrix_basis.to_quaternion() if arm.parent is None else Quaternion()
    turn = turn @ Quaternion((0.0, 0.0, 0.0, 1.0))     # the mover runs towards +Y, the skeleton faces -Y
    euler = arm.rotation_mode not in ("QUATERNION", "AXIS_ANGLE")
    t_out = np.zeros((frames, 3))
    r_out = np.zeros((frames, 3 if euler else 4))
    previous = None
    for i in range(frames):
        t, q, _ = (start @ at(i)).decompose()
        t_out[i] = turn @ t
        q = turn @ q @ turn.inverted()
        if euler:
            previous = q.to_euler(arm.rotation_mode, previous) if previous else q.to_euler(arm.rotation_mode)
            r_out[i] = previous
        else:
            if previous is not None and previous.dot(q) < 0:
                q.negate()
            previous = q
            r_out[i] = q
    out = [("delta_location", a, "Root Motion", t_out[:, a].copy()) for a in range(3)]
    prop = "delta_rotation_euler" if euler else "delta_rotation_quaternion"
    out += [(prop, a, "Root Motion", r_out[:, a].copy()) for a in range(r_out.shape[1])]
    return out


def _new_action(name: str, channels: list, frames: int, step: float) -> bpy.types.Action:
    """An Action with the baked values, one game frame every `step` scene frames."""
    old = bpy.data.actions.get(name)
    if old is not None:
        bpy.data.actions.remove(old)
    action = bpy.data.actions.new(name)
    if bpy.app.version >= (5, 0, 0):
        from bpy_extras import anim_utils
        slot = action.slots.new("OBJECT", "Player")
        bag = anim_utils.action_ensure_channelbag_for_slot(action, slot)

        def new_curve(path, index, group):
            return bag.fcurves.new(path, index=index, group_name=group)
    else:
        def new_curve(path, index, group):
            return action.fcurves.new(path, index=index, action_group=group)

    times = 1.0 + np.arange(frames) * step
    for path, index, group, values in channels:
        curve = new_curve(path, index, group)
        curve.keyframe_points.add(frames)
        co = np.empty(frames * 2)
        co[0::2], co[1::2] = times, values
        curve.keyframe_points.foreach_set("co", co)
        curve.keyframe_points.foreach_set("interpolation", [1] * frames)     # LINEAR
        curve.update()
    return action


# ---- playing and putting back ----------------------------------------------------------

def _remember(arm, scene) -> dict:
    """What Stop has to put back. Taken once, before the first clip."""
    anim = arm.animation_data
    state = {
        "action": anim.action.name if anim and anim.action else "",
        "muted": [t.mute for t in anim.nla_tracks] if anim else [],
        "range": [scene.frame_start, scene.frame_end, scene.frame_current],
        # only the posed bones: a whole outfit has tens of thousands
        "pose": {pb.name: value for pb in arm.pose.bones
                 if (value := [list(pb.location), list(pb.rotation_quaternion), list(pb.scale)]) != _IDENTITY},
        "delta": [list(arm.delta_location), list(arm.delta_rotation_quaternion), list(arm.delta_rotation_euler)],
        "slider_bones": json.loads(arm.sz_rdr_expr.posed or "[]"),
    }
    return state


def _add_roll_constraints(arm, channels):
    """As Sollumz does for previews: the thigh roll bones follow the thighs (the game turns
    them with expressions that are not run here)."""
    keyed = {group for path, _, group, _ in channels if path.endswith(".rotation_quaternion")}
    for roll, thigh in ROLL_BONES:
        pose = arm.pose.bones.get(roll)
        if pose is None or roll in keyed or thigh not in arm.pose.bones or any(c.type == "COPY_ROTATION" for c in pose.constraints):
            continue
        constraint = pose.constraints.new("COPY_ROTATION")
        constraint.name = ROLL_CONSTRAINT
        constraint.target = arm
        constraint.subtarget = thigh


def _restore(arm, state: dict):
    """The pose and object transforms from before the player, with the sliders as they are now."""
    saved = state["pose"]
    for bone in arm.pose.bones:
        bone.location, bone.rotation_quaternion, bone.scale = saved.get(bone.name, _IDENTITY)
    for name in state.get("slider_bones", []):
        bone = arm.pose.bones.get(name)
        if bone is not None:
            bone.matrix_basis = Matrix.Identity(4)
    if len(arm.sz_rdr_expr.values):
        sliders.apply(arm)
    arm.delta_location, arm.delta_rotation_quaternion, arm.delta_rotation_euler = state["delta"]


def apply(context, arm, layers: dict) -> dict:
    """Play these layers on the armature and those that go with it (bake and assign the
    Actions). Returns the counts."""
    scene = context.scene
    settings = scene.sz_rdr_anim
    arms = members(context, arm)
    states = [_state(a) for a in arms]
    group = next((s["group"] for s in states if "group" in s), None) or uuid.uuid4().hex
    frame_range = next((s["range"] for s in states if "range" in s), None)
    for other, state in zip(arms, states):
        if "pose" not in state:
            state.update(_remember(other, scene))
            if frame_range:         # the scene's range is the player's by now
                state["range"] = frame_range
    # the props go on first: the bones they hang on get curves, and their own cloth is hidden
    shown, problems = [], []
    layer = layers.get("body") or layers.get("face")
    if settings.props and layer:
        shown, problems = props.show(context, arms, *layer)
    else:
        props.remove(scene)
    # the cloth sim helpers do not move and would hang in the air: hidden until Stop
    hidden = {name for s in states for name in s.get("hidden", [])}
    for obj in scene.objects:
        if obj.get("sz_rdr_cloth_sim") and obj.visible_get():
            obj.hide_set(True)
            hidden.add(obj.name)
    frames, channels, counts = bake(arms, layers, settings.root_motion, settings.faces)
    for other, state, own in zip(arms, states, channels):
        _BAKED[other.name_full] = (layers, frames, own)
        state["layers"], state["group"], state["hidden"] = layers, group, sorted(hidden)
        other[STATE_PROP] = json.dumps(state)
    settings.target = arm
    _assign(context, arms)
    counts["props"], counts["prop problems"] = shown, problems
    return counts


def _drop_action(anim):
    """Unassign the armature's Action, removing it if it was the player's and is now unused."""
    action = anim.action
    anim.action = None
    if action is not None and action.name.startswith(ACTION_PREFIX) and action.users == 0:
        bpy.data.actions.remove(action)


def _remove_roll_constraints(arm):
    for bone in arm.pose.bones:
        for constraint in [c for c in bone.constraints if c.name == ROLL_CONSTRAINT]:
            bone.constraints.remove(constraint)


def _used_bones(scene, arms: list) -> dict:
    """{armature: names of the bones something visible hangs on}: vertex groups of the meshes it
    deforms, objects parented or constrained to a bone, and those bones' parents."""
    out = {arm: set() for arm in arms}
    for obj in scene.objects:
        if obj.type == "MESH":
            for modifier in obj.modifiers:
                if modifier.type == "ARMATURE" and modifier.object in out:
                    out[modifier.object].update(g.name for g in obj.vertex_groups)
        if obj.parent in out and obj.parent_type == "BONE":
            out[obj.parent].add(obj.parent_bone)
        for constraint in obj.constraints:
            if getattr(constraint, "target", None) in out and getattr(constraint, "subtarget", ""):
                out[constraint.target].add(constraint.subtarget)
    for arm, names in out.items():
        for name in list(names):
            bone = arm.data.bones.get(name)
            while bone is not None and bone.parent is not None:
                bone = bone.parent
                names.add(bone.name)
    return out


def _shared_actions(scene, arms: list) -> list:
    """[(curves, armatures)]: one Action serves all the armatures whose used bones take the same
    values. Skeletons differ slightly in bones nothing hangs on (prop attach points)."""
    used = _used_bones(scene, arms)
    groups = []
    for arm in arms:
        curves = {(path, index): (group, values) for path, index, group, values in _BAKED[arm.name_full][2]}
        need = used[arm] | {"Root Motion"}
        for union, users, locked, needed in groups:
            clash = any(group in need and key in locked and union[key][1] is not values
                        for key, (group, values) in curves.items())
            # nor may either get a curve for a bone it uses but takes no curve of that kind for
            extra = (any(group in need and key not in curves for key, (group, _) in union.items())
                     or any(group in needed and key not in union for key, (group, _) in curves.items()))
            if not clash and not extra:
                break
        else:
            union, users, locked, needed = {}, [], set(), set()
            groups.append((union, users, locked, needed))
        for key, (group, values) in curves.items():
            if group in need:
                union[key] = (group, values)
                locked.add(key)
            else:
                union.setdefault(key, (group, values))
        users.append(arm)
        needed.update(need)
    return [(union, users) for union, users, _, _ in groups]


def _assign(context, arms: list):
    """(Re)make the Actions from the baked values at the chosen speed and put them on."""
    scene = context.scene
    settings = scene.sz_rdr_anim
    frames = _BAKED[arms[0].name_full][1]
    for arm in arms:
        anim = arm.animation_data or arm.animation_data_create()
        _drop_action(anim)
        _restore(arm, _state(arm))                               # bones the last clip moved
        _remove_roll_constraints(arm)
    if not any(_BAKED[a.name_full][2] for a in arms):
        return
    step = get_scene_fps() / data.FPS / max(settings.speed, 0.05)
    for number, (curves, users) in enumerate(_shared_actions(scene, arms)):
        channels = [(path, index, group, values) for (path, index), (group, values) in curves.items()]
        if not channels:
            continue
        name = ACTION_PREFIX + arms[0].name + (f" ({number + 1})" if number else "")
        action = _new_action(name, channels, frames, step)
        for arm in users:
            anim = arm.animation_data
            for track in anim.nla_tracks:
                track.mute = True
            _add_roll_constraints(arm, _BAKED[arm.name_full][2])
            anim.action = action
            if bpy.app.version >= (4, 4, 0) and anim.action_slot is None and len(action.slots):
                anim.action_slot = action.slots[0]
    props.timing(frames, step)
    scene.frame_start = 1
    scene.frame_end = max(int(round(1 + (frames - 1) * step)), 2)
    scene.frame_set(1)


def stop(context, arm):
    """Take the player's Actions off and put everything back as it was."""
    scene = context.scene
    if context.screen is not None and context.screen.is_animation_playing:
        bpy.ops.screen.animation_cancel(restore_frame=False)
    props.remove(scene)
    group = _state(arm).get("group")
    arms = [o for o in scene.objects if o.type == "ARMATURE" and group and _state(o).get("group") == group] or [arm]
    states = [_state(a) for a in arms]
    for other, state in zip(arms, states):
        anim = other.animation_data
        if anim is not None:
            _drop_action(anim)
        _remove_roll_constraints(other)
        if "pose" not in state:
            continue
        _restore(other, state)
        if anim is not None:
            if state["action"] in bpy.data.actions:
                anim.action = bpy.data.actions[state["action"]]
            for track, mute in zip(anim.nla_tracks, state["muted"]):
                track.mute = mute
    for name in {name for s in states for name in s.get("hidden", [])}:
        if name in scene.objects:
            scene.objects[name].hide_set(False)
    frame_range = next((s["range"] for s in states if "range" in s), None)
    if frame_range:
        start, end, current = frame_range
        scene.frame_start, scene.frame_end = start, end
        scene.frame_set(current)
    for other, state in zip(arms, states):
        if "pose" in state:
            _restore(other, state)      # frame_set ran the former animation over the pose
        if STATE_PROP in other:
            del other[STATE_PROP]
        _BAKED.pop(other.name_full, None)


def _play(context):
    if not bpy.app.background and context.screen is not None and not context.screen.is_animation_playing:
        bpy.ops.screen.animation_play()


def play_clip(context, path: str, clip: str) -> str:
    """Put a clip on the armature and start it: a clip with bones replaces the body layer, one
    with face controls the face layer. Returns what was done, or raises RuntimeError."""
    arm = armature_of(context)
    if arm is None:
        raise RuntimeError("Select the ped's armature first")
    bones, face = data.load(path).contents(clip)
    layers = dict(layers_of(arm))
    if bones:
        layers["body"] = [path, clip]
    if face:
        layers["face"] = [path, clip]
    if not bones and not face:
        raise RuntimeError(f"'{clip}' has no bone or face animation to show")
    counts = apply(context, arm, layers)
    _play(context)
    if not counts.get("bones"):
        return f"{clip}: none of the clip's bones are on this armature"
    text = f"Playing {clip}"
    if counts.get("face") and not counts["face bones"]:
        text += ". No face bones here (import the head with Import External Skeleton on)"
    if context.scene.sz_rdr_anim.props:
        if counts.get("props"):
            text += f". Holding {', '.join(counts['props'])}"
        elif not counts.get("prop problems"):
            text += ". The game lists no prop for this clip"
        if counts.get("prop problems"):
            text += f". Prop not shown ({'; '.join(counts['prop problems'])})"
    loose = _left_behind(context)
    context.scene.sz_rdr_anim.loose = len(loose)
    if loose:
        names = sorted({_item_name(obj) for obj, _ in loose})
        text += (f". {len(loose)} part{'s' if len(loose) > 1 else ''} will stay behind ({', '.join(names[:3])}"
                 f"{', ...' if len(names) > 3 else ''}): use the button below")
    return text


# ---- the panel's lists -----------------------------------------------------------------

def _fill_results(settings):
    found, total = data.search(settings.search)
    settings.results.clear()
    for name, folder in found:
        item = settings.results.add()
        item.name, item.folder = name, folder
    settings.total = total
    global _SUSPENDED
    _SUSPENDED = True
    settings.result_index = -1
    _SUSPENDED = False


def _on_search(self, context):
    _fill_results(self)


def open_dictionary(context, path: str, title: str):
    """List a dictionary's clips in the panel."""
    global _SUSPENDED
    settings = context.scene.sz_rdr_anim
    dictionary = data.load(path)
    settings.path, settings.title = path, title
    settings.clips.clear()
    for name in sorted(dictionary.clips, key=str.lower):
        item = settings.clips.add()
        item.name, item.seconds = name, dictionary.seconds(name)
    _SUSPENDED = True
    settings.clip_index = -1
    _SUSPENDED = False


def _report(context, text: str, kind: str = "INFO"):
    context.scene.sz_rdr_anim.message = text
    context.scene.sz_rdr_anim.failed = kind == "ERROR"
    (logger.warning if kind == "ERROR" else logger.info)(text)


def _busy(context, function, *args):
    """Run something slow or fallible from a list click: wait cursor, message in the panel."""
    window = context.window
    if window is not None:
        window.cursor_set("WAIT")
    try:
        return function(context, *args)
    except Exception as e:           # a list click has no operator to report through
        _report(context, str(e), "ERROR")
        return None
    finally:
        if window is not None:
            window.cursor_set("DEFAULT")


def _open_result(context):
    settings = context.scene.sz_rdr_anim
    item = settings.results[settings.result_index]
    open_dictionary(context, data.fetch(item.name, item.folder), item.name)
    _report(context, f"{len(settings.clips)} clips. Click one to play it.")


def _play_selected(context):
    settings = context.scene.sz_rdr_anim
    item = settings.clips[settings.clip_index]
    text = play_clip(context, settings.path, item.name)
    arm = armature_of(context)
    if arm is not None and any(_unbound_cloth(a) for a in members(context, arm)):
        text += ". Some cloth here has no .yld loaded, so it stretches when posed"
    _report(context, text)


def _unbound_cloth(arm) -> bool:
    """Whether a mesh on this armature still has cloth vertices weighted to stand-in groups."""
    return any(g.name.startswith(VGROUP_CLOTH_RAW_PREFIX)
               for o in arm.children_recursive if o.type == "MESH" and o.visible_get() for g in o.vertex_groups)


def _on_result(self, context):
    if not _SUSPENDED and 0 <= self.result_index < len(self.results):
        _busy(context, _open_result)


def _on_clip(self, context):
    if not _SUSPENDED and 0 <= self.clip_index < len(self.clips):
        _busy(context, _play_selected)


def _rebake(context):
    arm = armature_of(context)
    if arm is not None and layers_of(arm):
        apply(context, arm, layers_of(arm))


def _on_option(self, context):
    _busy(context, _rebake)


def _retime(context):
    arm = armature_of(context)
    if arm is None or not layers_of(arm):
        return
    arms = members(context, arm)
    if any(a.name_full not in _BAKED for a in arms):          # after reopening the file
        _rebake(context)
    else:
        _assign(context, arms)


def _on_speed(self, context):
    _busy(context, _retime)


class RDRAnimResult(PropertyGroup):
    folder: StringProperty()


class RDRAnimClip(PropertyGroup):
    seconds: FloatProperty()


class RDRAnimSettings(PropertyGroup):
    search: StringProperty(name="Search", update=_on_search, options={"TEXTEDIT_UPDATE"},
                           description="Words in the name of the game's clip dictionary, e.g. gesture male, "
                                       "camp shaving, face")
    results: CollectionProperty(type=RDRAnimResult)
    result_index: IntProperty(name="Dictionary", default=-1, update=_on_result)
    total: IntProperty()
    path: StringProperty()
    title: StringProperty()
    clips: CollectionProperty(type=RDRAnimClip)
    clip_index: IntProperty(name="Clip", default=-1, update=_on_clip)
    target: PointerProperty(type=bpy.types.Object)
    speed: FloatProperty(name="Speed", default=1.0, min=0.1, max=4.0, update=_on_speed)
    loop: BoolProperty(name="Loop", default=True, description="Start again at the end")
    root_motion: BoolProperty(name="Root Motion", default=False, update=_on_option,
                              description="Move the armature as the clip moves the ped (off: in place)")
    faces: BoolProperty(name="Faces", default=True, update=_on_option,
                        description="Run the game's face program on the clip's face controls. Needs the head's "
                                    "bones (Import External Skeleton)")
    message: StringProperty()
    failed: BoolProperty()
    loose: IntProperty()         # visible meshes the last clip could not move fully
    props: BoolProperty(name="Props", default=False, update=_on_option,
                        description="Put what the clip's ped holds in their hands (bottle, cigarette, broom ...). "
                                    "The models are taken from the game and removed on Stop")


# ---- operators -------------------------------------------------------------------------

class SOLLUMZ_OT_rdr_anim_open(Operator):
    bl_idname = "sollumz.rdr_anim_open"
    bl_label = "Open Animation File"
    bl_description = "Play clips from your own or a mod's .ycd or .ycd.xml"

    filepath: StringProperty(subtype="FILE_PATH")
    filter_glob: StringProperty(default="*.ycd;*.ycd.xml", options={"HIDDEN"})

    def invoke(self, context, event):
        context.window_manager.fileselect_add(self)
        return {"RUNNING_MODAL"}

    def execute(self, context):
        try:
            path = data.xml_of(bpy.path.abspath(self.filepath))
            open_dictionary(context, path, os.path.basename(self.filepath))
        except Exception as e:
            self.report({"ERROR"}, f"Cannot open the file: {e}")
            return {"CANCELLED"}
        _report(context, f"{len(context.scene.sz_rdr_anim.clips)} clips. Click one to play it.")
        return {"FINISHED"}


class SOLLUMZ_OT_rdr_anim_control(Operator):
    bl_idname = "sollumz.rdr_anim_control"
    bl_label = "Animation Player"
    bl_options = {"REGISTER"}

    action: StringProperty(options={"SKIP_SAVE"})

    @classmethod
    def description(cls, context, properties):
        return {"play": "Play or pause", "prev": "Previous clip in the list", "next": "Next clip in the list",
                "stop": "Stop: put the pose, frame range and former animation back",
                "body": "Stop the body clip", "face": "Stop the face clip"}.get(properties.action, "")

    def execute(self, context):
        settings = context.scene.sz_rdr_anim
        arm = armature_of(context)
        if self.action in ("prev", "next"):
            if not len(settings.clips):
                return {"CANCELLED"}
            step = 1 if self.action == "next" else -1
            start = settings.clip_index if settings.clip_index >= 0 else (-1 if step > 0 else 0)
            settings.clip_index = (start + step) % len(settings.clips)      # plays it
            return {"FINISHED"}
        if arm is None or not layers_of(arm):
            return {"CANCELLED"}
        try:
            if self.action == "play":
                if arm.name_full not in _BAKED:
                    apply(context, arm, layers_of(arm))
                bpy.ops.screen.animation_play()      # toggles
            elif self.action == "stop":
                stop(context, arm)
            else:
                layers = dict(layers_of(arm))
                layers.pop(self.action, None)
                if layers:
                    apply(context, arm, layers)
                else:
                    stop(context, arm)
        except Exception as e:
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}
        return {"FINISHED"}


class SOLLUMZ_OT_rdr_anim_fix_parts(Operator):
    bl_idname = "sollumz.rdr_anim_fix_parts"
    bl_label = "Fix Parts That Don't Follow"
    bl_description = ("Point empty Armature modifiers at their item's skeleton, and add the bones eyes, "
                      "eyebrows and the like are weighted to, from the head's skeleton or the built-in face "
                      "rig. Exported files stay the same")
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        arm = armature_of(context)
        layers = dict(layers_of(arm)) if arm is not None else {}
        try:
            if layers:
                stop(context, arm)      # the armatures may get new bones
            if context.mode != "OBJECT":
                bpy.ops.object.mode_set(mode="OBJECT")
            left = fix_parts(context)
            context.scene.sz_rdr_anim.loose = len(left)
            if layers:
                apply(context, arm, layers)
                _play(context)
        except Exception as e:
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}
        if left:
            text = f"Still left behind: {', '.join(sorted({_item_name(o) for o, _ in left})[:4])}"
        else:
            text = "All parts follow now"
        _report(context, text)
        return {"FINISHED"}


# ---- UI ---------------------------------------------------------------------------------

class SOLLUMZ_UL_rdr_anim_results(UIList):
    bl_idname = "SOLLUMZ_UL_rdr_anim_results"

    def draw_item(self, context, layout, data_, item, icon, active_data, active_propname, index):
        layout.label(text=item.name, icon="ACTION")


class SOLLUMZ_UL_rdr_anim_clips(UIList):
    bl_idname = "SOLLUMZ_UL_rdr_anim_clips"

    def draw_item(self, context, layout, data_, item, icon, active_data, active_propname, index):
        split = layout.split(factor=0.8)
        split.label(text=item.name, icon="PLAY")
        split.label(text=f"{item.seconds:.1f}s")


class SOLLUMZ_PT_rdr_anim_player(Panel):
    bl_label = "RDR2 Animation Player"
    bl_idname = "SOLLUMZ_PT_rdr_anim_player"
    bl_category = "Sollumz Tools"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_options = {"DEFAULT_CLOSED"}
    bl_parent_id = "SOLLUMZ_PT_rdr_fork"
    bl_order = 1

    def draw_header(self, context):
        self.layout.label(text="", icon="PLAY")

    def draw(self, context):
        layout = self.layout
        settings = context.scene.sz_rdr_anim
        arm = armature_of(context)
        if arm is None:
            layout.label(text="Select the ped's armature.", icon="INFO")
        else:
            count = len(members(context, arm))
            layout.label(text=arm.name if count == 1 else f"Whole ped ({count} skeletons)", icon="ARMATURE_DATA")

        layout.prop(settings, "search", text="", icon="VIEWZOOM")
        if settings.search:
            layout.label(text=f"{settings.total} of the game's dictionaries"
                              + (f", first {len(settings.results)} shown" if settings.total > len(settings.results)
                                 else ""))
            layout.template_list(SOLLUMZ_UL_rdr_anim_results.bl_idname, "", settings, "results", settings,
                                 "result_index", rows=5)
        layout.operator(SOLLUMZ_OT_rdr_anim_open.bl_idname, text="Open Your Own File", icon="FILEBROWSER")

        if settings.path:
            layout.label(text=settings.title, icon="FILE")
            layout.template_list(SOLLUMZ_UL_rdr_anim_clips.bl_idname, "", settings, "clips", settings,
                                 "clip_index", rows=7)

        if settings.message:
            box = layout.box()
            for i, line in enumerate(_wrap(settings.message, 46)):
                box.label(text=line, icon=("ERROR" if settings.failed else "INFO") if i == 0 else "BLANK1")

        if settings.loose:
            layout.operator(SOLLUMZ_OT_rdr_anim_fix_parts.bl_idname, icon="MODIFIER",
                            text=f"Fix {settings.loose} Part{'s' if settings.loose > 1 else ''} That Stay Behind")

        layers = layers_of(arm) if arm is not None else {}
        playing = context.screen is not None and context.screen.is_animation_playing
        row = layout.row(align=True)
        row.scale_y = 1.4
        control = SOLLUMZ_OT_rdr_anim_control.bl_idname
        row.operator(control, text="", icon="REW").action = "prev"
        sub = row.row(align=True)
        sub.enabled = bool(layers)
        sub.operator(control, text="Pause" if playing else "Play", icon="PAUSE" if playing else "PLAY").action = "play"
        sub.operator(control, text="Stop", icon="SNAP_FACE").action = "stop"
        row.operator(control, text="", icon="FF").action = "next"

        for key, label, icon in (("body", "Body", "ARMATURE_DATA"), ("face", "Face", "USER")):
            if key in layers:
                row = layout.row(align=True)
                row.label(text=f"{label}: {layers[key][1]}", icon=icon)
                row.operator(control, text="", icon="X").action = key
        if layers:
            layout.prop(context.scene, "frame_current", text="Frame")
        layout.prop(settings, "speed", slider=True)
        row = layout.row(align=True)
        row.prop(settings, "loop", toggle=True, icon="FILE_REFRESH")
        row.prop(settings, "faces", toggle=True, icon="USER")
        row = layout.row(align=True)
        row.prop(settings, "root_motion", toggle=True, icon="CON_FOLLOWPATH")
        row.prop(settings, "props", toggle=True, icon="MESH_CYLINDER")


def _wrap(text: str, width: int) -> list[str]:
    lines, line = [], ""
    for word in text.split():
        if line and len(line) + len(word) + 1 > width:
            lines.append(line)
            line = word
        else:
            line = f"{line} {word}".strip()
    return lines + [line]


# ---- loop off: stop at the end ----------------------------------------------------------

def _stop_at_end():
    context = bpy.context
    for window in context.window_manager.windows:
        if window.screen.is_animation_playing:
            with context.temp_override(window=window, screen=window.screen):
                bpy.ops.screen.animation_cancel(restore_frame=False)
                context.scene.frame_set(context.scene.frame_end)
    return None


@persistent
def _on_frame(scene, *_):
    settings = getattr(scene, "sz_rdr_anim", None)
    if settings is None or settings.loop or settings.target is None or STATE_PROP not in settings.target:
        return
    if scene.frame_current >= scene.frame_end and not bpy.app.timers.is_registered(_stop_at_end):
        bpy.app.timers.register(_stop_at_end, first_interval=0.0)


def register():
    bpy.types.Scene.sz_rdr_anim = PointerProperty(type=RDRAnimSettings)
    bpy.app.handlers.frame_change_post.append(_on_frame)


def unregister():
    if _on_frame in bpy.app.handlers.frame_change_post:
        bpy.app.handlers.frame_change_post.remove(_on_frame)
    del bpy.types.Scene.sz_rdr_anim

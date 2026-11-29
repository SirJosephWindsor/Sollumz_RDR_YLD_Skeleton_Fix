import bpy
from mathutils import Vector, Quaternion, Matrix
import math
import json
import re
from contextlib import contextmanager
from collections.abc import Iterator
import struct
from typing import Optional
from pathlib import Path
from xml.etree.ElementTree import tostring
from ..cwxml import clipdictionary as ycdxml
from ..sollumz_properties import SollumType, SollumzGame, import_export_current_game
from ..tools import jenkhash
from ..tools.blenderhelper import build_name_bone_map, build_bone_map
from ..tools.animationhelper import (
    Track,
    TrackFormat,
    TrackFormatMap,
    AnimationFlag,
    get_quantum_and_min_val,
    get_id_and_track_from_track_data_path,
    calculate_bone_space_transform_matrix,
    get_target_from_id,
    get_action_duration_frames,
    get_action_duration_secs,
    get_action_export_frame_count,
    action_fcurves,
)
from .properties import ClipAttribute, ClipTag, calculate_final_uv_transform_matrix
from . import rdr_tracks

from .. import logger


def parse_uv_transform_data_path(data_path: str) -> tuple[int, str]:
    # data_path = '...uv_transforms[123].property'

    # trim up to 'uv_transforms'
    data_path = data_path[data_path.index("uv_transforms") + len("uv_transforms"):]

    # extract transform index
    index_start = data_path.index("[") + 1
    index_end = data_path.index("]", index_start)
    index = int(data_path[index_start:index_end])

    # extract property name
    prop_start = data_path.index(".", index_end) + 1
    prop = data_path[prop_start:]

    return index, prop


TrackFramesData = list[Vector] | list[Quaternion] | list[float]
SequenceItems = dict[int, dict[Track, TrackFramesData]]


@contextmanager
def animation_export_context(
    context: bpy.types.Context,
    rig: bpy.types.Object,
    action: bpy.types.Action,
) -> Iterator[None]:
    """Evaluate only the assigned Action and restore the target and scene afterward."""
    existed = rig.animation_data is not None
    data = rig.animation_data_create()
    old_action, old_slot, old_nla = data.action, getattr(data, "action_slot", None), data.use_nla
    frame, subframe = context.scene.frame_current, context.scene.frame_subframe
    poses = [(bone, bone.matrix_basis.copy()) for bone in rig.pose.bones]
    object_basis = rig.matrix_basis.copy()
    try:
        data.use_nla = False
        data.action = action
        if hasattr(data, "action_slot") and len(action.slots):
            data.action_slot = action.slots[0]
        for bone, _ in poses:
            bone.matrix_basis = Matrix.Identity(4)
        yield
    finally:
        data.action = old_action
        if old_action and old_slot:
            data.action_slot = old_slot
        data.use_nla = old_nla
        rig.matrix_basis = object_basis
        for bone, basis in poses:
            bone.matrix_basis = basis
        context.scene.frame_set(frame, subframe=subframe)
        if not existed:
            rig.animation_data_clear()


def validate_rdr_animation_name(name: str) -> None:
    if not re.fullmatch(r"[a-z0-9_@+\-]{1,200}", name):
        raise ValueError("Names require lowercase letters, digits, _, @, + or - (max 200).")


def get_rdr_bone_tag(bone: bpy.types.Bone) -> int:
    # Sollumz stores the original game tag here. Blender bone indices are not game tags.
    if "rdr2_bone_tag" in bone:
        tag = bone["rdr2_bone_tag"]
    elif hasattr(bone, "bone_properties"):
        tag = bone.bone_properties.tag
    else:
        raise ValueError(f"Bone '{bone.name}' has no RDR2 tag. Import an RDR armature with Sollumz.")
    if not isinstance(tag, int) or not 0 <= tag <= 65535:
        raise ValueError(f"Bone '{bone.name}' has an invalid tag.")
    return tag


def decompose_animation_transform(matrix: Matrix, label: str) -> tuple[Vector, Quaternion, Vector]:
    position, rotation, scale = matrix.decompose()
    rotation.normalize()
    rebuilt = Matrix.LocRotScale(position, rotation, scale)
    if max(abs(matrix[r][c] - rebuilt[r][c]) for r in range(4) for c in range(4)) > 1e-4:
        raise ValueError(f"{label}: shear cannot be represented by game animation tracks.")
    if matrix.determinant() <= 0:
        raise ValueError(f"{label}: mirrored or singular transforms are unsupported.")
    values = position, rotation, scale
    if not all(math.isfinite(v) for row in values for v in row):
        raise ValueError(f"{label}: transform contains non-finite values.")
    return values


def sequence_items_from_armature(
    context: bpy.types.Context,
    armature: bpy.types.Object,
    frame_start: float,
    frame_end: float,
    sample_step: float = 1.0,
) -> SequenceItems:
    """Bake the assigned skeleton into native Sollumz bone/track sequence items."""
    if armature is None or armature.type != "ARMATURE":
        raise ValueError("Assign an RDR armature target to the Animation.")
    if armature.mode == "EDIT" or armature.data.pose_position != "POSE":
        raise ValueError("Use Object/Pose mode and the armature's Pose Position.")
    if not math.isfinite(sample_step) or sample_step <= 0:
        raise ValueError("Sample interval must be finite and positive.")
    intervals = (frame_end - frame_start) / sample_step
    if abs(intervals - round(intervals)) > 1e-4:
        raise ValueError("Frame range must contain a whole number of sample intervals.")
    frame_count = round(intervals) + 1
    if not 2 <= frame_count <= 65535:
        raise ValueError("Export range must contain 2..65535 frames, including the final sample.")
    fps = context.scene.render.fps / context.scene.render.fps_base / sample_step
    if not math.isfinite(fps) or not 0 < fps <= 1000:
        raise ValueError("Scene FPS must be finite and between 0 and 1000.")

    # The Animation target owns the exported skeleton, regardless of bone collections.
    tagged = sorted((get_rdr_bone_tag(bone), bone.name) for bone in armature.data.bones)
    if not tagged or len({tag for tag, _ in tagged}) != len(tagged):
        raise ValueError("The Animation target skeleton must contain bones with unique RDR2 tags.")
    bone_tracks = (Track.BonePosition, Track.BoneRotation, Track.BoneScale)
    tracks = {(tag, track): [] for tag, _ in tagged for track in bone_tracks}
    mover_positions = []
    mover_rotations = []
    has_root_motion = False
    identity = Matrix.Identity(4)
    # A game animation's mover is imported onto the object's delta transforms. The game's mover
    # is absolute (a scene animation places the actor in the scene and turns it), so when those
    # curves exist they are written as they are, even when static, instead of as motion
    # relative to the first frame.
    rig_action = armature.animation_data.action if armature.animation_data else None
    delta_mover = rig_action is not None and any(
        fc.data_path in ("delta_location", "delta_rotation_quaternion") for fc in action_fcurves(rig_action))
    scene = context.scene
    original_frame, original_subframe = scene.frame_current, scene.frame_subframe
    try:
        initial_world = None
        for index in range(frame_count):
            frame = frame_start + index * sample_step
            whole_frame = math.floor(frame)
            scene.frame_set(whole_frame, subframe=frame - whole_frame)
            evaluated = armature.evaluated_get(context.evaluated_depsgraph_get())
            if initial_world is None:
                initial_world = evaluated.matrix_world.copy()
                if abs(initial_world.determinant()) < 1e-12:
                    raise ValueError("Armature object transform is singular.")
            for tag, name in tagged:
                bone = evaluated.pose.bones[name]
                # RDR's SKEL_ROOT bind orientation is not an animation orientation: the supplied
                # male YFT binds it at 180 degrees around Z, while native clips use identity.
                # Export its animated delta; other bones use absolute parent-local transforms.
                if tag == 0 and bone.parent is None:
                    local = bone.bone.matrix_local.inverted() @ bone.matrix
                else:
                    local = bone.parent.matrix.inverted() @ bone.matrix if bone.parent else bone.matrix.copy()
                components = decompose_animation_transform(local, f"Bone '{name}', frame {frame}")
                for track, component in zip(bone_tracks, components):
                    tracks[(tag, track)].append(component)
            world_delta = initial_world.inverted() @ evaluated.matrix_world
            position, rotation, scale = decompose_animation_transform(world_delta, f"Object, frame {frame}")
            if max(abs(v - 1) for v in scale) > 1e-5:
                raise ValueError("Animated armature object scale is unsupported. Animate bones instead.")
            if delta_mover:
                mover_positions.append(evaluated.delta_location.copy())
                q = evaluated.delta_rotation_quaternion.copy()
                mover_rotations.append(q.normalized() if q.magnitude > 1e-9 else Quaternion())
                has_root_motion = True
            else:
                mover_positions.append(position)
                mover_rotations.append(rotation)
                if max(abs(world_delta[r][c] - identity[r][c]) for r in range(4) for c in range(4)) > 1e-5:
                    has_root_motion = True
    finally:
        scene.frame_set(original_frame, subframe=original_subframe)

    # Detect evaluated object motion, including constraints and drivers, relative to the first sample.
    action = armature.animation_data.action if armature.animation_data else None
    if has_root_motion:
        tracks[(0, Track.MoverPosition)] = mover_positions
        tracks[(0, Track.MoverRotation)] = mover_rotations

    # Keep keyed bones and evaluated motion from constraints/drivers; omit static unkeyed bones.
    keyed_paths = set()
    keyed_props = set()
    if action is not None:
        for fcurve in action_fcurves(action):
            if not fcurve.keyframe_points and not fcurve.sampled_points:
                continue
            # Only transform curves mark a bone as animated: curves on a bone's custom properties
            # (imported float tracks land on SKEL_ROOT) must not add root tracks to a face clip.
            match = re.match(r'^(pose\.bones\["(?:\\.|[^"\\])*"\])\.(location|rotation_quaternion|rotation_euler|'
                             r'rotation_axis_angle|scale)$', fcurve.data_path)
            if match:
                keyed_paths.add(match.group(1))
                keyed_props.add((match.group(1), match.group(2)))
    exported_bones = set()
    for tag, name in tagged:
        if armature.pose.bones[name].path_from_id() in keyed_paths:
            exported_bones.add(tag)
            continue
        if name.startswith(("RB_", "IK_")):
            # Roll and IK helper bones are driven by the game itself (expressions, IK). The
            # add-on's preview rig moves them with constraints; that is not animation to export.
            continue
        for track in bone_tracks:
            values = tracks[(tag, track)]
            first = values[0]
            if track == Track.BoneRotation:
                changed = any(min(max(abs(a - b) for a, b in zip(first, value)),
                                  max(abs(a + b) for a, b in zip(first, value))) > 1e-5 for value in values[1:])
            else:
                changed = any(max(abs(a - b) for a, b in zip(first, value)) > 1e-5 for value in values[1:])
            if changed:
                exported_bones.add(tag)
                break
    # Like the game's own files: rotations for every exported bone, but a position only where
    # it leaves the bone's rest offset (and always for SKEL_ROOT), and a scale only where it is
    # not 1. Writing the rest offset of every bone would force this skeleton's proportions
    # onto every ped that plays the animation.
    rest_positions = {}
    rest_rotations = {}
    names = dict(tagged)
    for tag, name in tagged:
        bone = armature.data.bones[name]
        rest = bone.parent.matrix_local.inverted() @ bone.matrix_local if bone.parent else bone.matrix_local
        rest_positions[tag] = rest.to_translation()
        rest_rotations[tag] = Quaternion() if (tag == 0 and bone.parent is None) else rest.to_quaternion()

    def _keep(key) -> bool:
        tag, track = key
        if track in (Track.MoverPosition, Track.MoverRotation):
            return True
        if tag not in exported_bones:
            return False
        values = tracks[key]
        if track == Track.BonePosition:
            if tag == 0:
                return True
            rest = rest_positions[tag]
            return any(max(abs(a - b) for a, b in zip(value, rest)) > 1e-4 for value in values)
        if track == Track.BoneScale:
            return any(max(abs(a - 1.0) for a in value) > 1e-4 for value in values)
        if track == Track.BoneRotation:
            # a bone keyed only on its position (an IK target in a game animation) keeps no
            # rotation track as long as its rotation stays at rest
            path = armature.pose.bones[names[tag]].path_from_id()
            rotation_keyed = any((path, p) in keyed_props for p in
                                 ("rotation_quaternion", "rotation_euler", "rotation_axis_angle"))
            if path in keyed_paths and not rotation_keyed:
                rest = rest_rotations[tag]
                return any(abs(abs(value.dot(rest)) - 1.0) > 1e-6 for value in values)
        return True

    tracks = {key: values for key, values in tracks.items() if _keep(key)}
    if not tracks:
        raise ValueError("Animation has no keyed bones, evaluated bone motion or object root motion.")

    # Maintain quaternion hemisphere continuity before compression or interpolation.
    for key, values in tracks.items():
        if key[1] not in (Track.BoneRotation, Track.MoverRotation):
            continue
        previous = None
        for value in values:
            if previous is not None and previous.dot(value) < 0:
                value.negate()
            previous = value
    sequence_items: SequenceItems = {}
    for (bone_id, track), frames_data in tracks.items():
        sequence_items.setdefault(bone_id, {})[track] = frames_data
    return sequence_items


def sequence_items_from_action(
        action: bpy.types.Action,
        target_id: bpy.types.ID,
        frame_count: Optional[int] = None,
) -> SequenceItems:
    action_frame_range = action.frame_range
    export_frame_count = frame_count or get_action_export_frame_count(action)
    if import_export_current_game() == SollumzGame.RDR:
        target = get_target_from_id(target_id)
        if not isinstance(target_id, bpy.types.Armature) or target is None:
            raise ValueError("RDR YCD requires an armature target and Action for each Animation.")
        if export_frame_count < 2:
            raise ValueError("Animation needs at least two keyed frames.")
        sample_step = (action_frame_range[1] - action_frame_range[0]) / (export_frame_count - 1)
        with animation_export_context(bpy.context, target, action):
            return sequence_items_from_armature(bpy.context, target, *action_frame_range, sample_step=sample_step)

    def _export_frame_to_action_frame(frame_index: int) -> float:
        export_last_frame_index = export_frame_count - 1
        return action_frame_range[0] + (frame_index / export_last_frame_index) * (action_frame_range[1] - action_frame_range[0])

    target = get_target_from_id(target_id)
    target_is_armature = isinstance(target_id, bpy.types.Armature)
    target_is_camera = isinstance(target_id, bpy.types.Camera)
    if target_is_armature:
        bone_name_map = build_name_bone_map(target)
        bone_map = build_bone_map(target)
    else:
        bone_name_map = None
        bone_map = None

    uv_transforms_fcurves = {}

    sequence_items: SequenceItems = {}
    for fcurve in action_fcurves(action):
        data_path = fcurve.data_path
        bone_id_track_pair = get_id_and_track_from_track_data_path(data_path, target_id, bone_name_map)
        if bone_id_track_pair is None:
            logger.warning(f"Channel '{data_path}' in action '{action.name}' is unsupported, skipping...")
            continue

        bone_id, track = bone_id_track_pair
        if track == Track.UVTransforms:
            if bone_id not in uv_transforms_fcurves:
                uv_transforms_fcurves[bone_id] = []
            uv_transforms_fcurves[bone_id].append(fcurve)
            continue  # UV transforms are handled later

        comp_index = fcurve.array_index
        track_format = TrackFormatMap[track]

        if bone_id not in sequence_items:
            sequence_items[bone_id] = {}

        bone_sequences = sequence_items[bone_id]

        if track not in bone_sequences:
            if track_format == TrackFormat.Vector3:
                # TODO: defaults should be kept in-sync with the properties defaults in AnimationTracks, refactor this
                #  once we add more defaults to avoid duplication
                if track == Track.UV0:
                    default_vec = (1.0, 0.0, 0.0)
                elif track == Track.UV1:
                    default_vec = (0.0, 1.0, 0.0)
                else:
                    default_vec = (0.0, 0.0, 0.0)
                bone_sequences[track] = [Vector(default_vec) for _ in range(export_frame_count)]
            elif track_format == TrackFormat.Quaternion:
                bone_sequences[track] = [Quaternion((1.0, 0.0, 0.0, 0.0)) for _ in range(export_frame_count)]
            elif track_format == TrackFormat.Float:
                bone_sequences[track] = [0.0] * export_frame_count

        track_sequence = bone_sequences[track]
        for frame_id in range(export_frame_count):
            value = fcurve.evaluate(_export_frame_to_action_frame(frame_id))
            if track_format == TrackFormat.Float:
                track_sequence[frame_id] = value
            else:
                track_sequence[frame_id][comp_index] = value

    if target_is_armature:
        # transform bones from pose space to local space
        for bone_id, bone_sequences in sequence_items.items():
            transform_mat = calculate_bone_space_transform_matrix(bone_map.get(bone_id, None), None)

            if Track.BonePosition in bone_sequences:
                vecs = bone_sequences[Track.BonePosition]
                for i in range(export_frame_count):
                    vecs[i] = transform_mat @ vecs[i]

            if Track.BoneRotation in bone_sequences:
                quats = bone_sequences[Track.BoneRotation]
                for i in range(export_frame_count):
                    quats[i].rotate(transform_mat)

    if target_is_camera:
        # see animationhelper.transform_camera_rotation_quaternion
        angle_delta = math.radians(-90.0)
        x_axis = Vector((1.0, 0.0, 0.0))
        for bone_id, bone_sequences in sequence_items.items():
            if Track.CameraRotation in bone_sequences:
                quats = bone_sequences[Track.CameraRotation]
                for i in range(export_frame_count):
                    x_axis_local = quats[i] @ x_axis
                    quats[i].rotate(Quaternion(x_axis_local, angle_delta))

    if target_id is not None and len(uv_transforms_fcurves) > 0:
        # copy the UV transforms defined by the user to apply f-curves on them without modifying the original ones
        uv_transforms = target.export_uv_transforms
        uv_transforms.clear()
        for uv_transform in target.animation_tracks.uv_transforms:
            uv_transform_copy = uv_transforms.add()
            uv_transform_copy.update_uv_transform_matrix_on_change = False
            uv_transform_copy.copy_from(uv_transform)

        for bone_id, fcurves in uv_transforms_fcurves.items():
            if bone_id not in sequence_items:
                sequence_items[bone_id] = {}

            bone_sequences = sequence_items[bone_id]

            # compute uv0/uv1 from uv_transform
            bone_sequences[Track.UV0] = [Vector((0.0, 0.0, 0.0)) for _ in range(export_frame_count)]
            bone_sequences[Track.UV1] = [Vector((0.0, 0.0, 0.0)) for _ in range(export_frame_count)]
            uv0_sequence = bone_sequences[Track.UV0]
            uv1_sequence = bone_sequences[Track.UV1]
            for frame_id in range(export_frame_count):
                # apply f-curves to UV transforms
                for fcurve in fcurves:
                    value = fcurve.evaluate(_export_frame_to_action_frame(frame_id))
                    transform_index, prop_name = parse_uv_transform_data_path(fcurve.data_path)

                    prop = getattr(uv_transforms[transform_index], prop_name)
                    if isinstance(prop, float):
                        setattr(uv_transforms[transform_index], prop_name, value)
                    else:  # Vector
                        comp_index = fcurve.array_index
                        prop[comp_index] = value

                mat = calculate_final_uv_transform_matrix(uv_transforms)
                uv0_sequence[frame_id][0] = mat[0][0]
                uv0_sequence[frame_id][1] = mat[0][1]
                uv0_sequence[frame_id][2] = mat[0][2]
                uv1_sequence[frame_id][0] = mat[1][0]
                uv1_sequence[frame_id][1] = mat[1][1]
                uv1_sequence[frame_id][2] = mat[1][2]

        uv_transforms.clear()

    # "Flickering bug" fix - killso:
    # This bug is caused by interpolation algorithm used in GTA
    # which is not slerp, but straight interpolation of every value
    # and this leads to incorrect results in cases if dot(this, next) < 0
    # This is correct "Quaternion Lerp" algorithm:
    # if (Dot(start, end) >= 0f)
    # {
    #   result.X = (1 - amount) * start.X + amount * end.X
    #   ...
    # }
    # else
    # {
    #   result.X = (1 - amount) * start.X - amount * end.X
    #   ...
    # }
    # (Statement difference is only substracting instead of adding)
    # But GTA algorithm doesn't have Dot check,
    # resulting all values that are not passing this statement to "lag" in game.
    # (because of incorrect interpolation direction)
    # So what we do is make all values to pass Dot(start, end) >= 0f statement
    quaternion_tracks = list(map(lambda kvp: kvp[0],
                                 filter(lambda kvp: kvp[1] == TrackFormat.Quaternion,
                                        TrackFormatMap.items())))
    for bone_id, bone_sequences in sequence_items.items():
        for track in quaternion_tracks:
            quats = bone_sequences.get(track, None)
            if quats is None:
                continue

            for i in range(1, export_frame_count):
                if quats[i - 1].dot(quats[i]) < 0:
                    quats[i] *= -1
    # WARNING: ANY OPERATION WITH ROTATION WILL CAUSE SIGN CHANGE. PROCEED ANYTHING BEFORE FIX.

    return sequence_items


def build_values_channel(
    values: list[float],
    uniq_values: list[float],
    indirect_percentage: float = 0.1
) -> ycdxml.ChannelsList.Channel:
    if import_export_current_game() == SollumzGame.RDR:
        if len(uniq_values) == 1:
            channel = ycdxml.ChannelsList.StaticFloat()
            channel.value = uniq_values[0]
        else:
            # CodeX XML import cannot reconstruct quantized channel settings.
            channel = ycdxml.ChannelsList.RawFloat()
            channel.values = values
        return channel

    values_len_percentage = len(uniq_values) / len(values)

    if len(uniq_values) == 1:
        channel = ycdxml.ChannelsList.StaticFloat()

        channel.value = uniq_values[0]
    elif values_len_percentage <= indirect_percentage:
        channel = ycdxml.ChannelsList.IndirectQuantizeFloat()

        min_value, quantum = get_quantum_and_min_val(uniq_values)

        channel.values = uniq_values
        channel.offset = min_value
        channel.quantum = quantum

        for value in values:
            channel.frames.append(uniq_values.index(value))
    else:
        channel = ycdxml.ChannelsList.QuantizeFloat()

        min_value, quantum = get_quantum_and_min_val(values)

        channel.values = values
        channel.offset = min_value
        channel.quantum = quantum

    # TODO: decide when RawFloat is needed (quantizefloat may compress values too much)
    # else:
    #     channel = ycdxml.ChannelsList.RawFloat()
    #     channel.values = values

    return channel


def sequence_data_from_frames_data(
    track: Track,
    frames_data: TrackFramesData
) -> ycdxml.Animation.SequenceDataList.SequenceData:
    is_rdr = import_export_current_game() == SollumzGame.RDR
    sequence_data_type = ycdxml.RDRAnimation.SequenceDataList if is_rdr else ycdxml.Animation.SequenceDataList
    sequence_data = sequence_data_type.SequenceData()

    track_format = TrackFormatMap[track]

    if track_format == TrackFormat.Vector3:
        values_x = []
        values_y = []
        values_z = []

        for vector in frames_data:
            values_x.append(vector.x)
            values_y.append(vector.y)
            values_z.append(vector.z)

        uniq_x = list(set(values_x))
        len_uniq_x = len(uniq_x)

        uniq_y = list(set(values_y))
        len_uniq_y = len(uniq_y)

        uniq_z = list(set(values_z))
        len_uniq_z = len(uniq_z)

        if len_uniq_x == 1 and len_uniq_y == 1 and len_uniq_z == 1:
            channel = ycdxml.ChannelsList.StaticVector3()
            channel.value = frames_data[0]

            sequence_data.channels.append(channel)
        else:
            sequence_data.channels.append(build_values_channel(values_x, uniq_x))
            sequence_data.channels.append(build_values_channel(values_y, uniq_y))
            sequence_data.channels.append(build_values_channel(values_z, uniq_z))
    elif track_format == TrackFormat.Quaternion and is_rdr:
        # The game's layouts: StaticQuaternion or three floats + CachedQuaternion1 (never four floats).
        for channel in rdr_tracks.quaternion_channels([(q.x, q.y, q.z, q.w) for q in frames_data]):
            sequence_data.channels.append(channel)
    elif track_format == TrackFormat.Quaternion:
        values_x = []
        values_y = []
        values_z = []
        values_w = []

        for quat in frames_data:
            values_x.append(quat.x)
            values_y.append(quat.y)
            values_z.append(quat.z)
            values_w.append(quat.w)

        uniq_x = list(set(values_x))
        len_uniq_x = len(uniq_x)

        uniq_y = list(set(values_y))
        len_uniq_y = len(uniq_y)

        uniq_z = list(set(values_z))
        len_uniq_z = len(uniq_z)

        uniq_w = list(set(values_w))
        len_uniq_w = len(uniq_w)

        static_rotation = len_uniq_x == 1 and len_uniq_y == 1 and len_uniq_z == 1 and len_uniq_w == 1
        if is_rdr:
            quat = frames_data[0]
            reconstructed_w = math.sqrt(max(0, 1 - quat.x * quat.x - quat.y * quat.y - quat.z * quat.z))
            static_rotation = static_rotation and quat.w >= 0.25 and abs(reconstructed_w - quat.w) < 1e-6
        if static_rotation:
            channel = ycdxml.ChannelsList.StaticQuaternion()
            channel.value = frames_data[0]

            sequence_data.channels.append(channel)
        else:
            sequence_data.channels.append(build_values_channel(values_x, uniq_x))
            sequence_data.channels.append(build_values_channel(values_y, uniq_y))
            sequence_data.channels.append(build_values_channel(values_z, uniq_z))
            sequence_data.channels.append(build_values_channel(values_w, uniq_w))
    elif track_format == TrackFormat.Float:
        values = frames_data
        uniq = list(set(values))
        sequence_data.channels.append(build_values_channel(values, uniq))

    return sequence_data


def animation_from_object(animation_obj: bpy.types.Object) -> Optional[ycdxml.Animation]:
    animation_properties = animation_obj.animation_properties
    action = animation_properties.action
    is_rdr = import_export_current_game() == SollumzGame.RDR
    if action is None:
        raise ValueError(f"Animation '{animation_obj.name}' has no assigned Action.")
    export_frame_count = get_action_export_frame_count(action)
    kept = rdr_tracks.stored(animation_obj) if is_rdr else None
    action_is_empty = export_frame_count == 0
    if action_is_empty and kept is not None:
        # Only tracks Blender does not show (a face clip): keep the game's length.
        export_frame_count = max(int(kept["frames"]), 2)
    elif action_is_empty:
        logger.error(f"Action '{action.name}' has no keyframes. Used by animation '{animation_obj.name}'. Cannot export empty action.")
        return None
    elif is_rdr:
        # An imported game animation whose length is unchanged keeps the game's frame count
        # (its own frame rate) instead of being resampled at the scene's.
        export_frame_count = rdr_tracks.remembered_frames(animation_obj) or export_frame_count

    animation_type = ycdxml.RDRAnimation if is_rdr else ycdxml.Animation
    animation = animation_type()
    animation.hash = animation_properties.hash
    if is_rdr:
        animation.hash = animation.hash.removeprefix("pack:/").removesuffix(".anim")
        validate_rdr_animation_name(animation.hash)
    animation.frame_count = export_frame_count
    # RDR2: one sequence, like the game's own files (single sequences of 2,000+ frames are
    # common); very long animations are split into overlapping 1,024-frame sequences.
    rdr_single = is_rdr and export_frame_count <= 1024
    rdr_stride = export_frame_count if rdr_single else 1023
    animation.sequence_frame_limit = rdr_stride if is_rdr else export_frame_count + 30
    if action_is_empty:
        animation.duration = float(kept["duration"])
    else:
        animation.duration = (rdr_tracks.remembered_duration(animation_obj) if is_rdr else None)             or get_action_duration_secs(action)
    animation.unknown10 = AnimationFlag.Default

    # signature: this value must be unique (used internally for animation caching)
    # TODO: CW should calculate this on import with the proper hash function
    animation.unknown1C = 0 if is_rdr else f"hash_{jenkhash.Generate(animation_properties.hash) + 1:08X}"

    target_id = animation_properties.target_id
    if action_is_empty:
        sequence_items = {}
    else:
        try:
            sequence_items = sequence_items_from_action(action, target_id, export_frame_count)
        except ValueError as ex:
            # A face clip: its Action only holds curves of kept tracks, no bone motion.
            if kept is None or "no keyed bones" not in str(ex):
                raise
            sequence_items = {}

    # (bone id, track id, type id, channels for frames [start, start + count))
    entries = []
    for bone_id, bones_data in sequence_items.items():
        for track, frames_data in bones_data.items():
            def _bone_channels(start, count, track=track, frames_data=frames_data):
                return sequence_data_from_frames_data(track, frames_data[start:start + count]).channels
            entries.append((bone_id, track.value, TrackFormatMap[track].value, _bone_channels))
    if kept is not None:
        # A kept track wins over the same track baked from the armature: kept tracks are game data
        # Blender cannot represent (a CachedQuaternion2 helper bone otherwise gets the rig's
        # constraint result instead).
        kept_entries = rdr_tracks.export_entries(kept, export_frame_count)
        kept_keys = {(e[0], e[1]) for e in kept_entries}
        entries = [e for e in entries if (e[0], e[1]) not in kept_keys]
        for bone_id, track_id, type_id, kind, cached, columns in kept_entries:
            def _kept_channels(start, count, kind=kind, cached=cached, columns=columns):
                return rdr_tracks.entry_channels(kind, cached, columns, start, count)
            entries.append((bone_id, track_id, type_id, _kept_channels))
    entries.sort(key=lambda e: e[0] | (e[1] << 16))
    for bone_id, track_id, type_id, _ in entries:
        if track_id in (Track.MoverPosition.value, Track.MoverRotation.value):
            animation.unknown10 |= AnimationFlag.RootMotion

        seq_bone_id = animation_type.BoneIdList.BoneId()
        seq_bone_id.bone_id = bone_id
        seq_bone_id.track = track_id
        seq_bone_id.format = type_id
        animation.bone_ids.append(seq_bone_id)

    sequence_starts = (range(0, export_frame_count - 1, rdr_stride) if is_rdr and not rdr_single else (0,))
    for start in sequence_starts:
        sequence = animation_type.SequenceList.Sequence()
        sequence.frame_count = (min(rdr_stride + 1, export_frame_count - start) if is_rdr and not rdr_single
                                else export_frame_count)
        for _, _, _, make_channels in entries:
            sequence_data = animation_type.SequenceDataList.SequenceData()
            for channel in make_channels(start, sequence.frame_count):
                sequence_data.channels.append(channel)
            sequence.sequence_data.append(sequence_data)
        sequence.hash = (jenkhash.GenerateData(tostring(sequence.to_xml())) or 1) if is_rdr else "hash_00000000"
        animation.sequences.append(sequence)

    # Get int value from enum, a bit junky...
    animation.unknown10 = animation.unknown10.value | (0x100 if is_rdr else 0)
    if is_rdr:
        animation.unknown1C = jenkhash.GenerateData(tostring(animation.to_xml())) or 1

    return animation


def clip_attribute_to_xml(attr: ClipAttribute) -> ycdxml.AttributesList.Attribute:
    if attr.type == "Float":
        xml_attr = ycdxml.AttributesList.FloatAttribute()
        xml_attr.value = attr.value_float
    elif attr.type == "Int":
        xml_attr = ycdxml.AttributesList.IntAttribute()
        xml_attr.value = attr.value_int
    elif attr.type == "Bool":
        xml_attr = ycdxml.AttributesList.BoolAttribute()
        xml_attr.value = 1 if attr.value_bool else 0
    elif attr.type == "Vector3":
        xml_attr = ycdxml.AttributesList.Vector3Attribute()
        xml_attr.value = Vector(attr.value_vec3)
        object.__setattr__(xml_attr, "value_w", attr.value_vec3_w)
    elif attr.type == "Vector4":
        xml_attr = ycdxml.AttributesList.Vector4Attribute()
        xml_attr.value = Vector(attr.value_vec4)
    elif attr.type == "String":
        xml_attr = ycdxml.AttributesList.StringAttribute()
        xml_attr.value = attr.value_string
    elif attr.type == "HashString":
        xml_attr = ycdxml.AttributesList.HashStringAttribute()
        xml_attr.value = attr.value_string
    elif attr.type == "Int128":
        xml_attr = ycdxml.AttributesList.Int128Attribute()
        xml_attr.value_low, xml_attr.value_high = parse_int128(attr.value_string)
    else:
        assert False, f"Unknown attribute type: {attr.type}"
    xml_attr.name_hash = attr.name
    return xml_attr


def parse_int128(text: str) -> tuple[int, int]:
    """'low high' -> two signed 64-bit halves (missing or invalid parts are 0)."""
    halves = []
    for part in (text or "").replace(",", " ").split()[:2]:
        try:
            value = int(part)
        except ValueError:
            value = 0
        halves.append(max(-(1 << 63), min((1 << 63) - 1, value)))
    halves += [0] * (2 - len(halves))
    return halves[0], halves[1]


def clip_attribute_calc_signature(attr: ClipAttribute) -> int:
    signature = jenkhash.name_to_hash(attr.name)
    if attr.type == "Float":
        signature = jenkhash.GenerateData(struct.pack("f", attr.value_float), seed=signature)
    elif attr.type == "Int":
        signature = jenkhash.GenerateData(struct.pack("i", attr.value_int), seed=signature)
    elif attr.type == "Bool":
        signature = jenkhash.GenerateData(struct.pack("?", attr.value_bool), seed=signature)
    elif attr.type == "Vector3":
        vec3 = attr.value_vec3
        signature = jenkhash.GenerateData(struct.pack("3f", vec3[0], vec3[1], vec3[2]), seed=signature)
    elif attr.type == "Vector4":
        vec4 = attr.value_vec4
        signature = jenkhash.GenerateData(struct.pack("4f", vec4[0], vec4[1], vec4[2], vec4[3]), seed=signature)
    elif attr.type == "String":
        signature = jenkhash.Generate(attr.value_string, seed=signature)
    elif attr.type == "HashString":
        signature = jenkhash.name_to_hash(attr.value_string)
    elif attr.type == "Int128":
        signature = jenkhash.GenerateData(struct.pack("<2q", *parse_int128(attr.value_string)), seed=signature)
    else:
        assert False, f"Unknown attribute type: {attr.type}"

    return signature


# TODO: these calc_signature functions try to reproduce the original
#  calculations but currently do not match the expected results, investigate.
#  Should be good enough for now
def clip_property_calc_signature(prop: ClipAttribute) -> int:
    signature = jenkhash.name_to_hash(prop.name)
    for attr in prop.attributes:
        attr_signature = clip_attribute_calc_signature(attr)
        signature = jenkhash.GenerateData(struct.pack("I", attr_signature), seed=signature)

    return signature


def clip_tag_calc_signature(tag: ClipTag) -> int:
    import zlib

    signature = jenkhash.name_to_hash(tag.name)
    for attr in tag.attributes:
        attr_signature = clip_attribute_calc_signature(attr)
        signature = jenkhash.GenerateData(struct.pack("I", attr_signature), seed=signature)

    signature = zlib.crc32(struct.pack("f", tag.start_phase), jenkhash.name_to_hash(tag.name) ^ signature)
    signature = zlib.crc32(struct.pack("f", tag.end_phase), signature)
    return signature


def clip_from_object(clip_obj: bpy.types.Object) -> ycdxml.Clip:
    clip_properties = clip_obj.clip_properties
    is_rdr = import_export_current_game() == SollumzGame.RDR
    if is_rdr and not clip_properties.animations:
        raise ValueError("RDR clip requires at least one Animation link.")

    if is_rdr and (not math.isfinite(clip_properties.duration) or clip_properties.duration <= 0):
        raise ValueError("Clip duration must be positive.")

    is_single_animation = len(clip_properties.animations) == 1
    if is_rdr:
        # Every clip in the game's files is a Multi clip (36,020 of 36,020 in 1,546 dictionaries);
        # a one-animation clip is written as a Multi clip with one part.
        is_single_animation = False

    if is_single_animation:
        xml_clip = ycdxml.RDRClip() if is_rdr else ycdxml.ClipsList.ClipAnimation()
        clip_animation_property = clip_properties.animations[0]
        animation_properties = clip_animation_property.animation.animation_properties
        duration_frames = get_action_duration_frames(animation_properties.action)
        duration_secs = get_action_duration_secs(animation_properties.action)

        xml_clip.animation_hash = animation_properties.hash
        xml_clip.start_time = (clip_animation_property.start_frame / duration_frames) * duration_secs
        xml_clip.end_time = (clip_animation_property.end_frame / duration_frames) * duration_secs
        if is_rdr:
            first, last = animation_properties.action.frame_range
            if (clip_animation_property.start_frame < first - 1e-4
                    or clip_animation_property.end_frame > last + 1e-4
                    or clip_animation_property.end_frame <= clip_animation_property.start_frame):
                raise ValueError("Clip frame range must lie inside its Action keyed range.")
            if not math.isfinite(clip_properties.duration) or clip_properties.duration <= 0:
                raise ValueError("Clip duration must be positive.")
            xml_clip.animation_hash = animation_properties.hash.removeprefix("pack:/").removesuffix(".anim")
            xml_clip.start_time -= first * duration_secs / duration_frames
            xml_clip.end_time -= first * duration_secs / duration_frames

        clip_animation_duration = xml_clip.end_time - xml_clip.start_time
        xml_clip.rate =  clip_animation_duration / clip_properties.duration
    else:
        xml_clip = ycdxml.RDRMultiClip() if is_rdr else ycdxml.ClipsList.ClipAnimationList()
        if not is_rdr:
            xml_clip.duration = clip_properties.duration
        parts = {}

        for clip_animation_property in clip_properties.animations:
            clip_animation = ycdxml.RDRMultiClipAnimation() if is_rdr else ycdxml.ClipAnimationsList.ClipAnimation()

            animation_properties = clip_animation_property.animation.animation_properties
            if is_rdr:
                first, last, duration_frames, duration_secs = rdr_tracks.timing(clip_animation_property.animation)
                if duration_frames <= 0:
                    raise ValueError(f"Animation '{clip_animation_property.animation.name}' has no length "
                                     f"(its Action has no keyframes).")
            else:
                duration_frames = get_action_duration_frames(animation_properties.action)
                duration_secs = get_action_duration_secs(animation_properties.action)

            clip_animation.animation_hash = animation_properties.hash
            clip_animation.start_time = (clip_animation_property.start_frame / duration_frames) * duration_secs
            clip_animation.end_time = (clip_animation_property.end_frame / duration_frames) * duration_secs

            clip_animation_duration = clip_animation.end_time - clip_animation.start_time
            clip_animation.rate = clip_animation_duration / clip_properties.duration

            if is_rdr:
                # link frames are stored in single precision: allow for that on long animations
                tolerance = max(1e-4, abs(last) * 1e-6)
                if (clip_animation_property.start_frame < first - tolerance
                        or clip_animation_property.end_frame > last + tolerance
                        or clip_animation_property.end_frame <= clip_animation_property.start_frame):
                    raise ValueError(f"Clip '{clip_obj.name}': the frame range of its link to "
                                     f"'{clip_animation_property.animation.name}' "
                                     f"({clip_animation_property.start_frame:g}-{clip_animation_property.end_frame:g}) "
                                     f"must lie inside the animation's range ({first:g}-{last:g}).")
                clip_animation.animation_hash = animation_properties.hash.removeprefix("pack:/").removesuffix(".anim")
                clip_animation.start_time -= first * duration_secs / duration_frames
                clip_animation.end_time -= first * duration_secs / duration_frames
                part_index = clip_animation_property.rdr_part_index
                part_duration = clip_animation_property.rdr_part_duration or clip_properties.duration
                if not math.isfinite(part_duration) or part_duration <= 0:
                    raise ValueError("RDR multi-clip part duration must be positive.")
                if part_index not in parts:
                    part = ycdxml.RDRMultiClipPart()
                    part.duration = part_duration
                    parts[part_index] = part
                elif not math.isclose(parts[part_index].duration, part_duration, abs_tol=1e-4):
                    raise ValueError("Links in the same RDR part must have the same duration.")
                clip_animation.rate = (clip_animation_property.rdr_speed
                                       or (clip_animation.end_time - clip_animation.start_time) / part_duration)
                for value in json.loads(clip_animation_property.rdr_unknown_10 or "[]"):
                    if len(value) != 4 or not all(math.isfinite(component) for component in value):
                        raise ValueError("RDR Unknown_10 entries require four finite components.")
                    clip_animation.unknown_10.append(ycdxml.Vector4Property("Item", Vector(value)))
                parts[part_index].clips.append(clip_animation)
            else:
                xml_clip.animations.append(clip_animation)
        if is_rdr:
            if sorted(parts) != list(range(len(parts))):
                raise ValueError("RDR part indices must be consecutive, starting at zero.")
            for part_index in sorted(parts):
                xml_clip.parts.append(parts[part_index])
            if not math.isclose(xml_clip.duration, clip_properties.duration, abs_tol=1e-4):
                raise ValueError("RDR clip duration must equal the sum of its part durations.")

    xml_clip.hash = clip_properties.hash
    xml_clip.name = "pack:/" + clip_properties.name
    xml_clip.unknown30 = 0
    if is_rdr:
        xml_clip.hash = xml_clip.hash.removeprefix("pack:/").removesuffix(".clip")
        validate_rdr_animation_name(xml_clip.hash)

    for tag in clip_properties.tags:
        xml_tag = ycdxml.RDRTag() if is_rdr else ycdxml.Clip.TagList.Tag()
        xml_tag.name_hash = tag.name
        xml_tag.unk_hash = f"hash_{clip_tag_calc_signature(tag):08X}"
        if is_rdr:
            # unchanged game tags keep the game's own signature (the formula below is only close)
            xml_tag.unk_hash = rdr_tracks.kept_signature(tag, True) or clip_tag_calc_signature(tag) or 1
        xml_tag.start_phase = tag.start_phase
        xml_tag.end_phase = tag.end_phase
        for attr in tag.attributes:
            xml_tag.attributes.append(clip_attribute_to_xml(attr))
        xml_clip.tags.append(xml_tag)
    xml_clip.tags.sort(key=lambda t: t.start_phase)

    for prop in clip_properties.properties:
        xml_prop = ycdxml.RDRProperty() if is_rdr else ycdxml.Property()
        xml_prop.name_hash = prop.name
        xml_prop.unk_hash = f"hash_{clip_property_calc_signature(prop):08X}"
        if is_rdr:
            xml_prop.unk_hash = rdr_tracks.kept_signature(prop, False) or clip_property_calc_signature(prop) or 1
        for attr in prop.attributes:
            xml_prop.attributes.append(clip_attribute_to_xml(attr))
        xml_clip.properties.append(xml_prop)

    return xml_clip


def clip_dictionary_from_object(obj: bpy.types.Object) -> Optional[ycdxml.ClipDictionary]:
    is_rdr = import_export_current_game() == SollumzGame.RDR
    clip_dictionary = ycdxml.RDRClipDictionary() if is_rdr else ycdxml.ClipDictionary()
    if is_rdr:
        clip_dictionary.name = obj.name
        clip_dictionary.anim_dict.name = obj.name

    animations_obj = None
    clips_obj = None

    for child_obj in obj.children:
        if child_obj.sollum_type == SollumType.ANIMATIONS:
            animations_obj = child_obj
        elif child_obj.sollum_type == SollumType.CLIPS:
            clips_obj = child_obj

    any_animation_export_failed = False
    if animations_obj is None or clips_obj is None:
        raise ValueError("Clip dictionary requires Animations and Clips containers.")
    animation_objects = set(animations_obj.children)
    if is_rdr:
        for clip_obj in clips_obj.children:
            for link in clip_obj.clip_properties.animations:
                if link.animation not in animation_objects:
                    raise ValueError("Clip must link an Animation in this dictionary's Animations container.")
    for animation_obj in animations_obj.children:
        animation = animation_from_object(animation_obj)
        if animation is None:
            any_animation_export_failed = True
            continue

        clip_dictionary.animations.append(animation)
        if is_rdr:
            if sum(existing.hash == animation.hash for existing in clip_dictionary.animations) > 1:
                raise ValueError("Duplicate Animation hash/name.")
            entry = ycdxml.RDRAnimationLookup()
            entry.name = animation.hash
            clip_dictionary.animation_lookup.append(entry)

    if any_animation_export_failed:
        # If any animation had some error, it's not safe to continue exporting the clips
        return None

    for clip_obj in clips_obj.children:
        clip = clip_from_object(clip_obj)

        clip_dictionary.clips.append(clip)
        if is_rdr:
            if sum(existing.hash == clip.hash for existing in clip_dictionary.clips) > 1:
                raise ValueError("Duplicate Clip name.")
            clip.dictionary = clip_dictionary.name
            clip.unknown30 = jenkhash.GenerateData(tostring(clip.to_xml())) or 1

    if is_rdr and not clip_dictionary.animations:
        raise ValueError("Dictionary has no Actions.")

    return clip_dictionary


def export_ycd(obj: bpy.types.Object, filepath: str) -> bool:
    clip_dict = clip_dictionary_from_object(obj)
    if clip_dict is None:
        return False
    if isinstance(clip_dict, ycdxml.RDRClipDictionary):
        path = Path(filepath)
        if not path.name.lower().endswith(".ycd.xml"):
            raise ValueError("Output must end in .ycd.xml.")
        clip_dict.name = path.name[:-8]
        validate_rdr_animation_name(clip_dict.name)
        # every game file (and the working Emote Wheel mod) names its animation dictionary
        # "<clip dictionary>-0" and hashes that name
        clip_dict.anim_dict.name = clip_dict.name + "-0"
        for clip in clip_dict.clips:
            clip.dictionary = clip_dict.name
            clip.unknown30 = jenkhash.GenerateData(tostring(clip.to_xml())) or 1

    clip_dict.write_xml(filepath)
    if isinstance(clip_dict, ycdxml.RDRClipDictionary):
        from ..sollumz_preferences import get_export_settings
        from . import rdr_ycd_build
        settings = get_export_settings()
        if getattr(settings, "rdr_build_ycd", True):
            rdr_ycd_build.build(filepath, compress=getattr(settings, "rdr_ycd_compress", True))
    return True

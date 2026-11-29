"""RDR2 animation tracks that Blender does not show, and the game's channel layouts.

Kept tracks. An RDR2 animation holds more than bone transforms: face expression controls
(track 25), and tracks 7, 8, 24, 27, 33, 49, 52, 58-69, 138-140, 178, 179 whose meaning is
mostly unknown. Sollumz cannot show them on an armature, and before this they were dropped
on import, so a re-exported emote lost its face clips and an animation made only of face
tracks could not be exported at all. They are now stored on the Animation object when
imported (as per-frame values, property ``sz_rdr_kept_tracks``) and written back on
export, resampled when the Action's length changed.

Channel layouts. Everything written here uses layouts the game's own files use (checked on
1,546 game dictionaries): a rotation is a StaticQuaternion or three float channels plus a
CachedQuaternion1 that rebuilds the fourth component; the game never stores four plain
floats. Varying floats are written as RawFloat, which CodeX converts exactly; the add-on's
.ycd builder compresses them to the game's QuantizeFloat.
"""

import json
import math
from typing import Optional

from mathutils import Quaternion

from ..cwxml import clipdictionary as ycdxml

KEPT_TRACKS_PROP = "sz_rdr_kept_tracks"

# Bone transforms and the mover are baked from the armature; everything else is kept.
BAKED_TRACKS = {0, 1, 2, 5, 6}

STATIC_EPSILON = 1e-7


# ----------------------------------------------------------------------------- channel layouts

def float_channel(values: list[float]):
    first = values[0]
    if all(abs(v - first) <= STATIC_EPSILON for v in values):
        channel = ycdxml.RDRChannelsList.StaticFloat()
        channel.value = first
        return channel
    channel = ycdxml.RDRChannelsList.RawFloat()
    channel.values = list(values)
    return channel


def quaternion_channels(quats: list) -> list:
    """Channels for a rotation track, given per-frame (x, y, z, w) values.

    Static: one StaticQuaternion (stored with w >= 0, as the game's are). Otherwise the
    game's CachedQuaternion1 layout: the component that stays furthest from zero over the
    frames is rebuilt by the game (sqrt(1 - others^2), always positive), so every frame is
    flipped to keep it positive (q and -q are the same rotation), and the other three are
    stored in x, y, z, w order.
    """
    quats = [_normalized(q) for q in quats]
    first = quats[0]
    if all(max(abs(a - b) for a, b in zip(first, q)) <= STATIC_EPSILON for q in quats):
        q = first if first[3] >= 0 else tuple(-c for c in first)
        # Rebuilding w loses precision when it is small; use the cached layout then.
        if q[3] >= 0.25:
            channel = ycdxml.RDRChannelsList.StaticQuaternion()
            channel.value = Quaternion((q[3], q[0], q[1], q[2]))
            return [channel]

    # keep neighbouring frames in the same hemisphere first
    continuous = [quats[0]]
    for q in quats[1:]:
        prev = continuous[-1]
        if sum(a * b for a, b in zip(prev, q)) < 0:
            q = tuple(-c for c in q)
        continuous.append(q)
    best = max(range(4), key=lambda i: min(abs(q[i]) for q in continuous))
    stored = []
    for q in continuous:
        if q[best] < 0:
            q = tuple(-c for c in q)
        stored.append(q)
    channels = [float_channel([q[i] for q in stored]) for i in range(4) if i != best]
    cached = ycdxml.RDRChannelsList.CachedQuaternion1()
    cached.quat_index = best
    channels.append(cached)
    return channels


def _normalized(q) -> tuple:
    q = tuple(float(c) for c in q)
    length = math.sqrt(sum(c * c for c in q))
    if length < 1e-12:
        return (0.0, 0.0, 0.0, 1.0)
    return tuple(c / length for c in q)


# ----------------------------------------------------------------------------- import

def _channel_frame_value(channel, frame: int):
    """A float channel's value at a frame of its sequence (None for cached quaternions)."""
    kind = channel.type
    if kind == "StaticFloat":
        return float(channel.value)
    if kind in ("RawFloat", "QuantizeFloat", "LinearFloat", "IncrementalFloat"):
        return float(channel.values[frame % len(channel.values)]) if len(channel.values) else 0.0
    if kind == "IndirectQuantizeFloat":
        return float(channel.get_value(frame, []))
    return None


def _track_frame(sequence_data, frame: int) -> tuple[str, list[float], int]:
    """(kind, components, cached index) of one track at one frame.

    kind "quat": a full (x, y, z, w) rotation (StaticQuaternion or the CachedQuaternion1 layout).
    kind "c2":   the four float channels of a CachedQuaternion2 layout, kept as stored.
    kind "vec":  the float components in channel order (StaticVector3 counts as three).
    """
    channels = list(sequence_data.channels)
    types = [c.type for c in channels]
    if types == ["StaticQuaternion"]:
        q = channels[0].value
        return "quat", [q.x, q.y, q.z, q.w], -1
    if "CachedQuaternion1" in types:
        cached = channels[types.index("CachedQuaternion1")]
        floats = [_channel_frame_value(c, frame) for c in channels if c.type != "CachedQuaternion1"]
        floats = [0.0 if v is None else v for v in floats][:3]
        floats += [0.0] * (3 - len(floats))
        rebuilt = math.sqrt(max(0.0, 1.0 - sum(v * v for v in floats)))
        index = int(cached.quat_index)
        comps = floats[:index] + [rebuilt] + floats[index:]
        return "quat", comps[:4], -1
    if "CachedQuaternion2" in types:
        cached = channels[types.index("CachedQuaternion2")]
        floats = [_channel_frame_value(c, frame) for c in channels if c.type != "CachedQuaternion2"]
        return "c2", [0.0 if v is None else v for v in floats], int(cached.quat_index)
    comps = []
    for c in channels:
        if c.type == "StaticVector3":
            comps += [c.value.x, c.value.y, c.value.z]
        elif c.type == "StaticQuaternion":
            comps += [c.value.x, c.value.y, c.value.z, c.value.w]
        else:
            v = _channel_frame_value(c, frame)
            comps.append(0.0 if v is None else v)
    return "vec", comps, -1


def uses_cached_quaternion2(animation, index: int) -> bool:
    for sequence in animation.sequences:
        data = list(sequence.sequence_data)
        if index < len(data) and any(c.type == "CachedQuaternion2" for c in data[index].channels):
            return True
    return False


def _keep(animation, index: int, bone, known_tags: Optional[set]) -> bool:
    track = int(bone.track)
    if track not in BAKED_TRACKS:
        return True
    if uses_cached_quaternion2(animation, index):
        return True
    # bone transforms of bones the scene's skeletons do not have (helper bones of other peds)
    return known_tags is not None and track in (0, 1, 2) and int(bone.bone_id) not in known_tags


def capture(animation, known_tags: Optional[set] = None) -> Optional[str]:
    """JSON of the tracks Sollumz does not import onto the armature, or None.

    known_tags: bone tags of the skeletons in the scene; transforms of other bones are kept too."""
    bone_ids = list(animation.bone_ids)
    sequences = list(animation.sequences)
    if not sequences or not bone_ids:
        return None
    frame_count = int(animation.frame_count)
    limit = int(animation.sequence_frame_limit) if len(sequences) > 1 else frame_count + 30
    limit = max(limit, 1)
    tracks = []
    for index, bone in enumerate(bone_ids):
        if not _keep(animation, index, bone, known_tags):
            continue
        kind, comps_per_frame, cached_index = None, [], -1
        for frame in range(frame_count):
            s = min(frame // limit, len(sequences) - 1)
            local = frame - s * limit
            data = list(sequences[s].sequence_data)
            if index >= len(data):
                break
            k, comps, ci = _track_frame(data[index], local)
            if kind is None:
                kind, cached_index = k, ci
            comps_per_frame.append(comps)
        if not comps_per_frame:
            continue
        width = max(len(c) for c in comps_per_frame)
        columns = [[(c[i] if i < len(c) else 0.0) for c in comps_per_frame] for i in range(width)]
        tracks.append({
            "bone": int(bone.bone_id), "track": int(bone.track), "type": int(bone.format),
            "kind": kind, "cached": cached_index,
            "values": [[float(format(v, ".9g")) for v in column] for column in columns],
        })
    if not tracks:
        return None
    return json.dumps({"frames": frame_count, "duration": float(animation.duration), "tracks": tracks},
                      separators=(",", ":"))


# ----------------------------------------------------------------------------- export

def stored(animation_obj) -> Optional[dict]:
    raw = animation_obj.get(KEPT_TRACKS_PROP)
    if not raw:
        return None
    try:
        data = json.loads(raw)
    except (TypeError, ValueError):
        return None
    return data if data.get("tracks") else None


def _resample(column: list[float], frame_count: int) -> list[float]:
    if len(column) == frame_count:
        return list(column)
    if len(column) == 1 or frame_count == 1:
        return [column[0]] * frame_count
    out = []
    last = len(column) - 1
    for f in range(frame_count):
        t = f * last / (frame_count - 1)
        i = min(int(t), last - 1)
        a = t - i
        out.append(column[i] * (1 - a) + column[i + 1] * a)
    return out


def export_entries(data: dict, frame_count: int) -> list[tuple[int, int, int, str, int, list[list[float]]]]:
    """(bone, track, type id, kind, cached index, per-component values at frame_count frames)."""
    entries = []
    for t in data.get("tracks", []):
        columns = [_resample(column, frame_count) for column in t["values"]]
        entries.append((int(t["bone"]), int(t["track"]), int(t["type"]), t.get("kind", "vec"),
                        int(t.get("cached", -1)), columns))
    return entries


def entry_channels(kind: str, cached_index: int, columns: list[list[float]], start: int, count: int) -> list:
    part = [column[start:start + count] for column in columns]
    if kind == "quat" and len(part) >= 4:
        return quaternion_channels(list(zip(part[0], part[1], part[2], part[3])))
    channels = [float_channel(column) for column in part]
    if kind == "c2":
        cached = ycdxml.RDRChannelsList.CachedQuaternion2()
        cached.quat_index = max(cached_index, 0)
        channels.append(cached)
    return channels


def timing(animation_obj) -> tuple[float, float, float, float]:
    """(first frame, last frame, duration in frames, duration in seconds) of an Animation.

    An animation made only of kept tracks (a face clip) has an empty Action; its length is
    the game's, from the kept data."""
    from ..tools.animationhelper import get_action_duration_frames, get_scene_fps
    action = animation_obj.animation_properties.action
    frames = get_action_duration_frames(action) if action is not None else 0.0
    if frames > 0:
        first, last = action.frame_range
        return first, last, frames, remembered_duration(animation_obj) or frames / get_scene_fps()
    data = stored(animation_obj)
    if data is not None:
        secs = float(data.get("duration", 0.0))
        frames = secs * get_scene_fps()
        return 0.0, frames, frames, secs
    return 0.0, 0.0, 0.0, 0.0


SIGNATURE_PROP = "sz_rdr_signature"
SIGNATURE_OF_PROP = "sz_rdr_signature_of"


def fingerprint(item, with_phases: bool) -> str:
    """Content of a clip tag or property, to tell whether it changed since it was imported."""
    parts = [item.name]
    if with_phases:
        parts += [format(item.start_phase, ".6g"), format(item.end_phase, ".6g")]
    for a in item.attributes:
        parts += [a.type, a.name, format(a.value_float, ".6g"), str(a.value_int), str(bool(a.value_bool)),
                  ",".join(format(v, ".6g") for v in a.value_vec3), format(a.value_vec3_w, ".6g"),
                  ",".join(format(v, ".6g") for v in a.value_vec4), a.value_string]
    return "|".join(parts)


def remember_signature(item, signature, with_phases: bool) -> None:
    """Keep the game's signature of an imported tag or property."""
    try:
        value = int(signature)
    except (TypeError, ValueError):
        return
    if value:
        item[SIGNATURE_PROP] = str(value)
        item[SIGNATURE_OF_PROP] = fingerprint(item, with_phases)


def kept_signature(item, with_phases: bool):
    """The game's signature when the tag or property is unchanged since import, else None."""
    raw = item.get(SIGNATURE_PROP)
    if raw and item.get(SIGNATURE_OF_PROP) == fingerprint(item, with_phases):
        return int(raw)
    return None


FRAMES_PROP = "sz_rdr_frames"
SUMMARY_PROP = "sz_rdr_kept_summary"


def summary(kept_json: str) -> str:
    """Short description of kept tracks for the Animation panel, e.g. "108 face controls, 2 other"."""
    try:
        tracks = json.loads(kept_json).get("tracks", [])
    except (TypeError, ValueError):
        return ""
    face = sum(1 for t in tracks if t.get("track") == 25)
    bones = sum(1 for t in tracks if t.get("track") in (0, 1, 2) and t.get("kind") != "c2")
    helper = sum(1 for t in tracks if t.get("kind") == "c2")
    other = len(tracks) - face - bones - helper
    parts = [(face, "face controls"), (bones, "bones not on the skeleton"), (helper, "helper rotations"), (other, "other")]
    return ", ".join(f"{n} {label}" for n, label in parts if n)


def remember_frames(animation_obj, frame_count: int, duration: float = 0.0) -> None:
    """Store the game's frame count and the Action's range, so an unchanged animation is
    exported at its own frame rate instead of being resampled at the scene's."""
    action = animation_obj.animation_properties.action
    if action is None or frame_count < 2:
        return
    first, last = action.frame_range
    animation_obj[FRAMES_PROP] = json.dumps({"frames": int(frame_count), "range": [float(first), float(last)],
                                             "duration": float(duration)})


def remembered_duration(animation_obj) -> Optional[float]:
    """The game's duration in seconds, when the Action still spans the range it was imported with."""
    if remembered_frames(animation_obj) is None:
        return None
    try:
        value = float(json.loads(animation_obj[FRAMES_PROP]).get("duration", 0.0))
    except (TypeError, ValueError, KeyError):
        return None
    return value if value > 0 else None


def remembered_frames(animation_obj) -> Optional[int]:
    """The game's frame count, when the Action still spans the range it was imported with."""
    raw = animation_obj.get(FRAMES_PROP)
    action = animation_obj.animation_properties.action
    if not raw or action is None:
        return None
    try:
        data = json.loads(raw)
        first, last = action.frame_range
        if abs(first - data["range"][0]) < 1e-3 and abs(last - data["range"][1]) < 1e-3:
            return int(data["frames"])
    except (TypeError, ValueError, KeyError, IndexError):
        pass
    return None

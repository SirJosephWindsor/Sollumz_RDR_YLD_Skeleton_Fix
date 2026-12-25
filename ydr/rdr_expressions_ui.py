"""Sollumz Tools > Sir Joseph's Fork Options > RDR2 Expressions: the YMT face and body sliders on an RDR2
armature, applied live to its pose (see rdr_expressions for how the game's programs are run).

The sliders are stored on the armature object (sz_rdr_expr). With Live Preview on, every change
runs the programs and poses the bones they move, as offsets from the rest pose; bones that stop
moving go back to rest. Exports use the rest pose, so the sliders change no exported file; Bake
Into Mesh is what puts the face and body shape into the meshes.

A ped is often several skeletons, one per piece. With All Parts on, the pieces standing in the same
spot share one set of slider values, as they do in the game.
The values go to and from a YMT outfit's <expressions> block (ids and values as the game stores
them).
"""

import json
import os
import re
import time

import bpy
import numpy as np
from bpy.props import BoolProperty, CollectionProperty, EnumProperty, FloatProperty, IntProperty, PointerProperty, StringProperty
from bpy.types import Operator, Panel, PropertyGroup, UIList
from bpy.app.handlers import persistent
from mathutils import Euler, Matrix, Vector
from typing import Optional
from xml.etree import ElementTree

from ..sollumz_properties import LODLevel
from . import rdr_expressions as rx

_SUSPENDED = False


# ---- applying ---------------------------------------------------------------------------

def target_armature(context):
    obj = context.active_object
    if obj is None:
        return None
    if obj.type == "ARMATURE":
        return obj
    if obj.type == "MESH":
        return obj.find_armature()
    return None


def _tag(bone) -> int:
    props = getattr(bone, "bone_properties", None)
    return int(getattr(props, "tag", -1)) if props is not None else -1


_TAG_CACHE: dict = {}


def _bones_by_tag(arm) -> dict:
    """{bone tag: pose bone}. Reading a tag is slow (Sollumz works it out each time), so the
    tag -> name map is kept per armature until its bones change."""
    key = (arm.as_pointer(), len(arm.data.bones))
    names = _TAG_CACHE.get(key)
    if names is None or any(n not in arm.pose.bones for n in list(names.values())[:8]):
        names = {}
        for b in arm.data.bones:
            # the first wins: some items' skeletons end in untagged copies of bones, which
            # would otherwise take tag 0 from SKEL_ROOT
            names.setdefault(_tag(b), b.name)
        _TAG_CACHE[key] = names
    bones = arm.pose.bones
    return {t: bones[n] for t, n in names.items() if n in bones}


def _basis(bone, channels: dict) -> Matrix:
    """The pose (matrix_basis) that puts the bone at its rest moved by d0, turned by d1 (euler,
    in its own space) and scaled by 1 + d2, as the game applies expression offsets."""
    rest = bone.parent.matrix_local.inverted() @ bone.matrix_local if bone.parent else bone.matrix_local.copy()
    t, q, _ = rest.decompose()
    d0 = Vector(channels.get(rx.TRANSLATION, (0.0, 0.0, 0.0)))
    d1 = channels.get(rx.ROTATION, (0.0, 0.0, 0.0))
    d2 = channels.get(rx.SCALE, (0.0, 0.0, 0.0))
    local = (Matrix.Translation(t + d0)
             @ (q.to_matrix() @ Euler(d1, "XYZ").to_matrix()).to_4x4()
             @ Matrix.Diagonal((1.0 + d2[0], 1.0 + d2[1], 1.0 + d2[2], 1.0)))
    rest_clean = Matrix.Translation(t) @ q.to_matrix().to_4x4()
    return rest_clean.inverted() @ local


def values_of(settings) -> dict:
    return {v.slider_id: v.value for v in settings.values if abs(v.value) > 1e-6}


def _offsets_of(settings) -> dict:
    return rx.offsets(settings.expression_set, values_of(settings)) if settings.live else {}


def apply(arm, offs: Optional[dict] = None) -> int:
    """Pose the armature from its sliders. Returns how many bones are moved. offs: what
    _offsets_of would give, when the caller has it already."""
    settings = arm.sz_rdr_expr
    if offs is None:
        offs = _offsets_of(settings)
    by_tag = _bones_by_tag(arm)
    moved = []
    for tag, channels in offs.items():
        pb = by_tag.get(tag)
        if pb is None:
            continue
        pb.matrix_basis = _basis(pb.bone, channels)
        moved.append(pb.name)
    try:
        before = json.loads(settings.posed or "[]")
    except ValueError:
        before = []
    for name in set(before) - set(moved):
        pb = arm.pose.bones.get(name)
        if pb is not None:
            pb.matrix_basis = Matrix.Identity(4)
    settings.posed = json.dumps(sorted(moved))
    fit = getattr(arm, "sz_rdr_fit", None)
    if fit is not None and fit.on:      # what the clothes do goes on top of the sliders
        from . import rdr_fit_ui
        rdr_fit_ui.refit(arm)
    return len(moved)


def _redraw():
    for window in getattr(bpy.context.window_manager, "windows", []):
        for area in window.screen.areas:
            if area.type in ("VIEW_3D", "PROPERTIES"):
                area.tag_redraw()


def _owner(settings):
    return settings.id_data if isinstance(settings.id_data, bpy.types.Object) else None


def _on_value(self, context):
    if _SUSPENDED:
        return
    arm = self.id_data
    if isinstance(arm, bpy.types.Object) and arm.type == "ARMATURE":
        offs = _offsets_of(arm.sz_rdr_expr)
        apply(arm, offs)
        record(arm)
        share(arm, offs)
        if arm.sz_rdr_expr.highlight:
            highlight(arm)


def _on_live(self, context):
    if _SUSPENDED:
        return
    arm = _owner(self)
    if arm is not None:
        apply(arm)
        share(arm)


def _on_set(self, context):
    if _SUSPENDED:
        return
    arm = _owner(self)
    if arm is not None:
        fill(arm)
        apply(arm)
        share(arm)


def _on_active(self, context):
    arm = _owner(self)
    if arm is not None and self.highlight:
        highlight(arm)


def _on_highlight(self, context):
    arm = _owner(self)
    if arm is not None:
        highlight(arm)


def _select(pb, state: bool):
    if hasattr(pb, "select"):
        pb.select = state          # Blender 5: selection lives on the pose bone
    else:
        pb.bone.select = state


def highlight(arm):
    """Select the bones the active slider moves (and only those)."""
    settings = arm.sz_rdr_expr
    if not settings.highlight or not (0 <= settings.active < len(settings.values)):
        return
    tags = rx.bones_moved_by(settings.expression_set, settings.values[settings.active].slider_id)
    by_tag = {pb.name: t for t, pb in _bones_by_tag(arm).items()}
    for pb in arm.pose.bones:
        _select(pb, by_tag.get(pb.name) in tags)
    _redraw()


def guess_set(arm) -> str:
    """Women's skeletons and items are named _f_ / fr1 / fs1 / female; everything else is male."""
    names = [arm.name] + [c.name for c in arm.children] + [arm.data.name]
    if any(re.search(r"(^|_)(f[rscm]\d|female|mp_female|f)(_|$|\.)", n.lower()) for n in names):
        return "female"
    return "male"


def display_name(name: str) -> str:
    """NOSE LENGTH -> Nose Length (shorter in the sidebar); mixed-case names stay as they are."""
    return name.title() if name.isupper() else name


def fill(arm):
    """Make the slider list for the armature's expression set, keeping values already set."""
    global _SUSPENDED
    settings = arm.sz_rdr_expr
    keep = {v.slider_id: v.value for v in settings.values}
    _SUSPENDED = True
    try:
        settings.values.clear()
        for slider_id, name, group in rx.sliders(settings.expression_set):
            item = settings.values.add()
            item.name = display_name(name)
            item.slider_id = slider_id
            item.group = group
            item.value = keep.get(slider_id, 0.0)
    finally:
        _SUSPENDED = False
    settings.active = min(settings.active, max(len(settings.values) - 1, 0))


# ---- all parts of the ped ---------------------------------------------------------------

_PROGRAM_BONES: dict = {}


def sharing() -> bool:
    return getattr(bpy.context.scene, "sz_rdr_expr_all", False)


def parts(arm) -> list:
    """arm and, with All Parts on, the ped's other skeletons the sliders can move (the same ones
    the animation player poses together: they deform a mesh and stand in the same spot)."""
    if not sharing():
        return [arm]
    from ..ycd import rdr_player      # it imports this module, so not at the top
    name = arm.sz_rdr_expr.expression_set
    wanted = _PROGRAM_BONES.get(name)
    if wanted is None:
        wanted = _PROGRAM_BONES[name] = _program_bones(name)
    return [a for a in rdr_player.members(bpy.context, arm) if a == arm or not wanted.isdisjoint(_bones_by_tag(a))]


def _copy_settings(source, arm):
    """Give arm the sliders of source (RDRExpressionSettings)."""
    global _SUSPENDED
    settings = arm.sz_rdr_expr
    before = _SUSPENDED
    _SUSPENDED = True
    try:
        if len(settings.values) != len(source.values) or settings.expression_set != source.expression_set:
            settings.expression_set = source.expression_set
            fill(arm)
            _SUSPENDED = True
        wanted = {v.slider_id: v.value for v in source.values}
        for v in settings.values:
            value = wanted.get(v.slider_id, 0.0)
            if v.value != value:
                v.value = value
        for name in ("extra", "baked", "live", "ymt_path", "target_path"):
            if getattr(settings, name) != getattr(source, name):
                setattr(settings, name, getattr(source, name))
        for name in ("ymt_outfit", "target_outfit"):
            if source.ymt_path or source.target_path:
                try:
                    setattr(settings, name, getattr(source, name))
                except TypeError:
                    pass
    finally:
        _SUSPENDED = before


def share(arm, offs: Optional[dict] = None):
    """Give the ped's other parts the sliders of arm and pose them."""
    others = [a for a in parts(arm) if a != arm]
    if not others or not len(arm.sz_rdr_expr.values):
        return
    if offs is None:
        offs = _offsets_of(arm.sz_rdr_expr)
    for other in others:
        _copy_settings(arm.sz_rdr_expr, other)
        apply(other, offs)


def _share_with_new():
    """Parts imported after the sliders were set up get them too."""
    scene = bpy.context.scene
    if scene is None or not getattr(scene, "sz_rdr_expr_all", False) or not rx.available():
        return None
    armatures = [o for o in scene.objects if o.type == "ARMATURE"]
    for arm in armatures:
        if len(arm.sz_rdr_expr.values) and any(not len(a.sz_rdr_expr.values) for a in parts(arm)):
            share(arm)
    return None


_ARMATURE_COUNT = [0]


@persistent
def _on_scene_change(scene, depsgraph=None):
    count = len(bpy.data.armatures)
    if count != _ARMATURE_COUNT[0]:
        grew = count > _ARMATURE_COUNT[0]
        _ARMATURE_COUNT[0] = count
        if grew and not bpy.app.timers.is_registered(_share_with_new):
            bpy.app.timers.register(_share_with_new, first_interval=0.3)


def _on_all_parts(self, context):
    arm = target_armature(context)
    if self.sz_rdr_expr_all and arm is not None and len(arm.sz_rdr_expr.values):
        share(arm)


# ---- history (Undo / Redo) --------------------------------------------------------------
# Blender's own Ctrl+Z also undoes slider edits; this history covers only the sliders, so stepping
# back does not undo anything else done in between. One drag is one step.

_HISTORY: dict = {}       # armature name -> {"undo": [...], "redo": [...], "cur": snapshot, "t": time}
_MERGE_SECONDS = 0.7
_HISTORY_SIZE = 100


def _forget_history(arm):
    _HISTORY.pop(arm.name_full, None)
    _HISTORY.pop("*all parts*", None)


def snapshot(settings) -> tuple:
    return (tuple(sorted((v.slider_id, round(v.value, 6)) for v in settings.values if abs(v.value) > 1e-6)),
            settings.extra or "{}", settings.ymt_outfit if settings.ymt_path else "")


def history(arm) -> dict:
    key = "*all parts*" if sharing() else arm.name_full
    h = _HISTORY.get(key)
    if h is None:
        h = _HISTORY[key] = {"undo": [], "redo": [], "cur": snapshot(arm.sz_rdr_expr), "t": 0.0}
    return h


def record(arm, force: bool = False):
    """Call after the sliders changed. Changes closer together than _MERGE_SECONDS (a drag) make one step."""
    h = history(arm)
    snap = snapshot(arm.sz_rdr_expr)
    if snap == h["cur"]:
        return
    now = time.monotonic()
    if force or now - h["t"] > _MERGE_SECONDS:
        h["undo"].append(h["cur"])
        del h["undo"][:-_HISTORY_SIZE]
        h["redo"].clear()
    h["cur"] = snap
    h["t"] = 0.0 if force else now


def sync_history(arm):
    """After Blender's own undo the sliders may differ from the history: take them as they are."""
    h = history(arm)
    if time.monotonic() - h["t"] > _MERGE_SECONDS:
        h["cur"] = snapshot(arm.sz_rdr_expr)


def set_values(arm, values: dict, extra: str = "{}", outfit: str = ""):
    """Put values {id: value} on the sliders (the rest to 0) and pose the armature. outfit: the YMT
    variation to show as chosen (when undoing), without loading it."""
    global _SUSPENDED
    settings = arm.sz_rdr_expr
    _SUSPENDED = True
    try:
        for v in settings.values:
            v.value = values.get(v.slider_id, 0.0)
        settings.extra = extra
        if outfit and settings.ymt_path and outfit != settings.ymt_outfit:
            try:
                settings.ymt_outfit = outfit
            except TypeError:
                pass
    finally:
        _SUSPENDED = False
    offs = _offsets_of(settings)
    apply(arm, offs)
    share(arm, offs)
    if settings.highlight:
        highlight(arm)


def _step_history(arm, back: bool) -> bool:
    h = history(arm)
    src, dst = (h["undo"], h["redo"]) if back else (h["redo"], h["undo"])
    if not src:
        return False
    dst.append(snapshot(arm.sz_rdr_expr))
    snap = src.pop()
    set_values(arm, dict(snap[0]), snap[1], snap[2])
    h["cur"] = snap
    h["t"] = 0.0
    return True


# ---- baking into the mesh ---------------------------------------------------------------
# Exports write the mesh with the skeleton at rest, so the sliders never reach an exported file.
# Baking moves the vertices themselves; the bones stay where they are. Hat sliders are not baked:
# they place a hat on the ped, they do not shape it.

_BAKED = "sz_expr_bake_offset"    # point attribute: how far baking moved each vertex
_BAKE_GROUPS = ("face", "body")


def deformed_meshes(arm) -> list:
    """(object, mesh) for every mesh the armature deforms, the other detail levels included."""
    out, seen = [], set()
    for obj in bpy.context.view_layer.objects:
        if obj.type != "MESH" or not any(m.type == "ARMATURE" and m.object == arm for m in obj.modifiers):
            continue
        meshes = [obj.data]
        lods = getattr(obj, "sz_lods", None)
        if lods is not None:
            meshes += [lods.get_lod(level).mesh for level in LODLevel]
        for mesh in meshes:
            if mesh is not None and mesh not in seen:
                seen.add(mesh)
                out.append((obj, mesh))
    return out


def baked_meshes(arm) -> list:
    return [mesh for _, mesh in deformed_meshes(arm) if _BAKED in mesh.attributes]


def _coords(data) -> np.ndarray:
    co = np.empty(len(data) * 3, dtype=np.float32)
    data.foreach_get("co", co)
    return co


def _shift(mesh, delta: np.ndarray):
    """Move every vertex (in the shape keys too) by delta."""
    blocks = [k.data for k in mesh.shape_keys.key_blocks] if mesh.shape_keys else []
    for data in [mesh.vertices, *blocks]:
        data.foreach_set("co", _coords(data) + delta)
    mesh.update()


def _stand_in(context, arm, obj, mesh):
    """A temporary object wearing mesh (one of obj's detail levels) on the armature, so hidden
    objects and other levels can be asked where the pose puts their vertices."""
    tmp = bpy.data.objects.new("sz_expr_bake_tmp", mesh)
    context.scene.collection.objects.link(tmp)
    tmp.matrix_world = obj.matrix_world.copy()
    modifier = tmp.modifiers.new("Armature", "ARMATURE")
    modifier.object = arm
    source = next(m for m in obj.modifiers if m.type == "ARMATURE" and m.object == arm)
    modifier.use_deform_preserve_volume = source.use_deform_preserve_volume
    return tmp


def bake(context, arm) -> int:
    """Move the meshes of every part into the shape the face and body sliders give. Returns how
    many meshes changed."""
    settings = arm.sz_rdr_expr
    groups = {v.slider_id: v.group for v in settings.values}
    values = {k: v for k, v in values_of(settings).items() if groups.get(k) in _BAKE_GROUPS}
    offs = rx.offsets(settings.expression_set, values)
    arms = parts(arm)

    # only the sliders may move anything: no animation, no game fit, whatever the preview shows
    held, jobs, seen = [], [], set()
    for a in arms:
        anim = a.animation_data
        held.append((a, anim, (anim.action, getattr(anim, "action_slot", None), anim.use_nla) if anim else None,
                     {pb.name: pb.matrix_basis.copy() for pb in a.pose.bones}, a.data.pose_position))
        for obj, mesh in deformed_meshes(a):
            if mesh not in seen:
                seen.add(mesh)
                jobs.append((a, obj, mesh))
    temporary = []
    changed = 0
    try:
        for a, anim, *_ in held:
            if anim:
                anim.action = None
                anim.use_nla = False
            a.data.pose_position = "POSE"
        for a, obj, mesh in jobs:
            temporary.append(_stand_in(context, a, obj, mesh))

        def shapes(channels_by_tag):
            for a in arms:
                by_tag = _bones_by_tag(a)
                for pb in a.pose.bones:
                    pb.matrix_basis = Matrix.Identity(4)
                for tag, channels in channels_by_tag.items():
                    pb = by_tag.get(tag)
                    if pb is not None:
                        pb.matrix_basis = _basis(pb.bone, channels)
            context.view_layer.update()
            depsgraph = context.evaluated_depsgraph_get()
            return [_coords(tmp.evaluated_get(depsgraph).data.vertices) for tmp in temporary]

        rest, shaped = shapes({}), shapes(offs)
        for (_, _, mesh), before, after in zip(jobs, rest, shaped):
            delta = after - before
            if not delta.size or np.abs(delta).max() < 1e-6:
                continue
            total = delta.copy()
            if _BAKED in mesh.attributes:
                earlier = np.empty(len(delta), dtype=np.float32)
                mesh.attributes[_BAKED].data.foreach_get("vector", earlier)
                total += earlier
            else:
                mesh.attributes.new(_BAKED, "FLOAT_VECTOR", "POINT")
            mesh.attributes[_BAKED].data.foreach_set("vector", total)
            _shift(mesh, delta)
            changed += 1
    finally:
        for tmp in temporary:
            bpy.data.objects.remove(tmp)
        for a, anim, state, pose, position in held:
            for pb in a.pose.bones:
                pb.matrix_basis = pose[pb.name]
            a.data.pose_position = position
            if state:
                anim.action = state[0]
                if state[1] is not None:
                    anim.action_slot = state[1]
                anim.use_nla = state[2]

    if changed:
        # the shape is in the meshes now: left on the sliders it would show twice
        total = _baked_values(settings)
        for k, v in values.items():
            total[k] = total.get(k, 0.0) + v
        settings.baked = json.dumps({str(k): v for k, v in total.items()})
        set_values(arm, {k: v for k, v in values_of(settings).items() if k not in values}, settings.extra)
        _forget_history(arm)
    return changed


def _baked_values(settings) -> dict:
    try:
        return {int(k): float(v) for k, v in json.loads(settings.baked or "{}").items()}
    except (ValueError, AttributeError):
        return {}


def unbake(arm) -> int:
    """Take the baked shape out of the meshes again and give the sliders their values back."""
    count = 0
    arms = parts(arm)
    for mesh in {m for a in arms for m in baked_meshes(a)}:
        offset = np.empty(len(mesh.vertices) * 3, dtype=np.float32)
        mesh.attributes[_BAKED].data.foreach_get("vector", offset)
        mesh.attributes.remove(mesh.attributes[_BAKED])
        _shift(mesh, -offset)
        count += 1
    settings = arm.sz_rdr_expr
    if settings.values:
        values = values_of(settings)
        values.update(_baked_values(settings))
        for a in arms:
            a.sz_rdr_expr.baked = "{}"
        set_values(arm, values, settings.extra)
        _forget_history(arm)
    for a in arms:
        a.sz_rdr_expr.baked = "{}"
    return count


# ---- YMT outfits ------------------------------------------------------------------------

_YMT_CACHE: dict = {}     # path -> (modified time, [(label, {id: value})])
_ENUM_ITEMS: list = []    # Blender needs the dynamic enum's strings kept alive


def _parse_outfits(text: str) -> list[tuple[str, dict]]:
    """[(label, {id: value})] for each outfit with slider values in its <expressions>. The label is
    the comment on the outfit's <Item> line when there is one (<!-- 1. Vampire -->), else its <name>."""
    out = []
    for m in re.finditer(r"<expressions(?:\s[^<>]*?)?(?<!/)>(.*?)</expressions>", text, re.S):
        pairs = re.findall(r'<id\s+value="(-?\d+)"\s*/>\s*<value\s+value="([-+\d.eE]+)"\s*/>', m.group(1))
        if not pairs:
            continue
        names = list(re.finditer(r"<name>([^<]*)</name>", text[:m.start()]))
        label = names[-1].group(1).strip() if names else f"Outfit {len(out) + 1}"
        if names:
            # <Item> <!-- 1.  Vampire -->  then <name>: the comment between the outfit's <Item> and its <name>
            start = text.rfind("<Item", 0, names[-1].start())
            c = re.search(r"<!--(.*?)-->", text[start:names[-1].start()], re.S) if start >= 0 else None
            if c and c.group(1).strip(" -"):
                label = f"{' '.join(c.group(1).strip(' -').split())} ({label})"
        out.append((label, {int(i) & 0xFFFF: float(v) for i, v in pairs}))
    return out


def ymt_outfits(path: str, reload: bool = False) -> list[tuple[str, dict]]:
    """The outfits of a YMT, read again when the file changes. Raises OSError only with reload."""
    path = bpy.path.abspath(path) if path else ""
    try:
        mtime = os.path.getmtime(path)
    except OSError:
        if reload:
            raise
        return []
    cached = _YMT_CACHE.get(path)
    if cached is None or cached[0] != mtime or reload:
        with open(path, encoding="utf-8-sig", errors="replace") as f:
            cached = (mtime, _parse_outfits(f.read()))
        _YMT_CACHE[path] = cached
    return cached[1]


def _outfit_items(self, context):
    global _ENUM_ITEMS
    outfits = ymt_outfits(self.ymt_path) if self.ymt_path else []
    _ENUM_ITEMS = [(str(i), label, f"{len(values)} slider value(s)") for i, (label, values) in enumerate(outfits)]
    return _ENUM_ITEMS or [("0", "(no outfits)", "")]


def _aim_at(settings, path: str, index: int):
    """Point Write Into This Outfit at the outfit just loaded (index counts those with sliders)."""
    global _SUSPENDED
    with_sliders = [i for i, o in enumerate(target_outfits(path)) if o["sliders"]]
    before = _SUSPENDED
    _SUSPENDED = True
    try:
        settings.target_path = path
        if 0 <= index < len(with_sliders):
            settings.target_outfit = str(with_sliders[index])
    except TypeError:
        pass
    finally:
        _SUSPENDED = before


def _on_target(self, context):
    if not _SUSPENDED:
        arm = _owner(self)
        if arm is not None:
            share(arm)


def load_outfit(arm, index: int) -> str:
    """Put an outfit's values on the sliders (others to 0; ones this set does not use are kept as extras)."""
    settings = arm.sz_rdr_expr
    outfits = ymt_outfits(settings.ymt_path)
    if not (0 <= index < len(outfits)):
        return "That outfit is not in the YMT any more"
    label, values = outfits[index]
    known = {v.slider_id for v in settings.values}
    unknown = [k for k in values if k not in known]
    _aim_at(settings, settings.ymt_path, index)
    set_values(arm, values, json.dumps({str(u): values[u] for u in unknown}))
    record(arm, force=True)
    extra = (f"; {len(unknown)} kept but not used by this expression set "
             f"({', '.join(rx.slider_name(u) for u in unknown[:4])})") if unknown else ""
    return f"Loaded {len(values) - len(unknown)} slider values from '{label}'{extra}"


def setup_from_ymt(arm, ymt_path: str, index: int) -> str:
    """Add the sliders to an armature and put a YMT outfit's values on them. index counts the
    outfits that have slider values."""
    global _SUSPENDED
    if not rx.available() or not (0 <= index < len(ymt_outfits(ymt_path))):
        return ""
    settings = arm.sz_rdr_expr
    _TAG_CACHE.clear()
    _SUSPENDED = True
    try:
        settings.expression_set = guess_set(arm)
    finally:
        _SUSPENDED = False
    fill(arm)
    _SUSPENDED = True
    try:
        settings.ymt_path = ymt_path
        settings.ymt_outfit = str(index)
    finally:
        _SUSPENDED = False
    return load_outfit(arm, index)


def ymt_difference(settings) -> Optional[int]:
    """How many sliders differ from the chosen YMT outfit (None when no YMT is loaded)."""
    if not settings.ymt_path:
        return None
    outfits = ymt_outfits(settings.ymt_path)
    try:
        values = outfits[int(settings.ymt_outfit or 0)][1]
    except (IndexError, ValueError, TypeError):
        return None
    current = values_of(settings)
    current.update(extra_values(settings))
    return sum(1 for k in set(values) | set(current) if abs(values.get(k, 0.0) - current.get(k, 0.0)) > 1e-5)


def _on_outfit(self, context):
    if _SUSPENDED:
        return
    arm = _owner(self)
    if arm is not None and self.ymt_path:
        load_outfit(arm, int(self.ymt_outfit or 0))


# ---- writing into a YMT -----------------------------------------------------------------

_TAG = re.compile(r"<!--.*?-->|<\?.*?\?>|<(/?)([^\s/>!?]+)([^<>]*?)(/?)>", re.S)
_TARGET_CACHE: dict = {}      # path -> (modified time, outfits)
_TARGET_ITEMS: list = []


def all_outfits(text: str) -> list[dict]:
    """Every outfit of a YMT in file order, with where its <expressions> are: {"label", "sliders"
    (has slider values), "expressions" (start, end, opening attributes) or None, "close" (where its
    </Item> starts)}."""
    out, stack, current = [], [], None
    for m in _TAG.finditer(text):
        closing, name, attributes, empty = m.groups()
        if name is None:
            continue
        if not closing:
            depth = len(stack)
            if name == "Item" and depth == 2 and stack[-1][0] == "outfits":
                current = {"open": m.end(), "expressions": None, "name": "", "label": ""}
            if not empty:
                stack.append((name, m.start(), m.end(), attributes))
            elif current is not None and name == "expressions" and depth == 3:
                current["expressions"] = (m.start(), m.end(), attributes)
            continue
        if not stack:
            break
        opened, start, opened_end, opened_attributes = stack.pop()
        if current is None:
            continue
        depth = len(stack)
        if opened == "expressions" and depth == 3:
            current["expressions"] = (start, m.end(), opened_attributes)
        elif opened == "name" and depth == 3:
            current["name"] = text[opened_end:m.start()].strip()
            comment = re.search(r"<!--(.*?)-->", text[current["open"]:start], re.S)
            label = " ".join(comment.group(1).strip(" -").split()) if comment else ""
            current["label"] = f"{label} ({current['name']})" if label else current["name"]
        elif opened == "Item" and depth == 2:
            current["close"] = m.start()
            span = current["expressions"]
            current["sliders"] = bool(span) and "<id " in text[span[0]:span[1]]
            current["label"] = current["label"] or f"Outfit {len(out) + 1}"
            out.append(current)
            current = None
    return out


def target_outfits(path: str) -> list[dict]:
    path = bpy.path.abspath(path) if path else ""
    try:
        mtime = os.path.getmtime(path)
        cached = _TARGET_CACHE.get(path)
        if cached is None or cached[0] != mtime:
            with open(path, encoding="utf-8-sig", errors="replace") as f:
                cached = (mtime, all_outfits(f.read()))
            _TARGET_CACHE[path] = cached
    except OSError:
        return []
    return cached[1]


def _target_items(self, context):
    global _TARGET_ITEMS
    outfits = target_outfits(self.target_path) if self.target_path else []
    _TARGET_ITEMS = [(str(i), f"{i + 1}. {o['label']}",
                      "Has slider values" if o["sliders"] else "No slider values yet") for i, o in enumerate(outfits)]
    return _TARGET_ITEMS or [("0", "(no outfits)", "")]


def write_expressions(path: str, index: int, settings) -> str:
    """Put the sliders into one outfit of a YMT in XML form, leaving everything else as it was.
    The file as it was before the first write is kept beside it as <name>.bak. Returns the
    outfit's label; raises ValueError when the file cannot take it."""
    with open(path, "rb") as f:
        raw = f.read()
    bom = raw.startswith(b"\xef\xbb\xbf")
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise ValueError("This is not a text file. Save the YMT as XML first (CodeX does this)")
    if not text.lstrip().startswith("<"):
        raise ValueError("This YMT is not in XML form. Save it as XML first (CodeX does this)")
    outfits = all_outfits(text)
    if not (0 <= index < len(outfits)):
        raise ValueError("The file has no such outfit")
    outfit = outfits[index]
    newline = "\r\n" if "\r\n" in text else "\n"

    span = outfit["expressions"]
    at = span[0] if span else outfit["close"]
    line_start = text.rfind("\n", 0, at) + 1
    before = text[line_start:at]
    on_own_line = not before.strip()
    indent = before if on_own_line else ""
    if not span and on_own_line:
        indent += " "
    block = ymt_block(settings, indent, step=" ")
    attributes = (span[2] if span else "").strip().rstrip("/").strip() or 'itemType="MetaPedExpression"'
    block = block.replace("<expressions>", f"<expressions {attributes}>", 1)
    block = block.replace("<expressions/>", "<expressions />", 1).replace("\n", newline)
    if span:
        start = line_start if on_own_line else span[0]
        text = text[:start] + block + text[span[1]:]
    else:
        start = line_start if on_own_line else outfit["close"]
        text = text[:start] + block + newline + text[start:]

    try:
        ElementTree.fromstring(text.encode("utf-8"))
    except ElementTree.ParseError as error:
        raise ValueError(f"The result would not be valid XML, so nothing was written ({error})")
    if not os.path.exists(path + ".bak"):
        with open(path + ".bak", "wb") as f:
            f.write(raw)
    with open(path, "wb") as f:
        f.write((b"\xef\xbb\xbf" if bom else b"") + text.encode("utf-8"))
    _YMT_CACHE.pop(path, None)
    _TARGET_CACHE.pop(path, None)
    return outfit["label"]


class SOLLUMZ_OT_rdr_expressions_write_ymt(Operator):
    bl_idname = "sollumz.rdr_expressions_write_ymt"
    bl_label = "Write Into This Outfit"
    bl_description = ("Replace the chosen outfit's <expressions> in the YMT with the sliders (the YMT must be "
                      "in XML form). The file as it was is kept beside it as .bak")

    @classmethod
    def poll(cls, context):
        arm = target_armature(context)
        return arm is not None and len(arm.sz_rdr_expr.values) > 0 and bool(arm.sz_rdr_expr.target_path)

    def invoke(self, context, event):
        settings = target_armature(context).sz_rdr_expr
        outfits = target_outfits(settings.target_path)
        index = int(settings.target_outfit or 0)
        if not (0 <= index < len(outfits)):
            return self.execute(context)
        return context.window_manager.invoke_confirm(
            self, event, title="Write expressions into the YMT?",
            message=f"Outfit '{outfits[index]['label']}' in {os.path.basename(settings.target_path)}: "
                    f"{_count(settings)} slider value(s) replace what it has",
            confirm_text="Write")

    def execute(self, context):
        settings = target_armature(context).sz_rdr_expr
        path = bpy.path.abspath(settings.target_path)
        try:
            label = write_expressions(path, int(settings.target_outfit or 0), settings)
        except (OSError, ValueError) as error:
            self.report({"ERROR"}, f"Could not write the YMT: {error}")
            return {"CANCELLED"}
        self.report({"INFO"}, f"Wrote {_count(settings)} slider value(s) into '{label}' of {os.path.basename(path)}")
        return {"FINISHED"}


# ---- properties ------------------------------------------------------------------------

class RDRExpressionValue(PropertyGroup):
    slider_id: IntProperty(name="Id")
    group: StringProperty(name="Group")
    value: FloatProperty(name="Value", default=0.0, soft_min=-1.0, soft_max=1.0, min=-5.0, max=5.0,
                         step=1, precision=3, update=_on_value,
                         description="The slider's value, as in the YMT outfit's <expressions> (usually -1 to 1)")


class RDRExpressionSettings(PropertyGroup):
    expression_set: EnumProperty(name="Expression Set", items=rx.SET_ITEMS, default="male", update=_on_set,
                                 description="Which of the game's expression programs shape this ped")
    live: BoolProperty(name="Live Preview", default=True, update=_on_live,
                       description="Pose the armature from the sliders as you change them. Off puts the bones back "
                                   "at rest. Preview only: exports use the rest pose")
    values: CollectionProperty(type=RDRExpressionValue)
    active: IntProperty(name="Active Slider", default=0, update=_on_active)
    show: EnumProperty(name="Show", default="ALL", items=[("ALL", "All", "Every slider"),
                                                           ("FACE", "Face", "Face sliders"),
                                                           ("BODY", "Body", "Body sliders"),
                                                           ("HAT", "Hat", "Hat placement sliders (move Hat_Loc and turn "
                                                                          "RH_Hat_loc, the bones hats hang from)")])
    changed_only: BoolProperty(name="Changed Only", default=False, description="List only sliders that are not 0")
    highlight: BoolProperty(name="Show Bones", default=False, update=_on_highlight,
                            description="Select the bones the slider you are editing moves")
    posed: StringProperty(default="[]", options={"HIDDEN"})
    baked: StringProperty(default="{}", options={"HIDDEN"},
                          description="Slider values that were baked into the meshes, given back by Undo Bake")
    ymt_path: StringProperty(name="YMT", subtype="FILE_PATH", options={"HIDDEN"},
                             description="The YMT the slider values were loaded from")
    ymt_outfit: EnumProperty(name="Variation", items=_outfit_items, update=_on_outfit,
                             description="Which outfit of the YMT to take the slider values from. "
                                         "Choosing one replaces the current values")
    target_path: StringProperty(name="YMT File", subtype="FILE_PATH", options={"HIDDEN"}, update=_on_target,
                                description="The YMT (XML form) to write the sliders into")
    target_outfit: EnumProperty(name="Outfit", items=_target_items,
                                description="The outfit of that YMT whose <expressions> get replaced")
    extra: StringProperty(default="{}", options={"HIDDEN"},
                          description="Values from a YMT that this expression set does not use (hat placement...), "
                                      "kept so Copy as YMT gives them back")


# ---- operators -------------------------------------------------------------------------

class SOLLUMZ_OT_rdr_expressions_setup(Operator):
    bl_idname = "sollumz.rdr_expressions_setup"
    bl_label = "Set Up Expressions"
    bl_description = "Add the RDR2 face and body sliders to this armature"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return target_armature(context) is not None and rx.available()

    def execute(self, context):
        arm = target_armature(context)
        global _SUSPENDED
        _TAG_CACHE.clear()
        _SUSPENDED = True
        try:
            arm.sz_rdr_expr.expression_set = guess_set(arm)
        finally:
            _SUSPENDED = False
        fill(arm)
        share(arm)
        found = len(set(_bones_by_tag(arm)) & _program_bones(arm.sz_rdr_expr.expression_set))
        if found == 0:
            self.report({"WARNING"}, "This armature has none of the bones the expressions move. Use the ped's "
                                     "armature (import the head with Import External Skeleton on)")
        else:
            self.report({"INFO"}, f"{len(arm.sz_rdr_expr.values)} sliders ({arm.sz_rdr_expr.expression_set}); "
                                  f"{found} of the bones they move are in this armature")
        return {"FINISHED"}


def remove_setup(arm):
    """Take the sliders off the armature again and give the bones they posed their rest pose.
    What the clothes do (Wear It Like In Game) stays on."""
    settings = arm.sz_rdr_expr
    try:
        posed = json.loads(settings.posed or "[]")
    except ValueError:
        posed = []
    for name in posed:
        pb = arm.pose.bones.get(name)
        if pb is not None:
            pb.matrix_basis = Matrix.Identity(4)
    if settings.highlight:          # the bones Show Bones selected
        for pb in arm.pose.bones:
            _select(pb, False)
    arm.property_unset("sz_rdr_expr")
    _forget_history(arm)
    fit = getattr(arm, "sz_rdr_fit", None)
    if fit is not None and fit.on:
        from . import rdr_fit_ui
        rdr_fit_ui.refit(arm)


class SOLLUMZ_OT_rdr_expressions_remove(Operator):
    bl_idname = "sollumz.rdr_expressions_remove"
    bl_label = "Remove Expressions"
    bl_description = ("Take the sliders off this armature and put the bones they posed back at rest, as before "
                      "Set Up Expressions. Slider values that are not saved to a file are dropped (Ctrl+Z "
                      "brings them back)")
    bl_options = {"REGISTER", "UNDO"}

    poll = classmethod(lambda cls, context: _has_sliders(context))

    def execute(self, context):
        arm = target_armature(context)
        arms = [a for a in parts(arm) if len(a.sz_rdr_expr.values)]
        for a in arms:
            remove_setup(a)
        _redraw()
        self.report({"INFO"}, f"Expressions removed from '{arm.name}'"
                              + (f" and {len(arms) - 1} other part(s)" if len(arms) > 1 else ""))
        return {"FINISHED"}


def _program_bones(set_name: str) -> set:
    tags = set()
    for key in rx.data()["sets"][set_name]["programs"]:
        for ins in rx.data()["programs"][key]:
            if ins[0] in ("TrackSetOffset", "TrackSet") and ins[1] in (0, 1, 2):
                tags.add(ins[2])
    return tags


def _has_sliders(context) -> bool:
    arm = target_armature(context)
    return arm is not None and len(arm.sz_rdr_expr.values) > 0


class SOLLUMZ_OT_rdr_expressions_reset(Operator):
    bl_idname = "sollumz.rdr_expressions_reset"
    bl_label = "Reset"
    bl_description = "Set the slider back to 0 (Reset All: every slider)"
    bl_options = {"REGISTER", "UNDO"}

    index: IntProperty(name="Slider", default=-1, description="The slider to reset; -1 resets every slider")

    poll = classmethod(lambda cls, context: _has_sliders(context))

    def execute(self, context):
        arm = target_armature(context)
        settings = arm.sz_rdr_expr
        if 0 <= self.index < len(settings.values):
            values = values_of(settings)
            values.pop(settings.values[self.index].slider_id, None)
            set_values(arm, values, settings.extra)
        else:
            set_values(arm, {})
        record(arm, force=True)
        return {"FINISHED"}


class SOLLUMZ_OT_rdr_expressions_undo(Operator):
    bl_idname = "sollumz.rdr_expressions_undo"
    bl_label = "Undo"
    bl_description = "Undo the last slider change (only the sliders; Ctrl+Z also works but undoes everything)"

    redo: BoolProperty(default=False, options={"SKIP_SAVE"})

    @classmethod
    def poll(cls, context):
        return _has_sliders(context)

    @classmethod
    def description(cls, context, properties):
        return ("Redo the slider change that was undone" if properties.redo else cls.bl_description)

    def execute(self, context):
        if not _step_history(target_armature(context), back=not self.redo):
            self.report({"INFO"}, "Nothing to redo" if self.redo else "Nothing to undo")
            return {"CANCELLED"}
        return {"FINISHED"}


class SOLLUMZ_OT_rdr_expressions_revert_ymt(Operator):
    bl_idname = "sollumz.rdr_expressions_revert_ymt"
    bl_label = "Revert to YMT"
    bl_description = "Put back the values the chosen outfit has in the YMT, dropping your changes"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        arm = target_armature(context)
        return arm is not None and bool(arm.sz_rdr_expr.ymt_path)

    def execute(self, context):
        arm = target_armature(context)
        self.report({"INFO"}, load_outfit(arm, int(arm.sz_rdr_expr.ymt_outfit or 0)))
        return {"FINISHED"}


class SOLLUMZ_OT_rdr_expressions_load_ymt(Operator):
    bl_idname = "sollumz.rdr_expressions_load_ymt"
    bl_label = "Load from YMT"
    bl_description = ("Open a YMT (.ymt or .ymt.xml in the game's XML form) and take an outfit's slider values. "
                      "Choose the outfit (variation) in the panel afterwards")
    bl_options = {"REGISTER", "UNDO"}

    filepath: StringProperty(subtype="FILE_PATH")
    filter_glob: StringProperty(default="*.ymt;*.xml", options={"HIDDEN"})

    @classmethod
    def poll(cls, context):
        arm = target_armature(context)
        return arm is not None and len(arm.sz_rdr_expr.values) > 0

    def invoke(self, context, event):
        settings = target_armature(context).sz_rdr_expr
        if settings.ymt_path:
            self.filepath = settings.ymt_path
        context.window_manager.fileselect_add(self)
        return {"RUNNING_MODAL"}

    def execute(self, context):
        try:
            outfits = ymt_outfits(self.filepath, reload=True)
        except OSError as e:
            self.report({"ERROR"}, f"Cannot read the file: {e}")
            return {"CANCELLED"}
        if not outfits:
            self.report({"ERROR"}, "No outfit in this file has <expressions> with slider values (<id>/<value>)")
            return {"CANCELLED"}
        arm = target_armature(context)
        settings = arm.sz_rdr_expr
        global _SUSPENDED
        _SUSPENDED = True
        try:
            settings.ymt_path = self.filepath
            settings.ymt_outfit = "0"
        finally:
            _SUSPENDED = False
        msg = load_outfit(arm, 0)
        self.report({"INFO"}, f"{len(outfits)} outfit(s) with expressions in this file. {msg}")
        return {"FINISHED"}


class SOLLUMZ_OT_rdr_expressions_step_outfit(Operator):
    bl_idname = "sollumz.rdr_expressions_step_outfit"
    bl_label = "Next Variation"
    bl_description = "Load the next or previous outfit (variation) of the YMT"
    bl_options = {"REGISTER", "UNDO"}

    step: IntProperty(default=1)

    @classmethod
    def poll(cls, context):
        arm = target_armature(context)
        return arm is not None and bool(arm.sz_rdr_expr.ymt_path)

    def execute(self, context):
        arm = target_armature(context)
        settings = arm.sz_rdr_expr
        outfits = ymt_outfits(settings.ymt_path)
        if not outfits:
            self.report({"ERROR"}, "The YMT has no outfits with expressions (or cannot be read)")
            return {"CANCELLED"}
        settings.ymt_outfit = str((int(settings.ymt_outfit or 0) + self.step) % len(outfits))   # loads it
        return {"FINISHED"}


def extra_values(settings) -> dict:
    try:
        return {int(k): float(v) for k, v in json.loads(settings.extra or "{}").items()}
    except (ValueError, AttributeError):
        return {}


def ymt_block(settings, indent: str = "", step: str = "  ") -> str:
    """The sliders that are not 0 as a YMT <expressions> block, grouped and named in comments."""
    values = values_of(settings)
    values.update({k: v for k, v in extra_values(settings).items() if k not in values})
    if not values:
        return indent + "<expressions/>"
    groups = {v.slider_id: v.group for v in settings.values}
    order = [("face", "Face Sliders"), ("body", "Body Sliders"), ("hat", "Hat Sliders"), ("", "Other Sliders")]
    lines = [indent + "<expressions>"]
    for group, title in order:
        ids = [k for k in values if groups.get(k, "") == group]
        if not ids:
            continue
        lines.append(f"{indent}{step}<!-- {title} -->")
        for k in ids:
            lines += [f"{indent}{step}<!-- {rx.slider_name(k)} -->", f"{indent}{step}<Item>",
                      f'{indent}{step}{step}<id value="{k}" />', f'{indent}{step}{step}<value value="{values[k]:.6f}" />',
                      f"{indent}{step}</Item>"]
    lines.append(indent + "</expressions>")
    return "\n".join(lines)


def _count(settings) -> int:
    return len(values_of(settings)) + len([k for k in extra_values(settings) if k not in values_of(settings)])


class SOLLUMZ_OT_rdr_expressions_copy_ymt(Operator):
    bl_idname = "sollumz.rdr_expressions_copy_ymt"
    bl_label = "Copy"
    bl_description = ("Copy the sliders that are not 0 as a YMT <expressions> block, to paste over an "
                      "outfit's <expressions> in a YMT")

    poll = classmethod(lambda cls, context: _has_sliders(context))

    def execute(self, context):
        settings = target_armature(context).sz_rdr_expr
        context.window_manager.clipboard = ymt_block(settings)
        self.report({"INFO"}, f"Copied {_count(settings)} slider value(s) as a YMT <expressions> block")
        return {"FINISHED"}


class SOLLUMZ_OT_rdr_expressions_save_ymt(Operator):
    bl_idname = "sollumz.rdr_expressions_save_ymt"
    bl_label = "Save"
    bl_description = "Save the sliders that are not 0 as a YMT <expressions> block in a text file"

    filepath: StringProperty(subtype="FILE_PATH")
    filter_glob: StringProperty(default="*.xml;*.txt", options={"HIDDEN"})
    check_existing: BoolProperty(default=True, options={"HIDDEN"})

    poll = classmethod(lambda cls, context: _has_sliders(context))

    def invoke(self, context, event):
        arm = target_armature(context)
        settings = arm.sz_rdr_expr
        name = arm.name
        if settings.ymt_path:
            outfits = ymt_outfits(settings.ymt_path)
            try:
                name = outfits[int(settings.ymt_outfit or 0)][0]
            except (IndexError, ValueError):
                pass
        name = re.sub(r"[^\w\- ]+", "", name).strip().replace(" ", "_") or "expressions"
        folder = os.path.dirname(bpy.path.abspath(settings.ymt_path)) if settings.ymt_path else ""
        self.filepath = os.path.join(folder, f"{name}_expressions.xml")
        context.window_manager.fileselect_add(self)
        return {"RUNNING_MODAL"}

    def execute(self, context):
        settings = target_armature(context).sz_rdr_expr
        path = bpy.path.ensure_ext(self.filepath, ".xml") if not self.filepath.lower().endswith((".xml", ".txt")) \
            else self.filepath
        try:
            with open(path, "w", encoding="utf-8") as f:
                f.write(ymt_block(settings) + "\n")
        except OSError as e:
            self.report({"ERROR"}, f"Cannot write the file: {e}")
            return {"CANCELLED"}
        self.report({"INFO"}, f"Saved {_count(settings)} slider value(s) to {path}")
        return {"FINISHED"}


class SOLLUMZ_OT_rdr_expressions_bake(Operator):
    bl_idname = "sollumz.rdr_expressions_bake"
    bl_label = "Bake Into Mesh"
    bl_description = ("Make the face and body sliders part of the meshes, every detail level, so an export keeps "
                      "the shape. The bones do not move, and hat sliders are not baked. Take the same values out "
                      "of the ped's YMT, or the game applies them twice")
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        if not _has_sliders(context):
            return False
        return any(abs(v.value) > 1e-6 and v.group in _BAKE_GROUPS
                   for v in target_armature(context).sz_rdr_expr.values)

    def execute(self, context):
        arm = target_armature(context)
        if context.object is not None and context.object.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")
        if not deformed_meshes(arm):
            self.report({"WARNING"}, f"No mesh is skinned to '{arm.name}'")
            return {"CANCELLED"}
        changed = bake(context, arm)
        _redraw()
        if not changed:
            self.report({"WARNING"}, "These sliders move none of the meshes, so nothing was baked")
            return {"CANCELLED"}
        self.report({"INFO"}, f"Baked into {changed} mesh(es). Remove the same face and body values from the "
                              "YMT's <expressions>, or the game applies them twice")
        return {"FINISHED"}


class SOLLUMZ_OT_rdr_expressions_unbake(Operator):
    bl_idname = "sollumz.rdr_expressions_unbake"
    bl_label = "Undo Bake"
    bl_description = "Give the meshes their shape from before Bake Into Mesh, and the sliders their values"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        arm = target_armature(context)
        return arm is not None and bool(baked_meshes(arm))

    def execute(self, context):
        if context.object is not None and context.object.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")
        count = unbake(target_armature(context))
        _redraw()
        self.report({"INFO"}, f"Removed the baked shape from {count} mesh(es)")
        return {"FINISHED"}


# ---- UI ---------------------------------------------------------------------------------

_GROUP_ICONS = {"face": "USER", "body": "ARMATURE_DATA", "hat": "MESH_CONE"}


class SOLLUMZ_UL_rdr_expressions(UIList):
    bl_idname = "SOLLUMZ_UL_rdr_expressions"

    def draw_item(self, context, layout, data, item, icon, active_data, active_propname, index):
        changed = abs(item.value) > 1e-6
        split = layout.split(factor=0.6, align=True)
        if data.show == "ALL":
            split.label(text=item.name, icon=_GROUP_ICONS.get(item.group, "DOT"))
        else:
            split.label(text=item.name)
        row = split.row(align=True)
        row.prop(item, "value", text="", slider=True)
        if changed:
            row.operator(SOLLUMZ_OT_rdr_expressions_reset.bl_idname, text="", icon="X", emboss=False).index = index
        else:
            row.label(text="", icon="BLANK1")

    def filter_items(self, context, data, propname):
        items = getattr(data, propname)
        flags = []
        for item in items:
            visible = (data.show == "ALL" or item.group == data.show.lower()) and \
                      (not data.changed_only or abs(item.value) > 1e-6)
            if visible and self.filter_name:
                visible = self.filter_name.lower() in item.name.lower()
            flags.append(self.bitflag_filter_item if visible else 0)
        return flags, []


def _section(layout, idname: str, title: str, icon: str, closed: bool = False):
    """A collapsible section (Blender 4.1+), or a plain heading on older versions."""
    if hasattr(layout, "panel"):
        header, body = layout.panel(idname, default_closed=closed)
        header.label(text=title, icon=icon)
        return body
    layout.label(text=title, icon=icon)
    return layout


class SOLLUMZ_PT_rdr_expressions(Panel):
    bl_label = "RDR2 Expressions"
    bl_idname = "SOLLUMZ_PT_rdr_expressions"
    bl_category = "Sollumz Tools"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_options = {"DEFAULT_CLOSED"}
    bl_parent_id = "SOLLUMZ_PT_rdr_fork"
    bl_order = 2

    @classmethod

    def poll(cls, context):
        return target_armature(context) is not None

    def draw_header(self, context):
        self.layout.label(text="", icon="SHAPEKEY_DATA")

    def draw(self, context):
        layout = self.layout
        arm = target_armature(context)
        settings = arm.sz_rdr_expr
        if not rx.available():
            layout.label(text="The expression data is missing from the add-on", icon="ERROR")
            return
        if len(settings.values) == 0:
            box = layout.box()
            box.label(text=arm.name, icon="ARMATURE_DATA")
            box.label(text="Give this armature the game's face, body and hat sliders.")
            row = box.row()
            row.scale_y = 1.4
            row.operator(SOLLUMZ_OT_rdr_expressions_setup.bl_idname, icon="ADD")
            if SOLLUMZ_OT_rdr_expressions_unbake.poll(context):
                box.operator(SOLLUMZ_OT_rdr_expressions_unbake.bl_idname, icon="LOOP_BACK")
            return
        sync_history(arm)
        h = history(arm)

        # top bar: armature, set, live
        row = layout.row(align=True)
        row.label(text=arm.name, icon="ARMATURE_DATA")
        row.prop(settings, "live", text="", toggle=True, icon="HIDE_OFF" if settings.live else "HIDE_ON")
        layout.prop(settings, "expression_set", text="")
        count = len(parts(arm))
        layout.prop(context.scene, "sz_rdr_expr_all", toggle=True, icon="LINKED" if sharing() else "UNLINKED",
                    text=f"All Parts ({count} skeletons)" if count > 1 else "All Parts")

        # undo / redo / reset
        row = layout.row(align=True)
        sub = row.row(align=True)
        sub.enabled = bool(h["undo"])
        sub.operator(SOLLUMZ_OT_rdr_expressions_undo.bl_idname, text="Undo", icon="LOOP_BACK")
        sub = row.row(align=True)
        sub.enabled = bool(h["redo"])
        sub.operator(SOLLUMZ_OT_rdr_expressions_undo.bl_idname, text="Redo", icon="LOOP_FORWARDS").redo = True
        row.separator()
        row.operator(SOLLUMZ_OT_rdr_expressions_reset.bl_idname, text="Reset All", icon="X").index = -1

        # the slider being edited
        if 0 <= settings.active < len(settings.values):
            item = settings.values[settings.active]
            box = layout.box()
            head = box.row()
            head.label(text=item.name, icon=_GROUP_ICONS.get(item.group, "DOT"))
            head.label(text=f"Editing · {item.group.title()}")
            row = box.row(align=True)
            row.scale_y = 1.3
            row.prop(item, "value", text="", slider=True)
            row.operator(SOLLUMZ_OT_rdr_expressions_reset.bl_idname, text="", icon="X").index = settings.active
            moved = rx.bones_moved_by(settings.expression_set, item.slider_id)
            present = len(moved & set(_bones_by_tag(arm)))
            row = box.row(align=True)
            text = f"Moves {present} bone{'s' if present != 1 else ''}"
            if present < len(moved):
                text += f" ({len(moved) - present} not in this armature)"
            row.label(text=text)
            row.prop(settings, "highlight", text="Show Bones", toggle=True, icon="BONE_DATA")
            sub = box.row()
            sub.enabled = False
            sub.label(text=f"Id {item.slider_id} · 0x{item.slider_id:04X}")
            if item.group == "hat":
                z = next((v.value for v in settings.values if v.slider_id == rx.HAT_Z), 0.0)
                if z >= 0.0:
                    col = box.column(align=True)
                    col.label(text="The game uses the hat sliders only while", icon="INFO")
                    col.label(text="Hat Z - Up / Down is below 0.")

        # slider list
        changed = len(values_of(settings))
        body = _section(layout, "SOLLUMZ_rdr_expr_sliders",
                        f"Sliders · {changed} changed" if changed else "Sliders", "OPTIONS")
        if body:
            counts = {}
            for v in settings.values:
                counts[v.group] = counts.get(v.group, 0) + 1
            row = body.row(align=True)
            row.prop_enum(settings, "show", "ALL", text=f"All {len(settings.values)}")
            for key, label in (("FACE", "Face"), ("BODY", "Body"), ("HAT", "Hat")):
                if counts.get(key.lower()):
                    row.prop_enum(settings, "show", key, text=f"{label} {counts[key.lower()]}")
            row.prop(settings, "changed_only", text="", icon="FILTER")
            body.template_list(SOLLUMZ_UL_rdr_expressions.bl_idname, "", settings, "values", settings, "active",
                               rows=10)

        # YMT
        body = _section(layout, "SOLLUMZ_rdr_expr_ymt", "YMT", "FILE")
        if body:
            if settings.ymt_path:
                box = body.box()
                row = box.row(align=True)
                row.label(text=os.path.basename(bpy.path.abspath(settings.ymt_path)), icon="FILE")
                row.operator(SOLLUMZ_OT_rdr_expressions_load_ymt.bl_idname, text="", icon="FILEBROWSER")
                row = box.row(align=True)
                row.operator(SOLLUMZ_OT_rdr_expressions_step_outfit.bl_idname, text="", icon="TRIA_LEFT").step = -1
                row.prop(settings, "ymt_outfit", text="")
                row.operator(SOLLUMZ_OT_rdr_expressions_step_outfit.bl_idname, text="", icon="TRIA_RIGHT").step = 1
                diff = ymt_difference(settings)
                row = box.row(align=True)
                if diff == 0:
                    row.label(text="Same as the YMT", icon="CHECKMARK")
                elif diff is not None:
                    row.label(text=f"{diff} changed", icon="MODIFIER_ON")
                sub = row.row(align=True)
                sub.enabled = bool(diff)
                sub.operator(SOLLUMZ_OT_rdr_expressions_revert_ymt.bl_idname, text="Revert", icon="FILE_REFRESH")
            else:
                row = body.row()
                row.scale_y = 1.2
                row.operator(SOLLUMZ_OT_rdr_expressions_load_ymt.bl_idname, icon="IMPORT")
            extra = extra_values(settings)
            if extra:
                body.label(text=f"Also kept: {', '.join(rx.slider_name(k) for k in list(extra)[:2])}"
                                + (f" +{len(extra) - 2}" if len(extra) > 2 else ""), icon="PINNED")
            col = body.column(align=True)
            col.label(text="Export as YMT <expressions>:")
            row = col.row(align=True)
            row.operator(SOLLUMZ_OT_rdr_expressions_copy_ymt.bl_idname, text="Copy", icon="COPYDOWN")
            row.operator(SOLLUMZ_OT_rdr_expressions_save_ymt.bl_idname, text="Save as File", icon="EXPORT")
            box = body.box()
            box.label(text="Write straight into a YMT:")
            box.prop(settings, "target_path", text="")
            box.prop(settings, "target_outfit", text="")
            box.operator(SOLLUMZ_OT_rdr_expressions_write_ymt.bl_idname, icon="FILE_TICK")

        # bake
        body = _section(layout, "SOLLUMZ_rdr_expr_bake", "Bake", "MESH_DATA")
        if body:
            col = body.column(align=True)
            row = col.row()
            row.scale_y = 1.2
            row.operator(SOLLUMZ_OT_rdr_expressions_bake.bl_idname, icon="MESH_DATA")
            if SOLLUMZ_OT_rdr_expressions_unbake.poll(context):
                col.operator(SOLLUMZ_OT_rdr_expressions_unbake.bl_idname, icon="LOOP_BACK")
                col.label(text="Baked: exports keep the shape.", icon="CHECKMARK")
                col.label(text="Take those values out of the YMT.")
            else:
                col.label(text="Sliders alone are not exported.", icon="INFO")

        layout.separator()
        layout.operator(SOLLUMZ_OT_rdr_expressions_remove.bl_idname, icon="TRASH")


def register():
    bpy.types.Object.sz_rdr_expr = PointerProperty(type=RDRExpressionSettings)
    bpy.types.Scene.sz_rdr_expr_all = BoolProperty(
        name="All Parts", default=True, update=_on_all_parts,
        description="One set of sliders for every piece of the ped, as in the game: the skeletons that stand in "
                    "the same spot. Off: each skeleton has its own")
    bpy.app.handlers.depsgraph_update_post.append(_on_scene_change)


def unregister():
    if _on_scene_change in bpy.app.handlers.depsgraph_update_post:
        bpy.app.handlers.depsgraph_update_post.remove(_on_scene_change)
    if bpy.app.timers.is_registered(_share_with_new):
        bpy.app.timers.unregister(_share_with_new)
    del bpy.types.Scene.sz_rdr_expr_all
    del bpy.types.Object.sz_rdr_expr

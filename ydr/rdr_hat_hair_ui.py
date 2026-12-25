"""Sir Joseph's Fork Options > Hat Flattening: give a haircut the weights that let hats flatten
it, adjust how it flattens, and show it under a hat (see ydr/rdr_hat_hair)."""
from contextlib import contextmanager

import numpy as np
from mathutils import Matrix, Quaternion, Vector

import bpy
from bpy.props import BoolProperty, EnumProperty, FloatProperty, PointerProperty, StringProperty
from bpy.types import Operator, Panel, PropertyGroup

from . import rdr_hat_hair as hh
from .rdr_cloth_binding import CLOTH_DRIVEN_ATTR
from .rdr_expressions_ui import _basis, _bones_by_tag
from .vertex_buffer_builder import rdr_stored_weights_state
from ..lods import LODLevel
from ..rdr_fork_ui import FORK_PANEL_ID
from ..tools.meshhelper import STORED_WEIGHTS_SIGNATURE_PROP

BASE_ATTR = "sz_hat_flat_"          # + bone number 0..8: the haircut's own shares, before the sliders
CLOTH_PREFIXES = ("UNKNOWN_BONE.", "CLOTH_")
UNNAMED_PREFIX = "BONE.#"           # + tag: weights on a bone this skeleton does not have
MAX_INFLUENCES = 8                  # all a game vertex holds; export drops any more
HAIR_SLOTS = 2                      # hair bones a vertex with no room to spare still gets
ASIDE_ATTR = "sz_hat_aside_"        # bone0/part0, bone1/part1: weights set aside to make room
ASIDE_NAMES = "sz_hat_aside_names"
STAND_IN = "sz_hat_stand_in"        # marks a bone the preview added for one the skeleton lacks


# ---- the haircut and its skeleton ------------------------------------------------------

def armature_of(obj):
    arm = obj.find_armature()
    if arm is None and obj.parent is not None and obj.parent.type == "ARMATURE":
        arm = obj.parent
    return arm


def haircuts(context) -> list:
    """The selected meshes that hang on a skeleton, the active one first."""
    objs = [context.active_object] + [o for o in context.selected_objects if o != context.active_object]
    return [o for o in objs if o is not None and o.type == "MESH" and armature_of(o) is not None]


def _sex(obj, arm, head: Vector) -> str:
    names = " ".join(n.lower() for n in (obj.name, arm.name))
    if any(mark in names for mark in ("_fr", "_fs", "female")):
        return "female"
    if any(mark in names for mark in ("_mr", "_ms", "male", "player_zero", "player_three")):
        return "male"
    return "female" if abs(head.z - hh.head_height("female")) < abs(head.z - hh.head_height("male")) else "male"


@contextmanager
def _bone_editing(arm):
    """The armature's edit bones, leaving the mode, selection and visibility as they were."""
    view_layer = bpy.context.view_layer
    active, hidden = view_layer.objects.active, arm.hide_get()
    mode = active.mode if active is not None else "OBJECT"
    if mode != "OBJECT":
        bpy.ops.object.mode_set(mode="OBJECT")
    try:
        arm.hide_set(False)
        view_layer.objects.active = arm
        bpy.ops.object.mode_set(mode="EDIT")
        yield arm.data.edit_bones
    finally:
        if arm.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")
        arm.hide_set(hidden)
        view_layer.objects.active = active
        if mode != "OBJECT":
            bpy.ops.object.mode_set(mode=mode)


def hair_bones(context, arm, create: bool) -> list[str]:
    """Names of the nine hair bones in this skeleton, in the data's order; with create, the ones
    it lacks are added under SKEL_Head where the game's skeletons have them."""
    by_tag = {t: pb.name for t, pb in _bones_by_tag(arm).items()}
    missing = [n for n, t in zip(hh.bone_names(), hh.bone_tags()) if t not in by_tag]
    if missing and create:
        head = by_tag.get(hh.HEAD_TAG)
        if head is None:
            raise ValueError(f"'{arm.name}' has no SKEL_Head bone")
        made = []
        with _bone_editing(arm) as bones:
            origin = bones[head].head.copy()

            def add(name, parent, height):
                bone = bones.new(name)
                bone.head = origin + Vector((0.0, 0.0, height))
                bone.tail = bone.head + Vector((0.0, 0.03, 0.0))    # along +Y: no turn, as in game
                bone.roll = 0.0
                bone.parent = bones[parent]
                made.append(bone.name)
                return bone.name

            loc = by_tag.get(hh.LOC_TAG) or add(hh.LOC_BONE, head, 0.0)
            for name in missing:
                add(name, loc, hh.BONE_HEIGHTS[name])
        tags = dict(zip(hh.bone_names(), hh.bone_tags()))
        tags[hh.LOC_BONE] = hh.LOC_TAG
        for name in made:
            props = arm.data.bones[name].bone_properties
            props.tag = tags[name]
            for flag in ("ScaleX", "ScaleY", "ScaleZ"):
                props.flags.add().name = flag
        by_tag = {t: pb.name for t, pb in _bones_by_tag(arm).items()}
    return [by_tag.get(t, n) for n, t in zip(hh.bone_names(), hh.bone_tags())]


# ---- weights ---------------------------------------------------------------------------

def _each_lod(obj):
    """Run through every LOD mesh with it active (vertex groups belong to the mesh)."""
    lods = getattr(obj, "sz_lods", None)
    levels = [lv for lv in LODLevel if lods is not None and lods.get_lod(lv).mesh is not None]
    if not levels:
        yield "high", obj.data
        return
    before = lods.active_lod_level
    try:
        for level in levels:
            lods.active_lod_level = level
            yield str(level).split(".")[-1].lower(), obj.data
    finally:
        lods.active_lod_level = before


def _is_bone_group(name: str, arm) -> bool:
    return name in arm.data.bones or (name.startswith(UNNAMED_PREFIX) and name[len(UNNAMED_PREFIX):].isdecimal())


def has_hair_weights(obj, arm) -> bool:
    names = set(hair_bones(None, arm, create=False)) | {f"{UNNAMED_PREFIX}{t}" for t in hh.bone_tags()}
    groups = {g.index for g in obj.vertex_groups if g.name in names}
    return bool(groups) and any(e.group in groups and e.weight > 0.001
                                for v in obj.data.vertices for e in v.groups)


def _cloth_vertices(obj, mesh) -> np.ndarray:
    driven = np.zeros(len(mesh.vertices), dtype=bool)
    attr = mesh.attributes.get(CLOTH_DRIVEN_ATTR)
    if attr is not None:
        attr.data.foreach_get("value", driven)
    groups = {g.index for g in obj.vertex_groups if g.name.startswith(CLOTH_PREFIXES)}
    if groups:
        for v in mesh.vertices:
            if any(e.group in groups for e in v.groups):
                driven[v.index] = True
    return driven


def _read(obj, arm, bones: list[str]):
    """(shares of the nine hair bones (n, 9), [{group: weight} of the other bones])."""
    hair = {obj.vertex_groups[name].index: i for i, name in enumerate(bones) if name in obj.vertex_groups}
    other = {g.index for g in obj.vertex_groups if _is_bone_group(g.name, arm) and g.index not in hair}
    shares = np.zeros((len(obj.data.vertices), len(bones)))
    rest: list[dict] = []
    for v in obj.data.vertices:
        mine = {}
        for e in v.groups:
            if e.group in hair:
                shares[v.index, hair[e.group]] += e.weight
            elif e.group in other and e.weight > 0.0:
                mine[e.group] = e.weight
        total = shares[v.index].sum() + sum(mine.values())
        if total > 0.0:
            shares[v.index] /= total
        rest.append(mine)
    return shares, rest


def _fit(others: dict, hair: np.ndarray):
    """Make one vertex's bones fit MAX_INFLUENCES. others: {group: weight}, hair: the nine hair
    shares. Returns (others that stay, hair shares, others set aside)."""
    used = np.flatnonzero(hair)
    room = MAX_INFLUENCES - len(others)
    if len(used) <= room:
        return others, hair, {}
    slots = min(len(used), max(room, HAIR_SLOTS))
    out = np.zeros_like(hair)
    if slots:
        keep = used[np.argsort(hair[used])[::-1][:slots]]
        out[keep] = hair[keep] * (hair.sum() / hair[keep].sum())    # the same give, on fewer bones
    total = sum(others.values())
    ranked, step, last = {}, 0, None       # nearly equal weights count as equal, so that rounding
    for g in sorted(others, key=others.get, reverse=True):   # never changes which one goes
        if last is not None and last - others[g] > total / 512.0:
            step += 1
        ranked[g], last = step, others[g]
    order = sorted(others, key=lambda g: (ranked[g], g))
    count = MAX_INFLUENCES - slots
    return {g: others[g] for g in order[:count]}, out, {g: others[g] for g in order[count:]}


def _read_aside(mesh) -> dict:
    """{vertex: {group name: its size next to the other bones that stayed}}"""
    names = mesh.get(ASIDE_NAMES, "").split("\n")
    out: dict[int, dict[str, float]] = {}
    for slot in range(2):
        bone_attr = mesh.attributes.get(f"{ASIDE_ATTR}bone{slot}")
        part_attr = mesh.attributes.get(f"{ASIDE_ATTR}part{slot}")
        if bone_attr is None or part_attr is None:
            continue
        bone = np.zeros(len(mesh.vertices), dtype=np.int32)
        part = np.zeros(len(mesh.vertices), dtype=np.float32)
        bone_attr.data.foreach_get("value", bone)
        part_attr.data.foreach_get("value", part)
        for i in np.flatnonzero(part > 0.0):
            if 0 <= bone[i] < len(names):
                out.setdefault(int(i), {})[names[bone[i]]] = float(part[i])
    return out


def _write_aside(mesh, aside: dict) -> None:
    for name in [a.name for a in mesh.attributes if a.name.startswith(ASIDE_ATTR)]:
        mesh.attributes.remove(mesh.attributes[name])
    if ASIDE_NAMES in mesh:
        del mesh[ASIDE_NAMES]
    if not aside:
        return
    names = sorted({name for parts in aside.values() for name in parts})
    mesh[ASIDE_NAMES] = "\n".join(names)
    number = {name: i for i, name in enumerate(names)}
    for slot in range(2):
        bone = np.zeros(len(mesh.vertices), dtype=np.int32)
        part = np.zeros(len(mesh.vertices), dtype=np.float32)
        for i, parts in aside.items():
            largest = sorted(parts.items(), key=lambda kv: kv[1], reverse=True)
            if slot < len(largest):
                bone[i], part[i] = number[largest[slot][0]], largest[slot][1]
        mesh.attributes.new(f"{ASIDE_ATTR}bone{slot}", "INT", "POINT").data.foreach_set("value", bone)
        mesh.attributes.new(f"{ASIDE_ATTR}part{slot}", "FLOAT", "POINT").data.foreach_set("value", part)


def _write(group, values: dict) -> None:
    """values: {vertex: weight}. Vertices with the same weight go in together: much faster."""
    by_weight: dict[float, list[int]] = {}
    gone = []
    for vertex, weight in values.items():
        weight = round(float(weight) * 4096.0) / 4096.0
        if weight > 0.0:
            by_weight.setdefault(weight, []).append(vertex)
        else:
            gone.append(vertex)
    if gone:
        group.remove(gone)
    for weight, vertices in by_weight.items():
        group.add(vertices, weight, "REPLACE")


def _forget_old_weights(obj, key: str) -> None:
    """Meshes imported before weight edits could be told apart would export their old weights."""
    if rdr_stored_weights_state(obj.data, obj, key) != "legacy":
        return
    for prop in (f"sz_orig_blend_weights_{key}", f"sz_orig_blend_indices_{key}",
                 f"sz_orig_blend_weights2_{key}", f"sz_orig_blend_indices2_{key}",
                 f"{STORED_WEIGHTS_SIGNATURE_PROP}_{key}"):
        if prop in obj:
            del obj[prop]


def _base_of(mesh, shares: np.ndarray) -> np.ndarray:
    """The haircut's own shares, kept on the mesh the first time."""
    names = [f"{BASE_ATTR}{i}" for i in range(shares.shape[1])]
    if any(mesh.attributes.get(n) is None for n in names):
        for i, name in enumerate(names):
            attr = mesh.attributes.get(name) or mesh.attributes.new(name, "FLOAT", "POINT")
            attr.data.foreach_set("value", shares[:, i].astype(np.float32))
        return shares
    base = np.zeros_like(shares, dtype=np.float32)
    for i, name in enumerate(names):
        mesh.attributes[name].data.foreach_get("value", base[:, i])
    return base.astype(np.float64)


def apply_to(context, obj) -> tuple[int, int]:
    """Weight every LOD as the object's settings say. Returns (vertices that flatten, vertices
    left alone because the cloth simulation drives them), of the highest LOD."""
    if context.mode.startswith("EDIT"):
        raise ValueError("Leave Edit Mode first")
    settings = obj.sz_rdr_hat
    arm = armature_of(obj)
    bones = hair_bones(context, arm, create=True)
    head_bone = _bones_by_tag(arm)[hh.HEAD_TAG].bone
    head = head_bone.head_local.copy()
    sex = _sex(obj, arm, head)
    sides = {side: getattr(settings, side) for side in ("top", "front", "back", "sides")}
    to_arm = np.array(arm.matrix_world.inverted() @ obj.matrix_world)
    report = None
    for key, mesh in _each_lod(obj):
        n = len(mesh.vertices)
        if not n:
            continue
        # weights on a hair bone the skeleton lacked until now: give them its name
        for name, tag in zip(bones, hh.bone_tags()):
            unnamed = obj.vertex_groups.get(f"{UNNAMED_PREFIX}{tag}")
            if unnamed is not None and name not in obj.vertex_groups:
                unnamed.name = name
        shares, rest = _read(obj, arm, bones)
        aside = _read_aside(mesh)
        for i, parts in aside.items():     # bring back what was set aside, then fit again
            total = sum(rest[i].values())
            for name, part in parts.items():
                group = obj.vertex_groups.get(name)
                if group is not None and group.index not in rest[i]:
                    rest[i][group.index] = part * total
        if settings.source == "OWN":
            base = _base_of(mesh, shares)
        else:
            co = np.empty(n * 3, dtype=np.float32)
            mesh.vertices.foreach_get("co", co)
            points = co.reshape((n, 3)) @ to_arm[:3, :3].T + to_arm[:3, 3]
            base = hh.sample(sex, points - np.array(head), settings.reach / 100.0)
        new = hh.scaled(base, settings.strength, sides) if settings.active else np.zeros_like(shares)
        new[new < 1.0 / 512.0] = 0.0
        cloth = _cloth_vertices(obj, mesh)
        changing = (new.sum(1) > 0) | (shares.sum(1) > 0)
        changing[list(aside)] = True
        touched = [int(i) for i in np.flatnonzero(changing) if not cloth[i]]
        for name in bones:
            if name not in obj.vertex_groups:
                obj.vertex_groups.new(name=name)
        head_group = obj.vertex_groups.get(head_bone.name) or obj.vertex_groups.new(name=head_bone.name)
        values: dict[int, dict[int, float]] = {}
        names = {g.index: g.name for g in obj.vertex_groups}
        set_aside = {}
        for i in touched:
            others, new[i], spare = _fit(rest[i], new[i])
            keep = 1.0 - new[i].sum()
            total = sum(others.values())
            if total > 0.0:
                for group, weight in others.items():
                    values.setdefault(group, {})[i] = weight / total * keep
                for group in spare:
                    values.setdefault(group, {})[i] = 0.0
                if spare:
                    set_aside[i] = {names[group]: weight / total for group, weight in spare.items()}
            else:
                values.setdefault(head_group.index, {})[i] = keep
            for b, name in enumerate(bones):
                values.setdefault(obj.vertex_groups[name].index, {})[i] = new[i, b]
        for group, weights in values.items():
            _write(obj.vertex_groups[group], weights)
        _write_aside(mesh, set_aside)
        if not settings.active:
            for name in bones:
                obj.vertex_groups.remove(obj.vertex_groups[name])
        _forget_old_weights(obj, key)
        mesh.update()
        if report is None or key == "high":
            report = (int((new.sum(1) > 0.02).sum() - (cloth & (new.sum(1) > 0.02)).sum()), int(cloth.sum()))
    obj.data.update_tag()
    return report or (0, 0)


def _report(obj, got: tuple[int, int]) -> str:
    flat, cloth = got
    text = f"{flat} vertices flatten"
    return text + (f"; {cloth} driven by cloth are left alone" if cloth else "")


# ---- the preview -------------------------------------------------------------------------

def _pose(arm, result, sizes: dict, still) -> None:
    bones = _bones_by_tag(arm)
    for tag in hh.bone_tags() + [hh.HAT_LOC_TAG, hh.HAT_TURN_TAG]:
        if tag in bones:
            bones[tag].matrix_basis = Matrix.Identity(4)
    if result is None:
        return
    head = bones.get(hh.HEAD_TAG)
    heights = {t: hh.BONE_HEIGHTS[n] for n, t in zip(hh.bone_names(), hh.bone_tags())}
    for tag, size in sizes.items():
        if tag not in bones:
            continue
        bone = bones[tag].bone
        scale = Matrix.Diagonal((*(max(s, 0.0) for s in size), 1.0))
        if head is not None:
            # Squash about the point the game's haircuts were made for: many character
            # skeletons keep these bones down at the head bone itself.
            pivot = head.bone.head_local + Vector((0.0, 0.0, heights[tag]))
            off = Matrix.Translation(bone.matrix_local.to_3x3().inverted() @ (pivot - bone.head_local))
            scale = off @ scale @ off.inverted()
        bones[tag].matrix_basis = scale
    hat = bones.get(hh.HAT_LOC_TAG)
    if hat is not None and (hh.HAT_LOC_TAG, 0) in result:
        hat.matrix_basis = _basis(hat.bone, {0: result[(hh.HAT_LOC_TAG, 0)][0][:3]})
    turn = bones.get(hh.HAT_TURN_TAG)
    if turn is not None and still is not None:
        x, y, z, w = result[(hh.HAT_TURN_TAG, 1)][0]
        a, b, c, d = still
        turn.matrix_basis = (Quaternion((d, a, b, c)).inverted() @ Quaternion((w, x, y, z))).to_matrix().to_4x4()


def _stand_ins(arm, meshes: list, wanted: bool) -> None:
    """Blender leaves out weights on bones a skeleton lacks, so hair that has some would be
    squashed far harder than in game. While a hat is shown, bones that stay still stand in for
    them (and export takes them out: see without_stand_ins)."""
    needed = set()
    if wanted:
        hair = set(hair_bones(None, arm, create=False))
        for obj in meshes:
            names = {g.name for g in obj.vertex_groups}
            if hair & names:
                needed |= {n for n in names if n.startswith(UNNAMED_PREFIX) and _is_bone_group(n, arm)}
        # never for a hair bone: the real one has to be made, not stood in for
        needed -= {f"{UNNAMED_PREFIX}{t}" for t in [*hh.bone_tags(), hh.LOC_TAG]}
    add = sorted(n for n in needed if n not in arm.data.bones)
    drop = [b.name for b in arm.data.bones if b.get(STAND_IN) and b.name not in needed]
    head = _bones_by_tag(arm).get(hh.HEAD_TAG)
    head = head.name if head is not None else None
    if head is None:
        add = []
    if not add and not drop:
        return
    try:
        with _bone_editing(arm) as bones:
            for name in drop:
                bones.remove(bones[name])
            for name in add:
                bone = bones.new(name)
                bone.head = bones[head].head.copy()
                bone.tail = bone.head + Vector((0.0, 0.01, 0.0))
                bone.parent = bones[head]
    except RuntimeError:       # a skeleton that cannot be edited here (hidden from the viewport)
        return
    for name in add:
        bone = arm.data.bones[name]
        bone[STAND_IN] = True
        bone.bone_properties.tag = int(name[len(UNNAMED_PREFIX):])


@contextmanager
def without_stand_ins(scene):
    """For export: the preview's stand-in bones are not part of any skeleton."""
    arms = [o for o in scene.objects if o.type == "ARMATURE" and any(b.get(STAND_IN) for b in o.data.bones)]
    for arm in arms:
        _stand_ins(arm, [], wanted=False)
    try:
        yield
    finally:
        if arms:
            preview(scene)


def preview(scene) -> None:
    """Pose the hair bones and the hat's bones of every skeleton in the scene as the game does
    under a hat (a hat imported by itself has its own skeleton)."""
    settings = scene.sz_rdr_hat_preview
    result, sizes, still = None, {}, None
    if settings.show:
        result = hh.under_hat(settings.height, settings.tip, settings.press)
        sizes = hh.hair_sizes(result)
        rest = hh.run(hh.data()["program"], {})
        if (hh.HAT_TURN_TAG, 1) in rest and (hh.HAT_TURN_TAG, 1) in result:
            still = rest[(hh.HAT_TURN_TAG, 1)][0]
    meshes: dict = {}
    for obj in scene.objects:
        if obj.type == "MESH" and armature_of(obj) is not None:
            meshes.setdefault(armature_of(obj), []).append(obj)
    for obj in scene.objects:
        if obj.type != "ARMATURE":
            continue
        _stand_ins(obj, meshes.get(obj, []), settings.show)
        _pose(obj, result, sizes, still)


# ---- settings, operators, panel ------------------------------------------------------------

def _changed(settings, context):
    obj = settings.id_data
    if not settings.active:
        return
    try:
        settings.info = _report(obj, apply_to(context, obj))
    except ValueError as e:
        settings.info = str(e)
        return
    # other selected haircuts that are being adjusted follow along
    for other in haircuts(context):
        theirs = other.sz_rdr_hat
        if other != obj and theirs.active:
            for name in ("strength", "top", "front", "back", "sides", "reach"):
                theirs[name] = getattr(settings, name)
            theirs.info = _report(other, apply_to(context, other))


def _slider(name: str, description: str, **kw):
    return FloatProperty(name=name, description=description, update=_changed, **{
        "default": 1.0, "min": 0.0, "max": 3.0, "soft_max": 2.0, **kw})


class RDRHatFlattenSettings(PropertyGroup):
    active: BoolProperty()
    source: EnumProperty(items=[("MAP", "Game Haircuts", "Weighted the way the game's own haircuts are"),
                                ("OWN", "Own Weights", "The haircut's own flattening, adjusted")])
    info: StringProperty()
    strength: _slider("Strength", "How much of the whole haircut gives way under a hat")
    top: _slider("Top", "How much the top gives way")
    front: _slider("Front", "How much the front gives way")
    back: _slider("Back", "How much the back gives way")
    sides: _slider("Sides", "How much the sides give way")
    reach: _slider("Reach Lower (cm)", "Let the flattening start lower down the head", default=0.0,
                   min=-6.0, max=6.0, soft_max=6.0)


def _preview_changed(settings, context):
    preview(settings.id_data)     # the scene


class RDRHatPreviewSettings(PropertyGroup):
    show: BoolProperty(name="Show Under a Hat", update=_preview_changed,
                       description="Squash the hair bones as the game's hat program does (preview only)")
    height: FloatProperty(name="Hat Lower (cm)", default=0.0, min=-4.0, max=4.0, update=_preview_changed,
                          description="Pull the hat further down (or push it up) from where most hats sit")
    tip: FloatProperty(name="Hat Tip", default=0.0, min=-0.5, max=0.5, update=_preview_changed,
                       description="Tip the hat forwards or back")
    press: FloatProperty(name="Hat Press", default=0.0, min=-0.6, max=0.25, update=_preview_changed,
                         description="The hat's own extra press (hairscalemodifier). Most hats have 0")


class SOLLUMZ_OT_rdr_hat_flatten_add(Operator):
    bl_idname = "sollumz.rdr_hat_flatten_add"
    bl_label = "Add Hat Flattening"
    bl_description = ("Weight the selected haircut to the game's hair bones so hats flatten it, the way "
                      "the game's own haircuts are")
    bl_options = {"REGISTER", "UNDO"}

    own: BoolProperty(options={"SKIP_SAVE"})

    @classmethod
    def poll(cls, context):
        cls.poll_message_set("Select a haircut mesh that is on a skeleton")
        return hh.available() and bool(haircuts(context))

    def execute(self, context):
        if context.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")
        done = []
        for obj in haircuts(context):
            settings = obj.sz_rdr_hat
            settings.source = "OWN" if self.own else "MAP"
            settings.active = True
            try:
                settings.info = _report(obj, apply_to(context, obj))
            except ValueError as e:
                settings.active = False
                self.report({"ERROR"}, str(e))
                return {"CANCELLED"}
            done.append(f"{obj.name}: {settings.info}")
        preview(context.scene)
        self.report({"INFO"}, "Hat flattening: " + ". ".join(done))
        return {"FINISHED"}


class SOLLUMZ_OT_rdr_hat_flatten_remove(Operator):
    bl_idname = "sollumz.rdr_hat_flatten_remove"
    bl_label = "Remove Flattening"
    bl_description = "Take the hair bones' weights off again, so hats no longer flatten this haircut"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return bool(haircuts(context))

    def execute(self, context):
        for obj in haircuts(context):
            settings = obj.sz_rdr_hat
            settings.source = "MAP"
            settings.active = False
            apply_to(context, obj)
            for _, mesh in _each_lod(obj):
                for attr in [a.name for a in mesh.attributes if a.name.startswith(BASE_ATTR)]:
                    mesh.attributes.remove(mesh.attributes[attr])
            settings.info = ""
        return {"FINISHED"}


class SOLLUMZ_PT_rdr_hat_flatten(Panel):
    bl_idname = "SOLLUMZ_PT_rdr_hat_flatten"
    bl_label = "RDR2 Hat Flattening"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Sollumz Tools"
    bl_parent_id = FORK_PANEL_ID
    bl_order = 3
    bl_options = {"DEFAULT_CLOSED"}

    def draw_header(self, context):
        self.layout.label(text="", icon="OUTLINER_OB_CURVES")

    def draw(self, context):
        layout = self.layout
        cuts = haircuts(context)
        if not cuts:
            layout.label(text="Select a haircut", icon="INFO")
        else:
            obj = cuts[0]
            arm = armature_of(obj)
            settings = obj.sz_rdr_hat
            layout.label(text=obj.name, icon="MESH_DATA")
            if settings.active:
                col = layout.column(align=True)
                col.prop(settings, "strength", slider=True)
                for name in ("top", "front", "back", "sides"):
                    col.prop(settings, name, slider=True)
                if settings.source == "MAP":
                    col.prop(settings, "reach")
                if settings.info:
                    layout.label(text=settings.info)
                layout.operator(SOLLUMZ_OT_rdr_hat_flatten_remove.bl_idname, icon="X")
            elif has_hair_weights(obj, arm):
                layout.label(text="Hats already flatten this one", icon="CHECKMARK")
                layout.operator(SOLLUMZ_OT_rdr_hat_flatten_add.bl_idname, text="Adjust Its Flattening",
                                icon="PREFERENCES").own = True
                layout.operator(SOLLUMZ_OT_rdr_hat_flatten_add.bl_idname, text="Replace With Game Weights",
                                icon="FILE_REFRESH").own = False
            else:
                layout.operator(SOLLUMZ_OT_rdr_hat_flatten_add.bl_idname, icon="ADD")
        shown = context.scene.sz_rdr_hat_preview
        box = layout.box()
        box.prop(shown, "show", toggle=True, icon="HIDE_OFF" if shown.show else "HIDE_ON")
        if shown.show:
            col = box.column(align=True)
            col.prop(shown, "height")
            col.prop(shown, "tip")
            col.prop(shown, "press")


def register():
    bpy.types.Object.sz_rdr_hat = PointerProperty(type=RDRHatFlattenSettings)
    bpy.types.Scene.sz_rdr_hat_preview = PointerProperty(type=RDRHatPreviewSettings)


def unregister():
    del bpy.types.Object.sz_rdr_hat
    del bpy.types.Scene.sz_rdr_hat_preview

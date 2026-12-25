"""Sollumz Tools > Sir Joseph's Fork Options > RDR2 Expressions: the YMT face and body sliders on an RDR2
armature, applied live to its pose (see rdr_expressions for how the game's programs are run).

The sliders are stored on the armature object (sz_rdr_expr). With Live Preview on, every change
runs the programs and poses the bones they move, as offsets from the rest pose; bones that stop
moving go back to rest. Exports use the rest pose, so nothing here changes an exported file.
The values go to and from a YMT outfit's <expressions> block (ids and values as the game stores
them).
"""

import json
import os
import re
import time

import bpy
from bpy.props import BoolProperty, CollectionProperty, EnumProperty, FloatProperty, IntProperty, PointerProperty, StringProperty
from bpy.types import Operator, Panel, PropertyGroup, UIList
from mathutils import Euler, Matrix, Vector
from typing import Optional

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


def apply(arm) -> int:
    """Pose the armature from its sliders. Returns how many bones are moved."""
    settings = arm.sz_rdr_expr
    offs = rx.offsets(settings.expression_set, values_of(settings)) if settings.live else {}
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
        apply(arm)
        record(arm)
        if arm.sz_rdr_expr.highlight:
            highlight(arm)


def _on_live(self, context):
    arm = _owner(self)
    if arm is not None:
        apply(arm)


def _on_set(self, context):
    arm = _owner(self)
    if arm is not None:
        fill(arm)
        apply(arm)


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


# ---- history (Undo / Redo) --------------------------------------------------------------
# Blender's own Ctrl+Z also undoes slider edits; this history covers only the sliders, so stepping
# back does not undo anything else done in between. One drag is one step.

_HISTORY: dict = {}       # armature name -> {"undo": [...], "redo": [...], "cur": snapshot, "t": time}
_MERGE_SECONDS = 0.7
_HISTORY_SIZE = 100


def snapshot(settings) -> tuple:
    return (tuple(sorted((v.slider_id, round(v.value, 6)) for v in settings.values if abs(v.value) > 1e-6)),
            settings.extra or "{}", settings.ymt_outfit if settings.ymt_path else "")


def history(arm) -> dict:
    h = _HISTORY.get(arm.name_full)
    if h is None:
        h = _HISTORY[arm.name_full] = {"undo": [], "redo": [], "cur": snapshot(arm.sz_rdr_expr), "t": 0.0}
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
    apply(arm)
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


# ---- YMT outfits ------------------------------------------------------------------------

_YMT_CACHE: dict = {}     # path -> (modified time, [(label, {id: value})])
_ENUM_ITEMS: list = []    # Blender needs the dynamic enum's strings kept alive


def _parse_outfits(text: str) -> list[tuple[str, dict]]:
    """[(label, {id: value})] for each outfit with slider values in its <expressions>. The label is
    the comment on the outfit's <Item> line when there is one (<!-- 1. Vampire -->), else its <name>."""
    out = []
    for m in re.finditer(r"<expressions>(.*?)</expressions>", text, re.S):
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


def load_outfit(arm, index: int) -> str:
    """Put an outfit's values on the sliders (others to 0; ones this set does not use are kept as extras)."""
    settings = arm.sz_rdr_expr
    outfits = ymt_outfits(settings.ymt_path)
    if not (0 <= index < len(outfits)):
        return "That outfit is not in the YMT any more"
    label, values = outfits[index]
    known = {v.slider_id for v in settings.values}
    unknown = [k for k in values if k not in known]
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
    ymt_path: StringProperty(name="YMT", subtype="FILE_PATH", options={"HIDDEN"},
                             description="The YMT the slider values were loaded from")
    ymt_outfit: EnumProperty(name="Variation", items=_outfit_items, update=_on_outfit,
                             description="Which outfit of the YMT to take the slider values from. "
                                         "Choosing one replaces the current values")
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
    _HISTORY.pop(arm.name_full, None)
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
        remove_setup(arm)
        _redraw()
        self.report({"INFO"}, f"Expressions removed from '{arm.name}'")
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


def ymt_block(settings, indent: str = "") -> str:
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
        lines.append(f"{indent}  <!-- {title} -->")
        for k in ids:
            lines += [f"{indent}  <!-- {rx.slider_name(k)} -->", f"{indent}  <Item>",
                      f'{indent}    <id value="{k}" />', f'{indent}    <value value="{values[k]:.6f}" />',
                      f"{indent}  </Item>"]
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
            return
        sync_history(arm)
        h = history(arm)

        # top bar: armature, set, live
        row = layout.row(align=True)
        row.label(text=arm.name, icon="ARMATURE_DATA")
        row.prop(settings, "live", text="", toggle=True, icon="HIDE_OFF" if settings.live else "HIDE_ON")
        layout.prop(settings, "expression_set", text="")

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

        layout.separator()
        layout.operator(SOLLUMZ_OT_rdr_expressions_remove.bl_idname, icon="TRASH")


def register():
    bpy.types.Object.sz_rdr_expr = PointerProperty(type=RDRExpressionSettings)


def unregister():
    del bpy.types.Object.sz_rdr_expr

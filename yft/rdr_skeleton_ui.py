"""RDR2 Skeleton panel: load a meta_base skeleton, move its weapon positions, edit its bones and
save it back as a .yft.xml.

Two kinds of armature:
- a skeleton loaded here (or a .yft.xml imported the usual way) carries the file it came from:
  every edit is written back into that file, see rdr_skeleton.py;
- any other ped armature (an outfit, say) only gives its weapon positions, which are written into
  the meta_base skeleton chosen when saving.
"""
import copy
import os
import re
from functools import lru_cache
from typing import Optional
from xml.etree import ElementTree as ET

import bpy
from bpy.props import BoolProperty, EnumProperty, FloatVectorProperty, StringProperty
from bpy.types import Operator, Panel
from bpy_extras.io_utils import ExportHelper, ImportHelper
from mathutils import Matrix, Quaternion, Vector

from .. import logger
from ..cwxml.fragment_RDR import RDRFragment
from ..sollumz_preferences import get_export_settings
from ..sollumz_properties import SollumzGame, set_import_export_current_game
from ..ydd import rdr_skeleton_library as library
from ..ydr import rdr_weapon_bones as weapons
from . import rdr_frag_patch as patch
from . import rdr_skeleton as sk
from .yftexport_rdr import SOURCE_PATH_PROP, TEMPLATE_PROP, find_template

GAME_MOST_BONES = 793                       # meta_base_cs_mp_cripps, the game's largest skeleton
BASE_PROP = "sz_skel_base"                  # built-in skeleton the armature goes with
FLAGS_PROP = "sz_skel_flags"                # on a bone copied from another skeleton
UNK_PROP = "sz_skel_transform_unk"

# (bone, what it is, the bone on the other side)
GUN_SLOTS = (
    ("PH_R_Hip", "Right Holster", "PH_L_Hip"),
    ("PH_L_Hip", "Left Holster", "PH_R_Hip"),
    ("PH_Rifle", "Rifle on Back", ""),
    ("PH_Bow", "Bow on Back", ""),
    ("PH_Belt_Melee", "Belt Knife", ""),
    ("PH_Belt_Thrower", "Throwing Knife", ""),
    ("PH_R_Boot", "Boot Knife", ""),
    ("PH_R_MPKnife", "Online Knife", ""),
    ("PH_Lantern", "Lantern", ""),
    ("PH_Satchel", "Satchel", ""),
    ("PH_R_Hand", "Right Hand", "PH_L_Hand"),
    ("PH_L_Hand", "Left Hand", "PH_R_Hand"),
)
_SLOT = {bone: (label, other) for bone, label, other in GUN_SLOTS}

_COMMON = ("meta_base_male", "meta_base_female", "meta_base_player", "meta_base_mp_male", "meta_base_mp_female",
           "meta_base_dutch", "meta_base_john", "meta_base_hoseamatthews", "meta_base_javier",
           "meta_base_charlessmith", "meta_base_billwilliamson", "meta_base_micahbell")
_SKELETON_ITEMS: list = []      # Blender needs the dynamic enums' strings kept alive
_DONOR_ITEMS: list = []


def skeleton_items(self, context):
    global _SKELETON_ITEMS
    if not _SKELETON_ITEMS and library.builtin_available():
        names = library.skeleton_names()
        ordered = [n for n in _COMMON if n in names] + sorted(names - set(_COMMON))
        _SKELETON_ITEMS = [(n, n.removeprefix("meta_base_"), n) for n in ordered]
    return _SKELETON_ITEMS or [("", "(no skeletons)", "")]


# ---- which armature, which file ---------------------------------------------------------

def is_full(arm) -> bool:
    """Loaded from a skeleton file: every edit can be written back."""
    return bool(arm.get(TEMPLATE_PROP) or arm.get(SOURCE_PATH_PROP))


def guess_base(arm) -> str:
    names = library.skeleton_names()
    if arm.get(BASE_PROP) in names:
        return arm[BASE_PROP]
    stem = re.sub(r"(_outfit\d+)?(\.\d{3})?$", "", arm.name.lower()).removesuffix(".skel")
    if stem in names:
        return stem
    model = library._model_from_name(stem) or stem
    found = library._skeleton_for_model(model, names)
    if found:
        return found
    return "meta_base_female" if re.search(r"female|_f[rm]\d|^cs_(abigail|sadie|susan|karen|mary|tilly)", stem) \
        else "meta_base_male"


def template_root(arm, base: str = "") -> ET.Element:
    """The skeleton file this armature's edits go into, parsed. Raises ValueError."""
    if is_full(arm):
        root = find_template(arm, None)
        if root is None:
            raise ValueError("The skeleton file this was loaded from can no longer be found; load it again")
        return root
    data = library.load_skeleton_xml(base or guess_base(arm))
    root = patch.parse_template(data) if data else None
    if root is None:
        raise ValueError("That built-in skeleton is not available")
    return root


def busy(arm) -> str:
    """Why the pose cannot be taken as an edit right now, empty when it can."""
    anim = arm.animation_data
    if anim is not None and (anim.action is not None or (anim.use_nla and len(anim.nla_tracks))):
        return "An animation is on this armature: stop it first"
    sliders = getattr(arm, "sz_rdr_expr", None)
    if is_full(arm) and sliders is not None and sliders.live and any(v.value for v in sliders.values):
        return "Expression sliders are posing this skeleton: reset them first"
    return ""


# ---- from Blender to the file -----------------------------------------------------------

def _rest_local(bone) -> Matrix:
    return bone.parent.matrix_local.inverted() @ bone.matrix_local if bone.parent else bone.matrix_local.copy()


def _basis(pose_bone) -> Matrix:
    location, rotation, _ = pose_bone.matrix_basis.decompose()
    return Matrix.LocRotScale(location, rotation, None)


def _posed(pose_bone) -> bool:
    location, rotation, _ = pose_bone.matrix_basis.decompose()
    return location.length > 1e-5 or rotation.angle > 1e-4


def _values(matrix: Matrix, like: tuple) -> tuple:
    """(position, rotation wxyz) of a matrix, with the quaternion's sign as in like."""
    location, rotation, _ = matrix.decompose()
    rotation.normalize()
    if rotation.dot(Quaternion(like)) < 0:
        rotation.negate()
    return tuple(location), (rotation.w, rotation.x, rotation.y, rotation.z)


def _differs(values: tuple, bone: sk.Bone) -> bool:
    position, rotation = values
    old = Quaternion(bone.rotation).normalized()
    return (Vector(position) - Vector(bone.position)).length > 1e-4 or 1.0 - abs(Quaternion(rotation).dot(old)) > 1e-6


def match(arm, template: list) -> tuple[dict, list, list]:
    """({file index: Bone} for the armature's bones that are in the file, [the bones that are not],
    [(name in the file, name now) of renamed bones])."""
    names = sk.base_names([b.name for b in template])
    by_name = {name: i for i, name in enumerate(names)}
    matched, renamed = {}, []
    rest = list(arm.data.bones)

    def take(find):
        for bone in list(rest):
            index = find(bone)
            if index is not None and 0 <= index < len(template) and index not in matched:
                matched[index] = bone
                rest.remove(bone)

    def stored(bone, same):
        index = bone.get("sz_skel_index")
        if index is None or not 0 <= index < len(template) or not same(bone.name, template[index].name):
            return None
        return index

    # the bone still carrying its own name wins over a copy of it (a copy keeps the stored index)
    take(lambda bone: stored(bone, lambda now, was: now == names[bone["sz_skel_index"]]))
    take(lambda bone: stored(bone, lambda now, was: sk.strip_suffix(now) == sk.strip_suffix(was)))
    take(lambda bone: by_name.get(bone.name))
    for bone in list(rest):                     # renamed: its own place in the file is still free
        index = stored(bone, lambda now, was: True)
        if index is not None and index not in matched:
            matched[index] = bone
            rest.remove(bone)
            renamed.append((names[index], bone.name))
    return matched, rest, renamed


def repair_placeholder(root: ET.Element) -> bool:
    """Add-on versions up to 1.18 rebuilt a skeleton file's placeholder square when the fragment was exported,
    which broke it. Put the game's own back (it is the same in every meta_base). True if it had to."""
    drawable = root.find("Drawable")
    maps = [(m.findtext("BoneMapping") or "").split() for m in drawable.findall("LodHigh/Models/Item")]
    if maps == [["0"]] and all(drawable.find(tag) is None for tag in ("LodMed", "LodLow", "LodVeryLow")):
        return False
    data = library.load_skeleton_xml("meta_base_male")
    good = patch.parse_template(data).find("Drawable")
    for tag in ("ShaderGroup", "FlagsHigh", "FlagsMed", "FlagsLow", "FlagsVlow", "LodHigh", "LodMed", "LodLow",
                "LodVeryLow"):
        new = good.find(tag)
        if new is not None:
            patch.replace_child(drawable, copy.deepcopy(new))
        elif drawable.find(tag) is not None:
            drawable.remove(drawable.find(tag))
    return True


def write_skeleton(root: ET.Element, arm, pose: bool = True) -> dict:
    """Write the armature's edits into the parsed skeleton file. pose: bones moved in pose mode
    count too. Returns rdr_skeleton.apply_edits' report; raises ValueError."""
    template = sk.bones(root)
    moved, added, removed, reparented = {}, [], set(), {}
    repaired = patch.is_skeleton_only(root) and repair_placeholder(root)

    if not is_full(arm):
        by_name = {name: i for i, name in enumerate(sk.base_names([b.name for b in template]))}
        for name in _SLOT:
            pose_bone, index = arm.pose.bones.get(name), by_name.get(name)
            if pose_bone is None or index is None or not _posed(pose_bone):
                continue
            bone = template[index]
            local = Matrix.LocRotScale(Vector(bone.position), Quaternion(bone.rotation).normalized(), None)
            moved[index] = _values(local @ _basis(pose_bone), bone.rotation)
        report = sk.apply_edits(root, moved=moved)
        report.update(renamed=[], repaired=repaired, bones=len(template))
        return report

    matched, new, renamed = match(arm, template)
    index_of = {bone.name: i for i, bone in matched.items()}
    for index, bone in matched.items():
        entry = template[index]
        if entry.parent >= 0 and entry.parent not in matched:
            continue            # its parent was deleted in Blender (and is kept in the file): leave it
        parent = -1
        if bone.parent is not None:
            parent = index_of.get(bone.parent.name)
            if parent is None:
                raise ValueError(f"'{bone.name}' was put under the new bone '{bone.parent.name}': only new bones "
                                 f"can hang from new bones")
        if parent != entry.parent:
            if parent < 0:
                raise ValueError(f"'{bone.name}' has no parent any more")
            reparented[index] = parent
        local = _rest_local(bone)
        if pose:
            local = local @ _basis(arm.pose.bones[bone.name])
        values = _values(local, entry.rotation)
        if _differs(values, entry):
            moved[index] = values

    names = sk.base_names([b.name for b in template])
    for bone in new:
        if bone.parent is None:
            raise ValueError(f"The new bone '{bone.name}' needs a parent")
        if sk.strip_suffix(bone.name) != bone.name:
            raise ValueError(f"Rename the new bone '{bone.name}': the game finds bones by their name")
        local = _rest_local(bone)
        if pose:
            local = local @ _basis(arm.pose.bones[bone.name])
        position, rotation = _values(local, (1.0, 0.0, 0.0, 0.0))
        flags = bone.get(FLAGS_PROP) or ", ".join(f.name for f in bone.bone_properties.flags) or sk.DEFAULT_FLAGS
        parent = names[index_of[bone.parent.name]] if bone.parent.name in index_of else bone.parent.name
        added.append(sk.NewBone(bone.name, parent, position, rotation, flags,
                                tuple(bone.get(UNK_PROP, sk.DEFAULT_TRANSFORM_UNK))))
    removed = {i for i in range(len(template)) if i not in matched}
    report = sk.apply_edits(root, moved=moved, added=added, removed=removed, reparented=reparented)
    for bone in new:
        bone.bone_properties.tag = sk.tag_for(bone.name)
    report.update(renamed=renamed, repaired=repaired, bones=len(patch.skeleton_bone_items(root)))
    return report


def summary(report: dict) -> str:
    parts = [f"{len(report[key])} {word}" for key, word in
             (("moved", "moved"), ("added", "added"), ("reparented", "re-parented"), ("removed", "removed"))
             if report[key]]
    text = ", ".join(parts) or "no changes"
    if report["repaired"]:
        text += "; the placeholder mesh an earlier export broke is repaired"
    if report["added"] and report["bones"] > GAME_MOST_BONES:
        text += (f". {report['bones']} bones is more than any skeleton in the game has ({GAME_MOST_BONES}), "
                 f"the game may not load it")
    return text


def save_skeleton(arm, filepath: Optional[str], base: str = "", operator=None) -> bool:
    """Write the edited skeleton to filepath (None: only check that it can be written)."""
    def fail(message: str) -> bool:
        logger.error(message)
        if operator is not None:
            operator.report({"ERROR"}, message)
        return False

    set_import_export_current_game(SollumzGame.RDR)
    why = busy(arm)
    if why:
        return fail(why)
    if arm.mode == "EDIT":
        arm.update_from_editmode()
    try:
        root = template_root(arm, base)
        before = sk.check(root)
        report = write_skeleton(root, arm)
    except ValueError as error:
        return fail(str(error))
    problems = sk.new_problems(before, root)
    if problems:
        return fail(f"The skeleton would be broken, nothing written: {problems[0]}")
    for name, reason in report["kept"]:
        logger.warning(f"Bone '{name}' is kept in the file: {reason}.")
    for was, now in report["renamed"]:
        logger.warning(f"Bone '{was}' keeps its name in the file: renaming to '{now}' is not saved.")
    if filepath:
        if os.path.isfile(filepath) and not os.path.exists(filepath + ".bak"):
            with open(filepath, "rb") as source, open(filepath + ".bak", "wb") as copy:
                copy.write(source.read())
        with open(filepath, "wb") as f:
            f.write(sk.to_bytes(root))
        message = f"Saved {os.path.basename(filepath)}: {summary(report)}"
        if report["kept"]:
            message += f"; {len(report['kept'])} deleted bone(s) kept, see the console"
        if report["renamed"]:
            message += f"; {len(report['renamed'])} rename(s) not saved, see the console"
        logger.info(message)
        if operator is not None:
            operator.report({"INFO"}, message)
    return True


def yft_xml_path(path: str) -> str:
    """The path with exactly one .yft.xml on the end."""
    folder, name = os.path.split(path)
    stem = re.sub(r"([.](yft|xml))+$", "", name, flags=re.IGNORECASE)
    return os.path.join(folder, stem + ".yft.xml") if stem else path


# ---- loading ----------------------------------------------------------------------------

def load_skeleton(context, data: bytes, name: str, source: str = "", base: str = ""):
    """An armature from a .yft.xml's skeleton, and nothing else. Raises ValueError."""
    from .yftimport import create_frag_armature

    root = patch.parse_template(data)
    if root is None:
        raise ValueError("This is not an RDR2 .yft.xml")
    if not patch.skeleton_bone_items(root):
        raise ValueError("This .yft has no skeleton")
    set_import_export_current_game(SollumzGame.RDR)
    if context.object is not None and context.object.mode != "OBJECT":
        bpy.ops.object.mode_set(mode="OBJECT")
    fragment = RDRFragment.from_xml(ET.fromstring(data))
    arm = create_frag_armature(fragment, name)
    arm[TEMPLATE_PROP] = patch.encode_template(data) or ""
    if source:
        arm[SOURCE_PATH_PROP] = os.path.abspath(source)
    if base:
        arm[BASE_PROP] = base
    for other in context.selected_objects:
        other.select_set(False)
    arm.select_set(True)
    context.view_layer.objects.active = arm
    weapons.show(arm)
    return arm


class SOLLUMZ_OT_rdr_skeleton_load(Operator):
    bl_idname = "sollumz.rdr_skeleton_load"
    bl_label = "Load Game Skeleton"
    bl_description = "Add one of the game's meta_base skeletons (they ship with the add-on: no files needed)"
    bl_options = {"REGISTER", "UNDO"}
    bl_property = "skeleton"

    skeleton: EnumProperty(name="Skeleton", items=skeleton_items)

    def invoke(self, context, event):
        context.window_manager.invoke_search_popup(self)
        return {"FINISHED"}

    def execute(self, context):
        data = library.load_skeleton_xml(self.skeleton)
        if not data:
            self.report({"ERROR"}, "That skeleton is not available")
            return {"CANCELLED"}
        try:
            arm = load_skeleton(context, data, self.skeleton, base=self.skeleton)
        except ValueError as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        self.report({"INFO"}, f"Loaded {self.skeleton} ({len(arm.data.bones)} bones)")
        return {"FINISHED"}


class SOLLUMZ_OT_rdr_skeleton_open(Operator, ImportHelper):
    bl_idname = "sollumz.rdr_skeleton_open"
    bl_label = "Open Skeleton File"
    bl_description = ("Import only the skeleton of an RDR2 .yft.xml: no drawable is needed, and no meshes or "
                      "collision shapes come with it")
    bl_options = {"REGISTER", "UNDO"}

    filter_glob: StringProperty(default="*.yft.xml;*.xml", options={"HIDDEN"})

    def execute(self, context):
        try:
            with open(self.filepath, "rb") as f:
                data = f.read()
            name = os.path.basename(self.filepath).split(".")[0]
            base = name if name in library.skeleton_names() else ""
            arm = load_skeleton(context, data, name, source=self.filepath, base=base)
        except (OSError, ValueError, ET.ParseError) as error:
            self.report({"ERROR"}, f"Could not open the skeleton: {error}")
            return {"CANCELLED"}
        self.report({"INFO"}, f"Loaded {name} ({len(arm.data.bones)} bones)")
        return {"FINISHED"}


class SOLLUMZ_OT_rdr_skeleton_save(Operator, ExportHelper):
    bl_idname = "sollumz.rdr_skeleton_save"
    bl_label = "Save Skeleton"
    bl_description = ("Save the skeleton as a .yft.xml with your edits. Everything you did not edit stays as it "
                      "was; a file that gets overwritten is kept beside it as .bak")

    filename_ext = ".yft.xml"
    # Blender's own check only knows one-part extensions and added another .yft every time
    check_extension = None
    filter_glob: StringProperty(default="*.yft.xml;*.xml", options={"HIDDEN"})
    base: EnumProperty(name="Skeleton", items=skeleton_items,
                       description="The meta_base skeleton your weapon positions are written into")

    @classmethod
    def poll(cls, context):
        return weapons.target_armature(context) is not None

    def invoke(self, context, event):
        arm = weapons.target_armature(context)
        if not is_full(arm):
            self.base = guess_base(arm)
        source = arm.get(SOURCE_PATH_PROP, "")
        self.filepath = yft_xml_path(source or (guess_base(arm) + self.filename_ext))
        context.window_manager.fileselect_add(self)
        return {"RUNNING_MODAL"}

    def check(self, context):
        fixed = yft_xml_path(self.filepath)
        if fixed == self.filepath:
            return False
        self.filepath = fixed
        return True

    def draw(self, context):
        arm = weapons.target_armature(context)
        if arm is not None and not is_full(arm):
            self.layout.label(text="Weapon positions go into:")
            self.layout.prop(self, "base", text="")

    def execute(self, context):
        arm = weapons.target_armature(context)
        base = self.base if self.properties.is_property_set("base") else ""
        filepath = yft_xml_path(bpy.path.abspath(self.filepath))
        if not save_skeleton(arm, filepath, base, self):
            return {"CANCELLED"}
        if get_export_settings().rdr_build_files:
            from ..ydr import rdr_build_files
            if rdr_build_files.build([filepath]):
                self.report({"INFO"}, f"Saved and built {os.path.basename(filepath)[:-4]}")
            else:
                self.report({"WARNING"}, "Saved the .yft.xml, but the game file was not built (see the Info log)")
        return {"FINISHED"}


class SOLLUMZ_OT_rdr_skeleton_check(Operator):
    bl_idname = "sollumz.rdr_skeleton_check"
    bl_label = "Check Skeleton"
    bl_description = "List what saving would change, and anything that stops it, without writing a file"

    @classmethod
    def poll(cls, context):
        return weapons.target_armature(context) is not None

    def execute(self, context):
        arm = weapons.target_armature(context)
        why = busy(arm)
        if why:
            self.report({"ERROR"}, why)
            return {"CANCELLED"}
        if arm.mode == "EDIT":
            arm.update_from_editmode()
        try:
            root = template_root(arm)
            before = sk.check(root)
            report = write_skeleton(root, arm)
        except ValueError as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        problems = sk.new_problems(before, root)
        for key in ("moved", "added", "reparented", "removed"):
            if report[key]:
                logger.info(f"{key}: {', '.join(report[key][:30])}" + (" ..." if len(report[key]) > 30 else ""))
        for name, reason in report["kept"]:
            logger.warning(f"'{name}' stays in the file: {reason}")
        for was, now in report["renamed"]:
            logger.warning(f"Renaming '{was}' to '{now}' will not be saved")
        if problems:
            self.report({"ERROR"}, problems[0])
            return {"CANCELLED"}
        names = (report["moved"] + report["added"] + report["removed"])[:5]
        old = f". The file already had {len(before)} unusual values before your edits" if before else ""
        self.report({"INFO"}, f"Skeleton is fine: {summary(report)}" + (f" ({', '.join(names)})" if names else "") + old)
        return {"FINISHED"}


# ---- adding bones -----------------------------------------------------------------------

def _to_edit(context, arm):
    for other in context.selected_objects:
        other.select_set(False)
    arm.select_set(True)
    context.view_layer.objects.active = arm
    bpy.ops.object.mode_set(mode="EDIT")


def _set_hidden(arm, name: str, hide: bool):
    arm.data.bones[name].hide = hide
    pose_bone = arm.pose.bones.get(name)
    if hasattr(pose_bone, "hide"):          # Blender 5 hides pose bones on their own
        pose_bone.hide = hide


def _select_bone(context, arm, name: str):
    """Pose mode with only this bone selected."""
    if context.view_layer.objects.active != arm:
        context.view_layer.objects.active = arm
    arm.select_set(True)
    if arm.mode != "POSE":
        bpy.ops.object.mode_set(mode="POSE")
    bone = arm.data.bones[name]
    _set_hidden(arm, name, False)
    for pose_bone in arm.pose.bones:
        selected = pose_bone.name == name
        if hasattr(pose_bone, "select"):        # Blender 5
            pose_bone.select = selected
        else:
            pose_bone.bone.select = pose_bone.bone.select_head = pose_bone.bone.select_tail = selected
    arm.data.bones.active = bone


class _Full:
    @classmethod
    def poll(cls, context):
        arm = weapons.target_armature(context)
        return arm is not None and is_full(arm)


class SOLLUMZ_OT_rdr_skeleton_add_bone(_Full, Operator):
    bl_idname = "sollumz.rdr_skeleton_add_bone"
    bl_label = "Add Bone"
    bl_description = "Add a bone under the selected bone. Its tag comes from its name, as the game expects"
    bl_options = {"REGISTER", "UNDO"}

    name: StringProperty(name="Name", default="PH_Custom_00")

    def invoke(self, context, event):
        if context.active_bone is None:
            self.report({"ERROR"}, "Select the bone the new one should hang from")
            return {"CANCELLED"}
        return context.window_manager.invoke_props_dialog(self)

    def execute(self, context):
        arm = weapons.target_armature(context)
        active = arm.data.bones.active
        if active is None:
            self.report({"ERROR"}, "Select the bone the new one should hang from")
            return {"CANCELLED"}
        name, parent_name = self.name.strip(), active.name
        tags = {sk.tag_for(sk.strip_suffix(b.name)): b.name for b in arm.data.bones}
        if not name or any(b.name.upper() == name.upper() for b in arm.data.bones):
            self.report({"ERROR"}, "Give the bone a name no other bone has")
            return {"CANCELLED"}
        if sk.tag_for(name) in tags:
            self.report({"ERROR"}, f"'{name}' would get the same tag as '{tags[sk.tag_for(name)]}'; use another name")
            return {"CANCELLED"}
        _to_edit(context, arm)
        parent = arm.data.edit_bones[parent_name]
        bone = arm.data.edit_bones.new(name)
        bone.head, bone.tail = (0, 0, 0), (0, 0.05, 0)
        matrix = parent.matrix.copy()
        matrix.translation += Vector((0, 0, 0.05))          # just above its parent, to be seen
        bone.matrix = matrix
        bone.parent = parent
        name = bone.name
        bpy.ops.object.mode_set(mode="OBJECT")
        arm.data.bones[name].bone_properties.tag = sk.tag_for(name)
        _select_bone(context, arm, name)
        self.report({"INFO"}, f"Added '{name}' under '{parent_name}'. Move it, then Save Skeleton")
        return {"FINISHED"}


@lru_cache(maxsize=16)
def _donor_bones(name: str) -> list:
    """Kept once read: the Bone list asks for them on every redraw, and unpacking one takes half a second."""
    data = library.load_skeleton_xml(name)
    root = patch.parse_template(data) if data else None
    return sk.bones(root) if root is not None else []


def _missing(arm, donor: list) -> list:
    have = {sk.strip_suffix(b.name).upper() for b in arm.data.bones}
    seen, out = set(), []
    for bone in donor:
        key = bone.name.upper()
        if key not in have and key not in seen:
            seen.add(key)
            out.append(bone)
    return out


def _donor_items(self, context):
    global _DONOR_ITEMS
    arm = weapons.target_armature(context)
    missing = _missing(arm, _donor_bones(self.donor)) if arm is not None else []
    _DONOR_ITEMS = [("*", f"Everything it has that this one lacks ({len(missing)})", "")]
    _DONOR_ITEMS += [(b.name, b.name, f"Tag {b.tag}") for b in sorted(missing, key=lambda b: b.name.lower())]
    return _DONOR_ITEMS


def add_bones_from(context, arm, donor_name: str, wanted, children: bool) -> tuple[list, list]:
    """Copy bones arm lacks from a built-in skeleton, under the parents they have there. wanted: a
    bone name, a set of names, or "*". Returns (added names, [(name, why not)])."""
    donor = _donor_bones(donor_name)
    missing = {b.index for b in _missing(arm, donor)}
    if wanted == "*":
        chosen = set(missing)
    elif isinstance(wanted, set):
        chosen = {b.index for b in donor if b.name in wanted and b.index in missing}
    else:
        start = next((b.index for b in donor if b.name == wanted and b.index in missing), None)
        if start is None:
            return [], [(wanted, "this skeleton has it already")]
        chosen = {start}
        if children:
            for bone in donor[start + 1:]:
                if bone.parent in chosen and bone.index in missing:
                    chosen.add(bone.index)
    have = {sk.strip_suffix(b.name).upper(): b.name for b in arm.data.bones}
    # parents it needs that are missing too
    for index in sorted(chosen):
        parent = donor[index].parent
        while parent >= 0 and donor[parent].name.upper() not in have and parent not in chosen:
            chosen.add(parent)
            parent = donor[parent].parent

    tags = {sk.tag_for(sk.strip_suffix(b.name)): b.name for b in arm.data.bones}
    added, skipped = [], []
    _to_edit(context, arm)
    edit_bones = arm.data.edit_bones
    for index in sorted(chosen):
        entry = donor[index]
        if entry.parent < 0:
            continue
        parent_name = have.get(donor[entry.parent].name.upper())
        if parent_name is None:
            skipped.append((entry.name, f"its parent {donor[entry.parent].name} was not added"))
            continue
        if entry.tag in tags:
            skipped.append((entry.name, f"same tag as {tags[entry.tag]}"))
            continue
        parent = edit_bones[parent_name]
        bone = edit_bones.new(entry.name)
        bone.head, bone.tail = (0, 0, 0), (0, 0.05, 0)
        local = Matrix.LocRotScale(Vector(entry.position), Quaternion(entry.rotation).normalized(), None)
        bone.matrix = parent.matrix @ local
        bone.parent = parent
        have[entry.name.upper()] = bone.name
        tags[entry.tag] = bone.name
        added.append((bone.name, entry))
    bpy.ops.object.mode_set(mode="OBJECT")
    for name, entry in added:
        bone = arm.data.bones[name]
        bone.bone_properties.tag = entry.tag
        for flag_name in (f.strip() for f in entry.flags.split(",")):
            if flag_name and flag_name not in ("LimitRotation", "Unk0"):
                bone.bone_properties.flags.add().name = flag_name
        bone[FLAGS_PROP] = entry.flags
        bone[UNK_PROP] = list(entry.transform_unk)
    return [name for name, _ in added], skipped


class SOLLUMZ_OT_rdr_skeleton_add_from(_Full, Operator):
    bl_idname = "sollumz.rdr_skeleton_add_from"
    bl_label = "Add Bones From Another Skeleton"
    bl_description = ("Copy bones this skeleton lacks from one of the game's other skeletons, with their places, "
                      "tags and flags, under the same parents")
    bl_options = {"REGISTER", "UNDO"}

    donor: EnumProperty(name="From", items=skeleton_items)
    bone: EnumProperty(name="Bone", items=_donor_items)
    children: BoolProperty(name="With Its Child Bones", default=True)

    def invoke(self, context, event):
        return context.window_manager.invoke_props_dialog(self, width=420)

    def draw(self, context):
        col = self.layout.column()
        col.prop(self, "donor")
        col.prop(self, "bone")
        if self.bone != "*":
            col.prop(self, "children")

    def execute(self, context):
        arm = weapons.target_armature(context)
        added, skipped = add_bones_from(context, arm, self.donor, self.bone, self.children)
        for name, why in skipped:
            logger.warning(f"'{name}' not added: {why}")
        if not added:
            self.report({"WARNING"}, f"Nothing added" + (f": {skipped[0][0]}, {skipped[0][1]}" if skipped else ""))
            return {"CANCELLED"}
        self.report({"INFO"}, f"Added {len(added)} bone(s) from {self.donor}"
                              + (f"; {len(skipped)} skipped, see the console" if skipped else ""))
        return {"FINISHED"}


# ---- gun positions ----------------------------------------------------------------------

def _offset_get(pose_bone):
    return pose_bone.bone.matrix_local.to_3x3() @ pose_bone.location


def _offset_set(pose_bone, value):
    pose_bone.location = pose_bone.bone.matrix_local.to_3x3().inverted() @ Vector(value)


def _slot_bone(context):
    arm = weapons.target_armature(context)
    return arm, (arm.pose.bones.get(context.scene.sz_rdr_gun_slot) if arm is not None else None)


class SOLLUMZ_OT_rdr_gun_slot(Operator):
    bl_idname = "sollumz.rdr_gun_slot"
    bl_label = "Edit Weapon Position"
    bl_description = "Select this weapon position: move it with the fields below or the move and rotate tools"
    bl_options = {"REGISTER", "UNDO"}

    bone: StringProperty()

    @classmethod
    def poll(cls, context):
        return weapons.target_armature(context) is not None

    def execute(self, context):
        arm = weapons.target_armature(context)
        pose_bone = arm.pose.bones.get(self.bone)
        if pose_bone is None:
            self.report({"WARNING"}, f"This skeleton has no {self.bone}")
            return {"CANCELLED"}
        if not weapons.shown(arm):
            weapons.show(arm)
        if pose_bone.rotation_mode != "XYZ":
            basis = pose_bone.matrix_basis.copy()
            pose_bone.rotation_mode = "XYZ"
            pose_bone.matrix_basis = basis
        context.scene.sz_rdr_gun_slot = self.bone
        _select_bone(context, arm, self.bone)
        return {"FINISHED"}


class SOLLUMZ_OT_rdr_gun_tool(Operator):
    bl_idname = "sollumz.rdr_gun_tool"
    bl_label = "Drag In Viewport"
    bl_description = "Switch to the move or rotate tool to drag the selected weapon in the 3D view"

    tool: EnumProperty(items=[("move", "Move", ""), ("rotate", "Rotate", "")])

    def execute(self, context):
        arm, pose_bone = _slot_bone(context)
        if pose_bone is None:
            return {"CANCELLED"}
        _select_bone(context, arm, pose_bone.name)
        bpy.ops.wm.tool_set_by_id(name=f"builtin.{self.tool}")
        return {"FINISHED"}


class SOLLUMZ_OT_rdr_gun_reset(Operator):
    bl_idname = "sollumz.rdr_gun_reset"
    bl_label = "Reset Weapon Position"
    bl_description = "Put the weapon back where the skeleton has it"
    bl_options = {"REGISTER", "UNDO"}

    every: BoolProperty()

    def execute(self, context):
        arm, pose_bone = _slot_bone(context)
        if arm is None:
            return {"CANCELLED"}
        for bone in [arm.pose.bones.get(name) for name in _SLOT] if self.every else [pose_bone]:
            if bone is not None:
                bone.matrix_basis = Matrix.Identity(4)
        return {"FINISHED"}


def mirror_slot(arm, source_name: str) -> str:
    """Put the other side's weapon where this one is, mirrored. Returns the bone set."""
    other = _SLOT.get(source_name, ("", ""))[1]
    source, target = arm.pose.bones.get(source_name), arm.pose.bones.get(other)
    if source is None or target is None:
        return ""
    # armature space, mirrored side to side; the second flip keeps it a rotation (the weapon's own side axis)
    posed = source.bone.matrix_local @ _basis(source)
    mirrored = Matrix.Scale(-1, 4, (1, 0, 0)) @ posed @ Matrix.Scale(-1, 4, (0, 1, 0))
    location, rotation, _ = (target.bone.matrix_local.inverted() @ mirrored).decompose()
    basis = Matrix.LocRotScale(location, rotation, None)
    target.rotation_mode = "XYZ"
    target.matrix_basis = basis
    return other


class SOLLUMZ_OT_rdr_gun_mirror(Operator):
    bl_idname = "sollumz.rdr_gun_mirror"
    bl_label = "Mirror To Other Side"
    bl_description = "Put the other holster (or hand) in the mirrored place"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        arm, pose_bone = _slot_bone(context)
        done = mirror_slot(arm, pose_bone.name) if pose_bone is not None else ""
        if not done:
            self.report({"WARNING"}, "This position has no other side")
            return {"CANCELLED"}
        self.report({"INFO"}, f"Mirrored to {_SLOT[done][0]}")
        return {"FINISHED"}


class SOLLUMZ_OT_rdr_gun_isolate(Operator):
    bl_idname = "sollumz.rdr_gun_isolate"
    bl_label = "Only Weapon Bones"
    bl_description = "Hide the other bones, or show all of them again"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return weapons.target_armature(context) is not None

    def execute(self, context):
        arm = weapons.target_armature(context)
        hide = not arm.get("sz_gun_isolated")
        if arm.mode == "EDIT":
            bpy.ops.object.mode_set(mode="POSE")
        for bone in arm.data.bones:
            _set_hidden(arm, bone.name, hide and bone.name not in _SLOT)
        arm["sz_gun_isolated"] = hide
        return {"FINISHED"}


# ---- panels -----------------------------------------------------------------------------

class _Sidebar:
    bl_category = "Sollumz Tools"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_options = {"DEFAULT_CLOSED"}


class SOLLUMZ_PT_rdr_skeleton(_Sidebar, Panel):
    bl_idname = "SOLLUMZ_PT_rdr_skeleton"
    bl_label = "RDR2 Skeleton & Gun Positions"
    bl_parent_id = "SOLLUMZ_PT_rdr_fork"
    bl_order = 3

    def draw_header(self, context):
        self.layout.label(text="", icon="ARMATURE_DATA")

    def draw(self, context):
        layout = self.layout
        row = layout.row(align=True)
        row.operator(SOLLUMZ_OT_rdr_skeleton_load.bl_idname, text="Load Game Skeleton", icon="ADD")
        row.operator(SOLLUMZ_OT_rdr_skeleton_open.bl_idname, text="Open File", icon="FILE_FOLDER")
        arm = weapons.target_armature(context)
        if arm is None:
            layout.label(text="Load a skeleton, or select a ped.", icon="INFO")
            return
        box = layout.box()
        box.label(text=f"{arm.name} · {len(arm.data.bones)} bones", icon="OUTLINER_OB_ARMATURE")
        box.label(text="All edits are saved." if is_full(arm) else "Saves its weapon positions only.")
        box.operator(SOLLUMZ_OT_rdr_skeleton_save.bl_idname, icon="EXPORT")


class SOLLUMZ_PT_rdr_skeleton_guns(_Sidebar, Panel):
    bl_idname = "SOLLUMZ_PT_rdr_skeleton_guns"
    bl_label = "Gun Positions"
    bl_parent_id = "SOLLUMZ_PT_rdr_skeleton"
    bl_order = 0
    bl_options = set()

    def draw(self, context):
        layout = self.layout
        arm = weapons.target_armature(context)
        if arm is None:
            layout.label(text="No skeleton selected.")
            return
        present = [(bone, label) for bone, label, _ in GUN_SLOTS if bone in arm.pose.bones]
        if not present:
            layout.label(text="This skeleton has no weapon bones.", icon="INFO")
            return
        row = layout.row(align=True)
        shown = weapons.shown(arm)
        row.operator(weapons.SOLLUMZ_OT_rdr_weapon_placements.bl_idname, icon="HIDE_ON" if shown else "HIDE_OFF",
                     text="Hide Weapons" if shown else "Show Weapons")
        row.operator(SOLLUMZ_OT_rdr_gun_isolate.bl_idname, icon="BONE_DATA",
                     text="All Bones" if arm.get("sz_gun_isolated") else "Only These")
        slot = context.scene.sz_rdr_gun_slot
        grid = layout.grid_flow(row_major=True, columns=2, even_columns=True, align=True)
        for bone, label in present:
            changed = _posed(arm.pose.bones[bone])
            grid.operator(SOLLUMZ_OT_rdr_gun_slot.bl_idname, text=label + (" *" if changed else ""),
                          depress=bone == slot).bone = bone
        pose_bone = arm.pose.bones.get(slot)
        if pose_bone is None or slot not in _SLOT:
            layout.label(text="Pick a position to move.", icon="INFO")
            return
        box = layout.box()
        box.label(text=f"{_SLOT[slot][0]}  ({slot})")
        col = box.column(align=True)
        col.label(text="Move (+X left, +Y back, +Z up):")
        col.prop(pose_bone, "sz_gun_offset", text="")
        col = box.column(align=True)
        col.label(text="Turn (roll, tilt, swing):")
        if pose_bone.rotation_mode == "XYZ":
            col.prop(pose_bone, "rotation_euler", text="")
        else:
            col.operator(SOLLUMZ_OT_rdr_gun_slot.bl_idname, text="Edit Rotation").bone = slot
        row = box.row(align=True)
        row.operator(SOLLUMZ_OT_rdr_gun_tool.bl_idname, text="Drag", icon="ORIENTATION_VIEW").tool = "move"
        row.operator(SOLLUMZ_OT_rdr_gun_tool.bl_idname, text="Spin", icon="FILE_REFRESH").tool = "rotate"
        row = box.row(align=True)
        if _SLOT[slot][1]:
            row.operator(SOLLUMZ_OT_rdr_gun_mirror.bl_idname, text="Mirror", icon="MOD_MIRROR")
        row.operator(SOLLUMZ_OT_rdr_gun_reset.bl_idname, text="Reset", icon="LOOP_BACK").every = False
        layout.operator(SOLLUMZ_OT_rdr_gun_reset.bl_idname, text="Reset All Positions").every = True
        layout.label(text="Then use Save Skeleton above.")


class SOLLUMZ_PT_rdr_skeleton_edit(_Sidebar, Panel):
    bl_idname = "SOLLUMZ_PT_rdr_skeleton_edit"
    bl_label = "Edit Bones"
    bl_parent_id = "SOLLUMZ_PT_rdr_skeleton"
    bl_order = 1

    def draw(self, context):
        layout = self.layout
        arm = weapons.target_armature(context)
        if arm is None or not is_full(arm):
            layout.label(text="Load a skeleton to edit its bones.", icon="INFO")
            return
        col = layout.column(align=True)
        col.label(text="Move or turn bones in Edit or Pose Mode.")
        col.label(text="Keep the bone count near the game's.")
        col.label(text="Renaming a bone is not saved.")
        active = arm.data.bones.active
        if active is not None:
            box = layout.box()
            box.label(text=active.name, icon="BONE_DATA")
            box.label(text=f"Tag {active.bone_properties.tag}")
        layout.operator(SOLLUMZ_OT_rdr_skeleton_add_bone.bl_idname, icon="ADD")
        layout.operator(SOLLUMZ_OT_rdr_skeleton_add_from.bl_idname, text="Add From Another Skeleton",
                        icon="APPEND_BLEND")
        layout.operator(SOLLUMZ_OT_rdr_skeleton_check.bl_idname, icon="CHECKMARK")


def register():
    bpy.types.PoseBone.sz_gun_offset = FloatVectorProperty(
        name="Weapon Offset", size=3, subtype="TRANSLATION", unit="LENGTH", precision=3, step=0.5,
        get=_offset_get, set=_offset_set,
        description="How far the weapon position is moved: X to the character's left, Y backwards, Z up")
    bpy.types.Scene.sz_rdr_gun_slot = StringProperty()


def unregister():
    del bpy.types.Scene.sz_rdr_gun_slot
    del bpy.types.PoseBone.sz_gun_offset

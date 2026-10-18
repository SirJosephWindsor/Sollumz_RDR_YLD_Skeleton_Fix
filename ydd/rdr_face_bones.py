"""RDR2: fix face bone vertex groups in scenes imported before the face rig was added.

Beards, moustaches and the like are weighted to the FACIAL_ bones of the head drawable and
carry none of their own. Imported without the head, older versions found no such bones and
named their vertex groups BONE.#<tag>. Import now adds the face rig (ydd/yddimport.py
_add_face_rig); this does the same for what is already in a .blend: the rig is added to the
armature the meshes use, and every BONE.#<tag> group is renamed after the bone with that tag.

The weights and the exported file stay as they were: a group exports the tag of the bone it
names, which is the tag BONE.#<tag> stood for, and the drawables' own skeletons are what the
exporter writes, never the armature.
"""

import bpy
from bpy.types import Operator

from .. import logger
from ..sollumz_properties import LODLevel, LODLevelEnumItems

UNNAMED_PREFIX = "BONE.#"


def unnamed_tag(group_name: str):
    tag = group_name[len(UNNAMED_PREFIX):] if group_name.startswith(UNNAMED_PREFIX) else ""
    return int(tag) if tag.isdecimal() else None


def has_unnamed_groups(obj) -> bool:
    return obj is not None and obj.type == "MESH" and any(unnamed_tag(g.name) is not None for g in obj.vertex_groups)


def _each_lod(obj):
    """Run the body once per LOD mesh with that LOD active (vertex group names are kept per
    mesh), then go back to the LOD that was active."""
    lods = getattr(obj, "sz_lods", None)
    selectable = {item[0] for item in LODLevelEnumItems}
    levels = [lvl for lvl in LODLevel if lvl in selectable and lods is not None and lods.get_lod(lvl).mesh is not None]
    if not levels:
        yield
        return
    current = lods.active_lod_level
    try:
        for lvl in levels:
            lods.active_lod_level = lvl
            yield
    finally:
        lods.active_lod_level = current


def _drawable_names(obj) -> list[str]:
    names = []
    while obj is not None:
        names.append(obj.name.split(".")[0])
        obj = obj.parent
    return names


def _rename_groups(obj, bone_by_tag: dict[int, str]) -> tuple[int, int]:
    renamed = clashes = 0
    for _ in _each_lod(obj):
        for group in obj.vertex_groups:
            tag = unnamed_tag(group.name)
            name = bone_by_tag.get(tag) if tag is not None else None
            if name is None:
                continue
            if obj.vertex_groups.get(name) is not None:
                clashes += 1      # both forms present: leave it, merging weights is the user's call
                continue
            group.name = name
            renamed += 1
    return renamed, clashes


def _missing_tags(meshes, armature_obj) -> set[int]:
    have = {b.bone_properties.tag for b in armature_obj.data.bones}
    tags = set()
    for obj in meshes:
        for _ in _each_lod(obj):
            tags.update(t for t in (unnamed_tag(g.name) for g in obj.vertex_groups) if t is not None)
    return tags - have


def _add_face_rig(armature_obj, meshes) -> str | None:
    """Add the face rig to the armature if its meshes need it. Returns the head it came from."""
    from . import rdr_skeleton_library as library
    from .yddimport import create_merged_armature

    missing = _missing_tags(meshes, armature_obj)
    if not missing:
        return None
    names = [n for obj in meshes for n in _drawable_names(obj)] + [armature_obj.name.split(".")[0]]
    found = library.face_rig_skeletons(names, missing)
    if found is None:
        return None
    head, skeletons = found
    have = {b.bone_properties.tag for b in armature_obj.data.bones}
    for skeleton in skeletons:
        if int(skeleton.parent_bone_tag) not in have:
            raise RuntimeError(f"'{armature_obj.name}' has no bone with tag {skeleton.parent_bone_tag} "
                               f"(SKEL_Head / the neck) to attach the face rig to")
        have.update(int(b.tag) for b in skeleton.bones)

    view_layer = bpy.context.view_layer
    hidden = armature_obj.hide_get()
    hidden_viewport = armature_obj.hide_viewport
    active = view_layer.objects.active
    armature_obj.hide_viewport = False
    armature_obj.hide_set(False)
    view_layer.objects.active = armature_obj
    try:
        create_merged_armature(armature_obj.name, {f"extra_skeleton_face_rig_{i}": s for i, s in enumerate(skeletons)},
                               armature_obj=armature_obj)
    finally:
        if bpy.context.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")
        armature_obj.hide_set(hidden)
        armature_obj.hide_viewport = hidden_viewport
        view_layer.objects.active = active
    return head


def fix_face_bones(meshes) -> dict:
    """Add the face rig where needed and rename BONE.#<tag> groups. Returns a summary."""
    by_armature: dict = {}
    for obj in meshes:
        if not has_unnamed_groups(obj):
            continue
        armature_obj = obj.find_armature()
        by_armature.setdefault(armature_obj, []).append(obj)

    result = {"meshes": 0, "renamed": 0, "clashes": 0, "rigs": [], "no_armature": 0, "errors": []}
    for armature_obj, objs in by_armature.items():
        if armature_obj is None:
            result["no_armature"] += len(objs)
            continue
        try:
            head = _add_face_rig(armature_obj, objs)
        except Exception as e:
            result["errors"].append(f"{armature_obj.name}: {e}")
            continue
        if head:
            result["rigs"].append(f"{armature_obj.name} ({head})")
        bone_by_tag = {}
        for bone in armature_obj.data.bones:
            bone_by_tag.setdefault(bone.bone_properties.tag, bone.name)
        for obj in objs:
            renamed, clashes = _rename_groups(obj, bone_by_tag)
            result["renamed"] += renamed
            result["clashes"] += clashes
            result["meshes"] += 1 if renamed else 0
    return result


class SOLLUMZ_OT_rdr_fix_face_bones(Operator):
    bl_idname = "sollumz.rdr_fix_face_bones"
    bl_label = "Fix Face Bones"
    bl_description = ("Beards and other items imported without their head have vertex groups named "
                      "BONE.#<number> (face bones the armature did not have). Adds the face rig to their "
                      "armature and renames the groups after the bones. Works on the selected objects and "
                      "everything under them, or the whole scene when nothing is selected. Weights and the "
                      "exported file stay the same")
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        if context.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")
        roots = list(context.selected_objects) or list(context.scene.objects)
        meshes = []
        for root in roots:
            for obj in [root, *root.children_recursive]:
                if obj.type == "MESH" and obj not in meshes:
                    meshes.append(obj)
        if not any(has_unnamed_groups(o) for o in meshes):
            self.report({"INFO"}, "No BONE.#<number> vertex groups found")
            return {"CANCELLED"}

        result = fix_face_bones(meshes)
        for error in result["errors"]:
            self.report({"WARNING"}, error)
        msg = f"Renamed {result['renamed']} vertex groups on {result['meshes']} meshes"
        if result["rigs"]:
            msg += f"; added the face rig to {', '.join(result['rigs'])}"
        if result["clashes"]:
            msg += (f"; {result['clashes']} groups were left alone because a group with the bone's name "
                    f"already exists on the same mesh")
        if result["no_armature"]:
            msg += f"; {result['no_armature']} meshes have no armature"
        logger.info(msg)
        self.report({"INFO"}, msg)
        return {"FINISHED"}


def vertex_groups_panel_draw(self, context):
    obj = context.object
    if not has_unnamed_groups(obj):
        return
    row = self.layout.row()
    row.alignment = "RIGHT"
    row.operator(SOLLUMZ_OT_rdr_fix_face_bones.bl_idname, icon="BONE_DATA")


def register():
    bpy.types.DATA_PT_vertex_groups.append(vertex_groups_panel_draw)


def unregister():
    bpy.types.DATA_PT_vertex_groups.remove(vertex_groups_panel_draw)

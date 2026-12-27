"""RDR2 fragment (.yft.xml) export.

Sollumz can not yet rebuild every part of an RDR2 fragment from Blender data (skeleton, joints, physics children,
collision bounds, bone transforms...). Instead of guessing those structures, the exporter uses the fragment that was
originally imported as a *template*: everything is kept as it was in the source file and only what is edited in
Blender is replaced:

- main drawable: shader group (materials), models for every LOD, extents
- physics child drawables (e.g. the lid of a pocket watch): models for every LOD, extents
- physics group values (strength, joint stiffness, soft angles, flags, scales...) of bones that already had a group
- the skeleton (see rdr_skeleton.py): bones moved or rotated in edit mode, bones added, bones given another
  parent, and bones deleted from the end of the file; untouched bones stay as they were

A skeleton-only fragment (meta_base_*) has a placeholder mesh that is never re-exported: only its skeleton (with
pose mode moves, such as the gun positions) and physics group values are written.

NOT exported (kept from the template): renaming bones, bone flags of existing bones, joint limits, collision bounds,
physics children layout/masses, glass windows. Adding/removing physics children is not supported.

The template is looked up in this order:
1. the copy embedded in the armature object at import time
2. the source file path recorded at import time
3. the file being exported to (when exporting over the original file)
4. a ``<name>.yft.xml`` next to the export path
"""
import os
from typing import Optional
from xml.etree import ElementTree as ET

import bpy
from mathutils import Matrix

from ..cwxml.drawable import Drawable
from ..cwxml.element import indent
from ..sollumz_properties import SollumType, SollumzGame, LODLevel, set_import_export_current_game
from ..sollumz_preferences import get_export_settings
from ..sollumz_helper import get_sollumz_materials
from ..tools.blenderhelper import get_child_of_bone
from ..ybn.ybnexport import get_scale_to_apply_to_bound
from ..ydr.ydrexport import (
    create_drawable_xml, create_model_xml, append_model_xml, set_drawable_xml_extents, write_embedded_textures,
)
from .. import logger
from . import rdr_frag_patch as patch
from . import rdr_skeleton as sk

TEMPLATE_PROP = "rdr2_frag_template_z"      # zlib+base64 of the source .yft.xml
SOURCE_PATH_PROP = "rdr2_frag_source_path"  # absolute path of the source .yft.xml
CHILD_INDEX_PROP = "rdr2_frag_child_index"  # set on physics child mesh objects at import time


# --------------------------------------------------------------------------------------------------------------------
# Import side: remember the template
# --------------------------------------------------------------------------------------------------------------------

def stash_template(frag_obj: bpy.types.Object, source_filepath: str):
    """Called by the importer. Stores the source file in the armature object so the exporter can use it later."""
    try:
        frag_obj[SOURCE_PATH_PROP] = os.path.abspath(source_filepath)
        with open(source_filepath, "rb") as f:
            encoded = patch.encode_template(f.read())
        if encoded is not None:
            frag_obj[TEMPLATE_PROP] = encoded
        else:
            logger.warning("Source fragment is too big to embed in the .blend. The export will read it from "
                           f"'{source_filepath}', keep that file in place.")
    except Exception as e:
        logger.warning(f"Could not store the source fragment for export: {e}")


# --------------------------------------------------------------------------------------------------------------------
# Template lookup
# --------------------------------------------------------------------------------------------------------------------

def _read_template_file(path: Optional[str]) -> Optional[ET.Element]:
    if not path or not os.path.isfile(path):
        return None
    try:
        with open(path, "rb") as f:
            return patch.parse_template(f.read())
    except OSError:
        return None


def find_template(frag_obj: bpy.types.Object, filepath: Optional[str]) -> Optional[ET.Element]:
    embedded = frag_obj.get(TEMPLATE_PROP)
    if embedded:
        try:
            root = patch.parse_template(patch.decode_template(embedded))
            if root is not None:
                return root
        except Exception:
            logger.warning("The fragment template stored in the object is corrupt, trying other sources...")

    root = _read_template_file(frag_obj.get(SOURCE_PATH_PROP))
    if root is not None:
        return root

    if filepath:
        root = _read_template_file(filepath)
        if root is not None:
            return root

        directory = os.path.dirname(filepath)
        base = frag_obj.name.split(".")[0]
        for name in (f"{base}.yft.xml", f"{base.lower()}.yft.xml"):
            root = _read_template_file(os.path.join(directory, name))
            if root is not None:
                return root
    return None


# --------------------------------------------------------------------------------------------------------------------
# Export
# --------------------------------------------------------------------------------------------------------------------

def _bone_name_by_tag(armature: bpy.types.Armature) -> dict[int, str]:
    return {int(b.bone_properties.tag): b.name for b in armature.bones}


def _collect_child_mesh_objs(drawable_obj: bpy.types.Object) -> list[bpy.types.Object]:
    return [
        obj for obj in drawable_obj.children
        if obj.sollum_type == SollumType.DRAWABLE_MODEL and obj.sollumz_is_physics_child_mesh
    ]


def _assign_meshes_to_children(
    mesh_objs: list[bpy.types.Object],
    child_bone_tags: list[Optional[int]],
    child_items: list[Optional[ET.Element]],
) -> dict[int, list[bpy.types.Object]]:
    """Map physics child index -> mesh objects that make up its drawable."""
    assigned: dict[int, list[bpy.types.Object]] = {}
    claimed_by_bone: dict[int, int] = {}  # bone tag -> child index claimed by unindexed meshes

    # Meshes created by the importer know their child index
    unindexed = []
    for obj in mesh_objs:
        idx = obj.get(CHILD_INDEX_PROP)
        if idx is not None and 0 <= int(idx) < len(child_items):
            assigned.setdefault(int(idx), []).append(obj)
        else:
            unindexed.append(obj)

    # Fallback (objects imported before the index was recorded): first free child of the mesh's bone
    for obj in unindexed:
        bone = get_child_of_bone(obj)
        if bone is None:
            logger.warning(f"Physics child mesh '{obj.name}' is not attached to a bone, it will not be exported.")
            continue
        tag = int(bone.bone_properties.tag)

        if tag not in claimed_by_bone:
            for i, child_tag in enumerate(child_bone_tags):
                if child_tag == tag and i not in assigned and patch.child_drawable_has_models(child_items[i]):
                    claimed_by_bone[tag] = i
                    break
            else:
                logger.warning(
                    f"No physics child with models found for bone '{bone.name}', mesh '{obj.name}' will not be "
                    "exported. (Adding new physics children is not supported for RDR2 fragments.)")
                continue

        assigned.setdefault(claimed_by_bone[tag], []).append(obj)

    return assigned


def _create_child_drawable_xml(mesh_objs: list[bpy.types.Object], materials: list[bpy.types.Material]) -> Drawable:
    drawable_xml = Drawable("Item")
    for obj in mesh_objs:
        scale = get_scale_to_apply_to_bound(obj)
        transforms_to_apply = Matrix.Diagonal(scale).to_4x4()

        lods = obj.sz_lods
        for lod_level in LODLevel:
            if lod_level == LODLevel.VERYHIGH:
                continue
            if lods.get_lod(lod_level).mesh is None:
                continue

            model_xml = create_model_xml(obj, lod_level, materials, transforms_to_apply=transforms_to_apply)
            if not model_xml.geometries:
                continue
            model_xml.bone_index = 0
            append_model_xml(drawable_xml, model_xml, lod_level)

    set_drawable_xml_extents(drawable_xml)
    return drawable_xml


def _group_values(bone: bpy.types.Bone) -> tuple[dict[str, float], list[bool]]:
    props = bone.group_properties
    values = {}
    for tag, attr in patch.GROUP_VALUE_MAP:
        if hasattr(props, attr):
            values[tag] = float(getattr(props, attr))
    return values, [bool(f) for f in props.flags]


def _patch_skeleton(root: ET.Element, armature_obj: bpy.types.Object, pose: bool) -> Optional[dict]:
    """Write the skeleton as edited in Blender (moved, added, re-parented, removed bones) into the
    template. Returns what changed, by bone name; None when the edits cannot be written."""
    from .rdr_skeleton_ui import summary, write_skeleton

    nothing = {"moved": [], "added": [], "reparented": [], "removed": [], "repaired": False}
    if armature_obj is None or armature_obj.type != "ARMATURE" or not patch.skeleton_bone_items(root):
        return nothing
    before = sk.check(root)
    try:
        report = write_skeleton(root, armature_obj, pose=pose)
    except ValueError as error:
        logger.error(f"The skeleton cannot be exported: {error}")
        return None
    problems = sk.new_problems(before, root)
    if problems:
        logger.error(f"The skeleton would be broken, nothing written: {problems[0]}")
        return None
    for name, why in report["kept"]:
        logger.warning(f"Bone '{name}' was deleted in Blender but is kept in the file: {why}.")
    for was, now in report["renamed"]:
        logger.warning(f"Bone '{was}' keeps its name in the file: renaming to '{now}' is not exported.")
    if pose:
        logger.info(f"Skeleton: {summary(report)}")
    return report


def _patch_groups(root: ET.Element, frag_obj: bpy.types.Object) -> int:
    """Write the physics group values of bones that already have a group. Returns how many changed."""
    group_items = patch.find_group_items(root)
    changed = 0
    for bone in frag_obj.data.bones:
        if not bone.sollumz_use_physics:
            continue
        item = group_items.get(bone.name.lower())
        if item is None:
            continue  # creating new physics groups is not supported
        values, flags = _group_values(bone)
        changed += 1 if patch.patch_group_item(item, values, flags) else 0
    return changed


def _skin_follows_file(drawable_obj: bpy.types.Object, armature_obj: bpy.types.Object, root: ET.Element) -> bool:
    """Whether the bones the meshes are weighted to have the same number in Blender as in the file.
    Exported meshes number bones in Blender's order, which new bones can shift."""
    place = {name: i for i, name in enumerate(sk.base_names([b.name for b in sk.bones(root)]))}
    used = {group.name for obj in drawable_obj.children_recursive if obj.type == "MESH" for group in obj.vertex_groups}
    return all(place.get(b.name, i) == i for i, b in enumerate(armature_obj.data.bones) if b.name in used)


def export_rdr_yft(frag_obj: bpy.types.Object, filepath: Optional[str]) -> bool:
    """If filepath is None, a dry run is done and no files are written."""
    from .yftexport import locate_fragment_objects

    set_import_export_current_game(SollumzGame.RDR)
    export_settings = get_export_settings()

    if frag_obj.type == "ARMATURE" and not any(c.sollum_type == SollumType.DRAWABLE for c in frag_obj.children):
        from .rdr_skeleton_ui import save_skeleton    # a skeleton on its own: nothing else to export
        return save_skeleton(frag_obj, filepath)

    frag = locate_fragment_objects(frag_obj)
    if frag is None:
        return False

    root = find_template(frag_obj, filepath)
    if root is None:
        if filepath is None:
            return True  # dry run, nothing to validate against
        logger.error(
            "RDR2 fragment export needs the original fragment as a template, but it could not be found. Re-import "
            "the .yft.xml with this version of the add-on, or export over/next to the original .yft.xml file.")
        return False

    main_el = root.find("Drawable")
    if main_el is None:
        logger.error("The template fragment has no <Drawable> element, is it a valid RDR2 fragment?")
        return False

    skeleton_only = patch.is_skeleton_only(root)
    materials = [] if skeleton_only else get_sollumz_materials(frag_obj)
    if not skeleton_only and not materials:
        logger.error(f"Fragment '{frag_obj.name}' has no Sollumz materials!")
        return False

    # --- skeleton: bones moved, added or removed in Blender ----------------------------------------------------------
    pose = False
    if skeleton_only and frag.fragment.type == "ARMATURE":
        from .rdr_skeleton_ui import busy
        why = busy(frag.fragment)
        if why:
            logger.warning(f"Pose mode moves are not exported. {why}.")
        pose = not why
    skeleton = _patch_skeleton(root, frag.fragment, pose)
    if skeleton is None:
        return False
    bones_changed = [name for key in ("moved", "reparented", "added", "removed") for name in skeleton[key]]
    keep_meshes = bool(skeleton["added"] or skeleton["removed"]) \
        and not _skin_follows_file(frag.drawable, frag.fragment, root)

    if skeleton_only:       # meta_base: the placeholder mesh stays the game's
        _patch_groups(root, frag_obj)
        if filepath:
            indent(root)
            ET.ElementTree(root).write(filepath, encoding="UTF-8", xml_declaration=True)
            logger.info(f"Exported RDR2 skeleton '{filepath}' ({len(bones_changed)} bone(s) edited).")
        return True

    # --- main drawable ---------------------------------------------------------------------------------------------
    drawable_xml = create_drawable_xml(
        frag.drawable, materials=materials, armature_obj=frag.fragment,
        apply_transforms=export_settings.apply_transforms,
    )
    if not drawable_xml.shader_group or not drawable_xml.shader_group.shaders:
        logger.error("The main drawable could not be exported (no valid materials).")
        return False

    # Skeleton/joints are kept from the template
    drawable_xml.skeleton = None
    drawable_xml.joints = None
    if hasattr(drawable_xml, "extra_skeletons"):
        drawable_xml.extra_skeletons = []

    new_main_el = drawable_xml.to_xml()
    if keep_meshes:
        logger.warning("Bones were added or removed under a skinned mesh: the file keeps its original meshes. "
                       "Export your mesh edits before adding the bones.")
    else:
        patch.patch_drawable_element(main_el, new_main_el, patch.MAIN_DRAWABLE_TAGS)

    # fragment level bounding sphere follows the main drawable
    if drawable_xml.all_models:
        for tag in ("BoundingSphereCenter", "BoundingSphereRadius"):
            el = new_main_el.find(tag)
            if el is not None and root.find(tag) is not None:
                patch.replace_child(root, el)

    # --- physics child drawables ------------------------------------------------------------------------------------
    child_bone_tags = patch.get_child_bone_tags(root)
    child_items = patch.get_child_drawable_elements(root)
    mesh_objs = _collect_child_mesh_objs(frag.drawable)
    assignments = _assign_meshes_to_children(mesh_objs, child_bone_tags, child_items)

    for child_index, objs in assignments.items():
        item = child_items[child_index]
        if item is None:
            logger.warning(f"Physics child #{child_index} has no drawable in the template, skipping its meshes.")
            continue
        child_xml = _create_child_drawable_xml(objs, materials)
        patch.patch_drawable_element(item, child_xml.to_xml(), patch.CHILD_DRAWABLE_TAGS)

    changed_groups = _patch_groups(root, frag_obj)

    if bones_changed:
        logger.info(f"Exported {len(bones_changed)} edited bone(s): {', '.join(bones_changed[:8])}"
                    f"{'...' if len(bones_changed) > 8 else ''}")

    if filepath:
        indent(root)
        ET.ElementTree(root).write(filepath, encoding="UTF-8", xml_declaration=True)
        write_embedded_textures(frag_obj, filepath)
        logger.info(
            f"Exported RDR2 fragment '{filepath}' (drawable + {len(assignments)} physics child drawable(s), "
            f"{changed_groups} physics group(s) changed, {len(bones_changed)} bone(s) edited). Joints and collisions "
            "are kept from the original."
        )

    return True

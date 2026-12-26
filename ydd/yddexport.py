import bpy
from typing import Optional
from ..cwxml.drawable import DrawableDictionary, RDR2DrawableDictionary
from ..cwxml.cloth import ClothDictionary
from ..ydr.ydrexport import create_drawable_xml, write_embedded_textures
from ..ydr.cloth_char import cloth_char_export_dictionary
from ..ydr.cloth_diagnostics import (
    cloth_enter_export_context,
    cloth_export_context,
)
from ..tools import jenkhash
from ..sollumz_properties import SollumType, SollumzGame, import_export_current_game as current_game, set_import_export_current_game
from ..sollumz_preferences import get_export_settings
from .. import logger


def export_ydd(ydd_obj: bpy.types.Object, filepath: Optional[str]) -> bool:
    """If filepath is None, a dry run is done and no files are written."""
    export_settings = get_export_settings()

    from ..ydr.rdr_cloth_binding import reset_cloth_export_state
    reset_cloth_export_state()

    if current_game() == SollumzGame.RDR:
        _prepare_rdr2_cloth_sim_meshes(ydd_obj)

    with cloth_enter_export_context(ydd_obj):
        # Export a cloth dictionary .yld.xml if there is any cloth in the drawable dictionary
        yld_xml = cloth_char_export_dictionary(ydd_obj)

        ydd_xml = create_ydd_xml(ydd_obj, export_settings.exclude_skeleton, yld_xml)

    if filepath:
        if yld_xml is not None:
            yld_xml.sort(key=get_hash)
            from .yddimport import make_yld_filepath
            yld_filepath = make_yld_filepath(filepath)
            yld_xml.write_xml(yld_filepath)

        # RDR2: export edited cloth sim meshes back into the yld file
        if current_game() == SollumzGame.RDR:
            _export_rdr2_cloth_sim_meshes(ydd_obj, filepath)

        write_embedded_textures(ydd_obj, filepath)

        ydd_xml.write_xml(filepath)
    return True


def create_ydd_xml(
    ydd_obj: bpy.types.Object,
    exclude_skeleton: bool = False,
    yld_xml: Optional[ClothDictionary] = None,
):
    set_import_export_current_game(ydd_obj.sollum_game_type)

    if current_game() == SollumzGame.GTA:
        ydd_xml = DrawableDictionary()
    elif current_game() == SollumzGame.RDR:
        ydd_xml = RDR2DrawableDictionary()

    ydd_armature = find_ydd_armature(ydd_obj) if ydd_obj.type != "ARMATURE" else ydd_obj

    for child in ydd_obj.children:
        if child.sollum_type != SollumType.DRAWABLE:
            continue

        if child.type != "ARMATURE":
            armature_obj = ydd_armature
        else:
            armature_obj = None

        if current_game() == SollumzGame.GTA and yld_xml is not None:
            from ..tools.blenderhelper import remove_number_suffix
            drawable_name = remove_number_suffix(child.name)
            cloth = next((c for c in yld_xml if c.name == drawable_name), None)
        else:
            cloth = None

        with cloth_export_context().enter_drawable_context(child):
            drawable_xml = create_drawable_xml(child, armature_obj=armature_obj, char_cloth_xml=cloth)
            drawable_xml.name = drawable_xml.name + ".#dd"

        if exclude_skeleton or child.type != "ARMATURE":
            drawable_xml.skeleton = None

        # RDR2: restore Skeleton and ExtraSkeletons from the original source file.
        # The merged-armature import flattens all bones into one Blender armature so
        # the exporter cannot reconstruct these blocks from Blender data alone.
        # We record the source .ydd.xml filepath on the drawable object at import time
        # and re-parse the skeleton blocks from disk at export time, matching by Hash.
        # This is completely immune to serialization issues and works even across
        # Blender sessions as long as the source file stays on disk.
        if current_game() == SollumzGame.RDR and not exclude_skeleton:
            _restore_rdr2_skeleton_from_source(child, drawable_xml)
            _apply_rdr2_bone_edits(child, drawable_xml, _rdr2_armatures(ydd_obj, ydd_armature))

        # A drawable without a <Hash> in its source is named after its <Name> here, ".#dd" and all: that
        # suffix must not become part of its key (the cloth file is matched by the same name)
        if current_game() == SollumzGame.RDR and str(drawable_xml.hash or "").endswith(".#dd"):
            drawable_xml.hash = drawable_xml.hash[:-4]

        if current_game() == SollumzGame.GTA:
            ydd_xml.append(drawable_xml)
        elif current_game() == SollumzGame.RDR:
            ydd_xml.drawables.append(drawable_xml)

    if current_game() == SollumzGame.GTA:
        ydd_xml.sort(key=get_hash)
    elif current_game() == SollumzGame.RDR:
        ydd_xml.drawables.sort(key=rdr_get_hash_literal)

    return ydd_xml


def find_ydd_armature(ydd_obj: bpy.types.Object):
    """Find first drawable with an armature in ``ydd_obj``."""
    for child in ydd_obj.children:
        if child.type == "ARMATURE":
            return child


def get_hash(item):
    return jenkhash.name_to_hash(item.name.split(".")[0])

def rdr_get_hash_literal(item):
    return jenkhash.name_to_hash_literal(item.hash)


# ---------------------------------------------------------------------------
# RDR2 skeleton preservation helpers
# ---------------------------------------------------------------------------
#
# Strategy: use the cwxml ElementTree serialization that is already built into
# the plugin. Skeleton.to_xml() returns a standard ET.Element; we convert that
# to a UTF-8 string with ET.tostring() and store it as a plain Blender string
# custom property on the drawable object at import time.
# At export time we read the string back, parse it with ET.fromstring(), and
# pass it to Skeleton.from_xml() / ExtraSkeletonsList.from_xml() to get the
# original Python objects back — then assign them onto the drawable XML before
# writing to disk.
#
# This approach:
#   • Needs no external files on disk after import
#   • Has zero serialization corruption (plain UTF-8 XML text)
#   • Survives Blender save/reload (.blend files persist custom string props)
#   • Uses only code already present in the plugin (no new dependencies)
# ---------------------------------------------------------------------------

_RDR2_SKEL_PROP  = "rdr2_skeleton_xml"
_RDR2_XSKEL_PROP = "rdr2_extra_skeletons_xml"


def _stash_rdr2_skeleton_data_parts(skeleton, extra_skeletons, drawable_obj: bpy.types.Object):
    """
    Same as _stash_rdr2_skeleton_data but takes skeleton and extra_skeletons
    directly. Use this when you already have the original unmodified objects
    (e.g. before create_merged_armature mutates parent_index values).
    """
    from xml.etree import ElementTree as ET

    if skeleton is not None and skeleton.bones:
        try:
            xml_str = ET.tostring(skeleton.to_xml(), encoding="unicode")
            drawable_obj[_RDR2_SKEL_PROP] = xml_str
            print(f"[SollumzRDR2]   STASH OK: Skeleton ({len(skeleton.bones)} bones)")
        except Exception as e:
            print(f"[SollumzRDR2]   STASH FAILED Skeleton: {e}")

    if extra_skeletons:
        try:
            root = ET.Element("ExtraSkeletons")
            for item in extra_skeletons:
                root.append(item.to_xml())
            xml_str = ET.tostring(root, encoding="unicode")
            drawable_obj[_RDR2_XSKEL_PROP] = xml_str
            print(f"[SollumzRDR2]   STASH OK: ExtraSkeletons ({len(extra_skeletons)})")
        except Exception as e:
            print(f"[SollumzRDR2]   STASH FAILED ExtraSkeletons: {e}")


def _stash_rdr2_skeleton_data(drawable_xml, drawable_obj: bpy.types.Object):
    """
    Serialize the Skeleton and ExtraSkeletons from ``drawable_xml`` to XML
    strings and store them as custom properties on ``drawable_obj``.
    """
    from xml.etree import ElementTree as ET

    print(f"[SollumzRDR2] _stash called for '{drawable_obj.name}'")
    print(f"[SollumzRDR2]   skeleton={drawable_xml.skeleton}")
    print(f"[SollumzRDR2]   skeleton.bones={getattr(drawable_xml.skeleton, 'bones', 'NO ATTR')}")
    print(f"[SollumzRDR2]   extra_skeletons={getattr(drawable_xml, 'extra_skeletons', 'NO ATTR')}")

    if drawable_xml.skeleton is not None and drawable_xml.skeleton.bones:
        try:
            xml_str = ET.tostring(drawable_xml.skeleton.to_xml(), encoding="unicode")
            drawable_obj[_RDR2_SKEL_PROP] = xml_str
            print(f"[SollumzRDR2]   STASH OK: Skeleton ({len(drawable_xml.skeleton.bones)} bones), "
                  f"string length={len(xml_str)}")
        except Exception as e:
            print(f"[SollumzRDR2]   STASH FAILED Skeleton: {e}")
    else:
        print(f"[SollumzRDR2]   SKIP: skeleton is None or has no bones")

    if hasattr(drawable_xml, 'extra_skeletons') and drawable_xml.extra_skeletons:
        try:
            # extra_skeletons is a plain list of ExtraSkeletons objects.
            # Wrap each item's to_xml() inside a root <ExtraSkeletons> element
            # so we can parse the whole list back in one ET.fromstring() call.
            root = ET.Element("ExtraSkeletons")
            for item in drawable_xml.extra_skeletons:
                root.append(item.to_xml())
            xml_str = ET.tostring(root, encoding="unicode")
            drawable_obj[_RDR2_XSKEL_PROP] = xml_str
            print(f"[SollumzRDR2]   STASH OK: ExtraSkeletons ({len(drawable_xml.extra_skeletons)}), "
                  f"string length={len(xml_str)}")
        except Exception as e:
            print(f"[SollumzRDR2]   STASH FAILED ExtraSkeletons: {e}")
    else:
        print(f"[SollumzRDR2]   SKIP: no extra_skeletons")


def _rdr2_armatures(ydd_obj: bpy.types.Object, ydd_armature) -> list[bpy.types.Object]:
    """The armatures a drawable dictionary's bones can be edited in: the main (merged) one
    first, then the per-drawable copies under ArmatureList."""
    out = []
    for obj in [ydd_armature, ydd_obj, *ydd_obj.children_recursive]:
        if obj is not None and obj.type == "ARMATURE" and obj not in out:
            out.append(obj)
    return out


def _apply_rdr2_bone_edits(drawable_obj: bpy.types.Object, drawable_xml, armatures: list[bpy.types.Object]) -> int:
    """Write bones moved or rotated in Blender into the skeletons restored from the source file.

    The skeletons are exported as they were imported (everything Blender cannot hold is kept),
    which also threw away any bone edit. Now each bone's rest transform relative to its parent
    is read back from the armatures -- the main one first, then the ArmatureList copies -- and
    where it differs from the file (more than 0.1 mm or a tiny rotation) it replaces the file's
    position and rotation. Untouched bones stay exactly as imported. Returns the bones changed.

    Only bones the drawable's own skeletons carry can change here: the ped's skeleton
    (meta_base_*.yft) is a separate file.
    """
    from mathutils import Quaternion, Vector

    skeletons = []
    if drawable_xml.skeleton is not None and getattr(drawable_xml.skeleton, "bones", None):
        skeletons.append(drawable_xml.skeleton)
    skeletons += [s for s in (getattr(drawable_xml, "extra_skeletons", None) or []) if getattr(s, "bones", None)]
    if not skeletons or not armatures:
        return 0

    bone_by_tag = [{int(b.bone_properties.tag): b for b in arm.data.bones} for arm in armatures]
    changed = []
    for skeleton in skeletons:
        bones = list(skeleton.bones)
        root_parent_tag = int(getattr(skeleton, "parent_bone_tag", 0) or 0)
        for bone_xml in bones:
            parent_index = int(bone_xml.parent_index)
            has_parent = 0 <= parent_index < len(bones)
            parent_tag = int(bones[parent_index].tag) if has_parent else root_parent_tag
            t0 = Vector(bone_xml.translation)
            q0 = Quaternion(bone_xml.rotation).normalized()
            for tags in bone_by_tag:
                bone = tags.get(int(bone_xml.tag))
                if bone is None:
                    continue
                parent = tags.get(parent_tag) if parent_tag else None
                if has_parent and parent is None:
                    continue                            # cannot tell where it sits relative to its parent
                local = parent.matrix_local.inverted() @ bone.matrix_local if parent is not None else bone.matrix_local
                t, q = local.to_translation(), local.to_quaternion().normalized()
                if (t - t0).length <= 1e-4 and 1.0 - abs(q.dot(q0)) <= 1e-6:
                    continue
                if q.dot(q0) < 0:
                    q.negate()                          # same rotation, keep the file's sign
                bone_xml.translation = t
                bone_xml.rotation = q
                changed.append(bone_xml.name)
                break
    if changed:
        logger.info(f"RDR2: exported {len(changed)} edited bone(s) of '{drawable_obj.name}': "
                    f"{', '.join(changed[:8])}{'...' if len(changed) > 8 else ''}")
    return len(changed)


def _restore_rdr2_skeleton_from_source(drawable_obj: bpy.types.Object, drawable_xml):
    """Restore Skeleton/ExtraSkeletons from stashed XML, or clear them if none was stashed."""
    from xml.etree import ElementTree as ET
    from ..cwxml.drawable import Skeleton, ExtraSkeletons

    skel_str  = drawable_obj.get(_RDR2_SKEL_PROP)
    xskel_str = drawable_obj.get(_RDR2_XSKEL_PROP)

    if skel_str:
        try:
            drawable_xml.skeleton = Skeleton.from_xml(ET.fromstring(skel_str))
        except Exception as e:
            print(f"[SollumzRDR2] RESTORE FAILED Skeleton for '{drawable_obj.name}': {e}")
    else:
        # No original skeleton — clear whatever the exporter generated from the merged armature
        drawable_xml.skeleton = None

    if xskel_str:
        try:
            root = ET.fromstring(xskel_str)
            drawable_xml.extra_skeletons = [ExtraSkeletons.from_xml(child) for child in root]
        except Exception as e:
            print(f"[SollumzRDR2] RESTORE FAILED ExtraSkeletons for '{drawable_obj.name}': {e}")
    else:
        drawable_xml.extra_skeletons = []


def _prompt_relink_cloth_yld(sim_obj: bpy.types.Object):
    """Open the relink file browser for a cloth mesh whose yld source has gone missing.

    Deferred through a timer rather than called inline: the export operator is still
    running here, and invoking another operator's file browser from inside it does not
    work. The timer fires once export has returned, which is also when the user has just
    read the error in the UI.
    """
    if bpy.app.background:
        return  # headless export; there is nobody to answer a file browser

    obj_name = sim_obj.name

    def _open_browser():
        obj = bpy.data.objects.get(obj_name)
        if obj is None:
            return None
        try:
            view_layer_objs = bpy.context.view_layer.objects
            if obj.name in view_layer_objs:
                view_layer_objs.active = obj
                bpy.ops.sollumz.relink_cloth_yld("INVOKE_DEFAULT")
        except Exception as e:
            logger.warning(
                f"Could not open the yld relink browser for '{obj_name}' ({e}). Use "
                f"Object Properties > RDR2 Cloth Simulation > Relink Cloth YLD instead."
            )
        return None  # run once

    try:
        bpy.app.timers.register(_open_browser, first_interval=0.1)
    except Exception:
        pass  # prompting is a convenience; the logged error already explains the problem


def _cloth_sim_belongs_to(sim_obj: bpy.types.Object, ydd_obj: bpy.types.Object) -> bool:
    """Whether a cloth sim mesh (kept at the top of the scene, not under its ydd) belongs to
    the drawable dictionary being exported."""
    import os
    from ..ydr.rdr_cloth_binding import find_drawable_for_cloth_sim

    drawable = find_drawable_for_cloth_sim(sim_obj)
    if drawable is not None:
        obj = drawable
        while obj is not None:
            if obj == ydd_obj:
                return True
            obj = obj.parent
        return False
    # Older scenes without a resolvable drawable: the yld is named after its ydd...
    src = os.path.basename(sim_obj.get("sz_cloth_yld_path", "")).lower()
    if src:
        return src.split(".")[0] == ydd_obj.name.split(".")[0].lower()
    # ...and with a single drawable dictionary in the .blend it can only be that one.
    ydds = [o for o in bpy.data.objects if o.sollum_type == SollumType.DRAWABLE_DICTIONARY]
    return len(ydds) == 1


def _rdr2_cloth_sim_objects(ydd_obj: bpy.types.Object) -> list:
    return [obj for obj in bpy.data.objects
            if obj.get("sz_rdr_cloth_sim") and obj.get("sz_rdr_cloth_name")
            and _cloth_sim_belongs_to(obj, ydd_obj)]


def _prepare_rdr2_cloth_sim_meshes(ydd_obj: bpy.types.Object):
    """Before the item is exported: decide per simulation mesh whether its .yld simulation is
    rebuilt, and for a rebuild put its pinned vertices first, so the item's cloth vertices are
    bound to the simulation exactly as the .yld will hold it (ydr/rdr_cloth_sim_build.py)."""
    from ..ydr import rdr_cloth_sim_build as build
    from ..ydr.rdr_cloth_tools import apply_all_areas

    apply_all_areas(ydd_obj)
    mode = getattr(get_export_settings(), "rdr_cloth_sim_mode", "AUTO")
    for sim_obj in _rdr2_cloth_sim_objects(ydd_obj):
        if sim_obj.type != "MESH":
            continue
        try:
            action = build.prepare(sim_obj, mode)
        except Exception as e:
            logger.error(f"Cloth simulation mesh '{sim_obj.name}' could not be prepared for export ({e}); "
                         f"its .yld is not exported.")
            sim_obj["_sz_sim_action"] = "refuse"
            continue
        if action == build.REBUILD:
            logger.info(f"Cloth simulation mesh '{sim_obj.name}': its vertices, faces or pinning changed, so "
                        f"the cloth simulation is built from it ({len(sim_obj.data.vertices)} vertices, "
                        f"{sim_obj.get('sz_cloth_pinned_count', 0)} pinned).")


def _export_rdr2_cloth_sim_meshes(ydd_obj: bpy.types.Object, ydd_filepath: str):
    """Find any cloth sim mesh objects, update vertex positions in the yld, and write it."""
    import os, shutil
    from xml.etree import ElementTree as ET
    from .yddimport import make_yld_filepath

    # Find the cloth sim mesh objects of this drawable dictionary (not every one in the .blend)
    sim_objs = _rdr2_cloth_sim_objects(ydd_obj)

    if not sim_objs:
        return

    # Group sim objects by the yld they came from. The path is the grouping key and names
    # the output file; it no longer has to still exist, because the source document is
    # normally embedded in the .blend at import (sz_cloth_yld_source).
    yld_groups: dict[str, list] = {}
    for sim_obj in sim_objs:
        src = sim_obj.get("sz_cloth_yld_path", "")
        if not src:
            logger.warning(
                f"Cloth sim mesh '{sim_obj.name}' has no yld source path, so no yld can be "
                f"written for it. Re-import the ydd with its .yld.xml alongside it."
            )
            continue
        yld_groups.setdefault(src, []).append(sim_obj)

    if not yld_groups:
        return

    for src_yld_path, group in yld_groups.items():
        # Determine output yld path (same folder as exported ydd, same filename as source yld)
        yld_filename = os.path.basename(src_yld_path)
        out_yld_path = os.path.join(os.path.dirname(ydd_filepath), yld_filename)

        # Prefer the copy embedded at import; fall back to the original file on disk for
        # scenes imported before embedding existed.
        root = None
        embedded = next(
            (obj.get("sz_cloth_yld_source") for obj in group if obj.get("sz_cloth_yld_source")),
            None,
        )
        if embedded:
            try:
                root = ET.fromstring(embedded)
            except Exception as e:
                print(f"[SollumzRDR2] Embedded yld copy for {yld_filename} is unreadable ({e}), "
                      f"falling back to the file on disk")

        if root is None:
            if not os.path.isfile(src_yld_path):
                names = ", ".join(f"'{o.name}'" for o in group)
                logger.error(
                    f"No yld exported for {names}: the source '{src_yld_path}' no longer exists "
                    f"and this scene has no embedded copy (it was imported before embedding "
                    f"existed). Pick its new location in the file browser that opens, or use "
                    f"Object Properties > RDR2 Cloth Simulation > Relink Cloth YLD."
                )
                _prompt_relink_cloth_yld(group[0])
                continue
            try:
                root = ET.parse(src_yld_path).getroot()
            except Exception as e:
                logger.error(f"Failed to parse yld file {src_yld_path}: {e}")
                continue

        tree = ET.ElementTree(root)

        updated = False
        for sim_obj in group:
            cloth_name = sim_obj["sz_rdr_cloth_name"]

            # Find the matching cloth item in the yld
            target_controller = None
            target_item = None
            clothes = root.find("Clothes")
            if clothes is None:
                continue
            for item in clothes.findall("Item"):
                name_elem = item.find("Name")
                if name_elem is not None and name_elem.text and name_elem.text.strip() == cloth_name:
                    target_controller = item.find("Controller")
                    target_item = item
                    break

            if target_controller is None:
                print(f"[SollumzRDR2] No cloth item '{cloth_name}' found in {yld_filename}")
                continue

            # Get edited vertex positions from Blender mesh
            # Use matrix_world to convert from local to world space,
            # since the sim mesh is parented to the armature
            mesh = sim_obj.data
            if len(mesh.vertices) == 0:
                continue

            from ..ydr import rdr_cloth_sim_build as build
            from ..ydr import rdr_cloth_values as values
            action = sim_obj.get("_sz_sim_action", build.SAME)
            if action == "refuse":
                continue
            if action == build.REBUILD:
                summary = build.rebuild_controller(target_controller, sim_obj)
                logger.info(
                    f"Cloth '{cloth_name}': built the simulation from '{sim_obj.name}': {summary['vertices']} "
                    f"vertices ({summary['pinned']} pinned), {summary['triangles']} triangles, "
                    f"{summary['springs']} springs, skinned to {summary['bones']} bones.")
                if getattr(get_export_settings(), "rdr_cloth_rebind", "AUTO") != "OFF":
                    from ..ydr.rdr_cloth_binding import (
                        find_drawable_for_cloth_sim, recorded_morph_points, write_morph_positions)
                    drawable_obj = find_drawable_for_cloth_sim(sim_obj)
                    points = recorded_morph_points(drawable_obj.name) if drawable_obj is not None else None
                    if points is not None:
                        write_morph_positions(target_controller, points)
                values.write_point_values(target_controller, sim_obj)
                values.write_capsules(target_item, sim_obj)
                updated = True
                continue

            unkc_vals = list(sim_obj.get("sz_cloth_unkc", [512] * len(mesh.vertices)))
            unke_vals = list(sim_obj.get("sz_cloth_unke", [8200] * len(mesh.vertices)))

            from ..cwxml.cloth import RDR2VerletVertex, RDR2VerletClothMesh
            from mathutils import Vector

            # matrix_world converts local mesh coords to world coords
            mat = sim_obj.matrix_world
            new_verts = []
            for i, vert in enumerate(mesh.vertices):
                world_co = mat @ vert.co
                new_verts.append(RDR2VerletVertex(
                    x=world_co.x, y=world_co.y, z=world_co.z,
                    unkc=unkc_vals[i] if i < len(unkc_vals) else 512,
                    unke=unke_vals[i] if i < len(unke_vals) else 8200,
                ))

            # Debug: show first 3 verts and matrix
            print(f"[SollumzRDR2] sim_obj matrix_world: {sim_obj.matrix_world}")
            print(f"[SollumzRDR2] First 3 verts local: {[(v.co.x, v.co.y, v.co.z) for v in list(mesh.vertices)[:3]]}")
            print(f"[SollumzRDR2] First 3 verts world: {[(v.x, v.y, v.z) for v in new_verts[:3]]}")

            mesh_data = RDR2VerletClothMesh()
            mesh_data.vertices = new_verts
            mesh_data.sync_vertices2()
            mesh_data.write_to_controller_xml(target_controller)

            if getattr(get_export_settings(), "rdr_cloth_rebind", "AUTO") != "OFF":
                from ..ydr.rdr_cloth_binding import (
                    find_drawable_for_cloth_sim, recorded_morph_points, write_morph_positions)
                drawable_obj = find_drawable_for_cloth_sim(sim_obj)
                points = recorded_morph_points(drawable_obj.name) if drawable_obj is not None else None
                if points is not None and write_morph_positions(target_controller, points):
                    logger.info(
                        f"Cloth '{cloth_name}': rebuilt the cloth-driven position list "
                        f"(MorphController) from the exported mesh.")

            if action == build.SKIN and build.patch_skinning(target_controller, sim_obj):
                logger.info(f"Cloth '{cloth_name}': wrote the simulation mesh's edited bone weights.")

            values.write_point_values(target_controller, sim_obj)
            values.write_capsules(target_item, sim_obj)

            print(f"[SollumzRDR2] Updated cloth sim '{cloth_name}' ({len(new_verts)} verts)")
            updated = True

        if updated:
            tree.write(out_yld_path, encoding="unicode", xml_declaration=False)
            print(f"[SollumzRDR2] Wrote updated yld: {out_yld_path}")

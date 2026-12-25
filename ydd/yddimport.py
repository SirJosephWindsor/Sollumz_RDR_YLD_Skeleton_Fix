import bpy
from bpy.types import (
    Object,
)
import os
import numpy as np
from typing import Optional
from ..cwxml.drawable import YDD, DrawableDictionary, Skeleton, Bone
from ..cwxml.fragment import YFT, Fragment
from ..cwxml.cloth import YLD, ClothDictionary, CharacterCloth
from ..ydr.ydrimport import create_drawable_obj, create_drawable_skel, apply_rotation_limits, set_bone_properties, create_bpy_bone
from ..ybn.ybnimport import create_bound_composite
from ..sollumz_properties import SollumType, SollumzGame, import_export_current_game as current_game, set_import_export_current_game
from ..sollumz_preferences import get_import_settings
from ..tools.blenderhelper import create_empty_object, create_blender_object, add_child_of_bone_constraint
from ..tools.utils import get_filename
from mathutils import Matrix

from .. import logger


def _record_rdr2_source_path(filepath: str, drawable_obj):
    """Store the absolute path of the source .ydd.xml on the drawable object
    so the exporter can re-parse Skeleton/ExtraSkeletons from it at export time."""
    import os
    drawable_obj["rdr2_source_ydd_path"] = os.path.abspath(filepath)
    print(f"[SollumzRDR2] Recorded source path for '{drawable_obj.name}': {filepath}")


def import_ydd(filepath: str):
    import_settings = get_import_settings()

    ydd_xml = YDD.from_xml_file(filepath)
    set_import_export_current_game(ydd_xml.game)

    if ydd_xml.game == SollumzGame.RDR:
        from ..ydr.rdr_textures import prefetch_for_import
        prefetch_for_import(filepath, getattr(ydd_xml, "drawables", None) or [])

    # Import the cloth .yld.xml if it exists (both GTA and RDR)
    yld_filepath = make_yld_filepath(filepath)
    if os.path.exists(yld_filepath):
        logger.info(f"Found yld file: {yld_filepath}")
        yld_xml = YLD.from_xml_file(yld_filepath)
        # Tag each cloth item with its source path for the sim mesh exporter
        for cloth_item in yld_xml:
            cloth_item._yld_source_path = yld_filepath
        logger.info(f"Loaded yld with {len(yld_xml)} cloth items: {[c.name for c in yld_xml]}")
    else:
        # For drawable merges, the yld may be named after one of the drawables
        # inside the merge rather than the merge itself. Scan the folder for any
        # .yld.xml files and merge their cloth items into a combined dictionary.
        logger.info(f"No yld at merge path, scanning folder for yld files...")
        yld_xml = _find_yld_files_in_folder(filepath)
        logger.info(f"Folder scan complete, yld_xml={yld_xml is not None}")
        if yld_xml is None:
            logger.info(f"No yld file next to the ydd ({yld_filepath}); most items have no cloth.")

    # RDR2: cloth files that are not next to the .ydd are taken from the game -- per drawable,
    # so a merge gets the cloth of each item inside it (see ydd/rdr_game_cloth.py).
    if ydd_xml.game == SollumzGame.RDR and getattr(import_settings, "rdr_game_cloth", True):
        from .rdr_game_cloth import find_game_cloth
        from ..cwxml.cloth import RDR2ClothDictionary
        if yld_xml is None or isinstance(yld_xml, RDR2ClothDictionary):
            matched = {(c.name or "").lower() for c in yld_xml} if yld_xml is not None else set()
            game_items = find_game_cloth(getattr(ydd_xml, "drawables", None) or [], matched)
            if game_items:
                if yld_xml is None:
                    yld_xml = RDR2ClothDictionary()
                for item in game_items:
                    yld_xml.append(item)

    if import_settings.import_ext_skeleton:
        skel_yft = load_external_skeleton(filepath, ydd_xml)

        if skel_yft is not None and skel_yft.drawable.skeleton is not None:
            if current_game() == SollumzGame.GTA:
                return create_ydd_obj(ydd_xml, filepath, yld_xml, skel_yft)
            elif current_game() == SollumzGame.RDR:
                return RDR_create_ydd_obj_ext_skel(ydd_xml, filepath, skel_yft, yld_xml)

    return create_ydd_obj(ydd_xml, filepath, yld_xml, None)


def load_external_skeleton(ydd_filepath: str, ydd_xml=None) -> Optional[Fragment]:
    """The external skeleton for a ydd: a .yft.xml in its folder, or for RDR2 when there is
    none, the matching built-in meta_base skeleton (see ydd/rdr_skeleton_library.py)."""
    directory = os.path.dirname(ydd_filepath)

    rdr = ydd_xml is not None and getattr(ydd_xml, "game", None) == SollumzGame.RDR
    if not rdr:
        yft_filepath = get_first_yft_path(directory)
        if yft_filepath is None:
            logger.warning(f"Could not find external skeleton yft in directory '{directory}'.")
            return None
        logger.info(f"Using '{yft_filepath}' as external skeleton...")
        return YFT.from_xml_file(yft_filepath)

    from . import rdr_skeleton_library as library

    drawables = list(getattr(ydd_xml, "drawables", None) or [])
    drawable_names = [str(getattr(d, "name", "") or "") for d in drawables]
    file_stem = os.path.basename(ydd_filepath).split(".")[0]
    try:
        required = library.drawable_required_tags(drawables)
    except Exception:
        required = set()

    yft_filepath = None
    try:
        yft_filepath = library.find_folder_skeleton(directory, file_stem, drawable_names, required)
    except Exception:
        yft_filepath = get_first_yft_path(directory)
    if yft_filepath is not None:
        logger.info(f"Using '{yft_filepath}' as external skeleton...")
        return YFT.from_xml_file(yft_filepath)

    if not get_import_settings().rdr_builtin_skeletons or not library.builtin_available():
        logger.warning(f"Could not find external skeleton yft in directory '{directory}'.")
        return None

    name, why = library.choose_builtin_skeleton(file_stem, drawable_names, required)
    if name is None:
        logger.warning(f"Could not find external skeleton yft in directory '{directory}', "
                       f"and no built-in skeleton matches '{file_stem}'.")
        return None
    logger.info(
        f"No skeleton .yft.xml next to '{os.path.basename(ydd_filepath)}': using the built-in "
        f"{name} ({why}). Put a meta_base .yft.xml in the folder to use a different one."
    )
    return library.load_skeleton_fragment(name)


def get_first_yft_path(directory: str) -> Optional[str]:
    for filepath in os.listdir(directory):
        if filepath.endswith(".yft.xml"):
            return os.path.join(directory, filepath)

    return None


def RDR_create_ydd_obj_ext_skel(ydd_xml: DrawableDictionary, filepath: str, external_skel: Fragment, yld_xml=None):
    """Create ydd object with an external and extra skeleton."""
    name = get_filename(filepath)
    external_armature = None
    
    ydd_xml = ydd_xml.drawables

    # Create armatures parented to external armature which will be used on export
    skeletons_collection_empty = create_empty_object(SollumType.SKELETON, "ArmatureList", SollumzGame.RDR)
    for drawable_index, drawable_xml in enumerate(ydd_xml):
        if drawable_xml.skeleton.bones:
            armature = bpy.data.armatures.new(f"drawable_skeleton_{drawable_index}.skel")
            ydd_armature_obj = create_blender_object(
                SollumType.DRAWABLE_DICTIONARY, f"drawable_skeleton_{drawable_index}", armature, SollumzGame.RDR)

            create_drawable_skel(drawable_xml.skeleton, ydd_armature_obj)
            ydd_armature_obj.parent = skeletons_collection_empty

        for index, extra_skeleton_xml in enumerate(drawable_xml.extra_skeletons):
            external_armature = create_extra_skeleton_armature(f"extra_skeleton_{drawable_index}_{index}", extra_skeleton_xml)
            external_armature.parent = skeletons_collection_empty

    all_armatures = {}
    
    #add YFT armature
    all_armatures["external_skeleton"] = external_skel.drawable.skeleton
    
    # add all YDD drawable armatures
    for index, drawable_xml in enumerate(ydd_xml):
        print(drawable_xml.skeleton)
        if drawable_xml.skeleton.bones:
            all_armatures[f"drawable_skeleton_{index}"] = drawable_xml.skeleton

    # add all YDD ExtraSkeleton
    # Keyed per drawable: keyed by index alone, drawables that each carry an extra
    # skeleton 0 overwrote one another and only the last one was ever built. Repeats are
    # harmless now -- create_merged_armature shares bones whose tag already exists.
    for drawable_index, drawable_xml in enumerate(ydd_xml):
        for index, extra_skeleton in enumerate(drawable_xml.extra_skeletons):
            all_armatures[f"extra_skeleton_{drawable_index}_{index}"] = extra_skeleton

    _add_face_rig(all_armatures, ydd_xml, filepath)

    # Pre-serialize skeleton XML BEFORE create_merged_armature mutates parent indices.
    # Every skeleton the file actually carries is stashed, so nothing is lost on export.
    #
    # Serializing is the expensive part, and in a large merge many drawables carry the
    # very same skeleton, so each DISTINCT skeleton is converted to XML only once and the
    # string reused. That dedup is what keeps big merges fast. This used to be handled by
    # skipping any skeleton over 50 bones, on the assumption that a big one could only be
    # the shared merged armature -- but that silently dropped legitimate mid-size ones
    # (an 85-bone beard, for instance) and they came back out of the exporter empty.
    from .yddexport import _RDR2_SKEL_PROP, _RDR2_XSKEL_PROP
    from xml.etree import ElementTree as ET
    _skel_stash = {}  # hash -> (skel_str, xskel_str)
    _serialized_skels = {}  # skeleton signature -> xml string
    logger.info(f"RDR2: pre-stashing skeleton data for {len(ydd_xml)} drawables...")

    def _skeleton_signature(skeleton):
        """Cheap identity for a skeleton, computed without serializing it."""
        return (len(skeleton.bones), tuple(b.tag for b in skeleton.bones))

    for drawable_xml in ydd_xml:
        skel_str = None
        xskel_str = None
        skel = drawable_xml.skeleton
        bone_count = len(skel.bones) if skel is not None else 0
        has_extra = hasattr(drawable_xml, 'extra_skeletons') and drawable_xml.extra_skeletons

        if bone_count > 0:
            try:
                signature = _skeleton_signature(skel)
                skel_str = _serialized_skels.get(signature, None)
                if skel_str is None:
                    skel_str = ET.tostring(skel.to_xml(), encoding="unicode")
                    _serialized_skels[signature] = skel_str
            except Exception as e:
                print(f"[SollumzRDR2] Could not pre-stash skeleton for '{drawable_xml.hash}': {e}")

        if has_extra:
            try:
                root = ET.Element("ExtraSkeletons")
                for item in drawable_xml.extra_skeletons:
                    if hasattr(item, 'to_xml'):
                        child = item.to_xml()
                        if child is not None:
                            root.append(child)
                xskel_str = ET.tostring(root, encoding="unicode")
            except Exception as e:
                print(f"[SollumzRDR2] Could not pre-stash extra_skeletons for '{drawable_xml.hash}': {e}")

        _skel_stash[drawable_xml.hash] = (skel_str, xskel_str)
    logger.info(f"RDR2: pre-stash complete, calling create_merged_armature...")

    external_armature = create_merged_armature(name, all_armatures)
    skeletons_collection_empty.parent = external_armature

    for drawable_xml in ydd_xml:
        external_bones = None

        if not drawable_xml.skeleton.bones:
            external_bones = external_skel.drawable.skeleton.bones

        drawable_obj = create_drawable_obj(
            drawable_xml, filepath, name=drawable_xml.hash, external_armature=external_armature, external_bones=external_bones, game=current_game())
        drawable_obj.parent = external_armature

        # Apply pre-stashed skeleton XML strings to drawable object
        skel_str, xskel_str = _skel_stash.get(drawable_xml.hash, (None, None))
        if skel_str:
            drawable_obj[_RDR2_SKEL_PROP] = skel_str
        if xskel_str:
            drawable_obj[_RDR2_XSKEL_PROP] = xskel_str

        if yld_xml is not None:
            from ..cwxml.cloth import RDR2ClothDictionary
            if isinstance(yld_xml, RDR2ClothDictionary):
                logger.info(f"RDR2 yld: trying to match drawable '{drawable_xml.name}' / hash '{drawable_xml.hash}' against cloth items: {[c.name for c in yld_xml]}")
                cloth = next((c for c in yld_xml if c.name == drawable_xml.name or c.name == drawable_xml.hash), None)
                if cloth is not None:
                    _create_rdr2_cloth_sim_mesh(drawable_obj, cloth, external_armature)
                    if not _rdr2_cloth_vertex_weights_from_sim(drawable_obj, cloth, external_armature):
                        _rdr2_resolve_cloth_bones(drawable_obj, cloth, external_armature)
                else:
                    logger.warning(f"RDR2 yld: no cloth item matched drawable '{drawable_xml.name}' / '{drawable_xml.hash}'")

    return external_armature


def _add_face_rig(all_armatures: dict, drawables, filepath: str):
    """Add a ped's face rig when the drawables are weighted to face bones that nothing in
    the file or the external skeleton provides.

    Beards and moustaches have no skeleton of their own: they are weighted to the FACIAL_
    bones the head drawable carries. Imported without the head, those bones were missing
    and their vertex groups came out as BONE.#<tag>. Only the armature gets the rig; the
    drawables' own skeletons, and so the exported file, are unchanged."""
    from . import rdr_skeleton_library as library

    try:
        required = library.drawable_required_tags(drawables)
        have = {int(b.tag) for skeleton in all_armatures.values() for b in skeleton.bones}
        missing = required - have
        names = [get_filename(filepath)] + [str(getattr(d, "hash", "") or getattr(d, "name", "") or "") for d in drawables]
        found = library.face_rig_skeletons(names, missing)
    except Exception as e:
        logger.warning(f"RDR2: could not load the built-in face rig: {e}")
        return
    if found is None:
        return
    head, skeletons = found
    for index, skeleton in enumerate(skeletons):
        if int(skeleton.parent_bone_tag) not in have:
            logger.warning(f"RDR2: the skeleton has no bone with tag {skeleton.parent_bone_tag} to "
                           f"attach the face rig to; face bones stay unnamed.")
            return
        have.update(int(b.tag) for b in skeleton.bones)
    for index, skeleton in enumerate(skeletons):
        all_armatures[f"extra_skeleton_face_rig_{index}"] = skeleton
    still_missing = len(missing - have)
    logger.info(
        f"RDR2: the item is weighted to face bones its file does not carry (the head drawable "
        f"has them); added the face rig of {head}."
        + (f" {still_missing} bones are still missing." if still_missing else ""))


def create_merged_armature(name, skeleton_arr, armature_obj=None):
    # One armature bone per bone tag, resolved by the name Blender actually gave it.
    #
    # The same skeleton routinely ships on several drawables of a merge -- a head's
    # 10-bone rig and 178-bone facial extra skeleton can sit on the head, the hair and the
    # decals alike -- and every copy describes the very same bones. Creating each copy
    # again made Blender rename the newcomers ("FACIAL_C_NeckRoot.001"), while anything
    # looking bones up by their file name kept landing on the first copy: it was
    # re-parented and had its parent matrix applied a second time, throwing the facial
    # rig a metre off the body, and it was re-tagged and given its flags twice while the
    # copies kept no tag at all. Reusing the existing bone is also what the original
    # importer did, via edit_bones.get().
    #
    # Nothing here depends on bone indices, so bones a file lists before their parent,
    # and skeletons whose tags repeat earlier ones, cannot shift anything.
    #
    # With armature_obj, the skeletons are added to that existing armature instead (the
    # bones it already has are shared the same way).
    tag_to_bone_name: dict[int, str] = {}
    if armature_obj is not None:
        for bone in armature_obj.data.bones:
            tag_to_bone_name.setdefault(bone.bone_properties.tag, bone.name)

    def _bone_name_for_tag(tag, armature_obj):
        bone_name = tag_to_bone_name.get(tag)
        if bone_name is not None:
            return bone_name
        for bone in armature_obj.data.bones:
            if bone.bone_properties.tag == tag:
                tag_to_bone_name[tag] = bone.name
                return bone.name
        raise Exception(f"Unable to find bone with tag {tag}")

    def _local_matrix(bone_xml):
        mat_rot = bone_xml.rotation.to_matrix().to_4x4()
        mat_loc = Matrix.Translation(bone_xml.translation)
        mat_sca = Matrix.Scale(1, 4, bone_xml.scale)
        return mat_loc @ mat_rot @ mat_sca

    def _create_skeleton_bones(skeleton, armature, root_parent_name):
        """Create the bones of one skeleton that the armature does not already have.

        Returns [(bone_xml, blender_bone_name)] for the bones actually created. Bones
        whose tag already exists are mapped onto the existing bone and left untouched.
        """
        local_name: dict[int, str] = {}
        created = []
        for bone_xml in skeleton.bones:
            existing = tag_to_bone_name.get(bone_xml.tag)
            if existing is not None:
                local_name[bone_xml.index] = existing
                continue
            edit_bone = armature.edit_bones.new(bone_xml.name)
            edit_bone.head = (0, 0, 0)
            edit_bone.tail = (0, 0.05, 0)
            tag_to_bone_name[bone_xml.tag] = edit_bone.name
            local_name[bone_xml.index] = edit_bone.name
            created.append((bone_xml, edit_bone.name))

        created_names = {bone_name for _, bone_name in created}
        parent_of: dict[str, str | None] = {}
        local_of: dict[str, Matrix] = {}
        for bone_xml, bone_name in created:
            local_of[bone_name] = _local_matrix(bone_xml)
            if bone_xml.index == 0 and root_parent_name is not None:
                parent_of[bone_name] = root_parent_name
            elif bone_xml.parent_index == -1:
                parent_of[bone_name] = None
            else:
                parent_name = local_name.get(bone_xml.parent_index)
                if parent_name is None:
                    logger.warning(
                        f"Bone '{bone_xml.name}' names parent index {bone_xml.parent_index}, which is "
                        f"not in its own skeleton; leaving it unparented.")
                parent_of[bone_name] = parent_name

        # Local transforms first, then each bone is composed with its parent's matrix --
        # the same arithmetic, read back through the edit bones, as before, so files that
        # already imported correctly come out bit-for-bit unchanged. The difference is
        # the order: a parent is always composed before its children, so a file that
        # lists a child before its parent no longer composes it against the parent's
        # still-local matrix.
        for _, bone_name in created:
            armature.edit_bones[bone_name].matrix = local_of[bone_name]

        linked: set[str] = set()
        in_progress: set[str] = set()

        def _link(bone_name):
            if bone_name in linked:
                return
            if bone_name in in_progress:
                raise Exception(f"Cyclic bone parenting at '{bone_name}'")
            in_progress.add(bone_name)
            parent_name = parent_of.get(bone_name)
            if parent_name in created_names:
                _link(parent_name)
            if parent_name is not None:
                edit_bone = armature.edit_bones[bone_name]
                parent_edit_bone = armature.edit_bones[parent_name]
                edit_bone.parent = parent_edit_bone
                edit_bone.matrix = parent_edit_bone.matrix @ edit_bone.matrix
            in_progress.discard(bone_name)
            linked.add(bone_name)

        for _, bone_name in created:
            _link(bone_name)

        return created

    if armature_obj is None:
        armature = bpy.data.armatures.new(f"{name}.skel")
        armature_obj = create_blender_object(
            SollumType.DRAWABLE_DICTIONARY, name, armature, SollumzGame.RDR)

    def _collection(collection_name):
        collections = armature_obj.data.collections
        return collections.get(collection_name) or collections.new(collection_name)

    ydd_bones_collection = _collection('ydd_bones')
    yft_bones_collection = _collection('yft_bones')
    extra_skel_bones_collection = _collection('extra_skel_bones')
    scale_bones_collection = _collection('SCALE_bones')
    ph_bones_collection = _collection('PH_bones')
    mh_bones_collection = _collection('MH_bones')

    bpy.context.view_layer.objects.active = armature_obj

    shared = 0
    for skeleton_name, skeleton in skeleton_arr.items():
        is_extra = "extra_skeleton" in skeleton_name
        is_skel_drawable = "drawable_skeleton" in skeleton_name

        bpy.ops.object.mode_set(mode="EDIT")
        root_parent_name = None
        if is_extra or is_skel_drawable:
            # The skeleton's root attaches onto a bone of a skeleton built earlier.
            root_parent_name = _bone_name_for_tag(skeleton.parent_bone_tag, armature_obj)
            skeleton.bones[0].parent_index = armature_obj.data.bones.find(root_parent_name)

        created = _create_skeleton_bones(skeleton, armature_obj.data, root_parent_name)
        shared += len(skeleton.bones) - len(created)

        # Toggle back to object mode to update armature data
        bpy.ops.object.mode_set(mode="OBJECT")
        for bone_xml, bone_name in created:
            set_bone_properties(bone_xml, armature_obj.data, bone_name)
            bone = armature_obj.data.bones[bone_name]

            if "SCALE_" in bone_xml.name:
                scale_bones_collection.assign(bone)
                bone.color.palette = 'THEME07'
            elif "PH_" in bone_xml.name:
                ph_bones_collection.assign(bone)
                bone.color.palette = 'THEME09'
            elif "MH_" in bone_xml.name:
                mh_bones_collection.assign(bone)
                bone.color.palette = 'THEME11'
            elif is_extra:
                extra_skel_bones_collection.assign(bone)
                bone.color.palette = 'THEME04'
            elif is_skel_drawable:
                ydd_bones_collection.assign(bone)
                bone.color.palette = 'THEME01'
            else:
                yft_bones_collection.assign(bone)
                bone.color.palette = 'THEME03'

    if shared:
        logger.info(
            f"RDR2: {shared} bones were already present from another drawable's skeleton and "
            f"were shared rather than duplicated.")

    bpy.ops.object.mode_set(mode="OBJECT")
    return armature_obj



# def create_merged_extra_armature(name: str, drawable_skel, skel_yft):
#     def get_bone_index_by_tag(tag, bones):
#             bone_by_tag = None

#             for bone in bones:
#                 bone_tag = bone.bone_properties.tag
#                 if bone_tag == tag:
#                     bone_by_tag = bone.name
#                     break
#             if bone_by_tag is None:
#                 raise Exception(f"Unable to find bone with tag {tag} to get bone index")
#             return bones.keys().index(bone_by_tag)
    
#     def _create_bpy_bone(bone_xml, armature: bpy.types.Armature, all_bone_xmls=None):
#         # bpy.context.view_layer.objects.active = armature
#         # print("Starting bone creation:", bone_xml.name)
#         edit_bone = armature.edit_bones.get(bone_xml.name)
#         if edit_bone is None:
#             edit_bone = armature.edit_bones.new(bone_xml.name)
#         if bone_xml.parent_index != -1:
#             if bone_xml.extra_skel_bone and not bone_xml.root:
#                 tag = None
#                 for this_bone in all_bone_xmls:
#                     if this_bone.index == bone_xml.parent_index:
#                         tag = this_bone.tag
#                         break
#                 # print("Parent index find",bone_xml.name, tag, all_bone_xmls[bone_xml.parent_index].tag)
#                 index = get_bone_index_by_tag(tag, armature.bones)
#                 # print("Parent index bone relative to this armature is", index)
#                 edit_bone.parent = armature.edit_bones[index]
#             else:
#                 edit_bone.parent = armature.edit_bones[bone_xml.parent_index]

#         # https://github.com/LendoK/Blender_GTA_V_model_importer/blob/master/importer.py
#         mat_rot = bone_xml.rotation.to_matrix().to_4x4()
#         mat_loc = Matrix.Translation(bone_xml.translation)
#         mat_sca = Matrix.Scale(1, 4, bone_xml.scale)            

#         edit_bone.head = (0, 0, 0)
#         edit_bone.tail = (0, 0.05, 0)
#         # if bone_xml.extra_skel_bone:
#         #     edit_bone.matrix = mat_loc @ mat_rot @ mat_sca
#         #     # edit_bone.matrix.invert()
#         # else:
#         edit_bone.matrix = mat_loc @ mat_rot @ mat_sca

#         if edit_bone.parent is not None:
#             edit_bone.matrix = edit_bone.parent.matrix @ edit_bone.matrix

#         return bone_xml.name

    
#     def _create_skel(drawable_skel, extra_skel, skel_yft, armature_obj: bpy.types.Object):
#         bpy.context.view_layer.objects.active = armature_obj
#         # bones = []
#         # for bone in drawable_skel:
#         #     bones.append(bone)
        
#         # for bone in skel_yft:
#         #     bones.append(bone)
        
#         # print("Bones before adding extra:", len(bones))
#         # print("Bones in extraskel:", len(bones))
        
#         # for skel in extra_skel:
#         #     first_bone = True
#         #     for bone in skel.bones:
#         #         if first_bone:
#         #             bone.parent_index = get_bone_by_tag(extra_skel.parent_bone_tag, )
#         #         setattr(bone, "extra_skel_bone", True)
#         #         bones.append(bone)

#         # print("Bones after adding extra:", len(bones), skel_yft[0], skel_yft[0].extra_skel_bone)
#         ydd_bones_collection = armature_obj.data.collections.new('ydd_bones')
#         yft_bones_collection = armature_obj.data.collections.new('yft_bones')
#         ydd_extra_bones_collection = armature_obj.data.collections.new('ydd_extra_bones')
        
#         bpy.ops.object.mode_set(mode="EDIT")

#         for bone_xml in skel_yft:
#             _create_bpy_bone(bone_xml, armature_obj.data)

#         bpy.ops.object.mode_set(mode="OBJECT")

#         for bone_xml in skel_yft:
#             set_bone_properties(bone_xml, armature_obj.data)
#         for bone in armature_obj.pose.bones:
#             yft_bones_collection.assign(bone)
#             bone.color.palette = 'THEME01'


#         bpy.ops.object.mode_set(mode="EDIT")

#         for bone_xml in drawable_skel:
#             _create_bpy_bone(bone_xml, armature_obj.data)

#         bpy.ops.object.mode_set(mode="OBJECT")

#         for bone_xml in drawable_skel:
#             set_bone_properties(bone_xml, armature_obj.data)
#         for bone in armature_obj.data.bones:
#             if bone.collections.get('yft_bones') is None:
#                 ydd_bones_collection.assign(armature_obj.pose.bones[bone.name])
#                 bone.color.palette = 'THEME07'
        
#         # Set back edit mode and create extraskeleton bones so that we can get existing bones
#         bpy.ops.object.mode_set(mode="EDIT")
#         # print("Starting extra bone creation")
#         extra_bone_names = []
#         for skel in extra_skel:
#             index = get_bone_index_by_tag(skel.parent_bone_tag, armature_obj.data.bones)
#             # print(f"Parent bone index for armature {skel} is {index}")
#             skel.bones[0].parent_index = index
#             setattr(skel.bones[0], "root", True)
#             for bone_xml in skel.bones:
#                 extra_bone_names.append(bone_xml.name)
#                 setattr(bone_xml, "extra_skel_bone", True)
#                 _create_bpy_bone(bone_xml, armature_obj.data, skel.bones)
#                 bpy.ops.object.mode_set(mode="OBJECT")
#                 set_bone_properties(bone_xml, armature_obj.data)
#                 bpy.ops.object.mode_set(mode="EDIT")

#         bpy.ops.object.mode_set(mode="OBJECT")

#         # for bone_xml in drawable_skel:
#         #     set_bone_properties(bone_xml, armature_obj.data)
#         for bone in armature_obj.data.bones:
#             if bone.name in extra_bone_names:
#                 ydd_extra_bones_collection.assign(armature_obj.pose.bones[bone.name])
#                 bone.color.palette = 'THEME12'

#         return armature_obj

#     armature = bpy.data.armatures.new(f"{name}.skel")
#     dict_obj = create_blender_object(
#         SollumType.DRAWABLE_DICTIONARY, name, armature, SollumzGame.RDR)
#     # print("Extradebug", drawable_skel.extra_skeletons, dir(drawable_skel.extra_skeletons))
#     _create_skel(drawable_skel.skeleton.bones, drawable_skel.extra_skeletons, skel_yft.bones, dict_obj)

#     if current_game() == SollumzGame.GTA:
#         rot_limits = skel_yft.drawable.joints.rotation_limits
#         if rot_limits:
#             apply_rotation_limits(rot_limits, dict_obj)

#     return dict_obj



def _rdr2_cloth_vertex_weights_from_sim(drawable_obj: Object, cloth, armature_obj: Object = None) -> bool:
    """Give the drawable's cloth-driven vertices the bone weights the cloth really follows.

    Cloth-driven vertices store a cloth binding in their blend data (255, then three sim
    vertex numbers), which geometry import can only read as bone slots -- so they came in
    weighted to whatever bones those numbers happened to hit (an elbow on a coat tail).
    The yld skins every sim vertex to bones (Controller/BoneWeightsInds), so each cloth
    vertex is given the blend of its three sim vertices' bone weights instead. Posing in
    Blender then moves the cloth parts with the right bones.

    Display/posing only: the cloth binding captured at import is what gets exported, and
    the weights fingerprint is retaken here so this does not count as a weight edit.
    Returns False when the yld has no usable skinning (the old naming is used then).
    """
    from ..ydr.rdr_cloth_binding import sim_bone_skinning, cloth_vertex_bone_weights, join_sim_indices
    from ..ydr.vertex_buffer_builder import rdr_stored_non_bone_vertex_mask
    from ..tools.meshhelper import STORED_WEIGHTS_SIGNATURE_PROP, vertex_weights_signature
    from ..sollumz_properties import LODLevel

    skin = sim_bone_skinning(getattr(cloth.controller, "_xml_element", None))
    if skin is None:
        return False
    tags, sim_weights, sim_indices = skin

    mesh_objs = [obj for obj in drawable_obj.children_recursive if obj.type == "MESH"]
    if armature_obj is None or armature_obj.type != "ARMATURE":
        armature_obj = next((arm for arm in (obj.find_armature() for obj in mesh_objs) if arm), None)
    bone_name_by_tag = {b.bone_properties.tag: b.name for b in armature_obj.data.bones} if armature_obj else {}

    def lod_key(lod_level):
        return str(lod_level).split(".")[-1].lower()

    changed = 0
    for obj in mesh_objs:
        lods = obj.sz_lods
        targets = []
        for lod_level in LODLevel:
            mesh = lods.get_lod(lod_level).mesh
            if mesh is None:
                continue
            key = lod_key(lod_level)
            num_verts = len(mesh.vertices)
            mask = rdr_stored_non_bone_vertex_mask(obj, key, num_verts)
            if mask is None:
                continue
            blend_i = np.array(list(obj[f"sz_orig_blend_indices_{key}"]), dtype=np.int64).reshape((num_verts, 4))
            blend_i2 = obj.get(f"sz_orig_blend_indices2_{key}", None)
            if blend_i2 is not None and len(blend_i2) == num_verts * 4:
                blend_i = join_sim_indices(blend_i, np.array(list(blend_i2), dtype=np.int64))
            blend_w = np.array(list(obj[f"sz_orig_blend_weights_{key}"]), dtype=np.float64).reshape((num_verts, 4))
            weights, valid = cloth_vertex_bone_weights(blend_i[mask], blend_w[mask], sim_weights, sim_indices, len(tags))
            verts = np.nonzero(mask)[0][valid]
            if len(verts):
                targets.append((lod_level, verts, weights[valid]))
        if not targets:
            continue

        # Each LOD is its own mesh with its own vertex group list (Blender keeps vertex
        # group names on the mesh), so everything below is done per LOD, with it active.
        current_lod = lods.active_lod_level
        for lod_level, verts, weights in targets:
            lods.active_lod_level = lod_level
            vert_list = verts.tolist()
            for vgroup in obj.vertex_groups:
                vgroup.remove(vert_list)
            for bone, tag in enumerate(tags):
                column = weights[:, bone]
                used = np.nonzero(column > 0)[0]
                if not len(used):
                    continue
                name = bone_name_by_tag.get(tag, f"BONE.#{tag}")
                vgroup = obj.vertex_groups.get(name) or obj.vertex_groups.new(name=name)
                for k in used:
                    vgroup.add([vert_list[k]], float(column[k]), "REPLACE")
            changed += len(vert_list)

            # Groups only the misread cloth data used are empty now.
            used_groups = {g.group for vert in obj.data.vertices for g in vert.groups}
            for vgroup in [g for g in obj.vertex_groups if g.index not in used_groups]:
                obj.vertex_groups.remove(vgroup)

            # This must not read as a weight edit at export: retake the fingerprint.
            prop = f"{STORED_WEIGHTS_SIGNATURE_PROP}_{lod_key(lod_level)}"
            if obj.get(prop):
                obj[prop] = vertex_weights_signature(obj.data)
        lods.active_lod_level = current_lod

    if changed:
        logger.info(f"RDR2 cloth: weighted {changed} cloth-driven vertices of '{drawable_obj.name}' "
                    f"to the bones of '{cloth.name}'")
    return True


def _rdr2_resolve_cloth_bones(drawable_obj: Object, cloth, armature_obj: Object = None):
    """Name the drawable's cloth vertex groups after the bone that drives them.

    Cloth-driven vertices are weighted to blend indices past the end of the model's
    BoneMapping table; those indices are cloth simulation vertex indices. Vertex groups
    are created during geometry import, before the yld has been matched to the drawable,
    so at that point they can only be named UNKNOWN_BONE.N. The yld's
    BridgeSimGfx/Unknown1A0 lists the skeleton bone tag driving each cloth vertex, so
    once the cloth is in hand they can be renamed to CLOTH_<bone>.N.

    The cloth vertex index stays in the name on purpose — many cloth vertices share one
    bone tag, so naming by bone alone would merge distinct vertex groups and corrupt the
    blend indices written on export. This is cosmetic only; the exporter reads the same
    trailing index from either name form.
    """
    from ..ydr.vertex_buffer_builder import VGROUP_CLOTH_RAW_PREFIX, VGROUP_CLOTH_NAMED_PREFIX

    bone_tags = getattr(cloth.controller, "bone_tags", None)
    if not bone_tags:
        return

    mesh_objs = [obj for obj in drawable_obj.children_recursive if obj.type == "MESH"]
    if not mesh_objs:
        return

    if armature_obj is None or armature_obj.type != "ARMATURE":
        armature_obj = next((arm for arm in (obj.find_armature() for obj in mesh_objs) if arm), None)
    if armature_obj is None:
        return

    bone_name_by_tag = {b.bone_properties.tag: b.name for b in armature_obj.data.bones}

    renamed = 0
    for obj in mesh_objs:
        for vgroup in obj.vertex_groups:
            if not vgroup.name.startswith(VGROUP_CLOTH_RAW_PREFIX):
                continue

            index_str = vgroup.name[len(VGROUP_CLOTH_RAW_PREFIX):]
            if not index_str.isdecimal():
                continue

            cloth_vert = int(index_str)
            if cloth_vert >= len(bone_tags):
                continue

            tag = bone_tags[cloth_vert]
            bone_name = bone_name_by_tag.get(tag, f"BONE#{tag}")
            vgroup.name = f"{VGROUP_CLOTH_NAMED_PREFIX}{bone_name}.{cloth_vert}"
            renamed += 1

    if renamed:
        logger.info(
            f"RDR2 cloth: named {renamed} cloth vertex groups on '{drawable_obj.name}' from '{cloth.name}'")


def _create_rdr2_cloth_sim_mesh(drawable_obj: Object, cloth, armature_obj: Object):
    """Create a Blender mesh object from the RDR2 VerletCloth1 simulation mesh.
    This allows the user to edit cloth sim vertex positions in Blender.
    The mesh is parented to drawable_obj and tagged with a custom property
    so the exporter knows to write it back into the yld.
    """
    import bpy
    from xml.etree import ElementTree as ET
    from ..cwxml.cloth import RDR2VerletClothMesh

    # Find the Controller element in the cloth xml
    controller = cloth.controller
    # We need the raw XML element — access it via cloth's stored data
    # The RDR2CharacterClothController stores its raw element
    if not hasattr(controller, '_xml_element') or controller._xml_element is None:
        return None

    mesh_data = RDR2VerletClothMesh.from_controller_xml(controller._xml_element)
    if mesh_data is None or not mesh_data.vertices:
        return None

    # Build vertex positions
    verts = [(v.x, v.y, v.z) for v in mesh_data.vertices]

    # Build edges from constraints
    edges = [(c.v0, c.v1) for c in mesh_data.constraints]

    # Build faces from triangle indices
    tris = mesh_data.triangle_indices
    faces = [(tris[i*3], tris[i*3+1], tris[i*3+2]) for i in range(len(tris)//3)
             if len({tris[i*3], tris[i*3+1], tris[i*3+2]}) == 3]

    mesh_name = f"{cloth.name}_cloth_sim"
    bpy_mesh = bpy.data.meshes.new(mesh_name)
    bpy_mesh.from_pydata(verts, [], faces)
    bpy_mesh.validate()

    sim_obj = bpy.data.objects.new(mesh_name, bpy_mesh)
    bpy.context.scene.collection.objects.link(sim_obj)
    # Do NOT parent to armature — parenting causes Edit Mode issues.
    # The exporter finds this object by the sz_rdr_cloth_sim custom property.

    # Tag so exporter knows this is a cloth sim mesh
    sim_obj["sz_rdr_cloth_sim"] = True
    sim_obj["sz_rdr_cloth_name"] = cloth.name
    # Which drawable this cloth drives (an object reference, so it survives renaming).
    sim_obj["sz_rdr_cloth_drawable"] = drawable_obj
    # Store the yld source path so exporter knows which file to update
    yld_source = getattr(cloth, '_yld_source_path', None)
    logger.info(f"RDR2 cloth sim: _yld_source_path = {yld_source}")
    if yld_source:
        sim_obj["sz_cloth_yld_path"] = yld_source

        # Keep a copy of the whole source yld in the .blend. Export patches the edited
        # positions into the original XML and leaves every field it does not understand
        # untouched, so it needs the real source document -- which previously meant the
        # file had to still be sitting at that exact path at export time. Embedding it
        # makes the scene self-contained: the yld still exports after the source is moved,
        # renamed, or the .blend is handed to someone else.
        try:
            with open(yld_source, "r", encoding="utf-8") as yld_file:
                sim_obj["sz_cloth_yld_source"] = yld_file.read()
        except Exception as e:
            logger.warning(
                f"RDR2 cloth sim: could not embed yld source for '{cloth.name}' ({e}). "
                f"Export will fall back to reading '{yld_source}' from disk."
            )
    else:
        logger.warning(f"RDR2 cloth sim: no _yld_source_path on cloth item '{cloth.name}'")

    # Store vert flags for round-trip
    unkc_vals = [v.unkc for v in mesh_data.vertices]
    unke_vals = [v.unke for v in mesh_data.vertices]
    sim_obj["sz_cloth_unkc"] = unkc_vals
    sim_obj["sz_cloth_unke"] = unke_vals

    # Store constraint data (indices + stiffness + optional fields) for round-trip
    # Format: [v0, v1, stiffness, unk08_or_-1, unk0c_or_-1] per constraint
    def pack_constraints(constraints):
        packed = []
        for c in constraints:
            packed.extend([c.v0, c.v1,
                          c.stiffness,
                          c.unk08 if c.unk08 is not None else -1.0,
                          c.unk0c if c.unk0c is not None else -1.0])
        return packed

    sim_obj["sz_cloth_constraints"] = pack_constraints(mesh_data.constraints)
    sim_obj["sz_cloth_constraints2"] = pack_constraints(mesh_data.constraints2)
    sim_obj["sz_cloth_tri_indices"] = mesh_data.triangle_indices

    # The item keeps its own copy of the simulation mesh, so its cloth can still be bound
    # on export after this object was deleted from the scene.
    try:
        from ..ydr.rdr_cloth_binding import (
            CLOTH_DRIVEN_ATTR, SAVED_SIM_TRIS_PROP, SAVED_SIM_VERTS_PROP,
        )
        sim_tris = [i for face in faces for i in face]
        sim_verts = [float(x) for v in verts for x in v]
        for child in drawable_obj.children_recursive:
            if child.type == "MESH" and child.data.attributes.get(CLOTH_DRIVEN_ATTR) is not None:
                child[SAVED_SIM_VERTS_PROP] = sim_verts
                child[SAVED_SIM_TRIS_PROP] = sim_tris
    except Exception as e:
        logger.warning(f"RDR2 cloth sim: could not keep a copy of '{mesh_name}' on the item ({e})")

    # The simulation's pinning and bone skinning as vertex groups: visible, editable, and what a
    # new proxy mesh takes over (ydr/rdr_cloth_sim_build.py).
    try:
        from ..ydr.rdr_cloth_sim_build import add_sim_vertex_groups
        add_sim_vertex_groups(sim_obj, controller._xml_element, armature_obj)
        from ..ydr.rdr_cloth_values import ensure_point_values
        ensure_point_values(sim_obj)          # pin radius, weight and inflation of every point
    except Exception as e:
        logger.warning(f"RDR2 cloth sim: could not add the pinning/skinning vertex groups to '{mesh_name}' ({e})")

    # Make it semi-transparent and a different color so it's visually distinct
    sim_obj.display_type = 'WIRE'

    logger.info(f"RDR2 cloth sim mesh: created '{mesh_name}' with {len(verts)} verts, {len(faces)} faces")
    return sim_obj

def create_ydd_obj(ydd_xml: DrawableDictionary, filepath: str, yld_xml: Optional[ClothDictionary], external_skel: Optional[Fragment]):
    name = get_filename(filepath)
    if external_skel is not None:
        dict_obj = create_armature_parent(name, external_skel, current_game())
    else:
        dict_obj = create_empty_object(SollumType.DRAWABLE_DICTIONARY, name, current_game())

    ydd_xml_list = ydd_xml
    if current_game() == SollumzGame.RDR:
        ydd_xml_list = ydd_xml.drawables

    ydd_skel = find_first_skel(ydd_xml_list)

    for drawable_xml in ydd_xml_list:
        external_armature = None
        external_bones = None
        if external_skel is not None:
            if not drawable_xml.skeleton.bones:
                external_bones = external_skel.drawable.skeleton.bones

            if not drawable_xml.skeleton.bones:
                external_armature = dict_obj
        else:
            if not drawable_xml.skeleton.bones and ydd_skel is not None:
                external_bones = ydd_skel.bones

        drawable_obj = create_drawable_obj(
            drawable_xml,
            filepath,
            external_armature=external_armature,
            external_bones=external_bones,
            name=drawable_xml.hash,
            game=current_game(),
        )
        drawable_obj.parent = dict_obj

        # Stash skeleton XML for export round-trip (no source file needed)
        if current_game() == SollumzGame.RDR:
            from .yddexport import _RDR2_SKEL_PROP, _RDR2_XSKEL_PROP
            from xml.etree import ElementTree as ET
            if drawable_xml.skeleton is not None and drawable_xml.skeleton.bones:
                try:
                    drawable_obj[_RDR2_SKEL_PROP] = ET.tostring(drawable_xml.skeleton.to_xml(), encoding="unicode")
                except Exception as e:
                    print(f"[SollumzRDR2] Could not stash skeleton: {e}")
            if hasattr(drawable_xml, 'extra_skeletons') and drawable_xml.extra_skeletons:
                try:
                    root = ET.Element("ExtraSkeletons")
                    for item in drawable_xml.extra_skeletons:
                        root.append(item.to_xml())
                    drawable_obj[_RDR2_XSKEL_PROP] = ET.tostring(root, encoding="unicode")
                except Exception as e:
                    print(f"[SollumzRDR2] Could not stash extra_skeletons: {e}")

        if yld_xml is not None:
            from ..cwxml.cloth import RDR2ClothDictionary
            if isinstance(yld_xml, RDR2ClothDictionary):
                cloth = next((c for c in yld_xml if c.name == drawable_xml.name or c.name == drawable_xml.hash), None)
                if cloth is not None:
                    _create_rdr2_cloth_sim_mesh(drawable_obj, cloth, external_armature)
                    if not _rdr2_cloth_vertex_weights_from_sim(drawable_obj, cloth, external_armature):
                        _rdr2_resolve_cloth_bones(drawable_obj, cloth, external_armature)
            else:
                # GTA: full cloth mesh creation
                cloth = next((c for c in yld_xml if c.name == drawable_xml.name), None)
                if cloth is not None:
                    cloth_obj = create_character_cloth_mesh(cloth, drawable_obj, drawable_xml.skeleton.bones or external_bones)
                    bounds_obj = create_character_cloth_bounds(cloth, external_armature or drawable_obj, drawable_xml.skeleton.bones or external_bones)
                    bounds_obj.parent = cloth_obj
                    cloth_obj.parent = drawable_obj

    return dict_obj


def create_armature_parent(name: str, skel_yft: Fragment, game: SollumzGame = SollumzGame.GTA):
    armature = bpy.data.armatures.new(f"{name}.skel")
    dict_obj = create_blender_object(SollumType.DRAWABLE_DICTIONARY, name, armature, game)

    create_drawable_skel(skel_yft.drawable.skeleton, dict_obj)

    if current_game() == SollumzGame.GTA:
        rot_limits = skel_yft.drawable.joints.rotation_limits
        if rot_limits:
            apply_rotation_limits(rot_limits, dict_obj)

    return dict_obj


def create_extra_skeleton_armature(name: str, extra_skel):
    armature = bpy.data.armatures.new(f"{name}.skel")
    dict_obj = create_blender_object(
        SollumType.DRAWABLE_DICTIONARY, name, armature, SollumzGame.RDR)
    
    bpy.context.view_layer.objects.active = dict_obj
    bpy.ops.object.mode_set(mode="EDIT")
    
    for bone_xml in extra_skel.bones:
        create_bpy_bone(bone_xml, dict_obj.data)

    bpy.ops.object.mode_set(mode="OBJECT")

    for bone_xml in extra_skel.bones:
        set_bone_properties(bone_xml, dict_obj.data)

    return dict_obj


def find_first_skel(ydd_xml: DrawableDictionary) -> Optional[Skeleton]:
    """Find first skeleton in ``ydd_xml``"""
    for drawable_xml in ydd_xml:
        if drawable_xml.skeleton.bones:
            return drawable_xml.skeleton



def _find_yld_files_in_folder(ydd_filepath: str):
    """Scan the same folder as the ydd for any .yld.xml files.
    Used for drawable merges where the yld is named after a drawable inside
    the merge rather than the merge itself.
    Returns a combined cloth dictionary, or None if no yld files found.
    """
    from ..cwxml.cloth import RDR2ClothDictionary
    import xml.etree.ElementTree as ET_peek
    ydd_dir = os.path.dirname(ydd_filepath)
    ydd_name = get_filename(ydd_filepath)

    combined = None
    try:
        yld_files = [f for f in os.listdir(ydd_dir) if f.endswith(".yld.xml")]
    except Exception as e:
        logger.warning(f"Could not list directory {ydd_dir}: {e}")
        return None

    for fname in yld_files:
        # Skip the merge's own yld (already checked, doesn't exist)
        if fname == f"{ydd_name}.yld.xml":
            continue
        candidate = os.path.join(ydd_dir, fname)
        try:
            # Peek at root tag without fully parsing the file
            root_tag = None
            for event, elem in ET_peek.iterparse(candidate, events=('start',)):
                root_tag = elem.tag
                break
            if root_tag != "RDR2ClothDictionary":
                continue

            loaded = RDR2ClothDictionary.from_xml(ET_peek.parse(candidate).getroot())
            if len(loaded) == 0:
                continue
            logger.info(f"Found yld for merge: {candidate} ({len(loaded)} cloth items)")
            for item in loaded:
                item._yld_source_path = candidate
            if combined is None:
                combined = loaded
            else:
                for item in loaded:
                    combined.append(item)
        except Exception as e:
            logger.warning(f"Failed to load yld {candidate}: {e}")

    return combined


def make_yld_filepath(ydd_filepath: str) -> str:
    """Get the .yld.xml filepath at the provided ydd filepath."""
    ydd_dir = os.path.dirname(ydd_filepath)
    ydd_name = get_filename(ydd_filepath)

    path = os.path.join(ydd_dir, f"{ydd_name}.yld.xml")
    return path


def create_character_cloth_mesh(cloth: CharacterCloth, drawable_obj: Object, bones: list[Bone]) -> Object:
    controller = cloth.controller
    vertices = controller.vertices
    indices = controller.indices

    vertices = np.array(vertices)
    indices = np.array(indices).reshape((-1, 3))

    mesh = bpy.data.meshes.new(f"{cloth.name}.cloth")
    mesh.from_pydata(vertices, [], indices)
    obj = create_blender_object(SollumType.CHARACTER_CLOTH_MESH, f"{cloth.name}.cloth", mesh)

    pin_radius = controller.bridge.pin_radius_high
    weights = controller.bridge.vertex_weights_high
    inflation_scale = controller.bridge.inflation_scale_high
    mesh_to_cloth_map = np.array(controller.bridge.display_map_high)
    cloth_to_mesh_map = np.empty_like(mesh_to_cloth_map)
    cloth_to_mesh_map[mesh_to_cloth_map] = np.arange(len(mesh_to_cloth_map))
    pinned_vertices_count = controller.cloth_high.pinned_vertices_count
    vertices_count = len(controller.cloth_high.vertex_positions)

    has_pinned = pinned_vertices_count > 0
    has_pin_radius = len(pin_radius) > 0
    num_pin_radius_sets = len(pin_radius) // vertices_count
    has_weights = len(weights) > 0
    has_inflation_scale = len(inflation_scale) > 0

    char_cloth_props = drawable_obj.drawable_properties.char_cloth
    char_cloth_props.pin_radius_scale = controller.pin_radius_scale
    char_cloth_props.pin_radius_threshold = controller.pin_radius_threshold
    char_cloth_props.wind_scale = controller.wind_scale
    char_cloth_props.weight = controller.cloth_high.cloth_weight

    from ..ydr.cloth import ClothAttr, mesh_add_cloth_attribute

    if has_pinned:
        mesh_add_cloth_attribute(mesh, ClothAttr.PINNED)
    if has_pin_radius:
        mesh_add_cloth_attribute(mesh, ClothAttr.PIN_RADIUS)
        if num_pin_radius_sets > 4:
            logger.warning(f"Found {num_pin_radius_sets} pin radius sets, only up to 4 sets are supported!")
            num_pin_radius_sets = 4
        char_cloth_props.num_pin_radius_sets = num_pin_radius_sets
    if has_weights:
        mesh_add_cloth_attribute(mesh, ClothAttr.VERTEX_WEIGHT)
    if has_inflation_scale:
        mesh_add_cloth_attribute(mesh, ClothAttr.INFLATION_SCALE)

    for mesh_vert_index, cloth_vert_index in enumerate(mesh_to_cloth_map):
        mesh_vert_index = cloth_vert_index # NOTE: in character cloths both are the same?

        if has_pinned:
            pinned = cloth_vert_index < pinned_vertices_count
            mesh.attributes[ClothAttr.PINNED].data[mesh_vert_index].value = 1 if pinned else 0

        if has_pin_radius:
            pin_radii = [
                pin_radius[cloth_vert_index + (set_idx * vertices_count)]
                if set_idx < num_pin_radius_sets else 0.0
                for set_idx in range(4)
            ]
            mesh.attributes[ClothAttr.PIN_RADIUS].data[mesh_vert_index].color = pin_radii

        if has_weights:
            mesh.attributes[ClothAttr.VERTEX_WEIGHT].data[mesh_vert_index].value = weights[cloth_vert_index]

        if has_inflation_scale:
            mesh.attributes[ClothAttr.INFLATION_SCALE].data[mesh_vert_index].value = inflation_scale[cloth_vert_index]

    custom_edges = [e for e in (cloth.controller.cloth_high.custom_edges or []) if e.vertex0 != e.vertex1]
    if custom_edges:
        next_edge = len(mesh.edges)
        mesh.edges.add(len(custom_edges))
        for custom_edge in custom_edges:
            v0 = custom_edge.vertex0
            v1 = custom_edge.vertex1
            mesh.edges[next_edge].vertices = v0, v1
            next_edge += 1


    def _create_group(bone_index: int):
        if bones and bone_index < len(bones):
            bone_name = bones[bone_index].name
        else:
            bone_name = f"UNKNOWN_BONE.{bone_index}"

        return obj.vertex_groups.new(name=bone_name)

    vertex_groups_by_bone_idx = {}
    for vert_idx, binding in enumerate(controller.bindings):
        for weight, idx in zip(binding.weights, binding.indices):
            if weight == 0.0:
                continue

            bone_idx = controller.bone_indices[idx]
            if bone_idx not in vertex_groups_by_bone_idx:
                vertex_groups_by_bone_idx[bone_idx] = _create_group(bone_idx)

            vgroup = vertex_groups_by_bone_idx[bone_idx]
            vgroup.add((vert_idx,), weight, "ADD")

    if cloth.poses:
        # TODO(cloth): export poses
        num_poses = len(cloth.poses) // 2 // vertices_count
        poses = np.array(cloth.poses)[::2,:3]
        obj.show_only_shape_key = True
        obj.shape_key_add(name="Basis")
        for pose_idx in range(num_poses):
            sk = obj.shape_key_add(name=f"Pose#{pose_idx+1}")
            sk.points.foreach_set("co", poses[pose_idx*vertices_count:(pose_idx+1)*vertices_count].ravel())
        mesh.shape_keys.use_relative = False


    return obj

def create_character_cloth_bounds(cloth: CharacterCloth, armature_obj: Object, bones: list[Bone]) -> Object:
    bounds_obj = create_bound_composite(cloth.bounds)
    bounds_obj.name = f"{cloth.name}.cloth.bounds"

    for bound_obj, bone_id in zip(bounds_obj.children, cloth.bounds_bone_ids):
        bone_name = next((b.name for b in bones if b.tag == bone_id), None)
        assert bone_name is not None, "Cloth bound attached to non-existing bone."

        add_child_of_bone_constraint(bound_obj, armature_obj, bone_name)

    return bounds_obj

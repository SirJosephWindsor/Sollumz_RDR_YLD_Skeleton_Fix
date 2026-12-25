"""Transfer Weights: give a mesh the skinning of another one in one step.

Select the mesh to take the weights from first, then the mesh to give them to (active).
What it does, in order, on the active mesh (its active LOD):

1. removes all its vertex groups;
2. joins in a copy of the source mesh, which brings the source's vertex groups (in the
   source's order) and its UV maps and color attributes, then deletes the copy's vertices
   and the material slots the copy added -- the mesh is left with its own geometry and
   materials;
3. transfers the weights from the source, interpolated from the nearest source face;
4. cleans up: drops zero weights, keeps the 8 strongest bones per vertex (the most RDR2
   stores: BlendWeights and BlendWeights1; heads, clothing and merges use all 8), normalizes,
   and removes vertex groups nothing is weighted to, plus cloth simulation groups (cloth
   vertices are driven by the .yld, not by bones).

The weights the mesh was imported with are forgotten, so export writes the new ones: its
stored blend data and cloth binding for that LOD are removed. If the mesh has no armature
modifier, it gets the source's armature. If it has one built from another skeleton (an item
of Dutch's given the weights of one of Arthur's), the bones the weights need and that
armature lacks (SCALE_Spine0, SCALE_Pelvis...) are copied over from the source's armature,
with their tags and flags, so they export as the same bones.
"""

import bmesh
import bpy
from bpy.props import EnumProperty
from bpy.types import Operator

from .. import logger
from ..sollumz_properties import LODLevel, SOLLUMZ_UI_NAMES
from ..tools.meshhelper import STORED_WEIGHTS_SIGNATURE_PROP

MAX_BONES_PER_VERTEX = 8
INTERNAL_ATTR_PREFIXES = ("sz_", "_sz_")
CLOTH_GROUP_PREFIXES = ("UNKNOWN_BONE.", "CLOTH_")


def _lod_key(obj) -> str:
    """The key the importer and exporter store per-LOD data under ('high', 'medium', ...)."""
    lods = getattr(obj, "sz_lods", None)
    level = LODLevel(lods.active_lod_level) if lods is not None else LODLevel.HIGH
    return str(level).split(".")[-1].lower()


def _forget_imported_weights(obj) -> list[str]:
    """Remove what makes export write the weights the mesh was imported with."""
    key = _lod_key(obj)
    removed = []
    for prop in (f"sz_orig_blend_weights_{key}", f"sz_orig_blend_indices_{key}",
                 f"sz_orig_blend_weights2_{key}", f"sz_orig_blend_indices2_{key}",
                 f"{STORED_WEIGHTS_SIGNATURE_PROP}_{key}", f"sz_rdr_bone_mapping_{key}"):
        if prop in obj:
            del obj[prop]
            removed.append(prop)
    mesh = obj.data
    for name in [a.name for a in mesh.attributes if a.name.startswith("sz_cloth_")]:
        mesh.attributes.remove(mesh.attributes[name])
        removed.append(name)
    return removed


def _armature_of(obj):
    return next((m.object for m in obj.modifiers if m.type == "ARMATURE" and m.object is not None), None)


def _missing_bones(source_arm, target_arm, names) -> list[str]:
    """The source armature's bones the target armature needs for these vertex groups, with
    any missing parents, parents first."""
    have = set(target_arm.data.bones.keys())
    src_bones = source_arm.data.bones
    needed = []
    for name in names:
        bone = src_bones.get(name)
        chain = []
        while bone is not None and bone.name not in have and bone.name not in needed:
            chain.append(bone.name)
            bone = bone.parent
        needed.extend(reversed(chain))
    return sorted(dict.fromkeys(needed), key=lambda n: len(src_bones[n].parent_recursive))


def _copy_bones(source_arm, target_arm, names: list[str]):
    """Copy bones from one armature to another: same place, parent, tag and flags."""
    view_layer = bpy.context.view_layer
    hidden, hidden_viewport, active = target_arm.hide_get(), target_arm.hide_viewport, view_layer.objects.active
    target_arm.hide_viewport = False
    target_arm.hide_set(False)
    view_layer.objects.active = target_arm
    to_target = target_arm.matrix_world.inverted() @ source_arm.matrix_world
    src_bones = source_arm.data.bones
    try:
        bpy.ops.object.mode_set(mode="EDIT")
        edit_bones = target_arm.data.edit_bones
        for name in names:
            src = src_bones[name]
            eb = edit_bones.new(name)
            eb.head = (0.0, 0.0, 0.0)
            eb.tail = (0.0, max(src.length, 0.001), 0.0)
            eb.matrix = to_target @ src.matrix_local
            if src.parent is not None:
                eb.parent = edit_bones.get(src.parent.name)
        bpy.ops.object.mode_set(mode="OBJECT")
        for name in names:
            src, dst = src_bones[name], target_arm.data.bones[name]
            dst.bone_properties.tag = src.bone_properties.tag
            dst.bone_properties.flags.clear()
            for flag in src.bone_properties.flags:
                dst.bone_properties.flags.add().name = flag.name
            for collection in src.collections:
                dst_collection = target_arm.data.collections.get(collection.name)
                if dst_collection is not None:
                    dst_collection.assign(dst)
    finally:
        if bpy.context.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")
        target_arm.hide_set(hidden)
        target_arm.hide_viewport = hidden_viewport
        view_layer.objects.active = active


def _limit_and_normalize(obj, most: int):
    """Keep each vertex's strongest weights and make them add up to one. (Blender's own Limit
    Total leaves the vertices as they are right after a weight transfer.)"""
    for vertex in obj.data.vertices:
        weights = sorted(((g.weight, g.group) for g in vertex.groups), reverse=True)
        for _, group in weights[most:]:
            obj.vertex_groups[group].remove([vertex.index])
        total = sum(w for w, _ in weights[:most])
        if total > 0:
            for weight, group in weights[:most]:
                obj.vertex_groups[group].add([vertex.index], weight / total, "REPLACE")


def transfer_weights(source, target) -> dict:
    mesh = target.data
    if mesh.users > 1:
        raise RuntimeError(f"'{target.name}' shares its mesh with other objects; make it single user first")

    old_verts = len(mesh.vertices)
    old_slots = len(target.material_slots)
    old_attrs = {a.name for a in mesh.attributes}
    had_cloth = mesh.attributes.get("sz_cloth_driven") is not None

    # 1. no vertex groups of its own
    target.vertex_groups.clear()

    # 2. join a copy of the source, keep only the target's own geometry and materials
    copy = source.copy()
    copy.data = source.data.copy()
    copy.modifiers.clear()
    for collection in target.users_collection:
        collection.objects.link(copy)
    with bpy.context.temp_override(active_object=target, object=target,
                                   selected_objects=[target, copy], selected_editable_objects=[target, copy]):
        bpy.ops.object.join()

    bm = bmesh.new()
    bm.from_mesh(mesh)
    bm.verts.ensure_lookup_table()
    bmesh.ops.delete(bm, geom=[v for v in bm.verts[old_verts:]], context="VERTS")
    bm.to_mesh(mesh)
    bm.free()
    while len(mesh.materials) > old_slots:
        mesh.materials.pop(index=len(mesh.materials) - 1)
    for name in [a.name for a in mesh.attributes
                 if a.name not in old_attrs and a.name.startswith(INTERNAL_ATTR_PREFIXES)]:
        mesh.attributes.remove(mesh.attributes[name])
    mesh.update()

    # 3. the weights, from the nearest source face
    with bpy.context.temp_override(active_object=source, object=source,
                                   selected_objects=[source, target], selected_editable_objects=[source, target]):
        bpy.ops.object.data_transfer(use_reverse_transfer=False, data_type="VGROUP_WEIGHTS",
                                     vert_mapping="POLYINTERP_NEAREST", use_object_transform=True,
                                     layers_select_src="ALL", layers_select_dst="NAME", mix_mode="REPLACE")

    # 4. clean up
    for name in [g.name for g in target.vertex_groups if g.name.startswith(CLOTH_GROUP_PREFIXES)]:
        target.vertex_groups.remove(target.vertex_groups[name])
    with bpy.context.temp_override(active_object=target, object=target,
                                   selected_objects=[target], selected_editable_objects=[target]):
        if target.vertex_groups:
            bpy.ops.object.vertex_group_clean(group_select_mode="ALL", limit=0.0, keep_single=False)
    _limit_and_normalize(target, MAX_BONES_PER_VERTEX)
    used = {g.group for v in mesh.vertices for g in v.groups if g.weight > 0.0}
    unused = [g.name for g in target.vertex_groups if g.index not in used]
    for name in unused:
        target.vertex_groups.remove(target.vertex_groups[name])
    unweighted = sum(1 for v in mesh.vertices if not any(g.weight > 0.0 for g in v.groups))

    removed = _forget_imported_weights(target)

    armature_added = None
    if _armature_of(target) is None and _armature_of(source) is not None:
        modifier = target.modifiers.new("Armature", "ARMATURE")
        modifier.object = armature_added = _armature_of(source)

    bones_added = []
    source_arm, target_arm = _armature_of(source), _armature_of(target)
    if source_arm is not None and target_arm is not None and source_arm != target_arm:
        bones_added = _missing_bones(source_arm, target_arm,
                                     [g.name for g in target.vertex_groups if g.name not in target_arm.data.bones])
        if bones_added:
            _copy_bones(source_arm, target_arm, bones_added)

    return {"groups": len(target.vertex_groups), "removed_groups": len(unused), "unweighted": unweighted,
            "had_cloth": had_cloth, "forgot": bool(removed),
            "armature": armature_added.name if armature_added else None,
            "bones_added": bones_added, "target_armature": target_arm.name if target_arm else None}


class SOLLUMZ_OT_rdr_transfer_weights(Operator):
    bl_idname = "sollumz.rdr_transfer_weights"
    bl_label = "Transfer Weights"
    bl_description = ("Select the mesh to take the weights from, then the mesh to give them to (active). "
                      "Replaces the active mesh's vertex groups with the first mesh's, transfers the weights "
                      "from the nearest faces, keeps the active mesh's own geometry and materials, and removes "
                      "unused vertex groups. At most 8 bones per vertex, normalized")
    bl_options = {"REGISTER", "UNDO"}

    source_lod: EnumProperty(
        name="Source LOD",
        description=("Which LOD of the first mesh to take the weights from. A lower LOD often has the full bone "
                     "weights where the High LOD is driven by cloth (NPC hair: the Medium LOD)"),
        items=(
            ("ACTIVE", "Shown LOD", "The LOD the first mesh shows now"),
            (LODLevel.VERYHIGH, "Very High", ""),
            (LODLevel.HIGH, "High", ""),
            (LODLevel.MEDIUM, "Medium", ""),
            (LODLevel.LOW, "Low", ""),
            (LODLevel.VERYLOW, "Very Low", ""),
        ),
        default="ACTIVE",
    )

    @classmethod
    def poll(cls, context):
        target = context.active_object
        return (context.mode == "OBJECT" and target is not None and target.type == "MESH"
                and sum(1 for o in context.selected_objects if o.type == "MESH") == 2 and target.select_get())

    def execute(self, context):
        target = context.active_object
        source = next(o for o in context.selected_objects if o.type == "MESH" and o != target)

        lods = getattr(source, "sz_lods", None)
        shown_lod = lods.active_lod_level if lods is not None else None
        if self.source_lod != "ACTIVE":
            if lods is None or lods.get_lod(self.source_lod).mesh is None:
                self.report({"ERROR"}, f"Transfer Weights: '{source.name}' has no {SOLLUMZ_UI_NAMES.get(self.source_lod, self.source_lod)} "
                                       f"LOD mesh")
                return {"CANCELLED"}
            if shown_lod != self.source_lod:
                lods.active_lod_level = self.source_lod
        try:
            result = transfer_weights(source, target)
        except Exception as e:
            self.report({"ERROR"}, f"Transfer Weights: {e}")
            return {"CANCELLED"}
        finally:
            if lods is not None and lods.active_lod_level != shown_lod:
                lods.active_lod_level = shown_lod

        # leave the selection as the user had it
        source.select_set(True)
        target.select_set(True)
        context.view_layer.objects.active = target

        from_lod = "" if self.source_lod == "ACTIVE" else f" ({SOLLUMZ_UI_NAMES.get(self.source_lod, self.source_lod)} LOD)"
        msg = (f"'{target.name}' now has {result['groups']} vertex groups weighted from '{source.name}'"
               f"{from_lod} ({result['removed_groups']} unused removed)")
        if result["armature"]:
            msg += f"; added an armature modifier for '{result['armature']}'"
        if result["bones_added"]:
            msg += (f"; copied {len(result['bones_added'])} bones its armature '{result['target_armature']}' "
                    f"did not have from the source's ({', '.join(result['bones_added'])})")
        if result["had_cloth"]:
            msg += "; its cloth vertices are now skinned to bones (the .yld no longer drives them)"
        logger.info(msg)
        self.report({"INFO"}, msg)
        if result["unweighted"]:
            self.report({"WARNING"}, f"{result['unweighted']} vertices of '{target.name}' got no weights "
                                     f"(too far from '{source.name}'?)")
        return {"FINISHED"}

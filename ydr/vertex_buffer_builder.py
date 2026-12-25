from ..cwxml.drawable_RDR import VERT_ATTR_DTYPES
from ..sollumz_properties import SollumzGame, import_export_current_game as current_game, set_import_export_current_game
import bpy
import numpy as np
from numpy.typing import NDArray
from mathutils import Vector
from typing import Tuple, Optional
from enum import Enum, auto

from ..shared.geometry import tris_normals
from ..tools.meshhelper import (
    flip_uvs,
    get_mesh_used_colors_indices,
    get_mesh_used_texcoords_indices,
    get_color_attr_name,
    get_uv_map_name,
    get_stored_tangent_attr_names,
    vertex_weights_signature,
    STORED_TANGENT_ATTR_PREFIX,
    STORED_WEIGHTS_SIGNATURE_PROP,
)
from ..cwxml.drawable import VertexBuffer
from ..cwxml.cloth import CharacterCloth
from ..cwxml.shader import ShaderManager
from .cloth_char import (
    CLOTH_CHAR_VERTEX_GROUP_NAME,
    cloth_char_get_mesh_to_cloth_bindings,
)
from .cloth_diagnostics import (
    ClothDiagMeshMaterialError,
    cloth_export_context,
)

from .. import logger

# shaders whose second tangent was measured, against the game's files, to follow the second UV map
SECOND_TANGENT_SHADERS = ("standard_weapon", "standard_2lyr")
from .rdr_cloth_binding import (
    BINDING_ERROR_WARNING,
    CLOTH_BIND_ATTRS,
    CLOTH_DRIVEN_ATTR,
    EDIT_TOLERANCE,
    SAVED_SIM_TRIS_PROP,
    SAVED_SIM_VERTS_PROP,
    cloth_binding_checksum,
    MOVED_TOLERANCE,
    cloth_mask_from_original_positions,
    compute_cloth_bindings,
    cloth_sim_positions_and_tris,
    find_cloth_sim_for_drawable,
    mesh_point_neighbors,
    nearest_distances,
    original_cloth_state,
    reconstruct_bound_positions,
    record_morph_points,
    split_sim_indices,
)

VGROUP_INVALID_BONE_ID = -1
VGROUP_CLOTH_ID = -2
VGROUP_RAW_INDEX_BASE = 0x10000  # raw cloth bone index stored above normal tag range

# Cloth-driven vertex groups. Both forms end in ".N", where N is the cloth simulation
# vertex index. UNKNOWN_BONE.N is written by create_vertex_groups(), which runs before
# the yld is known; CLOTH_<bone>.N replaces it once the yld has been matched to the
# drawable (see _rdr2_resolve_cloth_bones in ydd/yddimport.py). Scenes imported before
# that renaming existed only have the first form, so both must stay readable here.
VGROUP_CLOTH_RAW_PREFIX = "UNKNOWN_BONE."
VGROUP_CLOTH_NAMED_PREFIX = "CLOTH_"


def try_get_bone_by_vgroup(obj: bpy.types.Object, armature_obj: bpy.types.Object | None) -> dict[int, int] | None:
    vgroups = obj.vertex_groups
    bones = armature_obj.data.bones if armature_obj is not None else None
    if not vgroups or not bones:
        return None

    bone_ind_by_name: dict[str, int] = {b.name: i for i, b in enumerate(bones)}

    bone_ind_by_vgroup: dict[int, int] = {}
    unknown_vgroups: list[str] = []
    for i, group in enumerate(vgroups):
        if group.name in bone_ind_by_name:
            bone_index = bone_ind_by_name[group.name]
        elif group.name == CLOTH_CHAR_VERTEX_GROUP_NAME:
            bone_index = VGROUP_CLOTH_ID
        else:
            unknown_vgroups.append(group.name)
            bone_index = 0  # map unknown vertex group to root bone
        bone_ind_by_vgroup[i] = bone_index

    if unknown_vgroups:
        unknown_vgroups_str = ", ".join(unknown_vgroups)
        logger.warning(
            f"Object '{obj.name}' has {len(unknown_vgroups)} unknown vertex groups! "
            "Make sure the following vertex groups exist as bones in the armature "
            f"'{armature_obj.name}': {unknown_vgroups_str}"
        )

    return bone_ind_by_vgroup


def try_get_bone_tag_by_vgroup(obj: bpy.types.Object, armature_obj: bpy.types.Object | None) -> dict[int, int] | None:
    vgroups = obj.vertex_groups
    bones = armature_obj.data.bones if armature_obj is not None else None
    if not vgroups or not bones:
        return None

    bone_tag_by_name: dict[str, int] = {b.name: b.bone_properties.tag for b in bones}
    unknown_vgroups: list[str] = []

    def _tag_for_vgroup(group_name: str) -> int:
        if (tag := bone_tag_by_name.get(group_name, None)) is None:
            tag = -1
            if group_name.startswith("BONE.#"):
                tag_str = group_name[6:]
                if tag_str.isdecimal():
                    tag = int(tag_str)
            elif group_name.startswith(VGROUP_CLOTH_RAW_PREFIX):
                # Cloth physics bone — store raw index as VGROUP_RAW_INDEX_BASE + N
                # so the exporter can write the raw index directly, bypassing bone_mapping
                raw_str = group_name[len(VGROUP_CLOTH_RAW_PREFIX):]
                if raw_str.isdecimal():
                    tag = VGROUP_RAW_INDEX_BASE + int(raw_str)
            elif group_name.startswith(VGROUP_CLOTH_NAMED_PREFIX):
                # Same cloth index, named after the bone driving it: "CLOTH_<bone>.N".
                # The bone name is only a label, so read N off the end.
                raw_str = group_name.rsplit(".", 1)[-1]
                if raw_str.isdecimal():
                    tag = VGROUP_RAW_INDEX_BASE + int(raw_str)

            if tag == -1:
                unknown_vgroups.append(group_name)
                tag = 0

        return tag

    bone_tag_by_vgroup = {
        i: _tag_for_vgroup(group.name) for i, group in enumerate(vgroups)
    }

    if unknown_vgroups:
        unknown_vgroups_str = ", ".join(unknown_vgroups)
        logger.warning(
            f"Object '{obj.name}' has {len(unknown_vgroups)} unknown vertex groups! "
            "Make sure the following vertex groups exist as bones in the armature "
            f"'{armature_obj.name}': {unknown_vgroups_str}"
        )

    return bone_tag_by_vgroup


def rdr_stored_weights_state(mesh, mesh_obj, lod_level: str) -> str:
    """Whether RDR2 export will write the blend data captured at import for this mesh.

    Returns "missing" (nothing usable was stored), "legacy" (stored, but imported before
    weight edits could be detected -- reused as-is), "match" (weights unchanged since
    import -- reused) or "edited" (weights changed -- rebuilt from the vertex groups).

    The blend index writer and the BoneMapping writer both decide from this, so they can
    never disagree about which slots the indices refer to.
    """
    if mesh_obj is None:
        return "missing"
    orig_w = mesh_obj.get(f"sz_orig_blend_weights_{lod_level}", None)
    orig_i = mesh_obj.get(f"sz_orig_blend_indices_{lod_level}", None)
    if orig_w is None or orig_i is None or len(orig_w) != len(mesh.vertices) * 4:
        return "missing"
    stored_signature = mesh_obj.get(f"{STORED_WEIGHTS_SIGNATURE_PROP}_{lod_level}", None)
    if not stored_signature:
        return "legacy"
    # Vertices added to or taken out of the cloth area: their imported blend data is wrong now.
    attr = mesh.attributes.get(CLOTH_DRIVEN_ATTR)
    if attr is not None and lod_level == "high":
        imported = rdr_stored_non_bone_vertex_mask(mesh_obj, lod_level, len(mesh.vertices))
        current = rdr_cloth_driven_vertex_mask(mesh, mesh_obj, lod_level)
        none = np.zeros(len(mesh.vertices), dtype=bool)
        if not np.array_equal(none if imported is None else imported, none if current is None else current):
            return "edited"
    return "match" if vertex_weights_signature(mesh) == stored_signature else "edited"


def rdr_stored_non_bone_vertex_mask(mesh_obj, lod_level: str, num_verts: int):
    """Vertices whose imported blend data is not bone skinning, or None if there are none.

    Cloth-driven vertices (and some hair) use the blend fields for other data: the first
    index is the 255 marker, the others are cloth sim vertex numbers, and the weights are
    cloth blend factors that do not add up to 255. Import still turns them into ordinary
    vertex groups, so once a mesh's weights are edited and rebuilt from its vertex groups,
    these vertices have to keep their stored data or the yld no longer drives them.

    Only usable while the mesh has the vertex count it was imported with.
    """
    if mesh_obj is None:
        return None
    orig_w = mesh_obj.get(f"sz_orig_blend_weights_{lod_level}", None)
    orig_i = mesh_obj.get(f"sz_orig_blend_indices_{lod_level}", None)
    if orig_w is None or orig_i is None or len(orig_w) != num_verts * 4:
        return None
    weights = np.array(list(orig_w), dtype=np.int64).reshape((num_verts, 4))
    indices = np.array(list(orig_i), dtype=np.int64).reshape((num_verts, 4))
    total = weights.sum(axis=1)
    orig_w2 = mesh_obj.get(f"sz_orig_blend_weights2_{lod_level}", None)
    if orig_w2 is not None and len(orig_w2) == num_verts * 4:
        total = total + np.array(list(orig_w2), dtype=np.int64).reshape((num_verts, 4)).sum(axis=1)
    mask = (indices[:, 0] == 255) & (total != 255)
    return mask if mask.any() else None


def rdr_cloth_driven_vertex_mask(mesh, mesh_obj, lod_level: str):
    """Vertices the cloth simulation drives, or None: the sz_cloth_driven attribute (follows
    the vertices through edits), else the blend data captured at import."""
    num_verts = len(mesh.vertices)
    attr = mesh.attributes.get(CLOTH_DRIVEN_ATTR)
    if attr is not None and attr.domain == "POINT" and len(attr.data) == num_verts:
        values = np.empty(num_verts, dtype=bool if attr.data_type == "BOOLEAN" else np.int32)
        attr.data.foreach_get("value", values)
        mask = values != 0
        return mask if mask.any() else None
    return rdr_stored_non_bone_vertex_mask(mesh_obj, lod_level, num_verts)


def get_rdr_effective_bone_mapping(mesh, mesh_obj, bone_by_vgroup, bones, lod_level: str) -> list[int]:
    """The BoneMapping an RDR2 model should be exported with.

    A model whose weights were not touched keeps the mapping stored at import, so it
    round-trips byte-for-byte -- the blend indices written back for it are slots into
    exactly that list. Any bone tag the mesh is weighted to that the stored mapping does
    not cover is appended, which is what makes joined-in geometry work when the stored
    blend data is not reused.

    Once the weights have been edited, the blend indices are rebuilt from the vertex
    groups anyway, so the mapping is rebuilt with them: only the bones the mesh is
    actually weighted to, sorted by tag the way the game's own files are. Without this,
    vertex groups deleted in Blender lingered in BoneMapping and new ones were tacked on
    at the end out of order. Meshes bound to cloth keep the stored order regardless.

    Callers must all use this same list -- the exported BoneMapping, BonesCount, and the
    tag->slot table the blend indices are built from have to agree or the indices point
    at the wrong bones.
    """
    stored = mesh_obj.get(f"sz_rdr_bone_mapping_{lod_level}", None)
    if stored is None:
        stored = mesh_obj.get("sz_rdr_bone_mapping", None)

    bone_by_vgroup = bone_by_vgroup or {}
    if stored is not None:
        mapping = [int(t) for t in stored]
    else:
        # No stored mapping (mesh built from scratch): keep the original behaviour of
        # listing every vertex group, in vertex group order.
        mapping = [t for t in bone_by_vgroup.values() if t < VGROUP_RAW_INDEX_BASE]

    # Only real armature bones may be appended. Vertex groups that resolve to nothing are
    # reported as tag 0 by try_get_bone_tag_by_vgroup, and must not silently grow BonesCount.
    valid_tags = {b.bone_properties.tag for b in bones} if bones else set()
    if not valid_tags:
        return mapping
    # A BONE.#<tag> vertex group names its tag outright (a bone the armature does not have,
    # or has under another tag: Arthur's coats use 881 for MH_L_RearLegCenter, other
    # skeletons 65100), so it is always usable. Without this, such a group brought in by
    # Transfer Weights or a join was left out of the mapping, and its vertices were written
    # with their vertex group number as the bone slot: skinned to an unrelated bone in-game.
    valid_tags |= {int(g.name[6:]) for g in mesh_obj.vertex_groups
                   if g.name.startswith("BONE.#") and g.name[6:].isdecimal()}

    # Cloth-driven vertices export their stored cloth binding, not bone slots, so the bones
    # their vertex groups name (given at import from the yld's sim skinning, for posing in
    # Blender) must not grow the mapping.
    cloth_mask = rdr_cloth_driven_vertex_mask(mesh, mesh_obj, lod_level)

    group_count = len(mesh_obj.vertex_groups)
    used_groups = set()
    for vert in mesh.vertices:
        if cloth_mask is not None and cloth_mask[vert.index]:
            continue
        for grp in vert.groups:
            if grp.weight > 0.0:
                used_groups.add(grp.group)
        if len(used_groups) >= group_count:
            break  # every group is accounted for, no need to walk the rest of the mesh

    used_tags = [bone_by_vgroup.get(group_index, None) for group_index in sorted(used_groups)]
    uses_cloth = (any(tag is not None and tag >= VGROUP_RAW_INDEX_BASE for tag in used_tags)
                  or cloth_mask is not None)

    if not uses_cloth and rdr_stored_weights_state(mesh, mesh_obj, lod_level) in ("edited", "missing"):
        # A tag the stored mapping listed stays usable even if the armature lacks the bone
        # (e.g. a BONE.#<tag> vertex group), exactly as it was before rebuilding.
        allowed = valid_tags | set(mapping)
        rebuilt = sorted({tag for tag in used_tags
                          if tag is not None and tag < VGROUP_RAW_INDEX_BASE and tag in allowed})
        if rebuilt:
            return rebuilt

    known = set(mapping)
    for tag in used_tags:
        # Cloth vertex groups carry a raw sim index, not a bone tag, and never belong here.
        if tag is None or tag >= VGROUP_RAW_INDEX_BASE or tag not in valid_tags or tag in known:
            continue
        known.add(tag)
        mapping.append(tag)

    return mapping


def remove_arr_field(name: str, vertex_arr: NDArray):
    names = [n for n in vertex_arr.dtype.names if n != name]
    return vertex_arr[names]


def remove_unused_colors(vertex_arr: NDArray, used_colors: set[str]) -> NDArray:
    """Remove color layers that aren't used by the shader"""
    new_names = []

    for name in vertex_arr.dtype.names:
        if "Colour" in name and name not in used_colors:
            continue
        new_names.append(name)

    return vertex_arr[new_names]


def remove_unused_uvs(vertex_arr: NDArray, used_texcoords: set[str]) -> NDArray:
    """Remove UV layers that aren't used by the shader"""
    new_names = []

    for name in vertex_arr.dtype.names:
        if "TexCoord" in name and name not in used_texcoords:
            continue
        new_names.append(name)

    return vertex_arr[new_names]


def dedupe_and_get_indices(vertex_arr: NDArray) -> Tuple[NDArray, NDArray[np.uint32]]:
    """Remove duplicate vertices from the buffer and get the new vertex indices in triangle order (used for IndexBuffer). Returns vertices, indices."""

    # Cannot use np.unique directly on the vertex array because it doesn't have a tolerance parameter, only checks exact
    # equality, so floating-point values that are only different due to rounding errors would not be deduplicated.
    # For example, normals calculated by Blender for the same vertex in different loops end up slightly different from
    # rounding errors, causing this vertex to appear multiple times on export.
    # So we first round the values in the vertex array and then pass it to np.unique.

    # Convert vertex array to a 2D unstructured array of float64 to be able to use np.round, it doesn't work on the
    # structured array.
    # Each vertex is converted to a float64 array by concatenating the struct fields: [x, y, z, nx, ny, nz, r, g, b, a, ...]
    vertex_arr_flatten = np.concatenate([vertex_arr[name] for name in vertex_arr.dtype.names], axis=1, dtype=np.float64)
    np.round(vertex_arr_flatten, out=vertex_arr_flatten, decimals=6)

    _, unique_indices, inverse_indices = np.unique(vertex_arr_flatten, axis=0, return_index=True, return_inverse=True)

    # Lookup the vertices in the original structured and un-rounded array
    vertex_arr = vertex_arr[unique_indices]
    index_arr = np.asarray(inverse_indices, dtype=np.uint32)
    return vertex_arr, index_arr


def normalize_weights(weights_arr: NDArray[np.float32]) -> NDArray[np.float32]:
    """Normalize weights such that their sum is 1."""
    row_sums = weights_arr.sum(axis=1, keepdims=True)
    return np.divide(weights_arr, row_sums, out=np.zeros_like(weights_arr), where=row_sums != 0)


def get_sorted_vertex_group_elements(vertex: bpy.types.MeshVertex, bone_by_vgroup: dict) -> list[bpy.types.VertexGroupElement]:
    elements = []
    for element in vertex.groups:
        bone_index = bone_by_vgroup.get(element.group, VGROUP_INVALID_BONE_ID)

        # skip the group that doesn't have a corresponding bone
        if bone_index == VGROUP_INVALID_BONE_ID:
            continue

        elements.append(element)

    # sort by weight so the groups with less influence are to be ignored
    elements = sorted(elements, reverse=True, key=lambda e: e.weight)
    return elements


class VBBuilderDomain(Enum):
    FACE_CORNER = auto()
    """Mesh is exported allowing each face corner to have their own set of attributes."""
    VERTEX = auto()
    """Mesh is exported only allowing a single set of attributes per vertex. If face corners attached to the vertex
    have different attributes (vertex colors, UVs, etc.), only the attributes of one of the face corners is used. In the
    case of normals, the average of the face corner normals is used.
    """


class VertexBufferBuilder:
    """Builds Geometry vertex buffers from a mesh."""

    def __init__(
        self,
        mesh: bpy.types.Mesh,
        bone_by_vgroup: Optional[dict[int, int]] = None,
        domain: VBBuilderDomain = VBBuilderDomain.FACE_CORNER,
        materials: Optional[list[bpy.types.Material]] = None,
        char_cloth_xml: Optional[CharacterCloth] = None,
        bones: Optional[list[bpy.types.Bone]] = None,
        use_bone_mapping: bool | None = None,
        mesh_obj: Optional[bpy.types.Object] = None,
        lod_level=None,
        preserve_imported_tangents: bool = False,
        cloth_rebind_mode: str = "OFF",
    ):
        self.mesh = mesh
        self.mesh_obj = mesh_obj
        self.lod_level = str(lod_level).split(".")[-1].lower() if lod_level is not None else "high"
        self.domain = domain
        self.materials = materials
        self._preserve_imported_tangents = preserve_imported_tangents
        self._cloth_rebind_mode = cloth_rebind_mode

        self._bone_by_vgroup = bone_by_vgroup
        self._has_weights = bone_by_vgroup is not None
        self._use_bone_mapping = use_bone_mapping

        self._loop_to_vert_inds = np.empty(len(mesh.loops), dtype=np.uint32)
        self.mesh.loops.foreach_get("vertex_index", self._loop_to_vert_inds)

        if domain == VBBuilderDomain.VERTEX:
            self._vert_to_loops = []
            self._vert_to_first_loop = np.empty(len(mesh.vertices), dtype=np.uint32)
            for vert_index in range(len(mesh.vertices)):
                loop_indices = np.where(self._loop_to_vert_inds == vert_index)[0]
                self._vert_to_loops.append(loop_indices.tolist())
                self._vert_to_first_loop[vert_index] = loop_indices[0]
        else:
            self._vert_to_loops = None
            self._vert_to_first_loop = None

        self._char_cloth = char_cloth_xml
        self._bones = bones

    def build(self, game: SollumzGame):
        set_import_export_current_game(game)
        if not self.mesh.loop_triangles:
            self.mesh.calc_loop_triangles()

        if bpy.app.version < (4, 1, 0):
            # needed to fill mesh loops normals with custom split normals pre-4.1
            self.mesh.calc_normals_split()

        mesh_attrs = self._collect_attrs()
        return self._structured_array_from_attrs(mesh_attrs)

    def _collect_attrs(self):
        """Returns a dict mapping arrays of all GTAV vertex attributes in ``self.mesh`` stored on the loop domain."""
        mesh_attrs = {}

        mesh_attrs["Position"] = self._get_positions()

        mesh_attrs["Normal"] = self._get_normals()

        # Stored tangents replace the VALUES of the usual layers; they never change which
        # layers exist. Which layer actually reaches the file is decided later by the
        # shader's required_tangent set, and some RDR2 shaders declare that empty -- in
        # which case the exporter strips Tangent/Tangent2/Tangent3 and the file is written
        # from Tangent1. Emitting only the layers we happen to have stored would drop the
        # tangent entirely for those shaders, so the full set is always produced.
        stored_tangents = (
            self._get_stored_tangents()
            if self._preserve_imported_tangents and current_game() == SollumzGame.RDR
            else {}
        )

        mesh_attrs["Tangent"] = stored_tangents.get("Tangent", None)
        if mesh_attrs["Tangent"] is None:
            mesh_attrs["Tangent"] = self._get_tangents()

        if current_game() == SollumzGame.RDR:
            for name in ("Normal", "Tangent", "Binormal"):
                attr = self.mesh.attributes.get("RDRNative" + name)
                if attr is None:
                    continue
                values = np.zeros((len(self.mesh.vertices), 4), dtype=np.float32)
                xyz = np.empty((len(self.mesh.vertices), 3), dtype=np.float32)
                attr.data.foreach_get("vector", xyz.ravel())
                values[:, :3] = xyz
                w = self.mesh.attributes.get("RDRNative" + name + "W")
                if w is not None:
                    component = np.empty(len(self.mesh.vertices), dtype=np.float32)
                    w.data.foreach_get("value", component)
                    values[:, 3] = component
                mesh_attrs[name] = values[self._loop_to_vert_inds] if self.domain == VBBuilderDomain.FACE_CORNER else values
            if "Binormal" not in mesh_attrs:
                from ..cwxml.shader import ShaderManager
                definitions = [ShaderManager.find_shader(m.shader_properties.filename, SollumzGame.RDR)
                               for m in (self.materials or self.mesh.materials) if m is not None]
                if any(d is not None and any("Y" in s for s in d.semantics.values) for d in definitions):
                    values = np.zeros_like(mesh_attrs["Tangent"])
                    sign = np.where(mesh_attrs["Tangent"][:, 3:4] < 0, -1, 1)
                    values[:, :3] = np.cross(mesh_attrs["Normal"][:, :3], mesh_attrs["Tangent"][:, :3]) * sign
                    mesh_attrs["Binormal"] = values
            second = stored_tangents.get("Tangent1")
            mesh_attrs["Tangent1"] = self._get_second_tangents(mesh_attrs["Tangent"]) if second is None else second
            mesh_attrs["Tangent2"] = stored_tangents.get("Tangent2", Vector((1, 0, 0, 0)))

        if self._has_weights:
            self._unmatched_cloth_warning = False
            self._cloth_rebound = False
            data = self._get_weights_indices()
            if current_game() == SollumzGame.RDR and self._use_bone_mapping:
                data = self._rebind_cloth_vertices(data)
            if self._unmatched_cloth_warning and not self._cloth_rebound:
                logger.warning(
                    f"Mesh '{self.mesh.name}' ({self.lod_level} LOD) had cloth-driven vertices when "
                    f"imported, but its vertex count has changed since, so their cloth data cannot be "
                    f"matched back up. Its cloth may not move correctly in-game. Set RDR Cloth Binding "
                    f"to Auto, and keep the item's cloth simulation mesh in the scene, to re-bind it."
                )

            mesh_attrs["BlendWeights"] = data[0]
            if current_game() == SollumzGame.RDR:
                mesh_attrs["BlendWeights1"] = data[2]

            mesh_attrs["BlendIndices"] = data[1]
            if current_game() == SollumzGame.RDR:
                mesh_attrs["BlendIndices1"] = data[3]

        colors = self._get_colors()
        mesh_attrs.update(colors)

        uvs = self._get_uvs()
        mesh_attrs.update(uvs)

        return mesh_attrs

    def _structured_array_from_attrs(self, mesh_attrs: dict[str, NDArray]):
        """Combine ``mesh_attrs`` into single structured array."""
        # Data type for vertex data structured array
        if current_game() == SollumzGame.GTA:
            struct_dtype = [VertexBuffer.VERT_ATTR_DTYPES[attr_name]
                        for attr_name in mesh_attrs]
        elif current_game() == SollumzGame.RDR:
            struct_dtype = []
            for attr_name in mesh_attrs:
                for val_list in VERT_ATTR_DTYPES.values():
                    if val_list[0] in attr_name:
                        item = val_list.copy()
                        item[0] = attr_name
                        item = tuple(item)
                        struct_dtype.append(item)
                        break

        if self.domain == VBBuilderDomain.FACE_CORNER:
            vertex_arr = np.empty(len(self.mesh.loops), dtype=struct_dtype)
        elif self.domain == VBBuilderDomain.VERTEX:
            vertex_arr = np.empty(len(self.mesh.vertices), dtype=struct_dtype)

        for attr_name, arr in mesh_attrs.items():
            vertex_arr[attr_name] = arr

        return vertex_arr

    def _get_positions(self):
        positions = np.empty(len(self.mesh.vertices) * 3, dtype=np.float32)
        self.mesh.attributes["position"].data.foreach_get("vector", positions)
        positions = positions.reshape((len(self.mesh.vertices), 3))

        if self.domain == VBBuilderDomain.FACE_CORNER:
            return positions[self._loop_to_vert_inds]
        elif self.domain == VBBuilderDomain.VERTEX:
            return positions

    def _get_normals(self):
        def _process_normals(normals):
            if current_game() == SollumzGame.RDR:
                # The fourth component is always 0 in RDR2's own files (203234 sampled vertices
                # of 72 game .ydd files, every ped shader). It used to be -1 wherever the normal
                # pointed down, a value the game never contains.
                processed_normal = np.zeros((normals.shape[0], 4), dtype=np.float32)
                processed_normal[:, :3] = normals
                return processed_normal
            else:
                return normals

        normals = np.empty(len(self.mesh.loops) * 3, dtype=np.float32)
        self.mesh.loops.foreach_get("normal", normals)
        normals = normals.reshape((len(self.mesh.loops), 3))

        if self.domain == VBBuilderDomain.FACE_CORNER:
            return _process_normals(normals)
        elif self.domain == VBBuilderDomain.VERTEX:
            num_verts = len(self.mesh.vertices)
            vertex_normals = np.empty((num_verts, 3), dtype=np.float32)
            for vert_index in range(num_verts):
                loops = self._vert_to_loops[vert_index]
                avg_normal = np.average(normals[loops], axis=0)
                avg_normal /= np.linalg.norm(avg_normal)
                vertex_normals[vert_index] = avg_normal

            return _process_normals(vertex_normals)

    def _cloth_driven_mask(self, positions, edges, original_state):
        """Which vertices the cloth simulation drives, and where that came from.

        1. the sz_cloth_driven attribute (written at import, editable);
        2. the blend data captured at import, while the vertex count is unchanged;
        3. for scenes from before the attribute existed whose vertex count changed:
           matching against the cloth-driven positions in the source yld.
        """
        num_verts = len(self.mesh.vertices)
        attr = self.mesh.attributes.get(CLOTH_DRIVEN_ATTR)
        if attr is not None and attr.domain == "POINT" and len(attr.data) == num_verts:
            values = np.empty(num_verts, dtype=bool if attr.data_type == "BOOLEAN" else np.int32)
            attr.data.foreach_get("value", values)
            mask = values != 0
            return (mask, "attribute") if mask.any() else (None, None)

        stored = rdr_stored_non_bone_vertex_mask(self.mesh_obj, self.lod_level, num_verts)
        if stored is not None:
            return stored, "imported"

        if original_state is not None:
            group_sums = np.array([sum(g.weight for g in v.groups) for v in self.mesh.vertices])
            mask = cloth_mask_from_original_positions(positions, edges, original_state[1], group_sums)
            if mask is not None:
                return mask, "original positions"
        return None, None

    def _had_cloth_at_import(self) -> bool:
        """Cheap check so meshes without cloth skip all of the cloth work."""
        if self.mesh_obj is None:
            return False
        if self.mesh.attributes.get(CLOTH_DRIVEN_ATTR) is not None:
            return True
        orig_i = self.mesh_obj.get(f"sz_orig_blend_indices_{self.lod_level}", None)
        return orig_i is not None and any(int(x) == 255 for x in list(orig_i)[0::4])

    def _cloth_edit_reason(self, mask, positions, sim_verts, original_state) -> Optional[str]:
        """Why this mesh's cloth needs re-binding, or None if it is as imported."""
        num_verts = len(self.mesh.vertices)
        orig_i = self.mesh_obj.get(f"sz_orig_blend_indices_{self.lod_level}", None)
        if orig_i is None or len(orig_i) != num_verts * 4:
            return "its vertex count changed"
        stored = rdr_stored_non_bone_vertex_mask(self.mesh_obj, self.lod_level, num_verts)
        if stored is None or not np.array_equal(stored, mask):
            return f"the vertices marked in '{CLOTH_DRIVEN_ATTR}' changed"
        if original_state is None:
            return None  # nothing to compare against: keep what was imported
        orig_sim, orig_cloth = original_state
        if orig_sim.shape != sim_verts.shape or np.abs(orig_sim - sim_verts).max() > EDIT_TOLERANCE:
            return "the cloth simulation mesh was edited"
        if len(orig_cloth) and nearest_distances(positions[mask], orig_cloth).max() > MOVED_TOLERANCE:
            return "cloth-driven vertices were moved"
        return None

    def _stored_cloth_bindings(self, num_verts: int):
        """The binding each vertex was imported with, read from its point attributes:
        (usable, weights (n, 4), indices (n, 4), import positions (n, 3)), or None for scenes
        imported before bindings were kept per vertex.

        `usable` is False for vertices that never had a binding and for new vertices whose
        interpolated values do not name a triangle (its corners must be whole numbers)."""
        attrs = [self.mesh.attributes.get(name) for name in CLOTH_BIND_ATTRS]
        if any(a is None or a.domain != "POINT" or len(a.data) != num_verts for a in attrs):
            return None
        kinds = ("FLOAT_VECTOR", "FLOAT_VECTOR", "FLOAT_VECTOR", "FLOAT", "FLOAT_VECTOR")
        if any(a.data_type != kind for a, kind in zip(attrs, kinds)):
            return None
        co = np.empty(num_verts * 3, dtype=np.float32)
        tri = np.empty(num_verts * 3, dtype=np.float32)
        w = np.empty(num_verts * 3, dtype=np.float32)
        off = np.empty(num_verts, dtype=np.float32)
        check = np.empty(num_verts * 3, dtype=np.float32)
        attrs[0].data.foreach_get("vector", co)
        attrs[1].data.foreach_get("vector", tri)
        attrs[2].data.foreach_get("vector", w)
        attrs[3].data.foreach_get("value", off)
        attrs[4].data.foreach_get("vector", check)
        co, tri, w = co.reshape((-1, 3)), tri.reshape((-1, 3)), w.reshape((-1, 3))

        tri_int = np.rint(tri).astype(np.int64)
        usable = (np.abs(tri - tri_int).max(axis=1) < 1e-3) & (tri_int.min(axis=1) >= 0)
        # values blended from other vertices (a vertex made in Blender) fail the checksum
        usable &= np.abs(cloth_binding_checksum(co, tri, w, off) - check.reshape((-1, 3))).max(axis=1) < 1e-4
        usable &= (tri_int[:, 0] != tri_int[:, 1]) & (tri_int[:, 1] != tri_int[:, 2]) & (tri_int[:, 0] != tri_int[:, 2])

        # Interpolated weights are no longer whole numbers: round, and keep the three
        # barycentrics summing to what they did (254 to 256 in vanilla files, each one
        # being rounded on its own). Imported values are whole and come back unchanged.
        bary = np.clip(np.rint(w), 0, 255).astype(np.int64)
        fix = np.rint(w.sum(axis=1)).astype(np.int64) - bary.sum(axis=1)
        rows = np.nonzero(fix)[0]
        if len(rows):
            bary[rows, np.argmax(bary[rows], axis=1)] += fix[rows]
        weights = np.zeros((num_verts, 4), dtype=np.uint32)
        weights[:, :3] = np.clip(bary, 0, 255)
        weights[:, 3] = np.clip(np.rint(off), 0, 255)
        indices = np.zeros((num_verts, 4), dtype=np.uint32)
        indices[:, 0] = 255
        indices[:, 1:] = np.where(usable[:, None], tri_int, 0)
        return usable, weights, indices, co.astype(np.float64)

    def _saved_cloth_sim(self):
        """The simulation mesh this item was imported with (positions, triangles), or None."""
        verts = self.mesh_obj.get(SAVED_SIM_VERTS_PROP, None)
        tris = self.mesh_obj.get(SAVED_SIM_TRIS_PROP, None)
        if verts is None or tris is None or len(verts) < 9 or len(tris) < 3:
            return None
        verts = np.array(list(verts), dtype=np.float64).reshape((-1, 3))
        tris = np.array(list(tris), dtype=np.int64).reshape((-1, 3))
        keep = (tris[:, 0] != tris[:, 1]) & (tris[:, 1] != tris[:, 2]) & (tris[:, 0] != tris[:, 2])
        return verts, tris[keep]

    def _imported_cloth_count(self) -> Optional[int]:
        """How many cloth-driven vertices this mesh was imported with, if known."""
        orig_w = self.mesh_obj.get(f"sz_orig_blend_weights_{self.lod_level}", None)
        orig_i = self.mesh_obj.get(f"sz_orig_blend_indices_{self.lod_level}", None)
        if orig_w is None or orig_i is None or len(orig_w) != len(orig_i) or len(orig_i) % 4:
            return None
        weights = np.array(list(orig_w), dtype=np.int64).reshape((-1, 4))
        indices = np.array(list(orig_i), dtype=np.int64).reshape((-1, 4))
        total = weights.sum(axis=1)
        orig_w2 = self.mesh_obj.get(f"sz_orig_blend_weights2_{self.lod_level}", None)
        if orig_w2 is not None and len(orig_w2) == len(orig_w):
            total = total + np.array(list(orig_w2), dtype=np.int64).reshape((-1, 4)).sum(axis=1)
        return int(((indices[:, 0] == 255) & (total != 255)).sum())

    def _write_cloth_bindings(self, data, mask, vert_w, vert_i):
        """vert_i holds whole sim vertex numbers; their high bytes go in the second set."""
        weights, indices, weights2, indices2 = (np.array(a, copy=True) for a in data)
        low, high = split_sim_indices(vert_i)
        if self.domain == VBBuilderDomain.FACE_CORNER:
            loop_mask = mask[self._loop_to_vert_inds]
            src = self._loop_to_vert_inds[loop_mask]
            weights[loop_mask] = vert_w[src]
            indices[loop_mask] = low[src]
            weights2[loop_mask] = 0
            indices2[loop_mask] = high[src]
        else:
            weights[mask] = vert_w[mask]
            indices[mask] = low[mask]
            weights2[mask] = 0
            indices2[mask] = high[mask]
        return weights, indices, weights2, indices2

    def _rebind_cloth_vertices(self, data):
        """Write the cloth bindings of the vertices the cloth simulation drives (see
        ydr/rdr_cloth_binding.py for the format).

        Every cloth-driven vertex carries the binding it was imported with. A vertex that has
        not moved since keeps exactly that, whatever was done to the rest of the mesh, so an
        item exports the cloth data it came with -- including items edited earlier with other
        tools, whose vertices do not sit where their binding says. Vertices that were moved
        or added are bound to the simulation mesh again (Cloth Binding "Auto"); "Always"
        does that for every vertex, "Off" for none.
        """
        from ..sollumz_helper import find_sollumz_parent
        from ..sollumz_properties import SollumType

        if not self._had_cloth_at_import():
            return data

        num_verts = len(self.mesh.vertices)
        stored = self._stored_cloth_bindings(num_verts)
        mode = self._cloth_rebind_mode
        drawable_obj = find_sollumz_parent(self.mesh_obj, SollumType.DRAWABLE)
        sim_obj = find_cloth_sim_for_drawable(drawable_obj)
        if stored is None:
            # Imported before bindings were kept per vertex.
            if mode == "OFF" or sim_obj is None:
                return data
            return self._rebind_cloth_vertices_legacy(data, drawable_obj, sim_obj)

        usable, stored_w, stored_i, import_co = stored
        positions = np.empty(num_verts * 3, dtype=np.float32)
        self.mesh.attributes["position"].data.foreach_get("vector", positions)
        positions = positions.reshape((num_verts, 3)).astype(np.float64)

        attr = self.mesh.attributes.get(CLOTH_DRIVEN_ATTR)
        if attr is not None and attr.domain == "POINT" and len(attr.data) == num_verts:
            values = np.empty(num_verts, dtype=bool if attr.data_type == "BOOLEAN" else np.int32)
            attr.data.foreach_get("value", values)
            mask = values != 0
        else:
            mask = usable.copy()
        if not mask.any():
            return data

        name = f"Mesh '{self.mesh.name}' ({self.lod_level} LOD)"
        sim_name = sim_verts = sim_tris = original_state = None
        if mode != "OFF":
            if sim_obj is not None:
                sim_verts, sim_tris = cloth_sim_positions_and_tris(sim_obj)
                original_state = original_cloth_state(sim_obj)
                sim_name = f"'{sim_obj.name}'"
            else:
                saved = self._saved_cloth_sim()
                if saved is not None:
                    sim_verts, sim_tris = saved
                    sim_name = "the cloth simulation mesh it was imported with (the one in the scene was removed)"
        if sim_name is None:
            # Nothing to bind to: the vertices that still have their imported binding keep it.
            keep = mask & usable
            lost = int((mask & ~usable).sum())
            if lost:
                why = ("RDR Cloth Binding is Off" if mode == "OFF"
                       else "the item's cloth simulation mesh is not in the scene")
                logger.warning(
                    f"{name}: {lost} cloth-driven vertices were added or changed and have no cloth "
                    f"data, and {why}, so they cannot be bound to the cloth. They will not follow "
                    f"it in-game. Set RDR Cloth Binding to Auto and keep the cloth simulation mesh "
                    f"in the scene."
                )
            if not keep.any():
                return data
            self._cloth_rebound = lost == 0
            return self._write_cloth_bindings(data, keep, stored_w, stored_i)

        if len(sim_tris):
            # a kept binding must name a triangle the simulation mesh still has
            n = int(max(sim_tris.max(), stored_i[:, 1:].max())) + 1
            def key(t):
                t = np.sort(np.asarray(t, dtype=np.int64), axis=1)
                return (t[:, 0] * n + t[:, 1]) * n + t[:, 2]
            usable = usable & np.isin(key(stored_i[:, 1:]), key(sim_tris))
        else:
            usable = np.zeros(num_verts, dtype=bool)

        sim_edited = original_state is not None and (
            original_state[0].shape != sim_verts.shape
            or np.abs(original_state[0] - sim_verts).max() > EDIT_TOLERANCE)
        moved = np.linalg.norm(positions - import_co, axis=1) > EDIT_TOLERANCE
        if mode == "ALWAYS":
            keep = np.zeros(num_verts, dtype=bool)
            reason = "re-binding is set to Always"
        elif sim_edited:
            keep = np.zeros(num_verts, dtype=bool)
            reason = "the cloth simulation mesh was edited"
        else:
            keep = mask & usable & ~moved
            reason = "they were moved or added"
        rebind = mask & ~keep

        vert_w = stored_w.copy()
        vert_i = stored_i.copy()
        if rebind.any():
            edges = np.empty(len(self.mesh.edges) * 2, dtype=np.int64)
            self.mesh.edges.foreach_get("vertices", edges)
            edges = edges.reshape((-1, 2))
            cloth_points = positions[mask]
            neighbors = mesh_point_neighbors(positions, edges, mask)
            bind_w, bind_i, _ = compute_cloth_bindings(cloth_points, sim_verts, sim_tris, neighbors)
            new_w = np.zeros((num_verts, 4), dtype=np.uint32)
            new_i = np.zeros((num_verts, 4), dtype=np.uint32)
            new_w[mask] = bind_w
            new_i[mask] = bind_i
            vert_w[rebind] = new_w[rebind]
            vert_i[rebind] = new_i[rebind]

            error = np.linalg.norm(
                reconstruct_bound_positions(vert_w[rebind], vert_i[rebind], sim_verts) - positions[rebind], axis=1)
            off = int((error > BINDING_ERROR_WARNING).sum())
            logger.info(
                f"{name}: re-bound {int(rebind.sum())} of {int(mask.sum())} cloth-driven vertices to "
                f"{sim_name} because {reason}."
            )
            if off:
                logger.warning(
                    f"{name}: {off} cloth-driven vertices are outside what the cloth simulation mesh "
                    f"can hold (up to {error.max() * 100:.1f} cm off): in-game they are "
                    f"pulled onto the simulation mesh, which looks like the cloth caving in. Reshape the "
                    f"cloth simulation mesh to match the item (it must cover these vertices, within 5 cm "
                    f"of its surface), or unmark them in the '{CLOTH_DRIVEN_ATTR}' attribute."
                )

        # The yld lists where the cloth-driven vertices are: keep it in step when they changed.
        if self.lod_level == "high" and drawable_obj is not None and (
                rebind.any() or int(mask.sum()) != self._imported_cloth_count()):
            record_morph_points(drawable_obj.name, positions[mask])

        self._cloth_rebound = True
        return self._write_cloth_bindings(data, mask, vert_w, vert_i)

    def _rebind_cloth_vertices_legacy(self, data, drawable_obj, sim_obj):
        """Scenes imported before every cloth-driven vertex carried its binding: re-bind all
        of them once the cloth part or the sim looks edited ("Auto"), or always ("Always")."""
        num_verts = len(self.mesh.vertices)
        positions = np.empty(num_verts * 3, dtype=np.float32)
        self.mesh.attributes["position"].data.foreach_get("vector", positions)
        positions = positions.reshape((num_verts, 3))
        edges = np.empty(len(self.mesh.edges) * 2, dtype=np.int64)
        self.mesh.edges.foreach_get("vertices", edges)
        edges = edges.reshape((-1, 2))

        original_state = original_cloth_state(sim_obj)
        mask, mask_source = self._cloth_driven_mask(positions, edges, original_state)
        if mask is None:
            return data

        sim_verts, sim_tris = cloth_sim_positions_and_tris(sim_obj)
        if self._cloth_rebind_mode == "AUTO":
            reason = self._cloth_edit_reason(mask, positions, sim_verts, original_state)
            if reason is None:
                return data
        else:
            reason = "re-binding is set to Always"

        cloth_points = positions[mask]
        neighbors = mesh_point_neighbors(positions, edges, mask)
        bind_w, bind_i, bind_dist = compute_cloth_bindings(cloth_points, sim_verts, sim_tris, neighbors)

        error = np.linalg.norm(reconstruct_bound_positions(bind_w, bind_i, sim_verts) - cloth_points, axis=1)
        off = int((error > BINDING_ERROR_WARNING).sum())
        if off:
            logger.warning(
                f"Mesh '{self.mesh.name}': {off} cloth-driven vertices are outside what the cloth "
                f"simulation mesh '{sim_obj.name}' can hold (up to {error.max() * 100:.1f} cm off): "
                f"in-game they are pulled onto the simulation mesh, which looks like the cloth caving "
                f"in. Reshape the cloth simulation mesh to match the item, or unmark them in the "
                f"'{CLOTH_DRIVEN_ATTR}' attribute."
            )
        logger.info(
            f"Mesh '{self.mesh.name}' ({self.lod_level} LOD): re-bound {int(mask.sum())} cloth-driven "
            f"vertices to '{sim_obj.name}' because {reason}."
        )
        if mask_source == "original positions":
            logger.info(
                f"Mesh '{self.mesh.name}': found its cloth-driven vertices by their original positions "
                f"(scene imported before Sollumz marked them). Moved vertices cannot be recognised "
                f"this way; re-import the item if parts of its cloth do not follow the simulation."
            )

        if self.lod_level == "high" and drawable_obj is not None:
            record_morph_points(drawable_obj.name, cloth_points)

        vert_w = np.zeros((num_verts, 4), dtype=np.uint32)
        vert_i = np.zeros((num_verts, 4), dtype=np.uint32)
        vert_w[mask] = bind_w
        vert_i[mask] = bind_i

        self._cloth_rebound = True
        return self._write_cloth_bindings(data, mask, vert_w, vert_i)

    def _weights_match_import(self, lod_key: str) -> bool:
        """Whether this mesh still carries the weights it was imported with.

        A mismatch means the weights were repainted, transferred or otherwise edited, and
        the blend data captured at import no longer describes the mesh -- exporting it
        would throw the edit away.

        Meshes imported before this fingerprint existed have none, and are given the
        benefit of the doubt so their exports keep behaving as they always have. Those
        scenes cannot tell an edit from an original, so reweighting them needs a re-import.
        """
        state = rdr_stored_weights_state(self.mesh, self.mesh_obj, lod_key)
        if state == "legacy":
            logger.info(
                f"Mesh '{self.mesh.name}' was imported before weight edits could be detected, "
                f"so its original blend data is being exported. If you have changed its weights, "
                f"re-import the drawable so they export correctly."
            )
            return True
        if state == "match":
            return True
        if state == "edited":
            logger.info(
                f"Mesh '{self.mesh.name}' ({lod_key} LOD) has different vertex weights than when it "
                f"was imported; exporting the weights currently on the mesh."
            )
        return False

    def _get_weights_indices(self) -> Tuple[NDArray[np.uint32], NDArray[np.uint32]]:
        """Get all BlendWeights and BlendIndices."""
        num_verts = len(self.mesh.vertices)
        bone_by_vgroup = self._bone_by_vgroup
        use_bone_mapping = self._use_bone_mapping

        # For RDR2, restore original blend data directly from stored arrays.
        # This guarantees a perfect round-trip for all vertices including cloth physics.
        #
        # Only while the mesh still carries the weights it was imported with, though.
        # Writing this back unconditionally meant repainting weights in Blender had no
        # effect at all -- the export silently shipped the originals. The vertex count
        # check below cannot catch that, since reweighting does not change it.
        if current_game() == SollumzGame.RDR and use_bone_mapping and self.mesh_obj is not None:
            lod_key = self.lod_level
            orig_w = self.mesh_obj.get(f"sz_orig_blend_weights_{lod_key}", None)
            orig_i = self.mesh_obj.get(f"sz_orig_blend_indices_{lod_key}", None)
            if (orig_w is not None and orig_i is not None and len(orig_w) == num_verts * 4
                    and self._weights_match_import(lod_key)):
                weights_arr = np.array(list(orig_w), dtype=np.float32).reshape((num_verts, 4))
                ind_arr = np.array(list(orig_i), dtype=np.uint32).reshape((num_verts, 4))

                orig_w2 = self.mesh_obj.get(f"sz_orig_blend_weights2_{lod_key}", None)
                orig_i2 = self.mesh_obj.get(f"sz_orig_blend_indices2_{lod_key}", None)
                if orig_w2 is not None and orig_i2 is not None and len(orig_w2) == num_verts * 4:
                    weights_arr2 = np.array(list(orig_w2), dtype=np.float32).reshape((num_verts, 4))
                    ind_arr2 = np.array(list(orig_i2), dtype=np.uint32).reshape((num_verts, 4))
                else:
                    weights_arr2 = np.zeros((num_verts, 4), dtype=np.float32)
                    ind_arr2 = np.zeros((num_verts, 4), dtype=np.uint32)

                weights_arr = np.clip(weights_arr, 0, 255).astype(np.uint8)
                weights_arr2 = np.clip(weights_arr2, 0, 255).astype(np.uint8)

                if self.domain == VBBuilderDomain.FACE_CORNER:
                    return (
                        weights_arr[self._loop_to_vert_inds], ind_arr[self._loop_to_vert_inds],
                        weights_arr2[self._loop_to_vert_inds], ind_arr2[self._loop_to_vert_inds],
                    )
                else:
                    return weights_arr, ind_arr, weights_arr2, ind_arr2

        if current_game() == SollumzGame.GTA:
            ind_arr = np.zeros((num_verts, 4), dtype=np.uint32)
            weights_arr = np.zeros((num_verts, 4), dtype=np.float32)
        elif current_game() == SollumzGame.RDR:
            ind_arr = np.zeros((num_verts, 8), dtype=np.uint32)
            weights_arr = np.zeros((num_verts, 8), dtype=np.float32)

        cloth_bind_verts = []
        ungrouped_verts = 0

        # Build tag->slot lookup from stored bone mapping per lod level
        stored_tag_to_slot = {}
        if use_bone_mapping and current_game() == SollumzGame.RDR and self.mesh_obj is not None:
            # Must match the mapping ydrexport writes as BoneMapping/BonesCount, otherwise
            # these slots index a different bone than the game will look up.
            effective_mapping = get_rdr_effective_bone_mapping(
                self.mesh, self.mesh_obj, bone_by_vgroup, self._bones, self.lod_level)
            if effective_mapping:
                stored_tag_to_slot = {int(tag): slot for slot, tag in enumerate(effective_mapping)}

        for i, vert in enumerate(self.mesh.vertices):
            groups = self._get_sorted_vertex_group_elements(vert)
            if not groups:
                ungrouped_verts += 1
                continue

            if any(bone_by_vgroup[g.group] == VGROUP_CLOTH_ID for g in groups):
                cloth_bind_verts.append(i)
                continue

            for j, grp in enumerate(groups):
                tag = bone_by_vgroup[grp.group]
                # Check if this is a cloth physics bone (raw index sentinel)
                is_raw = tag >= VGROUP_RAW_INDEX_BASE
                raw_idx = tag - VGROUP_RAW_INDEX_BASE if is_raw else 0

                if j < 4:
                    weights_arr[i][j] = grp.weight
                    if current_game() == SollumzGame.GTA:
                        ind_arr[i][j] = tag
                    elif current_game() == SollumzGame.RDR:
                        if is_raw:
                            ind_arr[i][j] = raw_idx  # write raw cloth bone index directly
                        elif use_bone_mapping:
                            if stored_tag_to_slot:
                                ind_arr[i][j] = stored_tag_to_slot.get(tag, grp.group)
                            else:
                                ind_arr[i][j] = grp.group
                        else:
                            ind_arr[i][j] = tag
                elif current_game() == SollumzGame.RDR and j >= 4 and j < 8:
                    weights_arr[i][j] = grp.weight
                    if is_raw:
                        ind_arr[i][j] = raw_idx  # write raw cloth bone index directly
                    elif use_bone_mapping:
                        if stored_tag_to_slot:
                            ind_arr[i][j] = stored_tag_to_slot.get(tag, grp.group)
                        else:
                            ind_arr[i][j] = grp.group
                    else:
                        ind_arr[i][j] = tag
                else:
                    break

        if current_game() == SollumzGame.GTA:
            weights_arr = normalize_weights(weights_arr)
            weights_arr, ind_arr = self._sort_weights_inds(weights_arr, ind_arr)

            weights_arr = self._convert_to_int_range(weights_arr)
            weights_arr = self._renormalize_converted_weights(weights_arr)
        elif current_game() == SollumzGame.RDR:
            normalized_weights = normalize_weights(weights_arr)
            weights_arr, weights_arr2 = np.hsplit(normalized_weights, 2)
            ind_arr, ind_arr2 = np.hsplit(ind_arr, 2)

            weights_arr = self._convert_to_int_range(weights_arr)
            weights_arr2 = self._convert_to_int_range(weights_arr2)

            # Combine both weight arrays into one so renomalization can be done for all 8 weights in a vertex
            weights_arr_whole = np.concatenate((weights_arr, weights_arr2), axis=1)

            # Renormalize all 8 weights so they all sum 255
            weights_arr_whole = self._renormalize_converted_weights(weights_arr_whole)

            # Split the weights back to their respective arrays
            weights_arr, weights_arr2 = np.hsplit(weights_arr_whole, 2)

        if ungrouped_verts != 0:
            logger.warning(
                f"Mesh '{self.mesh.name}' has {ungrouped_verts} vertices not weighted to any vertex group! "
                "These vertices will be weighted to the root bone which may cause parts to float in-game. "
                "In Edit Mode, you can use 'Select > Select All by Trait > Ungrouped vertices' to select "
                "these vertices."
            )

        if current_game() == SollumzGame.GTA and cloth_bind_verts:
            cloth_bind_verts_mask = np.zeros(num_verts, dtype=bool)
            cloth_bind_verts_mask[cloth_bind_verts] = 1

            mesh_verts_pos = np.empty(num_verts * 3, dtype=np.float32)
            mesh_verts_normal = np.empty(num_verts * 3, dtype=np.float32)
            self.mesh.attributes["position"].data.foreach_get("vector", mesh_verts_pos)
            self.mesh.vertices.foreach_get("normal", mesh_verts_normal)
            mesh_verts_pos = mesh_verts_pos.reshape((num_verts, 3))
            mesh_verts_normal = mesh_verts_normal.reshape((num_verts, 3))

            # Check materials of faces weighted to CLOTH
            # Material indices of each triangle
            tri_mat_indices = np.empty(len(self.mesh.loop_triangles), dtype=np.uint32)
            self.mesh.loop_triangles.foreach_get("material_index", tri_mat_indices)

            # Vertex indices of each triangle
            tri_verts = np.empty(len(self.mesh.loop_triangles) * 3, dtype=np.uint32)
            self.mesh.loop_triangles.foreach_get("vertices", tri_verts)
            tri_verts = tri_verts.reshape((-1, 3))

            mat_is_ped_cloth_mask = np.array([
                ShaderManager.find_shader(m.shader_properties.filename).is_ped_cloth
                for m in self.materials
            ])

            # Check all triangles with any vertex weighted to CLOTH
            cloth_bind_tris_mask = cloth_bind_verts_mask[tri_verts].any(axis=1)
            cloth_bind_tris_mat_indices = tri_mat_indices[cloth_bind_tris_mask]
            cloth_bind_tris_mat_indices %= len(mat_is_ped_cloth_mask)
            cloth_bind_tris_mat_not_ped_cloth_mask = ~mat_is_ped_cloth_mask[cloth_bind_tris_mat_indices]
            if cloth_bind_tris_mat_not_ped_cloth_mask.any():
                n = cloth_bind_tris_mat_not_ped_cloth_mask.sum()
                logger.error(
                    f"Mesh '{self.mesh.name}' has {n} face(s) weighted to CLOTH vertex group but using non-cloth "
                    "material. These faces will not be skinned correctly in-game, a ped cloth material is required."
                )

                diag_materials = []
                for tri_idx, mat_idx in enumerate(tri_mat_indices):
                    if not cloth_bind_tris_mask[tri_idx] or mat_is_ped_cloth_mask[mat_idx]:
                        continue

                    v0, v1, v2 = mesh_verts_pos[tri_verts[tri_idx]]
                    v0 = Vector(v0)
                    v1 = Vector(v1)
                    v2 = Vector(v2)
                    diag_materials.append(ClothDiagMeshMaterialError(v0, v1, v2))

                cloth_export_context().diagnostics.mesh_material_errors = diag_materials

            del tri_mat_indices
            del tri_verts
            del mat_is_ped_cloth_mask
            del cloth_bind_tris_mask
            del cloth_bind_tris_mat_indices
            del cloth_bind_tris_mat_not_ped_cloth_mask

            cloth_bind_verts_pos = mesh_verts_pos.reshape((num_verts, 3))[cloth_bind_verts_mask]
            cloth_bind_verts_normal = mesh_verts_normal.reshape((num_verts, 3))[cloth_bind_verts_mask]
            cloth_bind_weights_arr, cloth_bind_ind_arr, cloth_bind_errors = cloth_char_get_mesh_to_cloth_bindings(
                self._char_cloth, cloth_bind_verts_pos, cloth_bind_verts_normal
            )
            if cloth_bind_errors:
                n = len(cloth_bind_errors)
                logger.error(
                    f"Failed to bind {n} {'vertex' if n == 1 else 'vertices'} from mesh '{self.mesh.name}' to cloth mesh."
                )
                cloth_export_context().diagnostics.mesh_binding_errors = cloth_bind_errors

            weights_arr[cloth_bind_verts_mask] = self._convert_to_int_range(cloth_bind_weights_arr)
            ind_arr[cloth_bind_verts_mask] = cloth_bind_ind_arr

            # Bindings overlay is disabled for now
            # if not cloth_bind_errors:
            #     diag_bindings = []
            #     for i in range(len(ind_arr)):
            #         if cloth_bind_verts_mask[i]:
            #             co = Vector(self.mesh.vertices[i].co)
            #             i1, i0, _, i2 = ind_arr[i]
            #             v0 = Vector(self._char_cloth.controller.vertices[i0])
            #             v1 = Vector(self._char_cloth.controller.vertices[i1])
            #             v2 = Vector(self._char_cloth.controller.vertices[i2])
            #             n = Vector(tris_normals(np.array([[v0, v1, v2]]))[0])
            #             n.normalize()
            #             diag_bindings.append(ClothCharDiagMeshBinding(co, v0, v1, v2, n))
            #
            #     cloth_export_context().diagnostics.mesh_bindings = diag_bindings

        if current_game() == SollumzGame.RDR and use_bone_mapping:
            # Weights were rebuilt from the vertex groups because they were edited. Vertices
            # the yld drives were never bone-skinned, so put their original data back --
            # normalising it as bone weights is what broke the cloth after any weight edit.
            non_bone = rdr_stored_non_bone_vertex_mask(self.mesh_obj, self.lod_level, num_verts)
            if non_bone is not None:
                lod_key = self.lod_level
                orig = [self.mesh_obj.get(f"sz_orig_blend_{name}_{lod_key}", None)
                        for name in ("weights", "indices", "weights2", "indices2")]
                weights_arr[non_bone] = np.array(list(orig[0]), dtype=weights_arr.dtype).reshape((num_verts, 4))[non_bone]
                ind_arr[non_bone] = np.array(list(orig[1]), dtype=ind_arr.dtype).reshape((num_verts, 4))[non_bone]
                if orig[2] is not None and orig[3] is not None and len(orig[2]) == num_verts * 4:
                    weights_arr2[non_bone] = np.array(list(orig[2]), dtype=weights_arr2.dtype).reshape((num_verts, 4))[non_bone]
                    ind_arr2[non_bone] = np.array(list(orig[3]), dtype=ind_arr2.dtype).reshape((num_verts, 4))[non_bone]
                else:
                    weights_arr2[non_bone] = 0
                    ind_arr2[non_bone] = 0
                logger.info(
                    f"Mesh '{self.mesh.name}' ({lod_key} LOD): kept the original cloth data of "
                    f"{int(non_bone.sum())} cloth-driven vertices; weights were rebuilt for the rest."
                )
            elif self.mesh_obj is not None and self.mesh_obj.get(f"sz_orig_blend_indices_{self.lod_level}") is not None:
                orig_i = self.mesh_obj[f"sz_orig_blend_indices_{self.lod_level}"]
                if len(orig_i) != num_verts * 4 and any(int(x) == 255 for x in list(orig_i)[0::4]):
                    # Reported after cloth re-binding had its chance (see _collect_attrs).
                    self._unmatched_cloth_warning = True

        if current_game() == SollumzGame.GTA:
            if self.domain == VBBuilderDomain.FACE_CORNER:
                # Return on loop domain
                return weights_arr[self._loop_to_vert_inds], ind_arr[self._loop_to_vert_inds]
            elif self.domain == VBBuilderDomain.VERTEX:
                return weights_arr, ind_arr
        elif current_game() == SollumzGame.RDR:
            if self.domain == VBBuilderDomain.FACE_CORNER:
                # Return on loop domain
                return (
                    weights_arr[self._loop_to_vert_inds], ind_arr[self._loop_to_vert_inds],
                    weights_arr2[self._loop_to_vert_inds], ind_arr2[self._loop_to_vert_inds],
                )
            elif self.domain == VBBuilderDomain.VERTEX:
                return weights_arr, ind_arr, weights_arr2, ind_arr2

    def _get_sorted_vertex_group_elements(self, vertex: bpy.types.MeshVertex) -> list[bpy.types.VertexGroupElement]:
        return get_sorted_vertex_group_elements(vertex, self._bone_by_vgroup)

    def _sort_weights_inds(self, weights_arr: NDArray[np.float32], ind_arr: NDArray[np.uint32]):
        """Sort BlendWeights and BlendIndices."""
        # Blend weights and indices are sorted by weights in ascending order starting from the 3rd index and continues to the left
        # Why? I dont know :/
        sort_inds = np.argsort(weights_arr, axis=1)

        # Apply sort on axis 1
        weights_sorted = np.take_along_axis(weights_arr, sort_inds, axis=1)
        ind_sorted = np.take_along_axis(ind_arr, sort_inds, axis=1)

        # Return with index shifted by 3
        return np.roll(weights_sorted, 3, axis=1), np.roll(ind_sorted, 3, axis=1)

    def _convert_to_int_range(self, arr: NDArray[np.float32]) -> NDArray[np.uint32]:
        """Convert float array from range 0-1 to range 0-255"""
        return (np.rint(arr * 255)).astype(np.uint32)

    def _renormalize_converted_weights(self, weights_arr: NDArray[np.uint32]) -> NDArray[np.uint32]:
        """Re-normalize converted weights to ensure their sum to be 255."""
        row_sums = weights_arr.sum(axis=1, keepdims=True)
        to_be_subtracted = np.full_like(row_sums, 255, dtype=np.int32)
        deltas = np.subtract(to_be_subtracted, row_sums)
        max_indices = weights_arr.argmax(axis=1, keepdims=True)
        max_values = weights_arr.max(axis=1, keepdims=True)
        normalized_max_values = np.add(max_values, deltas)
        result = np.copy(weights_arr)
        np.put_along_axis(result, max_indices, normalized_max_values, axis=1)
        return result

    def _get_colors(self) -> dict[str, NDArray[np.uint32]]:
        num_loops = len(self.mesh.loops)
        color_layers = {}
        for color_idx in get_mesh_used_colors_indices(self.mesh):
            color_attr_name = get_color_attr_name(color_idx)
            color_attr = self.mesh.color_attributes.get(color_attr_name, None)
            if color_attr is None:
                continue

            if color_attr.domain != "CORNER" or color_attr.data_type != "BYTE_COLOR":
                # Not in the correct format, ignore it
                continue

            colors = np.empty(num_loops * 4, dtype=np.float32)
            color_attr.data.foreach_get("color_srgb", colors)

            colors = self._convert_to_int_range(colors)
            colors = np.reshape(colors, (num_loops, 4))

            if self.domain == VBBuilderDomain.VERTEX:
                colors = colors[self._vert_to_first_loop]

            color_layers[f"Colour{color_idx}"] = colors

        return color_layers

    def _get_uvs(self) -> dict[str, NDArray[np.float32]]:
        num_loops = len(self.mesh.loops)
        uv_layers = {}
        for uvmap_idx in get_mesh_used_texcoords_indices(self.mesh):
            uvmap_attr_name = get_uv_map_name(uvmap_idx)
            uvmap_attr = self.mesh.uv_layers.get(uvmap_attr_name, None)
            if uvmap_attr is None:
                continue

            uvs = np.empty(num_loops * 2, dtype=np.float32)
            uvmap_attr.uv.foreach_get("vector", uvs)
            uvs = np.reshape(uvs, (num_loops, 2))

            flip_uvs(uvs)

            if self.domain == VBBuilderDomain.VERTEX:
                uvs = uvs[self._vert_to_first_loop]

            uv_layers[f"TexCoord{uvmap_idx}"] = uvs

        return uv_layers

    def _to_export_domain(self, face_corner_arr: NDArray) -> NDArray:
        """Convert a face-corner array to whichever domain is being exported."""
        if self.domain == VBBuilderDomain.VERTEX:
            return face_corner_arr[self._vert_to_first_loop]
        return face_corner_arr

    def _compute_tangents_face_corner(self, uvmap_idx: int = 0) -> NDArray[np.float32]:
        """Tangents as Blender derives them from one UV map, on the face corner domain."""
        mesh = self.mesh
        num_loops = len(mesh.loops)

        if not mesh.uv_layers:
            return np.zeros((num_loops, 4), dtype=np.float32)

        # named, so that the active UV map does not decide (a missing map: Blender's active one)
        name = get_uv_map_name(uvmap_idx)
        mesh.calc_tangents(uvmap=name if name in mesh.uv_layers else "")

        tangents = np.empty(num_loops * 3, dtype=np.float32)
        bitangent_signs = np.empty(num_loops, dtype=np.float32)

        mesh.loops.foreach_get("tangent", tangents)
        mesh.loops.foreach_get("bitangent_sign", bitangent_signs)

        tangents = np.reshape(tangents, (num_loops, 3))
        bitangent_signs = np.reshape(bitangent_signs, (-1, 1))

        if current_game() == SollumzGame.GTA:
            return np.concatenate((tangents, bitangent_signs), axis=1)
        # RDR2 stores the bitangent sign as -1 or 0, never +1: Blender's +1 is the game's -1
        # and Blender's -1 the game's 0 (measured against the tangents of imported game meshes;
        # the game's files hold only -1 and 0). Writing +1 put a value the game never contains
        # into roughly a quarter of the vertices.
        return np.concatenate((tangents, np.where(bitangent_signs > 0, -1.0, 0.0).astype(np.float32)), axis=1)

    def _get_tangents(self):
        return self._to_export_domain(self._compute_tangents_face_corner())

    def _get_second_tangents(self, first: NDArray[np.float32]) -> NDArray[np.float32]:
        """RDR2's second tangent follows the second UV map: weapons and two-layer props put their
        wear and engraving layers there. Corners whose triangle has no area in it keep the first
        tangent, as do meshes without one and every other shader."""
        mesh = self.mesh
        uv_layer = mesh.uv_layers.get(get_uv_map_name(1))
        layered = any(m is not None and m.shader_properties.filename.startswith(SECOND_TANGENT_SHADERS)
                      for m in (self.materials or mesh.materials))
        if uv_layer is None or not layered or not mesh.loop_triangles:
            return first.copy()
        uvs = np.empty(len(mesh.loops) * 2, dtype=np.float32)
        uv_layer.uv.foreach_get("vector", uvs)
        corners = np.empty(len(mesh.loop_triangles) * 3, dtype=np.int32)
        mesh.loop_triangles.foreach_get("loops", corners)
        corners = corners.reshape((-1, 3))
        a, b, c = (uvs.reshape((-1, 2))[corners[:, i]].astype(np.float64) for i in range(3))
        area = np.abs((b - a)[:, 0] * (c - a)[:, 1] - (b - a)[:, 1] * (c - a)[:, 0])
        usable = np.zeros(len(mesh.loops), dtype=bool)
        usable[corners[area > 1e-9].ravel()] = True
        if not usable.any():
            return first.copy()
        second = self._to_export_domain(self._compute_tangents_face_corner(1))
        return np.where(self._to_export_domain(usable)[:, None], second, first)

    def _get_stored_tangents(self) -> dict[str, NDArray[np.float32]]:
        """Tangents captured from the source file at import, keyed by layer name.

        Blender recomputes tangents from the UVs, which does not reproduce the values
        Rockstar shipped, so a plain round-trip subtly changes how normal-mapped
        surfaces light. mesh_builder stores the originals per face corner at import and
        this reads them back.

        Corners the stored data cannot account for -- geometry joined in or created in
        Blender, which comes back as a zero vector -- fall back to the recomputed
        tangent for that corner alone. A zero tangent renders as a black seam in-game,
        so an edited mesh still exports sane values everywhere.

        Returns an empty dict if nothing usable is stored, in which case the caller
        should compute tangents as normal.
        """
        mesh = self.mesh
        num_loops = len(mesh.loops)
        if num_loops == 0:
            return {}

        layer_names = sorted(
            attr.name[len(STORED_TANGENT_ATTR_PREFIX):]
            for attr in mesh.attributes
            if attr.name.startswith(STORED_TANGENT_ATTR_PREFIX)
        )

        computed = None
        layers: dict[str, NDArray[np.float32]] = {}
        for layer_name in layer_names:
            vec_name, sign_name = get_stored_tangent_attr_names(layer_name)
            vec_attr = mesh.attributes.get(vec_name, None)
            sign_attr = mesh.attributes.get(sign_name, None)
            if vec_attr is None or sign_attr is None:
                continue
            if vec_attr.domain != "CORNER" or vec_attr.data_type != "FLOAT_VECTOR":
                continue
            if sign_attr.domain != "CORNER" or sign_attr.data_type != "FLOAT":
                continue
            if len(vec_attr.data) != num_loops or len(sign_attr.data) != num_loops:
                continue

            xyz = np.empty(num_loops * 3, dtype=np.float32)
            sign = np.empty(num_loops, dtype=np.float32)
            vec_attr.data.foreach_get("vector", xyz)
            sign_attr.data.foreach_get("value", sign)
            xyzw = np.concatenate(
                (xyz.reshape((num_loops, 3)), sign.reshape((-1, 1))), axis=1)

            missing = np.linalg.norm(xyzw[:, :3], axis=1) < 1e-6
            num_missing = int(missing.sum())
            if num_missing:
                if computed is None:
                    computed = self._compute_tangents_face_corner()
                xyzw[missing] = computed[missing]
                logger.info(
                    f"Mesh '{mesh.name}': {num_missing} of {num_loops} face corners had no "
                    f"stored '{layer_name}' and fell back to recomputed tangents."
                )

            layers[layer_name] = self._to_export_domain(xyzw)

        return layers

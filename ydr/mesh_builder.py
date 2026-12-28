from ..sollumz_properties import SollumzGame
import bpy
import numpy as np
from numpy.typing import NDArray
from traceback import format_exc
from ..tools.meshhelper import (
    create_uv_attr,
    create_color_attr,
    flip_uvs,
    get_stored_tangent_attr_names,
    vertex_weights_signature,
    STORED_WEIGHTS_SIGNATURE_PROP,
)
from mathutils import Vector
from .. import logger


class MeshBuilder:
    """Builds a bpy mesh from a structured numpy vertex array"""

    def __init__(self, name: str, vertex_arr: NDArray, ind_arr: NDArray[np.uint], mat_inds: NDArray[np.uint], drawable_mats: list[bpy.types.Material]):
        if "Position" not in vertex_arr.dtype.names:
            raise ValueError("Vertex array have a 'Position' field!")

        if ind_arr.ndim > 1 or ind_arr.size % 3 != 0:
            raise ValueError(
                "Indices array should be a 1D array in triangle order and it's size should be divisble by 3!")

        # Triangles using the same vertex 2+ times are not valid topology for Blender and can potentially crash/hang
        # Blender before we have a chance to call `Mesh.validate()`. Some vanilla models and, often, modded models have
        # some of these degenerate triangles, so remove them.
        faces = ind_arr.reshape((int(ind_arr.size / 3), 3))
        invalid_faces_mask = (faces[:,0] == faces[:,1]) | (faces[:,0] == faces[:,2]) | (faces[:,1] == faces[:,2])
        ind_arr = faces[~invalid_faces_mask].reshape((-1,))
        mat_inds = mat_inds[~invalid_faces_mask]

        self.vertex_arr = vertex_arr
        self.ind_arr = ind_arr
        self.mat_inds = mat_inds

        self.name = name
        self.materials = drawable_mats

        self._has_normals = "Normal" in vertex_arr.dtype.names
        self._has_uvs = any("TexCoord" in name for name in vertex_arr.dtype.names)
        self._has_colors = any("Colour" in name for name in vertex_arr.dtype.names)
        self._has_tangents = "Tangent" in vertex_arr.dtype.names

    def build(self, game: str):
        mesh = bpy.data.meshes.new(self.name)
        vert_pos = self.vertex_arr["Position"]
        faces = self.ind_arr.reshape((int(self.ind_arr.size / 3), 3))

        try:
            mesh.from_pydata(vert_pos, [], faces)
        except Exception:
            logger.error(
                f"Error during creation of fragment {self.name}:\n{format_exc()}\nEnsure the mesh data is not malformed.")
            return mesh

        self.create_mesh_materials(mesh)

        if self._has_normals:
            self.set_mesh_normals(mesh)

        if self._has_uvs:
            self.set_mesh_uvs(mesh)

        if self._has_colors:
            self.set_mesh_vertex_colors(mesh)

        if self._has_tangents:
            self.set_mesh_tangents(mesh)
        if game == SollumzGame.RDR and "Binormal" in self.vertex_arr.dtype.names:
            # debris shaders use a native basis, not UV-derived tangents.
            for name in ("Normal", "Tangent", "Binormal"):
                if name not in self.vertex_arr.dtype.names:
                    continue
                values = self.vertex_arr[name]
                attr = mesh.attributes.new("RDRNative" + name, "FLOAT_VECTOR", "POINT")
                attr.data.foreach_set("vector", values[:, :3].flatten())
                if values.shape[1] == 4:
                    w = mesh.attributes.new("RDRNative" + name + "W", "FLOAT", "POINT")
                    w.data.foreach_set("value", values[:, 3])

        mesh.validate()

        return mesh

    def create_mesh_materials(self, mesh: bpy.types.Mesh):
        drawable_mat_inds = np.unique(self.mat_inds)
        # Map drawable material indices to model material indices
        model_mat_inds = np.zeros(
            np.max(drawable_mat_inds) + 1, dtype=np.uint32)

        for mat_ind in drawable_mat_inds:
            mesh.materials.append(self.materials[mat_ind])
            model_mat_inds[mat_ind] = len(mesh.materials) - 1

        # Set material indices via attributes
        mesh.attributes.new("material_index", type="INT", domain="FACE")
        mesh.attributes["material_index"].data.foreach_set(
            "value", model_mat_inds[self.mat_inds])

    def set_mesh_normals(self, mesh: bpy.types.Mesh):
        mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))

        normals_normalized = [Vector(n[:3]).normalized() for n in self.vertex_arr["Normal"]]
        mesh.normals_split_custom_set_from_vertices(normals_normalized)

        if bpy.app.version < (4, 1, 0):
            # needed to use custom split normals pre-4.1
            mesh.use_auto_smooth = True

    def set_mesh_uvs(self, mesh: bpy.types.Mesh):
        uv_attrs = [name for name in self.vertex_arr.dtype.names if name.startswith("TexCoord")]

        for attr_name in uv_attrs:
            uvmap_idx = int(attr_name[8:])
            uvs = self.vertex_arr[attr_name]
            flip_uvs(uvs)

            create_uv_attr(mesh, uvmap_idx, initial_values=uvs[self.ind_arr])

    def set_mesh_vertex_colors(self, mesh: bpy.types.Mesh):
        color_attrs = [name for name in self.vertex_arr.dtype.names if name.startswith("Colour")]

        for attr_name in color_attrs:
            color_idx = int(attr_name[6:])
            colors = self.vertex_arr[attr_name] / 255

            create_color_attr(mesh, color_idx, initial_values=colors[self.ind_arr])

    def set_mesh_tangents(self, mesh: bpy.types.Mesh):
        """Store original tangents as face-corner attributes for exact round-trip on export."""
        tangent_attrs = [name for name in self.vertex_arr.dtype.names if name.startswith("Tangent")]
        for attr_name in tangent_attrs:
            stored_name, sign_name = get_stored_tangent_attr_names(attr_name)
            tangents_xyzw = self.vertex_arr[attr_name][self.ind_arr]  # (nloops, 4)
            attr = mesh.attributes.new(stored_name, type="FLOAT_VECTOR", domain="CORNER")
            attr.data.foreach_set("vector", tangents_xyzw[:, :3].ravel().astype(np.float32))
            sign_attr = mesh.attributes.new(sign_name, type="FLOAT", domain="CORNER")
            sign_attr.data.foreach_set("value", tangents_xyzw[:, 3].ravel().astype(np.float32))

    def store_blend_data(self, obj: bpy.types.Object, lod_level: str = "high"):
        """Store original BlendWeights/BlendIndices as custom properties for exact round-trip.
        Keyed by LOD level to avoid overwriting between LODs."""
        has_blend = "BlendWeights" in self.vertex_arr.dtype.names
        has_blend2 = "BlendWeights1" in self.vertex_arr.dtype.names
        if not has_blend:
            return
        weights = self.vertex_arr["BlendWeights"].tolist()
        indices = self.vertex_arr["BlendIndices"].tolist()
        obj[f"sz_orig_blend_weights_{lod_level}"] = [x for row in weights for x in row]
        obj[f"sz_orig_blend_indices_{lod_level}"] = [x for row in indices for x in row]
        if has_blend2:
            weights2 = self.vertex_arr["BlendWeights1"].tolist()
            indices2 = self.vertex_arr["BlendIndices1"].tolist()
            obj[f"sz_orig_blend_weights2_{lod_level}"] = [x for row in weights2 for x in row]
            obj[f"sz_orig_blend_indices2_{lod_level}"] = [x for row in indices2 for x in row]

        self._mark_cloth_driven_vertices(obj)

    def _mark_cloth_driven_vertices(self, obj: bpy.types.Object):
        """Flag the vertices the cloth simulation drives in a point attribute.

        Their blend data starts with the 255 marker and is not bone skinning (see
        ydr/rdr_cloth_binding.py). The attribute shows which vertices follow the cloth and
        can be edited (Mesh > Set Attribute) before exporting with cloth re-binding.
        """
        from .rdr_cloth_binding import CLOTH_DRIVEN_ATTR

        indices = self.vertex_arr["BlendIndices"]
        weights = self.vertex_arr["BlendWeights"].astype(np.int64)
        total = weights.sum(axis=1)
        if "BlendWeights1" in self.vertex_arr.dtype.names:
            total = total + self.vertex_arr["BlendWeights1"].astype(np.int64).sum(axis=1)
        driven = (indices[:, 0] == 255) & (total != 255)
        mesh = obj.data
        if not driven.any() or len(mesh.vertices) != len(driven):
            return
        attr = mesh.attributes.get(CLOTH_DRIVEN_ATTR) or mesh.attributes.new(CLOTH_DRIVEN_ATTR, "INT", "POINT")
        attr.data.foreach_set("value", driven.astype(np.int32))
        from .rdr_cloth_binding import join_sim_indices
        indices2 = self.vertex_arr["BlendIndices1"] if "BlendIndices1" in self.vertex_arr.dtype.names else None
        self._store_cloth_bindings(mesh, driven, join_sim_indices(indices, indices2), weights)

    def _store_cloth_bindings(self, mesh: bpy.types.Mesh, driven, indices, weights):
        """Keep every cloth-driven vertex's binding, and where the vertex was, on the vertex
        (see CLOTH_BIND_*_ATTR in ydr/rdr_cloth_binding.py). Export uses it to tell an
        untouched vertex from one that was moved or added, whatever happened to the rest of
        the mesh in between."""
        from .rdr_cloth_binding import (
            CLOTH_BIND_CO_ATTR, CLOTH_BIND_TRI_ATTR, CLOTH_BIND_W_ATTR, CLOTH_BIND_OFF_ATTR,
            CLOTH_BIND_CHECK_ATTR, cloth_binding_checksum,
        )

        num_verts = len(mesh.vertices)
        co = np.empty(num_verts * 3, dtype=np.float32)
        mesh.attributes["position"].data.foreach_get("vector", co)
        tri = np.full((num_verts, 3), -1.0, dtype=np.float32)
        tri[driven] = indices[driven][:, 1:4]
        w = np.zeros((num_verts, 3), dtype=np.float32)
        w[driven] = weights[driven][:, 0:3]
        off = np.zeros(num_verts, dtype=np.float32)
        off[driven] = weights[driven][:, 3]
        check = cloth_binding_checksum(co, tri, w, off)
        for name, kind, key, values in ((CLOTH_BIND_CO_ATTR, "FLOAT_VECTOR", "vector", co),
                                        (CLOTH_BIND_TRI_ATTR, "FLOAT_VECTOR", "vector", tri.ravel()),
                                        (CLOTH_BIND_W_ATTR, "FLOAT_VECTOR", "vector", w.ravel()),
                                        (CLOTH_BIND_OFF_ATTR, "FLOAT", "value", off),
                                        (CLOTH_BIND_CHECK_ATTR, "FLOAT_VECTOR", "vector", check.ravel())):
            attr = mesh.attributes.get(name) or mesh.attributes.new(name, kind, "POINT")
            attr.data.foreach_set(key, values)

    def create_vertex_groups(self, obj: bpy.types.Object, bones: list[bpy.types.Bone], game: SollumzGame = SollumzGame.GTA, bone_mapping = None, lod_level: str = "high"):
        vertex_groups: dict[int, bpy.types.VertexGroup] = {}

        # Store bone mapping and original blend data for RDR2 round-trip
        if game == SollumzGame.RDR:
            if bone_mapping:
                obj[f"sz_rdr_bone_mapping_{lod_level}"] = list(bone_mapping)
                # Also store under generic key for BonesCount fallback
                obj["sz_rdr_bone_mapping"] = list(bone_mapping)
                logger.info(f"RDR2: stored bone_mapping with {len(bone_mapping)} entries on '{obj.name}'")
            self.store_blend_data(obj, lod_level)

        def _try_get_bone_by_tag(tag: int) -> bpy.types.Bone | None:
            for bone in bones:
                bone_tag = bone.bone_properties.tag
                if bone_tag == tag:
                    return bone

            return None


        cloth_bone_indices: list[int] = []

        def create_group(bone_index: int):
            bone_name = f"UNKNOWN_BONE.{bone_index}"

            if game == SollumzGame.GTA:
                if bone_index == 99999:
                    from .cloth_char import CLOTH_CHAR_VERTEX_GROUP_NAME
                    bone_name = CLOTH_CHAR_VERTEX_GROUP_NAME
                elif bones and bone_index < len(bones):
                    bone_name = bones[bone_index].name
            elif game == SollumzGame.RDR:
                if bone_mapping:
                    if bone_index >= len(bone_mapping):
                        # Past the end of the bone mapping table. These are RDR2 cloth simulation
                        # vertex indices, not skeleton bones -- the .yld drives them at runtime.
                        # Kept as a raw index so the exporter round-trips it; once the yld is
                        # matched, _rdr2_resolve_cloth_bones renames them to CLOTH_<bone>.N.
                        # Collected and reported once at the end instead of one line per index.
                        cloth_bone_indices.append(bone_index)
                        bone_name = f"UNKNOWN_BONE.{bone_index}"
                        vgroup = obj.vertex_groups.get(bone_name, None)
                        return vgroup if vgroup else obj.vertex_groups.new(name=bone_name)
                    tag = bone_mapping[bone_index]
                    bone = _try_get_bone_by_tag(tag)
                    if bone:
                        bone_name = bone.name
                    else:
                        bone_name = f"BONE.#{tag}"
                else:
                    if bones and bone_index < len(bones):
                        bone_name = bones[bone_index].name

            vgroup = obj.vertex_groups.get(bone_name, None)
            if vgroup:
                return vgroup
            else:
                return obj.vertex_groups.new(name=bone_name)

        def create_weights(weights, indices):
            for vert_ind, bone_inds in enumerate(indices):
                for i, bone_ind in enumerate(bone_inds):
                    weight = weights[vert_ind][i]

                    if weight == 0 and bone_ind == 0:
                        continue

                    if bone_ind == 255:
                        continue  # 255 is a sentinel value meaning "no bone", skip it

                    if bone_ind not in vertex_groups:
                        vertex_groups[bone_ind] = create_group(bone_ind)

                    vgroup = vertex_groups[bone_ind]

                    vgroup.add((vert_ind,), weight, "ADD")
    
        weights = self.vertex_arr["BlendWeights"] / 255
        indices = self.vertex_arr["BlendIndices"]
        create_weights(weights, indices)

        # a second set of four influences; some cloth props have only the first
        if game == SollumzGame.RDR and "BlendWeights1" in self.vertex_arr.dtype.names:
            weights2 = self.vertex_arr["BlendWeights1"] / 255
            indices2 = self.vertex_arr["BlendIndices1"]
            create_weights(weights2, indices2)

        if game == SollumzGame.RDR:
            # Fingerprint the weights as imported. Export reuses the blend data captured
            # above only while this still matches, so repainting weights in Blender is no
            # longer silently discarded.
            obj[f"{STORED_WEIGHTS_SIGNATURE_PROP}_{lod_level}"] = vertex_weights_signature(obj.data)

        if cloth_bone_indices:
            logger.info(
                f"'{obj.name}' ({lod_level} LOD): {len(cloth_bone_indices)} vertex groups reference "
                f"indices {min(cloth_bone_indices)}-{max(cloth_bone_indices)}, past the "
                f"{len(bone_mapping)}-entry bone mapping. These are RDR2 cloth simulation vertices "
                f"driven by the .yld, not skeleton bones -- this is expected for cloth meshes."
            )

"""RDR2 cloth, editable from end to end. The file format and what export does with it are in
rdr_cloth_binding.py (the drawable's cloth-driven vertices) and rdr_cloth_sim_build.py (the
simulation in the .yld). This module is what the user works with:

- the cloth-driven area as a paint group (import already gives those vertices the bone weights
  their simulation has, so an item poses and can be weight painted);
- bone weights painted on the mesh, copied to the simulation;
- fit: the grid of the game item shaped most like a drawable, stretched and fitted onto it
  (rdr_cloth_fit.py), with a check that the result does not split when the item walks;
- cloth from scratch: a simulation mesh built from a painted part of any drawable;
- straps and ropes: a narrow ladder down a hanging part (rdr_cloth_strap.py);
- transfer: the cloth of a similar game item (or .yld file) put on a drawable.

The last two write a complete cloth item, so what comes out is edited and exported exactly
like an imported one. The fields nobody can derive from a mesh (collision capsules, pin
radius, inflation, the unnamed ones) come from the game item it was made from.
"""

import heapq
import os
import tempfile
import xml.etree.ElementTree as ET
from typing import Optional

import bmesh
import bpy
import numpy as np
from bpy.props import BoolProperty, EnumProperty, FloatProperty, IntProperty, StringProperty
from bpy.types import Operator, Panel
from mathutils.kdtree import KDTree

from .. import logger
from ..lods import LODLevel
from ..sollumz_helper import find_sollumz_parent
from ..sollumz_properties import SollumType, SollumzGame
from . import rdr_cloth_fit as fit
from . import rdr_cloth_sim_build as build
from . import rdr_cloth_strap as strap
from .rdr_cloth_binding import (
    CLOTH_DRIVEN_ATTR,
    SAVED_SIM_TRIS_PROP,
    SAVED_SIM_VERTS_PROP,
    _parse_morph_positions,
    compute_cloth_bindings,
    find_cloth_sim_for_drawable,
    mesh_point_neighbors,
    reconstruct_bound_positions,
    write_morph_positions,
)

AREA_GROUP = "CLOTH AREA"

# The game draws cloth-driven vertices with the cloth version of a ped shader.
CLOTH_SHADERS = {
    "ped_standard": "ped_standard_cloth",
    "ped_standard_wrinkle": "ped_standard_cloth_wrinkle",
    "ped_standard_hair": "ped_standard_hair_cloth",
}
BINDING_REACH = 0.01    # a binding that lands further than this from its vertex cannot be used
BINDING_LIMIT = 0.03    # this far off, a vertex looks better left on the bones
# game items whose capsules and values suit a hanging part: worn at the hips or legs, or higher up
STRAP_DONORS = {"HIPS": "cs_micahbell_ms1_holster_belt_000", "HIPS_FEMALE": "cs_abigailroberts_fs1_belt_005",
                "CHEST": "mp_ambient_cult_necklace_mr1_000"}


# --------------------------------------------------------------------------------------------
# the drawable
# --------------------------------------------------------------------------------------------

def drawable_of(obj) -> Optional[bpy.types.Object]:
    if obj is None:
        return None
    capsule = getattr(obj, "sz_rdr_capsule", None)
    if capsule is not None and capsule.is_capsule:
        obj = capsule.sim
        if obj is None:
            return None
    if obj.get("sz_rdr_cloth_sim"):
        return obj.get("sz_rdr_cloth_drawable")
    if obj.sollum_type == SollumType.DRAWABLE:
        return obj
    return find_sollumz_parent(obj, SollumType.DRAWABLE)


def drawable_models(drawable_obj) -> list:
    return [o for o in drawable_obj.children_recursive
            if o.type == "MESH" and o.sollum_type == SollumType.DRAWABLE_MODEL]


def high_mesh(obj):
    """The mesh of the level that carries cloth."""
    lods = obj.sz_lods
    return lods.get_lod(LODLevel.HIGH).mesh or lods.get_lod(LODLevel.VERYHIGH).mesh or obj.data


def positions_of(mesh) -> np.ndarray:
    co = np.empty(len(mesh.vertices) * 3, dtype=np.float32)
    mesh.vertices.foreach_get("co", co)
    return co.reshape((-1, 3)).astype(np.float64)


def edges_of(mesh) -> np.ndarray:
    edges = np.empty(len(mesh.edges) * 2, dtype=np.int64)
    mesh.edges.foreach_get("vertices", edges)
    return edges.reshape((-1, 2))


def cloth_area(mesh) -> np.ndarray:
    attr = mesh.attributes.get(CLOTH_DRIVEN_ATTR)
    if attr is None or attr.domain != "POINT" or len(attr.data) != len(mesh.vertices):
        return np.zeros(len(mesh.vertices), dtype=bool)
    values = np.empty(len(mesh.vertices), dtype=bool if attr.data_type == "BOOLEAN" else np.int32)
    attr.data.foreach_get("value", values)
    return values != 0


def set_cloth_area(mesh, mask: np.ndarray):
    attr = mesh.attributes.get(CLOTH_DRIVEN_ATTR)
    if attr is None:
        attr = mesh.attributes.new(CLOTH_DRIVEN_ATTR, "INT", "POINT")
    attr.data.foreach_set("value", mask.astype(bool if attr.data_type == "BOOLEAN" else np.int32))


def _group_mask(obj, name: str) -> np.ndarray:
    """Vertices of the mesh in use with more than half weight in a group."""
    group = obj.vertex_groups.get(name)
    mesh = obj.data
    mask = np.zeros(len(mesh.vertices), dtype=bool)
    if group is None:
        return mask
    for v in mesh.vertices:
        mask[v.index] = any(g.group == group.index and g.weight > 0.5 for g in v.groups)
    return mask


# --------------------------------------------------------------------------------------------
# painting the cloth-driven area, and weights from the mesh to the simulation
# --------------------------------------------------------------------------------------------

def start_area_paint(obj):
    """The area is painted on the high level: Blender keeps vertex groups per mesh."""
    if obj.sz_lods.get_lod(LODLevel.HIGH).mesh is not None:
        obj.sz_lods.active_lod_level = LODLevel.HIGH
    group = obj.vertex_groups.get(AREA_GROUP)
    if group is None:
        group = obj.vertex_groups.new(name=AREA_GROUP)
        rows = np.nonzero(cloth_area(obj.data))[0]
        if len(rows):
            group.add([int(i) for i in rows], 1.0, "REPLACE")
    obj.vertex_groups.active_index = group.index
    return group


def apply_area(obj) -> Optional[int]:
    """Write the painted area to the mesh and drop the paint group. None if it was not painted."""
    group = obj.vertex_groups.get(AREA_GROUP)
    if group is None:
        return None
    mask = _group_mask(obj, AREA_GROUP)
    set_cloth_area(obj.data, mask)
    obj.vertex_groups.remove(group)
    return int(mask.sum())


def apply_all_areas(root_obj):
    """Before export: a paint group still on a mesh is what the user means."""
    for obj in [root_obj, *root_obj.children_recursive]:
        if obj.type == "MESH" and obj.vertex_groups.get(AREA_GROUP) is not None:
            if obj.mode != "OBJECT":
                logger.warning(f"'{obj.name}': leave weight paint mode to apply the painted cloth area.")
                continue
            apply_area(obj)


def _bone_names(armature) -> set:
    return {b.name for b in armature.data.bones} if armature else set()


def _is_bone_group(name: str, bones: set) -> bool:
    return name in bones or (name.startswith("BONE.#") and name[6:].isdecimal())


def _mesh_skin(drawable_obj, mask_by_obj=None) -> tuple[np.ndarray, list]:
    """Positions of the drawable's high vertices and each one's {bone group: weight}."""
    armature = next((o.find_armature() for o in drawable_models(drawable_obj) if o.find_armature()), None)
    bones = _bone_names(armature)
    positions, weights = [], []
    for obj in drawable_models(drawable_obj):
        mesh = high_mesh(obj)
        names = [g.name for g in obj.vertex_groups]
        mask = mask_by_obj.get(obj.name) if mask_by_obj is not None else None
        co = positions_of(mesh)
        for v in mesh.vertices:
            if mask is not None and not mask[v.index]:
                continue
            entry = {names[g.group]: g.weight for g in v.groups
                     if g.group < len(names) and g.weight > 0 and _is_bone_group(names[g.group], bones)}
            if entry:
                positions.append(co[v.index])
                weights.append(entry)
    return np.array(positions).reshape((-1, 3)), weights


def _tree(points: np.ndarray) -> KDTree:
    tree = KDTree(len(points))
    for k, p in enumerate(points):
        tree.insert(p, k)
    tree.balance()
    return tree


def sim_weights_from_mesh(sim_obj) -> int:
    """Copy the drawable's painted bone weights to its simulation vertices (the nearest mesh
    vertex for each). Export then writes them into the .yld's skinning."""
    drawable = sim_obj.get("sz_rdr_cloth_drawable")
    if drawable is None:
        return 0
    positions, weights = _mesh_skin(drawable)
    if not len(positions):
        return 0
    tree = _tree(positions)
    bones = _bone_names(build.item_armature(sim_obj))
    everything = range(len(sim_obj.data.vertices))
    for group in sim_obj.vertex_groups:
        if _is_bone_group(group.name, bones):
            group.remove(everything)
    matrix = sim_obj.matrix_world
    for v in sim_obj.data.vertices:
        entry = weights[tree.find(matrix @ v.co)[1]]
        for name, weight in entry.items():
            group = sim_obj.vertex_groups.get(name) or sim_obj.vertex_groups.new(name=name)
            group.add((v.index,), weight, "REPLACE")
    return len(sim_obj.data.vertices)


# --------------------------------------------------------------------------------------------
# game items to build from
# --------------------------------------------------------------------------------------------

def game_cloth_names() -> list:
    try:
        from ..ydd.rdr_game_cloth import _index
        return sorted(_index().get("ylds", {}))
    except Exception:
        return []


class Donor:
    """A cloth item to build from: its own dictionary (only that item) and what it holds."""

    def __init__(self, root: ET.Element, item: ET.Element):
        self.name = (item.findtext("Name") or "").strip()
        clothes = root.find("Clothes")
        for other in list(clothes):
            if other is not item:
                clothes.remove(other)
        self.root, self.item = root, item
        self.controller = item.find("Controller")
        if self.controller is None:
            raise ValueError(f"cloth item '{self.name}' has no controller")
        self.sim = build.OldSim(self.controller)
        self.points = _parse_morph_positions(self.controller.find("MorphController"))


def _donor_from_xml(path: str, name: str) -> Donor:
    root = ET.parse(path).getroot()
    clothes = root.find("Clothes")
    items = clothes.findall("Item") if clothes is not None else []
    if not items:
        raise ValueError(f"'{os.path.basename(path)}' holds no cloth")
    item = next((i for i in items if (i.findtext("Name") or "").strip().lower() == name.lower()), None)
    return Donor(root, item if item is not None else items[0])


def load_donor(source: str) -> Donor:
    """source: the name of a game cloth item, or a path to a .yld or .yld.xml."""
    source = source.strip().strip('"')
    if source.lower().endswith((".yld", ".yld.xml")) or os.path.isfile(source):
        path = bpy.path.abspath(source)
        if not os.path.isfile(path):
            raise ValueError(f"'{path}' does not exist")
        if not path.lower().endswith(".xml"):
            from .rdr_game_files import run_loose
            temp = tempfile.mkdtemp(prefix="sz_rdr_donor_")
            made = run_loose(temp, [path])
            if not made:
                raise ValueError("that .yld could not be converted (CodeX or OpenRDR2 is needed for binary files)")
            path = next(iter(made.values()))
        name = os.path.basename(path).split(".")[0]
        return _donor_from_xml(path, name)
    from ..ydd import rdr_game_cloth
    name = source.lower()
    copies = rdr_game_cloth._index().get("ylds", {}).get(name)
    if not copies:
        raise ValueError(f"the game has no cloth item named '{source}'")
    rdr_game_cloth._fetch(copies)
    for archive_path in reversed(copies):           # the newest copy
        path = rdr_game_cloth._cached_file(archive_path)
        if os.path.isfile(path):
            return _donor_from_xml(path, name)
    raise ValueError(f"'{source}' could not be fetched from the game (is CodeX or OpenRDR2 set up?)")


# --------------------------------------------------------------------------------------------
# making a cloth item
# --------------------------------------------------------------------------------------------

def _work_file(name: str) -> str:
    from .rdr_textures import cache_dir
    folder = os.path.join(cache_dir(), "cloth_made")
    os.makedirs(folder, exist_ok=True)
    return os.path.join(folder, f"{name}.yld.xml")


def _plain_name(name: str) -> str:
    """An object's name without Blender's .001."""
    head, _, tail = name.rpartition(".")
    return (head if head and tail.isdigit() else name).lower()


def _retire_old_sim(drawable_obj):
    old = find_cloth_sim_for_drawable(drawable_obj)
    if old is None:
        return
    old["sz_rdr_cloth_sim"] = False
    if not old.name.endswith("_old"):
        old.name += "_old"
    old.hide_set(True)


def change_shader_keeping(material, shader: str):
    """Rebuild the material with another ped shader, keeping its textures and values."""
    from .shader_materials import create_shader

    filename = material.shader_properties.filename
    base = filename.replace(".sps", "")
    kept = {}
    for node in material.node_tree.nodes:
        if isinstance(node, bpy.types.ShaderNodeTexImage) and node.image is not None:
            outfit = {k: node[k] for k in ("sz_outfit_image", "sz_outfit_original") if k in node}
            kept[node.name] = ("image", node.image, (node.texture_properties.embedded, outfit))
        elif node.bl_idname == "SOLLUMZ_NT_SHADER_Parameter":
            kept[node.name] = ("values", [output.default_value for output in node.outputs], None)
    create_shader(filename.replace(base, shader), SollumzGame.RDR, in_place_material=material)
    for node_name, (kind, value, more) in kept.items():
        node = material.node_tree.nodes.get(node_name)
        if node is None:
            continue
        if kind == "image" and isinstance(node, bpy.types.ShaderNodeTexImage):
            node.image = value
            node.texture_properties.embedded = more[0]
            for key, held in more[1].items():
                node[key] = held
        elif kind == "values" and len(node.outputs) == len(value):
            for i, v in enumerate(value):
                node.set(i, v)


def convert_to_cloth_shaders(obj, mesh, mask: np.ndarray) -> list:
    """Give the materials on the cloth area the game's cloth shader, keeping their textures
    and values. Returns the names of materials with no cloth version."""
    used = {p.material_index for p in mesh.polygons if any(mask[v] for v in p.vertices)}
    missing = []
    for index in used:
        material = mesh.materials[index] if index < len(mesh.materials) else None
        if material is None:
            continue
        base = material.shader_properties.filename.replace(".sps", "")
        if "cloth" in base or "cutout" in base:     # the game has cloth on cutout geometry too
            continue
        target = CLOTH_SHADERS.get(base)
        if target is None:
            missing.append(f"{material.name} ({base})")
            continue
        change_shader_keeping(material, target)
    return missing


def create_cloth(context, drawable_obj, masks: dict, sim_verts: np.ndarray, sim_tris: np.ndarray,
                 pinned: np.ndarray, skin: list, donor: Donor, allowed=None) -> dict:
    """Give the drawable a cloth item made of this simulation mesh, on these vertices
    (masks: object name -> bool per high vertex). skin: per sim vertex {bone group: weight}.
    allowed: optional function (points, sim triangles) -> which triangles each point may follow."""
    from .mesh_builder import MeshBuilder

    models = [o for o in drawable_models(drawable_obj) if o.name in masks and masks[o.name].any()]
    if not models:
        raise ValueError("no vertex would follow the cloth")
    head, _, tail = drawable_obj.name.rpartition(".")
    name = (head if head and tail.isdigit() else drawable_obj.name).lower()     # without Blender's .001
    unnamed = name.endswith(".#dd")       # the source gave this drawable no name of its own
    name = name.removesuffix(".#dd")      # a file format suffix, not part of the name the game looks up
    file_name = name
    dictionary = drawable_obj.parent
    if dictionary is not None and dictionary.sollum_type == SollumType.DRAWABLE_DICTIONARY and len(
            [c for c in dictionary.children_recursive if c.sollum_type == SollumType.DRAWABLE]) == 1:
        file_name = _plain_name(dictionary.name)
        if unnamed:                       # worn under the file's name: give it that name
            name = drawable_obj.name = file_name

    donor.item.find("Name").text = name
    title = donor.controller.find("Name")
    if title is not None:
        title.text = f"CLOTHSIM_{name}"

    _retire_old_sim(drawable_obj)
    mesh = bpy.data.meshes.new(f"{name}_cloth_sim")
    mesh.from_pydata([tuple(v) for v in sim_verts], [], [tuple(int(i) for i in t) for t in sim_tris])
    mesh.validate()
    sim_obj = bpy.data.objects.new(mesh.name, mesh)
    context.scene.collection.objects.link(sim_obj)
    sim_obj.display_type = "WIRE"
    sim_obj["sz_rdr_cloth_sim"] = True
    sim_obj["sz_rdr_cloth_name"] = name
    sim_obj["sz_rdr_cloth_drawable"] = drawable_obj
    sim_obj["sz_cloth_yld_path"] = _work_file(file_name)

    group = sim_obj.vertex_groups.new(name=build.PINNED_GROUP)
    rows = [int(i) for i in np.nonzero(pinned)[0]]
    if rows:
        group.add(rows, 1.0, "REPLACE")
    for vertex, entry in enumerate(skin):
        for bone, weight in entry.items():
            g = sim_obj.vertex_groups.get(bone) or sim_obj.vertex_groups.new(name=bone)
            g.add((vertex,), weight, "REPLACE")

    build.put_pinned_first(sim_obj, pinned)
    sim_obj["sz_cloth_pinned_count"] = int(pinned.sum())
    sim_obj["sz_cloth_tri_indices"] = [int(i) for i in build.mesh_triangles(sim_obj.data).ravel()]
    summary = build.rebuild_controller(donor.controller, sim_obj)

    verts = build.sim_positions(sim_obj)
    tris = build.mesh_triangles(sim_obj.data)
    saved_verts = [float(x) for x in verts.ravel()]
    saved_tris = [int(i) for i in tris.ravel()]
    all_points, unreachable, skipped, shaderless = [], 0, 0, []
    for obj in drawable_models(drawable_obj):
        target = high_mesh(obj)
        mask = masks.get(obj.name)
        if mask is None or not mask.any():
            if target.attributes.get(CLOTH_DRIVEN_ATTR) is not None:
                set_cloth_area(target, np.zeros(len(target.vertices), dtype=bool))
            continue
        positions = positions_of(target)
        for _ in range(2):
            points = positions[mask]
            neighbors = mesh_point_neighbors(positions, edges_of(target), mask)
            weights, indices, _ = compute_cloth_bindings(points, verts, tris, neighbors,
                                                         allowed(points, tris) if allowed else None)
            error = np.linalg.norm(reconstruct_bound_positions(weights, indices, verts) - points, axis=1)
            if not (error > BINDING_LIMIT).any():
                break
            mask = mask.copy()
            mask[np.nonzero(mask)[0][error > BINDING_LIMIT]] = False
            skipped += int((error > BINDING_LIMIT).sum())
        unreachable += int((error > BINDING_REACH).sum())
        full_w = np.zeros((len(target.vertices), 4), dtype=np.int64)
        full_i = np.zeros((len(target.vertices), 4), dtype=np.int64)
        full_w[mask], full_i[mask] = weights, indices
        set_cloth_area(target, mask)
        MeshBuilder._store_cloth_bindings(None, target, mask, full_i, full_w)
        obj[SAVED_SIM_VERTS_PROP] = saved_verts
        obj[SAVED_SIM_TRIS_PROP] = saved_tris
        shaderless += convert_to_cloth_shaders(obj, target, mask)
        all_points.append(points)

    write_morph_positions(donor.controller, np.concatenate(all_points))
    text = ET.tostring(donor.root, encoding="unicode")
    sim_obj["sz_cloth_yld_source"] = text
    with open(sim_obj["sz_cloth_yld_path"], "w", encoding="utf-8") as f:
        f.write(text)

    summary.update(sim=sim_obj, name=name, driven=int(sum(len(p) for p in all_points)),
                   unreachable=unreachable, skipped=skipped, shaderless=shaderless, donor=donor.name)
    return summary


# ---- from a painted area ---------------------------------------------------------------------

def _region_mesh(models: list, masks: dict, target_verts: int, extra=()) -> tuple[np.ndarray, np.ndarray]:
    """An even, light triangle mesh over the masked faces (plus the ring around them, so the
    area's edge still lies on the simulation). Simulations behave badly with slivers, which
    decimation produces, so points are spread evenly over the surface and joined the way the
    surface connects them. extra: places that also need a point (nearer than the spacing)."""
    bm = bmesh.new()
    for obj in models:
        mask = masks.get(obj.name)
        if mask is None or not mask.any():
            continue
        mesh = high_mesh(obj)
        co = positions_of(mesh)
        made = {}
        for polygon in mesh.polygons:
            if not any(mask[v] for v in polygon.vertices):
                continue
            corners = []
            for v in polygon.vertices:
                if v not in made:
                    made[v] = bm.verts.new(co[v])
                corners.append(made[v])
            try:
                bm.faces.new(corners)
            except ValueError:
                pass                                # the same face twice
    if not bm.faces:
        bm.free()
        raise ValueError("the painted area covers no faces")
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=0.001)      # UV and normal seams
    bmesh.ops.triangulate(bm, faces=bm.faces)

    # about how far apart the points will be; the surface is cut finer than that first
    spacing = float(np.sqrt(sum(f.calc_area() for f in bm.faces) / target_verts * 1.155))
    for _ in range(6):
        long_edges = [e for e in bm.edges if e.calc_length() > spacing * 0.34]
        if not long_edges or len(bm.verts) > 40000:
            break
        bmesh.ops.subdivide_edges(bm, edges=long_edges, cuts=1)
        bmesh.ops.triangulate(bm, faces=bm.faces)
    bm.verts.index_update()
    verts = np.array([v.co for v in bm.verts], dtype=np.float64)
    faces = [tuple(v.index for v in f.verts) for f in bm.faces]
    neighbors = [[(e.other_vert(v).index, e.calc_length()) for e in v.link_edges] for v in bm.verts]
    border = [v.index for v in bm.verts if v.is_boundary]
    bm.free()

    first = []
    if len(extra):
        tree = _tree(verts)
        first = [tree.find(p)[1] for p in extra]
    owner = _spread_points(verts, neighbors, border, target_verts, spacing, first)
    return _join_points(verts, faces, owner)


def _spread_points(verts: np.ndarray, neighbors: list, border: list, count: int,
                   spacing: float, first=()) -> np.ndarray:
    """Pick up to count vertices spread evenly over the surface (each next one the furthest
    from those picked, measured along the mesh), the open edges first. Returns for every
    vertex the picked vertex it belongs to."""
    distance = np.full(len(verts), np.inf)
    owner = np.full(len(verts), -1, dtype=np.int64)

    def pick(start: int):
        distance[start], owner[start] = 0.0, start
        queue = [(0.0, start)]
        while queue:
            d, v = heapq.heappop(queue)
            if d > distance[v]:
                continue
            for other, length in neighbors[v]:
                if d + length < distance[other]:
                    distance[other], owner[other] = d + length, start
                    heapq.heappush(queue, (d + length, other))

    picked = 0
    if border:                                   # or the area's edge would be left outside
        edge = np.array(border)
        pick(int(edge[np.argmax(verts[edge, 2])]))
        picked = 1
        while picked < count * 0.6:
            furthest = int(edge[np.argmax(distance[edge])])
            if distance[furthest] <= spacing:
                break
            pick(furthest)
            picked += 1
    for vertex in first:
        if distance[vertex] > spacing * 0.3:
            pick(int(vertex))
            count += 1
            picked += 1
    while picked < count:
        furthest = int(np.argmax(distance))      # unreached pieces are infinitely far: first
        if distance[furthest] == 0:
            break
        pick(furthest)
        picked += 1
    return owner


def _join_points(verts: np.ndarray, faces: list, owner: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Triangles between picked points: every face whose corners belong to three different
    ones, turned the way the surface faces."""
    triangles, seen, edges = [], set(), {}
    for face in faces:
        a, b, c = (int(owner[v]) for v in face)
        key = tuple(sorted((a, b, c)))
        if min(a, b, c) < 0 or len(set(key)) < 3 or key in seen:
            continue
        sides = [tuple(sorted(side)) for side in ((a, b), (b, c), (c, a))]
        if any(edges.get(side, 0) >= 2 for side in sides):
            continue                             # a third triangle on an edge
        seen.add(key)
        for side in sides:
            edges[side] = edges.get(side, 0) + 1
        surface = np.cross(verts[face[1]] - verts[face[0]], verts[face[2]] - verts[face[0]])
        if np.dot(np.cross(verts[b] - verts[a], verts[c] - verts[a]), surface) < 0:
            b, c = c, b
        triangles.append((a, b, c))
    if not triangles:
        raise ValueError("the painted area is too small for a simulation")
    triangles = np.array(triangles, dtype=np.int64)
    used = np.unique(triangles)
    remap = np.full(len(verts), -1, dtype=np.int64)
    remap[used] = np.arange(len(used))
    return verts[used], remap[triangles]


def _attachment_points(models: list, masks: dict) -> np.ndarray:
    """Where the area joins the rest of the drawable (by position: meshes are split at seams)."""
    inside, outside = {}, set()
    for obj in models:
        mesh = high_mesh(obj)
        co = positions_of(mesh)
        mask = masks.get(obj.name)
        keys = [tuple(np.round(p, 3)) for p in co]
        if mask is None or not mask.any():
            outside.update(keys)
            continue
        for i, key in enumerate(keys):
            if mask[i]:
                inside[key] = co[i]
            else:
                outside.add(key)
        for a, b in edges_of(mesh):
            if mask[a] != mask[b]:
                i = a if mask[a] else b
                outside.add(keys[i])
    return np.array([p for key, p in inside.items() if key in outside]).reshape((-1, 3))


def cloth_from_area(context, drawable_obj, donor_source: str, sim_vertices: int = 150) -> dict:
    models = drawable_models(drawable_obj)
    for obj in models:
        apply_area(obj)
    masks = {o.name: cloth_area(high_mesh(o)) for o in models}
    if not any(m.any() for m in masks.values()):
        raise ValueError("paint the cloth area first (Paint Cloth Area)")
    donor = load_donor(donor_source)
    cloth_points = np.concatenate([positions_of(high_mesh(o))[masks[o.name]] for o in models])
    extra = np.zeros((0, 3))
    for _ in range(4):          # folds and hems can need points closer than the even spacing
        verts, tris = _region_mesh(models, masks, sim_vertices, extra)
        weights, indices, _ = compute_cloth_bindings(cloth_points, verts, tris)
        error = np.linalg.norm(reconstruct_bound_positions(weights, indices, verts) - cloth_points, axis=1)
        bad = error > BINDING_REACH
        if not bad.any():
            break
        extra = np.concatenate([extra, cloth_points[bad][np.argsort(-error[bad])]])

    border = _attachment_points(models, masks)
    edge = np.median(np.linalg.norm(verts[tris[:, 0]] - verts[tris[:, 1]], axis=1))
    if len(border):
        tree = _tree(border)
        pinned = np.array([tree.find(v)[2] <= edge * 0.75 for v in verts])
    else:                                           # the whole piece: hang it from its top
        height = verts[:, 2].max() - verts[:, 2].min()
        pinned = verts[:, 2] >= verts[:, 2].max() - height * 0.12
    if pinned.all():
        raise ValueError("every simulation point would be pinned: paint a larger area")
    if not pinned.any():
        pinned[np.argmax(verts[:, 2])] = True

    positions, weights = _mesh_skin(drawable_obj, masks)
    if not len(positions):
        positions, weights = _mesh_skin(drawable_obj)
    skin = []
    if len(positions):
        tree = _tree(positions)
        skin = [weights[tree.find(v)[1]] for v in verts]
    return create_cloth(context, drawable_obj, masks, verts, tris, pinned, skin, donor)


# ---- a strap or rope -----------------------------------------------------------------------------

def _fine_surface(models: list, masks: dict, attach: np.ndarray, edge: float) -> tuple:
    """(points, triangles, held) of the masked faces welded and cut to edges no longer than edge."""
    bm = bmesh.new()
    flag = bm.verts.layers.float.new("held")
    near = _tree(attach) if len(attach) else None
    for obj in models:
        mask = masks.get(obj.name)
        if mask is None or not mask.any():
            continue
        mesh = high_mesh(obj)
        co = positions_of(mesh)
        made = {}
        for polygon in mesh.polygons:
            if not all(mask[v] for v in polygon.vertices):
                continue
            corners = []
            for v in polygon.vertices:
                if v not in made:
                    made[v] = bm.verts.new(co[v])
                    made[v][flag] = 1.0 if near is not None and near.find(co[v])[2] < 1e-3 else 0.0
                corners.append(made[v])
            try:
                bm.faces.new(corners)
            except ValueError:
                pass                                # the same face twice
    if not bm.faces:
        bm.free()
        raise ValueError("the painted area covers no whole faces")
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=0.0005)     # UV and normal seams
    bmesh.ops.triangulate(bm, faces=bm.faces)
    for _ in range(8):
        long_edges = [e for e in bm.edges if e.calc_length() > edge]
        if not long_edges or len(bm.verts) > 40000:
            break
        bmesh.ops.subdivide_edges(bm, edges=long_edges, cuts=1)
        bmesh.ops.triangulate(bm, faces=bm.faces)
    bm.verts.index_update()
    points = np.array([v.co for v in bm.verts], dtype=np.float64)
    faces = np.array([[v.index for v in f.verts] for f in bm.faces], dtype=np.int64)
    held = np.array([v[flag] > 0.99 for v in bm.verts])
    bm.free()
    return points, faces, held


def _strap_donor(drawable_obj, skin: list, pinned: np.ndarray) -> str:
    """Which game item's capsules fit where this one is held."""
    votes = {}
    for entry, held in zip(skin, pinned):
        if held:
            for bone, weight in entry.items():
                votes[bone] = votes.get(bone, 0.0) + weight
    top = max(votes, key=votes.get) if votes else ""
    if any(part in top.upper() for part in ("NECK", "HEAD", "CLAVICLE", "SPINE2", "SPINE3", "SPINE4", "SPINE5")):
        return STRAP_DONORS["CHEST"]
    female = any(tag in drawable_obj.name.lower() for tag in ("_fr1_", "_fs1_"))
    return STRAP_DONORS["HIPS_FEMALE" if female else "HIPS"]


def strap_cloth(context, drawable_obj, donor_source: str = "", spacing: float = 0.04,
                looseness: float = 1.5) -> dict:
    """Cloth for a hanging part: the painted area, or the whole item when nothing is marked."""
    from . import rdr_cloth_values as values

    models = drawable_models(drawable_obj)
    if not models:
        raise ValueError("select a drawable")
    for obj in models:
        apply_area(obj)
    masks = {o.name: cloth_area(high_mesh(o)) for o in models}
    if not any(m.any() for m in masks.values()):
        masks = {o.name: np.ones(len(high_mesh(o).vertices), dtype=bool) for o in models}
    attach = _attachment_points(models, masks)
    points, faces, held = _fine_surface(models, masks, attach, spacing / 3)
    grid = strap.strap_grid(points, faces, held, spacing)
    verts, tris, pinned = grid["verts"], grid["tris"], grid["pinned"]

    positions, weights = _mesh_skin(drawable_obj, masks)
    if not len(positions):
        positions, weights = _mesh_skin(drawable_obj)
    if not len(positions):
        raise ValueError("the item has no bone weights: weight it to the bone it hangs from first")
    tree = _tree(positions)
    skin = [weights[tree.find(v)[1]] for v in verts]

    donor = load_donor(donor_source or _strap_donor(drawable_obj, skin, pinned))
    order = np.r_[np.nonzero(pinned)[0], np.nonzero(~pinned)[0]]          # pinned points go first
    surface = _tree(points)

    def own_strip(vertices, sim_tris):
        # each vertex follows the stretch of strip laid along it, not a loop that runs close beside it
        home = grid["home"][[surface.find(v)[1] for v in vertices]]
        rungs = order[sim_tris] // 2
        return (rungs[None] == home[:, None, None]).any(axis=2)

    result = create_cloth(context, drawable_obj, masks, verts, tris, pinned, skin, donor, own_strip)

    # the values of this shape, not of the donor's points that happened to be nearest
    sim_obj = result["sim"]
    values.ensure_point_values(sim_obj)
    radius = strap.swing_radius(grid["along"][order], pinned[order], looseness)
    for key, given in (("pin_radius", radius), ("weight", np.zeros(len(order)))):
        name = values.VALUES[key][0]
        attribute = sim_obj.data.attributes.get(name) or sim_obj.data.attributes.new(name, "FLOAT", "POINT")
        attribute.data.foreach_set("value", given.astype(np.float32))
    root = ET.fromstring(sim_obj["sz_cloth_yld_source"])
    for item in root.find("Clothes"):
        if (item.findtext("Name") or "").strip() == result["name"]:
            values.write_point_values(item.find("Controller"), sim_obj)
    text = ET.tostring(root, encoding="unicode")
    sim_obj["sz_cloth_yld_source"] = text
    with open(sim_obj["sz_cloth_yld_path"], "w", encoding="utf-8") as f:
        f.write(text)
    result["widest"] = grid["widest"]
    return result


# ---- from a similar item -----------------------------------------------------------------------

def transfer_cloth(context, drawable_obj, donor_source: str, fit: bool = True, reach: float = 0.03) -> dict:
    models = drawable_models(drawable_obj)
    if not models:
        raise ValueError("select a drawable")
    donor = load_donor(donor_source)
    sim = donor.sim
    if not len(donor.points) or not sim.n:
        raise ValueError(f"'{donor.name}' does not list where its cloth is")

    points = donor.points.copy()
    verts = sim.positions.copy()
    target = np.concatenate([positions_of(high_mesh(o)) for o in models])
    if fit:
        tree = _tree(target)
        moves = np.zeros_like(points)
        near = np.zeros(len(points), dtype=bool)
        for k, p in enumerate(points):
            co, _, distance = tree.find(p)
            if distance <= 0.15:
                moves[k] = np.array(co) - p
                near[k] = True
        if near.any():
            moved = points[near]
            donor_tree = _tree(moved)
            for i, v in enumerate(verts):           # each sim point moves as the cloth around it does
                found = donor_tree.find_n(v, 12)
                w = np.array([1.0 / (d + 0.02) for _, _, d in found])
                verts[i] = v + (moves[near][[n for _, n, _ in found]] * w[:, None]).sum(axis=0) / w.sum()
            points = points + moves

    cover = _tree(points)
    masks = {}
    for obj in models:
        positions = positions_of(high_mesh(obj))
        mask = np.array([cover.find(p)[2] <= reach for p in positions])
        rows = np.nonzero(mask)[0]
        if len(rows):
            weights, indices, _ = compute_cloth_bindings(positions[rows], verts, sim.tris)
            error = np.linalg.norm(reconstruct_bound_positions(weights, indices, verts) - positions[rows], axis=1)
            mask[rows[error > BINDING_REACH]] = False
        masks[obj.name] = mask
    if not any(m.any() for m in masks.values()):
        raise ValueError(f"nothing on this drawable is where the cloth of '{donor.name}' is: "
                         f"the items are not similar enough, or try a larger reach")

    pinned = np.arange(sim.n) < sim.pinned
    return create_cloth(context, drawable_obj, masks, verts, sim.tris, pinned, _donor_skin(donor, models), donor)


def _donor_skin(donor: Donor, models: list) -> list:
    """The donor's sim skinning as {bone group: weight} per point, by this drawable's bone names."""
    sim = donor.sim
    by_tag = sim.skin_by_tag()
    armature = next((o.find_armature() for o in models if o.find_armature()), None)
    name_by_tag = {int(b.bone_properties.tag): b.name for b in armature.data.bones} if armature else {}
    return [{name_by_tag.get(tag, f"BONE.#{tag}"): float(by_tag[i, k])
             for k, tag in enumerate(sim.bone_ids) if by_tag[i, k] > 0} for i in range(sim.n)]


# ---- fitted from the game item shaped most like it --------------------------------------------

def _garment_parts(drawable_obj) -> list:
    """[(object, high vertex positions, bool per vertex: not hanging off an arm)]."""
    parts = []
    for obj in drawable_models(drawable_obj):
        if obj.sz_lods.get_lod(LODLevel.HIGH).mesh is not None:
            obj.sz_lods.active_lod_level = LODLevel.HIGH        # vertex groups are per mesh
        mesh = high_mesh(obj)
        arms = {g.index for g in obj.vertex_groups if any(k in g.name.upper() for k in fit.ARM_BONES)}
        free = np.ones(len(mesh.vertices), dtype=bool)
        if arms:
            for v in mesh.vertices:
                total = sum(g.weight for g in v.groups)
                if total > 0:
                    free[v.index] = sum(g.weight for g in v.groups if g.group in arms) < total * 0.5
        parts.append((obj, positions_of(mesh), free))
    return parts


def find_game_cloth(drawable_obj) -> list:
    """The game items whose cloth is shaped most like this drawable, best first."""
    for obj in drawable_models(drawable_obj):
        apply_area(obj)
    parts = _garment_parts(drawable_obj)
    if not parts:
        raise ValueError("select a drawable")
    if not fit.shapes():
        raise ValueError("the add-on's list of game cloth shapes is missing")
    return fit.rank(np.concatenate([positions[free] for _, positions, free in parts]))


def _plan_fit(parts: list, donor: Donor, only_painted: bool) -> tuple[np.ndarray, dict, float]:
    """The donor's grid on this item: (positions, {object name: vertices to drive}, length factor)."""
    sim = donor.sim
    if not 0 < sim.pinned < sim.n:
        raise ValueError(f"the cloth of '{donor.name}' does not hang from pinned points")
    waist = fit.waist_of(sim.positions, sim.pinned)
    painted = {obj.name: cloth_area(high_mesh(obj)) for obj, _, _ in parts}
    if only_painted and not any(m.any() for m in painted.values()):
        raise ValueError("paint the cloth area first (Paint Cloth Area)")
    masks = {obj.name: (painted[obj.name] if only_painted else free) & (positions[:, 2] <= waist + fit.WAIST_SLACK)
             for obj, positions, free in parts}
    target = np.concatenate([positions[masks[obj.name]] for obj, positions, _ in parts])
    if len(target) < 30:
        raise ValueError(f"too little of this item hangs below where the cloth of '{donor.name}' starts")
    factor = (waist - target[:, 2].min()) / (waist - sim.positions[:, 2].min())
    if not fit.MIN_STRETCH <= factor <= fit.MAX_STRETCH:
        raise ValueError(f"'{donor.name}' is too {'short' if factor > 1 else 'long'} for this item: pick another")

    verts = fit.stretch(sim.positions, waist, factor)
    verts = fit.fit_grid(verts, sim.tris, sim.pinned, target, _tree)
    return fit.nudge_to_reach(verts, sim.tris, sim.pinned, target), masks, float(factor)


def _planned_tear(parts: list, masks: dict, verts: np.ndarray, donor: Donor) -> dict:
    """The tear check of a fit that has not been applied, binding the way create_cloth does. With a
    skeleton the item is walked, run and turned; without one the cloth is only swung."""
    from . import rdr_cloth_preview as preview

    tris, meshes, bound = donor.sim.tris, [], []
    for obj, positions, _ in parts:
        mask, edges = masks[obj.name], edges_of(high_mesh(obj))
        for _ in range(2):
            if not mask.any():
                break
            points = positions[mask]
            neighbors = mesh_point_neighbors(positions, edges, mask)
            weights, indices, _ = compute_cloth_bindings(points, verts, tris, neighbors)
            error = np.linalg.norm(reconstruct_bound_positions(weights, indices, verts) - points, axis=1)
            if not (error > BINDING_LIMIT).any():
                meshes.append((positions, edges, weights, indices, mask))
                bound.append((obj, (mask, weights, indices)))
                break
            mask = mask.copy()
            mask[np.nonzero(mask)[0][error > BINDING_LIMIT]] = False
    armature = next((obj.find_armature() for obj, _, _ in parts if obj.find_armature()), None)
    if armature is None or not bound:
        return fit.tear_check(meshes, verts, donor.sim.pinned)
    skeleton = preview.Skeleton(armature)
    into = np.array(armature.matrix_world.inverted() @ bound[0][0].matrix_world)      # the sim's space
    cloth = preview.donor_cloth(donor, verts @ into[:3, :3].T + into[:3, 3], skeleton, armature)
    moving = [preview.Mesh(obj, skeleton, armature, None, tris, True, binding) for obj, binding in bound]
    return preview.pull_apart(skeleton, cloth, moving)


def _best_donor(parts: list, names: list, only_painted: bool) -> str:
    """The first of these game items whose fitted cloth does not tear, else the one that tears least."""
    from ..ydd import rdr_game_cloth

    copies = rdr_game_cloth._index().get("ylds", {})
    rdr_game_cloth._fetch([c for name in names for c in copies.get(name, [])])     # one run of the tool
    best, problem = None, None
    for name in names:
        try:
            donor = load_donor(name)
            verts, masks, _ = _plan_fit(parts, donor, only_painted)
        except ValueError as e:
            problem = e
            continue
        tear = _planned_tear(parts, masks, verts, donor)
        logger.info(f"Cloth fit: '{name}' splits {tear['torn']} edges, worst {tear['worst'] * 100:.1f} cm")
        score = (tear["torn"], tear["worst"])
        if best is None or score < best[0]:
            best = (score, name)
        if not tear["torn"]:
            break
    if best is None:
        raise problem
    return best[1]


def fit_game_cloth(context, drawable_obj, donor_source: str = "", only_painted: bool = False) -> dict:
    matches = None
    if not donor_source:
        matches = find_game_cloth(drawable_obj)
        if not matches:
            raise ValueError("no game cloth is shaped like this item; try Transfer Cloth From Item")
    for obj in drawable_models(drawable_obj):
        apply_area(obj)
    parts = _garment_parts(drawable_obj)
    if matches:
        donor_source = _best_donor(parts, [m["name"] for m in matches[:5]], only_painted)
    donor = load_donor(donor_source)
    sim = donor.sim
    verts, masks, factor = _plan_fit(parts, donor, only_painted)
    models = drawable_models(drawable_obj)
    pinned = np.arange(sim.n) < sim.pinned
    result = create_cloth(context, drawable_obj, masks, verts, sim.tris, pinned, _donor_skin(donor, models), donor)
    result["stretch"] = factor
    result.update(check_cloth_tearing(drawable_obj))
    return result


def check_cloth_tearing(drawable_obj) -> dict:
    """Walk, run and turn the item and count the mesh edges that come apart. Without a skeleton (or
    the data to simulate) the cloth is only swung."""
    sim_obj = find_cloth_sim_for_drawable(drawable_obj)
    if sim_obj is None or sim_obj.type != "MESH":
        raise ValueError("this item has no cloth")
    pinned = int(sim_obj.get("sz_cloth_pinned_count", 0))
    if not pinned:
        ctrl = build.template_controller(sim_obj)
        pinned = build.OldSim(ctrl).pinned if ctrl is not None else 0
    verts = build.sim_positions(sim_obj)
    if not 0 < pinned < len(verts):
        raise ValueError("the simulation mesh has no pinned points to swing from")
    tris = build.mesh_triangles(sim_obj.data)
    meshes = []
    for obj in drawable_models(drawable_obj):
        apply_area(obj)
        mesh = high_mesh(obj)
        mask = cloth_area(mesh)
        if not mask.any():
            continue
        positions, edges = positions_of(mesh), edges_of(mesh)
        neighbors = mesh_point_neighbors(positions, edges, mask)
        weights, indices, _ = compute_cloth_bindings(positions[mask], verts, tris, neighbors)
        meshes.append((positions, edges, weights, indices, mask))
    if not meshes:
        raise ValueError("no vertex follows the cloth")
    from . import rdr_cloth_preview as preview

    models = drawable_models(drawable_obj)
    armature = next((o.find_armature() for o in models if o.find_armature()), None)
    if armature is not None:
        try:
            skeleton = preview.Skeleton(armature)
            cloth = preview.load_cloth(sim_obj, skeleton, armature)
            moving = [preview.Mesh(o, skeleton, armature, cloth.rest, tris, True, sim_obj=sim_obj) for o in models]
            return preview.pull_apart(skeleton, cloth, moving)
        except ValueError as e:
            logger.warning(f"Cloth: cannot simulate the movement ({e}), only swinging it")
    return fit.tear_check(meshes, verts, pinned)


# --------------------------------------------------------------------------------------------
# operators and panel
# --------------------------------------------------------------------------------------------

def _summary(result: dict) -> str:
    text = (f"Cloth '{result['name']}' made from '{result['donor']}': {result['driven']} vertices follow "
            f"{result['vertices']} simulation points ({result['pinned']} pinned)")
    if result["unreachable"]:
        text += f"; {result['unreachable']} vertices are a little off the simulation mesh and will sit on it"
    if result["skipped"]:
        text += f"; {result['skipped']} it cannot reach stay on the bones"
    if result["shaderless"]:
        text += f"; no cloth shader for: {', '.join(result['shaderless'][:3])}"
    return text


def _search_names(self, context, edit_text: str):
    text = edit_text.lower()
    return [n for n in game_cloth_names() if text in n][:60]


class _DrawableOperator:
    @classmethod
    def poll(cls, context):
        return drawable_of(context.active_object) is not None


class SOLLUMZ_OT_rdr_cloth_paint_area(Operator):
    bl_idname = "sollumz.rdr_cloth_paint_area"
    bl_label = "Paint Cloth Area"
    bl_description = ("Weight paint which vertices the cloth simulation drives: weight 1 is cloth, 0 follows "
                      "the bones. Press Apply Cloth Area when done")
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        return obj is not None and obj.type == "MESH" and obj.sollum_type == SollumType.DRAWABLE_MODEL

    def execute(self, context):
        obj = context.active_object
        start_area_paint(obj)
        bpy.ops.object.mode_set(mode="WEIGHT_PAINT")
        return {"FINISHED"}


class SOLLUMZ_OT_rdr_cloth_apply_area(Operator):
    bl_idname = "sollumz.rdr_cloth_apply_area"
    bl_label = "Apply Cloth Area"
    bl_description = "Make the painted area the cloth-driven vertices and remove the paint group"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        return obj is not None and obj.type == "MESH" and obj.vertex_groups.get(AREA_GROUP) is not None

    def execute(self, context):
        obj = context.active_object
        if obj.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")
        count = apply_area(obj)
        self.report({"INFO"}, f"{count} vertices follow the cloth")
        return {"FINISHED"}


class SOLLUMZ_OT_rdr_cloth_sim_weights(_DrawableOperator, Operator):
    bl_idname = "sollumz.rdr_cloth_sim_weights"
    bl_label = "Sim Weights From Mesh"
    bl_description = "Copy the drawable's painted bone weights onto its cloth simulation mesh"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        sim = find_cloth_sim_for_drawable(drawable_of(context.active_object))
        count = sim_weights_from_mesh(sim) if sim is not None else 0
        if not count:
            self.report({"WARNING"}, "This drawable has no cloth simulation mesh or no bone weights")
            return {"CANCELLED"}
        self.report({"INFO"}, f"Weighted {count} simulation points from the mesh")
        return {"FINISHED"}


class SOLLUMZ_OT_rdr_cloth_create(_DrawableOperator, Operator):
    bl_idname = "sollumz.rdr_cloth_create"
    bl_label = "Make Cloth From Painted Area"
    bl_description = ("Build a new cloth simulation under the painted cloth area: pinned where it joins the "
                      "rest of the item, skinned like the mesh")
    bl_options = {"REGISTER", "UNDO"}

    donor: StringProperty(
        name="Settings From", search=_search_names, search_options={"SUGGESTION"},
        description="Game cloth item (or .yld file) whose collision capsules and physics values to use. "
                    "Pick one worn like yours, a coat for a coat")
    sim_vertices: IntProperty(name="Simulation Points", default=150, min=20, max=600,
                              description="More points bend more finely and cost more; game coats use 100 to 280")

    def invoke(self, context, event):
        return context.window_manager.invoke_props_dialog(self, width=420)

    def execute(self, context):
        if context.active_object.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")
        if not self.donor.strip():
            self.report({"ERROR"}, "Choose the game cloth item to take the settings from")
            return {"CANCELLED"}
        try:
            result = cloth_from_area(context, drawable_of(context.active_object), self.donor, self.sim_vertices)
        except ValueError as e:
            self.report({"ERROR"}, f"Cloth: {e}")
            return {"CANCELLED"}
        self.report({"WARNING" if result["unreachable"] or result["shaderless"] else "INFO"}, _summary(result))
        return {"FINISHED"}


class SOLLUMZ_OT_rdr_cloth_strap(_DrawableOperator, Operator):
    bl_idname = "sollumz.rdr_cloth_strap"
    bl_label = "Make Strap Or Rope Cloth"
    bl_description = ("Cloth for something that hangs (a strap, tie, tassel, cord, rope end): a narrow grid down "
                      "the painted area, or the whole item if nothing is painted. Held where it joins the rest, "
                      "or by its top. Replaces any cloth the item has")
    bl_options = {"REGISTER", "UNDO"}

    spacing: FloatProperty(name="Segment Length", default=0.04, min=0.015, max=0.15, unit="LENGTH",
                           description="Length of one link of the chain: shorter bends more finely")
    looseness: FloatProperty(name="Looseness", default=1.5, min=0.05, max=3.0,
                             description="How far it may swing from its shape. 1.5 is like the game's neckties, "
                                         "about 0.2 keeps a coil in its shape")
    donor: StringProperty(
        name="Collisions From", search=_search_names, search_options={"SUGGESTION"},
        description="Leave empty to pick by where it is held. Or a game item with cloth (or a .yld file) "
                    "whose collision capsules to use")

    def invoke(self, context, event):
        return context.window_manager.invoke_props_dialog(self, width=420)

    def execute(self, context):
        if context.active_object.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")
        try:
            result = strap_cloth(context, drawable_of(context.active_object), self.donor.strip(), self.spacing,
                                 self.looseness)
        except ValueError as e:
            self.report({"ERROR"}, f"Cloth: {e}")
            return {"CANCELLED"}
        text = _summary(result)
        wide = result["widest"] > strap.WIDE
        if wide:
            text += ". Parts of it are very wide for a strap: Fit Cloth From The Game suits garments better"
        self.report({"WARNING" if wide or result["unreachable"] or result["shaderless"] else "INFO"}, text)
        return {"FINISHED"}


class SOLLUMZ_OT_rdr_cloth_transfer(_DrawableOperator, Operator):
    bl_idname = "sollumz.rdr_cloth_transfer"
    bl_label = "Transfer Cloth From Item"
    bl_description = "Put the cloth of a similar game item (or .yld file) on this drawable"
    bl_options = {"REGISTER", "UNDO"}

    donor: StringProperty(name="Cloth Of", search=_search_names, search_options={"SUGGESTION"},
                          description="Name of a game item with cloth, or the path of a .yld / .yld.xml")
    fit: BoolProperty(name="Fit To This Mesh", default=True,
                      description="Move the simulation mesh to follow the shape of this item")
    reach: FloatProperty(name="Reach", default=0.03, min=0.002, max=0.1, unit="LENGTH",
                         description="How far from the donor's cloth a vertex may be and still become cloth")

    def invoke(self, context, event):
        return context.window_manager.invoke_props_dialog(self, width=420)

    def execute(self, context):
        if context.active_object.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")
        if not self.donor.strip():
            self.report({"ERROR"}, "Choose the item to take the cloth from")
            return {"CANCELLED"}
        try:
            result = transfer_cloth(context, drawable_of(context.active_object), self.donor, self.fit, self.reach)
        except ValueError as e:
            self.report({"ERROR"}, f"Cloth: {e}")
            return {"CANCELLED"}
        self.report({"WARNING" if result["unreachable"] or result["shaderless"] else "INFO"}, _summary(result))
        return {"FINISHED"}


_match_enum: list = []       # Blender needs the strings of a dynamic enum to stay referenced


def _match_items(self, context):
    return _match_enum or [("NONE", "Nothing found", "")]


def _tear_text(result: dict) -> str:
    if not result["torn"]:
        return "tear check passed"
    return (f"tear check: {result['torn']} edges split when it moves (worst {result['worst'] * 100:.0f} cm), "
            f"watch the Movement Preview and try another game item")


class SOLLUMZ_OT_rdr_cloth_fit(_DrawableOperator, Operator):
    bl_idname = "sollumz.rdr_cloth_fit"
    bl_label = "Fit Cloth From The Game"
    bl_description = ("Give this item the cloth of the game item shaped most like it, stretched to its length "
                      "and fitted on, then check that it does not tear")
    bl_options = {"REGISTER", "UNDO"}

    match: EnumProperty(name="Game Item", items=_match_items,
                        description="Game cloth shaped like this item, the closest first")
    donor: StringProperty(name="Or This One", search=_search_names, search_options={"SUGGESTION"},
                          description="Use this game item (or .yld file) instead of the list above")
    only_painted: BoolProperty(name="Only The Painted Area", default=False,
                               description="Make only the painted cloth area follow the cloth, instead of "
                                           "everything that hangs below the waist")

    def invoke(self, context, event):
        context.window.cursor_set("WAIT")
        try:
            matches = find_game_cloth(drawable_of(context.active_object))
        except ValueError as e:
            self.report({"ERROR"}, f"Cloth: {e}")
            return {"CANCELLED"}
        finally:
            context.window.cursor_set("DEFAULT")
        _match_enum[:] = [("BEST", "Best: try the closest ones",
                           "Try the closest items in turn and keep the first that does not tear")] if matches else []
        _match_enum.extend((m["name"], f"{m['name']}  ({m['cover']:.0%} covered)",
                            f"{m['points']} simulation points, length x{m['stretch']:.2f}") for m in matches)
        if matches:
            self.match = "BEST"
        return context.window_manager.invoke_props_dialog(self, width=460)

    def execute(self, context):
        if context.active_object.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")
        source = self.donor.strip()
        if not source and self.properties.is_property_set("match") and self.match not in ("NONE", "BEST"):
            source = self.match
        try:
            result = fit_game_cloth(context, drawable_of(context.active_object), source, self.only_painted)
        except ValueError as e:
            self.report({"ERROR"}, f"Cloth: {e}")
            return {"CANCELLED"}
        level = "WARNING" if result["torn"] or result["unreachable"] or result["shaderless"] else "INFO"
        self.report({level}, f"{_summary(result)}; {_tear_text(result)}")
        return {"FINISHED"}


class SOLLUMZ_OT_rdr_cloth_tear_check(_DrawableOperator, Operator):
    bl_idname = "sollumz.rdr_cloth_tear_check"
    bl_label = "Check Cloth For Tearing"
    bl_description = "Walk, run and turn the item and see whether the mesh comes apart, as it would in game"

    def execute(self, context):
        if context.active_object.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")
        try:
            result = check_cloth_tearing(drawable_of(context.active_object))
        except ValueError as e:
            self.report({"ERROR"}, f"Cloth: {e}")
            return {"CANCELLED"}
        self.report({"WARNING" if result["torn"] else "INFO"}, f"Cloth: {_tear_text(result)}")
        return {"FINISHED"}


# ---- what to edit -------------------------------------------------------------------------------

def _cloth_model(context, drawable_obj):
    """The visible mesh to edit: the active one, else the one with the most cloth."""
    models = drawable_models(drawable_obj)
    if context.active_object in models:
        return context.active_object
    return max(models, key=lambda o: int(np.count_nonzero(cloth_area(high_mesh(o)))), default=None)


class SOLLUMZ_OT_rdr_cloth_edit(_DrawableOperator, Operator):
    bl_idname = "sollumz.rdr_cloth_edit"
    bl_label = "Edit Cloth"
    bl_options = {"REGISTER", "UNDO"}

    what: EnumProperty(name="Edit", items=[
        ("GRID", "Physics Grid", "The simulation mesh: what goes into the yld"),
        ("MESH", "Visible Mesh", "The item itself: what goes into the ydd"),
        ("BOTH", "Both Together", "Grid and item at once, to reshape the cloth")])

    @classmethod
    def description(cls, context, properties):
        return {"GRID": "Edit the physics grid (the yld): how the cloth hangs, swings and is pinned",
                "MESH": "Edit the item you see (the ydd)",
                "BOTH": "Edit grid and item together with Proportional Editing, so they keep matching "
                        "when you make the cloth longer, shorter or wider"}[properties.what]

    def execute(self, context):
        drawable = drawable_of(context.active_object)
        sim = find_cloth_sim_for_drawable(drawable)
        if self.what != "MESH" and sim is None:
            self.report({"ERROR"}, "This item has no cloth grid: import its ydd together with the .yld.xml")
            return {"CANCELLED"}
        model = _cloth_model(context, drawable)
        targets = {"GRID": [sim], "MESH": [model], "BOTH": [sim, *drawable_models(drawable)]}[self.what]
        targets = [o for o in targets if o is not None]
        if not targets:
            self.report({"ERROR"}, "This drawable has no mesh")
            return {"CANCELLED"}
        if context.active_object is not None and context.active_object.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")
        for obj in context.view_layer.objects:
            obj.select_set(False)
        for obj in targets:
            obj.hide_viewport = False
            obj.hide_set(False)
            if not obj.visible_get():
                self.report({"ERROR"}, f"'{obj.name}' is in a hidden collection: turn the collection on")
                return {"CANCELLED"}
            if obj != sim and obj.sz_lods.get_lod(LODLevel.HIGH).mesh is not None:
                obj.sz_lods.active_lod_level = LODLevel.HIGH    # the level that carries the cloth
            obj.select_set(True)
        context.view_layer.objects.active = targets[0]
        if sim in targets:
            sim.show_in_front = True                            # seen through the item around it
            from .rdr_cloth_values import ensure_point_values
            ensure_point_values(sim)                            # so new points copy their neighbours'
        bpy.ops.object.mode_set(mode="EDIT")
        context.tool_settings.mesh_select_mode = (True, False, False)
        if self.what == "BOTH":
            context.tool_settings.use_proportional_edit = True
            context.tool_settings.use_proportional_connected = False
        self.report({"INFO"}, {
            "GRID": "Editing the physics grid: this is what goes into the yld",
            "MESH": "Editing the visible mesh: this is what goes into the ydd",
            "BOTH": "Select points and press G: grid and mesh move together (mouse wheel: how far around)",
        }[self.what])
        return {"FINISHED"}


class SOLLUMZ_OT_rdr_cloth_pin(Operator):
    bl_idname = "sollumz.rdr_cloth_pin"
    bl_label = "Pin Cloth Points"
    bl_options = {"REGISTER", "UNDO"}

    action: EnumProperty(name="Action", items=[
        ("PIN", "Pin", "The selected points follow the bones instead of the physics"),
        ("UNPIN", "Unpin", "The selected points move with the physics"),
        ("SELECT", "Select Pinned", "Select the points that are pinned now")])

    @classmethod
    def description(cls, context, properties):
        return {"PIN": "The selected grid points follow the bones instead of the physics",
                "UNPIN": "The selected grid points move with the physics",
                "SELECT": "Select the grid points that are pinned now"}[properties.action]

    @classmethod
    def poll(cls, context):
        if _grid_in_edit(context) is not None:
            return True
        cls.poll_message_set("Press Physics Grid first")
        return False

    def execute(self, context):
        sim = _grid_in_edit(context)
        bm = bmesh.from_edit_mesh(sim.data)
        group = sim.vertex_groups.get(build.PINNED_GROUP)
        new = group is None
        if new:                         # older scenes: start from the item's own pinning
            group = sim.vertex_groups.new(name=build.PINNED_GROUP)
        layer = bm.verts.layers.deform.verify()
        if new:
            controller = build.template_controller(sim)
            pinned = build.OldSim(controller).pinned if controller is not None else 0
            bm.verts.ensure_lookup_table()
            for i in range(min(pinned, len(bm.verts))):
                bm.verts[i][layer][group.index] = 1.0

        chosen = [v for v in bm.verts if v.select]
        if self.action == "SELECT":
            for items in (bm.verts, bm.edges, bm.faces):
                for element in items:
                    element.select = False
            for v in bm.verts:
                v.select = v[layer].get(group.index, 0.0) > 0.5
            context.tool_settings.mesh_select_mode = (True, False, False)
            bm.select_flush_mode()
        else:
            if not chosen:
                self.report({"WARNING"}, "Select some grid points first")
                return {"CANCELLED"}
            for v in chosen:
                if self.action == "PIN":
                    v[layer][group.index] = 1.0
                elif group.index in v[layer]:
                    del v[layer][group.index]
        bmesh.update_edit_mesh(sim.data)
        pinned = sum(v[layer].get(group.index, 0.0) > 0.5 for v in bm.verts)
        self.report({"INFO"} if pinned else {"WARNING"},
                    f"{pinned} of {len(bm.verts)} grid points are pinned" +
                    ("" if pinned else ": nothing holds the cloth up"))
        return {"FINISHED"}


def _grid_in_edit(context):
    """The cloth grid of the active item, if it is being edited."""
    if context.mode != "EDIT_MESH":
        return None
    sim = find_cloth_sim_for_drawable(drawable_of(context.active_object))
    return sim if sim is not None and sim.mode == "EDIT" else None


class SOLLUMZ_PT_rdr_cloth_tools(Panel):
    bl_label = "RDR2 Cloth"
    bl_idname = "SOLLUMZ_PT_rdr_cloth_tools"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Sollumz Tools"
    bl_parent_id = "SOLLUMZ_PT_rdr_fork"
    bl_order = 5
    bl_options = {"DEFAULT_CLOSED"}

    def draw_header(self, context):
        self.layout.label(text="", icon="MATCLOTH")

    def draw(self, context):
        from . import rdr_cloth_preview

        layout = self.layout
        obj = context.active_object
        drawable = drawable_of(obj)
        if rdr_cloth_preview.is_playing():          # keep Stop in reach whatever is selected
            rdr_cloth_preview.draw(layout, context)
            return
        if drawable is None:
            layout.label(text="Select a drawable or one of its meshes")
            return
        sim = find_cloth_sim_for_drawable(drawable)
        layout.label(text=f"Cloth: {sim.get('sz_rdr_cloth_name')}" if sim else "No cloth yet", icon="MOD_CLOTH")
        if sim is not None:
            box = layout.box()
            box.label(text="What do you want to edit?")
            col = box.column(align=True)
            for what, text, icon in (("GRID", "Physics Grid (the YLD)", "MESH_GRID"),
                                     ("MESH", "Visible Mesh", "MESH_DATA"),
                                     ("BOTH", "Both Together (reshape)", "PROP_ON")):
                col.operator(SOLLUMZ_OT_rdr_cloth_edit.bl_idname, text=text, icon=icon).what = what
            col = box.column(align=True)
            col.label(text="Pinned points follow the bones:")
            row = col.row(align=True)
            row.operator(SOLLUMZ_OT_rdr_cloth_pin.bl_idname, text="Pin", icon="PINNED").action = "PIN"
            row.operator(SOLLUMZ_OT_rdr_cloth_pin.bl_idname, text="Unpin", icon="UNPINNED").action = "UNPIN"
            col.operator(SOLLUMZ_OT_rdr_cloth_pin.bl_idname, text="Select Pinned",
                         icon="RESTRICT_SELECT_OFF").action = "SELECT"
        if sim is not None:
            from . import rdr_cloth_bones, rdr_cloth_values

            rdr_cloth_bones.draw(layout, context, sim)
            rdr_cloth_values.draw(layout, context, sim)
        col = layout.column(align=True)
        col.operator(SOLLUMZ_OT_rdr_cloth_paint_area.bl_idname, icon="BRUSH_DATA")
        col.operator(SOLLUMZ_OT_rdr_cloth_apply_area.bl_idname, icon="CHECKMARK")
        col = layout.column(align=True)
        col.operator(SOLLUMZ_OT_rdr_cloth_fit.bl_idname, icon="MOD_CLOTH")
        col.operator(SOLLUMZ_OT_rdr_cloth_transfer.bl_idname, icon="PASTEDOWN")
        col.operator(SOLLUMZ_OT_rdr_cloth_strap.bl_idname, icon="CURVE_PATH")
        col.operator(SOLLUMZ_OT_rdr_cloth_create.bl_idname, text="Make Cloth From Scratch", icon="ADD")
        if sim is not None:
            layout.operator(SOLLUMZ_OT_rdr_cloth_tear_check.bl_idname, icon="VIEWZOOM")
            rdr_cloth_preview.draw(layout, context)
        col = layout.column(align=True)
        col.operator(SOLLUMZ_OT_rdr_cloth_sim_weights.bl_idname, icon="MOD_VERTEX_WEIGHT")

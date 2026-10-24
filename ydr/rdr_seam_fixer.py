"""Seam Fixer: make two or three body parts (head and upper body, upper body and legs) meet
without a visible seam, also when they come from different peds (Bill's head on Dutch's body).

Select the parts and make the one the others should match the active one. Along the open
edges where the parts meet:

1. Snap: the edge vertices of the other parts are paired one-to-one with the active part's,
   closest pairs first -- with different peds the necks are up to ~3 cm apart, and snapping
   each vertex to its nearest one would pile several onto one vertex. Paired vertices move
   onto the active part's (or both meet halfway); vertices left over (the edges have
   different vertex counts) move onto the nearest point of the active part's edge. Parts
   that meet each other away from the active one meet halfway.
2. Falloff: the vertices next to a moved seam follow part of the way, fading out over the
   falloff distance, so a correction of a few centimetres does not leave a crease.
3. Match weights: the vertices on the seam get the same weights on both sides (the active
   part's, or the average when meeting halfway). Without this the seam opens up in-game as
   soon as the ped moves, even when it looks closed in Blender.
4. Blend normals: each edge vertex gets the average normal of itself and the nearest edge
   vertex of every other part, so the shading carries across. Only those corners change;
   every other normal stays as it was (the meshes keep their imported normals). Stored
   tangents of the changed corners are kept perpendicular to the new normal.

Works on the LOD shown. Export writes the custom normals, positions and weights as they are.
"""

import bmesh
import bpy
import numpy as np
from bpy.props import BoolProperty, EnumProperty, FloatProperty, PointerProperty
from bpy.types import Operator, Panel, PropertyGroup
from mathutils import Vector
from mathutils.geometry import intersect_point_line
from mathutils.kdtree import KDTree

from .. import logger
from ..tools.meshhelper import STORED_TANGENT_ATTR_PREFIX

MAX_BONES_PER_VERTEX = 8


class SeamFixerSettings(PropertyGroup):
    snap: BoolProperty(name="Snap Vertices", default=True,
                       description="Move the edge vertices of the parts onto each other")
    snap_distance: FloatProperty(name="Snap Distance", default=0.03, min=0.0, soft_max=0.1, step=0.1,
                                 precision=3, unit="LENGTH",
                                 description="Edge vertices closer than this to the other part's edge are snapped. "
                                             "Parts of the same ped meet exactly; between different peds the "
                                             "neck can be up to about 3 cm off")
    snap_to: EnumProperty(name="Snap To", default="ACTIVE",
                          items=(("ACTIVE", "Active", "The other parts move onto the active part"),
                                 ("CENTER", "Halfway", "The parts meet halfway")))
    falloff: FloatProperty(name="Falloff", default=0.03, min=0.0, soft_max=0.1, step=0.1, precision=3,
                           unit="LENGTH",
                           description="Vertices this close to a moved seam vertex follow part of the way, so "
                                       "the correction blends in instead of leaving a crease. 0 moves only the "
                                       "seam")
    match_weights: BoolProperty(name="Match Weights", default=True,
                                description="Give the seam vertices the same weights on both sides, so the seam "
                                            "stays closed when the ped moves")
    blend_normals: BoolProperty(name="Blend Normals", default=True,
                                description="Average the normals across the seam so the shading carries over")
    normal_distance: FloatProperty(name="Normal Distance", default=0.055, min=0.0, soft_max=0.1, step=0.1,
                                   precision=3, unit="LENGTH",
                                   description="Edge vertices closer than this to another part's edge (after "
                                               "snapping) get their normals blended")


def _corner_normals(mesh) -> np.ndarray:
    normals = np.empty(len(mesh.loops) * 3, dtype=np.float64)
    mesh.corner_normals.foreach_get("vector", normals)
    return normals.reshape((-1, 3))


class _Part:
    """One selected mesh. Its open-edge vertices are handled in units: vertices of the mesh that
    share a position (split along a UV seam, like the centre back of a head's neck) are paired,
    moved, weighted and shaded together, or the UV seam would tear open."""

    def __init__(self, obj):
        self.obj = obj
        self.mesh = obj.data
        self.matrix = obj.matrix_world.copy()
        self.matrix_inv = self.matrix.inverted()
        self.normal_matrix = self.matrix.inverted().transposed().to_3x3()
        self.normal_matrix_inv = self.normal_matrix.inverted()

        bm = bmesh.new()
        bm.from_mesh(self.mesh)
        self.neighbours = {}            # boundary vertex -> boundary vertices it shares an open edge with
        for e in bm.edges:
            if e.is_boundary:
                a, b = e.verts[0].index, e.verts[1].index
                self.neighbours.setdefault(a, []).append(b)
                self.neighbours.setdefault(b, []).append(a)
        bm.free()
        self.boundary = sorted(self.neighbours)

        by_position = {}
        for i in self.boundary:
            key = tuple(round(c, 5) for c in self.mesh.vertices[i].co)
            by_position.setdefault(key, []).append(i)
        self.units = list(by_position.values())
        self.unit_of = {i: u for u, members in enumerate(self.units) for i in members}

        self.corner_normals = _corner_normals(self.mesh)
        corner_verts = np.empty(len(self.mesh.loops), dtype=np.int64)
        self.mesh.loops.foreach_get("vertex_index", corner_verts)
        self.corner_verts = corner_verts
        self.world = {i: self.matrix @ self.mesh.vertices[i].co for i in self.boundary}
        self.rebuild_tree()

    def pos(self, u) -> Vector:
        return self.world[self.units[u][0]]

    def rebuild_tree(self):
        self.tree = KDTree(len(self.units))
        for u in range(len(self.units)):
            self.tree.insert(self.pos(u), u)
        self.tree.balance()

    def nearest(self, co, distance):
        if not self.units:
            return None
        _, u, dist = self.tree.find(co)
        if u is None or dist > distance:
            return None
        return u

    def in_range(self, co, distance):
        return [(u, d) for _, u, d in self.tree.find_range(co, distance)] if self.units else []

    def nearest_edge_point(self, co, distance):
        """Closest point on this part's open edges: (point, (unit a, unit b, t)) or None."""
        best = None
        for u, _ in self.in_range(co, distance + 0.05):
            for j in self.units[u]:
                for n in self.neighbours[j]:
                    _, t = intersect_point_line(co, self.world[j], self.world[n])
                    t = min(max(t, 0.0), 1.0)
                    p = self.world[j].lerp(self.world[n], t)
                    d = (p - co).length
                    if d <= distance and (best is None or d < best[0]):
                        best = (d, p, (u, self.unit_of[n], t))
        return None if best is None else (best[1], best[2])

    def unit_normal(self, u) -> Vector:
        """World-space normal of a unit: the average of all its corner normals."""
        n = self.corner_normals[np.isin(self.corner_verts, self.units[u])].sum(axis=0)
        return (self.normal_matrix @ Vector(n)).normalized()

    def weights(self, u) -> dict:
        names = {g.index: g.name for g in self.obj.vertex_groups}
        i = self.units[u][0]
        return {names[g.group]: g.weight for g in self.mesh.vertices[i].groups if g.weight > 0 and g.group in names}

    def bone_names(self):
        arm = next((m.object for m in self.obj.modifiers if m.type == "ARMATURE" and m.object is not None), None)
        return set(arm.data.bones.keys()) if arm is not None else None

    def move_vertex(self, i, target_world) -> Vector:
        """Move a vertex (and its shape keys) to a world position; returns the world delta."""
        delta_world = target_world - (self.matrix @ self.mesh.vertices[i].co)
        delta = self.matrix_inv @ target_world - self.mesh.vertices[i].co
        self.mesh.vertices[i].co += delta
        if self.mesh.shape_keys:
            for kb in self.mesh.shape_keys.key_blocks:
                kb.data[i].co += delta
        if i in self.world:
            self.world[i] = target_world.copy()
        return delta_world

    def move(self, u, target_world, moved: dict):
        for i in self.units[u]:
            moved[i] = self.move_vertex(i, target_world)


def _mix_weights(weight_dicts, factors) -> dict:
    total = {}
    for w, f in zip(weight_dicts, factors):
        for name, value in w.items():
            total[name] = total.get(name, 0.0) + value * f
    return total


def _normalized(weights: dict) -> dict:
    top = dict(sorted(weights.items(), key=lambda kv: -kv[1])[:MAX_BONES_PER_VERTEX])
    s = sum(top.values())
    return {k: v / s for k, v in top.items()} if s > 0 else {}


def _set_weights(part, u, weights) -> int:
    allowed = part.bone_names()
    w = _normalized({k: v for k, v in weights.items() if allowed is None or k in allowed})
    if not w:
        return 0
    for i in part.units[u]:
        for g in part.obj.vertex_groups:
            g.remove([i])
        for name, value in w.items():
            g = part.obj.vertex_groups.get(name) or part.obj.vertex_groups.new(name=name)
            g.add([i], value, "REPLACE")
    return len(part.units[u])


def _pair_one_to_one(pa, pb, distance, taken):
    """Unit pairs (of pa, of pb) closest first, each unit used once."""
    candidates = []
    for u in range(len(pa.units)):
        if (id(pa), u) in taken:
            continue
        for v, d in pb.in_range(pa.pos(u), distance):
            if (id(pb), v) not in taken:
                candidates.append((d, u, v))
    candidates.sort()
    used_a, used_b, pairs = set(), set(), []
    for d, u, v in candidates:
        if u in used_a or v in used_b:
            continue
        used_a.add(u)
        used_b.add(v)
        pairs.append((u, v))
    return pairs


def fix_seams(objects, active, settings) -> dict:
    parts = [_Part(o) for o in objects]
    ref = next(p for p in parts if p.obj == active)
    others = [p for p in parts if p is not ref]
    halfway = settings.snap_to == "CENTER"

    moved = {id(p): {} for p in parts}      # vertex -> world delta, per part (for the falloff)
    weight_jobs = []                        # (part, unit, weights)
    on_edge = []                            # (part, unit, a, b, t): snapped onto the active edge a-b
    seam_points = 0

    if settings.snap and settings.snap_distance > 0:
        taken = set()
        # paired with the active part
        for p in others:
            pairs = _pair_one_to_one(p, ref, settings.snap_distance, taken)
            for u, v in pairs:
                target = (p.pos(u) + ref.pos(v)) / 2 if halfway else ref.pos(v).copy()
                if halfway:
                    w = _mix_weights([p.weights(u), ref.weights(v)], [0.5, 0.5])
                    ref.move(v, target, moved[id(ref)])
                    weight_jobs += [(p, u, w), (ref, v, w)]
                else:
                    weight_jobs.append((p, u, ref.weights(v)))
                p.move(u, target, moved[id(p)])
                taken.update({(id(p), u), (id(ref), v)})
            seam_points += len(pairs)
        # parts that meet each other away from the active one
        for a in range(len(others)):
            for b in range(a + 1, len(others)):
                pa, pb = others[a], others[b]
                pairs = _pair_one_to_one(pa, pb, settings.snap_distance, taken)
                for u, v in pairs:
                    target = (pa.pos(u) + pb.pos(v)) / 2
                    w = _mix_weights([pa.weights(u), pb.weights(v)], [0.5, 0.5])
                    pa.move(u, target, moved[id(pa)])
                    pb.move(v, target, moved[id(pb)])
                    weight_jobs += [(pa, u, w), (pb, v, w)]
                    taken.update({(id(pa), u), (id(pb), v)})
                seam_points += len(pairs)
        # units left over: onto the nearest point of the active part's (moved) edge
        if halfway:
            ref.rebuild_tree()
        for p in others:
            for u in range(len(p.units)):
                if (id(p), u) in taken:
                    continue
                hit = ref.nearest_edge_point(p.pos(u), settings.snap_distance)
                if hit is None:
                    continue
                point, (a, b, t) = hit
                p.move(u, point, moved[id(p)])
                on_edge.append((p, u, a, b, t))
                weight_jobs.append((p, u, _mix_weights([ref.weights(a), ref.weights(b)], [1.0 - t, t])))
                taken.add((id(p), u))
                seam_points += 1

    # falloff: the vertices next to a moved seam follow part of the way
    followed = 0
    if settings.falloff > 0:
        for p in parts:
            deltas = {i: d for i, d in moved[id(p)].items() if d.length > 0}
            if not deltas:
                continue
            tree = KDTree(len(deltas))
            keys = list(deltas)
            for k, i in enumerate(keys):
                tree.insert(p.world[i], k)
            tree.balance()
            fixed = set(p.boundary)                     # edges stay where they are or were snapped to
            for vert in p.mesh.vertices:
                if vert.index in fixed:
                    continue
                co = p.matrix @ vert.co
                near = tree.find_range(co, settings.falloff)
                if not near:
                    continue
                nearest = min(d for _, _, d in near)
                fade = 1.0 - nearest / settings.falloff
                fade = fade * fade * (3.0 - 2.0 * fade)        # smoothstep
                inv = [1.0 / max(d, 1e-5) for _, _, d in near]
                delta = sum((deltas[keys[k]] * w for (_, k, _), w in zip(near, inv)), Vector()) / sum(inv)
                p.move_vertex(vert.index, co + delta * fade)
                followed += 1

    reweighted = 0
    if settings.match_weights:
        for p, u, w in weight_jobs:
            reweighted += _set_weights(p, u, w)

    # normals: blend each edge unit with the nearest edge unit of every other part, from the
    # normals as they were, so the result is symmetric
    blended = {id(p): {} for p in parts}
    if settings.blend_normals and settings.normal_distance > 0:
        for p in parts:
            p.rebuild_tree()
        original = {(id(p), u): p.unit_normal(u) for p in parts for u in range(len(p.units))}
        for p in parts:
            for u in range(len(p.units)):
                n = original[(id(p), u)].copy()
                count = 0
                for q in parts:
                    if q is p:
                        continue
                    v = q.nearest(p.pos(u), settings.normal_distance)
                    if v is not None:
                        n += original[(id(q), v)]
                        count += 1
                if count:
                    blended[id(p)][u] = n.normalized()
        # a unit snapped onto the middle of an active edge takes that edge's normal there, so
        # both sides of the seam shade the same
        for p, u, a, b, t in on_edge:
            na = blended[id(ref)].get(a, original[(id(ref), a)])
            nb = blended[id(ref)].get(b, original[(id(ref), b)])
            blended[id(p)][u] = na.lerp(nb, t).normalized()

    for p in parts:
        if blended[id(p)]:
            normals = p.corner_normals.copy()
            changed = np.zeros(len(normals), dtype=bool)
            for u, n in blended[id(p)].items():
                mask = np.isin(p.corner_verts, p.units[u])
                normals[mask] = (p.normal_matrix_inv @ n).normalized()[:]
                changed |= mask
            p.mesh.normals_split_custom_set([tuple(n) for n in normals])
            _orthogonalize_stored_tangents(p.mesh, normals, changed)
        elif moved[id(p)] or followed:
            # moved vertices would change the automatic normals: keep the ones it had
            p.mesh.normals_split_custom_set([tuple(n) for n in p.corner_normals])
        p.mesh.update()

    return {"seam_points": seam_points, "moved": sum(len(m) for m in moved.values()), "followed": followed,
            "reweighted": reweighted, "normals": sum(len(b) for b in blended.values())}


def _orthogonalize_stored_tangents(mesh, normals, changed):
    """Keep the tangents stored at import perpendicular to the new normals."""
    for attr in [a for a in mesh.attributes if a.name.startswith(STORED_TANGENT_ATTR_PREFIX)]:
        if attr.domain != "CORNER" or attr.data_type != "FLOAT_VECTOR" or len(attr.data) != len(normals):
            continue
        t = np.empty(len(normals) * 3, dtype=np.float64)
        attr.data.foreach_get("vector", t)
        t = t.reshape((-1, 3))
        n = normals[changed]
        tc = t[changed]
        tc = tc - n * (tc * n).sum(axis=1, keepdims=True)
        length = np.linalg.norm(tc, axis=1, keepdims=True)
        ok = length[:, 0] > 1e-6
        tc[ok] /= length[ok]
        tc[~ok] = t[changed][~ok]
        t[changed] = tc
        attr.data.foreach_set("vector", t.ravel().astype(np.float32))


class SOLLUMZ_OT_rdr_seam_fixer(Operator):
    bl_idname = "sollumz.rdr_seam_fixer"
    bl_label = "Fix Seams"
    bl_description = ("Make 2 or 3 body parts meet without a seam (also parts of different peds): select them and "
                      "make the one the others should match active. Snaps the edge vertices together, blends the "
                      "area next to them, gives the seam the same weights on both sides and blends the normals "
                      "across")
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        meshes = [o for o in context.selected_objects if o.type == "MESH"]
        return (context.mode == "OBJECT" and context.active_object is not None
                and context.active_object.type == "MESH" and context.active_object in meshes and len(meshes) >= 2)

    def execute(self, context):
        objects = [o for o in context.selected_objects if o.type == "MESH"]
        for o in objects:
            if o.data.users > 1:
                self.report({"ERROR"}, f"'{o.name}' shares its mesh with other objects; make it single user first")
                return {"CANCELLED"}
        result = fix_seams(objects, context.active_object, context.scene.sz_seam_fixer)
        if not result["seam_points"] and not result["normals"]:
            self.report({"WARNING"}, "No seam found: the parts' open edges are not within the distances. "
                                     "Increase Snap Distance / Normal Distance")
            return {"CANCELLED"}
        msg = (f"Seam fixed: {result['seam_points']} seam vertices snapped, {result['followed']} next to them "
               f"blended in, {result['reweighted']} reweighted, {result['normals']} normals blended")
        logger.info(msg)
        self.report({"INFO"}, msg)
        return {"FINISHED"}


class SOLLUMZ_PT_RDR_SEAM_FIXER_PANEL(Panel):
    bl_label = "Seam Fixer"
    bl_idname = "SOLLUMZ_PT_RDR_SEAM_FIXER_PANEL"
    bl_category = "Sollumz Tools"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_options = {"DEFAULT_CLOSED"}
    bl_parent_id = "SOLLUMZ_PT_DRAWABLE_TOOL_PANEL"
    bl_order = 4

    def draw_header(self, context):
        self.layout.label(text="", icon="AUTOMERGE_ON")

    def draw(self, context):
        layout = self.layout
        settings = context.scene.sz_seam_fixer
        layout.label(text="Select 2-3 parts, the one to match active")
        col = layout.column(align=True)
        col.prop(settings, "snap")
        sub = col.column(align=True)
        sub.enabled = settings.snap
        sub.prop(settings, "snap_distance")
        sub.prop(settings, "falloff")
        sub.row(align=True).prop(settings, "snap_to", expand=True)
        sub.prop(settings, "match_weights")
        col = layout.column(align=True)
        col.prop(settings, "blend_normals")
        sub = col.column(align=True)
        sub.enabled = settings.blend_normals
        sub.prop(settings, "normal_distance")
        layout.operator(SOLLUMZ_OT_rdr_seam_fixer.bl_idname, icon="AUTOMERGE_ON")


def register():
    bpy.types.Scene.sz_seam_fixer = PointerProperty(type=SeamFixerSettings)


def unregister():
    del bpy.types.Scene.sz_seam_fixer

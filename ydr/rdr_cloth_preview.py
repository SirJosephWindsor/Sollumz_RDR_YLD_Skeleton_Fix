"""Watch an item's cloth move before trying it in game.

The simulation is run from the item's own data: its points and springs, which points are pinned to
the bones, how far each free point may stray (pin radius), and its collision capsules. The solver
is our own, so it is a close likeness of the game, not the game.

The preview never touches the item: it hides the meshes and plays copies of them, which Stop (also
saving or exporting) removes."""

import math
import xml.etree.ElementTree as ET
from functools import lru_cache
from typing import Optional

import bpy
import numpy as np
from bpy.app.handlers import persistent
from bpy.props import EnumProperty, FloatProperty, PointerProperty, StringProperty
from bpy.types import Operator, PropertyGroup

from .. import logger
from ..sollumz_properties import SollumType
from . import rdr_cloth_sim_build as build
from .rdr_cloth_binding import (EDIT_TOLERANCE, _original_state_cache, cloth_sim_positions_and_tris,
                                compute_cloth_bindings, find_cloth_sim_for_drawable, mesh_point_neighbors,
                                original_cloth_state, reconstruct_bound_positions)

PREVIEW_PROP = "sz_cloth_preview"           # on the copies
HIDDEN_PROP = "sz_cloth_preview_hidden"     # on what they stand in for
COLLECTION = "RDR2 Cloth Preview"

GRAVITY = np.array([0.0, 0.0, -9.81])
SUBSTEPS, ITERATIONS = 4, 4
DAMPING = 0.99          # of the speed, per substep
DRAG = 1.2              # how fast a free point takes the air's speed, per second
GAP = 0.05              # a mesh edge opening by more than this shows in game as a split
CHECK_FPS = 30.0
STAND_SECONDS = 6.0
# the way the air travels, by where the wind comes from (the figure faces -Y, its left is +X)
WIND_FROM = {"FRONT": (0.0, 1.0, 0.0), "BACK": (0.0, -1.0, 0.0), "LEFT": (-1.0, 0.0, 0.0), "RIGHT": (1.0, 0.0, 0.0)}
ARMS_DOWN = math.radians(36)    # the skeleton stands with its arms out

# seconds per stride pair, thigh / knee / arm swing in degrees, lean, speed m/s, elbow bend
GAITS = {"WALK": (1.1, 24, 45, 14, 2, 1.4, 12), "RUN": (0.72, 42, 85, 38, 12, 4.2, 75)}

_playing: dict = {}     # the running preview: start frame, [(object, (frames, n, 3))], what to restore


# ---- motion --------------------------------------------------------------------------------

def _about(axis: int, angle: float, pivot: np.ndarray) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    r = np.eye(4)
    i, j = [(1, 2), (2, 0), (0, 1)][axis]
    r[i, i], r[i, j], r[j, i], r[j, j] = c, -s, s, c
    r[:3, 3] = pivot - r[:3, :3] @ pivot
    return r


class Skeleton:
    """Bone rest places, parents first."""

    def __init__(self, armature):
        self.names = [b.name for b in armature.data.bones]       # Blender lists parents first
        self.index = {n: i for i, n in enumerate(self.names)}
        self.parent = [self.index.get(b.parent.name, -1) if b.parent else -1 for b in armature.data.bones]
        self.rest = np.array([np.array(b.matrix_local) for b in armature.data.bones])

    def pose(self, turns: dict, root: np.ndarray) -> np.ndarray:
        """(bones, 4, 4) rest -> posed. turns: {bone: [(axis, angle), ...]} about the bone's own head,
        in the armature's axes. root: applied to the whole figure."""
        out = np.empty((len(self.names), 4, 4))
        for i, name in enumerate(self.names):
            parent = out[self.parent[i]] if self.parent[i] >= 0 else root
            out[i] = parent
            if name in turns:
                pivot = (parent @ self.rest[i][:, 3])[:3]
                for axis, angle in turns[name]:
                    out[i] = _about(axis, angle, pivot) @ out[i]
        return out


def gait(skeleton: Skeleton, kind: str, time: float, strength: float = 1.0) -> np.ndarray:
    """Walking or running on the spot. The figure faces -Y; a positive turn about X swings back."""
    period, thigh, knee, arm, lean, _, elbow = GAITS[kind]
    phase = 2 * math.pi * time / period
    swing = math.sin(phase)
    deg = math.radians
    turns = {
        "SKEL_L_Thigh": [(0, -deg(thigh) * swing * strength)],
        "SKEL_R_Thigh": [(0, deg(thigh) * swing * strength)],
        "SKEL_L_Calf": [(0, deg(knee) * max(math.cos(phase), 0.0) * strength)],
        "SKEL_R_Calf": [(0, deg(knee) * max(-math.cos(phase), 0.0) * strength)],
        "SKEL_L_UpperArm": [(1, ARMS_DOWN), (0, deg(arm) * swing * strength)],
        "SKEL_R_UpperArm": [(1, -ARMS_DOWN), (0, -deg(arm) * swing * strength)],
        "SKEL_L_Forearm": [(0, -deg(elbow) * strength)],
        "SKEL_R_Forearm": [(0, -deg(elbow) * strength)],
        "SKEL_Spine1": [(0, -deg(lean) * strength)],
    }
    root = np.eye(4)
    root[2, 3] = 0.03 * (abs(math.cos(phase)) - 0.6) * strength
    return skeleton.pose(turns, root)


def turning(skeleton: Skeleton, time: float) -> np.ndarray:
    """A quick half turn, a pause, and back: shows how the cloth flares."""
    cycle = time % 3.0
    ramp = lambda x: 0.5 - 0.5 * math.cos(math.pi * min(max(x, 0.0), 1.0))
    angle = math.pi * (ramp(cycle / 0.6) - ramp((cycle - 1.5) / 0.6))
    arms = {"SKEL_L_UpperArm": [(1, ARMS_DOWN)], "SKEL_R_UpperArm": [(1, -ARMS_DOWN)]}
    return skeleton.pose(arms, _about(2, angle, np.zeros(3)))


def _moves(skeleton: Skeleton, motion: str, fps: float, settle: int = 2, strides: int = 4) -> tuple[list, int]:
    """(poses, frames at the start that are only there to get going) of a built-in motion."""
    if motion == "STAND":
        lead = int(fps * settle)
        arms = {"SKEL_L_UpperArm": [(1, ARMS_DOWN)], "SKEL_R_UpperArm": [(1, -ARMS_DOWN)]}
        return [skeleton.pose(arms, np.eye(4))] * (lead + int(STAND_SECONDS * fps)), lead
    if motion == "TURN":
        lead = int(fps * settle * 0.75)
        return [turning(skeleton, max(i - lead, 0) / fps) for i in range(lead + int(3.0 * fps))], lead
    period = GAITS[motion][0]
    lead = int(round(settle * period * fps))
    frames = lead + int(round(strides * period * fps))
    return [gait(skeleton, motion, i / fps, min(i / (0.6 * fps), 1.0)) for i in range(frames)], lead


def _air(motion: str, speed: float = 0.0) -> np.ndarray:
    """The air the cloth meets by moving: from the front, as fast as the character moves."""
    if motion in GAITS:
        speed = GAITS[motion][5]
    return np.array([0.0, 0.0 if motion in ("STAND", "TURN") else speed, 0.0])


def _gusty(wind: np.ndarray, gusts: float, time: float, at: np.ndarray) -> np.ndarray:
    """The wind at each point: it swells and drops, and ripples across the cloth."""
    swell = np.sin(2 * math.pi * (time / 2.3 + at[:, 2] * 0.4))
    ripple = np.sin(2 * math.pi * (time * 1.7 - at[:, 2] * 1.5 + at[:, 0] * 2.0))
    return wind * (1.0 + gusts * (0.6 * swell + 0.4 * ripple))[:, None]


# ---- the cloth -----------------------------------------------------------------------------

def _colors(a: np.ndarray, b: np.ndarray) -> list:
    """Springs in groups that share no point, so that a group can be solved at once."""
    taken, groups = {}, []
    for row, (i, j) in enumerate(zip(a.tolist(), b.tolist())):
        used = taken.get(i, set()) | taken.get(j, set())
        color = next(c for c in range(len(used) + 1) if c not in used)
        taken.setdefault(i, set()).add(color)
        taken.setdefault(j, set()).add(color)
        while len(groups) <= color:
            groups.append([])
        groups[color].append(row)
    return [np.array(g) for g in groups]


class Cloth:
    def __init__(self, rest, pinned, springs, radius, capsules, weights, bones):
        """rest (n, 3); pinned bool (n); springs (a, b, share, stiffness) arrays; radius (n) or None;
        capsules [(bone row, local 4x4, radius at -Y, radius at +Y, length)]; weights (n, k) over
        bones, rows of the skeleton."""
        self.rest, self.pinned, self.capsules = rest, pinned, capsules
        self.weights, self.bones = weights, bones
        a, b, share, stiffness = springs
        self.a, self.b, self.share, self.stiffness = a, b, share, np.clip(stiffness, 0.0, 1.0)
        self.length = np.linalg.norm(rest[a] - rest[b], axis=1)
        self.groups = _colors(a, b)
        self.radius = radius

    def skinned(self, pose: np.ndarray) -> np.ndarray:
        """Where the bones alone would put every point."""
        rest = np.c_[self.rest, np.ones(len(self.rest))]
        each = np.einsum("bij,nj->nbi", pose[self.bones], rest)[:, :, :3]
        return np.einsum("nb,nbi->ni", self.weights, each)

    def collide(self, x: np.ndarray, pose: np.ndarray, rest_bones: np.ndarray):
        for row, local, ra, rb, length in self.capsules:
            world = pose[row] @ rest_bones[row] @ local
            start = (world @ (0.0, -length / 2, 0.0, 1.0))[:3]
            along = (world @ (0.0, length / 2, 0.0, 1.0))[:3] - start
            t = np.clip((x - start) @ along / max(along @ along, 1e-12), 0.0, 1.0)
            away = x - (start + t[:, None] * along)
            distance = np.linalg.norm(away, axis=1)
            radius = ra + (rb - ra) * t
            inside = (distance < radius) & ~self.pinned
            if inside.any():
                x[inside] += away[inside] * ((radius[inside] - distance[inside])
                                             / np.maximum(distance[inside], 1e-9))[:, None]

    def run(self, skeleton: Skeleton, poses: list, fps: float, air: np.ndarray, wind: np.ndarray = None,
            gusts: float = 0.0) -> np.ndarray:
        """poses: one (bones, 4, 4) per frame. air: met by moving. wind: the weather's, gusts 0..1.
        Returns (frames, n, 3)."""
        h = 1.0 / (fps * SUBSTEPS)
        x = self.skinned(poses[0])
        previous = x.copy()
        out = np.empty((len(poses), len(x), 3))
        last = x.copy()
        free = ~self.pinned
        for frame, pose in enumerate(poses):
            target = self.skinned(pose)
            for step in range(1, SUBSTEPS + 1):
                goal = last + (target - last) * (step / SUBSTEPS)
                speed = (x - previous) / h * DAMPING
                blowing = air
                if wind is not None:
                    blowing = air + _gusty(wind, gusts, (frame + step / SUBSTEPS) / fps, self.rest)
                speed += (GRAVITY + DRAG * (blowing - speed)) * h
                previous = x.copy()
                x = x + speed * h
                x[self.pinned] = goal[self.pinned]
                for _ in range(ITERATIONS):
                    for group in self.groups:
                        a, b = self.a[group], self.b[group]
                        d = x[b] - x[a]
                        now = np.maximum(np.linalg.norm(d, axis=1), 1e-9)
                        correction = d * ((now - self.length[group]) / now * self.stiffness[group])[:, None]
                        x[a] += correction * self.share[group][:, None]
                        x[b] -= correction * (1.0 - self.share[group])[:, None]
                if self.radius is not None:
                    stray = x - goal
                    distance = np.linalg.norm(stray, axis=1)
                    over = free & (distance > self.radius)
                    x[over] = goal[over] + stray[over] * (self.radius[over] / distance[over])[:, None]
                self.collide(x, pose, skeleton.rest)
                x[self.pinned] = goal[self.pinned]
            last = target
            out[frame] = x
        return out


# ---- reading the scene ---------------------------------------------------------------------

@lru_cache(maxsize=1)
def _parent_tags() -> dict:
    """{bone tag: parent's tag} of the game's full ped skeletons (bundled with the add-on)."""
    from ..ydd.rdr_skeleton_library import load_skeleton_xml

    parents = {}
    for name in ("meta_base_player", "meta_base_male", "meta_base_female"):
        data = load_skeleton_xml(name)
        if data is None:
            continue
        bones = ET.fromstring(data).findall(".//Bones/Item")
        tags = [int(b.find("Tag").get("value")) for b in bones]
        for bone, tag in zip(bones, tags):
            parent = int(bone.find("ParentIndex").get("value"))
            if 0 <= parent < len(tags):
                parents.setdefault(tag, tags[parent])
    return parents


def _rows_by_tag(skeleton: Skeleton, armature) -> dict:
    return {int(b.bone_properties.tag): skeleton.index[b.name] for b in armature.data.bones}


def _row_of(tag: int, rows: dict) -> int:
    """The bone's row, or that of its nearest parent this skeleton has: a coat's own bones are
    often only in the player's skeleton, and follow that parent."""
    seen = set()
    while tag is not None and tag not in seen:
        if tag in rows:
            return rows[tag]
        seen.add(tag)
        tag = _parent_tags().get(tag)
    return -1


def _bone_rows(skeleton: Skeleton, armature, tags: list) -> list:
    rows = _rows_by_tag(skeleton, armature)
    return [_row_of(int(t), rows) for t in tags]


def _group_row(name: str, skeleton: Skeleton, rows: dict) -> int:
    if name in skeleton.index:
        return skeleton.index[name]
    if name.startswith("BONE.#") and name[6:].isdecimal():
        return _row_of(int(name[6:]), rows)
    return -1


def _yld_springs(ctrl, new_of: np.ndarray) -> dict:
    """{(point, point): stiffness} of the .yld's springs, in the numbering new_of gives."""
    rows = {}
    v1 = ctrl.find("VerletCloth1")
    for name in ("Constraints", "Constraints2"):
        holder = v1.find(name)
        for item in list(holder) if holder is not None else []:
            value = lambda tag, default=0.0: float(item.find(tag).get("value")) if item.find(tag) is not None \
                else default
            a, b = int(new_of[int(value("Unknown00"))]), int(new_of[int(value("Unknown02"))])
            if a != b and value("Unknown04") <= 1e6:       # the files hold do-nothing springs too
                rows[(a, b)] = value("Unknown10", 0.75)
    return rows


def _spring_arrays(rows: dict, pinned: np.ndarray):
    rows = {(a, b): s for (a, b), s in rows.items() if not (pinned[a] and pinned[b])}
    if not rows:
        raise ValueError("the cloth has no springs")
    a = np.array([k[0] for k in rows])
    b = np.array([k[1] for k in rows])
    share = np.where(pinned[a], 0.0, np.where(pinned[b], 1.0, 0.5))
    return a, b, share, np.array(list(rows.values()))


def _springs(ctrl, sim_obj, positions: np.ndarray, pinned: np.ndarray):
    """The .yld's springs when the mesh is still the one they were made for, else its edges."""
    old = build.OldSim(ctrl)
    tris = build.mesh_triangles(sim_obj.data)
    mapping = build.same_mesh(old, positions, tris)
    if mapping is not None:
        new_of = np.empty(old.n, dtype=np.int64)
        new_of[mapping] = np.arange(old.n)
        rows = _yld_springs(ctrl, new_of)
    else:
        edges = {tuple(sorted(e)) for t in tris.tolist() for e in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0]))}
        rows = {e: 0.75 for e in edges}
    return _spring_arrays(rows, pinned)


def _capsules(sim_obj, item, skeleton: Skeleton, armature) -> list:
    """The capsules as they are in the scene if they are being edited, else the .yld's."""
    from . import rdr_cloth_values as values

    shapes = []
    if sim_obj.get(values.LOADED):
        for obj in values.capsule_objects(sim_obj):
            matrix, a, b, length = values._shape_of(obj)
            shapes.append((obj.sz_rdr_capsule.tag, np.array(matrix), a, b, length))
    else:
        shapes = _yld_capsules(item)
    return _on_bones(shapes, skeleton, armature)


def _yld_capsules(item) -> list:
    """[(bone tag, local 4x4, radius, radius, length)] of a cloth item."""
    from . import rdr_cloth_values as values

    bounds = item.find("Bounds") if item is not None else None
    bounds = bounds.find("Bounds") if bounds is not None else None
    if bounds is None:
        return []
    tags = build._ints(item.find("BoneIds"))
    shapes = []
    for i, child in enumerate(bounds):
        shape = values._read_capsule(child)
        shapes.append((tags[i] if i < len(tags) else 0, np.array(shape["matrix"]), shape["a"], shape["b"],
                       shape["length"]))
    return shapes


def _on_bones(shapes: list, skeleton: Skeleton, armature) -> list:
    rows = _bone_rows(skeleton, armature, [s[0] for s in shapes])
    return [(row, *shape[1:]) for row, shape in zip(rows, shapes) if row >= 0]


def load_cloth(sim_obj, skeleton: Skeleton, armature) -> Cloth:
    from . import rdr_cloth_values as values

    ctrl = build.template_controller(sim_obj)
    if ctrl is None:
        raise ValueError("the cloth's .yld data is not available")
    old = build.OldSim(ctrl)
    to_armature = np.array(armature.matrix_world.inverted() @ sim_obj.matrix_world)
    local = np.array([v.co for v in sim_obj.data.vertices], dtype=np.float64)
    rest = local @ to_armature[:3, :3].T + to_armature[:3, 3]
    n = len(rest)

    group = sim_obj.vertex_groups.get(build.PINNED_GROUP)
    if group is not None:
        pinned = build._group_weights(sim_obj, group) > 0.5
    else:
        pinned = np.arange(n) < (int(sim_obj.get("sz_cloth_pinned_count", 0)) or old.pinned)
    if not pinned.any() or pinned.all():
        raise ValueError("the cloth needs both pinned and free points")

    skin = build.mesh_skinning(sim_obj, armature)
    if skin is None:
        if n != old.n:
            raise ValueError("the simulation mesh has no bone weights: use Skin Simulation From Mesh")
        skin = old.bone_ids, old.skin_by_tag()
    weights, bones = _point_skin(skin[0], skin[1], skeleton, armature)

    radius = None
    if values.ensure_point_values(sim_obj):
        attr = sim_obj.data.attributes.get(values.VALUES["pin_radius"][0])
        if attr is not None:
            radius = np.zeros(n, dtype=np.float32)
            attr.data.foreach_get("value", radius)
            radius = radius.astype(np.float64)

    return Cloth(rest, pinned, _springs(ctrl, sim_obj, local, pinned), _limit(radius, pinned),
                 _capsules(sim_obj, build.template_item(sim_obj), skeleton, armature), weights, bones)


def _point_skin(tags, weights, skeleton: Skeleton, armature) -> tuple[np.ndarray, np.ndarray]:
    rows = _bone_rows(skeleton, armature, list(tags))
    known = [k for k, row in enumerate(rows) if row >= 0]
    weights = np.asarray(weights)[:, known]
    total = weights.sum(axis=1)
    if not known or (total <= 0).any():
        raise ValueError("some simulation points follow no bone of this skeleton")
    return weights / total[:, None], np.array([rows[k] for k in known])


def _limit(radius: Optional[np.ndarray], pinned: np.ndarray) -> Optional[np.ndarray]:
    if radius is None or not (radius[~pinned] > 0).any():     # an item that sets none: no limit
        return None
    return radius


def donor_cloth(donor, rest: np.ndarray, skeleton: Skeleton, armature) -> Cloth:
    """A game item's cloth with its points moved to rest (armature space): a fit not applied yet."""
    from . import rdr_cloth_values as values

    sim = donor.sim
    pinned = np.arange(sim.n) < sim.pinned
    springs = _spring_arrays(_yld_springs(donor.controller, np.arange(sim.n)), pinned)
    radius = values._yld_values(donor.controller, values.VALUES["pin_radius"][1], sim.n)
    weights, bones = _point_skin(sim.bone_ids, sim.skin_by_tag(), skeleton, armature)
    return Cloth(rest, pinned, springs, _limit(radius, pinned),
                 _on_bones(_yld_capsules(donor.item), skeleton, armature), weights, bones)


def _as_exported(mesh, mask: np.ndarray, weights: np.ndarray, indices: np.ndarray, sim_obj, tris):
    """Export writes the binding saved on a vertex that has not moved, unless the simulation
    was edited (VertexBufferBuilder._rebind_cloth_vertices): show those, not freshly made ones."""
    from types import SimpleNamespace

    from .rdr_cloth_tools import positions_of
    from .vertex_buffer_builder import VertexBufferBuilder

    saved = VertexBufferBuilder._stored_cloth_bindings(SimpleNamespace(mesh=mesh), len(mesh.vertices))
    if saved is None:
        return
    _original_state_cache.pop(sim_obj.name, None)           # it may have changed since last time
    original = original_cloth_state(sim_obj)
    now = cloth_sim_positions_and_tris(sim_obj)[0]
    if original is not None and (original[0].shape != now.shape or np.abs(original[0] - now).max() > EDIT_TOLERANCE):
        return
    usable, saved_w, saved_i, co = saved
    keep = usable & (np.linalg.norm(positions_of(mesh) - co, axis=1) <= EDIT_TOLERANCE)
    there = {tuple(sorted(t)) for t in np.asarray(tris).tolist()}
    keep &= np.array([tuple(sorted(t)) in there for t in saved_i[:, 1:].tolist()])
    rows = np.nonzero(mask)[0]
    weights[keep[rows]] = saved_w[rows][keep[rows]]
    indices[keep[rows]] = saved_i[rows][keep[rows]]


class Mesh:
    """A drawable model's high mesh: what follows the bones and what follows the cloth."""

    def __init__(self, obj, skeleton: Skeleton, armature, sim_rest, tris, driven: bool, bound=None,
                 sim_obj=None):
        """bound: (mask, weights, indices) of a binding that is not on the mesh yet.
        sim_obj: the simulation in the scene, so the bindings saved on the mesh are used as in export."""
        from .rdr_cloth_tools import cloth_area, edges_of, high_mesh, positions_of

        self.obj = obj
        mesh = self.mesh = high_mesh(obj)
        to_armature = np.array(armature.matrix_world.inverted() @ obj.matrix_world)
        self.rest = positions_of(mesh) @ to_armature[:3, :3].T + to_armature[:3, 3]
        self.edges = edges_of(mesh)

        by_tag = _rows_by_tag(skeleton, armature)
        rows = [_group_row(g.name, skeleton, by_tag) for g in obj.vertex_groups]
        per_vertex = [[(rows[g.group], g.weight) for g in v.groups
                       if g.group < len(rows) and rows[g.group] >= 0 and g.weight > 0] for v in mesh.vertices]
        width = max((len(p) for p in per_vertex), default=0) or 1
        self.bone = np.zeros((len(self.rest), width), dtype=np.int64)
        self.weight = np.zeros((len(self.rest), width))
        for i, entry in enumerate(per_vertex):
            total = sum(w for _, w in entry)
            for k, (row, w) in enumerate(entry):
                self.bone[i, k], self.weight[i, k] = row, w / total
        self.loose = self.weight.sum(axis=1) <= 0       # weighted to nothing: stays put

        if bound is not None:
            self.mask, self.cloth_w, self.cloth_i = bound
        else:
            self.mask = cloth_area(mesh) if driven else np.zeros(len(self.rest), dtype=bool)
            if self.mask.any():
                neighbors = mesh_point_neighbors(self.rest, self.edges, self.mask)
                self.cloth_w, self.cloth_i, _ = compute_cloth_bindings(self.rest[self.mask], sim_rest, tris,
                                                                       neighbors)
                if sim_obj is not None:
                    _as_exported(mesh, self.mask, self.cloth_w, self.cloth_i, sim_obj, tris)
        near = self.edges[self.mask[self.edges].any(axis=1)] if self.mask.any() else self.edges[:0]
        self.cloth_edges = near
        self.lengths = np.linalg.norm(self.rest[near[:, 0]] - self.rest[near[:, 1]], axis=1)

    def at(self, pose: np.ndarray, sim: np.ndarray) -> np.ndarray:
        rest = np.c_[self.rest, np.ones(len(self.rest))]
        out = np.zeros((len(rest), 3))
        for k in range(self.bone.shape[1]):
            out += self.weight[:, k, None] * np.einsum("nij,nj->ni", pose[self.bone[:, k]], rest)[:, :3]
        out[self.loose] = self.rest[self.loose]
        if self.mask.any():
            out[self.mask] = reconstruct_bound_positions(self.cloth_w, self.cloth_i, sim)
        return out

    def growth(self, posed: np.ndarray) -> np.ndarray:
        """How far each edge touching the cloth has opened beyond its rest length."""
        near = self.cloth_edges
        return np.linalg.norm(posed[near[:, 0]] - posed[near[:, 1]], axis=1) - self.lengths


def _gaps(growth: list) -> dict:
    """The same answer the tear check gives, from the most each edge opened."""
    return {"torn": int(sum((g > GAP).sum() for g in growth)),
            "worst": float(max((g.max() for g in growth if len(g)), default=0.0)),
            "edges": int(sum(len(g) for g in growth))}


def pull_apart(skeleton: Skeleton, cloth: Cloth, meshes: list) -> dict:
    """Walk, run and turn around, and see where the mesh comes apart."""
    growth = [np.zeros(len(m.cloth_edges)) for m in meshes]
    for motion in ("WALK", "RUN", "TURN"):
        poses, lead = _moves(skeleton, motion, CHECK_FPS, settle=1, strides=2)
        run = cloth.run(skeleton, poses, CHECK_FPS, _air(motion))
        for frame in range(lead, len(poses)):
            for mesh, most in zip(meshes, growth):
                np.maximum(most, mesh.growth(mesh.at(poses[frame], run[frame])), out=most)
    return _gaps(growth)


# ---- playing -------------------------------------------------------------------------------

def _visible_models(context, armature) -> list:
    """Every visible drawable mesh standing on this skeleton, so the legs walk too."""
    here = np.array(armature.matrix_world)
    out = []
    for obj in context.view_layer.objects:
        if obj.type != "MESH" or obj.sollum_type != SollumType.DRAWABLE_MODEL or not obj.visible_get():
            continue
        other = obj.find_armature()
        if other is not None and np.allclose(np.array(other.matrix_world), here, atol=1e-3):
            out.append(obj)
    return out


def _motion(context, skeleton: Skeleton, armature, motion: str) -> tuple[list, int]:
    """(poses, frames at the start that are only there to get going) at the scene's frame rate."""
    scene = context.scene
    fps = scene.render.fps / scene.render.fps_base
    if motion == "CURRENT":
        data = armature.animation_data
        if data is None or data.action is None:
            raise ValueError("no animation on the skeleton: play one with the RDR2 Animation Player first")
        was = scene.frame_current
        inverse = np.linalg.inv(skeleton.rest)
        start_world = np.array(armature.matrix_world.inverted())
        poses = []
        for frame in range(scene.frame_start, scene.frame_end + 1):
            scene.frame_set(frame)
            moved = start_world @ np.array(armature.matrix_world)
            matrices = np.array([np.array(armature.pose.bones[n].matrix) for n in skeleton.names])
            poses.append(moved @ (matrices @ inverse))
        scene.frame_set(was)
        lead = int(fps)
        return [poses[0]] * lead + poses, lead
    return _moves(skeleton, motion, fps)


def bake(context, drawable_obj, motion: str, speed: float = 1.4, wind: float = 0.0,
         wind_from: str = "FRONT", gusts: float = 0.0) -> dict:
    """Work out the movement: {"meshes": [(Mesh, (frames, n, 3))], "sim": (frames, n, 3), "torn", "worst"}."""
    from .rdr_cloth_tools import apply_area, drawable_models

    sim_obj = find_cloth_sim_for_drawable(drawable_obj)
    if sim_obj is None or sim_obj.type != "MESH":
        raise ValueError("this item has no cloth")
    for obj in drawable_models(drawable_obj):
        apply_area(obj)
    armature = next((o.find_armature() for o in drawable_models(drawable_obj) if o.find_armature()), None)
    if armature is None:
        raise ValueError("the item has no skeleton in the scene to move")

    skeleton = Skeleton(armature)
    cloth = load_cloth(sim_obj, skeleton, armature)
    poses, lead = _motion(context, skeleton, armature, motion)
    fps = context.scene.render.fps / context.scene.render.fps_base
    weather = np.array(WIND_FROM[wind_from]) * wind if wind > 0 else None
    run = cloth.run(skeleton, poses, fps, _air(motion, speed), weather, gusts)

    own = set(drawable_models(drawable_obj))
    objects = list(own) + [o for o in _visible_models(context, armature) if o not in own]
    tris = build.mesh_triangles(sim_obj.data)
    meshes, growth = [], []
    for obj in objects:
        mesh = Mesh(obj, skeleton, armature, cloth.rest, tris, obj in own, sim_obj=sim_obj)
        frames = np.empty((len(poses) - lead, len(mesh.rest), 3), dtype=np.float32)
        most = np.zeros(len(mesh.cloth_edges))
        for k, frame in enumerate(range(lead, len(poses))):
            posed = mesh.at(poses[frame], run[frame])
            frames[k] = posed
            np.maximum(most, mesh.growth(posed), out=most)
        meshes.append((mesh, frames))
        growth.append(most)
    return {"meshes": meshes, "sim": run[lead:], "armature": armature, "sim_obj": sim_obj, **_gaps(growth)}


def _show(scene):
    if not _playing:
        return
    at = (scene.frame_current - _playing["start"]) % _playing["frames"]
    for name, frames in _playing["objects"]:
        obj = bpy.data.objects.get(name)
        if obj is None:
            continue
        obj.data.vertices.foreach_set("co", frames[at].ravel())
        obj.data.update()


@persistent
def _on_frame(scene, depsgraph=None):
    _show(scene)


def is_playing() -> bool:
    return bool(_playing)


def clear_leftovers():
    """Remove the copies and show what they stood in for. Also for a file saved mid-preview."""
    for obj in [o for o in bpy.data.objects if o.get(PREVIEW_PROP)]:
        mesh = obj.data
        bpy.data.objects.remove(obj)
        if mesh is not None and not mesh.users:
            bpy.data.meshes.remove(mesh)
    collection = bpy.data.collections.get(COLLECTION)
    if collection is not None and not collection.objects:
        bpy.data.collections.remove(collection)
    for obj in bpy.data.objects:
        if obj.get(HIDDEN_PROP):
            del obj[HIDDEN_PROP]
            obj.hide_set(False)


def stop(context=None):
    if not _playing:
        return
    context = context or bpy.context
    screen = context.screen
    if screen is not None and screen.is_animation_playing:
        bpy.ops.screen.animation_cancel(restore_frame=False)
    scene = bpy.data.scenes.get(_playing["scene"])
    restore = dict(_playing)
    _playing.clear()
    clear_leftovers()
    for name in restore["selected"]:             # hiding deselected them
        obj = bpy.data.objects.get(name)
        if obj is not None and obj.name in context.view_layer.objects:
            obj.select_set(True)
    active = bpy.data.objects.get(restore["active"])
    if active is not None and context.view_layer.objects.active is None:
        context.view_layer.objects.active = active
    if scene is not None:
        scene.frame_start, scene.frame_end = restore["range"]
        scene.frame_set(restore["was"])


def play(context, drawable_obj, motion: str, speed: float = 1.4, wind: float = 0.0,
         wind_from: str = "FRONT", gusts: float = 0.0) -> dict:
    stop(context)
    result = bake(context, drawable_obj, motion, speed, wind, wind_from, gusts)
    scene = context.scene
    armature = result["armature"]

    collection = bpy.data.collections.new(COLLECTION)
    scene.collection.children.link(collection)
    objects = []
    for mesh, frames in result["meshes"]:
        copy = mesh.mesh.copy()
        for name in ("custom_normal",):                 # the rest pose's normals would light it wrongly
            attribute = copy.attributes.get(name)
            if attribute is not None:
                copy.attributes.remove(attribute)
        obj = bpy.data.objects.new(f"{mesh.obj.name} preview", copy)
        collection.objects.link(obj)
        obj.matrix_world = armature.matrix_world.copy()
        if copy.shape_keys:
            obj.shape_key_clear()
        obj[PREVIEW_PROP] = True
        obj.hide_select = True
        objects.append((obj.name, frames))

    selected = [o.name for o in context.view_layer.objects if o.select_get()]
    active = context.view_layer.objects.active.name if context.view_layer.objects.active else ""
    stand_ins = [mesh.obj for mesh, _ in result["meshes"]] + [result["sim_obj"], armature]      # bones stand still
    for obj in stand_ins:
        if obj.visible_get():
            obj[HIDDEN_PROP] = True
            obj.hide_set(True)

    frames = len(result["meshes"][0][1])
    _playing.update(scene=scene.name, selected=selected, active=active, objects=objects, frames=frames, start=scene.frame_start,
                    range=(scene.frame_start, scene.frame_end), was=scene.frame_current)
    scene.frame_end = scene.frame_start + frames - 1
    scene.frame_set(scene.frame_start)
    _show(scene)
    if context.screen is not None and not context.screen.is_animation_playing and not bpy.app.background:
        bpy.ops.screen.animation_play()
    return {"frames": frames, "torn": result["torn"], "worst": result["worst"], "meshes": len(objects)}


# ---- ui ------------------------------------------------------------------------------------

class RDRClothPreviewSettings(PropertyGroup):
    motion: EnumProperty(name="Motion", default="WALK", items=(
        ("STAND", "Stand Still", "Standing, to watch what the wind alone does"),
        ("WALK", "Walk", "Walking on the spot, with the air coming from the front"),
        ("RUN", "Run", "Running on the spot"),
        ("TURN", "Turn Around", "A quick half turn and back: shows the flare"),
        ("CURRENT", "Current Animation", "Whatever the skeleton is playing, e.g. a clip from the Animation Player"),
    ))
    speed: FloatProperty(name="Moving Speed", default=1.4, min=0.0, max=15.0,
                         description="How fast the character moves while playing an animation on the spot (m/s)")
    wind: FloatProperty(name="Wind Strength", default=0.0, min=0.0, max=25.0,
                        description="Wind speed in m/s: about 3 is a breeze, 8 is strong, 15 a storm. "
                                    "For the preview only, nothing is written to the .yld")
    wind_from: EnumProperty(name="Wind From", default="FRONT", items=(
        ("FRONT", "From the Front", "Blowing into the character's face"),
        ("BACK", "From Behind", "Blowing at the character's back"),
        ("LEFT", "From the Left", "Blowing from the character's left"),
        ("RIGHT", "From the Right", "Blowing from the character's right"),
    ))
    gusts: FloatProperty(name="Gusts", default=0.5, min=0.0, max=1.0, subtype="FACTOR",
                         description="How much the wind swells, drops and ripples. 0 blows steadily")


class SOLLUMZ_OT_rdr_cloth_preview(Operator):
    bl_idname = "sollumz.rdr_cloth_preview"
    bl_label = "Preview Cloth Movement"
    bl_description = "Play how the cloth moves as the character walks, runs, turns or stands in the wind"

    action: StringProperty(default="PLAY", options={"SKIP_SAVE"})

    def execute(self, context):
        from .rdr_cloth_tools import drawable_of

        if self.action == "STOP":
            stop(context)
            return {"FINISHED"}
        obj = context.active_object
        drawable = drawable_of(obj) if obj else None
        if drawable is None:
            self.report({"ERROR"}, "Select the item or one of its meshes")
            return {"CANCELLED"}
        if obj.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")
        settings = context.scene.sz_rdr_cloth_preview
        context.window.cursor_set("WAIT") if context.window else None
        try:
            result = play(context, drawable, settings.motion, settings.speed, settings.wind,
                          settings.wind_from, settings.gusts)
        except ValueError as e:
            self.report({"ERROR"}, f"Cloth preview: {e}")
            return {"CANCELLED"}
        finally:
            context.window.cursor_set("DEFAULT") if context.window else None
        logger.info(f"Cloth preview: {result['frames']} frames, {result['torn']} edges pull apart, the most "
                    f"{result['worst'] * 100:.1f} cm")
        if result["torn"]:
            self.report({"WARNING"}, f"Cloth preview: the mesh splits here ({result['torn']} edges, up to "
                                     f"{result['worst'] * 100:.0f} cm), so it would in game too")
        else:
            self.report({"INFO"}, "Cloth preview: the mesh holds together. It is a likeness: the game has "
                                  "the last word")
        return {"FINISHED"}


def draw(layout, context):
    settings = context.scene.sz_rdr_cloth_preview
    box = layout.box()
    box.label(text="Movement Preview", icon="ARMATURE_DATA")
    box.prop(settings, "motion", text="")
    if settings.motion == "CURRENT":
        box.prop(settings, "speed")
    col = box.column(align=True)
    col.prop(settings, "wind")
    if settings.wind > 0:
        col.prop(settings, "wind_from", text="")
        col.prop(settings, "gusts")
    row = box.row(align=True)
    row.operator(SOLLUMZ_OT_rdr_cloth_preview.bl_idname, text="Restart" if _playing else "Play",
                 icon="PLAY").action = "PLAY"
    if _playing:
        row.operator(SOLLUMZ_OT_rdr_cloth_preview.bl_idname, text="Stop", icon="SNAP_FACE").action = "STOP"


@persistent
def _on_save(*_):
    stop()


@persistent
def _on_load(*_):
    _playing.clear()
    clear_leftovers()


def register():
    bpy.types.Scene.sz_rdr_cloth_preview = PointerProperty(type=RDRClothPreviewSettings)
    bpy.app.handlers.frame_change_post.append(_on_frame)
    bpy.app.handlers.save_pre.append(_on_save)
    bpy.app.handlers.load_post.append(_on_load)


def unregister():
    for handlers, function in ((bpy.app.handlers.frame_change_post, _on_frame),
                               (bpy.app.handlers.save_pre, _on_save), (bpy.app.handlers.load_post, _on_load)):
        if function in handlers:
            handlers.remove(function)
    del bpy.types.Scene.sz_rdr_cloth_preview

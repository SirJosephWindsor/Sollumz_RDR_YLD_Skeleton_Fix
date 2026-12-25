"""The repair behind the buttons of the RDR2 Clipping Finder (rdr_clipping.py).

One mesh is moved at a time: out until it sits on top of the other, or in until it is hidden under it.
The item is bent, not sculpted. A garment moves only around the places that show through, as
far as they need, fading to nothing over the Smooth distance. A small item (a chain, a badge)
clears the other one as a whole, along that one's smoothed normal, so it stays a chain. Only
vertex positions change. The meshes are fixed as shown (posed, fitted), and the move is carried back to the rest
mesh, so weights, UVs and the far detail levels stay right.
"""

import bpy
import numpy as np
from mathutils import Vector
from mathutils.kdtree import KDTree

from ..lods import LODLevel
from .rdr_clipping import ACCESSORY, ALIGNED, EPSILON, _area, _segments, _Shape, pokes, poses

SMALL_PIECE = 0.06        # a separate piece smaller than this across keeps its shape exactly
SEEN = 0.0006             # the least the surfaces are left apart, or they flicker through each other
BROAD = 0.1               # a garment moved for a small item bends at least this gradually
AGREE = 0.3               # points share their move only if they move in much the same direction
PASSES = 3
STEP = 0.05               # how far the mesh is nudged to learn how the pose moves it


class _Directions:
    """"Outwards" near a point: the normals of these items' outer surfaces, averaged."""

    def __init__(self, shapes: list, radius: float):
        points = np.concatenate([s.co[s.outward] for s in shapes])
        self.normals = np.concatenate([s.normals[s.outward] for s in shapes])
        if not len(points):
            raise ValueError("No surface facing outwards to take the direction from")
        self.radius = max(radius, 0.03)
        self.tree = KDTree(len(points))
        for i, p in enumerate(points):
            self.tree.insert(p, i)
        self.tree.balance()

    def at(self, point) -> Vector:
        """Changes gradually from point to point, on coarse meshes too: the normals fade out
        towards the edge of the neighbourhood."""
        found = self.tree.find_range(point, self.radius)
        if len(found) < 24:
            found = self.tree.find_n(point, 24)
        index = np.array([f[1] for f in found])
        distance = np.array([f[2] for f in found])
        weight = (1.0 - distance / max(distance.max() * 1.001, 1e-6)) ** 2 + 1e-9
        normal = (self.normals[index] * weight[:, None]).sum(axis=0)
        return Vector(normal).normalized()


def _farthest(shape: _Shape, start: Vector, way: Vector, outwards: Vector, reach: float):
    """Distance to the last outer face of the shape along a ray, or None."""
    travelled, found = 0.0, None
    for _ in range(8):
        hit, normal, face, distance = shape.tree.ray_cast(start + way * travelled, way, reach - travelled)
        if hit is None:
            break
        travelled += distance + 1e-5
        if shape.face_outward[face] and normal.dot(outwards) > ALIGNED:
            found = travelled
    return found


def needs_whole(moving: _Shape, others: list, directions: _Directions, out: bool, reach: float,
                gap: float) -> tuple[np.ndarray, np.ndarray]:
    """(how far each point of a small item has to go, the outward direction at it). All of it
    has to clear the other one, the side facing the body too."""
    outwards = np.array([directions.at(p) for p in moving.co])
    need = np.zeros(len(moving.co))
    sign = 1.0 if out else -1.0
    for other in others:
        lo, hi = other.co.min(axis=0) - reach, other.co.max(axis=0) + reach
        near = ((moving.co >= lo) & (moving.co <= hi)).all(axis=1)
        for i in np.nonzero(near)[0].tolist():       # points on the wrong side of the other item
            point, normal = Vector(moving.co[i]), Vector(outwards[i])
            way = normal * sign
            distance = _farthest(other, point - way * EPSILON, way, normal, reach)
            if distance is None:
                continue
            if not out and other.tree.ray_cast(point + normal * EPSILON, normal, reach)[0] is not None:
                continue                             # already hidden under the other item
            need[i] = max(need[i], distance + gap)

        # the other item's points that stick through between the small item's points
        lo, hi = moving.co.min(axis=0) - reach, moving.co.max(axis=0) + reach
        near = ((other.co >= lo) & (other.co <= hi)).all(axis=1) & other.outward
        for i in np.nonzero(near)[0].tolist():
            point = Vector(other.co[i])
            normal = directions.at(point)
            way = -normal * sign
            hit, hit_normal, face, distance = moving.tree.ray_cast(point + way * EPSILON, way, reach)
            if hit is None or hit_normal.dot(normal) < ALIGNED or not moving.face_outward[face]:
                continue
            if out and moving.tree.ray_cast(point + normal * EPSILON, normal, reach)[0] is not None:
                continue
            if not out and other.tree.ray_cast(hit + normal * EPSILON, normal, reach)[0] is not None:
                continue
            for v in moving.faces[face]:
                need[v] = max(need[v], distance + gap)
    return need, outwards


def poke_moves(moving: _Shape, others: list, out: bool, reach: float, gap: float, radius: float):
    """The moves of a garment: only around what shows through, as the finder sees it, as far as
    that needs, along the way the finder looked, fading to nothing within the radius. Never
    more than the largest need, so nothing balloons. None if nothing shows through."""
    count = len(moving.co)
    need, way = np.zeros(count), np.zeros((count, 3))
    clear = max(gap, SEEN)

    def raise_to(vertices, amount, normal):
        for v in vertices:
            need[v] = max(need[v], amount)
            way[v] += normal * amount

    for other in others:
        under, over = (other, moving) if out else (moving, other)
        through, sunk = pokes(under, over, reach)
        for vertex, face, distance in through:      # a point of the lower one came through a face
            raise_to(over.faces[face] if out else [vertex], distance + clear, under.normals[vertex])
        for vertex, face, distance in sunk:         # a point of the upper one is below a face
            raise_to([vertex] if out else under.faces[face], distance + clear, over.normals[vertex])
    wanted = np.nonzero(need > 0)[0]
    if not len(wanted):
        return None
    way[wanted] /= np.maximum(np.linalg.norm(way[wanted], axis=1, keepdims=True), 1e-12)

    tree = KDTree(count)
    for i, p in enumerate(moving.co):
        tree.insert(p, i)
    tree.balance()
    amount, total, weight = np.zeros(count), np.zeros((count, 3)), np.zeros(count)
    for i in wanted.tolist():
        found = tree.find_range(moving.co[i], radius)
        index = np.array([f[1] for f in found], dtype=np.int64)
        t = np.array([f[2] for f in found]) / radius
        share = need[i] * (1.0 - t * t * (3.0 - 2.0 * t))
        np.maximum.at(amount, index, share)
        heavy = share * share       # the nearest places decide the direction
        np.add.at(total, index, way[i] * heavy[:, None])
        np.add.at(weight, index, heavy)
    moves = total * (amount / np.maximum(weight, 1e-18))[:, None]
    return moves if out else -moves


def smoothed(co: np.ndarray, outwards: np.ndarray, need: np.ndarray,
             radius: float) -> tuple[np.ndarray, np.ndarray]:
    """(an amount for every point, the direction to move it). The amount changes gradually and
    is nowhere less than needed: the largest need within the radius, then the average of that
    within the radius. The direction is averaged the same way, so an edge in the other surface
    does not twist what moves past it."""
    result = np.zeros(len(co))
    ways = outwards.copy()
    wanted = np.nonzero(need > 0)[0]
    if not len(wanted):
        return result, ways
    tree = KDTree(len(co))
    for i, p in enumerate(co):
        tree.insert(p, i)
    tree.balance()
    lo, hi = co[wanted].min(axis=0) - 2 * radius, co[wanted].max(axis=0) + 2 * radius
    reached = np.nonzero(((co >= lo) & (co <= hi)).all(axis=1))[0]
    around = {}
    largest = np.zeros(len(co))
    for i in reached.tolist():
        index = np.array([f[1] for f in tree.find_range(co[i], radius)] or [i])
        index = index[outwards[index] @ outwards[i] > AGREE]
        around[i] = index
        largest[i] = need[index].max(initial=need[i])
    for i, index in around.items():
        result[i] = largest[index].mean() if len(index) else largest[i]
        way = outwards[index].sum(axis=0)
        ways[i] = way / max(np.linalg.norm(way), 1e-12)
    return np.maximum(result, need), ways


def _pieces(mesh) -> list:
    """The separate pieces of the mesh as vertex lists (split UV seams count as joined)."""
    parent = list(range(len(mesh.vertices)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    at: dict = {}
    for v in mesh.vertices:
        first = at.setdefault(tuple(round(c, 5) for c in v.co), v.index)
        parent[root(v.index)] = root(first)
    for edge in mesh.edges:
        a, b = edge.vertices
        parent[root(a)] = root(b)
    pieces: dict = {}
    for i in range(len(parent)):
        pieces.setdefault(root(i), []).append(i)
    return list(pieces.values())


def _keep_small_pieces(co: np.ndarray, moves: np.ndarray, pieces: list):
    """Small separate pieces (buttons, links) move as one."""
    for piece in pieces:
        points = co[piece]
        if np.linalg.norm(points.max(axis=0) - points.min(axis=0)) < SMALL_PIECE:
            moves[piece] = moves[max(piece, key=lambda i: np.linalg.norm(moves[i]))]


# ---- from the shown mesh back to the rest mesh -------------------------------------------

def _read(mesh) -> np.ndarray:
    co = np.empty(len(mesh.vertices) * 3, dtype=np.float32)
    mesh.vertices.foreach_get("co", co)
    return co.reshape((-1, 3))


def _write(mesh, co: np.ndarray, keys: list):
    """keys: the shape keys' positions, moved by as much as the mesh."""
    delta = co - _read(mesh)
    mesh.vertices.foreach_set("co", co.astype(np.float32).ravel())
    for block, original in keys:
        block.data.foreach_set("co", (original + delta).astype(np.float32).ravel())
    mesh.update()


def _keys(mesh) -> list:
    out = []
    for block in (mesh.shape_keys.key_blocks if mesh.shape_keys else []):
        co = np.empty(len(block.data) * 3, dtype=np.float32)
        block.data.foreach_get("co", co)
        out.append((block, co.reshape((-1, 3))))
    return out


def _restore(mesh, co: np.ndarray, keys: list):
    mesh.vertices.foreach_set("co", co.ravel())
    for block, original in keys:
        block.data.foreach_set("co", original.ravel())
    mesh.update()


def _shown(context, obj) -> np.ndarray:
    context.view_layer.update()
    evaluated = obj.evaluated_get(context.evaluated_depsgraph_get())
    mesh = evaluated.to_mesh()
    try:
        co = _read(mesh).astype(np.float64)
    finally:
        evaluated.to_mesh_clear()
    if len(co) != len(obj.data.vertices):
        raise ValueError(f"'{obj.name}' has modifiers that add or remove vertices: apply them first")
    matrix = np.array(obj.matrix_world, dtype=np.float64)
    return co @ matrix[:3, :3].T + matrix[:3, 3]


def rest_moves(context, obj, shown_moves: np.ndarray) -> np.ndarray:
    """The moves of the rest mesh that move the shown mesh by these: the mesh is nudged along
    each axis to see where the pose takes it."""
    mesh = obj.data
    original, keys = _read(mesh), _keys(mesh)
    base = _shown(context, obj)
    columns = []
    try:
        for axis in range(3):
            nudge = np.zeros(3, dtype=np.float32)
            nudge[axis] = STEP
            _write(mesh, original + nudge, keys)
            columns.append((_shown(context, obj) - base) / STEP)
            _restore(mesh, original, keys)
    finally:
        _restore(mesh, original, keys)
    jacobian = np.stack(columns, axis=2)
    moves = np.einsum("nij,nj->ni", np.linalg.pinv(jacobian, rcond=1e-2), shown_moves)
    # where the pose squashes the mesh flat, do not fling the rest vertices away
    length = np.linalg.norm(moves, axis=1)
    limit = 3.0 * np.linalg.norm(shown_moves, axis=1)
    over = length > limit
    moves[over] *= (limit[over] / np.maximum(length[over], 1e-12))[:, None]
    return moves


def _far_levels_follow(obj, before: np.ndarray, moves: np.ndarray):
    """The lower detail levels move as the nearest point of the shown one did."""
    lods = getattr(obj, "sz_lods", None)
    if lods is None or not np.any(moves):
        return
    tree = KDTree(len(before))
    for i, p in enumerate(before):
        tree.insert(p, i)
    tree.balance()
    for level in LODLevel:
        mesh = lods.get_lod(level).mesh
        if mesh is None or mesh == obj.data:
            continue
        co, keys = _read(mesh), _keys(mesh)
        if not len(co):
            continue
        _write(mesh, co + np.array([moves[tree.find(p)[1]] for p in co], dtype=np.float32), keys)


# ---- putting an item back ----------------------------------------------------------------

# A snapshot is [(mesh name, positions, [(shape key name, positions)])] of an item's levels.
_DONE: dict = {}     # object name -> (before the first move, after the last one)
_STEP: dict = {}     # object name -> (which button, before its press, after it)


def _meshes(obj) -> list:
    lods = getattr(obj, "sz_lods", None)
    levels = [lods.get_lod(level).mesh for level in LODLevel] if lods is not None else []
    return [obj.data] + [m for m in levels if m is not None and m != obj.data]


def _snapshot(obj) -> list:
    return [(m.name, _read(m).copy(), [(block.name, co.copy()) for block, co in _keys(m)]) for m in _meshes(obj)]


def _go_back(snapshot: list):
    for name, co, keys in snapshot:
        mesh = bpy.data.meshes[name]
        blocks = mesh.shape_keys.key_blocks if mesh.shape_keys else {}
        _restore(mesh, co, [(blocks[k], v) for k, v in keys if k in blocks])


def _still(snapshot: list) -> bool:
    """Is the item still in this shape?"""
    return all((mesh := bpy.data.meshes.get(n)) is not None and len(mesh.vertices) == len(co)
               and np.allclose(_read(mesh), co, atol=1e-6) for n, co, _ in snapshot)


def _holds(obj, snapshot: list) -> bool:
    """Is this the object the snapshot was taken of, still in that shape? Histories are kept by
    name, and another import can bring a new object with the same one."""
    return snapshot[0][0] in {m.name for m in _meshes(obj)} and _still(snapshot)


def moved_items() -> set:
    """Names of the items that can be put back."""
    return {name for name, (_, after) in _DONE.items()
            if (obj := bpy.data.objects.get(name)) is not None and _holds(obj, after)}


def put_back(obj) -> bool:
    """Undo the moves of this item, unless it has been edited since."""
    saved = _DONE.get(obj.name)
    if saved is None or not _holds(obj, saved[1]):
        return False
    _go_back(saved[0])
    del _DONE[obj.name]
    _STEP.pop(obj.name, None)
    return True


def apply(context, obj, action: str, steps: list, reach: float, gap: float, radius: float, frames=None) -> int:
    """One press of a button. steps: [(others, out)] for fix(). Pressing the same button again
    starts from the shape the item had before that press; another button adds to it. Returns
    how many vertices the press moved."""
    done = _DONE.get(obj.name)
    untouched = done is not None and _holds(obj, done[1])     # not edited since the last press
    step = _STEP.get(obj.name)
    if step is not None and step[0] == action and _holds(obj, step[2]):
        _go_back(step[1])
    before = _snapshot(obj)
    first = done[0] if untouched else before
    start = _read(obj.data).copy()
    for others, out in steps:
        fix(context, obj, others, reach, out, gap, radius, frames)
    count = int((np.linalg.norm(_read(obj.data) - start, axis=1) > 1e-6).sum())
    after = _snapshot(obj)
    _STEP[obj.name] = (action, before, after)
    if any(not np.allclose(a[1], b[1], atol=1e-6) for a, b in zip(first, after)):
        _DONE[obj.name] = (first, after)
    else:
        _DONE.pop(obj.name, None)
    return count


def fix(context, obj, others: list, reach: float, out: bool, gap: float, radius: float, frames=None) -> int:
    """Move obj out over the others (out) or in under them. frames: fix each of these frames in
    turn. Returns how many vertices moved."""
    if obj.data.users > 1:
        raise ValueError(f"'{obj.name}' shares its mesh with other objects: make it single user first")
    start = _read(obj.data).copy()
    pieces = _pieces(obj.data)
    scene = context.scene
    now = scene.frame_current
    if frames is not None:
        frames = poses(context, [obj, *others], frames)
    try:
        for frame in (frames if frames is not None else [None]):
            if frame is not None:
                scene.frame_set(frame)
            for _ in range(PASSES):
                context.view_layer.update()
                depsgraph = context.evaluated_depsgraph_get()
                segments = next((s for s in (_segments(o) for o in (obj, *others)) if s is not None), None)
                moving = _Shape(obj, depsgraph, segments)
                shapes = [_Shape(o, depsgraph, segments) for o in others]
                garments = [s for s in shapes if _area([s]) >= ACCESSORY]
                if _area([moving]) < ACCESSORY:
                    directions = _Directions(garments or [max((moving, *shapes), key=lambda s: _area([s]))], radius)
                    need, outwards = needs_whole(moving, shapes, directions, out, reach, gap)
                    if not np.any(need > gap + EPSILON):
                        break
                    amount, ways = smoothed(moving.co, outwards, need, radius)
                    moves = ways * (amount if out else -amount)[:, None]
                else:       # a thin chain would otherwise press a narrow crease into the cloth
                    moves = poke_moves(moving, shapes, out, reach, gap, radius if garments else max(radius, BROAD))
                    if moves is None:
                        break
                _keep_small_pieces(moving.co, moves, pieces)
                moves = rest_moves(context, obj, moves)
                _write(obj.data, _read(obj.data) + moves.astype(np.float32), _keys(obj.data))
    finally:
        if frames is not None:
            scene.frame_set(now)
    moves = _read(obj.data) - start
    count = int((np.linalg.norm(moves, axis=1) > 1e-6).sum())
    if count:
        _far_levels_follow(obj, start, moves)
    context.view_layer.update()
    return count

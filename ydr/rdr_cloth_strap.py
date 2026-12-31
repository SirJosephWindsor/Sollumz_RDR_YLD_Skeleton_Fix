"""A simulation grid for things that hang: straps, ties, tassels, cords, the loose end of a rope.

The area is followed from where it is held to its free ends and a ladder two points wide is laid
down the middle of it, the way the game's own neckties and necklaces are simulated. Each step down
may swing further than the one above it (the pin radius), which is how those items are set up too.

Nothing here touches Blender: rdr_cloth_tools turns the result into a cloth item."""

import heapq

import numpy as np

from .rdr_cloth_binding import compute_cloth_bindings, reconstruct_bound_positions

MIN_HALF_WIDTH = 0.006
WIDE = 0.12             # a half width beyond this is a garment, not a strap
TOUCH = 0.02            # a loose piece this close to a strip hangs from it
COVERED = 0.01          # a piece a strip already reaches this closely needs none of its own
MIN_RADIUS = 0.02       # pin radius of the highest free points


def _neighbors(count: int, points: np.ndarray, faces: np.ndarray) -> list:
    out = [{} for _ in range(count)]
    for a, b, c in faces.tolist():
        for i, j in ((a, b), (b, c), (c, a)):
            if i != j:
                out[i][j] = out[j][i] = float(np.linalg.norm(points[i] - points[j]))
    return out


def _pieces(neighbors: list) -> list:
    seen, out = set(), []
    for start in range(len(neighbors)):
        if start in seen or not neighbors[start]:
            continue
        seen.add(start)
        piece, stack = [], [start]
        while stack:
            v = stack.pop()
            piece.append(v)
            for other in neighbors[v]:
                if other not in seen:
                    seen.add(other)
                    stack.append(other)
        out.append(np.array(sorted(piece)))
    return out


def _distances(neighbors: list, seeds) -> dict:
    """Along the surface, from the nearest seed."""
    best = {int(s): 0.0 for s in seeds}
    queue = [(0.0, s) for s in best]
    heapq.heapify(queue)
    while queue:
        d, v = heapq.heappop(queue)
        if d > best[v]:
            continue
        for other, length in neighbors[v].items():
            if d + length < best.get(other, np.inf):
                best[other] = d + length
                heapq.heappush(queue, (d + length, other))
    return best


def _clusters(members: list, level: dict, neighbors: list) -> tuple[list, dict]:
    """Vertices of one level that hang together make one rung of the ladder."""
    owner, out = {}, []
    for start in members:
        if start in owner:
            continue
        owner[start] = len(out)
        cluster, stack = [], [start]
        while stack:
            v = stack.pop()
            cluster.append(v)
            for other in neighbors[v]:
                if other not in owner and level[other] == level[start]:
                    owner[other] = len(out)
                    stack.append(other)
        out.append(cluster)
    return out, owner


def _unit(v: np.ndarray, fallback=(0.0, 0.0, -1.0)) -> np.ndarray:
    length = np.linalg.norm(v)
    return v / length if length > 1e-9 else np.array(fallback, dtype=float)


def _across(rel: np.ndarray, tangent: np.ndarray, above) -> np.ndarray:
    """The way the rung points: across the flat of a strap; for something round, as the rung above."""
    flat = rel - np.outer(rel @ tangent, tangent)
    values, vectors = np.linalg.eigh(flat.T @ flat)
    side = vectors[:, -1]
    carried = None
    if above is not None:
        carried = above - tangent * float(above @ tangent)
        if np.linalg.norm(carried) < 0.3:
            carried = None
    if carried is not None and values[-2] > 0.5 * values[-1]:       # round: no side of its own
        side = carried
    side = side - tangent * float(side @ tangent)
    side = _unit(side, np.cross(tangent, (0.0, 1.0, 0.0)))
    reference = carried if carried is not None else np.array((1.0, 0.0, 0.0))
    return -side if side @ reference < 0 else side


class _Ladder:
    def __init__(self):
        self.verts, self.tris, self.pinned, self.along, self.centres, self.sides = [], [], [], [], [], []
        self.widest = 0.0

    def rung(self, centre, side, half, pinned: bool, along: float) -> int:
        self.centres.append(np.array(centre))
        self.sides.append(side)
        self.verts += [centre - side * half, centre + side * half]
        self.pinned += [pinned, pinned]
        self.along += [along, along]
        self.widest = max(self.widest, half)
        return len(self.centres) - 1

    def widen(self, rung: int, half: float):
        a, b = 2 * rung, 2 * rung + 1
        if half * 2 > np.linalg.norm(self.verts[b] - self.verts[a]):
            self.verts[a] = self.centres[rung] - self.sides[rung] * half
            self.verts[b] = self.centres[rung] + self.sides[rung] * half
            self.widest = max(self.widest, half)

    def link(self, above: int, below: int):
        a, b, c, d = 2 * above, 2 * above + 1, 2 * below, 2 * below + 1
        self.tris += [(a, b, d), (a, d, c)]

    def covers(self, points: np.ndarray) -> bool:
        if not self.tris:
            return False
        verts, tris = np.array(self.verts), np.array(self.tris)
        weights, indices, _ = compute_cloth_bindings(points, verts, tris)
        error = np.linalg.norm(reconstruct_bound_positions(weights, indices, verts) - points, axis=1)
        return bool((error <= COVERED).all())


def _hang(ladder: _Ladder, points: np.ndarray, piece: np.ndarray, neighbors: list, held: np.ndarray,
          spacing: float, home: np.ndarray):
    """Lay the rungs for one connected piece, noting in home which rung each point belongs to."""
    seeds, onto = piece[held[piece]], None
    if not len(seeds):
        if ladder.centres:                  # a tassel or knot on a strip already made hangs from it
            centres = np.array(ladder.centres)
            gap = np.linalg.norm(points[piece][:, None] - centres[None], axis=2)
            near = gap.min(axis=1) < TOUCH + ladder.widest
            if near.any():
                # from the highest place it touches only: a loop beside a strip runs along all of it
                near &= points[piece, 2] >= points[piece[near], 2].max() - TOUCH
                onto = int(np.argmin(gap[near].min(axis=0)))
                seeds = piece[near]
        if not len(seeds):                  # held nowhere: by its top
            z = points[piece, 2]
            seeds = piece[z >= z.max() - max(0.01, 0.08 * (z.max() - z.min()))]

    distance = _distances(neighbors, seeds)
    length = max(distance.values())
    if length < spacing * 0.5:
        return
    step = length / max(1, int(round(length / spacing)))
    level = {v: int(round(d / step)) for v, d in distance.items()}
    clusters, owner = _clusters(sorted(level, key=lambda v: (level[v], v)), level, neighbors)

    above = [set() for _ in clusters]
    below = [set() for _ in clusters]
    for v in level:
        for other in neighbors[v]:
            if level[other] == level[v] + 1:
                below[owner[v]].add(owner[other])
                above[owner[other]].add(owner[v])
    centres = [(points[c].min(axis=0) + points[c].max(axis=0)) / 2 for c in clusters]

    rungs, sides = {}, {}
    for k, cluster in enumerate(clusters):              # already in order of level
        start = np.mean([centres[i] for i in above[k]], axis=0) if above[k] else centres[k]
        end = np.mean([centres[i] for i in below[k]], axis=0) if below[k] else centres[k]
        tangent = _unit(end - start)
        rel = points[cluster] - centres[k]
        if level[cluster[0]] == 0 and onto is not None:     # joins the rung it hangs from: no rung of its own
            rungs[k], sides[k] = onto, ladder.sides[onto]
            home[cluster] = onto
            ladder.widen(onto, float(np.abs((points[cluster] - ladder.centres[onto]) @ ladder.sides[onto]).max()) * 1.05)
            continue
        parent = min(above[k]) if above[k] else None
        side = _across(rel, tangent, sides.get(parent))
        half = max(float(np.abs(rel @ side).max()) * 1.05, MIN_HALF_WIDTH)
        along_it = rel @ tangent
        centre = centres[k]
        if not above[k]:                                # the ends reach to the last vertex
            centre = centre + tangent * min(float(along_it.min()), 0.0)
        elif not below[k]:
            centre = centre + tangent * max(float(along_it.max()), 0.0)
        start_along = ladder.along[2 * onto] if onto is not None else 0.0
        rungs[k] = ladder.rung(centre, side, half, level[cluster[0]] == 0, start_along + level[cluster[0]] * step)
        sides[k] = side
        home[cluster] = rungs[k]
        for i in sorted({rungs[i] for i in above[k]}):
            ladder.link(i, rungs[k])


def strap_grid(points, faces, held, spacing: float = 0.04) -> dict:
    """points (n, 3) of a finely cut triangle surface, faces (t, 3), held (n,) bool: where it joins
    what does not move (none: it hangs by its top). Returns verts, tris, pinned, along (metres from
    where each point is held), widest (the largest half width) and home (per input point, the rung
    it belongs to: verts 2*rung and 2*rung+1; -1 for a piece that needed no strip of its own)."""
    points = np.asarray(points, dtype=np.float64).reshape((-1, 3))
    faces = np.asarray(faces, dtype=np.int64).reshape((-1, 3))
    held = np.asarray(held, dtype=bool)
    neighbors = _neighbors(len(points), points, faces)
    pieces = _pieces(neighbors)
    # held pieces first, then the longest: the others may hang from them
    pieces.sort(key=lambda p: (not held[p].any(), -float(np.ptp(points[p], axis=0).max())))
    ladder = _Ladder()
    home = np.full(len(points), -1, dtype=np.int64)
    for piece in pieces:
        if not ladder.covers(points[piece]):
            _hang(ladder, points, piece, neighbors, held, spacing, home)
    if not ladder.tris:
        raise ValueError("the area is too short to hang: it needs to be at least a few centimetres long")
    pinned = np.array(ladder.pinned)
    if pinned.all():
        raise ValueError("every point would be pinned: paint more of the part that hangs")
    return {"verts": np.array(ladder.verts), "tris": np.array(ladder.tris, dtype=np.int64), "pinned": pinned,
            "along": np.array(ladder.along), "widest": ladder.widest, "home": home}


def swing_radius(along: np.ndarray, pinned: np.ndarray, looseness: float) -> np.ndarray:
    """Pin radius per point: how far it may stray from where the bones would put it."""
    return np.where(pinned, 0.0, np.maximum(looseness * along, MIN_RADIUS))

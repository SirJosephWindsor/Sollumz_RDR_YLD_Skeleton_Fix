"""Cloth for an item that has none: take the simulation grid of the game item shaped most like it,
stretch it to this item's length and fit it on. The game's own springs, pinning and collision
capsules are kept, which behaves far better in game than a grid generated from the mesh.

Also the tear check: swing the simulation, rebuild the cloth vertices from their bindings the way
the game does, and see whether the mesh comes apart."""

import json
import lzma
import os
from functools import lru_cache

import numpy as np

from .rdr_cloth_binding import compute_cloth_bindings, reconstruct_bound_positions

SHAPES_FILE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                           "rdr_data", "rdr_cloth_shapes.json.xz")
ARM_BONES = ("HAND", "FINGER", "ARM", "ELBOW", "WRIST")
MIN_STRETCH, MAX_STRETCH = 0.8, 1.25
WAIST_SLACK = 0.02      # cloth may start this far above the pinned row
COVERED = 0.035         # a mesh vertex this close to the grid is covered by it
STRAY = 0.05            # a grid point this far from the mesh hangs in the air
TEAR = 0.03             # an edge that grows by this much when the cloth swings


@lru_cache(maxsize=1)
def shapes() -> list:
    """[(name, pinned count, positions (n, 3), triangles (m, 3))] of the game's hanging cloth."""
    if not os.path.isfile(SHAPES_FILE):
        return []
    with lzma.open(SHAPES_FILE, "rt", encoding="utf-8") as f:
        data = json.load(f)
    return [(name, pinned, np.array(pos, dtype=np.float64).reshape((-1, 3)) / 1000.0,
             np.array(tris, dtype=np.int64).reshape((-1, 3)))
            for name, pinned, pos, tris in data["items"]]


def waist_of(positions: np.ndarray, pinned: int) -> float:
    return float(np.median(positions[:pinned, 2]))


def stretch(points: np.ndarray, waist: float, factor: float) -> np.ndarray:
    """Make everything below the waist longer or shorter."""
    out = points.copy()
    below = out[:, 2] < waist
    out[below, 2] = waist + (out[below, 2] - waist) * factor
    return out


def _nearest_distance(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    out = np.empty(len(a))
    for start in range(0, len(a), 256):
        part = a[start:start + 256]
        squared = ((part ** 2).sum(1)[:, None] + (b ** 2).sum(1)[None] - 2 * part @ b.T)
        out[start:start + 256] = np.sqrt(np.maximum(squared.min(axis=1), 0))
    return out


def rank(points: np.ndarray, top: int = 8, library=None) -> list[dict]:
    """The game items whose grid best covers these mesh points (the item without its arms),
    best first. score = share of the points covered - share of the grid hanging in the air."""
    if not len(points):
        return []
    hem = float(points[:, 2].min())
    u = np.array([[i, j, 4 - i - j] for i in range(5) for j in range(5 - i)]) / 4.0
    found, seen = [], set()
    for name, pinned, positions, tris in (library if library is not None else shapes()):
        shape = positions.tobytes()
        if shape in seen:                       # variants of one item share their cloth
            continue
        seen.add(shape)
        waist, low = waist_of(positions, pinned), float(positions[:, 2].min())
        if waist <= hem + 0.15:
            continue
        factor = (waist - hem) / (waist - low)
        if not MIN_STRETCH <= factor <= MAX_STRETCH:
            continue
        target = points[points[:, 2] <= waist + WAIST_SLACK]
        if len(target) < 30:
            continue
        surface = (u[None] @ stretch(positions, waist, factor)[tris]).reshape((-1, 3))
        surface = surface[np.unique(np.round(surface / 0.012).astype(np.int64), axis=0, return_index=True)[1]]
        # cheap reject: boxes that do not come near each other
        if np.abs(surface.mean(axis=0) - target.mean(axis=0)).max() > 0.25:
            continue
        sample = target if len(target) <= 600 else target[np.linspace(0, len(target) - 1, 600).astype(int)]
        cover = float((_nearest_distance(sample, surface) < COVERED).mean())
        if cover < 0.3:
            continue
        stray = float((_nearest_distance(surface, target) > STRAY).mean())
        found.append({"name": name, "score": cover - stray, "cover": cover, "stray": stray,
                      "stretch": factor, "points": len(positions), "waist": waist})
    found.sort(key=lambda m: -m["score"])
    return found[:top]


def fit_grid(positions: np.ndarray, tris: np.ndarray, pinned: int, target: np.ndarray,
             tree_of) -> np.ndarray:
    """Move the (already stretched) grid sideways onto the mesh, at most 4 cm, smoothed over
    the grid so that it keeps the game item's shape. tree_of: points -> KD tree."""
    tall = np.array([1.0, 1.0, 6.0])            # match points at the same height
    tree = tree_of(target * tall)
    move = np.zeros_like(positions)
    for i, v in enumerate(positions):
        _, j, _ = tree.find(v * tall)
        d = (target[j] - v)[:2]
        move[i, :2] = d * min(1.0, 0.04 / max(float(np.linalg.norm(d)), 1e-9))
    neighbors = [set() for _ in positions]
    for a, b, c in tris.tolist():
        for x, y in ((a, b), (b, c), (c, a)):
            neighbors[x].add(y)
            neighbors[y].add(x)
    for _ in range(8):
        move = np.array([(move[i] + move[list(n)].mean(0)) / 2 if n else move[i]
                         for i, n in enumerate(neighbors)])
    move[:pinned] *= 0.5
    return positions + move


def nudge_to_reach(verts: np.ndarray, tris: np.ndarray, pinned: int, cloth: np.ndarray,
                   steps: int = 40) -> np.ndarray:
    """Pull the grid towards the mesh vertices it cannot yet hold where they are: a binding only
    spans its triangle and 5 cm either side of it."""
    verts = verts.copy()
    for _ in range(steps):
        weights, indices, _ = compute_cloth_bindings(cloth, verts, tris)
        off = cloth - reconstruct_bound_positions(weights, indices, verts)
        bad = np.linalg.norm(off, axis=1) > 0.006
        if not bad.any():
            break
        push, total = np.zeros_like(verts), np.zeros(len(verts))
        for j in np.nonzero(bad)[0]:
            distance = np.linalg.norm(verts - cloth[j], axis=1)
            for s in np.argsort(distance)[:3]:
                weight = 1.0 / (distance[s] + 0.02)
                push[s] += off[j] * weight
                total[s] += weight
        move = push / np.maximum(total, 1e-9)[:, None]
        move[:pinned] *= 0.5
        verts += 0.35 * move
    return verts


def swing(verts: np.ndarray, pinned: int) -> np.ndarray:
    """The hanging part swung 25 cm back, as when the wearer walks off."""
    waist, low = waist_of(verts, pinned), float(verts[:, 2].min())
    share = np.clip((waist - verts[:, 2]) / max(waist - low, 1e-6), 0, 1)
    out = verts.copy()
    out[:, 1] += 0.25 * share ** 1.5
    out[:pinned] = verts[:pinned]
    return out


def tear_check(meshes: list, verts: np.ndarray, pinned: int) -> dict:
    """meshes: [(vertex positions, edges (e, 2), weights, indices, cloth mask)], weights and
    indices being the bindings of the masked vertices. torn: mesh edges that open by more than
    3 cm when the cloth swings (game coats have none); worst: the largest opening in metres."""
    moved = swing(verts, pinned)
    torn, worst, total = 0, 0.0, 0
    for positions, edges, weights, indices, mask in meshes:
        if not mask.any() or not len(edges):
            continue
        rest, pose = positions.copy(), positions.copy()
        rest[mask] = reconstruct_bound_positions(weights, indices, verts)
        pose[mask] = reconstruct_bound_positions(weights, indices, moved)
        a, b = edges[:, 0], edges[:, 1]
        grow = np.linalg.norm(pose[a] - pose[b], axis=1) - np.linalg.norm(rest[a] - rest[b], axis=1)
        torn += int((grow > TEAR).sum())
        worst = max(worst, float(grow.max()))
        total += len(edges)
    return {"torn": torn, "worst": worst, "edges": total}

"""RDR2 character cloth: binding render-mesh vertices to the cloth simulation mesh.

Decoded from the game's own files (2287 .yld files and their drawables):

A cloth-driven vertex of the drawable is not skinned to bones. Its first blend
index is the 255 marker, the other three are the corners of one triangle of the
simulation mesh (VerletCloth1 Unknown160, same winding), and its first blend
weights hold where the vertex sits relative to that triangle:

    BlendIndices  = 255, t0, t1, t2
    BlendWeights  = bary(t2), bary(t1), bary(t0), 0.5 - 10 * distance

where bary() are the barycentric coordinates of the vertex projected onto the
triangle plane (clamped to the triangle: a negative coordinate becomes 0 and the
rest are rescaled to sum to 1) and distance is the signed distance from the
plane along the triangle normal cross(t1 - t0, t2 - t0). Values are stored as
0-255.

Blend indices are bytes, and a simulation mesh can have more than 256 vertices (Arthur's
open coats have 279). The second index set holds the high byte of each corner:

    BlendIndices1 = 0, t0 >> 8, t1 >> 8, t2 >> 8        (BlendIndices holds t & 255)

so it is zero for small cloths, and must be written for large ones: without it every
vertex bound past sim vertex 255 follows the wrong part of the cloth. The second weight
set is unused (zero).

This is the same scheme GTA V uses (cloth_char_get_mesh_to_cloth_bindings), with
the 255 marker moved to the first slot and the weights in reverse order.

The yld's MorphController/Unknown18 additionally lists the positions of the
cloth-driven vertices of the high LOD, one entry per distinct position.
"""

import numpy as np
from numpy.typing import NDArray

def _triangle_frames(sim_verts: NDArray, sim_tris: NDArray):
    a = sim_verts[sim_tris[:, 0]]
    b = sim_verts[sim_tris[:, 1]]
    c = sim_verts[sim_tris[:, 2]]
    n = np.cross(b - a, c - a)
    area2 = np.linalg.norm(n, axis=1)
    valid = area2 > 1e-12
    unit_n = np.zeros_like(n)
    unit_n[valid] = n[valid] / area2[valid, None]
    return a, b, c, unit_n, area2, valid


def _closest_point_distance(p, a, b, c):
    """Distance from point p to each triangle (a, b, c), vectorised over triangles."""
    ab = b - a
    ac = c - a
    ap = p - a
    d1 = np.einsum("ij,ij->i", ab, ap)
    d2 = np.einsum("ij,ij->i", ac, ap)
    bp = p - b
    d3 = np.einsum("ij,ij->i", ab, bp)
    d4 = np.einsum("ij,ij->i", ac, bp)
    cp = p - c
    d5 = np.einsum("ij,ij->i", ab, cp)
    d6 = np.einsum("ij,ij->i", ac, cp)
    va = d3 * d6 - d5 * d4
    vb = d5 * d2 - d1 * d6
    vc = d1 * d4 - d3 * d2
    denom = va + vb + vc
    denom = np.where(np.abs(denom) < 1e-20, 1e-20, denom)
    v = vb / denom
    w = vc / denom
    v = np.clip(v, 0.0, 1.0)
    w = np.clip(w, 0.0, 1.0 - v)
    closest = a + ab * v[:, None] + ac * w[:, None]
    return np.linalg.norm(p - closest, axis=1)


# Distance (metres) the stored binding may put a vertex away from its real position
# before a triangle other than the nearest one is considered.
RECONSTRUCTION_TOLERANCE = 0.002

# The distance slot stores 0.5 - 10 * d in 0..1, so only +-5 cm from the plane fits.
MAX_PLANE_DISTANCE = 0.05


def _encodable_binding(p, a, b, c, unit_n, area2):
    """Per triangle: the barycentrics and plane distance as the format would store them."""
    plane_d = np.einsum("ij,ij->i", p - a, unit_n)
    q = p - unit_n * plane_d[:, None]
    w0 = np.einsum("ij,ij->i", np.cross(c - b, q - b), unit_n) / area2
    w1 = np.einsum("ij,ij->i", np.cross(a - c, q - c), unit_n) / area2
    bary = np.stack([w0, w1, 1.0 - w0 - w1], axis=1)
    bary = np.clip(bary, 0.0, None)
    total = bary.sum(axis=1, keepdims=True)
    bary = np.where(total > 0, bary / np.where(total > 0, total, 1.0), 1.0 / 3.0)
    plane_d = np.clip(plane_d, -MAX_PLANE_DISTANCE, MAX_PLANE_DISTANCE)
    return bary, plane_d


def _reconstruct(bary, plane_d, a, b, c, unit_n):
    """Where the game puts a vertex from a stored binding, per triangle."""
    return (bary[:, 0, None] * a + bary[:, 1, None] * b + bary[:, 2, None] * c
            + unit_n * plane_d[:, None])


def sim_vertex_components(num_sim_verts: int, sim_tris: NDArray) -> NDArray:
    """Connected piece of cloth each simulation vertex belongs to (e.g. a coat's two tails)."""
    parent = np.arange(num_sim_verts)

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for t0, t1, t2 in np.asarray(sim_tris).reshape((-1, 3)):
        for u, v in ((t0, t1), (t1, t2)):
            ru, rv = find(u), find(v)
            if ru != rv:
                parent[ru] = rv
    return np.array([find(v) for v in range(num_sim_verts)])


def _pick_triangle(closest_row, recon_row, allowed=None):
    """Nearest triangle, unless the format cannot reproduce the point from it (see
    RECONSTRUCTION_TOLERANCE); optionally restricted to the triangles in `allowed`."""
    if allowed is not None:
        closest_row = np.where(allowed, closest_row, np.inf)
        recon_row = np.where(allowed, recon_row, np.inf)
    best = int(np.argmin(closest_row))
    if recon_row[best] > RECONSTRUCTION_TOLERANCE:
        best = int(np.argmin(recon_row))
    return best


def compute_cloth_bindings(points: NDArray, sim_verts: NDArray, sim_tris: NDArray, neighbors=None, allowed=None):
    """Bind render-mesh points to the simulation mesh.

    points: (n, 3) vertex positions, in the same space as sim_verts.
    sim_verts: (m, 3) simulation vertex positions.
    sim_tris: (t, 3) simulation triangle vertex indices (VerletCloth1 Unknown160).
    neighbors: optional, for each point the indices of the points it shares a mesh edge
        with. Used to keep every point on the same piece of cloth as its neighbours.
    allowed: optional (n, t) bool, the triangles each point may follow. For strips that run close
        beside each other (loops of a rope). A point with none allowed may follow any.

    Returns (weights uint8 (n, 4), indices uint32 (n, 4), distances float (n,)).
    distances is how far each point is from the triangle it was bound to; large
    values mean the point is not really near the cloth.
    """
    points = np.asarray(points, dtype=np.float64).reshape((-1, 3))
    sim_verts = np.asarray(sim_verts, dtype=np.float64).reshape((-1, 3))
    sim_tris = np.asarray(sim_tris, dtype=np.int64).reshape((-1, 3))

    a, b, c, unit_n, area2, valid = _triangle_frames(sim_verts, sim_tris)
    tri_ids = np.nonzero(valid)[0]
    if len(points) and not len(tri_ids):
        raise ValueError("the cloth simulation mesh has no faces: the item cannot follow it. Give it faces "
                         "(or use another proxy mesh) and export again")
    a, b, c, unit_n, area2 = a[valid], b[valid], c[valid], unit_n[valid], area2[valid]

    n_pts = len(points)
    n_tris = len(tri_ids)
    closest = np.empty((n_pts, n_tris))
    recon_err = np.empty((n_pts, n_tris))
    bary = np.empty((n_pts, n_tris, 3))
    plane_d = np.empty((n_pts, n_tris))
    for i, p in enumerate(points):
        closest[i] = _closest_point_distance(p, a, b, c)
        bary[i], plane_d[i] = _encodable_binding(p, a, b, c, unit_n, area2)
        recon_err[i] = np.linalg.norm(_reconstruct(bary[i], plane_d[i], a, b, c, unit_n) - p, axis=1)

    # The game binds to the triangle nearest in true 3D distance (checked against vanilla
    # bindings: 99% identical where there is no tie, ties being vertices on an edge two
    # triangles share, where either choice is equivalent). The format cannot express
    # everything -- weights are clamped to the triangle, the distance to +-5 cm -- so for the
    # rare vertex the nearest triangle cannot reproduce, take the one that puts it back
    # closest to where it was.
    may = np.ones((n_pts, n_tris), dtype=bool)
    if allowed is not None:
        may = np.asarray(allowed, dtype=bool).reshape((n_pts, len(sim_tris)))[:, tri_ids]
        may[~may.any(axis=1)] = True
    best = np.array([_pick_triangle(closest[i], recon_err[i], may[i]) for i in range(n_pts)], dtype=np.int64)

    # Where two pieces of cloth meet (the split between a coat's tails), the nearest
    # triangle can belong to the other piece, and the vertex then follows the wrong tail
    # and stretches the fabric. The game keeps a vertex on the piece its neighbours are
    # on, so do the same: a vertex outvoted by its neighbours moves to their piece.
    if neighbors is not None and n_tris:
        tri_piece = sim_vertex_components(len(sim_verts), sim_tris)[sim_tris[tri_ids, 0]]
        for _ in range(4):
            changed = 0
            for i in range(n_pts):
                nbrs = neighbors[i]
                if len(nbrs) == 0:
                    continue
                pieces, counts = np.unique(tri_piece[best[nbrs]], return_counts=True)
                top = int(np.argmax(counts))
                majority = pieces[top]
                if counts[top] * 2 <= len(nbrs) or tri_piece[best[i]] == majority:
                    continue
                there = may[i] & (tri_piece == majority)
                if not there.any():
                    continue
                best[i] = _pick_triangle(closest[i], recon_err[i], there)
                changed += 1
            if not changed:
                break

    weights = np.zeros((n_pts, 4), dtype=np.uint8)
    indices = np.zeros((n_pts, 4), dtype=np.uint32)
    bound_distance = np.zeros(n_pts, dtype=np.float64)
    for i in range(n_pts):
        k = best[i]
        # Stored as 0-255; keep the three barycentrics summing to exactly 255.
        quant = np.round(bary[i, k] * 255.0).astype(np.int64)
        quant[int(np.argmax(quant))] += 255 - int(quant.sum())

        t0, t1, t2 = sim_tris[tri_ids[k]]
        indices[i] = (255, t0, t1, t2)
        weights[i, 0] = quant[2]
        weights[i, 1] = quant[1]
        weights[i, 2] = quant[0]
        weights[i, 3] = int(round((0.5 - 10.0 * plane_d[i, k]) * 255.0))
        bound_distance[i] = closest[i, k]

    return weights, indices, bound_distance


def mesh_point_neighbors(positions: NDArray, edges: NDArray, selected: NDArray, decimals: int = 5):
    """For each selected vertex, the selected vertices it shares a mesh edge with.

    Vertices at the same position (a mesh split at UV seams) are treated as one, so both
    halves of a seam see the same neighbourhood.

    positions: (v, 3) all mesh vertex positions; edges: (e, 2) vertex index pairs;
    selected: (v,) bool mask. Returns a list aligned with np.nonzero(selected)[0].
    """
    positions = np.asarray(positions).reshape((-1, 3))
    keys = {}
    weld = np.empty(len(positions), dtype=np.int64)
    for v, p in enumerate(np.round(positions, decimals)):
        weld[v] = keys.setdefault(tuple(p), len(keys))

    sel_index = np.full(len(positions), -1, dtype=np.int64)
    sel_verts = np.nonzero(selected)[0]
    sel_index[sel_verts] = np.arange(len(sel_verts))

    members = [[] for _ in range(len(keys))]
    for v in sel_verts:
        members[weld[v]].append(sel_index[v])
    adjacent = [set() for _ in range(len(keys))]
    for u, v in np.asarray(edges).reshape((-1, 2)):
        gu, gv = weld[u], weld[v]
        if gu != gv:
            adjacent[gu].add(gv)
            adjacent[gv].add(gu)

    out = []
    for v in sel_verts:
        nbrs = [m for g in adjacent[weld[v]] for m in members[g]]
        out.append(np.array(nbrs, dtype=np.int64))
    return out


def cloth_morph_positions(points: NDArray, decimals: int = 5) -> NDArray:
    """MorphController/Unknown18 entries: the distinct cloth-driven vertex positions."""
    seen = set()
    out = []
    for p in np.asarray(points, dtype=np.float64).reshape((-1, 3)):
        key = tuple(np.round(p, decimals))
        if key in seen:
            continue
        seen.add(key)
        out.append(p)
    return np.array(out).reshape((-1, 3))


# ---------------------------------------------------------------------------------------
# Scene side (Blender). Kept below the pure maths so the functions above stay testable
# outside Blender.

# Point attribute marking the vertices the cloth simulation drives (1) as opposed to
# bone-skinned ones (0). Written at import from the 255 marker; can be edited with
# Mesh > Set Attribute to choose which vertices follow the cloth.
CLOTH_DRIVEN_ATTR = "sz_cloth_driven"

# The binding every cloth-driven vertex was imported with, kept on the vertex itself (point
# attributes) so it follows the vertex through any edit of the mesh: vertices added,
# removed or reordered elsewhere, joins, separates. Export writes it back as it was unless
# the vertex was moved or is new (VertexBufferBuilder._rebind_cloth_vertices). Stored as
# floats on purpose: what Blender interpolates for a new vertex is then only taken when it
# still names one triangle of the simulation mesh.
CLOTH_BIND_CO_ATTR = "sz_cloth_bind_co"      # FLOAT_VECTOR  where the vertex was at import
CLOTH_BIND_TRI_ATTR = "sz_cloth_bind_tri"    # FLOAT_VECTOR  sim triangle corners t0, t1, t2
CLOTH_BIND_W_ATTR = "sz_cloth_bind_w"        # FLOAT_VECTOR  first three blend weights, 0-255
CLOTH_BIND_OFF_ATTR = "sz_cloth_bind_off"    # FLOAT         fourth blend weight, 0-255
CLOTH_BIND_CHECK_ATTR = "sz_cloth_bind_chk"  # FLOAT_VECTOR  cloth_binding_checksum() of the above
CLOTH_BIND_ATTRS = (CLOTH_BIND_CO_ATTR, CLOTH_BIND_TRI_ATTR, CLOTH_BIND_W_ATTR, CLOTH_BIND_OFF_ATTR,
                    CLOTH_BIND_CHECK_ATTR)

# The cloth simulation mesh the item was imported with (positions and triangles), kept on
# the item's mesh object: moved or added vertices can still be bound after the simulation
# mesh object was deleted from the scene.
SAVED_SIM_VERTS_PROP = "sz_cloth_sim_verts"
SAVED_SIM_TRIS_PROP = "sz_cloth_sim_tris"

_CHECKSUM_SEEDS = (12.9898, 78.233, 37.719)


def cloth_binding_checksum(co: NDArray, tri: NDArray, w: NDArray, off: NDArray) -> NDArray:
    """Three numbers that only fit the binding they were made from.

    A vertex Blender creates (subdividing, extruding, dyntopo...) gets every attribute
    blended from its neighbours. Blended corner numbers can happen to name a real triangle
    of the simulation mesh, which would bind the new vertex to a wrong part of the cloth;
    the blended checksum never fits the blended values, so such a vertex is recognised as
    new and bound properly."""
    values = np.concatenate([np.asarray(co, dtype=np.float64).reshape((-1, 3)),
                             np.asarray(tri, dtype=np.float64).reshape((-1, 3)),
                             np.asarray(w, dtype=np.float64).reshape((-1, 3)),
                             np.asarray(off, dtype=np.float64).reshape((-1, 1))], axis=1)
    out = np.empty((len(values), 3), dtype=np.float32)
    for k, seed in enumerate(_CHECKSUM_SEEDS):
        out[:, k] = np.sin(values @ (seed * (0.731 + 0.377 * np.arange(values.shape[1]))))
    return out


def join_sim_indices(indices: NDArray, indices2=None) -> NDArray:
    """Blend indices of cloth-driven vertices as whole sim vertex numbers (255, t0, t1, t2):
    the low bytes from the first index set plus the high bytes from the second."""
    full = np.array(indices, dtype=np.int64).reshape((-1, 4))
    if indices2 is not None:
        full[:, 1:4] += 256 * np.asarray(indices2, dtype=np.int64).reshape((-1, 4))[:, 1:4]
    return full


def split_sim_indices(full: NDArray):
    """The two index sets (255, t & 255 ... / 0, t >> 8 ...) for whole sim vertex numbers."""
    full = np.asarray(full, dtype=np.int64).reshape((-1, 4))
    low = full.copy()
    low[:, 1:4] &= 255
    high = np.zeros_like(full)
    high[:, 1:4] = full[:, 1:4] >> 8
    return low.astype(np.uint32), high.astype(np.uint32)


def reconstruct_bound_positions(weights: NDArray, indices: NDArray, sim_verts: NDArray) -> NDArray:
    """Where the game puts cloth-driven vertices: the point their stored binding describes
    (weights (n, 4) as 0-255, indices (n, 4) as 255, t0, t1, t2)."""
    weights = np.asarray(weights, dtype=np.float64).reshape((-1, 4))
    indices = np.asarray(indices, dtype=np.int64).reshape((-1, 4))
    sim_verts = np.asarray(sim_verts, dtype=np.float64).reshape((-1, 3))
    tri = np.clip(indices[:, 1:], 0, max(len(sim_verts) - 1, 0))
    a, b, c = sim_verts[tri[:, 0]], sim_verts[tri[:, 1]], sim_verts[tri[:, 2]]
    n = np.cross(b - a, c - a)
    length = np.linalg.norm(n, axis=1, keepdims=True)
    n = n / np.where(length > 1e-12, length, 1.0)
    bary = weights[:, (2, 1, 0)] / 255.0
    plane_d = (0.5 - weights[:, 3] / 255.0) / 10.0
    return bary[:, 0, None] * a + bary[:, 1, None] * b + bary[:, 2, None] * c + n * plane_d[:, None]

# Filled while the drawables are exported, read when the yld is written afterwards:
# drawable object name -> list of (n, 3) arrays of cloth-driven high LOD positions, in
# the coordinates written to the .ydd.
_export_morph_points: dict[str, list] = {}


# sim object name -> (original sim positions, original cloth-driven positions) or None
_original_state_cache: dict[str, object] = {}


def reset_cloth_export_state():
    _export_morph_points.clear()
    _original_state_cache.clear()


def record_morph_points(drawable_name: str, points: NDArray):
    _export_morph_points.setdefault(drawable_name, []).append(np.asarray(points).reshape((-1, 3)))


def recorded_morph_points(drawable_name: str):
    parts = _export_morph_points.get(drawable_name)
    if not parts:
        return None
    return np.concatenate(parts, axis=0)


def _strip_suffix(name: str) -> str:
    base, dot, tail = name.rpartition(".")
    return base if dot and tail.isdigit() else name


def find_cloth_sim_for_drawable(drawable_obj):
    """The cloth simulation mesh object belonging to a drawable, or None."""
    import bpy

    sims = [o for o in bpy.data.objects if o.get("sz_rdr_cloth_sim")]
    if drawable_obj is None or not sims:
        return None
    for sim in sims:
        if sim.get("sz_rdr_cloth_drawable") == drawable_obj:
            return sim
    # Scenes imported before the link existed: the cloth item is named after the drawable.
    name = _strip_suffix(drawable_obj.name)
    for sim in sims:
        if sim.get("sz_rdr_cloth_name") == name:
            return sim
    unlinked = [s for s in sims if s.get("sz_rdr_cloth_drawable") is None]
    return unlinked[0] if len(unlinked) == 1 and len(sims) == 1 else None


def find_drawable_for_cloth_sim(sim_obj):
    import bpy

    linked = sim_obj.get("sz_rdr_cloth_drawable")
    if linked is not None:
        return linked
    name = sim_obj.get("sz_rdr_cloth_name")
    drawables = [o for o in bpy.data.objects if getattr(o, "sollum_type", "") == "sollumz_drawable"]
    for d in drawables:
        if _strip_suffix(d.name) == name:
            return d
    return drawables[0] if len(drawables) == 1 else None


def cloth_sim_positions_and_tris(sim_obj):
    """Simulation vertex positions as the yld is written (world space) and its triangles."""
    mat = sim_obj.matrix_world
    verts = np.array([tuple(mat @ v.co) for v in sim_obj.data.vertices], dtype=np.float64)
    tris = sim_obj.get("sz_cloth_tri_indices")
    if tris is not None and len(tris) >= 3 and max(tris) < len(verts):
        tris = np.array(list(tris), dtype=np.int64).reshape((-1, 3))
    else:
        # A new proxy mesh (or one whose stored list belongs to another mesh): its own faces,
        # quads and n-gons triangulated the way the yld export writes them.
        mesh = sim_obj.data
        mesh.calc_loop_triangles()
        tris = np.empty(len(mesh.loop_triangles) * 3, dtype=np.int64)
        mesh.loop_triangles.foreach_get("vertices", tris)
        tris = tris.reshape((-1, 3))
    # Degenerate entries (repeated corners) are padding in some files.
    keep = (tris[:, 0] != tris[:, 1]) & (tris[:, 1] != tris[:, 2]) & (tris[:, 0] != tris[:, 2])
    return verts, tris[keep]


def write_morph_positions(controller_element, points: NDArray):
    """Replace MorphController/Unknown18 with one entry per distinct cloth-driven position.

    Each entry is the position as three float32s split into 16-bit halves (low, high),
    followed by x again -- the layout every vanilla yld uses.
    """
    import struct
    from xml.etree import ElementTree as ET

    morph = controller_element.find("MorphController")
    if morph is None:
        return False
    table = morph.find("Unknown18")
    if table is None:
        table = ET.SubElement(morph, "Unknown18")
    for child in list(table):
        table.remove(child)

    def halves(f):
        lo, hi = struct.unpack("<HH", struct.pack("<f", float(f)))
        return lo, hi

    for x, y, z in cloth_morph_positions(points):
        xl, xh = halves(x)
        yl, yh = halves(y)
        zl, zh = halves(z)
        item = ET.SubElement(table, "Item")
        for tag, value in (("Unknown7", xl), ("Unknown8", xh), ("Unknown9", yl), ("Unknown10", yh),
                           ("Unknown11", zl), ("Unknown12", zh), ("Unknown13", xl), ("Unknown14", xh)):
            ET.SubElement(item, tag, value=str(value))
    return True


# How far (metres) a position may be from where it was imported and still count as unedited.
EDIT_TOLERANCE = 1e-4

# A binding that puts a vertex further than this from where it really is cannot be
# expressed by the simulation mesh (vanilla bindings stay within 2 mm): the vertex is
# outside the area the sim covers, or more than 5 cm off its surface.
BINDING_ERROR_WARNING = 0.005

# The same for cloth-driven render vertices against the yld's list of them. Merged peds
# store vertex positions slightly rounded, about 1e-4 off that list in vanilla files
# (cs_famousgunslinger_04_ms1_merge: up to 1.01e-4), which read as an edit and re-bound
# untouched cloth. A real edit moves vertices by far more than a millimetre.
MOVED_TOLERANCE = 1e-3

# Skinned vertices' group weights sum to 1 to within float noise (imported as n/255 with
# n summing to 255); cloth vertices' fake weights almost never do.
LEGACY_SKINNED_SUM_TOLERANCE = 1e-3

# Largest group of non-cloth vertices fully surrounded by cloth that is taken to be cloth.
MAX_ENCLOSED_CLUSTER = 16


def _parse_morph_positions(morph_element):
    import struct

    out = []
    table = morph_element.find("Unknown18") if morph_element is not None else None
    if table is None:
        return np.zeros((0, 3))
    for item in table:
        vals = [int(item.find(t).get("value")) if item.find(t) is not None else 0
                for t in ("Unknown7", "Unknown8", "Unknown9", "Unknown10", "Unknown11", "Unknown12")]
        out.append([struct.unpack("<f", struct.pack("<HH", vals[k], vals[k + 1]))[0] for k in (0, 2, 4)])
    return np.array(out, dtype=np.float64).reshape((-1, 3))


def original_cloth_state(sim_obj):
    """(sim positions, cloth-driven render positions) as they were imported, read back from
    the source yld (embedded copy, or the file on disk). None if unavailable."""
    import os
    from xml.etree import ElementTree as ET

    key = sim_obj.name
    if key in _original_state_cache:
        return _original_state_cache[key]

    state = None
    try:
        text = sim_obj.get("sz_cloth_yld_source")
        if text:
            root = ET.fromstring(text)
        else:
            path = sim_obj.get("sz_cloth_yld_path", "")
            root = ET.parse(path).getroot() if path and os.path.isfile(path) else None
        if root is not None:
            name = sim_obj.get("sz_rdr_cloth_name")
            for item in root.find("Clothes").findall("Item"):
                name_el = item.find("Name")
                if name_el is None or (name_el.text or "").strip() != name:
                    continue
                ctrl = item.find("Controller")
                verts = ctrl.find("VerletCloth1").find("Vertices")
                sim = np.array([[float(v.find("Position").get(a)) for a in ("x", "y", "z")] for v in verts])
                state = (sim, _parse_morph_positions(ctrl.find("MorphController")))
                break
    except Exception:
        state = None
    _original_state_cache[key] = state
    return state


def nearest_distances(points: NDArray, targets: NDArray, chunk: int = 512) -> NDArray:
    """Distance from each point to the nearest target point."""
    points = np.asarray(points, dtype=np.float64).reshape((-1, 3))
    targets = np.asarray(targets, dtype=np.float64).reshape((-1, 3))
    if len(targets) == 0:
        return np.full(len(points), np.inf)
    out = np.empty(len(points))
    for start in range(0, len(points), chunk):
        block = points[start:start + chunk]
        d = np.linalg.norm(block[:, None, :] - targets[None, :, :], axis=2)
        out[start:start + chunk] = d.min(axis=1)
    return out


def cloth_mask_from_original_positions(positions: NDArray, edges: NDArray, original_cloth: NDArray,
                                       group_weight_sums: NDArray):
    """Recover which vertices are cloth-driven when the mesh no longer matches what was
    imported and carries no sz_cloth_driven attribute (scenes from before it existed).

    - A vertex still on an original cloth-driven position is cloth-driven.
    - A vertex that was added (e.g. by subdividing) is cloth-driven when it connects to the
      cloth area and its vertex group weights do not sum to 1, or when it is part of a small
      cluster enclosed by cloth. The old importer turned the
      cloth data into fake group weights that do not sum to 1 (typically ~1.5), and new
      vertices interpolate them, while genuinely skinned vertices sum to 1 -- so a skinned
      vertex on the border of the cloth is never taken for cloth.
    Vertices that were moved off their original position are not recognised.
    """
    positions = np.asarray(positions, dtype=np.float64).reshape((-1, 3))
    if len(original_cloth) == 0:
        return None
    mask = nearest_distances(positions, original_cloth) <= EDIT_TOLERANCE
    if not mask.any():
        return None
    candidate = (~mask) & (np.abs(np.asarray(group_weight_sums) - 1.0) > LEGACY_SKINNED_SUM_TOLERANCE)
    neighbours = [[] for _ in range(len(positions))]
    for u, v in np.asarray(edges).reshape((-1, 2)):
        neighbours[u].append(v)
        neighbours[v].append(u)
    frontier = [v for v in np.nonzero(mask)[0]]
    while frontier:
        nxt = []
        for v in frontier:
            for n in neighbours[v]:
                if candidate[n] and not mask[n]:
                    mask[n] = True
                    nxt.append(n)
        frontier = nxt
    # Small clusters of vertices enclosed entirely by cloth are cloth too, whatever their
    # weights happen to sum to (interpolated fake weights can land on exactly 1). Large
    # enclosed areas are left alone: they could be genuinely skinned (a patch, a pocket).
    seen = np.zeros(len(positions), dtype=bool)
    for start in np.nonzero(~mask)[0]:
        if seen[start]:
            continue
        cluster, stack, enclosed = [], [start], True
        seen[start] = True
        while stack:
            v = stack.pop()
            cluster.append(v)
            for n in neighbours[v]:
                if mask[n]:
                    continue
                if not seen[n]:
                    seen[n] = True
                    stack.append(n)
        if len(cluster) > MAX_ENCLOSED_CLUSTER:
            continue
        if all(mask[n] or n in cluster for v in cluster for n in neighbours[v]) and                 any(mask[n] for v in cluster for n in neighbours[v]):
            mask[cluster] = True
    return mask


# ---- bone weights for cloth-driven vertices (Blender display / posing only) -------------
#
# The cloth simulation is itself skinned to bones: Controller/BoneWeightsInds holds, per
# sim vertex, up to 8 weights with indices into Controller/BoneIds (bone tags) -- one
# entry per VerletCloth1 vertex in every vanilla yld. A cloth-driven render vertex follows
# three sim vertices (its blend indices), so the bone weights it effectively has are those
# of the three sim vertices, blended by its barycentric coordinates. This is only used to
# give such vertices meaningful vertex groups in Blender; export still writes the cloth
# binding itself, never these weights.

MIN_CLOTH_VERTEX_WEIGHT = 0.001


def sim_bone_skinning(controller_element):
    """(bone tags, weights (N, 8), indices (N, 8)) of the sim's bone skinning, or None."""
    if controller_element is None:
        return None
    ids = controller_element.find("BoneIds")
    entries = controller_element.find("BoneWeightsInds")
    if ids is None or not (ids.text or "").split() or entries is None or len(entries) == 0:
        return None
    tags = [int(t) for t in ids.text.split()]
    weights = np.zeros((len(entries), 8), dtype=np.float64)
    indices = np.zeros((len(entries), 8), dtype=np.int64)
    for row, item in enumerate(entries):
        for child in item:
            slot = child.tag[-1]
            if not slot.isdigit() or int(slot) > 7:
                continue
            if child.tag.startswith("Weight"):
                weights[row, int(slot)] = float(child.get("value", 0))
            elif child.tag.startswith("Index"):
                indices[row, int(slot)] = int(child.get("value", 0))
    if indices.max(initial=0) >= len(tags):
        return None
    return tags, weights, indices


def cloth_vertex_bone_weights(blend_indices: NDArray, blend_weights: NDArray,
                              sim_weights: NDArray, sim_indices: NDArray, num_bones: int):
    """Bone weights of cloth-driven vertices from their binding and the sim's skinning.

    blend_indices / blend_weights are the vertices' stored blend data (255, t0, t1, t2 as
    whole sim vertex numbers, see join_sim_indices / bary(t2), bary(t1), bary(t0), offset).
    Returns (weights (M, num_bones), valid (M,)):
    rows sum to 1; valid is False where a binding points outside the sim (left untouched).
    """
    num_sim = len(sim_weights)
    per_sim = np.zeros((num_sim, num_bones), dtype=np.float64)
    rows = np.repeat(np.arange(num_sim), sim_indices.shape[1])
    np.add.at(per_sim, (rows, sim_indices.ravel()), sim_weights.ravel())
    totals = per_sim.sum(axis=1, keepdims=True)
    per_sim = np.divide(per_sim, totals, out=np.zeros_like(per_sim), where=totals > 0)

    corners = np.asarray(blend_indices, dtype=np.int64)[:, 1:4]                 # t0, t1, t2
    bary = np.asarray(blend_weights, dtype=np.float64)[:, [2, 1, 0]]            # bary(t0..t2)
    sums = bary.sum(axis=1, keepdims=True)
    bary = np.where(sums > 0, bary / np.where(sums > 0, sums, 1), 1.0 / 3.0)
    valid = (corners < num_sim).all(axis=1) & (corners >= 0).all(axis=1)
    safe = np.where(valid[:, None], corners, 0)

    out = (per_sim[safe] * bary[:, :, None]).sum(axis=1)
    out[out < MIN_CLOTH_VERTEX_WEIGHT] = 0.0
    totals = out.sum(axis=1, keepdims=True)
    out = np.divide(out, totals, out=np.zeros_like(out), where=totals > 0)
    valid &= totals[:, 0] > 0
    return out, valid

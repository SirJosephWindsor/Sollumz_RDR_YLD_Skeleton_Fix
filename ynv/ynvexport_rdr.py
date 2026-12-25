"""Export a Sollumz RDR2 navmesh object hierarchy to CodeX <RDR2Navmesh> XML.

Edge adjacency is rebuilt from geometry (polys that share both edge vertex positions are neighbours), polygon
indices of unedited polys are kept where possible, and special links / per-poly link lists are remapped.
"""
import json
import math
from dataclasses import dataclass, field

import bpy

from .. import logger
from ..sollumz_properties import SollumType
from ..cwxml.navmesh_rdr import (
    RDRNavmesh, NavPolygon, NavEdge, NavSpecialLink, NO_AREA, NO_POLY, f32,
    compute_centroid_bytes, compute_poly_links, split_t_junctions,
)
from .navattrs import (
    A_POLY_ID, A_FLAGS_LO, A_FLAGS_HI, A_AUDIO, A_WATER_DEPTH, A_UNK2CC, A_UNK30A, A_CENTROID, A_GEO_SUM,
    A_E_AREA, A_E_POLY, A_E_SPACE, A_E_FLAGS, A_STITCH_FLIP, stitch_edge_attr, join_flags, geo_sum,
    P_POLY_LINKS, P_LINK_ORIG, link_state,
)

MAX_POLYS = NO_POLY        # poly ids are 15 bits and 32767 means "none"
MAX_VERTS = 65535          # vertex indices are 16 bits
MAX_POLY_VERTS = 2047      # IndexCount is 11 bits
MAX_POLY_LINKS = 63        # LinkCount is 6 bits
MAX_ADJ_AREAS = 32
BOUNDS_TOLERANCE = 0.001


@dataclass
class PolyRec:
    verts: list
    edges: list            # stored NavEdge per edge (from attributes)
    orig_id: int
    flags: int
    audio: int
    water_depth: int
    unk2cc: int
    unk30a: int
    centroid: int
    geo: float
    source: str            # object name, for messages
    new_index: int = -1
    is_original: bool = False
    unchanged: bool = False    # an original poly whose shape was not edited
    out_edges: list = field(default_factory=list)

    # split_t_junctions() works on .vertices
    @property
    def vertices(self):
        return self.verts

    @vertices.setter
    def vertices(self, value):
        self.verts = value


def _children_recursive(obj):
    for c in obj.children:
        yield c
        yield from _children_recursive(c)


def _vkey(v):
    return (f32(v[0]), f32(v[1]), f32(v[2]))


def _read_attr(mesh, name, count, default, domain):
    attr = mesh.attributes.get(name)
    if attr is None:
        return [default] * count
    if attr.domain != domain or attr.data_type != "INT":
        logger.warning(f"{mesh.name}: attribute '{name}' should be INT on {domain}, ignoring it")
        return [default] * count
    vals = [0] * count
    attr.data.foreach_get("value", vals)
    return vals


def _read_float_attr(mesh, name, count, default, domain):
    attr = mesh.attributes.get(name)
    if attr is None or attr.domain != domain or attr.data_type != "FLOAT":
        return [default] * count
    vals = [0.0] * count
    attr.data.foreach_get("value", vals)
    return vals


def _edge_from_vals(area_plus1, poly, space, flags):
    if area_plus1 <= 0:
        return NavEdge(NO_AREA, NO_POLY, space & 0x1F, flags & 0xFFF)
    return NavEdge((area_plus1 - 1) & 0xFFFF, poly & 0x7FFF, space & 0x1F, flags & 0xFFF)


def collect_face_polys(obj) -> list:
    mesh = obj.data
    mw = obj.matrix_world
    nf, nl = len(mesh.polygons), len(mesh.loops)
    pv = {a: _read_attr(mesh, a, nf, d, "FACE") for a, d in (
        (A_POLY_ID, 0), (A_FLAGS_LO, 0), (A_FLAGS_HI, 0), (A_AUDIO, 0), (A_WATER_DEPTH, 0),
        (A_UNK2CC, 0), (A_UNK30A, 0), (A_CENTROID, 0))}
    geo = _read_float_attr(mesh, A_GEO_SUM, nf, math.nan, "FACE")
    ev = {a: _read_attr(mesh, a, nl, d, "CORNER") for a, d in (
        (A_E_AREA, 0), (A_E_POLY, NO_POLY), (A_E_SPACE, 0), (A_E_FLAGS, 0))}
    world = [_vkey(mw @ v.co) for v in mesh.vertices]

    recs = []
    for f in mesh.polygons:
        loops = range(f.loop_start, f.loop_start + f.loop_total)
        verts = [world[mesh.loops[li].vertex_index] for li in loops]
        edges = [_edge_from_vals(ev[A_E_AREA][li], ev[A_E_POLY][li], ev[A_E_SPACE][li], ev[A_E_FLAGS][li])
                 for li in loops]
        i = f.index
        recs.append(PolyRec(verts, edges, pv[A_POLY_ID][i] - 1, join_flags(pv[A_FLAGS_LO][i], pv[A_FLAGS_HI][i]),
                            pv[A_AUDIO][i], pv[A_WATER_DEPTH][i], pv[A_UNK2CC][i], pv[A_UNK30A][i],
                            pv[A_CENTROID][i], geo[i], obj.name))
    return recs


def collect_stitch_polys(obj) -> list:
    mesh = obj.data
    mw = obj.matrix_world
    ne = len(mesh.edges)
    pv = {a: _read_attr(mesh, a, ne, d, "EDGE") for a, d in (
        (A_POLY_ID, 0), (A_FLAGS_LO, 0), (A_FLAGS_HI, 0), (A_AUDIO, 0), (A_WATER_DEPTH, 0),
        (A_UNK2CC, 0), (A_UNK30A, 0), (A_CENTROID, 0))}
    geo = _read_float_attr(mesh, A_GEO_SUM, ne, math.nan, "EDGE")
    ev = {}
    for s in (0, 1):
        for a, d in ((A_E_AREA, 0), (A_E_POLY, NO_POLY), (A_E_SPACE, 0), (A_E_FLAGS, 0)):
            n = stitch_edge_attr(a, s)
            ev[n] = _read_attr(mesh, n, ne, d, "EDGE")
    flip = _read_attr(mesh, A_STITCH_FLIP, ne, 0, "EDGE")
    world = [_vkey(mw @ v.co) for v in mesh.vertices]

    recs = []
    for e in mesh.edges:
        i = e.index
        verts = [world[e.vertices[0]], world[e.vertices[1]]]
        if flip[i]:
            verts.reverse()
        edges = [_edge_from_vals(*(ev[stitch_edge_attr(a, s)][i] for a in (A_E_AREA, A_E_POLY, A_E_SPACE, A_E_FLAGS)))
                 for s in (0, 1)]
        recs.append(PolyRec(verts, edges, pv[A_POLY_ID][i] - 1, join_flags(pv[A_FLAGS_LO][i], pv[A_FLAGS_HI][i]),
                            pv[A_AUDIO][i], pv[A_WATER_DEPTH][i], pv[A_UNK2CC][i], pv[A_UNK30A][i],
                            pv[A_CENTROID][i], geo[i], obj.name))
    return recs


def order_polys(recs):
    """Unedited polys keep their original order; new polys (and duplicates of a poly) go at the end."""
    seen = set()
    originals, new = [], []
    for r in recs:
        if r.orig_id >= 0 and r.orig_id not in seen:
            seen.add(r.orig_id)
            r.is_original = True
            originals.append(r)
        else:
            new.append(r)
    originals.sort(key=lambda r: r.orig_id)
    ordered = originals + new
    old_to_new = {}
    for i, r in enumerate(ordered):
        r.new_index = i
        if r.is_original:
            old_to_new[r.orig_id] = i
    return ordered, old_to_new


def build_edges(ordered, old_to_new, area_id):
    """Polys are neighbours across an edge when one has a->b and the other b->a (consistent winding).

    Stitch polys (2 vertices) have both directions; in game data the stitch edge running the same direction as
    the face edge connects to the face, the other one faces the neighbouring tile. Faces with no directed
    partner fall back to any face sharing the edge (flipped faces).

    Where an unchanged poly meets nothing new or edited, its edge stays as the file had it: the game leaves
    some touching edges unconnected.
    """
    directed = {}
    for r in ordered:
        n = len(r.verts)
        for i in range(n):
            directed.setdefault((r.verts[i], r.verts[(i + 1) % n]), []).append(r.new_index)

    for r in ordered:
        n = len(r.verts)
        r.out_edges = []
        for i in range(n):
            stored = r.edges[i] if i < len(r.edges) else NavEdge()
            a, b = r.verts[i], r.verts[(i + 1) % n]
            if n >= 3:
                other_ids = [pi for pi in directed.get((b, a), []) if pi != r.new_index]
            else:
                # stitch poly: the edge running the same direction as the face's edge is the connected one
                other_ids = [pi for pi in directed.get((a, b), [])
                             if pi != r.new_index and len(ordered[pi].verts) >= 3]
            if not other_ids and n >= 3:
                other_ids = [pi for pi in directed.get((a, b), [])
                             if pi != r.new_index and len(ordered[pi].verts) >= 3]
            if r.unchanged:
                added = [pi for pi in other_ids if not ordered[pi].unchanged]
                if not added:
                    if stored.area_id != area_id:
                        r.out_edges.append(NavEdge(stored.area_id, stored.poly_id, stored.space_around_vertex,
                                                   stored.flags))
                        continue
                    target = old_to_new.get(stored.poly_id)
                    if target is not None and ordered[target].unchanged:
                        r.out_edges.append(NavEdge(area_id, target, stored.space_around_vertex, stored.flags))
                        continue
                elif stored.area_id == NO_AREA:
                    other_ids = added
            area, poly = NO_AREA, NO_POLY
            if other_ids:
                stored_new = old_to_new.get(stored.poly_id) if stored.area_id == area_id else None
                if stored_new is not None and stored_new in other_ids:
                    area, poly = area_id, stored_new
                else:
                    area, poly = area_id, other_ids[0]
            elif stored.area_id not in (area_id, NO_AREA):
                area, poly = stored.area_id, stored.poly_id  # connection into a neighbouring tile
            r.out_edges.append(NavEdge(area, poly, stored.space_around_vertex, stored.flags))


def _point_in_poly_xy(p, verts):
    inside = False
    n = len(verts)
    for i in range(n):
        x1, y1 = verts[i][0], verts[i][1]
        x2, y2 = verts[(i + 1) % n][0], verts[(i + 1) % n][1]
        if (y1 > p[1]) != (y2 > p[1]):
            x = x1 + (p[1] - y1) * (x2 - x1) / (y2 - y1)
            if p[0] < x:
                inside = not inside
    return inside


def _poly_center(verts):
    n = len(verts)
    return tuple(sum(v[a] for v in verts) / n for a in range(3))


def find_poly_at(ordered, pos):
    best, best_d = None, math.inf
    for r in ordered:
        if len(r.verts) < 3:
            continue
        if _point_in_poly_xy(pos, r.verts):
            d = abs(_poly_center(r.verts)[2] - pos[2])
            if d < best_d:
                best, best_d = r.new_index, d
    if best is not None:
        return best
    for r in ordered:
        if len(r.verts) < 3:
            continue
        c = _poly_center(r.verts)
        d = sum((c[a] - pos[a]) ** 2 for a in range(3))
        if d < best_d:
            best, best_d = r.new_index, d
    return best if best is not None else 0


def _poly_near(r, pos, margin=1.0):
    xs = [v[0] for v in r.verts]
    ys = [v[1] for v in r.verts]
    return min(xs) - margin <= pos[0] <= max(xs) + margin and min(ys) - margin <= pos[1] <= max(ys) + margin


def build_special_links(link_objs, ordered, old_to_new, area_id):
    def sort_key(o):
        idx = o.sz_nav_link.link_index
        return (idx if idx >= 0 else 1 << 30, o.name)

    links = []
    kept = {}    # original link index -> index in this export, for links unchanged since import
    for o in sorted(link_objs, key=sort_key):
        mesh = o.data
        if len(mesh.vertices) < 2:
            logger.warning(f"Special link '{o.name}' needs 2 vertices (start, end); skipped")
            continue
        p1 = _vkey(o.matrix_world @ mesh.vertices[0].co)
        p2 = _vkey(o.matrix_world @ mesh.vertices[1].co)
        lp = o.sz_nav_link
        a1, a2 = lp.area_id1, lp.area_id2
        if a1 == 0 and a2 == 0 and lp.link_index < 0:
            a1 = a2 = area_id  # newly created link
        polys = []
        for area, old, pos in ((a1, lp.poly_id1, p1), (a2, lp.poly_id2, p2)):
            if area != area_id:
                polys.append(old)
                continue
            # keep the original poly while it exists; only re-find it from the position if it was deleted
            new = old_to_new.get(old) if lp.link_index >= 0 else None
            if new is None:
                new = find_poly_at(ordered, pos)
            polys.append(new)
        if lp.link_index >= 0 and lp.link_index not in kept and o.get(P_LINK_ORIG) == link_state(o, o.matrix_world):
            expected = [old_to_new.get(old) if area == area_id else old
                        for area, old in ((a1, lp.poly_id1), (a2, lp.poly_id2))]
            if polys == expected:
                kept[lp.link_index] = len(links)
        links.append(NavSpecialLink(lp.link_type, lp.angle, a1, a2, polys[0], polys[1], p1, p2))
    return links, kept


def export_ynv_rdr(root: bpy.types.Object, filepath: str) -> bool:
    props = root.sz_navmesh
    area_id = props.area_id
    if not (props.aabb_max[0] > props.aabb_min[0] and props.aabb_max[1] > props.aabb_min[1]):
        logger.error(f"{root.name}: this navmesh has no tile bounds, so it cannot be exported. Only RDR2 "
                     f"navmeshes can be exported (GTA V ones cannot); a new one needs Bounds Min/Max set")
        return False

    poly_objs, stitch_objs, link_objs = [], [], []
    for c in _children_recursive(root):
        if c.type != "MESH":
            continue
        if c.sollum_type == SollumType.NAVMESH_POLY_MESH:
            poly_objs.append(c)
        elif c.sollum_type == SollumType.NAVMESH_STITCH_MESH:
            stitch_objs.append(c)
        elif c.sollum_type == SollumType.NAVMESH_SPECIAL_LINK:
            link_objs.append(c)

    if not poly_objs:
        logger.error(f"{root.name}: no '{SollumType.NAVMESH_POLY_MESH}' child mesh found")
        return False

    recs = []
    for o in poly_objs:
        recs.extend(collect_face_polys(o))
    for o in stitch_objs:
        recs.extend(collect_stitch_polys(o))

    # ---- validation
    ok = True
    if len(recs) > MAX_POLYS - 1:
        logger.error(f"{root.name}: {len(recs)} polys, the limit is {MAX_POLYS - 1}")
        ok = False
    unique_verts = {v for r in recs for v in r.verts}
    if len(unique_verts) > MAX_VERTS:
        logger.error(f"{root.name}: {len(unique_verts)} vertices, the limit is {MAX_VERTS}")
        ok = False
    big = [r for r in recs if len(r.verts) > MAX_POLY_VERTS]
    if big:
        logger.error(f"{root.name}: {len(big)} polys have more than {MAX_POLY_VERTS} vertices")
        ok = False
    degenerate = sum(1 for r in recs if len(set(r.verts)) != len(r.verts))
    if degenerate:
        logger.warning(f"{root.name}: {degenerate} polys repeat a vertex position (merge by distance may help)")

    bmin, bmax = list(props.aabb_min), list(props.aabb_max)
    link_points = []
    for o in link_objs:
        for v in o.data.vertices[:2]:
            link_points.append(o.matrix_world @ v.co)
    all_points = list(unique_verts) + [tuple(p) for p in link_points]
    outside = [p for p in all_points
               if not (bmin[0] - BOUNDS_TOLERANCE <= p[0] <= bmax[0] + BOUNDS_TOLERANCE
                       and bmin[1] - BOUNDS_TOLERANCE <= p[1] <= bmax[1] + BOUNDS_TOLERANCE)]
    if outside:
        p = outside[0]
        logger.error(f"{root.name}: {len(outside)} vertices/link points are outside this tile's X/Y bounds "
                     f"({bmin[0]}, {bmin[1]}) - ({bmax[0]}, {bmax[1]}), e.g. ({p[0]:.2f}, {p[1]:.2f}). "
                     f"Navmesh geometry must stay inside its tile")
        ok = False
    if not ok:
        return False

    # Z range grows to fit the data (vertices are stored as 16-bit fractions of the bounds)
    if all_points:
        bmin[2] = min(bmin[2], min(p[2] for p in all_points))
        bmax[2] = max(bmax[2], max(p[2] for p in all_points))
    if bmax[2] - bmin[2] <= 0:
        bmax[2] = bmin[2] + 1.0

    # ---- build
    ordered, old_to_new = order_polys(recs)
    removed = [i for i in range(max(old_to_new.keys(), default=-1) + 1) if i not in old_to_new]
    adj = [int(a) for a in props.adj_area_ids.split()] if props.adj_area_ids.strip() else [area_id, NO_AREA]
    if removed and any(a not in (area_id, NO_AREA) for a in adj):
        logger.warning(f"{root.name}: {len(removed)} original polys were deleted, so later poly indices shifted. "
                       f"Neighbouring tiles that link into this tile by poly index may need re-exporting")
    # A vertex sitting in the middle of another poly's edge (e.g. a doorway meeting a long room wall) blocks the
    # connection, because polys only link through edges whose both vertices match. Split those edges first.
    # Only junctions involving new/edited polys are fixed, so untouched game data stays exactly as it was.
    for r in ordered:
        r.unchanged = r.is_original and not math.isnan(r.geo) and f32(geo_sum(r.verts)) == r.geo
    tj = split_t_junctions(ordered, edited=[not r.unchanged for r in ordered])
    if tj:
        logger.info(f"{root.name}: split {tj} T-junction(s) so touching polys can connect")
    build_edges(ordered, old_to_new, area_id)

    nm = RDRNavmesh(content_flags=props.content_flags, area_id=area_id, build_id=props.build_id,
                    aabb_min=tuple(bmin), aabb_max=tuple(bmax))
    edited = 0
    for r in ordered:
        p = NavPolygon(flags=r.flags, audio=r.audio & 0xF, water_depth=r.water_depth & 0x7,
                       unk2cc=r.unk2cc & 0x3, unk30a=r.unk30a & 0xFF,
                       vertices=r.verts, edges=r.out_edges)
        # geo sum is stored as float32 at import from the same float32 vertices, so unedited polys match exactly
        unchanged = r.is_original and not math.isnan(r.geo) and f32(geo_sum(r.verts)) == r.geo
        if unchanged:
            p.centroid_x, p.centroid_y = r.centroid & 0xFF, (r.centroid >> 8) & 0xFF
        else:
            edited += 1
            if len(r.verts) >= 3:
                p.centroid_x, p.centroid_y = compute_centroid_bytes(r.verts)
            else:
                p.centroid_x, p.centroid_y = r.centroid & 0xFF, (r.centroid >> 8) & 0xFF
        nm.polygons.append(p)

    nm.special_links, kept_links = build_special_links(link_objs, ordered, old_to_new, area_id)
    # the lists the file had, renumbered for deleted polys and links
    kept = {old_to_new[int(old)]: [kept_links[i] for i in links if i in kept_links]
            for old, links in json.loads(root.get(P_POLY_LINKS, "{}")).items() if int(old) in old_to_new}
    compute_poly_links(nm, kept, kept_links.values())
    over = [i for i, p in enumerate(nm.polygons) if len(p.links) > MAX_POLY_LINKS]
    if over:
        logger.error(f"{root.name}: poly {over[0]} has {len(nm.polygons[over[0]].links)} special links "
                     f"(limit {MAX_POLY_LINKS})")
        return False
    if nm.special_links:
        nm.content_flags |= 2
    nm.content_flags |= 1

    referenced = {e.area_id for p in nm.polygons for e in p.edges}
    for a in sorted(referenced):
        if a not in adj:
            adj.append(a)
    if len(adj) > MAX_ADJ_AREAS:
        logger.error(f"{root.name}: references {len(adj)} areas, the limit is {MAX_ADJ_AREAS}")
        return False
    nm.adj_area_ids = adj

    nm.write_xml(filepath)
    logger.info(f"{root.name}: {len(nm.polygons)} polys ({edited} new/edited), "
                f"{len(nm.special_links)} special links")

    from ..sollumz_preferences import get_export_settings
    if get_export_settings().rdr_build_ynv:
        from . import ynvbuild_rdr
        ynvbuild_rdr.build(filepath)
    return True

"""RDR2 navmesh (.ynv.xml) reader/writer matching the CodeX <RDR2Navmesh> XML format.

Pure Python (no bpy / mathutils) so it can be tested outside Blender.
"""
import math
import struct
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field

NO_AREA = 65535
NO_POLY = 32767

# Rsc8NavmeshPolyFlags (CodeX). Bit -> name. Bits 0-7 Flags1, 8-19 Flags2, 20-31 Flags3, 32-35 Flags4.
POLY_FLAGS = {
    "Small": 1 << 0, "Large": 1 << 1, "Unk3": 1 << 2, "Sheltered": 1 << 3,
    "Unused10": 1 << 4, "Unused20": 1 << 5, "SwitchedOffForPeds": 1 << 6, "Water": 1 << 7,
    "DangerKeepAway1": 1 << 8, "DangerKeepAway2": 1 << 9, "Sheltered2": 1 << 10, "Unk12": 1 << 11,
    "NearCarNode": 1 << 12, "Interior": 1 << 13, "Isolated": 1 << 14, "ZeroAreaStitchPolyDLC": 1 << 15,
    "NetworkSpawnCandidate": 1 << 16, "Road": 1 << 17, "Unk19": 1 << 18, "LiesAlongEdgeOfMesh": 1 << 19,
    "Unk21": 1 << 20, "Unk22": 1 << 21, "Unk23": 1 << 22, "Muddy": 1 << 23,
    "Sheltered3": 1 << 24, "Vegetation": 1 << 25, "Boardwalk": 1 << 26, "Pavement": 1 << 27,
    "Unk29": 1 << 28, "Door": 1 << 29, "Stairs": 1 << 30, "SteepSlope": 1 << 31,
    "Unk33": 1 << 32, "Shelter4": 1 << 33, "Unk35": 1 << 34, "Unk36": 1 << 35,
}
EDGE_FLAGS = {
    "AdjacencyDisabled": 1, "EdgeProvidesCover": 2, "HighDropOverEdge": 4,
    "ExternalEdge": 8, "Unknown16": 16,
}
CONTENT_FLAGS = {"Polygons": 1, "SpecialLinks": 2, "Vehicle": 4, "Unknown8": 8, "Unknown16": 16}


def parse_flags(text, table):
    """Parse a C# [Flags] enum string ("A, B" or a number) into an int."""
    if text is None:
        return 0
    text = text.strip()
    if not text or text == "0" or text == "None":
        return 0
    value = 0
    for part in text.replace("|", ",").split(","):
        part = part.strip()
        if not part:
            continue
        if part.lstrip("-").isdigit():
            value |= int(part)
        elif part in table:
            value |= table[part]
        else:
            raise ValueError(f"Unknown flag '{part}'")
    return value


def format_flags(value, table):
    """Format an int like C# Enum.ToString() on a [Flags] enum (ascending bit order, leftover as number)."""
    if value == 0:
        return "0"
    names = []
    rest = value
    for name, bit in sorted(table.items(), key=lambda kv: kv[1]):
        if value & bit == bit:
            names.append(name)
            rest &= ~bit
    if rest:
        return str(value)  # C# prints the plain number if bits can't be fully named
    return ", ".join(names)


def f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def fmt_float(x):
    """Shortest string that round-trips as float32 (matches .NET Core float.ToString())."""
    x = f32(x)
    if x == 0:
        return "0"
    if x.is_integer() and abs(x) < 1e7:
        return str(int(x))
    for p in range(1, 10):
        s = f"{x:.{p}g}"
        if f32(float(s)) == x:
            break
    if "e" in s:
        s = repr(float(s))  # rare; keep it parseable
        if "e" in s:
            s = f"{x:f}".rstrip("0").rstrip(".")
    return s


@dataclass
class NavEdge:
    area_id: int = NO_AREA
    poly_id: int = NO_POLY
    space_around_vertex: int = 0
    flags: int = 0

    @classmethod
    def from_text(cls, text):
        parts = [p.strip() for p in text.split(";")]
        if len(parts) != 4:
            return cls()
        return cls(int(parts[0]), int(parts[1]), int(parts[2]), parse_flags(parts[3], EDGE_FLAGS))

    def to_text(self):
        return f"{self.area_id}; {self.poly_id}; {self.space_around_vertex}; {format_flags(self.flags, EDGE_FLAGS)}"


@dataclass
class NavPolygon:
    flags: int = 0
    audio: int = 0
    water_depth: int = 0
    centroid_x: int = 0
    centroid_y: int = 0
    unk2cc: int = 0
    unk30a: int = 0
    vertices: list = field(default_factory=list)   # list of (x, y, z)
    edges: list = field(default_factory=list)      # list of NavEdge, edge i runs vertices[i] -> vertices[i+1]
    links: list = field(default_factory=list)      # indices into Navmesh.special_links


@dataclass
class NavSpecialLink:
    type: int = 0
    angle: int = 0
    area_id1: int = 0
    area_id2: int = 0
    poly_id1: int = 0
    poly_id2: int = 0
    position1: tuple = (0.0, 0.0, 0.0)
    position2: tuple = (0.0, 0.0, 0.0)


@dataclass
class RDRNavmesh:
    content_flags: int = 0
    area_id: int = 0
    build_id: int = 0
    aabb_min: tuple = (0.0, 0.0, 0.0)
    aabb_max: tuple = (0.0, 0.0, 0.0)
    adj_area_ids: list = field(default_factory=list)
    polygons: list = field(default_factory=list)
    special_links: list = field(default_factory=list)

    # ------------------------------------------------------------------ reading
    @staticmethod
    def is_rdr_navmesh_file(filepath):
        for _, elem in ET.iterparse(filepath, events=("start",)):
            return elem.tag == "RDR2Navmesh"
        return False

    @classmethod
    def from_xml_file(cls, filepath):
        root = ET.parse(filepath).getroot()
        if root.tag != "RDR2Navmesh":
            raise ValueError(f"Expected <RDR2Navmesh> root, got <{root.tag}>")
        nm = cls()
        nm.content_flags = parse_flags(_text(root, "ContentFlags"), CONTENT_FLAGS)
        nm.area_id = _val(root, "AreaID")
        nm.build_id = _val(root, "BuildID")
        nm.aabb_min = _vec(root.find("AABBMin"))
        nm.aabb_max = _vec(root.find("AABBMax"))
        adj = _text(root, "AdjAreaIDs")
        nm.adj_area_ids = [int(x) for x in adj.split()] if adj else []
        polys = root.find("Polygons")
        if polys is not None:
            for item in polys:
                p = NavPolygon()
                p.flags = parse_flags(_text(item, "Flags"), POLY_FLAGS)
                p.audio = _val(item, "Audio")
                p.water_depth = _val(item, "WaterDepth")
                p.centroid_x = _val(item, "CentroidX")
                p.centroid_y = _val(item, "CentroidY")
                p.unk2cc = _val(item, "Unk2Cc")
                p.unk30a = _val(item, "Unk30a")
                verts = item.find("Vertices")
                p.vertices = [_vec(v) for v in verts] if verts is not None else []
                edges = item.find("Edges")
                p.edges = [NavEdge.from_text(e.text or "") for e in edges] if edges is not None else []
                links = _text(item, "Links")
                p.links = [int(x) for x in links.split()] if links else []
                nm.polygons.append(p)
        links = root.find("SpecialLinks")
        if links is not None:
            for item in links:
                nm.special_links.append(NavSpecialLink(
                    type=_val(item, "Type"), angle=_val(item, "Angle"),
                    area_id1=_val(item, "AreaID1"), area_id2=_val(item, "AreaID2"),
                    poly_id1=_val(item, "PolyID1"), poly_id2=_val(item, "PolyID2"),
                    position1=_vec(item.find("Position1")), position2=_vec(item.find("Position2"))))
        return nm

    # ------------------------------------------------------------------ writing
    def to_xml_string(self):
        out = ['<?xml version="1.0" encoding="UTF-8"?>', "<RDR2Navmesh>"]
        w = out.append
        ext = tuple(self.aabb_max[i] - self.aabb_min[i] for i in range(3))
        w(f" <ContentFlags>{format_flags(self.content_flags, CONTENT_FLAGS)}</ContentFlags>")
        w(f' <AreaID value="{self.area_id}" />')
        w(f' <BuildID value="{self.build_id}" />')
        w(f" <AABBMin {_vattr(self.aabb_min)} />")
        w(f" <AABBMax {_vattr(self.aabb_max)} />")
        w(f" <Extents {_vattr(ext)} />")
        w(f" <AdjAreaIDs>{' '.join(str(a) for a in self.adj_area_ids)}</AdjAreaIDs>")
        if self.polygons:
            w(" <Polygons>")
            for i, p in enumerate(self.polygons):
                w(f'  <Item i="{i}">')
                if p.flags:
                    w(f"   <Flags>{format_flags(p.flags, POLY_FLAGS)}</Flags>")
                for tag, v in (("Audio", p.audio), ("WaterDepth", p.water_depth), ("CentroidX", p.centroid_x),
                               ("CentroidY", p.centroid_y), ("Unk2Cc", p.unk2cc), ("Unk30a", p.unk30a)):
                    if v:
                        w(f'   <{tag} value="{v}" />')
                w("   <Vertices>")
                for v in p.vertices:
                    w(f"    <Item {_vattr(v)} />")
                w("   </Vertices>")
                w("   <Edges>")
                for e in p.edges:
                    w(f"    <Item>{e.to_text()}</Item>")
                w("   </Edges>")
                if p.links:
                    w(f"   <Links>{' '.join(str(l) for l in p.links)}</Links>")
                w("  </Item>")
            w(" </Polygons>")
        else:
            w(" <Polygons />")
        if self.special_links:
            w(" <SpecialLinks>")
            for i, l in enumerate(self.special_links):
                w(f'  <Item i="{i}">')
                w(f'   <Type value="{l.type}" />')
                w(f'   <Angle value="{l.angle}" />')
                w(f'   <AreaID1 value="{l.area_id1}" />')
                w(f'   <AreaID2 value="{l.area_id2}" />')
                w(f'   <PolyID1 value="{l.poly_id1}" />')
                w(f'   <PolyID2 value="{l.poly_id2}" />')
                w(f"   <Position1 {_vattr(l.position1)} />")
                w(f"   <Position2 {_vattr(l.position2)} />")
                w("  </Item>")
            w(" </SpecialLinks>")    # none: no element, as for a game navmesh without links
        w("</RDR2Navmesh>")
        return "\n".join(out) + "\n"

    def write_xml(self, filepath):
        with open(filepath, "w", encoding="utf-8", newline="\n") as f:
            f.write(self.to_xml_string())


# ---------------------------------------------------------------------- derived data
def _half_floor(v):
    return math.floor(v * 2.0) / 2.0


def _half_ceil(v):
    return math.ceil(v * 2.0) / 2.0


def compute_centroid_bytes(vertices):
    """Approximate the CentroidX/Y bytes: vertex mean, relative to the poly's half-metre cell AABB, in 0..255.

    Matches the game data for most (not all) polys; exporters keep the original value for unedited polys.
    """
    if not vertices:
        return 0, 0
    out = []
    for axis in (0, 1):
        vals = [v[axis] for v in vertices]
        lo, hi = _half_floor(min(vals)), _half_ceil(max(vals))
        if hi <= lo:
            out.append(0)
            continue
        m = sum(vals) / len(vals)
        out.append(max(0, min(255, int((m - lo) / (hi - lo) * 256))))
    return out[0], out[1]


def compute_poly_links(navmesh, kept=None, kept_links=()):
    """Each poly lists the special links that start or end on it (in this area).

    `kept` ({poly index: [link indices]}) holds the lists read from the file, already renumbered, and
    `kept_links` the links unchanged since then. Those stay exactly where the file had them, because the
    game's lists do not always follow from the links' poly ids. Other links are added by their poly ids.

    Exact duplicate links (seen in game files, where the list is written twice) are only listed once,
    pointing at the first copy.
    """
    def key(l):
        return (l.type, l.angle, l.area_id1, l.area_id2, l.poly_id1, l.poly_id2,
                tuple(f32(c) for c in l.position1), tuple(f32(c) for c in l.position2))

    kept_links = set(kept_links)
    for i, p in enumerate(navmesh.polygons):
        p.links = list((kept or {}).get(i, ()))
    seen = {key(navmesh.special_links[li]) for li in kept_links}
    for li, l in enumerate(navmesh.special_links):
        if li in kept_links or key(l) in seen:
            continue
        seen.add(key(l))
        targets = []
        if l.area_id1 == navmesh.area_id:
            targets.append(l.poly_id1)
        if l.area_id2 == navmesh.area_id and l.poly_id2 not in targets:
            targets.append(l.poly_id2)
        for pid in targets:
            if 0 <= pid < len(navmesh.polygons):
                navmesh.polygons[pid].links.append(li)
    for p in navmesh.polygons:      # the game's lists are always in ascending order
        p.links.sort()


# ---------------------------------------------------------------------- T-junctions
def split_t_junctions(polys, tolerance=0.01, only_open=False, edited=None):
    """Insert vertices into edges that have another poly's vertex lying on them (a "T-junction").

    `polys` is a list of objects with `.vertices` (list of xyz tuples) and `.edges` (one entry per vertex,
    edge i runs vertices[i] -> vertices[i+1]). Split edges copy the original edge's data.
    Two polys can only be linked when they share both vertices of an edge, so after this a wall edge that a
    doorway poly touches in the middle gets the doorway's corners and can be connected.
    With only_open=True, edges that are already connected (area_id != 65535) are not split.
    `edited` (optional, one bool per poly) limits the fix to junctions involving a new/edited poly: an edge
    is split only if its poly is edited or the vertex on it belongs to an edited poly. Untouched game data
    is left as it was.
    Returns the number of vertices inserted.
    """
    cell = 2.0
    grid = {}
    edited_verts = set()
    for k, p in enumerate(polys):
        for v in p.vertices:
            grid.setdefault((int(math.floor(v[0] / cell)), int(math.floor(v[1] / cell))), set()).add(v)
        if edited is not None and edited[k]:
            edited_verts.update(p.vertices)

    inserted = 0
    for k, p in enumerate(polys):
        n = len(p.vertices)
        if n < 3:
            continue  # 2-vertex stitch polys are left alone
        poly_edited = edited is None or edited[k]
        new_verts, new_edges = [], []
        for i in range(n):
            a, b = p.vertices[i], p.vertices[(i + 1) % n]
            new_verts.append(a)
            new_edges.append(p.edges[i])
            if only_open and getattr(p.edges[i], "area_id", NO_AREA) != NO_AREA:
                continue
            dx, dy, dz = b[0] - a[0], b[1] - a[1], b[2] - a[2]
            length2 = dx * dx + dy * dy + dz * dz
            if length2 < tolerance * tolerance:
                continue
            cx0, cx1 = sorted((int(math.floor(a[0] / cell)), int(math.floor(b[0] / cell))))
            cy0, cy1 = sorted((int(math.floor(a[1] / cell)), int(math.floor(b[1] / cell))))
            hits = []
            for cx in range(cx0 - 1, cx1 + 2):
                for cy in range(cy0 - 1, cy1 + 2):
                    for v in grid.get((cx, cy), ()):
                        if v == a or v == b or not (poly_edited or v in edited_verts):
                            continue
                        t = ((v[0] - a[0]) * dx + (v[1] - a[1]) * dy + (v[2] - a[2]) * dz) / length2
                        if t <= 1e-4 or t >= 1 - 1e-4:
                            continue
                        q = (a[0] + t * dx - v[0], a[1] + t * dy - v[1], a[2] + t * dz - v[2])
                        if q[0] * q[0] + q[1] * q[1] + q[2] * q[2] <= tolerance * tolerance:
                            hits.append((t, v))
            for _, v in sorted(set(hits)):
                if v in p.vertices or v in new_verts:
                    continue
                new_verts.append(v)
                new_edges.append(_copy_edge(p.edges[i]))
                inserted += 1
        if len(new_verts) != n:
            p.vertices, p.edges = new_verts, new_edges
    return inserted


def _copy_edge(e):
    try:
        return NavEdge(e.area_id, e.poly_id, e.space_around_vertex, e.flags)
    except AttributeError:
        return e


def link_open_edges(navmesh):
    """Connect unconnected edges that now exactly match another poly's unconnected edge (opposite direction).

    Existing connections are left alone. Returns the number of edge pairs linked.
    """
    directed = {}
    for pi, p in enumerate(navmesh.polygons):
        n = len(p.vertices)
        if n < 3:
            continue  # stitch polys follow a different direction rule; never auto-link them here
        for i in range(n):
            if p.edges[i].area_id == NO_AREA:
                directed.setdefault((p.vertices[i], p.vertices[(i + 1) % n]), []).append((pi, i))
    linked = 0
    for (a, b), lst in directed.items():
        for pi, i in lst:
            e = navmesh.polygons[pi].edges[i]
            if e.area_id != NO_AREA:
                continue
            for qj, j in directed.get((b, a), []):
                f = navmesh.polygons[qj].edges[j]
                if qj == pi or f.area_id != NO_AREA:
                    continue
                e.area_id, e.poly_id = navmesh.area_id, qj
                f.area_id, f.poly_id = navmesh.area_id, pi
                linked += 1
                break
    return linked


# ---------------------------------------------------------------------- helpers
def _text(parent, tag):
    e = parent.find(tag)
    return e.text if e is not None else None


def _val(parent, tag, default=0):
    e = parent.find(tag)
    if e is None:
        return default
    return int(e.get("value", default))


def _vec(e):
    if e is None:
        return (0.0, 0.0, 0.0)
    return (float(e.get("x", 0)), float(e.get("y", 0)), float(e.get("z", 0)))


def _vattr(v):
    return f'x="{fmt_float(v[0])}" y="{fmt_float(v[1])}" z="{fmt_float(v[2])}"'

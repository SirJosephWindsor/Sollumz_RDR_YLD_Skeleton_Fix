"""Names of the mesh attributes used to store RDR2 navmesh data on Blender meshes, plus flag colour helpers."""
import json

from ..cwxml.navmesh_rdr import POLY_FLAGS, f32

# Per polygon (FACE domain on the poly mesh, EDGE domain on the stitch mesh)
# IDs are stored +1 so that the default value 0 (what Blender gives new faces/corners) means "none / new".
A_POLY_ID = "nav_poly_id"          # original polygon index in the file + 1 (0 = new poly)
A_FLAGS_LO = "nav_flags_lo"        # poly flag bits 0-31 (stored as signed int32)
A_FLAGS_HI = "nav_flags_hi"        # poly flag bits 32-35
A_AUDIO = "nav_audio"
A_WATER_DEPTH = "nav_water_depth"
A_UNK2CC = "nav_unk2cc"
A_UNK30A = "nav_unk30a"
A_CENTROID = "nav_centroid"        # original CentroidX | CentroidY << 8
A_GEO_SUM = "nav_geo_sum"          # checksum of vertex positions at import, to detect edited polys
A_COLOR = "nav_color"
A_STITCH_FLIP = "nav_flip"         # stitch mesh only: 1 if Blender stored the edge's vertices opposite to the file

POLY_INT_ATTRS = (A_POLY_ID, A_FLAGS_LO, A_FLAGS_HI, A_AUDIO, A_WATER_DEPTH, A_UNK2CC, A_UNK30A, A_CENTROID)

# Per edge of a polygon (CORNER domain on the poly mesh: corner i = edge from vertex i to vertex i+1)
A_E_AREA = "nav_e_area"            # adjacent area ID + 1 (0 = no adjacency)
A_E_POLY = "nav_e_poly"
A_E_SPACE = "nav_e_space"
A_E_FLAGS = "nav_e_flags"
EDGE_INT_ATTRS = (A_E_AREA, A_E_POLY, A_E_SPACE, A_E_FLAGS)


def stitch_edge_attr(name, side):
    """Stitch (2-vertex) polys keep the data of both their edges on the Blender edge: nav_e0_*, nav_e1_*."""
    return name.replace("nav_e_", f"nav_e{side}_")


# Custom properties keeping what the file had, so an export can leave untouched data exactly as it was
P_POLY_LINKS = "sz_nav_poly_links"   # root: {original poly index: [original special link indices]}
P_LINK_ORIG = "sz_nav_orig"          # special link object: its values and end points at import


def link_state(obj, matrix):
    """A special link's values and end points, to tell whether it was changed since import."""
    lp = obj.sz_nav_link
    points = [f32(c) for v in obj.data.vertices[:2] for c in (matrix @ v.co)]
    return json.dumps([lp.link_type, lp.angle, lp.area_id1, lp.area_id2, lp.poly_id1, lp.poly_id2] + points)


def split_flags(flags):
    lo = flags & 0xFFFFFFFF
    if lo >= 0x80000000:
        lo -= 0x100000000
    return lo, (flags >> 32) & 0xF


def join_flags(lo, hi):
    return (lo & 0xFFFFFFFF) | ((hi & 0xF) << 32)


def geo_sum(verts):
    s = 0.0
    for i, v in enumerate(verts):
        k = i + 1
        s += (v[0] * 1.0 + v[1] * 3.0 + v[2] * 7.0) * k
    return s


def flags_color(flags, water_depth=0):
    """Viewport colour for a poly, similar to CodeX's DisplayColour."""
    f = flags
    r = g = b = 0.05
    if f & POLY_FLAGS["DangerKeepAway1"]:
        r += 0.25
    if f & POLY_FLAGS["DangerKeepAway2"]:
        r += 0.25
    if f & POLY_FLAGS["Pavement"]:
        g += 0.25
    if f & POLY_FLAGS["Door"]:
        r += 0.5
        b += 0.5
    if f & POLY_FLAGS["Stairs"]:
        r += 0.5
        g += 0.25
    if f & POLY_FLAGS["Water"]:
        b += 0.15 * (8 - water_depth)
    if f & POLY_FLAGS["Muddy"]:
        r += 0.2
        g += 0.1
    if f & POLY_FLAGS["Interior"]:
        b += 0.1
    if f & POLY_FLAGS["Road"]:
        b += 0.1
    if f & POLY_FLAGS["Vegetation"]:
        g += 0.15
    if f & POLY_FLAGS["Isolated"]:
        r += 0.15
        g += 0.15
    # lift everything so the mesh is readable in the viewport
    return (min(1.0, r + 0.25), min(1.0, g + 0.3), min(1.0, b + 0.25), 1.0)

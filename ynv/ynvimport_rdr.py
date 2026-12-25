"""Import RDR2 navmesh XML (<RDR2Navmesh>, as written by CodeX) into Blender."""
import json
import os
import bpy
from mathutils import Matrix

from ..cwxml.navmesh_rdr import RDRNavmesh, NavEdge, NO_AREA, f32
from ..sollumz_properties import SollumType, SOLLUMZ_UI_NAMES
from .navattrs import (
    A_POLY_ID, A_FLAGS_LO, A_FLAGS_HI, A_AUDIO, A_WATER_DEPTH, A_UNK2CC, A_UNK30A, A_CENTROID, A_GEO_SUM, A_COLOR,
    A_STITCH_FLIP,
    POLY_INT_ATTRS, EDGE_INT_ATTRS, A_E_AREA, A_E_POLY, A_E_SPACE, A_E_FLAGS,
    stitch_edge_attr, split_flags, geo_sum, flags_color, P_POLY_LINKS, P_LINK_ORIG, link_state,
)

NAV_MATERIAL_NAME = "Sollumz Navmesh"


def get_nav_material():
    """Material showing the per-face nav_color attribute."""
    mat = bpy.data.materials.get(NAV_MATERIAL_NAME)
    if mat is not None:
        return mat
    mat = bpy.data.materials.new(NAV_MATERIAL_NAME)
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    bsdf = next((n for n in nodes if n.type == "BSDF_PRINCIPLED"), None)
    attr = nodes.new("ShaderNodeAttribute")
    attr.attribute_name = A_COLOR
    attr.location = (-300, 300)
    if bsdf is not None:
        mat.node_tree.links.new(attr.outputs["Color"], bsdf.inputs["Base Color"])
    mat.diffuse_color = (0.3, 0.6, 0.3, 1.0)
    return mat


def _poly_values(p, idx):
    lo, hi = split_flags(p.flags)
    return {
        A_POLY_ID: idx + 1, A_FLAGS_LO: lo, A_FLAGS_HI: hi, A_AUDIO: p.audio, A_WATER_DEPTH: p.water_depth,
        A_UNK2CC: p.unk2cc, A_UNK30A: p.unk30a, A_CENTROID: p.centroid_x | (p.centroid_y << 8),
    }


def _edge_values(e):
    area = 0 if e.area_id == NO_AREA else e.area_id + 1
    return {A_E_AREA: area, A_E_POLY: e.poly_id, A_E_SPACE: e.space_around_vertex, A_E_FLAGS: e.flags}


def _vkey(v):
    return (f32(v[0]), f32(v[1]), f32(v[2]))


def _build_vertex_table(polys):
    verts, lookup = [], {}
    for p in polys:
        for v in p.vertices:
            k = _vkey(v)
            if k not in lookup:
                lookup[k] = len(verts)
                verts.append(k)
    return verts, lookup


def create_poly_mesh_obj(navmesh, poly_indices):
    polys = [navmesh.polygons[i] for i in poly_indices]
    verts, lookup = _build_vertex_table(polys)
    faces = [[lookup[_vkey(v)] for v in p.vertices] for p in polys]

    name = SOLLUMZ_UI_NAMES[SollumType.NAVMESH_POLY_MESH]
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts, [], faces)
    # from_pydata merges nothing and keeps face/loop order, so face i == polys[i] and loop j == edge j
    if len(mesh.polygons) != len(polys):
        raise RuntimeError("Navmesh poly count changed while building the mesh")

    for a in POLY_INT_ATTRS:
        mesh.attributes.new(a, "INT", "FACE")
    mesh.attributes.new(A_GEO_SUM, "FLOAT", "FACE")
    mesh.attributes.new(A_COLOR, "FLOAT_COLOR", "FACE")
    for a in EDGE_INT_ATTRS:
        mesh.attributes.new(a, "INT", "CORNER")

    face_vals = {a: [] for a in POLY_INT_ATTRS}
    geo, col = [], []
    corner_vals = {a: [] for a in EDGE_INT_ATTRS}
    for idx, p in zip(poly_indices, polys):
        for k, v in _poly_values(p, idx).items():
            face_vals[k].append(v)
        geo.append(geo_sum([_vkey(v) for v in p.vertices]))
        col.extend(flags_color(p.flags, p.water_depth))
        for e in p.edges:
            for k, v in _edge_values(e).items():
                corner_vals[k].append(v)
        # pad if a poly had fewer edge strings than vertices
        for _ in range(len(p.vertices) - len(p.edges)):
            for k, v in _edge_values(_default_edge()).items():
                corner_vals[k].append(v)

    for a, vals in face_vals.items():
        mesh.attributes[a].data.foreach_set("value", vals)
    mesh.attributes[A_GEO_SUM].data.foreach_set("value", geo)
    mesh.attributes[A_COLOR].data.foreach_set("color", col)
    for a, vals in corner_vals.items():
        mesh.attributes[a].data.foreach_set("value", vals)

    mesh.materials.append(get_nav_material())
    obj = bpy.data.objects.new(name, mesh)
    obj.sollum_type = SollumType.NAVMESH_POLY_MESH
    obj.color = (0.3, 0.7, 0.3, 1.0)
    return obj


def _default_edge():
    return NavEdge()


def create_stitch_mesh_obj(navmesh, poly_indices):
    """2-vertex 'zero area stitch' polys can't be Blender faces, so they become loose edges."""
    polys = [navmesh.polygons[i] for i in poly_indices]
    verts, lookup = _build_vertex_table(polys)
    edges = [[lookup[_vkey(p.vertices[0])], lookup[_vkey(p.vertices[1])]] for p in polys]

    name = SOLLUMZ_UI_NAMES[SollumType.NAVMESH_STITCH_MESH]
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts, edges, [])

    for a in POLY_INT_ATTRS:
        mesh.attributes.new(a, "INT", "EDGE")
    mesh.attributes.new(A_GEO_SUM, "FLOAT", "EDGE")
    for side in (0, 1):
        for a in EDGE_INT_ATTRS:
            mesh.attributes.new(stitch_edge_attr(a, side), "INT", "EDGE")

    # Blender may store an edge's vertex pair in either order; record what the file had per Blender edge.
    mesh.attributes.new(A_STITCH_FLIP, "INT", "EDGE")
    vals = {a: [0] * len(polys) for a in POLY_INT_ATTRS}
    geo = [0.0] * len(polys)
    flip = [0] * len(polys)
    evals = {stitch_edge_attr(a, s): [0] * len(polys) for s in (0, 1) for a in EDGE_INT_ATTRS}
    for bi, be in enumerate(mesh.edges):
        idx = poly_indices[bi]   # from_pydata keeps edge order
        p = polys[bi]
        flip[bi] = int(lookup[_vkey(p.vertices[0])] != be.vertices[0])
        for k, v in _poly_values(p, idx).items():
            vals[k][bi] = v
        geo[bi] = geo_sum([_vkey(v) for v in p.vertices])
        pe = list(p.edges) + [_default_edge()] * (2 - len(p.edges))
        for s in (0, 1):
            for k, v in _edge_values(pe[s]).items():
                evals[stitch_edge_attr(k, s)][bi] = v
    for a, v in vals.items():
        mesh.attributes[a].data.foreach_set("value", v)
    mesh.attributes[A_GEO_SUM].data.foreach_set("value", geo)
    mesh.attributes[A_STITCH_FLIP].data.foreach_set("value", flip)
    for a, v in evals.items():
        mesh.attributes[a].data.foreach_set("value", v)

    obj = bpy.data.objects.new(name, mesh)
    obj.sollum_type = SollumType.NAVMESH_STITCH_MESH
    return obj


def create_special_link_objs(navmesh, parent, collection):
    group = bpy.data.objects.new("Special Links", None)
    group.empty_display_size = 0
    group.parent = parent
    collection.objects.link(group)
    for i, l in enumerate(navmesh.special_links):
        mesh = bpy.data.meshes.new(f"Link {i}")
        mesh.from_pydata([l.position1, l.position2], [[0, 1]], [])
        obj = bpy.data.objects.new(f"{SOLLUMZ_UI_NAMES[SollumType.NAVMESH_SPECIAL_LINK]} {i}", mesh)
        obj.sollum_type = SollumType.NAVMESH_SPECIAL_LINK
        props = obj.sz_nav_link
        props.link_index = i
        props.link_type = l.type
        props.angle = l.angle
        props.area_id1 = l.area_id1
        props.area_id2 = l.area_id2
        props.poly_id1 = l.poly_id1
        props.poly_id2 = l.poly_id2
        obj[P_LINK_ORIG] = link_state(obj, Matrix())
        obj.parent = group
        obj.show_in_front = True
        collection.objects.link(obj)
    return group


def navmesh_to_obj(navmesh: RDRNavmesh, name: str):
    collection = bpy.context.collection
    root = bpy.data.objects.new(name, None)
    root.sollum_type = SollumType.NAVMESH
    root.empty_display_size = 0
    collection.objects.link(root)

    props = root.sz_navmesh
    props.area_id = navmesh.area_id
    props.build_id = navmesh.build_id
    props.content_flags = navmesh.content_flags
    props.aabb_min = navmesh.aabb_min
    props.aabb_max = navmesh.aabb_max
    props.adj_area_ids = " ".join(str(a) for a in navmesh.adj_area_ids)
    root[P_POLY_LINKS] = json.dumps({i: p.links for i, p in enumerate(navmesh.polygons) if p.links})

    face_ids = [i for i, p in enumerate(navmesh.polygons) if len(p.vertices) >= 3]
    stitch_ids = [i for i, p in enumerate(navmesh.polygons) if len(p.vertices) == 2]
    skipped = len(navmesh.polygons) - len(face_ids) - len(stitch_ids)
    if skipped:
        print(f"Warning: skipped {skipped} navmesh polys with fewer than 2 vertices")

    poly_obj = create_poly_mesh_obj(navmesh, face_ids)
    poly_obj.parent = root
    collection.objects.link(poly_obj)

    stitch_obj = create_stitch_mesh_obj(navmesh, stitch_ids)
    stitch_obj.parent = root
    collection.objects.link(stitch_obj)

    create_special_link_objs(navmesh, root, collection)
    return root


def import_ynv_rdr(filepath):
    navmesh = RDRNavmesh.from_xml_file(filepath)
    name = os.path.basename(filepath)
    if name.lower().endswith(".ynv.xml"):
        name = name[:-8]
    return navmesh_to_obj(navmesh, name)

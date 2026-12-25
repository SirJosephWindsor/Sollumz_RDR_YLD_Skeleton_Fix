import os
import traceback
import bpy
import bmesh
from bpy_extras.io_utils import ImportHelper
from mathutils import Vector

from ..sollumz_properties import SollumType
from ..cwxml.navmesh_rdr import POLY_FLAGS
from .navattrs import (
    A_FLAGS_LO, A_FLAGS_HI, A_AUDIO, A_WATER_DEPTH, A_COLOR, POLY_INT_ATTRS, EDGE_INT_ATTRS,
    split_flags, join_flags, flags_color,
)


def _is_poly_mesh_edit(context):
    obj = context.active_object
    return (obj is not None and obj.type == "MESH" and obj.mode == "EDIT"
            and obj.sollum_type == SollumType.NAVMESH_POLY_MESH)


def _ensure_layers(bm):
    """Make sure all navmesh attributes exist (e.g. on a mesh the user built from scratch)."""
    for a in POLY_INT_ATTRS:
        if bm.faces.layers.int.get(a) is None:
            bm.faces.layers.int.new(a)
    for a in EDGE_INT_ATTRS:
        if bm.loops.layers.int.get(a) is None:
            bm.loops.layers.int.new(a)
    if bm.faces.layers.float_color.get(A_COLOR) is None:
        bm.faces.layers.float_color.new(A_COLOR)


def _face_flags(f, lo, hi):
    return join_flags(f[lo], f[hi])


class SOLLUMZ_OT_nav_get_poly_flags(bpy.types.Operator):
    """Load the flags of the active face into the panel"""
    bl_idname = "sollumz.nav_get_poly_flags"
    bl_label = "Get From Active Face"

    @classmethod
    def poll(cls, context):
        return _is_poly_mesh_edit(context)

    def execute(self, context):
        obj = context.active_object
        bm = bmesh.from_edit_mesh(obj.data)
        _ensure_layers(bm)
        f = bm.faces.active
        if f is None:
            sel = [x for x in bm.faces if x.select]
            f = sel[0] if sel else None
        if f is None:
            self.report({"WARNING"}, "No active face")
            return {"CANCELLED"}
        lo, hi = bm.faces.layers.int[A_FLAGS_LO], bm.faces.layers.int[A_FLAGS_HI]
        flags = _face_flags(f, lo, hi)
        props = context.scene.sz_nav_poly_edit
        for name, bit in POLY_FLAGS.items():
            setattr(props, f"f_{name}", bool(flags & bit))
        props.audio = f[bm.faces.layers.int[A_AUDIO]]
        props.water_depth = f[bm.faces.layers.int[A_WATER_DEPTH]]
        return {"FINISHED"}


class SOLLUMZ_OT_nav_set_poly_flags(bpy.types.Operator):
    """Apply the panel's flags to all selected faces"""
    bl_idname = "sollumz.nav_set_poly_flags"
    bl_label = "Apply To Selected Faces"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return _is_poly_mesh_edit(context)

    def execute(self, context):
        props = context.scene.sz_nav_poly_edit
        flags = 0
        for name, bit in POLY_FLAGS.items():
            if getattr(props, f"f_{name}"):
                flags |= bit
        lo_v, hi_v = split_flags(flags)
        count = 0
        for obj in context.objects_in_mode_unique_data:
            if obj.sollum_type != SollumType.NAVMESH_POLY_MESH:
                continue
            bm = bmesh.from_edit_mesh(obj.data)
            _ensure_layers(bm)
            L = bm.faces.layers
            lo, hi = L.int[A_FLAGS_LO], L.int[A_FLAGS_HI]
            au, wd, col = L.int[A_AUDIO], L.int[A_WATER_DEPTH], L.float_color[A_COLOR]
            for f in bm.faces:
                if not f.select:
                    continue
                f[lo], f[hi] = lo_v, hi_v
                f[au], f[wd] = props.audio, props.water_depth
                f[col] = flags_color(flags, props.water_depth)
                count += 1
            bmesh.update_edit_mesh(obj.data)
        self.report({"INFO"}, f"Set flags on {count} faces")
        return {"FINISHED"}


class SOLLUMZ_OT_nav_select_by_flag(bpy.types.Operator):
    """Select all faces that have the given flag"""
    bl_idname = "sollumz.nav_select_by_flag"
    bl_label = "Select Faces By Flag"
    bl_options = {"REGISTER", "UNDO"}

    flag: bpy.props.EnumProperty(name="Flag", items=[(n, n, "") for n in POLY_FLAGS])
    extend: bpy.props.BoolProperty(name="Extend", default=False)

    @classmethod
    def poll(cls, context):
        return _is_poly_mesh_edit(context)

    def invoke(self, context, event):
        return context.window_manager.invoke_props_dialog(self)

    def execute(self, context):
        bit = POLY_FLAGS[self.flag]
        obj = context.active_object
        bm = bmesh.from_edit_mesh(obj.data)
        _ensure_layers(bm)
        lo, hi = bm.faces.layers.int[A_FLAGS_LO], bm.faces.layers.int[A_FLAGS_HI]
        n = 0
        for f in bm.faces:
            has = bool(_face_flags(f, lo, hi) & bit)
            if has:
                f.select_set(True)
                n += 1
            elif not self.extend:
                f.select_set(False)
        bm.select_flush_mode()
        bmesh.update_edit_mesh(obj.data)
        self.report({"INFO"}, f"{n} faces have {self.flag}")
        return {"FINISHED"}


class SOLLUMZ_OT_nav_refresh_colors(bpy.types.Operator):
    """Recolour all faces from their flags"""
    bl_idname = "sollumz.nav_refresh_colors"
    bl_label = "Refresh Flag Colours"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        return obj is not None and obj.type == "MESH" and obj.sollum_type == SollumType.NAVMESH_POLY_MESH

    def execute(self, context):
        obj = context.active_object
        was_edit = obj.mode == "EDIT"
        if was_edit:
            bm = bmesh.from_edit_mesh(obj.data)
        else:
            bm = bmesh.new()
            bm.from_mesh(obj.data)
        _ensure_layers(bm)
        L = bm.faces.layers
        lo, hi, wd, col = L.int[A_FLAGS_LO], L.int[A_FLAGS_HI], L.int[A_WATER_DEPTH], L.float_color[A_COLOR]
        for f in bm.faces:
            f[col] = flags_color(_face_flags(f, lo, hi), f[wd])
        if was_edit:
            bmesh.update_edit_mesh(obj.data)
        else:
            bm.to_mesh(obj.data)
            bm.free()
        return {"FINISHED"}


class SOLLUMZ_OT_nav_add_special_link(bpy.types.Operator):
    """Add a special link (climb / drop / jump) from the 3D cursor, 2 m forward and 2 m down"""
    bl_idname = "sollumz.nav_add_special_link"
    bl_label = "Add Special Link"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        return obj is not None and obj.mode == "OBJECT" and _find_navmesh_root(obj) is not None

    def execute(self, context):
        root = _find_navmesh_root(context.active_object)
        group = next((c for c in root.children if c.type == "EMPTY" and c.name.startswith("Special Links")), root)
        c = context.scene.cursor.location
        mesh = bpy.data.meshes.new("Link")
        mesh.from_pydata([tuple(c), (c.x, c.y + 2.0, c.z - 2.0)], [[0, 1]], [])
        obj = bpy.data.objects.new("NavMesh Special Link", mesh)
        obj.sollum_type = SollumType.NAVMESH_SPECIAL_LINK
        lp = obj.sz_nav_link
        lp.link_index = -1
        lp.link_type = 4
        lp.area_id1 = lp.area_id2 = root.sz_navmesh.area_id
        obj.parent = group
        # the vertices are world positions, so a moved navmesh must not move the new link
        obj.matrix_parent_inverse = group.matrix_world.inverted()
        obj.show_in_front = True
        context.collection.objects.link(obj)
        return {"FINISHED"}


class SOLLUMZ_OT_ynv_import(bpy.types.Operator, ImportHelper):
    """Import RDR2 navmesh XML files (.ynv.xml) from CodeX or OpenRDR2"""
    bl_idname = "sollumz.ynv_import"
    bl_label = "Import YNV"
    bl_options = {"UNDO"}

    filename_ext = ".ynv.xml"
    filter_glob: bpy.props.StringProperty(default="*.ynv.xml", options={"HIDDEN"})
    directory: bpy.props.StringProperty(subtype="DIR_PATH", options={"HIDDEN", "SKIP_SAVE"})
    files: bpy.props.CollectionProperty(type=bpy.types.OperatorFileListElement, options={"HIDDEN", "SKIP_SAVE"})

    def execute(self, context):
        from .ynvimport import import_ynv
        names = [f.name for f in self.files if f.name] or [os.path.basename(self.filepath)]
        directory = self.directory or os.path.dirname(self.filepath)
        for name in names:
            path = os.path.join(directory, name)
            try:
                import_ynv(path)
            except Exception:
                self.report({"ERROR"}, f"Failed to import {name}:\n{traceback.format_exc()}")
                return {"CANCELLED"}
        self.report({"INFO"}, f"Imported {len(names)} navmesh file(s)")
        return {"FINISHED"}


class SOLLUMZ_OT_ynv_export(bpy.types.Operator):
    """Export the selected RDR2 navmesh(es) to .ynv.xml for CodeX or OpenRDR2"""
    bl_idname = "sollumz.ynv_export"
    bl_label = "Export YNV"

    directory: bpy.props.StringProperty(subtype="DIR_PATH", options={"HIDDEN"})
    filter_folder: bpy.props.BoolProperty(default=True, options={"HIDDEN"})

    @classmethod
    def poll(cls, context):
        return bool(_selected_navmesh_roots(context))

    def invoke(self, context, event):
        context.window_manager.fileselect_add(self)
        return {"RUNNING_MODAL"}

    def execute(self, context):
        from .ynvexport_rdr import export_ynv_rdr
        from .. import logger
        if context.active_object is not None and context.active_object.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")
        directory = bpy.path.abspath(self.directory)
        done = 0
        with logger.use_operator_logger(self):
            for root in _selected_navmesh_roots(context):
                name = root.name.split(".")[0]
                path = os.path.join(directory, name + ".ynv.xml")
                try:
                    if export_ynv_rdr(root, path):
                        done += 1
                        logger.info(f"Exported '{path}'")
                except Exception:
                    logger.error(f"Failed to export {root.name}:\n{traceback.format_exc()}")
        return {"FINISHED"} if done else {"CANCELLED"}


class SOLLUMZ_OT_ynv_cut_tile(bpy.types.Operator):
    """Cut the navmesh to its tile: polygons crossing the tile edge are split exactly on the border and
everything outside is removed. Special links with an end outside the tile are deleted"""
    bl_idname = "sollumz.ynv_cut_tile"
    bl_label = "Cut Tile"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return bool(_selected_navmesh_roots(context))

    def execute(self, context):
        if context.active_object is not None and context.active_object.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")
        msgs = []
        for root in _selected_navmesh_roots(context):
            msgs.append(cut_navmesh_to_tile(root))
        self.report({"INFO"}, "; ".join(msgs))
        return {"FINISHED"}


def cut_navmesh_to_tile(root):
    p = root.sz_navmesh
    x0, y0 = p.aabb_min[0], p.aabb_min[1]
    x1, y1 = p.aabb_max[0], p.aabb_max[1]
    if x1 <= x0 or y1 <= y0:
        return f"{root.name}: tile bounds not set"

    removed_faces = removed_edges = removed_links = 0
    for obj in _children_recursive(root):
        if obj.type != "MESH":
            continue
        if obj.sollum_type in (SollumType.NAVMESH_POLY_MESH, SollumType.NAVMESH_STITCH_MESH):
            mw, mwi = obj.matrix_world, obj.matrix_world.inverted()
            bm = bmesh.new()
            bm.from_mesh(obj.data)
            nf, ne = len(bm.faces), len(bm.edges)
            # (point on plane, outward normal) for the 4 tile sides, in the object's local space
            planes = [((x0, y0, 0), (-1, 0, 0)), ((x1, y0, 0), (1, 0, 0)),
                      ((x0, y0, 0), (0, -1, 0)), ((x0, y1, 0), (0, 1, 0))]
            for co, no in planes:
                lco = mwi @ Vector(co)
                lno = (mwi.to_3x3().transposed().inverted() @ Vector(no)).normalized()
                geom = list(bm.verts) + list(bm.edges) + list(bm.faces)
                # clear_outer removes geometry on the positive (outside) side of the plane
                bmesh.ops.bisect_plane(bm, geom=geom, dist=1e-5, plane_co=lco, plane_no=lno,
                                       clear_outer=True, clear_inner=False)
            # snap border vertices exactly onto the tile edge (bisect leaves tiny float error)
            for v in bm.verts:
                w = mw @ v.co
                w.x = min(max(w.x, x0), x1)
                w.y = min(max(w.y, y0), y1)
                for edge_val, axis in ((x0, 0), (x1, 0), (y0, 1), (y1, 1)):
                    if abs(w[axis] - edge_val) < 1e-3:
                        w[axis] = edge_val
                v.co = mwi @ w
            if obj.sollum_type == SollumType.NAVMESH_POLY_MESH:
                loose = [v for v in bm.verts if not v.link_faces]
            else:
                loose = [v for v in bm.verts if not v.link_edges]
            bmesh.ops.delete(bm, geom=loose, context="VERTS")
            if obj.sollum_type == SollumType.NAVMESH_POLY_MESH:
                stray = [e for e in bm.edges if not e.link_faces]
                bmesh.ops.delete(bm, geom=stray, context="EDGES")
            removed_faces += max(0, nf - len(bm.faces))
            removed_edges += max(0, ne - len(bm.edges)) if obj.sollum_type == SollumType.NAVMESH_STITCH_MESH else 0
            bm.to_mesh(obj.data)
            bm.free()
            obj.data.update()
        elif obj.sollum_type == SollumType.NAVMESH_SPECIAL_LINK:
            pts = [obj.matrix_world @ v.co for v in obj.data.vertices[:2]]
            if any(not (x0 <= q.x <= x1 and y0 <= q.y <= y1) for q in pts):
                bpy.data.objects.remove(obj)
                removed_links += 1
    return (f"{root.name}: cut to tile ({removed_faces} faces net removed, "
            f"{removed_links} links removed)")


def _children_recursive(obj):
    out = []
    for c in obj.children:
        out.append(c)
        out.extend(_children_recursive(c))
    return out


def _selected_navmesh_roots(context):
    roots = []
    objs = context.selected_objects or ([context.active_object] if context.active_object else [])
    for o in objs:
        r = _find_navmesh_root(o)
        if r is not None and r not in roots:
            roots.append(r)
    if not roots:
        all_roots = [o for o in context.scene.objects if o.sollum_type == SollumType.NAVMESH]
        if len(all_roots) == 1:
            roots = all_roots
    return roots


def _find_navmesh_root(obj):
    while obj is not None:
        if obj.sollum_type == SollumType.NAVMESH:
            return obj
        obj = obj.parent
    return None

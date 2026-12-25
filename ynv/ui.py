import bpy

from ..sollumz_preferences import get_export_settings
from ..sollumz_properties import SollumType
from ..sollumz_ui import SOLLUMZ_PT_OBJECT_PANEL
from ..cwxml.navmesh_rdr import POLY_FLAGS
from .operators import (
    SOLLUMZ_OT_nav_get_poly_flags, SOLLUMZ_OT_nav_set_poly_flags, SOLLUMZ_OT_nav_select_by_flag,
    SOLLUMZ_OT_nav_refresh_colors, SOLLUMZ_OT_nav_add_special_link,
    SOLLUMZ_OT_ynv_import, SOLLUMZ_OT_ynv_export, SOLLUMZ_OT_ynv_cut_tile,
)

# Flags worth showing first; the rest are under "Other / unknown"
COMMON_FLAGS = ("Water", "Sheltered", "Interior", "Pavement", "Road", "Boardwalk", "Stairs", "Door",
                "Muddy", "Vegetation", "SteepSlope", "DangerKeepAway1", "DangerKeepAway2", "Isolated",
                "NetworkSpawnCandidate", "NearCarNode", "SwitchedOffForPeds", "Small", "Large")


class SOLLUMZ_PT_NAVMESH_PANEL(bpy.types.Panel):
    bl_label = "Navmesh"
    bl_idname = "SOLLUMZ_PT_NAVMESH_PANEL"
    bl_space_type = "PROPERTIES"
    bl_region_type = "WINDOW"
    bl_options = {"HIDE_HEADER"}
    bl_parent_id = SOLLUMZ_PT_OBJECT_PANEL.bl_idname

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        return obj is not None and obj.sollum_type in (SollumType.NAVMESH, SollumType.NAVMESH_SPECIAL_LINK)

    def draw(self, context):
        layout = self.layout
        layout.use_property_split = True
        obj = context.active_object
        if obj.sollum_type == SollumType.NAVMESH:
            p = obj.sz_navmesh
            layout.prop(p, "area_id")
            layout.prop(p, "build_id")
            layout.prop(p, "content_flags")
            layout.prop(p, "aabb_min")
            layout.prop(p, "aabb_max")
            layout.prop(p, "adj_area_ids")
            layout.label(text="Geometry must stay inside the X/Y bounds; Z grows on export.", icon="INFO")
        else:
            p = obj.sz_nav_link
            layout.label(text="Vertex 0 = start, vertex 1 = end", icon="INFO")
            layout.prop(p, "link_type")
            layout.prop(p, "angle")
            layout.prop(p, "area_id1")
            layout.prop(p, "poly_id1")
            layout.prop(p, "area_id2")
            layout.prop(p, "poly_id2")
            layout.prop(p, "link_index")


NAV_TYPES = (SollumType.NAVMESH, SollumType.NAVMESH_POLY_MESH, SollumType.NAVMESH_STITCH_MESH,
             SollumType.NAVMESH_SPECIAL_LINK)


class SOLLUMZ_PT_YNV_TOOL_PANEL(bpy.types.Panel):
    bl_label = "YNV"
    bl_idname = "SOLLUMZ_PT_YNV_TOOL_PANEL"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Sollumz Tools"
    bl_options = {"DEFAULT_CLOSED"}
    bl_parent_id = "SOLLUMZ_PT_rdr_fork"
    bl_order = 7

    def draw_header(self, context):
        self.layout.label(text="", icon="MOD_MESHDEFORM")

    def draw(self, context):
        layout = self.layout
        row = layout.row(align=True)
        row.operator(SOLLUMZ_OT_ynv_import.bl_idname, icon="IMPORT")
        row.operator(SOLLUMZ_OT_ynv_export.bl_idname, icon="EXPORT")
        layout.prop(get_export_settings(), "rdr_build_ynv")
        layout.operator(SOLLUMZ_OT_ynv_cut_tile.bl_idname, icon="SELECT_INTERSECT")

        obj = context.active_object
        if obj is None or obj.sollum_type not in NAV_TYPES:
            layout.label(text="Select a navmesh to edit it", icon="INFO")
            return
        layout.separator()
        layout.operator(SOLLUMZ_OT_nav_add_special_link.bl_idname, icon="CON_TRACKTO")
        if obj.sollum_type != SollumType.NAVMESH_POLY_MESH:
            return
        layout.operator(SOLLUMZ_OT_nav_refresh_colors.bl_idname, icon="COLOR")
        if obj.mode != "EDIT":
            layout.label(text="Enter Edit Mode to edit poly flags", icon="INFO")
            return

        props = context.scene.sz_nav_poly_edit
        row = layout.row(align=True)
        row.operator(SOLLUMZ_OT_nav_get_poly_flags.bl_idname, icon="EYEDROPPER")
        row.operator(SOLLUMZ_OT_nav_select_by_flag.bl_idname, text="", icon="RESTRICT_SELECT_OFF")

        grid = layout.grid_flow(columns=2, even_columns=True)
        for name in COMMON_FLAGS:
            grid.prop(props, f"f_{name}")
        layout.prop(props, "audio")
        layout.prop(props, "water_depth")
        box = layout.box()
        box.label(text="Other / unknown flags")
        grid = box.grid_flow(columns=2, even_columns=True)
        for name in POLY_FLAGS:
            if name not in COMMON_FLAGS:
                grid.prop(props, f"f_{name}")
        layout.operator(SOLLUMZ_OT_nav_set_poly_flags.bl_idname, icon="CHECKMARK")

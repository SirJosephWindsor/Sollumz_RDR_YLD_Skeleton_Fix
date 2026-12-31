"""Sollumz Tools > Sir Joseph's Fork Options: everything this fork adds to the sidebar, in one
place. The feature panels live with their own code and only name this panel as their parent; the
loose buttons and the fork's settings are drawn here."""

from bpy.types import Panel

from .sollumz_preferences import get_import_settings, get_export_settings

FORK_PANEL_ID = "SOLLUMZ_PT_rdr_fork"


class _Sidebar:
    bl_category = "Sollumz Tools"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_options = {"DEFAULT_CLOSED"}


class SOLLUMZ_PT_rdr_fork(_Sidebar, Panel):
    bl_idname = FORK_PANEL_ID
    bl_label = "Sir Joseph's Fork Options"
    bl_order = 0

    def draw_header(self, context):
        self.layout.label(text="", icon="SOLO_ON")

    def draw(self, context):
        from . import rdr_fork_update

        rdr_fork_update.draw(self.layout, context)


class SOLLUMZ_PT_rdr_fork_tools(_Sidebar, Panel):
    bl_idname = "SOLLUMZ_PT_rdr_fork_tools"
    bl_label = "Tools"
    bl_parent_id = FORK_PANEL_ID
    bl_order = 8

    def draw_header(self, context):
        self.layout.label(text="", icon="TOOL_SETTINGS")

    def draw(self, context):
        from .ydr.rdr_weapon_bones import shown, target_armature
        layout = self.layout

        row = layout.row(align=True)
        row.operator("sollumz.rdr_transfer_weights", icon="MOD_VERTEX_WEIGHT").source_lod = "ACTIVE"
        row.operator_menu_enum("sollumz.rdr_transfer_weights", "source_lod", text="From LOD", icon="MESH_DATA")

        arm = target_armature(context)
        on = arm is not None and shown(arm)
        layout.operator("sollumz.rdr_weapon_placements", icon="HIDE_ON" if on else "HIDE_OFF",
                        text="Hide Weapon Placements" if on else "Show Weapon Placements")
        layout.operator("sollumz.rdr_retarget", icon="ARMATURE_DATA")
        layout.operator("sollumz.rdr_fix_face_bones", icon="BONE_DATA")
        layout.operator("sollumz.rdr_refresh_textures", icon="FILE_REFRESH")
        layout.operator("sollumz.rdr_pack_textures", icon="PACKAGE")
        layout.prop(get_import_settings(), "rdr_use_mod_textures")
        layout.operator("sollumz.rdr_clear_texture_cache", icon="TRASH")


class SOLLUMZ_PT_rdr_fork_settings(_Sidebar, Panel):
    """The same settings as in the preferences and the import/export dialogs."""
    bl_idname = "SOLLUMZ_PT_rdr_fork_settings"
    bl_label = "Settings"
    bl_parent_id = FORK_PANEL_ID
    bl_order = 9

    def draw_header(self, context):
        self.layout.label(text="", icon="PREFERENCES")

    def draw(self, context):
        pass


class SOLLUMZ_PT_rdr_fork_folders(_Sidebar, Panel):
    bl_idname = "SOLLUMZ_PT_rdr_fork_folders"
    bl_label = "Game Folders"
    bl_parent_id = "SOLLUMZ_PT_rdr_fork_settings"
    bl_order = 0

    def draw(self, context):
        settings = get_import_settings()
        col = self.layout.column()
        for name in ("rdr_game_files_tool", "rdr_codex_folder", "rdr_openrdr2_folder", "rdr_game_folder",
                     "rdr_texture_cache"):
            col.label(text=settings.bl_rna.properties[name].name)
            col.prop(settings, name, text="")


class SOLLUMZ_PT_rdr_fork_import(_Sidebar, Panel):
    bl_idname = "SOLLUMZ_PT_rdr_fork_import"
    bl_label = "Import"
    bl_parent_id = "SOLLUMZ_PT_rdr_fork_settings"
    bl_order = 1

    def draw(self, context):
        settings = get_import_settings()
        col = self.layout.column()
        col.prop(settings, "rdr_show_weapon_placements")
        row = col.row()
        row.enabled = settings.import_ext_skeleton
        row.prop(settings, "rdr_builtin_skeletons")
        col.prop(settings, "rdr_game_cloth")
        col.prop(settings, "rdr_cutout_as_opaque")
        col.prop(settings, "rdr_auto_textures")
        sub = col.column()
        sub.enabled = settings.rdr_auto_textures
        sub.prop(settings, "rdr_tint_preview")
        sub.prop(settings, "rdr_micro_detail")
        col.prop(settings, "rdr_use_mod_textures")


class SOLLUMZ_PT_rdr_fork_export(_Sidebar, Panel):
    bl_idname = "SOLLUMZ_PT_rdr_fork_export"
    bl_label = "Export"
    bl_parent_id = "SOLLUMZ_PT_rdr_fork_settings"
    bl_order = 2

    def draw(self, context):
        settings = get_export_settings()
        col = self.layout.column()
        col.prop(settings, "limit_to_selected", text="Only Selected Items")
        if not settings.limit_to_selected:
            col.label(text="Export writes every item in the scene.", icon="INFO")
        col.prop(settings, "rdr_build_files")
        col.prop(settings, "rdr_preserve_imported_tangents")
        for name in ("rdr_cloth_rebind", "rdr_cloth_sim_mode"):
            col.label(text=settings.bl_rna.properties[name].name)
            col.prop(settings, name, text="")
        col.prop(settings, "rdr_build_ycd")
        sub = col.column()
        sub.enabled = settings.rdr_build_ycd
        sub.prop(settings, "rdr_ycd_compress")
        col.prop(settings, "rdr_build_ynv")

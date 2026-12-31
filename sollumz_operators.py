import traceback
import os
from typing import Optional
import bpy
import time
from collections import defaultdict
import re
from bpy_extras.io_utils import ImportHelper
from mathutils import Matrix, Quaternion
from .sollumz_helper import SOLLUMZ_OT_base, SollumzExportError, find_sollumz_parent
from .sollumz_properties import SollumType, SOLLUMZ_UI_NAMES, BOUND_TYPES, TimeFlagsMixin, ArchetypeType, LODLevel, SollumzGame
from .sollumz_preferences import get_export_settings, get_import_settings
from .cwxml.drawable import YDR, YDD
from .cwxml.fragment import YFT
from .cwxml.bound import YBN
from .cwxml.navmesh import YNV
from .cwxml.clipdictionary import YCD
from .cwxml.ytyp import YTYP
from .cwxml.ymap import YMAP
from .ydr.ydrimport import import_ydr
from .ydr.ydrexport import export_ydr
from .ydr.rdr_hat_hair_ui import without_stand_ins
from .ydr import rdr_build_files, rdr_open_files
from .ydd.yddimport import import_ydd
from .ydd.yddexport import export_ydd
from .yft.yftimport import import_yft
from .yft.yftexport import export_yft
from .ybn.ybnimport import import_ybn
from .ybn.ybnexport import export_ybn
from .ynv.ynvimport import import_ynv
from .ynv.ynvexport_rdr import export_ynv_rdr
from .ycd.ycdimport import import_ycd, import_ycd_binary
from .ycd.ycdexport import export_ycd
from .ymap.ymapimport import import_ymap
from .ymap.ymapexport import export_ymap
from .ytyp.ytypimport import import_ytyp
from .tools.blenderhelper import add_child_of_bone_constraint, get_child_of_pose_bone, remove_number_suffix, create_blender_object, join_objects
from .tools.ytyphelper import ytyp_from_objects
from .ybn.properties import BoundFlags

from . import logger


class TimedOperator:
    @property
    def time_elapsed(self) -> float:
        """Get time elapsed since execution"""
        return round(time.time() - self._start, 3)

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._start: float = 0.0

    def execute(self, context: bpy.types.Context):
        self._start = time.time()
        return self.execute_timed(context)

    def execute_timed(self, context: bpy.types.Context):
        ...


class SOLLUMZ_OT_import_assets(bpy.types.Operator, ImportHelper, TimedOperator):
    """Import XML files exported by CodeWalker"""
    bl_idname = "sollumz.import_assets"
    bl_label = "Import CodeWalker XML"
    bl_options = {"UNDO"}

    directory: bpy.props.StringProperty(subtype="FILE_PATH", options={"HIDDEN", "SKIP_SAVE"})
    files: bpy.props.CollectionProperty(
        name="File Path",
        type=bpy.types.OperatorFileListElement,
        options={"HIDDEN", "SKIP_SAVE"}
    )

    filter_glob: bpy.props.StringProperty(
        default="".join(f"*{filetype.file_extension};" for filetype in (YDR, YDD, YFT, YBN, YNV, YCD, YMAP, YTYP))
        + "*.ycd;*.ydr;*.ydd;*.yft;*.ybn;*.ymap;*.ynv;",
        options={"HIDDEN", "SKIP_SAVE"},
        maxlen=255,
    )

    def draw(self, context):
        pass

    def execute_timed(self, context):
        with logger.use_operator_logger(self):
            if not self.directory or len(self.files) == 0 or self.files[0].name == "":
                logger.info("No file selected for import!")
                return {"CANCELLED"}

            self.directory = bpy.path.abspath(self.directory)

            filenames = [f.name for f in self.files]
            filenames, ytyp_filenames = self._separate_ytyp_filenames(filenames)
            filenames = self._dedupe_hi_yft_filenames(filenames)
            armatures_before = {o.name for o in bpy.data.objects if o.type == "ARMATURE"}

            # RDR2's own files are converted to XML first (ydr/rdr_open_files.py)
            binary = [os.path.join(self.directory, f) for f in filenames if rdr_open_files.is_game_file(f)]
            converted = rdr_open_files.convert(binary) if binary else {}
            if binary and not converted and len(binary) == len(filenames) and not ytyp_filenames:
                return {"CANCELLED"}

            for filename in filenames:
                filepath = os.path.join(self.directory, filename)
                if rdr_open_files.is_game_file(filename):
                    filepath = converted.get(filepath)
                    if filepath is None:
                        continue

                try:

                    if YDR.file_extension in filepath:
                        import_ydr(filepath)
                    elif YDD.file_extension in filepath:
                        import_ydd(filepath)
                    elif YFT.file_extension in filepath:
                        import_yft(filepath)
                    elif YBN.file_extension in filepath:
                        import_ybn(filepath)
                    elif YNV.file_extension in filepath:
                        import_ynv(filepath)
                    elif YCD.file_extension in filepath:
                        import_ycd(filepath)
                    elif filepath.lower().endswith(".ycd"):
                        # RDR2 game file, read straight from the game's format
                        import_ycd_binary(filepath)
                    elif YMAP.file_extension in filepath:
                        import_ymap(filepath)
                    else:
                        continue

                    logger.info(f"Successfully imported '{filepath}'")
                except:
                    logger.error(f"Error importing: {filepath} \n {traceback.format_exc()}")
                    return {"CANCELLED"}

            if getattr(get_import_settings(context), "rdr_show_weapon_placements", False):
                from .ydr.rdr_weapon_bones import show_on_new_armatures
                show_on_new_armatures(armatures_before)

            # Import the .ytyps after all the assets to ensure that the archetypes get linked to their object in case
            # they are imported together
            for filename in ytyp_filenames:
                filepath = os.path.join(self.directory, filename)
                game = SollumzGame.GTA
                if ".rsc" in filepath:
                    game = SollumzGame.RDR
                try:
                    import_ytyp(filepath, game)
                    logger.info(f"Successfully imported '{filepath}'")
                except:
                    logger.error(f"Error importing: {filepath} \n {traceback.format_exc()}")
                    return {"CANCELLED"}

            logger.info(f"Imported in {self.time_elapsed} seconds")
            return {"FINISHED"}

    def invoke(self, context, event):
        if self.directory and len(self.files) > 0 and self.files[0].name != "":
            # Already have a list of files, don't open the import window and do the import directly.
            # Invoked by the FileHandler below (or a manual operator call, but we don't currently do that).
            return self.execute(context)

        return super().invoke(context, event)

    def _dedupe_hi_yft_filenames(self, filenames: list[str]) -> list[str]:
        """If the user selected both a non-hi .yft.xml and its _hi.yft.xml, remove the _hi.yft.xml one to prevent
        importing the same model twice.
        """
        return [f for f in filenames
                if not (f.endswith("_hi.yft.xml") and f"{f[:-11]}.yft.xml" in filenames)
                and not (f.lower().endswith("_hi.yft") and f"{f[:-7]}.yft".lower() in {n.lower() for n in filenames})]

    def _separate_ytyp_filenames(self, filenames: list[str]) -> tuple[list[str], list[str]]:
        """Separate the filenames list into two lists, one with all the assets and another one only with .ytyps."""
        asset_filenames, ytyp_filenames = [], []
        for f in filenames:
            dest = ytyp_filenames if f.endswith(YTYP.file_extension) or f.endswith(YTYP.rdr2_file_extension) else asset_filenames
            dest.append(f)
        return asset_filenames, ytyp_filenames


if bpy.app.version >= (4, 1, 0):
    class SOLLUMZ_FH_import(bpy.types.FileHandler):
        # TODO: needs a new operator if we want to support .ytyp import as well (or also allow the normal import to
        # import .ytyps)
        bl_idname = "SOLLUMZ_FH_import"
        bl_label = "File handler for CodeWalker XML import"
        bl_import_operator = SOLLUMZ_OT_import_assets.bl_idname
        # Supports handling multiple extensions, but doesn't support multi-dot extensions like .yft.xml. Should be fine
        # because the operator checks the extension, but it is a bit broad.
        bl_file_extensions = ".xml;.ydr;.ydd;.yft;.ybn;.ymap;.ynv;.ycd"

        @classmethod
        def poll_drop(cls, context):
            a = context.area
            return a is not None and (a.type == "VIEW_3D" or a.type == "OUTLINER")


class SOLLUMZ_OT_export_assets(bpy.types.Operator, TimedOperator):
    """Export CodeWalker XML files"""
    bl_idname = "sollumz.export_assets"
    bl_label = "Export CodeWalker XML"

    filter_glob: bpy.props.StringProperty(
        default=f"*{YDR.file_extension};*{YDD.file_extension};*{YFT.file_extension};*{YBN.file_extension};*{YCD.file_extension};*{YMAP.file_extension};*{YNV.file_extension};",
        options={"HIDDEN", "SKIP_SAVE"},
        maxlen=255,
    )

    directory: bpy.props.StringProperty(
        name="Output directory",
        description="Select export output directory",
        subtype="DIR_PATH",
        options={"HIDDEN"}
    )

    direct_export: bpy.props.BoolProperty(
        name="Direct Export",
        description="Export directly to the output directory without opening the directory selection dialog",
        options={"HIDDEN", "SKIP_SAVE"}
    )

    def draw(self, context):
        pass

    def invoke(self, context, event):
        if self.direct_export:
            return self.execute(context)
        else:
            context.window_manager.fileselect_add(self)
            return {"RUNNING_MODAL"}

    def execute_timed(self, context: bpy.types.Context):
        from .ydr import rdr_cloth_preview

        rdr_cloth_preview.stop(context)      # export the item itself, not the copies standing in for it
        # edits are only in the mesh data once Edit Mode is left
        edited = context.view_layer.objects.active
        if edited is not None and edited.mode == "EDIT":
            bpy.ops.object.mode_set(mode="OBJECT")
        else:
            edited = None
        try:
            # the hat preview's stand-in bones are not part of any skeleton
            with without_stand_ins(context.scene):
                return self._export(context)
        finally:
            if edited is not None and context.view_layer.objects.active == edited:
                bpy.ops.object.mode_set(mode="EDIT")

    def _export(self, context: bpy.types.Context):
        with logger.use_operator_logger(self) as op_log:
            logger.info("Starting export...")
            objs = self.collect_objects(context)
            export_settings = get_export_settings()

            self.directory = bpy.path.abspath(self.directory)

            if not objs:
                if export_settings.limit_to_selected:
                    logger.info("No Sollumz objects selected for export!")
                else:
                    logger.info("No Sollumz objects in the scene to export!")
                return {"CANCELLED"}

            # "coat" and "coat.001" are both written as coat: one would silently replace the other
            written = {}
            for obj in objs:
                written.setdefault((obj.sollum_type, remove_number_suffix(obj.name.lower())), []).append(obj.name)
            clashes = [names for names in written.values() if len(names) > 1]
            if clashes:
                for names in clashes:
                    logger.error(f"Nothing was exported: {' and '.join(sorted(names))} would be written to the same "
                                 "file. Rename one of them, or export them one at a time.")
                return {"CANCELLED"}

            any_warnings_or_errors = False
            build_files = export_settings.rdr_build_files
            exported_xml = []
            for obj in objs:
                before = rdr_build_files.snapshot(self.directory) if build_files else None
                op_log.clear_log_counts()
                filepath = None
                try:
                    success = False
                    if obj.sollum_type == SollumType.DRAWABLE:
                        filepath = self.get_filepath(obj, YDR.file_extension)
                        success = export_ydr(obj, filepath)
                    elif obj.sollum_type == SollumType.DRAWABLE_DICTIONARY:
                        filepath = self.get_filepath(obj, YDD.file_extension)
                        success = export_ydd(obj, filepath)
                    elif obj.sollum_type == SollumType.FRAGMENT:
                        filepath = self.get_filepath(obj, YFT.file_extension)
                        success = export_yft(obj, filepath)
                    elif obj.sollum_type == SollumType.CLIP_DICTIONARY:
                        filepath = self.get_filepath(obj, YCD.file_extension)
                        success = export_ycd(obj, filepath)
                    elif obj.sollum_type == SollumType.BOUND_COMPOSITE:
                        filepath = self.get_filepath(obj, YBN.file_extension)
                        success = export_ybn(obj, filepath)
                    elif obj.sollum_type == SollumType.YMAP:
                        filepath = self.get_filepath(obj, YMAP.file_extension)
                        success = export_ymap(obj, filepath)
                    elif obj.sollum_type == SollumType.NAVMESH:
                        filepath = self.get_filepath(obj, YNV.file_extension)
                        success = export_ynv_rdr(obj, filepath)
                    else:
                        continue

                    if success and build_files:
                        exported_xml += rdr_build_files.written_since(self.directory, before)

                    if success:
                        if op_log.has_warnings_or_errors:
                            logger.info(f"Exported '{filepath}' with WARNINGS or ERRORS! Please check the Info Log for details.")
                            any_warnings_or_errors = True
                        else:
                            logger.info(f"Successfully exported '{filepath}'")
                    else:
                        if op_log.has_warnings_or_errors:
                            logger.info(f"Failed to export '{obj.name}', ERRORS found! Please check the Info Log for details.")
                            any_warnings_or_errors = True
                except SollumzExportError as ex:
                    logger.error(f"Error exporting: {filepath or obj.name}\n{ex}")
                    any_warnings_or_errors = True
                    return {"CANCELLED"}
                except:
                    logger.error(f"Error exporting: {filepath or obj.name} \n {traceback.format_exc()}")
                    any_warnings_or_errors = True
                    return {"CANCELLED"}

            if export_settings.export_with_ytyp:
                ytyp = ytyp_from_objects(objs)
                filepath = os.path.join(
                    self.directory, f"{ytyp.name}.ytyp.xml")
                ytyp.write_xml(filepath)
                logger.info(f"Successfully exported '{filepath}' (auto-generated)")

            if exported_xml:
                op_log.clear_log_counts()
                rdr_build_files.build(exported_xml)
                any_warnings_or_errors = any_warnings_or_errors or op_log.has_warnings_or_errors

            logger.info(f"Exported in {self.time_elapsed} seconds")
            if any_warnings_or_errors and not bpy.app.background:
                # Bringing up the info log needs a screen, so it cannot run in a headless
                # or batch export -- attempting it there raises and aborts the export.
                bpy.ops.screen.info_log_show()
            return {"FINISHED"}

    def collect_objects(self, context: bpy.types.Context) -> list[bpy.types.Object]:
        export_settings = get_export_settings()

        objs = context.scene.objects

        if export_settings.limit_to_selected:
            objs = context.selected_objects

        return self.get_only_parent_objs(objs)

    def get_only_parent_objs(self, objs: list[bpy.types.Object]):
        parent_objs = set()
        objs = set(objs)

        for obj in objs:
            parent_obj = find_sollumz_parent(obj)

            if parent_obj is None or parent_obj in parent_objs:
                continue

            parent_objs.add(parent_obj)

        return list(parent_objs)

    def get_filepath(self, obj: bpy.types.Object, extension: str):
        name = remove_number_suffix(obj.name.lower())

        return os.path.join(self.directory, name + extension)


class SOLLUMZ_OT_paint_vertices(SOLLUMZ_OT_base, bpy.types.Operator):
    """Paint All Vertices Of Selected Object"""
    bl_idname = "sollumz.paint_vertices"
    bl_label = "Paint"
    bl_action = "Paint Vertices"

    color: bpy.props.FloatVectorProperty(
        subtype="COLOR_GAMMA",
        default=(1.0, 1.0, 1.0, 1.0),
        min=0,
        max=1,
        size=4
    )

    def paint_map(self, color_attr, color):
        for datum in color_attr.data:
            # Uses color_srgb to match the behavior of the old
            # vertex_colors code. Requires 3.4+.
            datum.color_srgb = color

    def paint_mesh(self, mesh, color):
        if not mesh.color_attributes:
            mesh.color_attributes.new("Color", 'BYTE_COLOR', 'CORNER')
        self.paint_map(mesh.attributes.active_color, color)

    def run(self, context):
        objs = context.selected_objects

        if len(objs) > 0:
            for obj in objs:
                if obj.sollum_type == SollumType.DRAWABLE_MODEL:
                    self.paint_mesh(obj.data, self.color)
                    self.messages.append(
                        f"{obj.name} was successfully painted.")
                else:
                    self.messages.append(
                        f"{obj.name} will be skipped because it is not a {SOLLUMZ_UI_NAMES[SollumType.DRAWABLE_MODEL]} type.")
        else:
            self.message("No objects selected to paint.")
            return False

        return True


class SelectTimeFlagsRange(SOLLUMZ_OT_base):
    """Select range of time flags"""
    bl_label = "Select"

    def get_flags(self, context):
        return None

    def run(self, context):
        flags = self.get_flags(context)
        return SelectTimeFlagsRange._process_one(flags, context)

    @staticmethod
    def _process_one(flags, context) -> bool:
        if not flags:
            return False
        start = int(flags.time_flags_start)
        end = int(flags.time_flags_end)
        index = 0
        for prop in TimeFlagsMixin.flag_names:
            if index < 24:
                if start < end:
                    if index >= start and index < end:
                        flags[prop] = True
                elif start > end:
                    if index < end or index >= start:
                        flags[prop] = True
                elif start == 0 and end == 0:
                    flags[prop] = True
            index += 1
        flags.update_flag(context)
        return True


class SelectTimeFlagsRangeMultiSelect(SOLLUMZ_OT_base):
    """Select range of time flags"""
    bl_label = "Select"

    def iter_selection_flags(self, context):
        if False: # empty generator
            yield

    def run(self, context):
        for flags in self.iter_selection_flags(context):
            if not SelectTimeFlagsRange._process_one(flags, context):
                return False
        return True


class ClearTimeFlags(SOLLUMZ_OT_base):
    """Clear all time flags"""
    bl_label = "Clear Selection"

    def get_flags(self, context):
        return None

    def run(self, context):
        flags = self.get_flags(context)
        return ClearTimeFlags._process_one(flags, context)

    @staticmethod
    def _process_one(flags, context) -> bool:
        if not flags:
            return False
        for prop in TimeFlagsMixin.flag_names:
            flags[prop] = False
        flags.update_flag(context)
        return True


class ClearTimeFlagsMultiSelect(SOLLUMZ_OT_base):
    """Clear all time flags"""
    bl_label = "Clear Selection"

    def iter_selection_flags(self, context):
        if False: # empty generator
            yield

    def run(self, context):
        for flags in self.iter_selection_flags(context):
            if not ClearTimeFlags._process_one(flags, context):
                return False
        return True


def sollumz_menu_func_import(self, context):
    self.layout.operator(SOLLUMZ_OT_import_assets.bl_idname,
                         text=f"CodeWalker XML({YDR.file_extension}, {YDD.file_extension}, {YFT.file_extension}, {YBN.file_extension}, {YCD.file_extension})")


def sollumz_menu_func_export(self, context):
    self.layout.operator(SOLLUMZ_OT_export_assets.bl_idname,
                         text=f"CodeWalker XML({YDR.file_extension}, {YDD.file_extension}, {YFT.file_extension}, {YBN.file_extension}, {YCD.file_extension})")


class SOLLUMZ_OT_copy_location(bpy.types.Operator):
    """Copy the location of an object to the clipboard"""
    bl_idname = "wm.sollumz_copy_location"
    bl_label = ""
    location: bpy.props.StringProperty()

    def execute(self, context):
        bpy.context.window_manager.clipboard = self.location
        self.report(
            {'INFO'}, "Location copied to clipboard: {}".format(self.location))
        return {'FINISHED'}


class SOLLUMZ_OT_copy_rotation(bpy.types.Operator):
    """Copy the quaternion rotation of an object to the clipboard"""
    bl_idname = "wm.sollumz_copy_rotation"
    bl_label = ""
    rotation: bpy.props.StringProperty()

    def execute(self, context):
        rotation = self.rotation.strip('[]')
        bpy.context.window_manager.clipboard = rotation
        self.report(
            {'INFO'}, "Rotation copied to clipboard: {}".format(rotation))
        return {'FINISHED'}


class SOLLUMZ_OT_paste_location(bpy.types.Operator):
    """Paste the location of an object from the clipboard"""
    bl_idname = "wm.sollumz_paste_location"
    bl_label = ""

    def execute(self, context):
        def parse_location_string(location_string):
            pattern = r"(-?\d+\.\d+)"
            matches = re.findall(pattern, location_string)
            if len(matches) == 3:
                return float(matches[0]), float(matches[1]), float(matches[2])
            else:
                return None

        location_string = bpy.context.window_manager.clipboard

        location = parse_location_string(location_string)
        if location is not None:
            selected_object = bpy.context.object

            selected_object.location = location
            self.report({'INFO'}, "Location set successfully.")
        else:
            self.report({'ERROR'}, "Invalid location string.")

        return {'FINISHED'}
    
class SOLLUMZ_OT_paste_rotation(bpy.types.Operator):
    """Paste the rotation (as quaternion) of an object from the clipboard and apply it"""
    bl_idname = "wm.sollumz_paste_rotation"
    bl_label = "Paste Rotation"

    def execute(self, context):

        rotation_string = bpy.context.window_manager.clipboard

        rotation_quaternion = parse_rotation_string(rotation_string)
        if rotation_quaternion is not None:
            selected_object = bpy.context.object

            prev_rotation_mode = selected_object.rotation_mode
            selected_object.rotation_mode = "QUATERNION"
            selected_object.rotation_quaternion = rotation_quaternion
            selected_object.rotation_mode = prev_rotation_mode

            self.report({"INFO"}, "Rotation set successfully.")
        else:
            self.report({"ERROR"}, "Invalid rotation quaternion string.")
        return {"FINISHED"}

def parse_rotation_string(rotation_string):
    values = rotation_string.split(",")
    if len(values) == 4:
        try:
            x = float(values[0].strip())
            y = float(values[1].strip())
            z = float(values[2].strip())
            w = float(values[3].strip())
            return Quaternion((w, x, y, z))
        except ValueError:
            pass
    return None


class SOLLUMZ_OT_set_sollum_type(bpy.types.Operator):
    """Set the sollum type of all selected objects"""
    bl_idname = "sollumz.setsollumtype"
    bl_label = "Set Sollum Type"

    def execute(self, context):
        sollum_type = context.scene.all_sollum_type

        for obj in context.selected_objects:
            obj.sollum_type = sollum_type

        self.report(
            {"INFO"}, f"Sollum Type successfuly set to {SOLLUMZ_UI_NAMES[sollum_type]}.")

        return {"FINISHED"}


class SearchEnumHelper:
    """Helper class for searching and setting enums"""
    bl_label = "Search"

    def get_data_block(self, context):
        """Get the data-block containing the enum property"""
        ...

    def execute(self, context):
        data_block = self.get_data_block(context)
        prop_name = getattr(self, "bl_property")
        enum_value = getattr(self, prop_name)

        setattr(data_block, prop_name, enum_value)

        return {'FINISHED'}

    def invoke(self, context, event):
        wm = context.window_manager
        wm.invoke_search_popup(self)

        return {'FINISHED'}


def register():
    bpy.types.TOPBAR_MT_file_import.append(sollumz_menu_func_import)
    bpy.types.TOPBAR_MT_file_export.append(sollumz_menu_func_export)


def unregister():
    bpy.types.TOPBAR_MT_file_import.remove(sollumz_menu_func_import)
    bpy.types.TOPBAR_MT_file_export.remove(sollumz_menu_func_export)


class SOLLUMZ_OT_relink_cloth_yld(bpy.types.Operator, ImportHelper):
    """Point a cloth sim mesh at its .yld.xml and store a copy inside the .blend.

    Imports now embed the source yld automatically, so this is only needed for scenes
    saved before that existed and whose source file has since been moved or renamed --
    without it the exporter has nothing to patch and writes no yld at all.
    """
    bl_idname = "sollumz.relink_cloth_yld"
    bl_label = "Relink Cloth YLD..."
    bl_description = (
        "Choose the .yld.xml this cloth sim mesh came from. The file is copied into the "
        ".blend, so it will keep exporting even if the original moves again"
    )
    bl_options = {"REGISTER", "UNDO"}

    filename_ext = ".xml"
    filter_glob: bpy.props.StringProperty(default="*.xml", options={"HIDDEN"}, maxlen=255)

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        return obj is not None and bool(obj.get("sz_rdr_cloth_sim"))

    def execute(self, context):
        from xml.etree import ElementTree as ET

        obj = context.active_object
        cloth_name = obj.get("sz_rdr_cloth_name", "")

        try:
            with open(self.filepath, "r", encoding="utf-8") as yld_file:
                source = yld_file.read()
            root = ET.fromstring(source)
        except Exception as e:
            self.report({"ERROR"}, f"Could not read '{os.path.basename(self.filepath)}': {e}")
            return {"CANCELLED"}

        if root.tag != "RDR2ClothDictionary":
            self.report({"ERROR"},
                        f"'{os.path.basename(self.filepath)}' is a <{root.tag}>, not an "
                        f"RDR2ClothDictionary. Pick the RDR2 .yld.xml this cloth came from.")
            return {"CANCELLED"}

        # Refuse a file that does not actually contain this cloth item -- relinking to the
        # wrong yld would export a file whose cloth data belongs to a different garment.
        item = None
        for candidate in root.iter("Item"):
            name = candidate.findtext("Name")
            if name is not None and name.strip() == cloth_name:
                item = candidate
                break

        if item is None:
            names = [n.strip() for n in
                     (c.findtext("Name") or "" for c in root.iter("Item")) if n.strip()]
            self.report({"ERROR"},
                        f"No cloth item named '{cloth_name}' in that file. It contains: "
                        f"{', '.join(names[:6]) or 'nothing'}")
            return {"CANCELLED"}

        obj["sz_cloth_yld_path"] = self.filepath
        obj["sz_cloth_yld_source"] = source

        # A vertex count mismatch still links, but is worth flagging: it usually means the
        # right cloth name in the wrong version of the file.
        controller = item.find("Controller")
        verlet = controller.find("VerletCloth1") if controller is not None else None
        vertices = verlet.find("Vertices") if verlet is not None else None
        file_verts = len(list(vertices)) if vertices is not None else 0
        if file_verts and file_verts != len(obj.data.vertices):
            self.report({"WARNING"},
                        f"Relinked '{cloth_name}', but that file has {file_verts} cloth "
                        f"vertices and this mesh has {len(obj.data.vertices)}. Check it is "
                        f"the right version of the yld.")
            return {"FINISHED"}

        self.report({"INFO"},
                    f"Relinked '{cloth_name}' to {os.path.basename(self.filepath)} and "
                    f"embedded it in this .blend")
        return {"FINISHED"}

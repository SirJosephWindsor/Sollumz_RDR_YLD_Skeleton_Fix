"""The RDR2 Clothing Wizard panel: six steps from your mesh to exported files (rdr_wizard.py does
the work; the other steps are the add-on's own tools, run on the right objects)."""

import os

import bpy
from bpy.props import BoolProperty, PointerProperty, StringProperty
from bpy.types import Operator, Panel, PropertyGroup

from .. import logger
from ..sollumz_properties import SollumType
from ..ydd import rdr_import_game
from . import rdr_wizard as wiz
from .rdr_cloth_binding import find_cloth_sim_for_drawable

# What the last run of each step said: {drawable name: {step: [(icon, text)]}}
_NOTES: dict = {}


def _note(item, step: str, lines: list):
    _NOTES.setdefault(item.name, {})[step] = lines


def _search_items(self, context, edit_text: str):
    return [m.name for m in rdr_import_game.search(edit_text, "ydd", 60)]


def _is_drawable(self, obj) -> bool:
    return obj.sollum_type == SollumType.DRAWABLE


def _is_own_mesh(self, obj) -> bool:
    return obj.type == "MESH" and obj.sollum_type == SollumType.NONE and not obj.get(wiz.REFERENCE_PROP)


class RDRWizard(PropertyGroup):
    search: StringProperty(name="Game Item", search=_search_items, search_options={"SUGGESTION"},
                           description="A game clothing item most like yours, for example a coat for a coat")
    item: PointerProperty(name="Item", type=bpy.types.Object, poll=_is_drawable,
                          description="The drawable your mesh goes into. It keeps the item's name, so the export "
                                      "replaces that item")
    custom: PointerProperty(name="Your Mesh", type=bpy.types.Object, poll=_is_own_mesh,
                            description="Your own mesh, placed on the body where it should be worn")
    keep_names: BoolProperty(name="Keep The Game's Texture Names", default=True,
                             description="The drawable keeps naming the game item's textures, so your .ytd ships "
                                         "your images under those names and the game's outfits keep working")
    lower_lods: BoolProperty(name="Make The Far Detail Levels", default=True,
                             description="Lighter versions of your mesh, about as light as the game item's")


def _dictionary_of(item):
    return item.parent if item.parent is not None and \
        item.parent.sollum_type == SollumType.DRAWABLE_DICTIONARY else item


def _select_only(context, obj):
    for o in context.selected_objects:
        o.select_set(False)
    wiz.set_hidden(obj, False)
    obj.select_set(True)
    context.view_layer.objects.active = obj


class _Step:
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return context.scene.sz_rdr_wizard.item is not None

    def _fail(self, message):
        self.report({"ERROR"}, message)
        return {"CANCELLED"}


class SOLLUMZ_OT_rdr_wizard_import(Operator):
    bl_idname = "sollumz.rdr_wizard_import"
    bl_label = "Import This Item"
    bl_description = "Bring the game item into the scene with its textures and skeleton"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return bool(context.scene.sz_rdr_wizard.search.strip())

    def execute(self, context):
        s = context.scene.sz_rdr_wizard
        name = s.search.strip().lower()
        found = [m for m in rdr_import_game.search(name, "ydd") if m.name == name]
        if not found:
            self.report({"ERROR"}, f"No clothing item is called '{name}': pick one from the list")
            return {"CANCELLED"}
        try:
            new = rdr_import_game.import_model(context, found[0])
        except ValueError as e:
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}
        drawables = [o for o in new if o.sollum_type == SollumType.DRAWABLE]
        if not drawables:
            self.report({"ERROR"}, f"'{name}' came in without a drawable")
            return {"CANCELLED"}
        s.item = drawables[0]
        _NOTES.pop(s.item.name, None)
        self.report({"INFO"}, f"Imported '{name}'")
        return {"FINISHED"}


class SOLLUMZ_OT_rdr_wizard_put(_Step, Operator):
    bl_idname = "sollumz.rdr_wizard_put"
    bl_label = "Put My Mesh In"
    bl_description = ("Swap the game item's geometry for yours: weights from the game item, its shaders with your "
                      "textures, its vertex colours and detail levels. The game mesh is kept hidden. Ctrl+Z undoes it")

    @classmethod
    def poll(cls, context):
        s = context.scene.sz_rdr_wizard
        return s.item is not None and s.custom is not None

    def execute(self, context):
        s = context.scene.sz_rdr_wizard
        item = s.item
        try:
            result = wiz.put_mesh_in(context, item, s.custom, s.keep_names, s.lower_lods)
        except (ValueError, RuntimeError) as e:
            return self._fail(str(e))
        dictionary = _dictionary_of(item)
        if dictionary != item and dictionary.name.startswith(f"{wiz.drawable_name(item)}_outfit"):
            dictionary.name = wiz.drawable_name(item)      # the file is named after it
        lines = [("CHECKMARK", f"{result['vertices']} vertices (the game item: {result['game_vertices']})")]
        if result["lods"]:
            lines.append(("CHECKMARK", f"Far levels: {', '.join(str(n) for n in result['lods'])} vertices"))
        if result["unweighted"]:
            lines.append(("ERROR", f"{result['unweighted']} vertices got no weights: step 5 fills them"))
        if result["ship"]:
            lines.append(("TEXTURE", "Put these in your mod's .ytd:"))
            lines += [("BLANK1", line) for line in result["ship"]]
        else:
            lines.append(("INFO", "No textures of your own found: nothing to add to a .ytd"))
        _NOTES.pop(item.name, None)
        _note(item, "put", lines)
        self.report({"INFO"}, f"Your mesh is in '{wiz.drawable_name(item)}'")
        return {"FINISHED"}


class SOLLUMZ_OT_rdr_wizard_cloth(_Step, Operator):
    bl_idname = "sollumz.rdr_wizard_cloth"
    bl_label = "Add The Game Item's Cloth"
    bl_description = "Make your mesh move like the game item does, where the two are close (Transfer Cloth)"

    def execute(self, context):
        item = context.scene.sz_rdr_wizard.item
        try:
            result = wiz.add_cloth(context, item)
        except (ValueError, KeyError, OSError) as e:
            return self._fail(str(e))
        text = f"{result['driven']} vertices follow the cloth"
        _note(item, "cloth", [("CHECKMARK", text)])
        self.report({"INFO"}, text)
        return {"FINISHED"}


class SOLLUMZ_OT_rdr_wizard_seams(_Step, Operator):
    bl_idname = "sollumz.rdr_wizard_seams"
    bl_label = "Meet The Selected Part"
    bl_description = ("Select the part your mesh should join onto (hands, neck, trousers), then press: your "
                      "mesh's open edge snaps to it, with matching weights and normals (Seam Fixer)")

    def execute(self, context):
        item = context.scene.sz_rdr_wizard.item
        if not wiz.is_done(item):
            return self._fail("Put your mesh in first")
        own = wiz.models_of(item)
        others = [o for o in context.selected_objects if o.type == "MESH" and o not in own]
        if not others:
            return self._fail("Select the part your mesh should meet, in Object Mode")
        other = context.view_layer.objects.active if context.view_layer.objects.active in others else others[0]
        model = own[0]
        wiz.set_hidden(model, False)
        model.select_set(True)
        for o in context.selected_objects:
            if o not in (model, other):
                o.select_set(False)
        context.view_layer.objects.active = other
        try:
            if bpy.ops.sollumz.rdr_seam_fixer() != {"FINISHED"}:
                return {"CANCELLED"}
        except RuntimeError as e:
            return self._fail(str(e))
        _note(item, "seams", [("CHECKMARK", f"Joined to '{other.name}'")])
        return {"FINISHED"}


class SOLLUMZ_OT_rdr_wizard_check(_Step, Operator):
    bl_idname = "sollumz.rdr_wizard_check"
    bl_label = "Check And Fix"
    bl_description = "Run the Export Check on this item and repair what has one right answer"

    def execute(self, context):
        item = context.scene.sz_rdr_wizard.item
        if context.object is not None and context.object.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")
        _select_only(context, _dictionary_of(item))
        try:
            bpy.ops.sollumz.rdr_export_check()
            wm = context.window_manager
            if any(p.fix for p in wm.sz_rdr_check_problems):
                bpy.ops.sollumz.rdr_export_fix()
        except RuntimeError as e:
            return self._fail(str(e))
        wm = context.window_manager
        lines = [({"ERROR": "CANCEL", "INFO": "INFO"}.get(p.severity, "ERROR"), p.title) for p in wm.sz_rdr_check_problems]
        _note(item, "check", lines[:6] + [("INFO", "Details under RDR2 Export Check")] if lines
              else [("CHECKMARK", "No problems found")])
        return {"FINISHED"}


class SOLLUMZ_OT_rdr_wizard_clipping(_Step, Operator):
    bl_idname = "sollumz.rdr_wizard_clipping"
    bl_label = "Find Clipping"
    bl_description = ("Show in red where the skin, or the meshes you have selected, poke through your item "
                      "(Clipping Finder)")

    def execute(self, context):
        item = context.scene.sz_rdr_wizard.item
        models = wiz.models_of(item)
        if not models:
            return self._fail("The item has no model")
        if context.object is not None and context.object.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")
        wiz.set_hidden(models[0], False)
        models[0].select_set(True)
        context.view_layer.objects.active = models[0]
        try:
            bpy.ops.sollumz.rdr_find_clipping()
        except RuntimeError as e:
            return self._fail(str(e))
        total = sum(r.count for r in context.scene.sz_rdr_clipping.results)
        _note(item, "clipping", [("CHECKMARK", "Nothing pokes through") if not total else
                                 ("ERROR", f"{total} points poke through (see RDR2 Clipping Finder)")])
        return {"FINISHED"}


class SOLLUMZ_OT_rdr_wizard_export(_Step, Operator):
    bl_idname = "sollumz.rdr_wizard_export"
    bl_label = "Export This Item"
    bl_description = "Export only this item (its drawable dictionary and cloth) to a folder you pick"
    bl_options = {"REGISTER"}

    directory: StringProperty(subtype="DIR_PATH")

    def invoke(self, context, event):
        context.window_manager.fileselect_add(self)
        return {"RUNNING_MODAL"}

    def execute(self, context):
        from ..sollumz_preferences import get_export_settings

        item = context.scene.sz_rdr_wizard.item
        folder = bpy.path.abspath(self.directory)
        if not os.path.isdir(folder):
            return self._fail("Pick a folder to export to")
        if context.object is not None and context.object.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")
        dictionary = _dictionary_of(item)
        _select_only(context, dictionary)
        settings = get_export_settings()
        was = settings.limit_to_selected
        settings.limit_to_selected = True
        try:
            result = bpy.ops.sollumz.export_assets(directory=folder, direct_export=True)
        except RuntimeError as e:
            return self._fail(str(e))
        finally:
            settings.limit_to_selected = was
        if result != {"FINISHED"}:
            return self._fail("The export failed (see the Info log)")
        logger.info(f"Clothing wizard: exported '{dictionary.name}' to {folder}")
        _note(item, "export", [("CHECKMARK", f"Exported to {folder}")])
        self.report({"INFO"}, f"Exported to {folder}")
        return {"FINISHED"}


class SOLLUMZ_PT_rdr_wizard(Panel):
    bl_idname = "SOLLUMZ_PT_rdr_wizard"
    bl_label = "RDR2 Clothing Wizard"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_options = {"DEFAULT_CLOSED"}
    bl_parent_id = "SOLLUMZ_PT_rdr_fork"
    bl_order = 0

    def draw_header(self, context):
        self.layout.label(text="", icon="SHADERFX")

    def draw(self, context):
        layout = self.layout
        s = context.scene.sz_rdr_wizard
        item = s.item
        done = wiz.is_done(item)
        notes = _NOTES.get(item.name, {}) if item is not None else {}

        def step(number: int, title: str, finished: bool, key: str = ""):
            box = layout.box()
            box.label(text=f"{number}. {title}", icon="CHECKBOX_HLT" if finished else "CHECKBOX_DEHLT")
            column = box.column()
            for icon, text in notes.get(key, []):
                column.label(text=text, icon=icon)
            return column

        col = step(1, "A similar game item", item is not None)
        col.prop(s, "search", text="")
        col.operator(SOLLUMZ_OT_rdr_wizard_import.bl_idname, icon="IMPORT")
        col.prop(s, "item", text="Or in scene")

        col = step(2, "Your mesh", done, "put")
        if not done:
            col.prop(s, "custom", text="")
            col.prop(s, "keep_names")
            col.prop(s, "lower_lods")
            col.operator(SOLLUMZ_OT_rdr_wizard_put.bl_idname, icon="MOD_DATA_TRANSFER")

        had_cloth = done and item.get("sz_rdr_wizard_cloth") is not None
        cloth_on = done and find_cloth_sim_for_drawable(item) is not None
        col = step(3, "Cloth", cloth_on, "cloth")
        if had_cloth:
            col.operator(SOLLUMZ_OT_rdr_wizard_cloth.bl_idname, icon="MOD_CLOTH")
        elif done:
            col.label(text="The game item has no cloth: nothing to do")

        col = step(4, "Seams (if it joins a part)", "seams" in notes, "seams")
        col.operator(SOLLUMZ_OT_rdr_wizard_seams.bl_idname, icon="AUTOMERGE_ON")

        col = step(5, "Check", "check" in notes, "check")
        col.operator(SOLLUMZ_OT_rdr_wizard_check.bl_idname, icon="CHECKMARK")
        for icon, text in notes.get("clipping", []):
            col.label(text=text, icon=icon)
        col.operator(SOLLUMZ_OT_rdr_wizard_clipping.bl_idname, icon="MOD_PHYSICS")

        col = step(6, "Export", "export" in notes, "export")
        dictionary = _dictionary_of(item) if item is not None else None
        if dictionary is not None and dictionary != item:
            others = sum(c.sollum_type == SollumType.DRAWABLE for c in dictionary.children) - 1
            if others > 0:
                col.label(text=f"Its dictionary holds {others} other items too", icon="INFO")
        col.operator(SOLLUMZ_OT_rdr_wizard_export.bl_idname, icon="EXPORT")


def register():
    bpy.types.Scene.sz_rdr_wizard = PointerProperty(type=RDRWizard)


def unregister():
    del bpy.types.Scene.sz_rdr_wizard

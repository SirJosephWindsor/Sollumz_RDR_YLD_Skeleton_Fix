"""Sollumz Tools > Sir Joseph's Fork Options > RDR2 Import From Game: type a name, get the model.

Searches every drawable dictionary (.ydd), drawable (.ydr) and fragment (.yft) of the game, and
the models of the installed mods (<game>\\lml). A model is taken out of the game through CodeX
or OpenRDR2 and imported as usual. A clothing drawable is also given the textures the game's
outfits give it and a skeleton that fits, and one that only exists inside a merged dictionary
is picked out of it. With nothing typed the list shows what was imported last, or every model
of the mods.

rdr_data/rdr_models.json.xz (built by Sollumz Test Files/_harness/_build_model_index.py) says
where the .ydr and .yft files are; rdr_drawables.json.xz (the outfit loader's) the .ydd files.
"""

import json
import lzma
import os
import shutil
import tempfile
from dataclasses import asdict, dataclass
from functools import lru_cache

import bpy
from bpy.props import BoolProperty, CollectionProperty, EnumProperty, IntProperty, PointerProperty, StringProperty
from bpy.types import Operator, Panel, PropertyGroup, UIList

from .. import logger
from ..ydr import rdr_textures
from . import rdr_outfit, rdr_model_pictures, rdr_asset_library

INDEX_FILE = os.path.join(rdr_textures.DATA_DIR, "rdr_models.json.xz")
KINDS = ("ydd", "ydr", "yft")
KIND_ICONS = {"ydd": "MOD_CLOTH", "ydr": "MESH_CUBE", "yft": "OUTLINER_OB_ARMATURE"}
MOST_RESULTS = 200
MOST_RECENT = 12
MOST_BROWSED = 2000      # the mods' models, listed with nothing typed


@dataclass(frozen=True)
class Model:
    name: str
    kind: str                # "ydd", "ydr" or "yft"
    path: str                # archive path, or a file of a mod
    mod: str = ""            # the mod's folder name; "" for the game's own
    inside: str = ""         # the merged dictionary that holds it, when it has no file of its own


@lru_cache(maxsize=1)
def game_models() -> dict:
    """{kind: {name: archive path}}"""
    out = {kind: {} for kind in KINDS}
    try:
        for name, paths in rdr_outfit._index()["ydds"].items():
            out["ydd"][name] = paths[-1]
    except (OSError, KeyError, ValueError):
        logger.warning("Import From Game: the drawable index of the add-on could not be read")
    try:
        with lzma.open(INDEX_FILE, "rt", encoding="utf-8") as f:
            data = json.load(f)
        for kind in ("ydr", "yft"):
            out[kind] = {name: f"{data['folders'][i]}\\{name}.{kind}" for name, i in data[kind].items()}
    except (OSError, KeyError, ValueError):
        logger.warning("Import From Game: the model index of the add-on could not be read")
    return out


_MODS: dict = {}      # lml folder -> [Model]


def lml_folder() -> str:
    game = rdr_textures.game_folder()
    path = os.path.join(game, "lml") if game else ""
    return path if os.path.isdir(path) else ""


def mod_models(refresh: bool = False) -> list:
    """The models the installed mods ship (binary or XML)."""
    root = lml_folder()
    if not root:
        return []
    if refresh or root not in _MODS:
        found: dict = {}
        count = 0
        for folder, dirs, files in os.walk(root):
            dirs.sort()
            for file in sorted(files):
                count += 1
                lower = file.lower()
                plain = lower[:-4] if lower.endswith(".xml") else lower
                name, _, kind = plain.rpartition(".")
                if kind not in KINDS or not name:
                    continue
                mod = os.path.relpath(folder, root).split(os.sep)[0]
                key = (mod, name, kind)
                # XML next to the binary file is what is being worked on
                if key not in found or lower.endswith(".xml"):
                    found[key] = Model(name, kind, os.path.join(folder, file), mod=mod)
            if count > 100000:
                break
        _MODS[root] = list(found.values())
    return _MODS[root]


def search(text: str, kind: str = "ALL", limit: int = MOST_RESULTS) -> list:
    """Models whose name holds every word of the text: the mods' first, then the game's, names
    that start with the text before the others."""
    words = text.lower().split()
    if not words:
        return []
    wanted = KINDS if kind == "ALL" else (kind,)

    def fits(name):
        return all(w in name for w in words)

    def rank(model):
        return (model.name != words[0], not model.name.startswith(words[0]), KINDS.index(model.kind), model.name)

    mine = sorted((m for m in mod_models() if m.kind in wanted and fits(m.name)), key=rank)
    games = []
    for k in wanted:
        games += [Model(name, k, path) for name, path in game_models()[k].items() if fits(name)]
    # a drawable without a file of its own: found by its exact name
    if "ydd" in wanted and len(words) == 1 and words[0] not in game_models()["ydd"]:
        try:
            found = rdr_outfit.game_dictionary(words[0])
        except (OSError, KeyError, ValueError):
            found = None
        if found is not None:
            games.append(Model(words[0], "ydd", found[1], inside=found[0]))
    games.sort(key=rank)
    return (mine + games)[:limit]


def _recent_file() -> str:
    from ..sollumz_preferences import get_config_directory_path
    return os.path.join(get_config_directory_path(), "rdr_recent_imports.json")


def recent_models() -> list:
    """What was imported last, newest first; without the files of mods that are gone."""
    try:
        with open(_recent_file(), encoding="utf-8") as f:
            models = [Model(**item) for item in json.load(f)]
    except (OSError, TypeError, ValueError):
        return []
    return [m for m in models if not m.mod or os.path.isfile(m.path)]


def remember(model: Model):
    models = [model] + [m for m in recent_models() if m != model]
    try:
        with open(_recent_file(), "w", encoding="utf-8") as f:
            json.dump([asdict(m) for m in models[:MOST_RECENT]], f)
    except OSError as e:
        logger.warning(f"Import From Game: the list of recent imports was not saved: {e}")


def browsed_mods() -> list:
    """Every model of the mods, the mod that was changed last first: it is the one being worked on."""
    changed = {}
    for model in mod_models():
        try:
            changed[model.mod] = max(changed.get(model.mod, 0), os.path.getmtime(model.path))
        except OSError:
            pass
    return sorted(mod_models(), key=lambda m: (-changed.get(m.mod, 0), m.mod.lower(), m.name))


def most_listed(text: str, source: str) -> int:
    return MOST_BROWSED if source == "MODS" and not text.strip() else MOST_RESULTS


def listed(text: str, kind: str = "ALL", source: str = "ALL") -> list:
    """What the panel's list shows. source: "ALL", "GAME" or "MODS"."""
    def wanted(model):
        return (kind == "ALL" or model.kind == kind) and (source == "ALL" or bool(model.mod) == (source == "MODS"))

    if text.strip():
        # narrowed before the limit, so a long list of one source does not hide the other
        found = search(text, kind, limit=None)
    elif source == "MODS":
        found = browsed_mods()
    else:
        found = recent_models()
    return [m for m in found if wanted(m)][:most_listed(text, source)]


def _is_clothing(name: str) -> bool:
    """A drawable a ped wears: it gets the outfit loader's textures and skeleton."""
    from . import rdr_skeleton_library as library
    try:
        if name in rdr_textures._index().get("outfit", {}):
            return True
        return name in library._index()["drawables"]
    except (OSError, KeyError, ValueError):
        return False


def _own_textures(model: Model, xml: str) -> None:
    """The textures of a prop or a vehicle that are not inside the model are in dictionaries of
    the same name beside it. Put them where the importer looks: the folder named like the model."""
    from ..ydr.rdr_game_files import run_fetch

    folder = os.path.join(os.path.dirname(xml), os.path.basename(xml).split(".")[0])
    done = folder + ".textures"
    if os.path.isfile(done) or not getattr(_settings(), "rdr_auto_textures", True):
        return
    beside = model.path.rsplit("\\", 1)[0]
    names = [model.name]
    if model.name.endswith("_hi"):
        names.append(model.name[:-3])
    # the standard dictionary first; the high resolution ones then replace what they have
    for endings in (("",), ("+hi", "+hidr", "+hifr")):
        wanted = [f"{beside}\\{name}{ending}.ytd" for name in names for ending in endings]
        with tempfile.TemporaryDirectory(prefix="sz_rdr_model_") as temp:
            try:
                run_fetch(temp, wanted)
            except Exception as e:
                logger.warning(f"Import From Game: textures of '{model.name}': {e}")
                return
            for file in os.listdir(temp):
                os.makedirs(folder, exist_ok=True)
                target = os.path.join(folder, file)
                # textures inside the model keep their place
                if endings != ("",) or not os.path.isfile(target):
                    shutil.copyfile(os.path.join(temp, file), target)
    with open(done, "w", encoding="utf-8"):
        pass


def _settings():
    from ..sollumz_preferences import get_import_settings
    return get_import_settings()


def import_model(context, model: Model) -> list:
    """Import the model. Returns the new objects. Raises ValueError with a message."""
    from ..sollumz_properties import SollumzGame, set_import_export_current_game

    before = set(bpy.data.objects)
    set_import_export_current_game(SollumzGame.RDR)
    if context.object is not None and context.object.mode != "OBJECT":
        bpy.ops.object.mode_set(mode="OBJECT")

    if model.kind == "ydd" and (model.inside or _is_clothing(model.name)):
        mod = rdr_outfit.ModFiles(os.path.dirname(model.path)) if model.mod else None
        outfit = rdr_outfit.Outfit(model.name, [rdr_outfit.default_part(model.name)])
        rdr_outfit.load_parts(context, model.name, outfit, mod)
    else:
        if model.mod:
            xml = rdr_outfit.convert_loose([model.path]).get(model.path)
        else:
            xml = rdr_outfit.fetch_game_files([model.path]).get(model.path)
        if xml is None and model.mod:
            raise ValueError(f"'{model.name}' of the mod '{model.mod}' could not be opened: the file is damaged "
                             f"or packed in a way CodeX and OpenRDR2 cannot read (see the console).")
        if xml is None:
            raise ValueError(f"'{model.name}' could not be read. Check that CodeX or OpenRDR2 and the game "
                             f"folder are set in the Sollumz import settings.")
        if not model.mod:
            _own_textures(model, xml)
        try:
            result = bpy.ops.sollumz.import_assets(directory=os.path.dirname(xml) + os.sep,
                                                   files=[{"name": os.path.basename(xml)}])
        except RuntimeError:     # the importer reported an error; it is in the console
            result = set()
        if "FINISHED" not in result:
            raise ValueError(f"the import of '{model.name}' failed (see the console)")

    new = [o for o in bpy.data.objects if o not in before]
    if not new:
        raise ValueError(f"nothing was imported from '{model.name}'")
    return new


# ---- UI --------------------------------------------------------------------------------

class RDRGameResult(PropertyGroup):
    name: StringProperty()
    kind: StringProperty()
    path: StringProperty()
    mod: StringProperty()
    inside: StringProperty()

    def model(self) -> Model:
        return Model(self.name, self.kind, self.path, self.mod, self.inside)


def page_models(settings) -> list:
    """The results whose pictures are on the page being looked at."""
    per_page = rdr_model_pictures.PER_PAGE
    start = (min(max(settings.page, 1), pages(settings)) - 1) * per_page
    return [r.model() for r in settings.results[start:start + per_page]]


def pages(settings) -> int:
    return max(1, -(-len(settings.results) // rdr_model_pictures.PER_PAGE))


def _make_pictures():
    for scene in bpy.data.scenes:
        settings = scene.sz_rdr_browser
        if settings.pictures and settings.results:
            rdr_model_pictures.make(page_models(settings))
            break
    return None


def _want_pictures(self, context):
    """A moment after the last change, so that typing does not start on every letter."""
    if bpy.app.timers.is_registered(_make_pictures):
        bpy.app.timers.unregister(_make_pictures)
    if self.pictures:
        bpy.app.timers.register(_make_pictures, first_interval=0.8)


def _category_changed(self, context):
    if self.category != "NONE":
        self["pictures"] = True
        self.text = self.category


def _search_changed(self, context):
    if self.text:
        from ..ydr.rdr_game_files import warm_up
        warm_up()       # the helper opens the game while the name is still being typed
    fill_results(self)
    self["page"] = 1
    _want_pictures(self, context)


def fill_results(settings):
    settings.results.clear()
    settings.index = 0
    for model in listed(settings.text, settings.kind, settings.source):
        item = settings.results.add()
        item.name, item.kind, item.path = model.name, model.kind, model.path
        item.mod, item.inside = model.mod, model.inside


class RDRGameBrowser(PropertyGroup):
    text: StringProperty(name="Name", description="Words of the model's name, in any order, such as: player_zero hat",
                         update=_search_changed, options={"TEXTEDIT_UPDATE"})
    kind: EnumProperty(name="Kind", update=_search_changed, default="ALL", items=[
        ("ALL", "All", "Every kind of model"),
        ("ydd", "Clothing", "Clothing and peds: drawable dictionaries (.ydd)"),
        ("ydr", "Props", "Drawables (.ydr)"),
        ("yft", "Vehicles", "Vehicles and animals: fragments (.yft)"),
    ])
    source: EnumProperty(name="From", update=_search_changed, default="ALL", items=[
        ("ALL", "Everything", "The game's models and your mods'"),
        ("GAME", "Game", "Only the game's own models"),
        ("MODS", "My Mods", "Only the models of the installed mods (<game>\\lml); lists them all when "
                            "nothing is typed"),
    ])
    results: CollectionProperty(type=RDRGameResult)
    index: IntProperty()
    pictures: BoolProperty(name="Pictures", default=False, update=_want_pictures,
                           description="Show the results as pictures. They are made by a second, hidden Blender "
                                       "and kept, so each model is slow only the first time")
    page: IntProperty(name="Page", default=1, min=1, update=_want_pictures)
    category: EnumProperty(name="Browse", default="NONE", update=_category_changed, items=[
        ("NONE", "Browse...", "Pick a kind of object to look through"),
        ("p_chair", "Chairs", ""), ("p_table", "Tables", ""), ("p_bed", "Beds", ""), ("barrel", "Barrels", ""),
        ("crate", "Crates", ""), ("lantern", "Lanterns", ""), ("bottle", "Bottles", ""), ("tent", "Tents", ""),
        ("fence", "Fences", ""), ("wagon", "Wagons", ""), ("rock", "Rocks", ""), ("tree", "Trees", ""),
        ("w_revolver", "Revolvers", ""), ("w_rifle", "Rifles", ""), ("hat", "Hats", ""), ("coat", "Coats", ""),
    ])


class SOLLUMZ_UL_rdr_game_results(UIList):
    def draw_item(self, context, layout, data, item, icon, active_data, active_propname, index):
        row = layout.row(align=True)
        row.label(text=item.name, icon=KIND_ICONS.get(item.kind, "OBJECT_DATA"), translate=False)
        # an icon alone keeps its width, so the name gets the rest of the row; under "My Mods" all are
        if item.mod and data.source == "ALL":
            row.label(text="", icon="PACKAGE")
        row.operator(SOLLUMZ_OT_rdr_import_game.bl_idname, text="", icon="IMPORT", emboss=False).row = index


class SOLLUMZ_OT_rdr_import_game(Operator):
    bl_idname = "sollumz.rdr_import_game"
    bl_label = "Import"
    bl_description = "Take the chosen model out of the game (or the mod) and import it"
    bl_options = {"REGISTER", "UNDO"}

    name: StringProperty(options={"HIDDEN", "SKIP_SAVE"})
    row: IntProperty(default=-1, options={"HIDDEN", "SKIP_SAVE"})     # the list's own import buttons

    @classmethod
    def poll(cls, context):
        return True

    def execute(self, context):
        settings = context.scene.sz_rdr_browser
        if 0 <= self.row < len(settings.results):
            settings.index = self.row
        if self.name:
            found = [m for m in search(self.name) if m.name == self.name.lower()]
            model = found[0] if found else None
        elif 0 <= settings.index < len(settings.results):
            model = settings.results[settings.index].model()
        else:
            model = None
        if model is None:
            self.report({"ERROR"}, "Search for a model and pick one first")
            return {"CANCELLED"}
        if context.window:
            context.window.cursor_set("WAIT")
        try:
            with logger.use_operator_logger(self):
                new = import_model(context, model)
        except ValueError as e:
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}
        finally:
            if context.window:
                context.window.cursor_set("DEFAULT")
        remember(model)
        if not settings.text and settings.source != "MODS":
            fill_results(settings)      # the list is the recent imports: this one now leads it
        if getattr(_settings(), "rdr_auto_textures", True):
            self.report({"INFO"}, f"Imported '{model.name}' ({len(new)} objects)")
        else:
            self.report({"WARNING"}, f"Imported '{model.name}' without the game's textures: "
                                     f"Fetch Missing RDR Textures is off")
        return {"FINISHED"}


class SOLLUMZ_OT_rdr_import_game_rescan(Operator):
    bl_idname = "sollumz.rdr_import_game_rescan"
    bl_label = "Rescan Mods"
    bl_description = "Look again for the models of the installed mods"

    def execute(self, context):
        count = len(mod_models(refresh=True))
        fill_results(context.scene.sz_rdr_browser)
        self.report({"INFO"}, f"{count} models found in the lml folder")
        return {"FINISHED"}


class SOLLUMZ_PT_rdr_import_game(Panel):
    bl_idname = "SOLLUMZ_PT_rdr_import_game"
    bl_label = "RDR2 Import From Game"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_options = {"DEFAULT_CLOSED"}
    bl_parent_id = "SOLLUMZ_PT_rdr_fork"
    bl_order = 0

    def draw_header(self, context):
        self.layout.label(text="", icon="IMPORT")

    def draw(self, context):
        layout = self.layout
        settings = context.scene.sz_rdr_browser
        layout.prop(settings, "text", icon="VIEWZOOM", text="", placeholder="Name, such as: hat mr1")
        layout.row(align=True).prop(settings, "kind", expand=True)
        row = layout.row(align=True)
        row.prop(settings, "source", expand=True)
        row.operator(SOLLUMZ_OT_rdr_import_game_rescan.bl_idname, text="", icon="FILE_REFRESH")

        row = layout.row(align=True)
        row.prop(settings, "category", text="")
        row.prop(settings, "pictures", toggle=True, icon="IMAGE_DATA")

        import_settings = _settings()
        if not import_settings.rdr_auto_textures:
            box = layout.box()
            box.label(text="Models come in without the game's textures", icon="ERROR")
            box.prop(import_settings, "rdr_auto_textures")

        chosen = settings.results[settings.index] if 0 <= settings.index < len(settings.results) else None
        if settings.pictures:
            _draw_assets(layout, settings, chosen)      # above the pictures, or it is out of sight
        if settings.results:
            if not settings.text:
                layout.label(text="Your mods' models" if settings.source == "MODS" else "Imported recently")
            if settings.pictures:
                _draw_pictures(layout, context, settings)
            else:
                layout.template_list("SOLLUMZ_UL_rdr_game_results", "", settings, "results", settings, "index",
                                     rows=10)
            most = most_listed(settings.text, settings.source)
            if len(settings.results) >= most:
                layout.label(text=f"First {most} shown: type more of the name", icon="INFO")
        elif settings.text:
            layout.label(text="Nothing by that name", icon="INFO")
        else:
            layout.label(text="Type part of a name to search", icon="INFO")

        if chosen is not None:
            if chosen.mod:
                layout.label(text=f"From the mod: {chosen.mod}", icon="PACKAGE", translate=False)
            elif chosen.inside:
                layout.label(text=f"From the game, inside {chosen.inside}", icon="DISK_DRIVE", translate=False)
            else:
                layout.label(text="From the game", icon="DISK_DRIVE")
        row = layout.row()
        row.scale_y = 1.4
        row.enabled = chosen is not None
        row.operator(SOLLUMZ_OT_rdr_import_game.bl_idname, icon="IMPORT",
                     text=f"Import {chosen.name}" if chosen is not None else "Import")
        if not settings.pictures:
            _draw_assets(layout, settings, chosen)


def _draw_assets(layout, settings, chosen):
    col = layout.column(align=True)
    if settings.pictures and settings.results:
        col.operator(SOLLUMZ_OT_rdr_add_assets.bl_idname, icon="ASSET_MANAGER",
                     text="Add This Page to Asset Browser").page = True
    elif chosen is not None:
        col.operator(SOLLUMZ_OT_rdr_add_assets.bl_idname, icon="ASSET_MANAGER",
                     text="Add to Asset Browser").page = False
    left = rdr_model_pictures.adding()
    if left:
        layout.label(text=f"Adding to the Asset Browser: {left} left", icon="TIME")
    elif rdr_model_pictures.last_report:
        layout.label(text=rdr_model_pictures.last_report, icon="CHECKMARK")
        layout.label(text=f'Asset Browser > "{rdr_asset_library.LIBRARY_NAME}"', icon="BLANK1")


def _draw_pictures(layout, context, settings):
    from ..ymap import rdr_map

    columns = max(2, min(6, context.region.width // int(140 * context.preferences.system.ui_scale)))
    grid = layout.grid_flow(row_major=True, columns=columns, even_columns=True, even_rows=True, align=True)
    start = (min(settings.page, pages(settings)) - 1) * rdr_model_pictures.PER_PAGE
    on_map = bool(rdr_map.scene_maps(context))
    missing = False
    for row_number, model in enumerate(page_models(settings), start):
        cell = grid.box().column(align=True)
        icon = rdr_model_pictures.icon_id(model)
        if icon:
            cell.template_icon(icon_value=icon, scale=5.5)
        else:
            what = rdr_model_pictures.state(model)
            missing |= what == "none"
            space = cell.column()
            space.scale_y = 5.5
            space.label(text={"making": "Making...", "failed": "No picture", "none": "..."}[what])
        row = cell.row(align=True)
        row.operator(SOLLUMZ_OT_rdr_import_game.bl_idname, text=model.name, translate=False).row = row_number
        if on_map and model.kind != "ydd":
            row.operator(rdr_map.SOLLUMZ_OT_rdr_map_add.bl_idname, text="", icon="WORLD").name = model.name

    row = layout.row()
    row.prop(settings, "page", text=f"Page (of {pages(settings)})")
    if rdr_model_pictures.busy():
        layout.label(text="Making pictures, the first time takes a while", icon="TIME")
    elif missing:
        layout.operator(SOLLUMZ_OT_rdr_make_pictures.bl_idname, icon="IMAGE_DATA")


class SOLLUMZ_OT_rdr_make_pictures(Operator):
    bl_idname = "sollumz.rdr_make_pictures"
    bl_label = "Make Pictures"
    bl_description = "Make the pictures of the models on this page"

    def execute(self, context):
        rdr_model_pictures.make(page_models(context.scene.sz_rdr_browser))
        return {"FINISHED"}


class SOLLUMZ_OT_rdr_add_assets(Operator):
    bl_idname = "sollumz.rdr_add_assets"
    bl_label = "Add to Asset Browser"
    bl_description = ("Put the model in Blender's Asset Browser (library \"RDR2 (Sollumz)\"), to drag into any "
                      "scene. It is imported once by a second, hidden Blender")

    page: BoolProperty(options={"HIDDEN", "SKIP_SAVE"})     # every model of the page of pictures

    def execute(self, context):
        settings = context.scene.sz_rdr_browser
        if self.page:
            models = page_models(settings)
        elif 0 <= settings.index < len(settings.results):
            models = [settings.results[settings.index].model()]
        else:
            self.report({"ERROR"}, "Search for a model and pick one first")
            return {"CANCELLED"}
        count = rdr_asset_library.add(models)
        if count:
            self.report({"INFO"}, f"Adding {count} to the Asset Browser")
        else:
            self.report({"INFO"}, "Already in the Asset Browser")
        return {"FINISHED"}


def _show_recent():
    """The list of a freshly opened file starts with what was imported last."""
    for scene in bpy.data.scenes:
        settings = scene.sz_rdr_browser
        if not settings.text and not settings.results:
            fill_results(settings)


@bpy.app.handlers.persistent
def _after_load(*args):
    _show_recent()


def register():
    bpy.types.Scene.sz_rdr_browser = PointerProperty(type=RDRGameBrowser)
    bpy.app.handlers.load_post.append(_after_load)
    # bpy.data is not open while the add-on is being enabled
    bpy.app.timers.register(_show_recent, first_interval=0.5)


def unregister():
    if _after_load in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.remove(_after_load)
    if bpy.app.timers.is_registered(_show_recent):
        bpy.app.timers.unregister(_show_recent)
    if bpy.app.timers.is_registered(_make_pictures):
        bpy.app.timers.unregister(_make_pictures)
    del bpy.types.Scene.sz_rdr_browser

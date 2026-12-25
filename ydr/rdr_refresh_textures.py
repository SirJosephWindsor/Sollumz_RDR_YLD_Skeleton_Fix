"""RDR2: find the missing textures of everything already in the .blend.

The same lookup an import does (next to the .blend, the shared texture folders, the texture
cache), and whatever is still missing is fetched from the game through CodeX
(ydr/rdr_textures.py). Works on scenes made before automatic texture fetching existed.
"""

import ctypes
import os
import sys
from pathlib import Path

import bpy
from bpy.props import BoolProperty
from bpy.types import Operator

from .. import logger
from ..sollumz_helper import find_sollumz_parent
from ..sollumz_properties import SollumType, SollumzGame
from . import rdr_textures, rdr_tint


def is_rdr_context(context) -> bool:
    obj = context.active_object
    if obj is not None:
        parent = find_sollumz_parent(obj, SollumType.DRAWABLE) or obj
        if parent.sollum_game_type == SollumzGame.RDR or obj.sollum_game_type == SollumzGame.RDR:
            return True
    return getattr(context.scene, "sollum_game_type", None) == SollumzGame.RDR


def _base_name(name: str) -> str:
    """'coat_mr1_009.001' -> 'coat_mr1_009', 'x.ydd' -> 'x'."""
    name = name.split(".")[0]
    return name


def _image_missing(image) -> bool:
    if image is None or image.packed_file is not None:
        return False
    if image.source == "GENERATED":
        return True       # the import's placeholder for a texture it could not find
    if image.source != "FILE":
        return False
    path = bpy.path.abspath(image.filepath, library=image.library)
    return not path or not os.path.isfile(path)


def _texture_name(node) -> str:
    image = node.image
    if image.filepath:
        return os.path.splitext(os.path.basename(bpy.path.abspath(image.filepath)))[0]
    name = image.name
    return name[:-4] if name.lower().endswith(".dds") else _base_name(name)


def _material_drawables(materials) -> dict:
    """material -> names of the drawables it is used by, best first (for outfit texture
    assignments): the name stored on import, then the drawable objects, then the meshes."""
    stored = {m: [str(m[rdr_tint.DRAWABLE_PROP])] if m.get(rdr_tint.DRAWABLE_PROP) else [] for m in materials}
    parents = {m: [] for m in materials}
    meshes = {m: [] for m in materials}
    for obj in bpy.data.objects:
        if obj.type != "MESH":
            continue
        used = [s.material for s in obj.material_slots if s.material in stored]
        if not used:
            continue
        drawable = find_sollumz_parent(obj, SollumType.DRAWABLE)
        for m in used:
            if drawable is not None:
                parents[m].append(_base_name(drawable.name))
            meshes[m].append(_base_name(obj.name))
    return {m: list(dict.fromkeys(stored[m] + parents[m] + meshes[m])) for m in materials}


def _in_cache(path: str) -> bool:
    cache = os.path.normcase(os.path.abspath(rdr_textures.cache_dir()))
    return os.path.normcase(os.path.abspath(path)).startswith(cache + os.sep)


def mod_textures(limit: int = 5000) -> dict:
    """file name (lower case) -> path, of the .dds files in the folders under the .blend's folder
    (the newest where a name is there twice). The texture cache is not one of them."""
    found = {}
    if not bpy.data.filepath:
        return found
    for number, (folder, folders, files) in enumerate(os.walk(os.path.dirname(bpy.data.filepath))):
        if number >= limit:     # a .blend saved in a very big folder: do not walk a whole drive
            logger.warning(f"Refresh Textures: stopped looking after {limit} folders under the .blend")
            break
        folders[:] = [f for f in folders if not f.startswith(".") and not _in_cache(os.path.join(folder, f, "x"))]
        for file in files:
            name = file.lower()
            if not name.endswith(".dds"):
                continue
            path = os.path.join(folder, file)
            if name not in found or os.path.getmtime(path) > os.path.getmtime(found[name]):
                found[name] = path
    return found


def _find_file(texture: str, own: dict = None) -> str:
    """own: mod_textures(), when the user wants those; they go before the game's copies."""
    from .ydrimport import lookup_texture_file

    blend_dir = Path(os.path.dirname(bpy.data.filepath)) if bpy.data.filepath else None
    found = lookup_texture_file(texture, blend_dir)
    if found is not None and not (own and _in_cache(str(found))):
        return str(found)
    if own and f"{texture}.dds".lower() in own:
        return own[f"{texture}.dds".lower()]
    if found is not None:
        return str(found)
    cached = os.path.join(rdr_textures.cache_dir(), f"{texture}.dds")
    return cached if os.path.isfile(cached) else ""


def _use_own_textures(own: dict) -> list:
    """Images that show a copy fetched from the game take the user's file of the same name."""
    changed = []
    for image in bpy.data.images:
        if image.source != "FILE" or not image.filepath or image.library or image.packed_file is not None:
            continue
        path = bpy.path.abspath(image.filepath)
        mine = own.get(os.path.basename(path).lower())
        if mine and _in_cache(path):
            _relink(image, mine)
            changed.append(image)
    return changed


def _relink(image, path: str):
    colorspace = image.colorspace_settings.name
    image.source = "FILE"
    image.filepath = path
    image.reload()
    image.colorspace_settings.name = colorspace


def cached_textures() -> list:
    """The textures the add-on put in the cache. Converted animations and cloth, and what the
    Clothing Wizard made, live in other folders there and are not listed."""
    cache = rdr_textures.cache_dir()
    found = []
    for folder in (cache, os.path.join(cache, "detail_atlas")):
        if os.path.isdir(folder):
            found += [os.path.normpath(e.path) for e in os.scandir(folder)
                      if e.is_file() and e.name.lower().endswith(".dds")]
    return found


def _recycle(paths: list):
    """To the Recycle Bin (Windows); elsewhere they are deleted."""
    if sys.platform != "win32":
        for path in paths:
            os.remove(path)
        return
    from ctypes import wintypes

    class SHFILEOPSTRUCTW(ctypes.Structure):
        _fields_ = [("hwnd", wintypes.HWND), ("wFunc", wintypes.UINT), ("pFrom", ctypes.c_void_p),
                    ("pTo", ctypes.c_void_p), ("fFlags", wintypes.WORD), ("fAnyOperationsAborted", wintypes.BOOL),
                    ("hNameMappings", ctypes.c_void_p), ("lpszProgressTitle", wintypes.LPCWSTR)]

    names = ctypes.create_unicode_buffer("\0".join(paths) + "\0")   # the list ends with two nulls
    op = SHFILEOPSTRUCTW()
    op.wFunc = 3                        # FO_DELETE
    op.pFrom = ctypes.addressof(names)
    # ALLOWUNDO, NOCONFIRMATION, SILENT, NOERRORUI, and WANTNUKEWARNING so that Windows asks
    # before deleting for good anything the Recycle Bin cannot take
    op.fFlags = 0x40 | 0x10 | 0x4 | 0x400 | 0x4000
    error = ctypes.windll.shell32.SHFileOperationW(ctypes.byref(op))
    if error or op.fAnyOperationsAborted:
        raise OSError(f"Windows could not remove them (code {error})")


class SOLLUMZ_OT_rdr_clear_texture_cache(Operator):
    bl_idname = "sollumz.rdr_clear_texture_cache"
    bl_label = "Clear Texture Cache"
    bl_description = ("Remove every texture fetched from the game, to start again: they are moved to the "
                      "Recycle Bin and can be fetched again")
    bl_options = {"REGISTER"}

    refetch: BoolProperty(
        name="Fetch them again for this file", default=True,
        description="Run Refresh Textures afterwards, so what this .blend uses comes back")

    def invoke(self, context, event):
        files = cached_textures()
        if not files:
            self.report({"INFO"}, "The texture cache is already empty")
            return {"CANCELLED"}
        self.summary = f"{len(files)} textures, {sum(os.path.getsize(f) for f in files) / 2 ** 20:.0f} MB, in"
        self.folder = rdr_textures.cache_dir()
        return context.window_manager.invoke_props_dialog(self, width=440, confirm_text="Clear")

    def draw(self, context):
        layout = self.layout
        col = layout.column(align=True)
        col.label(text=self.summary)
        col.label(text=self.folder)
        col.label(text="They are moved to the Recycle Bin." if sys.platform == "win32" else "They are deleted.")
        if rdr_textures.available():
            layout.prop(self, "refetch")
        else:
            layout.label(text="Fetching is not set up, so they cannot be fetched again.", icon="ERROR")

    def execute(self, context):
        files = cached_textures()
        if not files:
            self.report({"INFO"}, "The texture cache is already empty")
            return {"CANCELLED"}
        wanted = {os.path.normcase(f) for f in files}
        images = [i for i in bpy.data.images if i.source == "FILE" and i.filepath and not i.library
                  and os.path.normcase(os.path.abspath(bpy.path.abspath(i.filepath))) in wanted]
        atlas = any(os.path.basename(os.path.dirname(bpy.path.abspath(i.filepath))) == "detail_atlas"
                    for i in images)
        try:
            _recycle(files)
        except OSError as e:
            self.report({"ERROR"}, f"The texture cache was not cleared: {e}")
            return {"CANCELLED"}

        if self.refetch and rdr_textures.available():
            if atlas:
                from .rdr_ped_materials import atlas_available
                atlas_available()
            bpy.ops.sollumz.rdr_refresh_textures()
        for image in images:
            image.reload()      # show what is on disk now, not what was loaded before

        missing = sum(1 for i in images if _image_missing(i))
        text = f"Cleared {len(files)} cached textures"
        if missing:
            self.report({"WARNING"}, f"{text}; {missing} image(s) in this file are now missing")
        else:
            self.report({"INFO"}, text)
        return {"FINISHED"}


class SOLLUMZ_OT_rdr_refresh_textures(Operator):
    bl_idname = "sollumz.rdr_refresh_textures"
    bl_label = "Refresh Textures"
    bl_description = ("Find the missing textures of every RDR2 material in this .blend: looks next to the "
                      ".blend, in the shared texture folders and the texture cache, and fetches the rest from "
                      "the game through CodeX. Also sets up the tint preview for hair, beards and eyebrows, "
                      "and updates hair made with older versions to soft strands and cutout materials (Blended "
                      "before) to Dithered")
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        materials = [m for m in bpy.data.materials if m.node_tree and not m.library]
        missing = {}     # texture name -> images
        drawables = _material_drawables(materials)
        users = {}       # texture name, lower case -> drawables that use it
        for m in materials:
            for n in m.node_tree.nodes:
                if not isinstance(n, bpy.types.ShaderNodeTexImage) or not getattr(n, "is_sollumz", False):
                    continue
                if n.name.startswith(rdr_tint.PREFIX) or not _image_missing(n.image):
                    continue
                name = _texture_name(n)
                if name and name.lower() not in rdr_textures._IGNORED:   # the game's "no texture" placeholder
                    missing.setdefault(name, set()).add(n.image)
                    users.setdefault(name.lower(), []).extend(drawables[m])

        all_drawables = sorted({d for names in drawables.values() for d in names})

        # palettes the tint previews will need
        palettes = set()
        for m in materials:
            if rdr_tint.has_preview(m):
                palettes.add(m.sz_rdr_tint.palette)
        albedos = set(missing)
        for m in materials:
            diffuse = rdr_tint._diffuse_node(m)
            if diffuse is not None and diffuse.image is not None and not rdr_tint.has_preview(m):
                albedos.add(_texture_name(diffuse))
        palettes |= rdr_tint.palettes_for_import(albedos, all_drawables)

        from ..sollumz_preferences import get_import_settings
        own = mod_textures() if get_import_settings().rdr_use_mod_textures else {}
        swapped = _use_own_textures(own)

        wanted = set(missing) | palettes
        to_fetch = [t for t in wanted if not _find_file(t, own)]
        no_codex = False
        if to_fetch:
            from .rdr_game_files import tool
            if not rdr_textures.available():
                no_codex = "neither CodeX nor OpenRDR2 is set up"
            elif tool() is None:
                no_codex = "CodeX or OpenRDR2 was not found: set the CodeX Folder or the OpenRDR2 Folder"
            elif rdr_textures.game_folder() is None:
                no_codex = "the RDR2 game folder was not found: set the RDR2 Game Folder"
            else:
                context.window.cursor_set("WAIT")
                try:
                    rdr_textures.fetch_missing_textures(to_fetch, all_drawables, lambda t: bool(_find_file(t, own)), users)
                finally:
                    context.window.cursor_set("DEFAULT")

        found = 0
        refreshed_albedos = set(swapped)
        for texture, images in missing.items():
            path = _find_file(texture, own)
            if not path:
                continue
            found += 1
            for image in images:
                _relink(image, path)
                refreshed_albedos.add(image)

        # micro-detail on ped materials that do not have it yet (their _mb map may have
        # just been found, or the scene predates the preview)
        from . import rdr_ped_materials
        if getattr(get_import_settings(), "rdr_micro_detail", True):
            for m in materials:
                if not rdr_ped_materials.has_micro_detail(m):
                    try:
                        rdr_ped_materials.prepare_ped_images(m)
                        rdr_ped_materials.setup_micro_detail(m)
                    except Exception as e:
                        logger.warning(f"Micro-detail preview on '{m.name}' failed: {e}")

        # preview values (normal map strength...) back in step with the shader parameters
        from .shader_materials_RDR import sync_preview_values
        sync_preview_values(materials)

        # ped materials made with an older version: metal buttons, buckles, spurs
        for m in materials:
            rdr_ped_materials.setup_metal(m)

        # hair made with an older version: soft strands instead of the hard alpha test
        for m in materials:
            if rdr_ped_materials.is_hair_shader(getattr(m.shader_properties, "filename", "")):
                rdr_ped_materials.soften_hair_alpha(m)

        # cutout materials (ped_standard_cutout...) made with an older version were Blended,
        # which drew the layers under them on top in patches
        from .shader_materials_RDR import fix_cutout_render_method
        for m in materials:
            fix_cutout_render_method(m)

        # tint previews: rebuild the ones whose albedo was missing, add the automatic ones
        previews = 0
        for m in materials:
            diffuse = rdr_tint._diffuse_node(m)
            if diffuse is None or diffuse.image is None:
                continue
            if rdr_tint.has_preview(m):
                s = m.sz_rdr_tint
                needs = diffuse.image in refreshed_albedos
                pal = m.node_tree.nodes.get(f"{rdr_tint.PREFIX}palette0")
                needs |= pal is None or pal.image is None or pal.image.size[0] == 0
                if needs:
                    rdr_tint.build_preview(m, s.palette, (s.tint0, s.tint1, s.tint2), s.enabled)
                    previews += 1
            elif not _image_missing(diffuse.image):
                names = drawables.get(m, [])
                if names:
                    try:
                        rdr_tint.setup_on_import(m, names[0])
                    except Exception as e:
                        logger.warning(f"Tint preview on '{m.name}': {e}")
                    previews += rdr_tint.has_preview(m)

        still = len(missing) - found
        mine = f"{len(swapped)} now use your own files"
        if not missing and not previews:
            self.report({"INFO"}, mine if swapped else "No missing textures")
        elif still and no_codex:
            self.report({"WARNING"}, f"Found {found} of {len(missing)} missing textures. {no_codex[0].upper()}"
                                     f"{no_codex[1:]} in the Sollumz import settings (RDR2 Textures)")
        elif still:
            self.report({"WARNING"}, f"Found {found} of {len(missing)} missing textures "
                                     f"({still} are not in the game's ped textures)")
        else:
            self.report({"INFO"}, f"Found {found} missing texture(s)" + (f", {mine}" if swapped else "") +
                        (f", {previews} tint preview(s) updated" if previews else ""))
        return {"FINISHED"}

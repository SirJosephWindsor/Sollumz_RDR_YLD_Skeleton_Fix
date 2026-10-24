"""RDR2: find the missing textures of everything already in the .blend.

The same lookup an import does (next to the .blend, the shared texture folders, the texture
cache), and whatever is still missing is fetched from the game through CodeX
(ydr/rdr_textures.py). Works on scenes made before automatic texture fetching existed.
"""

import os
from pathlib import Path

import bpy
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


def _find_file(texture: str) -> str:
    from .ydrimport import lookup_texture_file

    blend_dir = Path(os.path.dirname(bpy.data.filepath)) if bpy.data.filepath else None
    found = lookup_texture_file(texture, blend_dir)
    if found is not None:
        return str(found)
    cached = os.path.join(rdr_textures.cache_dir(), f"{texture}.dds")
    return cached if os.path.isfile(cached) else ""


def _relink(image, path: str):
    colorspace = image.colorspace_settings.name
    image.source = "FILE"
    image.filepath = path
    image.reload()
    image.colorspace_settings.name = colorspace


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
        for m in materials:
            for n in m.node_tree.nodes:
                if not isinstance(n, bpy.types.ShaderNodeTexImage) or not getattr(n, "is_sollumz", False):
                    continue
                if n.name.startswith(rdr_tint.PREFIX) or not _image_missing(n.image):
                    continue
                name = _texture_name(n)
                if name and name.lower() not in rdr_textures._IGNORED:   # the game's "no texture" placeholder
                    missing.setdefault(name, set()).add(n.image)

        drawables = _material_drawables(materials)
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

        wanted = set(missing) | palettes
        to_fetch = [t for t in wanted if not _find_file(t)]
        no_codex = False
        if to_fetch:
            if not rdr_textures.available():
                no_codex = "the texture helper is missing from the add-on"
            elif rdr_textures.codex_folder() is None:
                no_codex = "CodeX was not found: set the CodeX Folder"
            elif rdr_textures.game_folder() is None:
                no_codex = "the RDR2 game folder was not found: set the RDR2 Game Folder"
            else:
                context.window.cursor_set("WAIT")
                try:
                    rdr_textures.fetch_missing_textures(to_fetch, all_drawables, lambda t: bool(_find_file(t)))
                finally:
                    context.window.cursor_set("DEFAULT")

        found = 0
        refreshed_albedos = set()
        for texture, images in missing.items():
            path = _find_file(texture)
            if not path:
                continue
            found += 1
            for image in images:
                _relink(image, path)
                refreshed_albedos.add(image)

        # micro-detail on ped materials that do not have it yet (their _mb map may have
        # just been found, or the scene predates the preview)
        from . import rdr_ped_materials
        from ..sollumz_preferences import get_import_settings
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
        if not missing and not previews:
            self.report({"INFO"}, "No missing textures")
        elif still and no_codex:
            self.report({"WARNING"}, f"Found {found} of {len(missing)} missing textures. {no_codex[0].upper()}"
                                     f"{no_codex[1:]} in the Sollumz import settings (RDR2 Textures)")
        elif still:
            self.report({"WARNING"}, f"Found {found} of {len(missing)} missing textures "
                                     f"({still} are not in the game's ped textures)")
        else:
            self.report({"INFO"}, f"Found {found} missing texture(s)" +
                        (f", {previews} tint preview(s) updated" if previews else ""))
        return {"FINISHED"}

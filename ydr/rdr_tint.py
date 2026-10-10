"""RDR2 tint preview: show tintable ped textures in the colours the game would give them.

Tintable albedos (usually named ..._999_ab / ..._998_ab, also most hair) are not colour
images. Decoded from the game's textures and palettes:

    green  brightness: which column of the palette row (columns 0-56 run dark -> light;
           57-63 are the same on every row and are not part of the tint)
    red    how much tint 1 applies
    blue   how much tint 2 applies
    rest   tint 0

and each tint is a row (0-255) of a 64 x 256 palette texture such as metaped_tint_generic
or metaped_tint_hair. The outfit (YMT) chooses the palette and the three tints per piece.

The preview is a set of nodes between the albedo and the material, switched on and off per
material. It only changes what Blender shows: nothing here is exported, and the nodes are
not shader parameters, so the exporter ignores them.
"""

import os
import re
from typing import Optional

import bpy
from bpy.props import BoolProperty, IntProperty, PointerProperty, StringProperty
from bpy.types import Operator, Panel, PropertyGroup

from .. import logger

PREFIX = "sz_tint_"
FRAME = PREFIX + "frame"
MASK_NODE = PREFIX + "mask"
MIX_NODE = PREFIX + "mix"
ENABLE_NODE = PREFIX + "enable"
ROWS_NODE = PREFIX + "rows"
PALETTE_GRADIENT_COLUMNS = 57
PALETTE_WIDTH = 64
DEFAULT_PALETTE = "metaped_tint_generic"
DRAWABLE_PROP = "sz_rdr_drawable"

# Items whose albedo is only ever seen tinted (hair and facial hair) get the preview on
# import; everything else keeps its plain texture until the user adds the preview.
_AUTO_PREVIEW = re.compile(r"(?:^|_)(?:hair|beards?|stache|mustache|eyebrows?|brows?)(?:_|$)")
_AUTO_PREVIEW_EXCLUDE = re.compile(r"hair_(?:tie|accessory|acc)")


def auto_preview_item(*names) -> bool:
    """True for hair, beards and eyebrows (judged by drawable, albedo or material name)."""
    for name in names:
        n = str(name or "").lower()
        if _AUTO_PREVIEW.search(n) and not _AUTO_PREVIEW_EXCLUDE.search(n):
            return True
    return False


# ---- data ------------------------------------------------------------------------------

def _textures():
    from . import rdr_textures
    if not rdr_textures.available():
        return None
    return rdr_textures._index()


def palette_names() -> list[str]:
    index = _textures()
    return list(index.get("palettes", [])) if index else []


def tint_defaults(albedo: str, drawable_names=()) -> Optional[list]:
    """[palette, tint0, tint1, tint2] the game most often gives this albedo, or None if it
    does not look tintable."""
    index = _textures()
    a = (albedo or "").lower()
    if index:
        found = index.get("tint_by_albedo", {}).get(a)
        if found:
            return [found[0], int(found[1]), int(found[2]), int(found[3])]
        for name in drawable_names:
            o = index.get("outfit", {}).get(str(name).lower())
            if o and o[3]:
                return [o[3], int(o[4]), int(o[5]), int(o[6])]
    if re.search(r"_9\d\d_ab$", a):
        return [DEFAULT_PALETTE, 0, 0, 0]
    return None


def palette_image(name: str, fetch: bool = True) -> Optional[bpy.types.Image]:
    """The palette as a Blender image, from the texture cache (fetched from the game if
    it is not there yet)."""
    from . import rdr_textures

    if not name:
        return None
    image = bpy.data.images.get(f"{name}.dds")
    if image is not None and image.has_data:
        return image
    path = os.path.join(rdr_textures.cache_dir(), f"{name}.dds")
    if not os.path.isfile(path) and fetch:
        rdr_textures.fetch_missing_textures([name], [], lambda t: False)
    if not os.path.isfile(path):
        return None
    if image is not None:
        if image.source != "FILE" or image.size[0] == 0:
            # left over from a scene where the palette was not found yet
            image.source = "FILE"
            image.filepath = path
            image.reload()
        return image
    image = bpy.data.images.load(path, check_existing=True)
    return image


# ---- nodes -----------------------------------------------------------------------------

def _diffuse_node(material):
    nt = material.node_tree
    return nt.nodes.get("diffusetex") if nt else None


def has_preview(material) -> bool:
    return bool(material and material.node_tree and material.node_tree.nodes.get(MIX_NODE))


def _mask_image(albedo: bpy.types.Image) -> bpy.types.Image:
    """The albedo read as raw data: Blender would otherwise convert its channels from sRGB,
    and they are masks and a brightness index, not colours."""
    name = f"{albedo.name}.tintmask"
    image = bpy.data.images.get(name)
    if image is None:
        path = bpy.path.abspath(albedo.filepath) if albedo.filepath else ""
        if path and os.path.isfile(path):
            image = bpy.data.images.load(path, check_existing=False)
        else:
            image = albedo.copy()
        image.name = name
    elif image.size[0] == 0 or image.source == "GENERATED":
        # made while the albedo was still missing: point it at the albedo's file now
        path = bpy.path.abspath(albedo.filepath) if albedo.filepath else ""
        if path and os.path.isfile(path):
            image.source = "FILE"
            image.filepath = path
            image.reload()
    image.colorspace_settings.name = "Non-Color"
    return image


def build_preview(material, palette: str, tints, enabled: bool = True) -> bool:
    """Add the preview nodes to a material. Returns False if it has no albedo image."""
    nt = material.node_tree
    diffuse = _diffuse_node(material)
    if nt is None or diffuse is None or diffuse.image is None:
        return False
    if has_preview(material):
        remove_preview(material)

    nodes, links = nt.nodes, nt.links
    x0, y0 = diffuse.location.x, diffuse.location.y - 420

    def node(kind, name, x, y, label=None):
        n = nodes.new(kind)
        n.name = name
        n.label = label or ""
        n.location = (x0 + x, y0 + y)
        n.parent = frame
        return n

    frame = nodes.new("NodeFrame")
    frame.name = FRAME
    frame.label = "RDR2 Tint Preview (Sollumz, not exported)"

    mask = node("ShaderNodeTexImage", MASK_NODE, 0, 0, "Tint mask (albedo, raw)")
    mask.image = _mask_image(diffuse.image)
    mask.interpolation = diffuse.interpolation
    if diffuse.inputs["Vector"].is_linked:
        links.new(diffuse.inputs["Vector"].links[0].from_socket, mask.inputs["Vector"])

    sep = node("ShaderNodeSeparateColor", PREFIX + "split", 300, 0)
    links.new(mask.outputs["Color"], sep.inputs["Color"])

    # column: green over the 57 gradient columns, centred on the texel
    col_scale = node("ShaderNodeMath", PREFIX + "col_scale", 480, 120)
    col_scale.operation = "MULTIPLY_ADD"
    col_scale.inputs[1].default_value = (PALETTE_GRADIENT_COLUMNS - 1) / PALETTE_WIDTH
    col_scale.inputs[2].default_value = 0.5 / PALETTE_WIDTH
    links.new(sep.outputs["Green"], col_scale.inputs[0])

    rows = node("ShaderNodeValue", ROWS_NODE, 480, -420, "Palette rows")
    rows.outputs[0].default_value = 256.0

    palette_img = palette_image(palette)
    colours = []
    for i in range(3):
        tint = node("ShaderNodeValue", f"{PREFIX}tint{i}", 480, -40 - 120 * i, f"Tint {i}")
        tint.outputs[0].default_value = float(tints[i])
        half = node("ShaderNodeMath", f"{PREFIX}row{i}", 660, -40 - 120 * i)
        half.operation = "ADD"
        half.inputs[1].default_value = 0.5
        links.new(tint.outputs[0], half.inputs[0])
        frac = node("ShaderNodeMath", f"{PREFIX}rowfrac{i}", 820, -40 - 120 * i)
        frac.operation = "DIVIDE"
        links.new(half.outputs[0], frac.inputs[0])
        links.new(rows.outputs[0], frac.inputs[1])
        flip = node("ShaderNodeMath", f"{PREFIX}v{i}", 980, -40 - 120 * i)
        flip.operation = "SUBTRACT"
        flip.inputs[0].default_value = 1.0          # palette row 0 is the top of the image
        links.new(frac.outputs[0], flip.inputs[1])
        uv = node("ShaderNodeCombineXYZ", f"{PREFIX}uv{i}", 1140, -40 - 120 * i)
        links.new(col_scale.outputs[0], uv.inputs["X"])
        links.new(flip.outputs[0], uv.inputs["Y"])
        pal = node("ShaderNodeTexImage", f"{PREFIX}palette{i}", 1300, -40 - 260 * i, f"Palette, tint {i}")
        pal.image = palette_img
        pal.interpolation = "Closest"
        pal.extension = "EXTEND"
        links.new(uv.outputs[0], pal.inputs["Vector"])
        colours.append(pal)

    # weights: red -> tint 1, blue -> tint 2, the rest -> tint 0
    rest = node("ShaderNodeMath", PREFIX + "w_sum", 480, 260)
    rest.operation = "ADD"
    links.new(sep.outputs["Red"], rest.inputs[0])
    links.new(sep.outputs["Blue"], rest.inputs[1])
    w0 = node("ShaderNodeMath", PREFIX + "w0", 660, 260)
    w0.operation = "SUBTRACT"
    w0.use_clamp = True
    w0.inputs[0].default_value = 1.0
    links.new(rest.outputs[0], w0.inputs[1])

    def scaled(colour_node, weight_socket, name, y):
        s = node("ShaderNodeVectorMath", name, 1600, y)
        s.operation = "SCALE"
        links.new(colour_node.outputs["Color"], s.inputs[0])
        links.new(weight_socket, s.inputs["Scale"])
        return s

    c0 = scaled(colours[0], w0.outputs[0], PREFIX + "c0", 0)
    c1 = scaled(colours[1], sep.outputs["Red"], PREFIX + "c1", -200)
    c2 = scaled(colours[2], sep.outputs["Blue"], PREFIX + "c2", -400)
    add1 = node("ShaderNodeVectorMath", PREFIX + "add1", 1780, -100)
    add1.operation = "ADD"
    links.new(c0.outputs[0], add1.inputs[0])
    links.new(c1.outputs[0], add1.inputs[1])
    add2 = node("ShaderNodeVectorMath", PREFIX + "add2", 1940, -200)
    add2.operation = "ADD"
    links.new(add1.outputs[0], add2.inputs[0])
    links.new(c2.outputs[0], add2.inputs[1])

    enable = node("ShaderNodeValue", ENABLE_NODE, 1940, 120, "Preview on/off")
    enable.outputs[0].default_value = 1.0 if enabled else 0.0
    mix = node("ShaderNodeMix", MIX_NODE, 2120, 0, "Original / tinted")
    mix.data_type = "RGBA"
    links.new(enable.outputs[0], mix.inputs[0])
    targets = [l.to_socket for l in diffuse.outputs["Color"].links]
    links.new(diffuse.outputs["Color"], mix.inputs[6])
    links.new(add2.outputs[0], mix.inputs[7])
    for socket in targets:
        links.new(mix.outputs[2], socket)

    settings = material.sz_rdr_tint
    settings.is_updating = True
    try:
        settings.palette = palette
        settings.tint0, settings.tint1, settings.tint2 = (int(t) for t in tints)
        settings.enabled = enabled
    finally:
        settings.is_updating = False
    _apply_palette(material, palette_img)
    return True


def remove_preview(material):
    nt = material.node_tree
    if nt is None:
        return
    mix = nt.nodes.get(MIX_NODE)
    diffuse = _diffuse_node(material)
    if mix is not None and diffuse is not None:
        for link in list(mix.outputs[2].links):
            nt.links.new(diffuse.outputs["Color"], link.to_socket)
    for n in [n for n in nt.nodes if n.name.startswith(PREFIX)]:
        nt.nodes.remove(n)


def _apply_palette(material, image):
    nt = material.node_tree
    for i in range(3):
        n = nt.nodes.get(f"{PREFIX}palette{i}")
        if n is not None:
            n.image = image
    rows = nt.nodes.get(ROWS_NODE)
    if rows is not None and image is not None and image.size[1] > 0:
        rows.outputs[0].default_value = float(image.size[1])


# ---- settings --------------------------------------------------------------------------

def _update(self, context):
    if self.is_updating:
        return
    material = self.id_data
    nt = material.node_tree
    if nt is None or not has_preview(material):
        return
    nt.nodes[ENABLE_NODE].outputs[0].default_value = 1.0 if self.enabled else 0.0
    for i, t in enumerate((self.tint0, self.tint1, self.tint2)):
        n = nt.nodes.get(f"{PREFIX}tint{i}")
        if n is not None:
            n.outputs[0].default_value = float(t)


def _update_palette(self, context):
    if self.is_updating:
        return
    material = self.id_data
    if not has_preview(material):
        return
    image = palette_image(self.palette)
    if image is None:
        logger.warning(f"Tint palette '{self.palette}' could not be found or fetched from the game.")
    _apply_palette(material, image)


def _palette_search(self, context, edit_text):
    text = (edit_text or "").lower()
    return [p for p in palette_names() if text in p]


class RDRTintSettings(PropertyGroup):
    enabled: BoolProperty(name="Preview Tint", default=True, update=_update,
                          description="Show this texture tinted the way the game would show it")
    palette: StringProperty(name="Palette", default=DEFAULT_PALETTE, update=_update_palette,
                            search=_palette_search,
                            description="Tint palette (the outfit's <palette>)")
    tint0: IntProperty(name="Tint 0", min=0, max=255, default=0, update=_update,
                       description="Palette row for the base colour (the outfit's tint0)")
    tint1: IntProperty(name="Tint 1", min=0, max=255, default=0, update=_update,
                       description="Palette row for the red-masked areas (the outfit's tint1)")
    tint2: IntProperty(name="Tint 2", min=0, max=255, default=0, update=_update,
                       description="Palette row for the blue-masked areas (the outfit's tint2)")
    is_updating: BoolProperty(default=False, options={"HIDDEN", "SKIP_SAVE"})


# ---- import ----------------------------------------------------------------------------

def setup_on_import(material, filepath: str):
    """Give a freshly imported hair / beard / eyebrow material its tint preview. Other tintable
    items only remember their drawable, so Add Tint Preview can find the game's tints."""
    from ..sollumz_preferences import get_import_settings

    stem = os.path.basename(filepath).split(".")[0]
    material[DRAWABLE_PROP] = stem
    if not getattr(get_import_settings(), "rdr_tint_preview", True):
        return
    diffuse = _diffuse_node(material)
    if diffuse is None or diffuse.image is None:
        return
    albedo = getattr(diffuse, "sollumz_texture_name", "") or diffuse.image.name
    albedo = os.path.splitext(albedo)[0]
    if not auto_preview_item(stem, albedo, material.name):
        return
    defaults = tint_defaults(albedo, [stem])
    if defaults is None:
        return
    palette = palette_image(defaults[0], fetch=False)
    if palette is None:
        return     # not fetched (no CodeX); the panel can still add it later
    try:
        build_preview(material, defaults[0], defaults[1:], enabled=True)
    except Exception as e:
        logger.warning(f"Could not set up the tint preview on '{material.name}': {e}")


def palettes_for_import(texture_names, drawable_names) -> set[str]:
    """Palettes the import will want, so they can be fetched with its textures."""
    names = set()
    for t in texture_names:
        if not str(t).lower().endswith("_ab"):
            continue
        d = tint_defaults(t, drawable_names)
        if d:
            names.add(d[0])
    return names


# ---- UI --------------------------------------------------------------------------------

class SOLLUMZ_OT_rdr_tint_preview_add(Operator):
    bl_idname = "sollumz.rdr_tint_preview_add"
    bl_label = "Add Tint Preview"
    bl_description = ("Preview this RDR2 texture with a tint palette, as the game would colour it. "
                      "Uses the game's own palette and tints for this texture when known")
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        mat = context.active_object.active_material if context.active_object else None
        return mat is not None and _diffuse_node(mat) is not None and _diffuse_node(mat).image is not None

    def execute(self, context):
        mat = context.active_object.active_material
        diffuse = _diffuse_node(mat)
        albedo = os.path.splitext(getattr(diffuse, "sollumz_texture_name", "") or diffuse.image.name)[0]
        drawable = mat.get(DRAWABLE_PROP)
        defaults = tint_defaults(albedo, [drawable] if drawable else []) or [DEFAULT_PALETTE, 0, 0, 0]
        if not build_preview(mat, defaults[0], defaults[1:], enabled=True):
            self.report({"ERROR"}, "This material has no albedo (diffusetex) image")
            return {"CANCELLED"}
        if palette_image(defaults[0], fetch=False) is None:
            self.report({"WARNING"}, f"Palette '{defaults[0]}' could not be fetched (is CodeX set up?)")
        return {"FINISHED"}


class SOLLUMZ_OT_rdr_tint_preview_remove(Operator):
    bl_idname = "sollumz.rdr_tint_preview_remove"
    bl_label = "Remove Tint Preview"
    bl_description = "Remove the tint preview nodes from this material"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        mat = context.active_object.active_material if context.active_object else None
        return has_preview(mat)

    def execute(self, context):
        remove_preview(context.active_object.active_material)
        return {"FINISHED"}


class SOLLUMZ_PT_RDR_TINT_PREVIEW(Panel):
    bl_label = "RDR2 Tint Preview"
    bl_idname = "SOLLUMZ_PT_RDR_TINT_PREVIEW"
    bl_space_type = "PROPERTIES"
    bl_region_type = "WINDOW"
    # Inside Texture Parameters, under the textures it previews.
    bl_parent_id = "SOLLUMZ_PT_TXTPARAMS_PANEL"
    bl_order = 100

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        mat = obj.active_material if obj else None
        return mat is not None and _diffuse_node(mat) is not None

    def draw(self, context):
        layout = self.layout
        mat = context.active_object.active_material
        if not has_preview(mat):
            layout.operator(SOLLUMZ_OT_rdr_tint_preview_add.bl_idname, icon="COLOR")
            return
        s = mat.sz_rdr_tint
        layout.prop(s, "enabled")
        col = layout.column()
        col.enabled = s.enabled
        col.prop(s, "palette", icon="COLOR")
        col.prop(s, "tint0")
        col.prop(s, "tint1")
        col.prop(s, "tint2")
        if mat.node_tree.nodes.get(f"{PREFIX}palette0") and mat.node_tree.nodes[f"{PREFIX}palette0"].image is None:
            col.label(text="Palette not found - set up CodeX in the import settings", icon="ERROR")
        layout.label(text="Preview only: tints are set in the outfit (YMT)", icon="INFO")
        layout.operator(SOLLUMZ_OT_rdr_tint_preview_remove.bl_idname, icon="X")


def register():
    bpy.types.Material.sz_rdr_tint = PointerProperty(type=RDRTintSettings)


def unregister():
    del bpy.types.Material.sz_rdr_tint

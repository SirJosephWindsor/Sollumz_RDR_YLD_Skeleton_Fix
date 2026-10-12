"""RDR2 ped materials: how ped_* shaders' maps are wired in Blender, and micro-detail.

Checked against the game's own textures (169 _ma, 80 _mb, 60 _nm maps from clothing,
skin, hair, eyes, teeth):

_ma (speculartex), material map
    G  roughness           eyes 0.27, skin 0.6, cloth 0.78: glossy -> rough
    A  ambient occlusion   mostly white with dark creases; teeth (inside the mouth) dark
    R  skin: cavity/pores   full range on skin
       clothing: metal      a clean mask: 1 on buttons, buckles, spurs, chains (3-14% of a
                            texture), 0 on leather and ordinary cloth. Some fabrics carry a
                            high value over the whole cloth (Dutch's coats 0.7, a velvet-like
                            look, not metal) -- always where B marks fabric, while metal
                            parts always have B = 0. So: metallic = R outside fabric.
    B  fabric mask          0 on leather (boots, belts, holsters, gloves), high on fabric
                            (shirts, trousers, coats) and ~0 on skin, so it is not
                            scattering. Unused: driving Blender's Sheen with it made
                            cloth look wet (rendered test).
_mb (speculartex2)
    G  micro-detail slice   values sit in the middle of 16 bins: slice = floor(G * 16),
                            in a 16-slice bank (skin shaders use slices 16-31)
    R  micro-detail strength mask
_nm (bumptex)            two channels: blue is always 1.0, so Z is rebuilt from X/Y.

Micro-detail is the game's tiling detail atlas (ped_detail_atlas_d/_n in
textures_0.rpf/textures/mapdetail.ytd, a 32-slice texture array). It is fetched through
CodeX like any other texture and split into one image per slice, and each material only
reads the slices its _mb map actually uses.

All of this only changes what Blender shows: the nodes added here are not shader
parameters, so the exporter ignores them.
"""

import os
import struct
from typing import Optional

import bpy
import numpy as np

from .. import logger

PREFIX = "sz_ped_"
NORMAL_GROUP_NAME = "SZ RDR Normal (rebuild Z)"
DETAIL_NODE_PREFIX = PREFIX + "detail_"

EYE_SHADERS = {"ped_standard_eye", "ped_standard_eye_cap", "ped_standard_eye_emissive",
               "ped_standard_eye_retroreflect"}

# Strengths
AO_STRENGTH_SKIN = 0.4
AO_STRENGTH_OTHER = 0.8
CAVITY_STRENGTH_SKIN = 0.35
METAL_FABRIC_CUTOFF = 0.25       # _ma blue (fabric mask) at which red stops counting as metal
SKIN_SSS = dict(weight=0.4, radius=(0.6, 0.5, 0.1), scale=0.03)
DETAIL_DIFFUSE_NEUTRAL = 0.6
DETAIL_NORMAL_SCALE_SKIN = 1.0
DETAIL_NORMAL_SCALE_OTHER = 2.5
DETAIL_SLICES_PER_BANK = 16
DETAIL_MAX_SLICES = 6            # per material; the slices covering most of its _mb map
DETAIL_MIN_SHARE = 0.01

ATLAS_YTD = "textures_0.rpf\\textures\\mapdetail.ytd"
ATLAS_NAMES = ("ped_detail_atlas_d", "ped_detail_atlas_n")


def normalize(filename: str) -> str:
    return (filename or "").lower().replace(".sps", "")


def is_ped_shader(filename: str) -> bool:
    name = normalize(filename)
    return name.startswith("ped_standard") or name in ("ped_skin", "ped_hair_cutout_alpha")


def is_skin_shader(filename: str) -> bool:
    name = normalize(filename)
    return name == "ped_skin" or name.startswith("ped_standard_skin")


def is_hair_shader(filename: str) -> bool:
    return "hair" in normalize(filename)


def is_eye_shader(filename: str) -> bool:
    return normalize(filename) in EYE_SHADERS


def _node(node_tree, kind: str, name: str, label: str = ""):
    n = node_tree.nodes.new(kind)
    n.name = PREFIX + name
    n.label = label
    return n


def _non_color(img_node):
    if img_node is not None and img_node.image is not None:
        img_node.image.colorspace_settings.is_data = True


# ---- normal maps: rebuild Z ---------------------------------------------------------------

def normal_group() -> bpy.types.ShaderNodeTree:
    """Node group: Color (X in R, Y in G, B unused) -> Color with B = encoded Z."""
    group = bpy.data.node_groups.get(NORMAL_GROUP_NAME)
    if group is not None:
        return group
    group = bpy.data.node_groups.new(NORMAL_GROUP_NAME, "ShaderNodeTree")
    group.interface.new_socket("Color", in_out="INPUT", socket_type="NodeSocketColor")
    group.interface.new_socket("Color", in_out="OUTPUT", socket_type="NodeSocketColor")
    nodes, links = group.nodes, group.links
    gin = nodes.new("NodeGroupInput")
    gout = nodes.new("NodeGroupOutput")
    sep = nodes.new("ShaderNodeSeparateColor")
    links.new(gin.outputs[0], sep.inputs["Color"])

    def math(op, a=None, b=None, va=None, vb=None):
        m = nodes.new("ShaderNodeMath")
        m.operation = op
        for i, (sock, val) in enumerate(((a, va), (b, vb))):
            if sock is not None:
                links.new(sock, m.inputs[i])
            elif val is not None:
                m.inputs[i].default_value = val
        return m.outputs[0]

    x = math("MULTIPLY_ADD", sep.outputs["Red"], None, None, 2.0)
    x.node.inputs[2].default_value = -1.0
    y = math("MULTIPLY_ADD", sep.outputs["Green"], None, None, 2.0)
    y.node.inputs[2].default_value = -1.0
    xx = math("MULTIPLY", x, x)
    yy = math("MULTIPLY", y, y)
    rest = math("SUBTRACT", None, math("ADD", xx, yy), 1.0)
    z = math("SQRT", math("MAXIMUM", rest, None, None, 0.0))
    b = math("MULTIPLY_ADD", z, None, None, 0.5)
    b.node.inputs[2].default_value = 0.5
    comb = nodes.new("ShaderNodeCombineColor")
    links.new(sep.outputs["Red"], comb.inputs["Red"])
    links.new(sep.outputs["Green"], comb.inputs["Green"])
    links.new(b, comb.inputs["Blue"])
    links.new(comb.outputs["Color"], gout.inputs[0])
    return group


def link_normal_rdr(b, bumptex):
    """Normal map with the green flip Sollumz always used plus the rebuilt Z."""
    from .shader_materials_SHARED import create_normal_invert_node

    node_tree, links = b.node_tree, b.node_tree.links
    curves = create_normal_invert_node(node_tree)
    group = node_tree.nodes.new("ShaderNodeGroup")
    group.node_tree = normal_group()
    group.name = PREFIX + "normal_z"
    normal_map = node_tree.nodes.new("ShaderNodeNormalMap")
    links.new(bumptex.outputs["Color"], curves.inputs["Color"])
    links.new(curves.outputs["Color"], group.inputs[0])
    links.new(group.outputs[0], normal_map.inputs["Color"])
    links.new(normal_map.outputs["Normal"], b.bsdf.inputs["Normal"])


# ---- material map (_ma) --------------------------------------------------------------------

def link_ped_ma(b, spectex):
    """Wire a ped shader's _ma map (see the module notes for the channels)."""
    node_tree, links, bsdf, filename = b.node_tree, b.node_tree.links, b.bsdf, b.filename
    skin, hair, eye = is_skin_shader(filename), is_hair_shader(filename), is_eye_shader(filename)

    sep = _node(node_tree, "ShaderNodeSeparateColor", "ma_split")
    links.new(spectex.outputs["Color"], sep.inputs["Color"])
    links.new(sep.outputs["Green"], bsdf.inputs["Roughness"])
    bsdf.inputs["Metallic"].default_value = 0.0
    if not (skin or hair or eye):
        _link_metal(node_tree, sep, bsdf)

    # ambient occlusion: 1 - strength * (1 - A)
    strength = AO_STRENGTH_SKIN if skin else AO_STRENGTH_OTHER
    ao = _node(node_tree, "ShaderNodeMath", "ao")
    ao.operation = "MULTIPLY_ADD"                       # A * s + (1 - s)
    links.new(spectex.outputs["Alpha"], ao.inputs[0])
    ao.inputs[1].default_value = strength
    ao.inputs[2].default_value = 1.0 - strength
    factor = ao.outputs[0]

    if skin:
        # cavity: 1 - 0.35 * (1 - R)
        cav = _node(node_tree, "ShaderNodeMath", "cavity")
        cav.operation = "MULTIPLY_ADD"
        links.new(sep.outputs["Red"], cav.inputs[0])
        cav.inputs[1].default_value = CAVITY_STRENGTH_SKIN
        cav.inputs[2].default_value = 1.0 - CAVITY_STRENGTH_SKIN
        both = _node(node_tree, "ShaderNodeMath", "ao_cavity")
        both.operation = "MULTIPLY"
        links.new(factor, both.inputs[0])
        links.new(cav.outputs[0], both.inputs[1])
        factor = both.outputs[0]
        for key, value in (("Subsurface Weight", SKIN_SSS["weight"]), ("Subsurface Radius", SKIN_SSS["radius"]),
                           ("Subsurface Scale", SKIN_SSS["scale"])):
            if key in bsdf.inputs:
                bsdf.inputs[key].default_value = value

    mix = _node(node_tree, "ShaderNodeMix", "ao_apply", "Ambient occlusion")
    mix.data_type = "RGBA"
    mix.blend_type = "MULTIPLY"
    mix.inputs[0].default_value = 1.0
    links.new(factor, mix.inputs[7])
    base = bsdf.inputs["Base Color"]
    if base.is_linked:
        src = base.links[0].from_socket
        links.remove(base.links[0])
        links.new(src, mix.inputs[6])
    else:
        mix.inputs[6].default_value = tuple(base.default_value)
    links.new(mix.outputs[2], base)


def _link_metal(node_tree, sep, bsdf):
    """Metallic = red of the _ma map, faded out where its blue marks fabric."""
    links = node_tree.links
    not_fabric = _node(node_tree, "ShaderNodeMath", "metal_not_fabric", "Not fabric")
    not_fabric.operation = "MULTIPLY_ADD"                 # 1 - B / cutoff, clamped
    not_fabric.use_clamp = True
    links.new(sep.outputs["Blue"], not_fabric.inputs[0])
    not_fabric.inputs[1].default_value = -1.0 / METAL_FABRIC_CUTOFF
    not_fabric.inputs[2].default_value = 1.0
    metal = _node(node_tree, "ShaderNodeMath", "metal", "Metal parts")
    metal.operation = "MULTIPLY"
    metal.use_clamp = True
    links.new(sep.outputs["Red"], metal.inputs[0])
    links.new(not_fabric.outputs[0], metal.inputs[1])
    links.new(metal.outputs[0], bsdf.inputs["Metallic"])


def setup_metal(material) -> bool:
    """Add the metal wiring to a ped material made by an older version. Returns True if added."""
    node_tree = material.node_tree
    filename = getattr(getattr(material, "shader_properties", None), "filename", "")
    if node_tree is None or not is_ped_shader(filename):
        return False
    if is_skin_shader(filename) or is_hair_shader(filename) or is_eye_shader(filename):
        return False
    sep = node_tree.nodes.get(PREFIX + "ma_split")
    bsdf = next((n for n in node_tree.nodes if n.bl_idname == "ShaderNodeBsdfPrincipled"), None)
    if sep is None or bsdf is None or node_tree.nodes.get(PREFIX + "metal") is not None:
        return False
    if bsdf.inputs["Metallic"].is_linked:
        return False                                      # the user wired their own
    _link_metal(node_tree, sep, bsdf)
    return True


def soften_hair_alpha(material) -> bool:
    """Hair cards: feed the albedo's alpha straight into the transparency mix.

    The generic cutout wiring tests alpha against 0.5, so a strand is either fully there or
    fully gone: the thin ends disappear and hair turns into hard-edged chunks. The game
    dithers hair by its alpha, and Blender's Dithered render method does the same once the
    test is out of the way. Returns True if the material was changed."""
    node_tree = material.node_tree
    if node_tree is None:
        return False
    changed = False
    for mix in [n for n in node_tree.nodes if n.bl_idname == "ShaderNodeMixShader"]:
        factor = mix.inputs[0]
        if not factor.is_linked:
            continue
        test = factor.links[0].from_node
        if test.bl_idname != "ShaderNodeMath" or test.operation != "GREATER_THAN" or not test.inputs[0].is_linked:
            continue
        alpha = test.inputs[0].links[0].from_socket
        if alpha.node.bl_idname != "ShaderNodeTexImage":
            continue
        node_tree.links.new(alpha, factor)
        node_tree.nodes.remove(test)
        changed = True
    return changed


def prepare_ped_images(material):
    """Map images are data, not colours (called once the textures are assigned)."""
    nt = material.node_tree
    for name in ("speculartex", "speculartex2", "bumptex"):
        _non_color(nt.nodes.get(name) if nt else None)


# ---- micro-detail atlas ---------------------------------------------------------------------

def _atlas_dir() -> str:
    from . import rdr_textures
    return os.path.join(rdr_textures.cache_dir(), "detail_atlas")


def _slice_path(name: str, index: int) -> str:
    return os.path.join(_atlas_dir(), f"{name}_s{index:02d}.dds")


_BLOCK_BYTES = {71: 8, 72: 8, 80: 8, 81: 8, 74: 16, 75: 16, 77: 16, 78: 16, 83: 16, 84: 16, 95: 16, 96: 16, 98: 16, 99: 16}
_LEGACY_FOURCC = {71: b"DXT1", 72: b"DXT1", 74: b"DXT3", 75: b"DXT3", 77: b"DXT5", 78: b"DXT5"}


def split_dds_array(path: str, name: str) -> int:
    """Write each slice of a DX10 texture-array .dds as its own .dds; returns the count."""
    with open(path, "rb") as f:
        data = f.read()
    if data[:4] != b"DDS " or data[84:88] != b"DX10":
        return 0
    height, width = struct.unpack("<II", data[12:20])
    mips = max(1, struct.unpack("<I", data[28:32])[0])
    dxgi, _dim, _misc, array_size, _misc2 = struct.unpack("<IIIII", data[128:148])
    block = _BLOCK_BYTES.get(dxgi)
    if block is None or array_size < 1:
        return 0
    sizes = []
    w, h = width, height
    for _ in range(mips):
        sizes.append(max(1, (w + 3) // 4) * max(1, (h + 3) // 4) * block)
        w, h = max(1, w // 2), max(1, h // 2)
    per_slice = sum(sizes)
    body = data[148:]
    if len(body) < per_slice * array_size:
        return 0
    os.makedirs(_atlas_dir(), exist_ok=True)
    fourcc = _LEGACY_FOURCC.get(dxgi)
    for i in range(array_size):
        chunk = body[i * per_slice:(i + 1) * per_slice]
        if fourcc is not None:
            header = bytearray(data[:128])
            header[84:88] = fourcc
            header[80:84] = struct.pack("<I", 0x4)          # DDPF_FOURCC
            out = bytes(header) + chunk
        else:
            header = bytearray(data[:148])
            header[140:144] = struct.pack("<I", 1)          # arraySize = 1
            out = bytes(header) + chunk
        with open(_slice_path(name, i), "wb") as f:
            f.write(out)
    return array_size


def atlas_available(fetch: bool = True) -> bool:
    """The detail atlas slices are in the cache (fetched and split if needed)."""
    from . import rdr_textures

    if all(os.path.isfile(_slice_path(n, 0)) for n in ATLAS_NAMES):
        return True
    cache = rdr_textures.cache_dir()
    missing = [n for n in ATLAS_NAMES if not os.path.isfile(os.path.join(cache, f"{n}.dds"))]
    if missing and fetch:
        rdr_textures.fetch_ytd_textures(ATLAS_YTD, list(ATLAS_NAMES))
    ok = True
    for n in ATLAS_NAMES:
        src = os.path.join(cache, f"{n}.dds")
        if not os.path.isfile(_slice_path(n, 0)):
            ok &= os.path.isfile(src) and split_dds_array(src, n) > 0
    return ok


def _slice_image(name: str, index: int, non_color: bool) -> Optional[bpy.types.Image]:
    path = _slice_path(name, index)
    if not os.path.isfile(path):
        return None
    image = bpy.data.images.load(path, check_existing=True)
    if non_color:
        image.colorspace_settings.is_data = True
    return image


def used_slices(mb_image, bank_start: int) -> list[int]:
    """Atlas slices a material's _mb map selects (green channel), most used first."""
    if mb_image is None or mb_image.size[0] == 0:
        return []
    px = np.empty(mb_image.size[0] * mb_image.size[1] * 4, dtype=np.float32)
    mb_image.pixels.foreach_get(px)
    green = px[1::4]
    if len(green) > 262144:
        green = green[:: len(green) // 262144]
    bins = np.clip(np.floor(green * DETAIL_SLICES_PER_BANK), 0, DETAIL_SLICES_PER_BANK - 1).astype(int)
    counts = np.bincount(bins, minlength=DETAIL_SLICES_PER_BANK) / len(bins)
    order = [int(i) for i in np.argsort(-counts) if counts[i] >= DETAIL_MIN_SHARE]
    return [bank_start + i for i in order[:DETAIL_MAX_SLICES]]


def has_micro_detail(material) -> bool:
    return bool(material and material.node_tree and material.node_tree.nodes.get(DETAIL_NODE_PREFIX + "apply"))


def remove_micro_detail(material):
    nt = material.node_tree if material else None
    if nt is None:
        return
    bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
    apply = nt.nodes.get(DETAIL_NODE_PREFIX + "apply")
    if bsdf is not None and apply is not None:
        src = apply.inputs[6].links[0].from_socket if apply.inputs[6].is_linked else None
        for link in list(apply.outputs[2].links):
            if src is not None:
                nt.links.new(src, link.to_socket)
    normal_out = nt.nodes.get(DETAIL_NODE_PREFIX + "normal_out")
    normal_src = nt.nodes.get(DETAIL_NODE_PREFIX + "normal_base")
    if bsdf is not None and normal_out is not None:
        base = normal_src.inputs[0].links[0].from_socket if normal_src and normal_src.inputs[0].is_linked else None
        for link in list(normal_out.outputs[0].links):
            nt.links.remove(link)
        if base is not None:
            nt.links.new(base, bsdf.inputs["Normal"])
    for n in [n for n in nt.nodes if n.name.startswith(DETAIL_NODE_PREFIX)]:
        nt.nodes.remove(n)


def setup_micro_detail(material, fetch: bool = True) -> bool:
    """Add the micro-detail preview to a ped material whose textures are assigned."""
    nt = material.node_tree if material else None
    filename = getattr(getattr(material, "shader_properties", None), "filename", "")
    if nt is None or not is_ped_shader(filename) or is_eye_shader(filename) or is_hair_shader(filename):
        return False
    mb = nt.nodes.get("speculartex2")
    settings = nt.nodes.get("detailsettings")
    bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
    if mb is None or mb.image is None or settings is None or bsdf is None:
        return False
    if not atlas_available(fetch):
        return False
    skin = is_skin_shader(filename)
    slices = used_slices(mb.image, DETAIL_SLICES_PER_BANK if skin else 0)
    if not slices:
        return False
    if has_micro_detail(material):
        remove_micro_detail(material)
    _non_color(mb)

    links = nt.links
    loc = bsdf.location

    def node(kind, name, x, y, label=""):
        n = nt.nodes.new(kind)
        n.name = DETAIL_NODE_PREFIX + name
        n.label = label
        n.location = (loc.x - 1400 + x, loc.y - 900 + y)
        return n

    from ..tools.meshhelper import get_uv_map_name

    mb_split = node("ShaderNodeSeparateColor", "mb_split", 0, 0, "_mb channels")
    links.new(mb.outputs["Color"], mb_split.inputs["Color"])
    sel = node("ShaderNodeMath", "slice", 200, 0, "Slice (G x 16)")
    sel.operation = "MULTIPLY"
    links.new(mb_split.outputs["Green"], sel.inputs[0])
    sel.inputs[1].default_value = DETAIL_SLICES_PER_BANK
    sel_floor = node("ShaderNodeMath", "slice_floor", 360, 0)
    sel_floor.operation = "FLOOR"
    links.new(sel.outputs[0], sel_floor.inputs[0])

    uv = node("ShaderNodeUVMap", "uv", 0, -300)
    uv.uv_map = get_uv_map_name(0)
    scale = node("ShaderNodeCombineXYZ", "tiling", 0, -450, "Tiling (detailsettings Z, W)")
    links.new(settings.outputs["Z"], scale.inputs["X"])
    links.new(settings.outputs["W"] if "W" in settings.outputs else settings.outputs["Z"], scale.inputs["Y"])
    scale.inputs["Z"].default_value = 1.0
    mapping = node("ShaderNodeMapping", "mapping", 200, -300)
    links.new(uv.outputs["UV"], mapping.inputs["Vector"])
    links.new(scale.outputs["Vector"], mapping.inputs["Scale"])

    bank = DETAIL_SLICES_PER_BANK if skin else 0
    diffuse = None
    normal = None
    for i, s in enumerate(slices):
        y = -150 * i
        mask = node("ShaderNodeMath", f"mask{s}", 560, y)
        mask.operation = "COMPARE"
        links.new(sel_floor.outputs[0], mask.inputs[0])
        mask.inputs[1].default_value = float(s - bank)
        mask.inputs[2].default_value = 0.5
        for kind in ("d", "n"):
            img = _slice_image(f"ped_detail_atlas_{kind}", s, non_color=(kind == "n"))
            if img is None:
                continue
            tex = node("ShaderNodeTexImage", f"{kind}{s}", 760 + (0 if kind == "d" else 300), y,
                       f"Detail {'colour' if kind == 'd' else 'normal'} slice {s}")
            tex.image = img
            tex.interpolation = "Linear"
            links.new(mapping.outputs["Vector"], tex.inputs["Vector"])
            prev = diffuse if kind == "d" else normal
            if prev is None:
                neutral = (DETAIL_DIFFUSE_NEUTRAL,) * 3 + (1.0,) if kind == "d" else (0.5, 0.5, 1.0, 1.0)
                pick = node("ShaderNodeMix", f"{kind}pick{s}", 1100 + (0 if kind == "d" else 300), y)
                pick.data_type = "RGBA"
                pick.inputs[6].default_value = neutral
            else:
                pick = node("ShaderNodeMix", f"{kind}pick{s}", 1100 + (0 if kind == "d" else 300), y)
                pick.data_type = "RGBA"
                links.new(prev, pick.inputs[6])
            links.new(mask.outputs[0], pick.inputs[0])
            links.new(tex.outputs["Color"], pick.inputs[7])
            if kind == "d":
                diffuse = pick.outputs[2]
            else:
                normal = pick.outputs[2]

    strength = mb_split.outputs["Red"]

    if diffuse is not None:
        # darken where the detail colour is below neutral grey, scaled by _mb red
        d_split = node("ShaderNodeSeparateColor", "d_split", 1500, 200)
        links.new(diffuse, d_split.inputs["Color"])
        delta = node("ShaderNodeMath", "d_delta", 1660, 200)
        delta.operation = "SUBTRACT"
        delta.use_clamp = True
        delta.inputs[0].default_value = DETAIL_DIFFUSE_NEUTRAL
        links.new(d_split.outputs["Red"], delta.inputs[1])
        amount = node("ShaderNodeMath", "d_amount", 1820, 200)
        amount.operation = "MULTIPLY"
        amount.use_clamp = True
        links.new(delta.outputs[0], amount.inputs[0])
        links.new(strength, amount.inputs[1])
        keep = node("ShaderNodeMath", "d_keep", 1980, 200)
        keep.operation = "SUBTRACT"
        keep.inputs[0].default_value = 1.0
        links.new(amount.outputs[0], keep.inputs[1])
        apply = node("ShaderNodeMix", "apply", 2140, 200, "Micro-detail")
        apply.data_type = "RGBA"
        apply.blend_type = "MULTIPLY"
        apply.inputs[0].default_value = 1.0
        links.new(keep.outputs[0], apply.inputs[7])
        base = bsdf.inputs["Base Color"]
        if base.is_linked:
            src = base.links[0].from_socket
            links.remove(base.links[0])
            links.new(src, apply.inputs[6])
        else:
            apply.inputs[6].default_value = tuple(base.default_value)
        links.new(apply.outputs[2], base)

    if normal is not None:
        # detail normal added on top of the base normal, scaled by _mb red
        curves_src = nt.nodes.new("ShaderNodeRGBCurve")
        curves_src.name = DETAIL_NODE_PREFIX + "n_flip"
        curves_src.location = (loc.x - 1400 + 1500, loc.y - 900 - 200)
        g = curves_src.mapping.curves[1]
        g.points[0].location = (0, 1)
        g.points[1].location = (1, 0)
        links.new(normal, curves_src.inputs["Color"])
        z = node("ShaderNodeGroup", "n_z", 1660, -200)
        z.node_tree = normal_group()
        links.new(curves_src.outputs["Color"], z.inputs[0])
        nmap = node("ShaderNodeNormalMap", "n_map", 1820, -200)
        links.new(z.outputs[0], nmap.inputs["Color"])
        geo = node("ShaderNodeNewGeometry", "n_geo", 1820, -400)
        delta = node("ShaderNodeVectorMath", "n_delta", 1980, -200)
        delta.operation = "SUBTRACT"
        links.new(nmap.outputs["Normal"], delta.inputs[0])
        links.new(geo.outputs["Normal"], delta.inputs[1])
        amount = node("ShaderNodeMath", "n_amount", 1980, -400)
        amount.operation = "MULTIPLY"
        links.new(strength, amount.inputs[0])
        amount.inputs[1].default_value = DETAIL_NORMAL_SCALE_SKIN if skin else DETAIL_NORMAL_SCALE_OTHER
        scaled = node("ShaderNodeVectorMath", "n_scaled", 2140, -200)
        scaled.operation = "SCALE"
        links.new(delta.outputs["Vector"], scaled.inputs[0])
        links.new(amount.outputs[0], scaled.inputs["Scale"])
        base_n = node("ShaderNodeVectorMath", "normal_base", 2140, -400, "Base normal")
        base_n.operation = "ADD"                     # base + nothing: a socket to hold the base normal
        if bsdf.inputs["Normal"].is_linked:
            links.new(bsdf.inputs["Normal"].links[0].from_socket, base_n.inputs[0])
        else:
            links.new(geo.outputs["Normal"], base_n.inputs[0])
        total = node("ShaderNodeVectorMath", "n_total", 2300, -200)
        total.operation = "ADD"
        links.new(base_n.outputs["Vector"], total.inputs[0])
        links.new(scaled.outputs["Vector"], total.inputs[1])
        out = node("ShaderNodeVectorMath", "normal_out", 2460, -200, "Normal with micro-detail")
        out.operation = "NORMALIZE"
        links.new(total.outputs["Vector"], out.inputs[0])
        links.new(out.outputs["Vector"], bsdf.inputs["Normal"])
    return True


def setup_on_import(material):
    """Called by the importer once a material's textures are assigned."""
    from ..sollumz_preferences import get_import_settings

    filename = getattr(getattr(material, "shader_properties", None), "filename", "")
    if not is_ped_shader(filename):
        return
    prepare_ped_images(material)
    settings = get_import_settings()
    if getattr(settings, "rdr_micro_detail", True) and getattr(settings, "rdr_auto_textures", True):
        try:
            setup_micro_detail(material)
        except Exception as e:
            logger.warning(f"Micro-detail preview on '{material.name}' failed: {e}")

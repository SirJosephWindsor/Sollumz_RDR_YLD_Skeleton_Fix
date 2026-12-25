"""Load a whole RDR2 outfit from a ped's YMT: every drawable it lists, on one skeleton, with the
outfit's textures and tint colours, and its face and body slider values.

Each drawable is taken from the mod the YMT is in (the folder with install.xml, or the YMT's
own folder) when it has it, otherwise from the game through CodeX or OpenRDR2. Game files are
found with rdr_data/rdr_drawables.json.xz (built by
Sollumz Test Files/_harness/_build_drawable_index.py): most drawables have a .ydd of their own
name, the rest sit inside a merged one.

The outfit's textures are shown on the imported materials, but each image node remembers the
name the drawable's file had, and export writes that (ydr/properties.py get_texture_name).
"""

import hashlib
import json
import lzma
import os
import re
import shutil
import tempfile
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Optional
from xml.sax.saxutils import quoteattr

import bpy
from bpy.props import BoolProperty, EnumProperty, PointerProperty, StringProperty
from bpy.types import Operator, Panel, PropertyGroup

from .. import logger
from ..cwxml.drawable import YDD, YDR
from ..ydr import rdr_textures

INDEX_FILE = os.path.join(rdr_textures.DATA_DIR, "rdr_drawables.json.xz")

# Shader texture parameter -> which of the outfit's textures goes there, and the letter the
# game adds to the material's name for the two material maps.
TEXTURE_SLOTS = {"diffusetex": ("albedo", ""), "bumptex": ("normal", ""),
                 "speculartex": ("material", "a"), "speculartex2": ("material", "b")}

OUTFIT_PROP = "sz_rdr_outfit"


def joaat(text: str) -> int:
    h = 0
    for ch in text.lower().encode("utf-8"):
        h = (h + ch) & 0xFFFFFFFF
        h = (h + (h << 10)) & 0xFFFFFFFF
        h ^= h >> 6
    h = (h + (h << 3)) & 0xFFFFFFFF
    h ^= h >> 11
    h = (h + (h << 15)) & 0xFFFFFFFF
    return h


def _key(text: str) -> int:
    """The hash a name stands for: "hash_1a2b3c4d" and "0x1A2B3C4D" are already one."""
    t = text.strip().lower()
    m = re.fullmatch(r"(?:hash_|0x)([0-9a-f]{1,8})", t)
    return int(m.group(1), 16) if m else joaat(t)


def _is_hash(text: str) -> bool:
    return re.fullmatch(r"(?:hash_|0x)[0-9a-f]{1,8}", text.strip().lower()) is not None


# ---- the YMT ---------------------------------------------------------------------------

@dataclass
class Part:
    category: str = ""
    drawable: str = ""
    albedo: str = ""
    normal: str = ""
    material: str = ""
    palette: str = ""
    tints: tuple = (0, 0, 0)


@dataclass
class Outfit:
    label: str
    parts: list
    values: dict = field(default_factory=dict)     # slider id -> value
    expression_index: int = -1                     # among the outfits that have slider values


def _clean_xml(text: str) -> str:
    """Make a game-style or hand-edited YMT readable: comments such as <!--- Boots ---> are not
    legal XML, and neither is a tag named by its hash."""
    text = text.lstrip("\ufeff \t\r\n")
    text = re.sub(r"<\?xml[^>]*\?>", "", text)
    text = re.sub(r"<!--(.*?)-->", lambda m: "<szc t=%s/>" % quoteattr(" ".join(m.group(1).strip(" -\t\r\n").split())),
                  text, flags=re.S)
    return re.sub(r"<(/?)(0x[0-9A-Fa-f]+)", r"<\1h_\2", text).strip()


def _comment(element) -> str:
    """The comment written at the top of an <Item>."""
    for child in element:
        return child.get("t", "") if child.tag == "szc" else ""
    return ""


def _value(item, tag: str) -> str:
    node = item.find(tag)
    if node is None:
        return ""
    return (node.get("value") or node.text or "").strip()


def parse_outfits(text: str) -> list[Outfit]:
    """Every outfit of a ped's YMT (XML form). Raises ValueError when it is not one."""
    try:
        root = ET.fromstring(_clean_xml(text))
    except ET.ParseError as e:
        raise ValueError(f"not readable as XML ({e})")
    outfits_node = root if root.tag == "outfits" else root.find(".//outfits")
    if outfits_node is None:
        raise ValueError("it has no <outfits>: pick a ped's outfit YMT")

    out: list[Outfit] = []
    with_values = 0
    pending = ""
    for item in outfits_node:
        if item.tag == "szc":              # a comment before the <Item> names it too
            pending = item.get("t", "")
            continue
        if item.tag != "Item":
            continue
        name = _value(item, "name")
        title = _comment(item) or pending
        pending = ""
        number = len(out) + 1
        label = title or (name if name and not _is_hash(name) else f"Outfit {number}")

        parts = []
        assets = item.find("explicitAssets")
        for asset in assets.findall("Item") if assets is not None else []:
            tints = []
            for i in range(3):
                try:
                    tints.append(int(float(_value(asset, f"tint{i}") or 0)))
                except ValueError:
                    tints.append(0)
            part = Part(_comment(asset), _value(asset, "drawable"), _value(asset, "albedo"),
                        _value(asset, "normal"), _value(asset, "material"), _value(asset, "palette"), tuple(tints))
            if part.drawable and _key(part.drawable) != 0:
                parts.append(part)

        values = {}
        expressions = item.find("expressions")
        for e in expressions.findall("Item") if expressions is not None else []:
            try:
                values[int(_value(e, "id")) & 0xFFFF] = float(_value(e, "value"))
            except ValueError:
                pass
        outfit = Outfit(label, parts, values)
        if values:
            outfit.expression_index = with_values
            with_values += 1
        out.append(outfit)
    return out


_YMT_CACHE: dict = {}     # path -> (modified time, outfits, the XML it was read from)


def read_ymt(path: str) -> tuple[list, str]:
    """(outfits, path of the XML) for a YMT, XML or the game's binary form. Raises ValueError."""
    path = os.path.abspath(bpy.path.abspath(path))
    try:
        mtime = os.path.getmtime(path)
        with open(path, "rb") as f:
            data = f.read()
    except OSError as e:
        raise ValueError(f"cannot read it ({e})")
    cached = _YMT_CACHE.get(path)
    if cached is not None and cached[0] == mtime and os.path.isfile(cached[2]):
        return cached[1], cached[2]
    source = path
    if not data.lstrip(b"\xef\xbb\xbf \t\r\n").startswith(b"<"):
        source = convert_loose([path]).get(path)
        if source is None:
            raise ValueError("it is a binary YMT and neither CodeX nor OpenRDR2 could convert it")
        with open(source, "rb") as f:
            data = f.read()
    outfits = parse_outfits(data.decode("utf-8-sig", errors="replace"))
    _YMT_CACHE[path] = (mtime, outfits, source)
    return outfits, source


# ---- files -----------------------------------------------------------------------------

def work_dir() -> str:
    return os.path.join(rdr_textures.cache_dir(), "outfit")


def mod_root(ymt_path: str) -> str:
    """The mod the YMT belongs to: the nearest folder up with an install.xml."""
    folder = os.path.dirname(os.path.abspath(ymt_path))
    probe = folder
    for _ in range(6):
        if os.path.isfile(os.path.join(probe, "install.xml")):
            return probe
        parent = os.path.dirname(probe)
        if parent == probe:
            break
        probe = parent
    return folder


class ModFiles:
    """What the mod folder ships, by lower-case name without extensions."""

    def __init__(self, root: str = ""):
        self.root = root
        self.models: dict[str, str] = {}
        self.ylds: dict[str, str] = {}
        self.ytds: list[str] = []
        self.dds: dict[str, str] = {}
        count = 0
        for folder, dirs, files in os.walk(root) if root else ():
            dirs.sort()
            for name in sorted(files):
                count += 1
                lower = name.lower()
                stem = lower.split(".")[0]
                path = os.path.join(folder, name)
                if lower.endswith((".ydd", ".ydr", ".ydd.xml", ".ydr.xml")):
                    # XML next to the binary one is what is being worked on
                    if stem not in self.models or lower.endswith(".xml"):
                        self.models[stem] = path
                elif lower.endswith((".yld", ".yld.xml")):
                    if stem not in self.ylds or lower.endswith(".xml"):
                        self.ylds[stem] = path
                elif lower.endswith(".ytd"):
                    self.ytds.append(path)
                elif lower.endswith(".dds"):
                    self.dds.setdefault(lower[:-4], path)
            if count > 20000:          # a folder picked far too high up
                break
        self.model_keys = {_key(stem): stem for stem in self.models}


def _stamp(path: str) -> str:
    st = os.stat(path)
    return hashlib.md5(f"{path.lower()}|{st.st_mtime_ns}|{st.st_size}".encode("utf-8")).hexdigest()[:12]


def convert_loose(paths: list[str]) -> dict[str, str]:
    """{loose game file: its XML}, converted once and kept in the cache."""
    from ..ydr.rdr_game_files import run_loose

    result, todo = {}, []
    for path in paths:
        if path.lower().endswith(".xml"):
            result[path] = path
            continue
        folder = os.path.join(work_dir(), "mod_" + _stamp(path))
        done = os.path.join(folder, os.path.basename(path).lower() + ".xml")
        if os.path.isfile(done):
            result[path] = done
        else:
            todo.append((path, folder))
    if todo:
        with tempfile.TemporaryDirectory(prefix="sz_rdr_loose_") as temp:
            made = run_loose(temp, [p for p, _ in todo])
            for path, folder in todo:
                xml = made.get(path)
                if xml is None:
                    logger.warning(f"Could not convert '{os.path.basename(path)}' from the mod folder")
                    continue
                # The XML and the textures folder beside it move together.
                os.makedirs(os.path.dirname(folder), exist_ok=True)
                _move_tree(os.path.dirname(xml), folder)
                done = os.path.join(folder, os.path.basename(path).lower() + ".xml")
                moved = os.path.join(folder, os.path.basename(xml))
                if moved.lower() != done.lower() and os.path.isfile(moved):
                    os.replace(moved, done)
                result[path] = done
    return result


def _move_tree(source: str, target: str):
    import shutil
    shutil.rmtree(target, ignore_errors=True)
    shutil.copytree(source, target)


@lru_cache(maxsize=1)
def _index() -> dict:
    with lzma.open(INDEX_FILE, "rt", encoding="utf-8") as f:
        data = json.load(f)
    data["keys"] = {joaat(name): name for name in data["ydds"]}
    return data


def game_dictionary(drawable: str) -> Optional[tuple[str, str]]:
    """(dictionary name, its archive path) holding the drawable, newest copy."""
    if not os.path.isfile(INDEX_FILE):
        return None
    index = _index()
    key = _key(drawable)
    name = index["keys"].get(key) or index["held"].get("%08x" % key)
    if name is None:
        return None
    return name, index["ydds"][name][-1]


def fetch_game_files(paths: list[str]) -> dict[str, str]:
    """{archive path: its XML in the cache}."""
    from ..ydr.rdr_game_files import ready_for_fetch, run_files

    result, todo = {}, []
    for path in dict.fromkeys(paths):
        folder = os.path.join(work_dir(), "game_" + hashlib.md5(path.lower().encode("utf-8")).hexdigest()[:12])
        done = os.path.join(folder, path.rsplit("\\", 1)[-1] + ".xml")
        if os.path.isfile(done):
            result[path] = done
        else:
            todo.append((path, folder, done))
    if todo and ready_for_fetch():
        with tempfile.TemporaryDirectory(prefix="sz_rdr_outfit_") as temp:
            made = {}
            for line in run_files(temp, [p for p, _, _ in todo]).splitlines():
                if line.startswith("OK ") and "\t" in line:
                    path, xml = line[3:].split("\t", 1)
                    made[path.lower()] = xml
                elif line.startswith(("FAIL", "ERROR")):
                    logger.warning(f"Outfit: {line}")
            for path, folder, done in todo:
                xml = made.get(path.lower())
                if xml is None:
                    continue
                _move_tree(os.path.dirname(xml), folder)
                moved = os.path.join(folder, os.path.basename(xml))
                if moved.lower() != done.lower():
                    os.replace(moved, done)
                result[path] = done
    return result


def mod_textures(mod: ModFiles) -> dict[str, str]:
    """{texture name: .dds} of the mod's texture dictionaries and loose .dds files."""
    found = dict(mod.dds)
    for ytd, xml in convert_loose(mod.ytds).items():
        folder = os.path.join(os.path.dirname(xml), os.path.basename(xml).split(".")[0])
        for where in (folder, os.path.dirname(xml)):
            if os.path.isdir(where):
                for name in os.listdir(where):
                    if name.lower().endswith(".dds"):
                        found.setdefault(name[:-4].lower(), os.path.join(where, name))
    return found


# ---- loading ---------------------------------------------------------------------------

@dataclass
class Result:
    armature: object = None
    loaded: list = field(default_factory=list)         # drawable names
    not_found: list = field(default_factory=list)      # "category: drawable"
    missing_textures: list = field(default_factory=list)
    folders: dict = field(default_factory=dict)     # {drawable name: where its own textures are}
    sliders: str = ""
    skeleton: str = ""


def _describe(part: Part) -> str:
    return f"{part.category}: {part.drawable}" if part.category else part.drawable


def _pick_drawables(xml_path: str, drawable: str, parsed: dict) -> list:
    """The drawable(s) a part is, out of a dictionary or single drawable XML."""
    if xml_path not in parsed:
        if xml_path.lower().endswith(".ydr.xml"):
            parsed[xml_path] = [YDR.from_xml_file(xml_path)]
        else:
            parsed[xml_path] = list(YDD.from_xml_file(xml_path).drawables)
    drawables = parsed[xml_path]
    key = _key(drawable)
    for d in drawables:
        if d.hash and _key(str(d.hash)) == key:
            return [d]
    # A mod file under the drawable's name is that drawable, whatever it is called inside.
    if os.path.basename(xml_path).lower().split(".")[0] == drawable.lower() and drawables:
        return drawables[:1]
    return []


def _collect(outfit: Outfit, mod: ModFiles, result: Result) -> list[tuple]:
    """[(part, name, drawable xml)] for the parts that could be read."""
    sources = []       # (part, name, mod file or None, game archive path or None)
    for part in outfit.parts:
        key = _key(part.drawable)
        name = mod.model_keys.get(key)
        if name is not None:
            sources.append((part, name, mod.models[name], None))
            continue
        found = game_dictionary(part.drawable)
        if found is None:
            result.not_found.append(_describe(part))
            continue
        name = part.drawable.lower()
        if _is_hash(name):
            name = found[0] if _key(found[0]) == key else "hash_%08x" % key
        sources.append((part, name, None, found[1]))

    mod_xml = convert_loose([s[2] for s in sources if s[2]])
    game_xml = fetch_game_files([s[3] for s in sources if s[3]])

    out, parsed, used = [], {}, set()
    for part, name, mod_file, game_path in sources:
        xml = mod_xml.get(mod_file) if mod_file else game_xml.get(game_path)
        picked = []
        if xml is not None:
            try:
                picked = _pick_drawables(xml, name, parsed)
            except Exception as e:
                logger.warning(f"Outfit: could not read '{os.path.basename(xml)}': {e}")
        if not picked:
            result.not_found.append(_describe(part))
            continue
        for drawable in picked:
            if name in used:
                continue
            used.add(name)
            drawable.hash = name
            result.folders[name] = xml[:-8]
            out.append((part, name, drawable))
    return out


def _bring_own_textures(entries: list, folders: dict, target: str):
    """Textures stored inside a drawable (a fur coat's noise) are extracted beside the file it
    came from, but the outfit is imported from its own folder: copy them there. Without the file
    the material is left with no name for them, and export would write none."""
    for _, name, drawable in entries:
        dictionary = getattr(drawable.shader_group, "texture_dictionary", None)
        for texture in getattr(dictionary, "textures", None) or []:
            source = os.path.join(folders.get(name, ""), f"{texture.name}.dds")
            if os.path.isfile(source):
                os.makedirs(target, exist_ok=True)
                shutil.copyfile(source, os.path.join(target, f"{texture.name}.dds"))


def _outfit_cloth(entries: list, mod: ModFiles, settings, renamed: dict):
    """The cloth of the items: the mod's .yld first, then the game's.

    renamed takes {drawable name: cloth} for a mod .yld that sits under the drawable's name
    but whose only item is still called after the item it was copied from."""
    from ..cwxml.cloth import YLD, RDR2ClothDictionary
    from .rdr_game_cloth import find_game_cloth

    cloth = None
    matched = set()
    mine = {name: mod.ylds[name] for _, name, _ in entries if name in mod.ylds}
    for name, xml in ((n, convert_loose([p]).get(p)) for n, p in mine.items()):
        if xml is None:
            continue
        try:
            items = YLD.from_xml_file(xml)
        except Exception as e:
            logger.warning(f"Outfit: could not read the cloth of '{name}': {e}")
            continue
        if not isinstance(items, RDR2ClothDictionary):
            continue
        cloth = cloth if cloth is not None else RDR2ClothDictionary()
        found = list(items)
        if len(found) == 1 and (found[0].name or "").lower() != name:
            renamed[name] = found[0]
        for item in items:
            item._yld_source_path = xml
            cloth.append(item)
            matched.add((item.name or "").lower())
    if getattr(settings, "rdr_game_cloth", True):
        game = find_game_cloth([d for _, _, d in entries], matched)
        if game:
            cloth = cloth if cloth is not None else RDR2ClothDictionary()
            for item in game:
                cloth.append(item)
    return cloth


def _texture_name(value: str, known) -> str:
    """A texture's name from the YMT's value, which may be a hash."""
    value = value.strip().lower()
    if not value or not _is_hash(value):
        return value
    key = _key(value)
    if key == 0:
        return ""
    for name in known:
        if joaat(name) == key:
            return name
    return value


def _candidates(part: Part, slot: str, letter: str) -> list[str]:
    name = getattr(part, slot).strip().lower()
    if not name:
        return []
    if not letter:
        return [name]
    if name.endswith(("_ma", "_mb")):
        return [name[:-1] + letter]
    if name.endswith("_m"):
        return [name + letter]
    return [name + "_m" + letter, name]


class _Textures:
    """Where the outfit's textures are: the mod first, then the cache of game textures."""

    def __init__(self, mod: ModFiles):
        self.mod = mod_textures(mod)
        try:
            index = rdr_textures._index()
            self.game = index["tex"]
            self.palettes = [p.lower() for p in index.get("palettes", [])]
        except (OSError, KeyError, ValueError):
            self.game, self.palettes = {}, []
        self._known = None

    def name(self, value: str) -> str:
        if _is_hash(value) and self._known is None:
            self._known = list(self.mod) + list(self.game) + self.palettes
        return _texture_name(value, self._known or [])

    def resolve(self, part: Part) -> Part:
        return Part(part.category, part.drawable, self.name(part.albedo), self.name(part.normal),
                    self.name(part.material), self.name(part.palette), part.tints)

    def find(self, name: str) -> Optional[str]:
        from ..ydr.ydrimport import lookup_texture_file
        if name in self.mod:
            return self.mod[name]
        # The cache is named here: outside an import the current game is not RDR2, and
        # lookup_texture_file only looks in the cache while it is.
        path = lookup_texture_file(name, Path(rdr_textures.cache_dir()))
        return str(path) if path else None

    def fetch(self, parts: list[Part], drawable_names: list[str]):
        wanted = set()
        for part in parts:
            for slot, letter in TEXTURE_SLOTS.values():
                names = _candidates(part, slot, letter)
                wanted.update(n for n in names if n in self.game)
            if part.palette:
                wanted.add(part.palette)
        rdr_textures.fetch_missing_textures(wanted, drawable_names, lambda t: self.find(t.lower()) is not None)


def _drawable_materials(drawable_obj) -> list:
    from ..sollumz_helper import get_sollumz_materials
    return get_sollumz_materials(drawable_obj)


def _set_texture(node, path: str, raw: bool):
    """Show the file on the node, keeping the name export writes."""
    original = node.sollumz_texture_name
    image = bpy.data.images.load(path, check_existing=True)
    if raw:
        image.colorspace_settings.is_data = True
        image.alpha_mode = "CHANNEL_PACKED"
    shown = os.path.splitext(os.path.basename(path))[0]
    node.image = image
    if shown.lower() == original.lower():
        for prop in ("sz_outfit_image", "sz_outfit_original"):
            if prop in node:
                del node[prop]
        return
    node["sz_outfit_original"] = original
    node["sz_outfit_image"] = shown


def _dress(drawable_obj, part: Part, textures: _Textures, tints: bool, result: Result):
    from ..ydr import rdr_tint

    for material in _drawable_materials(drawable_obj):
        nodes = material.node_tree.nodes
        had_preview = rdr_tint.has_preview(material)
        if had_preview:
            rdr_tint.remove_preview(material)
        for node_name, (slot, letter) in TEXTURE_SLOTS.items():
            node = nodes.get(node_name)
            candidates = _candidates(part, slot, letter)
            if not isinstance(node, bpy.types.ShaderNodeTexImage) or not candidates:
                continue
            if node.texture_properties.embedded:
                continue
            path = next((p for p in (textures.find(c) for c in candidates) if p), None)
            if path is None:
                result.missing_textures.append(candidates[0])
                continue
            _set_texture(node, path, raw=slot != "albedo")
        # Outfits name a palette for almost everything, the head included, but the game only
        # tints tint-mask albedos: skin with all-zero tints keeps its own colours.
        tinted = part.palette and (any(part.tints) or rdr_tint.tint_defaults(part.albedo) is not None)
        skin = "skin" in material.shader_properties.name.lower()
        if tints and tinted and not skin and nodes.get("diffusetex") is not None:
            if rdr_tint.palette_image(part.palette) is None:
                result.missing_textures.append(part.palette)
            else:
                try:
                    rdr_tint.build_preview(material, part.palette, part.tints, enabled=True)
                except Exception as e:
                    logger.warning(f"Outfit: could not tint '{material.name}': {e}")


def load(context, ymt_path: str, number: int, skeleton: str = "AUTO", sliders: bool = True,
         tints: bool = True, fit: bool = True) -> Result:
    """Import outfit <number> of the YMT. Raises ValueError with a message for the user."""
    ymt_path = os.path.abspath(bpy.path.abspath(ymt_path))
    outfits, ymt_xml = read_ymt(ymt_path)
    if not (0 <= number < len(outfits)):
        raise ValueError("that outfit is not in the YMT any more")
    outfit = outfits[number]
    if not outfit.parts:
        raise ValueError("this outfit lists no drawables under <explicitAssets>")

    ped = os.path.basename(ymt_path).split(".")[0].lower()
    result = load_parts(context, ped, outfit, ModFiles(mod_root(ymt_path)), skeleton, tints)
    if sliders and outfit.values:
        from ..ydr.rdr_expressions_ui import setup_from_ymt
        result.sliders = setup_from_ymt(result.armature, ymt_xml, outfit.expression_index)
    if fit and result.armature is not None:
        from ..ydr import rdr_fit_ui
        result.armature.sz_rdr_fit.on = True
        try:
            rdr_fit_ui.refit(result.armature)
        except (OSError, KeyError, ValueError) as e:
            logger.warning(f"Outfit: could not fit it like in game: {e}")
    return result


def default_part(name: str) -> Part:
    """A drawable with the textures the game's outfits give it most often."""
    part = Part(drawable=name)
    try:
        found = rdr_textures._index()["outfit"].get(name.lower())
    except (OSError, KeyError, ValueError):
        found = None
    if found:
        values = list(found) + [""] * 7
        part.albedo, part.normal, part.material, part.palette = values[:4]
        part.tints = tuple(int(float(v or 0)) for v in values[4:7])
    return part


def load_parts(context, ped: str, outfit: Outfit, mod: Optional[ModFiles], skeleton: str = "AUTO",
               tints: bool = True) -> Result:
    """Put the outfit's drawables on one skeleton. mod: files that stand in for the game's."""
    from ..cwxml.drawable import RDR2DrawableDictionary
    from ..sollumz_preferences import get_import_settings
    from ..sollumz_properties import SollumType, SollumzGame, set_import_export_current_game
    from . import rdr_skeleton_library as library
    from .yddimport import RDR_create_ydd_obj_ext_skel, _rdr2_cloth_vertex_weights_from_sim

    set_import_export_current_game(SollumzGame.RDR)
    settings = get_import_settings()
    result = Result()
    mod = mod if mod is not None else ModFiles()
    number = 0
    entries = _collect(outfit, mod, result)
    if not entries:
        raise ValueError(f"none of the {len(outfit.parts)} drawables could be read. Set the CodeX or OpenRDR2 "
                         f"folder in the Sollumz import settings so they can be taken from the game.")

    drawables = [d for _, _, d in entries]
    names = [name for _, name, _ in entries]
    textures = _Textures(mod)
    parts = {name: textures.resolve(part) for part, name, _ in entries}

    os.makedirs(work_dir(), exist_ok=True)
    fake = os.path.join(work_dir(), f"{ped}_outfit{number}.ydd.xml")
    rdr_textures.prefetch_for_import(fake, drawables)
    _bring_own_textures(entries, result.folders, fake[:-8])
    textures.fetch(list(parts.values()), names)

    if skeleton == "AUTO":
        try:
            required = library.drawable_required_tags(drawables)
        except Exception:
            required = set()
        skeleton, why = library.choose_builtin_skeleton(ped, names, required)
        if skeleton is None:
            raise ValueError("no built-in skeleton fits these drawables; pick one under Skeleton")
        logger.info(f"Outfit: using {skeleton} ({why})")
    fragment = library.load_skeleton_fragment(skeleton)
    if fragment is None:
        raise ValueError(f"the built-in skeleton {skeleton} could not be loaded")
    result.skeleton = skeleton

    ydd = RDR2DrawableDictionary()
    for drawable in drawables:
        ydd.drawables.append(drawable)
    renamed_cloth = {}
    cloth = _outfit_cloth(entries, mod, settings, renamed_cloth)
    before = set(bpy.data.objects)
    armature = RDR_create_ydd_obj_ext_skel(ydd, fake, fragment, cloth)
    result.armature = armature
    armature[OUTFIT_PROP] = f"{outfit.label}"

    for obj in [o for o in bpy.data.objects if o not in before and o.sollum_type == SollumType.DRAWABLE]:
        name = obj.name.lower()
        part = parts.get(name) or parts.get(re.sub(r"\.\d{3}$", "", name))
        if part is None:
            continue
        result.loaded.append(name)
        own = renamed_cloth.get(name) or renamed_cloth.get(re.sub(r"\.\d{3}$", "", name))
        if own is not None:
            # for posing only: the cloth binding read at import is still what gets exported
            _rdr2_cloth_vertex_weights_from_sim(obj, own, armature)
        _dress(obj, part, textures, tints, result)
    result.missing_textures = sorted(set(result.missing_textures))

    if getattr(settings, "rdr_show_weapon_placements", False):
        from ..ydr.rdr_weapon_bones import show_on_new_armatures
        show_on_new_armatures({o.name for o in before if o.type == "ARMATURE"})

    # the drawables' own skeletons, kept for reference, would pile up over the outfit's
    for obj in bpy.data.objects:
        if obj not in before and obj.type == "ARMATURE" and obj is not armature and not obj.children:
            obj.hide_set(True)

    for obj in context.selected_objects:
        obj.select_set(False)
    armature.select_set(True)
    context.view_layer.objects.active = armature
    return result


# ---- UI --------------------------------------------------------------------------------

_ENUM_ITEMS: list = []      # Blender needs the dynamic enum's strings kept alive
_REPORT: list = []          # lines of the last load, for the panel


def _outfit_items(self, context):
    global _ENUM_ITEMS
    items = []
    if self.ymt_path:
        try:
            outfits, _ = read_ymt(self.ymt_path)
            items = [(str(i), o.label, f"{len(o.parts)} drawable(s), {len(o.values)} slider value(s)")
                     for i, o in enumerate(outfits)]
        except ValueError:
            pass
    _ENUM_ITEMS = items
    return _ENUM_ITEMS or [("0", "(no outfits)", "")]


def _on_ymt(self, context):
    _REPORT.clear()
    if not self.ymt_path:
        return
    try:
        outfits, _ = read_ymt(self.ymt_path)
        if outfits:
            self.outfit = "0"
    except ValueError as e:
        _REPORT.append(("CANCEL", f"YMT: {e}"))


class RDROutfitSettings(PropertyGroup):
    ymt_path: StringProperty(name="YMT", subtype="FILE_PATH", update=_on_ymt,
                             description="The ped's outfit YMT (XML, or the game's binary form)")
    outfit: EnumProperty(name="Outfit", items=_outfit_items, description="Which outfit of the YMT to load")
    skeleton: EnumProperty(name="Skeleton", default="AUTO", items=[
        ("AUTO", "Automatic", "Picked from the drawables"),
        ("meta_base_male", "Male", "meta_base_male"),
        ("meta_base_female", "Female", "meta_base_female"),
        ("meta_base_mp_male", "Online male", "meta_base_mp_male"),
        ("meta_base_mp_female", "Online female", "meta_base_mp_female"),
    ])
    sliders: BoolProperty(name="Face and Body Sliders", default=True,
                          description="Put the outfit's <expressions> values on the RDR2 Expressions sliders")
    fit: BoolProperty(name="Wear It Like In Game", default=True,
                      description="Sit hats, hair, coats and belts the way the game does (a pose only: exports "
                                  "stay as they are)")
    tints: BoolProperty(name="Tint Colours", default=True,
                        description="Preview the outfit's palette and tint values on its materials")


class SOLLUMZ_OT_rdr_outfit_load(Operator):
    bl_idname = "sollumz.rdr_outfit_load"
    bl_label = "Load Outfit"
    bl_description = ("Import every drawable of the outfit on one skeleton, with its textures and tints. "
                      "Files come from the YMT's mod folder first, then from the game")
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return bool(context.scene.sz_rdr_outfit.ymt_path)

    def execute(self, context):
        s = context.scene.sz_rdr_outfit
        if context.object is not None and context.object.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")
        _REPORT.clear()
        context.window.cursor_set("WAIT") if context.window else None
        try:
            with logger.use_operator_logger(self):
                result = load(context, s.ymt_path, int(s.outfit or 0), s.skeleton, s.sliders, s.tints, s.fit)
        except ValueError as e:
            _REPORT.append(("CANCEL", str(e)))
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}
        finally:
            context.window.cursor_set("DEFAULT") if context.window else None

        total = len(result.loaded) + len(result.not_found)
        _REPORT.append(("CHECKMARK", f"Loaded {len(result.loaded)} of {total} drawables on {result.skeleton}"))
        if result.sliders:
            _REPORT.append(("SHAPEKEY_DATA", result.sliders))
        for text in result.not_found:
            _REPORT.append(("CANCEL", f"Not found: {text}"))
        for text in result.missing_textures:
            _REPORT.append(("ERROR", f"No texture: {text}"))
        level = "WARNING" if result.not_found or result.missing_textures else "INFO"
        self.report({level}, _REPORT[0][1] + (f"; {len(result.not_found)} not found" if result.not_found else "")
                    + (f"; {len(result.missing_textures)} texture(s) missing" if result.missing_textures else ""))
        return {"FINISHED"}


class SOLLUMZ_PT_rdr_outfit(Panel):
    bl_idname = "SOLLUMZ_PT_rdr_outfit"
    bl_label = "RDR2 Outfit Loader"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_options = {"DEFAULT_CLOSED"}
    bl_parent_id = "SOLLUMZ_PT_rdr_fork"
    bl_order = 0

    def draw_header(self, context):
        self.layout.label(text="", icon="USER")

    def draw(self, context):
        layout = self.layout
        s = context.scene.sz_rdr_outfit
        layout.prop(s, "ymt_path")
        col = layout.column()
        col.enabled = bool(s.ymt_path)
        col.prop(s, "outfit")
        col.prop(s, "skeleton")
        col.prop(s, "sliders")
        col.prop(s, "fit")
        col.prop(s, "tints")
        row = layout.row()
        row.scale_y = 1.2
        row.operator(SOLLUMZ_OT_rdr_outfit_load.bl_idname, icon="MOD_CLOTH")
        from ..ydr import rdr_fit_ui
        rdr_fit_ui.draw(layout, context)
        if _REPORT:
            box = layout.box().column(align=True)
            for icon, text in _REPORT[:20]:
                box.label(text=text, icon=icon)
            if len(_REPORT) > 20:
                box.label(text=f"... and {len(_REPORT) - 20} more (see the console)")


def register():
    bpy.types.Scene.sz_rdr_outfit = PointerProperty(type=RDROutfitSettings)


def unregister():
    del bpy.types.Scene.sz_rdr_outfit

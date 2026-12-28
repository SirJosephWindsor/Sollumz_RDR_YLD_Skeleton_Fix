"""Open a game file (.ydr, .ydd, .yft, .ybn, .ymap, .ynv) without an XML step: it is converted
with CodeX or OpenRDR2 into the cache, together with what belongs to it in the same folder (its
texture dictionaries, its cloth, a skeleton), and that XML is imported as usual."""

import os
import shutil

from .. import logger

BINARY = (".ydr", ".ydd", ".yft", ".ybn", ".ymap", ".ynv")
# textures in a dictionary of the model's name; the high resolution ones then replace the others
TEXTURE_ENDINGS = ("", "+hi", "+hidr", "+hifr", "_hi")


def is_game_file(name: str) -> bool:
    return name.lower().endswith(BINARY)


def _header(path: str) -> bytes:
    try:
        with open(path, "rb") as f:
            return f.read(4)
    except OSError:
        return b""


def _neighbours(path: str) -> dict:
    """{lower case file name: path} of the files beside this one."""
    folder = os.path.dirname(path)
    try:
        return {e.name.lower(): e.path for e in os.scandir(folder) if e.is_file()}
    except OSError:
        return {}


def _bring_textures(xml: str, ytds: list):
    """Copy the textures of the converted dictionaries into the folder the importer looks in."""
    from ..ydd import rdr_outfit

    target = os.path.join(os.path.dirname(xml), os.path.basename(xml).split(".")[0])
    converted = rdr_outfit.convert_loose(ytds)
    for number, ytd in enumerate(ytds):
        made = converted.get(ytd)
        if made is None:
            continue
        beside = os.path.join(os.path.dirname(made), os.path.basename(made).split(".")[0])
        for folder in (beside, os.path.dirname(made)):
            if not os.path.isdir(folder) or os.path.normcase(folder) == os.path.normcase(target):
                continue
            for name in os.listdir(folder):
                if not name.lower().endswith(".dds"):
                    continue
                os.makedirs(target, exist_ok=True)
                copy = os.path.join(target, name)
                # textures inside the model and in the first dictionary keep their place
                high = os.path.basename(ytd).lower()[:-4].endswith(("+hi", "+hidr", "+hifr", "_hi"))
                if high or not os.path.isfile(copy):
                    shutil.copyfile(os.path.join(folder, name), copy)


def _bring_siblings(source: str, xml: str):
    from ..ydd import rdr_outfit

    files = _neighbours(source)
    stem, kind = os.path.splitext(os.path.basename(source).lower())
    folder = os.path.dirname(xml)
    stems = [stem, stem[:-3]] if stem.endswith("_hi") else [stem]
    if kind in (".ydr", ".ydd", ".yft"):
        ytds = [files[f"{s}{ending}.ytd"] for s in stems for ending in TEXTURE_ENDINGS if f"{s}{ending}.ytd" in files]
        if ytds:
            _bring_textures(xml, list(dict.fromkeys(ytds)))
    beside = []
    if kind == ".ydd":
        if f"{stem}.yld" in files:
            beside.append(files[f"{stem}.yld"])
        # a skeleton the mod ships with its clothing
        beside += [path for name, path in files.items()
                   if name.endswith(".yft") and (name[:-4] == stem or name.startswith("meta_base") or "skel" in name)]
    for path, made in rdr_outfit.convert_loose(beside).items():
        copy = os.path.join(folder, os.path.basename(path).lower() + ".xml")
        if os.path.normcase(made) != os.path.normcase(copy):
            shutil.copyfile(made, copy)


def convert(paths: list) -> dict:
    """{game file: its XML in the cache}. Files that cannot be opened are left out, with a reason
    in the log."""
    from ..ydd import rdr_outfit
    from .rdr_game_files import tool

    if tool() is None:
        logger.error("Opening game files needs CodeX or OpenRDR2: set one of their folders in the "
                     "Sollumz import settings")
        return {}
    wanted = []
    for path in paths:
        if _header(path) == b"RSC7":
            logger.error(f"'{os.path.basename(path)}' is a GTA V file. Only RDR2 files open directly: "
                         f"export it to XML with CodeWalker first")
        else:
            wanted.append(path)
    made = rdr_outfit.convert_loose(wanted)
    for path in wanted:
        xml = made.get(path)
        if xml is None:
            logger.error(f"'{os.path.basename(path)}' could not be read: it is damaged or packed in a way "
                         f"CodeX and OpenRDR2 cannot open (see the console)")
            continue
        try:
            _bring_siblings(path, xml)
        except OSError as e:
            logger.warning(f"'{os.path.basename(path)}': the files beside it were not all read: {e}")
    return made

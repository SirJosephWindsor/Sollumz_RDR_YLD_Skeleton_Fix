"""Fetch the textures of an RDR2 import straight from the game, through the user's CodeX or OpenRDR2.

Sollumz looks for <texture>.dds next to the model and in the shared texture folders.
Whatever is still missing is looked up in the bundled texture index (rdr_data/
rdr_textures.json.xz, built by Sollumz Test Files/_harness/_build_rdr_data.py), which says
which of the game's texture dictionaries (.ytd) holds each texture. Just those dictionaries -
the "+hi" high resolution version when there is one - are then exported into the texture
cache folder, where the normal texture lookup finds them: through the user's CodeX (the
bundled helper rdr_data/texture_helper/sz_rdr_textures.exe) or OpenRDR2 (see rdr_game_files).

Some pieces (generic heads, for one) only name placeholder textures in their shaders; the
game assigns the real ones per outfit. For those the most common assignment in the game's
outfit files is used, saved in the cache under the name the shader asks for.

The game is only read, never written.
"""

import glob
import json
import lzma
import re
import os
import shutil
import string
import subprocess
import tempfile
from functools import lru_cache
from typing import Callable, Iterable, Optional

from .. import logger

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "rdr_data")
INDEX_FILE = os.path.join(DATA_DIR, "rdr_textures.json.xz")
WEAPON_INDEX_FILE = os.path.join(DATA_DIR, "rdr_weapon_textures.json.xz")     # the same for weapons.rpf
# the shared textures of props, buildings and vehicles (every other dictionary)
WORLD_INDEX_FILE = os.path.join(DATA_DIR, "rdr_world_textures.json.xz")
HELPER_EXE = os.path.join(DATA_DIR, "texture_helper", "sz_rdr_textures.exe")          # CodeX on .NET 8
HELPER_EXE_NET10 = os.path.join(DATA_DIR, "texture_helper_net10", "sz_rdr_textures.exe")  # CodeX on .NET 10

# Shader texture suffix -> slot of the outfit assignment [albedo, normal, material].
_SUFFIX_SLOT = {"ab": 0, "nm": 1, "ma": 2, "mb": 2, "m": 2}

# The game's way of naming a ped texture, which its placeholder names follow too. Any other
# name is the modder's own texture: it is never swapped for a game one.
_GAME_NAME = re.compile(r"_c\d+_\d+[a-z]?_(ab|nm|ma|mb|m)$|^blank_", re.I)

# Placeholder the game uses for unset texture slots.
_IGNORED = {"givemechecker"}

_HELPER_TIMEOUT = 600


@lru_cache(maxsize=1)
def _index() -> dict:
    with lzma.open(INDEX_FILE, "rt", encoding="utf-8") as f:
        data = json.load(f)
    data["hi_set"] = set(data["hi"])
    return data


@lru_cache(maxsize=None)
def _weapon_index() -> dict:
    if not os.path.isfile(WEAPON_INDEX_FILE):
        return {"ytds": [], "tex": {}, "hi_set": set()}
    with lzma.open(WEAPON_INDEX_FILE, "rt", encoding="utf-8") as f:
        data = json.load(f)
    data["hi_set"] = set(data["hi"])
    return data


@lru_cache(maxsize=None)
def _world_index() -> dict:
    if not os.path.isfile(WORLD_INDEX_FILE):
        return {"ytds": [], "tex": {}, "hi_set": set()}
    with lzma.open(WORLD_INDEX_FILE, "rt", encoding="utf-8") as f:
        data = json.load(f)
    data["hi_set"] = set(data["hi"])
    return data


def _world_ytds_for(texture: str) -> list[str]:
    """Like _ytds_for, for a shared texture of the world's models."""
    index = _world_index()
    i = index["tex"].get(texture.lower())
    if i is None:
        return []
    path = index["ytds"][i]
    return [path, path[:-4] + "+hi.ytd"] if i in index["hi_set"] else [path]


def available() -> bool:
    from .rdr_game_files import any_tool_installed
    return os.path.isfile(INDEX_FILE) and any_tool_installed()


def default_cache_dir() -> str:
    base = os.environ.get("LOCALAPPDATA") or os.path.expanduser("~")
    return os.path.join(base, "SollumzRDR", "TextureCache")


def cache_dir() -> str:
    from ..sollumz_preferences import get_import_settings

    path = (getattr(get_import_settings(), "rdr_texture_cache", "") or "").strip()
    return bpy_abspath(path) if path else default_cache_dir()


def bpy_abspath(path: str) -> str:
    try:
        import bpy
        return os.path.abspath(bpy.path.abspath(path))
    except Exception:
        return os.path.abspath(path)


def _is_codex_folder(path: str) -> bool:
    return bool(path) and os.path.isfile(os.path.join(path, "CodeX.Games.RDR2.dll"))


@lru_cache(maxsize=1)
def _search_codex_folder() -> Optional[str]:
    home = os.path.expanduser("~")
    patterns = []
    for drive in string.ascii_uppercase:
        root = f"{drive}:\\"
        if not os.path.isdir(root):
            continue
        for sub in ("Program Files", "Program Files (x86)", "", "Games", "Tools", "Modding"):
            patterns.append(os.path.join(root, sub, "CodeX*"))
    for sub in ("Desktop", "Downloads", "Documents", ""):
        patterns.append(os.path.join(home, sub, "CodeX*"))
    found = []
    for pattern in patterns:
        for path in glob.glob(pattern):
            if _is_codex_folder(path):
                found.append(path)
    # Newest install first (CodeX29 before CodeX28)
    found.sort(key=lambda p: os.path.getmtime(os.path.join(p, "CodeX.Games.RDR2.dll")), reverse=True)
    return found[0] if found else None


def codex_folder() -> Optional[str]:
    from ..sollumz_preferences import get_import_settings

    configured = (getattr(get_import_settings(), "rdr_codex_folder", "") or "").strip()
    if configured:
        configured = bpy_abspath(configured)
        if _is_codex_folder(configured):
            return configured
        logger.warning(f"The CodeX folder set in the Sollumz import settings ('{configured}') has no "
                       f"CodeX.Games.RDR2.dll; looking for CodeX elsewhere.")
    return _search_codex_folder()


# ---- the RDR2 game folder --------------------------------------------------------------

def _is_game_folder(path: str) -> bool:
    return bool(path) and os.path.isfile(os.path.join(path, "RDR2.exe"))


def _codex_saved_game_folder() -> Optional[str]:
    """The game folder CodeX saved (it asks for it the first time RDR2 is opened)."""
    try:
        ini = os.path.join(os.environ.get("LOCALAPPDATA", ""), "CodeX", "CodeX.Settings.ini")
        with open(ini, encoding="utf-8", errors="replace") as f:
            for line in f:
                if line.lower().startswith("rdr2.gamefolder "):
                    return line.split(" ", 1)[1].strip()
    except OSError:
        pass
    return None


def _registry_value(root_name: str, key: str, value: str) -> Optional[str]:
    try:
        import winreg
        with winreg.OpenKey(getattr(winreg, root_name), key) as k:
            return str(winreg.QueryValueEx(k, value)[0])
    except Exception:
        return None


_GAME_SUBFOLDERS = (
    r"SteamLibrary\steamapps\common\Red Dead Redemption 2",
    r"Program Files (x86)\Steam\steamapps\common\Red Dead Redemption 2",
    r"Program Files\Steam\steamapps\common\Red Dead Redemption 2",
    r"Steam\steamapps\common\Red Dead Redemption 2",
    r"Program Files\Rockstar Games\Red Dead Redemption 2",
    r"Rockstar Games\Red Dead Redemption 2",
    r"Program Files\Epic Games\RedDeadRedemption2",
    r"Epic Games\RedDeadRedemption2",
    r"Games\Red Dead Redemption 2",
)


@lru_cache(maxsize=1)
def _search_game_folder() -> Optional[str]:
    """Look for an RDR2 install: Steam (all its libraries), Rockstar Games Launcher, Epic
    Games Launcher, then the usual install folders on every drive."""
    candidates = [_registry_value("HKEY_LOCAL_MACHINE",
                                  r"SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall\Steam App 1174180",
                                  "InstallLocation")]
    steam = _registry_value("HKEY_CURRENT_USER", r"Software\Valve\Steam", "SteamPath")
    libraries = [steam] if steam else []
    if steam:
        try:
            with open(os.path.join(steam, "steamapps", "libraryfolders.vdf"), encoding="utf-8", errors="replace") as f:
                libraries += [p.replace("\\\\", "\\") for p in re.findall(r'"path"\s*"([^"]+)"', f.read())]
        except OSError:
            pass
    candidates += [os.path.join(lib, "steamapps", "common", "Red Dead Redemption 2") for lib in libraries]
    for key in (r"SOFTWARE\WOW6432Node\Rockstar Games\Red Dead Redemption 2",
                r"SOFTWARE\Rockstar Games\Red Dead Redemption 2"):
        candidates.append(_registry_value("HKEY_LOCAL_MACHINE", key, "InstallFolder"))
    manifests = os.path.join(os.environ.get("PROGRAMDATA", r"C:\ProgramData"),
                             "Epic", "EpicGamesLauncher", "Data", "Manifests", "*.item")
    for manifest in glob.glob(manifests):
        try:
            with open(manifest, encoding="utf-8", errors="replace") as f:
                candidates.append(json.load(f).get("InstallLocation"))
        except Exception:
            pass
    for drive in string.ascii_uppercase:
        root = f"{drive}:\\"
        if os.path.isdir(root):
            candidates += [os.path.join(root, sub) for sub in _GAME_SUBFOLDERS]
    for path in candidates:
        if path and _is_game_folder(path):
            return os.path.normpath(path)
    return None


_warned_game_folders = set()


def game_folder() -> Optional[str]:
    """The RDR2 install: the import setting, else the folder CodeX saved, else a search."""
    from ..sollumz_preferences import get_import_settings

    configured = (getattr(get_import_settings(), "rdr_game_folder", "") or "").strip()
    if configured:
        configured = bpy_abspath(configured)
        if _is_game_folder(configured):
            return configured
        if configured not in _warned_game_folders:
            _warned_game_folders.add(configured)
            logger.warning(f"The RDR2 Game Folder set in the Sollumz import settings ('{configured}') has no "
                           f"RDR2.exe; looking for the game elsewhere.")
    saved = _codex_saved_game_folder()
    if saved and _is_game_folder(saved):
        return saved
    from .rdr_game_files import openrdr2_game_folder
    saved = openrdr2_game_folder()
    if saved:
        return saved
    return _search_game_folder()


def helper_args() -> Optional[list[str]]:
    """codex= / game= arguments for the helper, or None (with a warning) when either is missing."""
    codex = codex_folder()
    if codex is None:
        logger.warning("CodeX was not found, so nothing can be fetched from the game. Set the CodeX "
                       "Folder in the Sollumz import settings (RDR2 Textures).")
        return None
    game = game_folder()
    if game is None:
        logger.warning("The RDR2 game folder was not found, so nothing can be fetched from the game. "
                       "Set RDR2 Game Folder in the Sollumz import settings (RDR2 Textures).")
        return None
    return [f"codex={codex}", f"game={game}"]


HELPER_DOTNET_MAJOR = 8     # what the helper is built for (CodeX 29 and earlier)


def _codex_dotnet_major(codex: Optional[str]) -> Optional[int]:
    """The .NET version the user's CodeX runs on (CodeX.runtimeconfig.json: "tfm": "net10.0")."""
    import json
    import re

    if not codex:
        return None
    for name in ("CodeX.runtimeconfig.json", "CodeX.Explorer.runtimeconfig.json"):
        try:
            with open(os.path.join(codex, name), encoding="utf-8-sig") as f:
                tfm = json.load(f).get("runtimeOptions", {}).get("tfm", "")
            match = re.match(r"net(\d+)", tfm)
            if match:
                return int(match.group(1))
        except Exception:
            continue
    return None


def helper_exe() -> str:
    """The build of the helper that matches the .NET the user's CodeX runs on."""
    major = _codex_dotnet_major(codex_folder())
    if major is not None and major >= 10 and os.path.isfile(HELPER_EXE_NET10):
        return HELPER_EXE_NET10
    return HELPER_EXE


def helper_env() -> dict:
    """Environment to start the helper with.

    The helper loads the user's own CodeX libraries, so it has to run on the .NET version
    that CodeX was built for. It targets .NET 8; a newer CodeX (builds from October 2026
    run on .NET 10) fails to load on it with "Could not load file or assembly
    System.Runtime, Version=10.0.0.0". Letting .NET roll forward to the newest installed
    version fixes that, and whoever runs that CodeX has that .NET installed. With an older
    CodeX nothing changes."""
    env = dict(os.environ)
    major = _codex_dotnet_major(codex_folder())
    if major is None or major > HELPER_DOTNET_MAJOR:
        env["DOTNET_ROLL_FORWARD"] = "LatestMajor"
    return env


def _ytds_for(texture: str) -> list[str]:
    """The dictionaries to export for a texture: the standard one, plus the "+hi" high
    resolution one when it exists. Both, because 1 in 6 "+hi" dictionaries leaves out some
    of the standard one's textures (usually small maps like _mb); the helper writes "+hi"
    last, so it wins wherever it has the texture."""
    index = _index()
    i = index["tex"].get(texture.lower())
    if i is None:
        index = _weapon_index()
        i = index["tex"].get(texture.lower())
    if i is None:
        return []
    path = index["ytds"][i]
    return [path, path[:-4] + "+hi.ytd"] if i in index["hi_set"] else [path]


def _outfit_source(texture: str, drawable_names: Iterable[str]) -> Optional[str]:
    """The texture the game's outfits assign to this slot of the piece, if the shader only
    names a placeholder."""
    base, _, suffix = texture.lower().rpartition("_")
    slot = _SUFFIX_SLOT.get(suffix)
    if slot is None or not base or not _GAME_NAME.search(texture):
        return None
    outfits = _index()["outfit"]
    for name in drawable_names:
        assignment = outfits.get(name.lower())
        source = assignment[slot] if assignment else ""
        # Outfits name the material pair by its base: head_mr1_sc08_c0_000_m stands for
        # head_mr1_sc08_c0_000_ma and ..._mb.
        if slot == 2 and source.endswith("_m"):
            source += suffix[1:] if suffix in ("ma", "mb") else "a"
        if source and source in _index()["tex"]:
            return source
    return None


def fetch_ytd_textures(ytd_path: str, names: list[str]) -> int:
    """Export the named textures of one game texture dictionary into the cache (for
    textures outside the clothing index, e.g. the micro-detail atlas). Never raises."""
    try:
        from .rdr_game_files import ready_for_fetch, run_fetch

        if not available() or not ready_for_fetch():
            return 0
        cache = cache_dir()
        os.makedirs(cache, exist_ok=True)
        out = run_fetch(cache, [ytd_path + "\t" + ",".join(names)])
        for line in out.splitlines():
            if line.startswith(("ERROR", "FAIL")):
                logger.warning(f"Texture fetch: {line}")
        return sum(1 for line in out.splitlines() if line.startswith("OK "))
    except Exception as e:
        logger.warning(f"Could not fetch {', '.join(names)} from the game: {e}")
        return 0


def fetch_missing_textures(texture_names: Iterable[str], drawable_names: Iterable[str],
                           is_available: Callable[[str], bool], users: Optional[dict] = None) -> int:
    """users: texture name (lower case) -> the drawables that use it. A placeholder is only
    filled from what the game gives those; with several models at once, drawable_names alone
    would hand one model another's texture.

    Extract the textures that cannot be found yet into the cache. Returns how many were
    added. Never raises: any problem is logged and the import goes on without them."""
    try:
        return _fetch(texture_names, list(drawable_names), is_available, users)
    except Exception as e:
        logger.warning(f"Could not fetch textures from the game: {e}")
        return 0


def _fetch(texture_names, drawable_names, is_available, users=None) -> int:
    if not available():
        return 0
    wanted = sorted({t for t in texture_names if t and t.lower() not in _IGNORED})
    missing = [t for t in wanted if not is_available(t)]
    if not missing:
        return 0

    ytds: dict[str, Optional[set]] = {}   # dictionary -> textures to keep (None = all)
    palettes = set(_index().get("palettes", []))
    aliases: dict[str, str] = {}
    unknown = []
    for texture in missing:
        found = _ytds_for(texture)
        if not found:
            source = _outfit_source(texture, drawable_names if users is None else users.get(texture.lower(), []))
            if source is not None:
                aliases[texture] = source
                found = _ytds_for(source)
        shared = False
        if not found:
            found = _world_ytds_for(texture)
            shared = bool(found)
        if not found:
            unknown.append(texture)
            continue
        # from a shared dictionary only what was asked for: it holds hundreds of others
        only = {texture} if shared or texture.lower() in palettes else None
        for ytd in found:
            if ytd in ytds and (ytds[ytd] is None or only is None):
                ytds[ytd] = None
            elif ytd in ytds:
                ytds[ytd] |= only
            else:
                ytds[ytd] = only
    if unknown:
        logger.info(f"{len(unknown)} texture(s) are not in the add-on's texture index and were not "
                    f"fetched: {', '.join(unknown[:8])}{'...' if len(unknown) > 8 else ''}")
    if not ytds:
        return 0

    from .rdr_game_files import ready_for_fetch, run_fetch, tool_label

    if not ready_for_fetch():
        logger.warning(f"{len(missing)} texture(s) are missing and could not be fetched from the game.")
        return 0

    cache = cache_dir()
    os.makedirs(cache, exist_ok=True)
    logger.info(f"Fetching {len(missing)} texture(s) from the game through {tool_label()} ({len(ytds)} texture "
                f"dictionaries) into '{cache}'...")
    out = run_fetch(cache, [ytd if keep is None else ytd + "\t" + ",".join(sorted(keep))
                            for ytd, keep in sorted(ytds.items())])
    written = {line.split()[1].lower() for line in out.splitlines() if line.startswith("OK ") and len(line.split()) > 1}
    for line in out.splitlines():
        if line.startswith("ERROR"):
            logger.warning(f"Texture fetch: {line[6:].strip()}")

    for wanted_name, source in aliases.items():
        src = os.path.join(cache, f"{source}.dds")
        if os.path.isfile(src):
            shutil.copyfile(src, os.path.join(cache, f"{wanted_name}.dds"))
            written.add(wanted_name.lower())

    fetched = sum(1 for t in missing if t.lower() in written)
    logger.info(f"Fetched {fetched} of {len(missing)} missing texture(s) from the game.")
    return fetched


def drawable_texture_names(drawables) -> set[str]:
    names = set()
    for drawable in drawables:
        shader_group = getattr(drawable, "shader_group", None)
        for shader in getattr(shader_group, "shaders", None) or []:
            params = getattr(shader, "parameters", None)
            items = getattr(params, "items", params) or []
            for param in items:
                name = getattr(param, "texture_name", None)
                if name:
                    names.add(str(name))
    return names


def prefetch_for_import(filepath: str, drawables) -> None:
    """Called by the RDR2 importers before materials are created."""
    from ..sollumz_preferences import get_import_settings
    from pathlib import Path

    if not getattr(get_import_settings(), "rdr_auto_textures", True) or not available():
        return
    from .ydrimport import lookup_texture_file

    drawables = list(drawables)
    texture_folder = Path(os.path.dirname(filepath), os.path.basename(filepath)[:-8])
    stem = os.path.basename(filepath).split(".")[0]
    names = [stem]
    users: dict[str, list[str]] = {}
    for d in drawables:
        name = str(getattr(d, "name", "") or "").split(".")[0]
        names.append(name)
        for texture in drawable_texture_names([d]):
            users.setdefault(texture.lower(), []).extend((name, stem))
    textures = drawable_texture_names(drawables)
    if getattr(get_import_settings(), "rdr_tint_preview", True):
        from .rdr_tint import palettes_for_import
        textures |= palettes_for_import(textures, names)
    fetch_missing_textures(
        textures, names,
        lambda t: lookup_texture_file(t, texture_folder) is not None,
        users,
    )

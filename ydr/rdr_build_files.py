"""Game files (.ydd, .ydr, .yft, .yld, .ybn) from exported XML, through the user's own CodeX or
OpenRDR2 (Game Files Tool). The XML is written first and stays; neither tool touches the game.

Turned on by the export setting "Build Game Files". .ycd and .ynv have their own settings and
builders (see ycd/rdr_ycd_build.py and ynv/ynvbuild_rdr.py).
"""
import os
import shutil
import subprocess
import tempfile

from .. import logger
from ..ycd.rdr_ycd_build import HELPER_EXE

ENDINGS = (".ydd.xml", ".ydr.xml", ".yft.xml", ".yld.xml", ".ybn.xml", ".ymap.xml")
_TIMEOUT = 600


def snapshot(folder: str) -> dict:
    """The model XML files in the folder and when each was last written."""
    found = {}
    try:
        with os.scandir(folder) as entries:
            for entry in entries:
                if entry.name.lower().endswith(ENDINGS) and entry.is_file():
                    found[entry.path] = entry.stat().st_mtime_ns
    except OSError:
        pass
    return found


def written_since(folder: str, before: dict) -> list[str]:
    """The model XML files an export wrote: new ones, and ones written again."""
    return sorted(path for path, time in snapshot(folder).items() if before.get(path) != time)


def build(xml_paths: list[str]) -> list[str]:
    """Write <name> next to each <name>.xml. Returns the game files built; what could not be built
    is logged as a warning. A game file that was already there is first kept as <name>.bak."""
    from .rdr_game_files import tool

    # the maps of the other game are not for these tools
    xml_paths = [p for p in dict.fromkeys(xml_paths) if not p.lower().endswith(".ymap.xml") or is_rdr_map(p)]
    if not xml_paths:
        return []
    targets = {path: path[:-len(".xml")] for path in xml_paths}
    which = tool()
    if which is None:
        logger.warning("No game files were built: set the CodeX Folder or the OpenRDR2 Folder in the Sollumz "
                       "import settings (RDR2 Textures). The XML files were exported.")
        return []
    before = {}
    for out in targets.values():
        before[out] = os.stat(out).st_mtime_ns if os.path.isfile(out) else None
        if before[out] is not None and not os.path.exists(out + ".bak"):
            try:
                shutil.copy2(out, out + ".bak")     # it may be the game's own file, taken out to edit
            except OSError as ex:
                logger.warning(f"'{os.path.basename(out)}' was not built: the file already there could not be "
                               f"backed up ({ex}).")
                targets = {k: v for k, v in targets.items() if v != out}
    if not targets:
        return []

    try:
        with tempfile.TemporaryDirectory(prefix="sz_rdr_map_") as temp:
            sources = _map_sources(targets, temp)
            errors = _openrdr2(sources) if which == "OPENRDR2" else _codex(sources)
    except (OSError, subprocess.TimeoutExpired) as ex:
        errors = {out: str(ex) for out in targets.values()}

    built = []
    for out in targets.values():
        why = errors.get(out)
        if why is None and os.path.isfile(out) and os.stat(out).st_mtime_ns != before[out]:
            built.append(out)
            continue
        stale = " The one already in that folder is from before." if before[out] is not None else ""
        logger.warning(f"'{os.path.basename(out)}' was not built: {(why or 'no file was written').rstrip('.')}. "
                       f"The XML was exported.{stale}")
    if built:
        names = ", ".join(os.path.basename(p) for p in built[:6]) + ("..." if len(built) > 6 else "")
        logger.info(f"Built {len(built)} game file(s): {names}")
    return built


def is_rdr_map(path: str) -> bool:
    try:
        with open(path, "r", encoding="utf-8-sig", errors="replace") as f:
            text = f.read()
    except OSError:
        return False
    return "<powerGridId" in text or "<reflectionProbeData" in text


def _map_sources(targets: dict, temp: str) -> dict:
    """Both tools build a map only from a file named <name>.ymap.rsc.xml: give them a copy."""
    sources = {}
    for number, (xml_path, out) in enumerate(targets.items()):
        if xml_path.lower().endswith(".ymap.xml"):
            folder = os.path.join(temp, str(number))
            os.mkdir(folder)
            copy = os.path.join(folder, os.path.basename(out) + ".rsc.xml")
            shutil.copyfile(xml_path, copy)
            xml_path = copy
        sources[xml_path] = out
    return sources


def _openrdr2(targets: dict) -> dict:
    """{game file: what went wrong} for those that failed."""
    from .rdr_game_files import _game_folder, openrdr2_cli

    game = _game_folder()     # a map's layout is read from the game
    errors = {}
    temp = tempfile.mkdtemp(prefix="sz_rdr_build_")
    try:
        for number, (xml_path, out) in enumerate(targets.items()):
            folder = os.path.join(temp, str(number))     # equal names from different folders
            os.mkdir(folder)
            args = [openrdr2_cli()] + (["--game", game] if game else []) + ["build", folder, xml_path]
            text = _call(args)
            made = os.path.join(folder, os.path.basename(out))
            if os.path.isfile(made):
                shutil.move(made, out)
            else:
                errors[out] = f"OpenRDR2 wrote no file: {text.strip()[-400:]}"
    finally:
        shutil.rmtree(temp, ignore_errors=True)
    return errors


def _codex(targets: dict) -> dict:
    """{game file: what went wrong} for those that failed. One helper run builds them all."""
    from .rdr_textures import codex_folder

    codex = codex_folder()
    if not os.path.isfile(HELPER_EXE) or codex is None:
        why = "CodeX was not found" if codex is None else f"the add-on's CodeX helper is missing ({HELPER_EXE})"
        return {out: why for out in targets.values()}
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8") as f:
        f.write("\n".join(f"{xml_path}\t{out}" for xml_path, out in targets.items()))
        list_file = f.name
    env = dict(os.environ)
    env.setdefault("DOTNET_ROLL_FORWARD", "Major")   # built for .NET 10; run on a newer one too
    try:
        text = _call([HELPER_EXE, "build", list_file, f"codex={codex}"], env)
    finally:
        try:
            os.remove(list_file)
        except OSError:
            pass
    ok, errors = set(), {}
    for line in text.splitlines():
        if line.startswith("OK "):
            ok.add(os.path.normcase(line[3:].rsplit(" ", 1)[0]))
        elif line.startswith("FAIL "):
            out, _, why = line[5:].partition("\t")
            errors[os.path.normcase(out)] = why
    general = next((line for line in text.splitlines() if line.startswith("ERROR")), text.strip()[-400:])
    if "System.Runtime" in text or "framework" in text.lower():
        general += " (the helper needs the .NET 10 runtime, which CodeX 29 also uses)"
    result = {}
    for out in targets.values():
        key = os.path.normcase(os.path.abspath(out))
        if key not in ok:
            result[out] = errors.get(key) or general or "CodeX wrote no file"
    return result


def _call(args: list[str], env: dict = None) -> str:
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    result = subprocess.run(args, capture_output=True, text=True, timeout=_TIMEOUT, creationflags=flags, env=env,
                            encoding="utf-8", errors="replace")
    return (result.stdout or "") + (result.stderr or "")

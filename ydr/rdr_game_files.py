"""Read files out of the RDR2 game archives, through CodeX or through OpenRDR2.

Both tools are supported; the import setting "Game Files Tool" picks one:
- Automatic: CodeX when it is found, otherwise OpenRDR2.
- CodeX: the bundled helper (rdr_data/texture_helper/sz_rdr_textures.exe) loads the user's
  CodeX libraries.
- OpenRDR2: its command line program (openrdr2-cli.exe) with the "export-paths" command. The file
  names it knows come from the name lists set in OpenRDR2 itself (its settings.json and
  its "names" folder), plus CodeX's name list when CodeX is installed.

Two operations, with the same output whichever tool runs them:
- run_fetch(cache, lines): export the textures of game texture dictionaries into the cache
  as <name>.dds. Each line is "<ytd path>" or "<ytd path>\t<name>,<name>" (only those).
  Prints "OK <texture>[ hi]" per texture written, "FAIL ..." for problems.
- run_files(out, paths): export game files as XML. Prints "OK <path>\t<xml file>" or
  "FAIL <path>\t<why>".

The game is only read, never written.
"""

import atexit
import glob
import json
import os
import queue
import shutil
import subprocess
import tempfile
import threading
import time
from typing import Optional

from .. import logger

_TIMEOUT = 600

CLI_NAME = "openrdr2-cli.exe"
APP_NAME = "OpenRDR2.exe"

_warned: set[str] = set()


def _warn_once(text: str) -> None:
    if text not in _warned:
        _warned.add(text)
        logger.warning(text)


def _settings():
    from ..sollumz_preferences import get_import_settings
    return get_import_settings()


# ---- OpenRDR2 ---------------------------------------------------------------------------

def _cli_in(folder: str) -> Optional[str]:
    """openrdr2-cli.exe in the folder, or in the places a release or a build puts it."""
    if not folder:
        return None
    for sub in ("", "tools", os.path.join("target", "release"), "bin"):
        path = os.path.join(folder, sub, CLI_NAME)
        if os.path.isfile(path):
            return path
    return None


def openrdr2_cli() -> Optional[str]:
    """The OpenRDR2 command line program, from the folder set in the import settings."""
    from .rdr_textures import bpy_abspath

    configured = (getattr(_settings(), "rdr_openrdr2_folder", "") or "").strip()
    if not configured:
        return None
    configured = bpy_abspath(configured)
    if os.path.isfile(configured) and configured.lower().endswith(".exe"):
        configured = os.path.dirname(configured)
    found = _cli_in(configured)
    if found is None:
        _warn_once(f"The OpenRDR2 folder set in the Sollumz import settings ('{configured}') has no {CLI_NAME}. "
                   f"Pick the folder that holds OpenRDR2.exe and {CLI_NAME} (target\\release in a source folder).")
    return found


def _openrdr2_data_folder() -> Optional[str]:
    base = os.environ.get("LOCALAPPDATA", "")
    for name in ("OpenRDR2", "OpenRDR"):
        path = os.path.join(base, name)
        if os.path.isdir(path):
            return path
    return None


def _openrdr2_settings() -> dict:
    folder = _openrdr2_data_folder()
    if folder is None:
        return {}
    try:
        with open(os.path.join(folder, "settings.json"), encoding="utf-8-sig") as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def openrdr2_game_folder() -> Optional[str]:
    """The game folder OpenRDR2 saved."""
    folder = _openrdr2_settings().get("game_folder")
    return folder if folder and os.path.isfile(os.path.join(folder, "RDR2.exe")) else None


def openrdr2_name_lists() -> list[str]:
    """The name lists OpenRDR2 itself loads, then CodeX's when CodeX is installed. Without
    names, OpenRDR2 knows most files only by their hash and cannot find them by path."""
    lists = [p for p in _openrdr2_settings().get("name_lists", []) if isinstance(p, str) and os.path.isfile(p)]
    data = _openrdr2_data_folder()
    if data:
        lists += sorted(glob.glob(os.path.join(data, "names", "*.txt")))
    from .rdr_textures import codex_folder
    codex = codex_folder()
    if codex:
        for path in (os.path.join(codex, "CodeX.Games.RDR2.strings.txt"),
                     os.path.join(os.environ.get("LOCALAPPDATA", ""), "CodeX", "CodeX.Games.RDR2.strings.user.txt")):
            if os.path.isfile(path):
                lists.append(path)
    seen, out = set(), []
    for p in lists:
        key = os.path.normcase(os.path.abspath(p))
        if key not in seen:
            seen.add(key)
            out.append(p)
    return out


# ---- which tool ------------------------------------------------------------------------

def codex_ready() -> bool:
    from .rdr_textures import HELPER_EXE, codex_folder
    return os.path.isfile(HELPER_EXE) and codex_folder() is not None


def tool() -> Optional[str]:
    """"CODEX", "OPENRDR2" or None (with a warning saying what to set)."""
    choice = getattr(_settings(), "rdr_game_files_tool", "AUTO")
    if choice == "CODEX":
        if codex_ready():
            return "CODEX"
        _warn_once("CodeX was not found, so nothing can be fetched from the game. Set the CodeX Folder in the "
                   "Sollumz import settings (RDR2 Textures), or choose OpenRDR2 as the Game Files Tool.")
        return None
    if choice == "OPENRDR2":
        if openrdr2_cli():
            return "OPENRDR2"
        _warn_once("OpenRDR2 was not found, so nothing can be fetched from the game. Set the OpenRDR2 Folder in "
                   "the Sollumz import settings (RDR2 Textures), or choose CodeX as the Game Files Tool.")
        return None
    if codex_ready():
        return "CODEX"
    if openrdr2_cli():
        return "OPENRDR2"
    _warn_once("Neither CodeX nor OpenRDR2 was found, so nothing can be fetched from the game. Set the CodeX "
               "Folder or the OpenRDR2 Folder in the Sollumz import settings (RDR2 Textures).")
    return None


def tool_label(which: Optional[str] = None) -> str:
    which = which or tool()
    return {"CODEX": "CodeX", "OPENRDR2": "OpenRDR2"}.get(which, "CodeX or OpenRDR2")


def any_tool_installed() -> bool:
    """A quiet check: is either tool there at all (no warnings)."""
    from .rdr_textures import HELPER_EXE
    folder = (getattr(_settings(), "rdr_openrdr2_folder", "") or "").strip()
    return os.path.isfile(HELPER_EXE) or bool(folder)


def _game_folder() -> Optional[str]:
    from .rdr_textures import game_folder
    folder = game_folder()
    if folder is None:
        _warn_once("The RDR2 game folder was not found, so nothing can be fetched from the game. "
                   "Set RDR2 Game Folder in the Sollumz import settings (RDR2 Textures).")
    return folder


# ---- running them ----------------------------------------------------------------------

def _run(args: list[str], env: Optional[dict] = None) -> str:
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    result = subprocess.run(args, capture_output=True, text=True, timeout=_TIMEOUT, creationflags=flags,
                            env=env, encoding="utf-8", errors="replace")
    return (result.stdout or "") + (result.stderr or "")


# Opening the game's archives takes the helper several seconds, so one helper stays open and
# answers one request after another. It closes after a while without any, and with Blender.
_SERVER_IDLE = 300
_SERVER = None
_SERVER_LOCK = threading.RLock()


class _HelperServer:
    def __init__(self, key: tuple, args: list[str], env: dict):
        self.key = key
        self.ready = False
        self.timer = None
        self.lines: queue.Queue = queue.Queue()
        self.process = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                        text=True, encoding="utf-8", errors="replace", env=env,
                                        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        try:
            for line in self.process.stdout:
                self.lines.put(line.rstrip("\r\n"))
        except (OSError, ValueError):
            pass
        self.lines.put(None)

    def _until(self, marker: str, deadline: float) -> Optional[list[str]]:
        """The lines before the one that starts with marker; None when the helper ended first."""
        out = []
        while True:
            try:
                line = self.lines.get(timeout=max(0.1, deadline - time.monotonic()))
            except queue.Empty:
                raise subprocess.TimeoutExpired(self.process.args, _TIMEOUT)
            if line is None:
                return None
            if line.startswith(marker):
                return out
            out.append(line)

    def request(self, mode: str, out: str, list_file: str) -> Optional[str]:
        deadline = time.monotonic() + _TIMEOUT
        if not self.ready:
            if self._until("@@READY", deadline) is None:
                return None
            self.ready = True
        try:
            self.process.stdin.write(f"{mode}\t{out}\t{list_file}\n")
            self.process.stdin.flush()
        except (OSError, ValueError):
            return None
        lines = self._until("@@END", deadline)
        return None if lines is None else "\n".join(lines)

    def close(self):
        if self.timer is not None:
            self.timer.cancel()
        try:
            self.process.stdin.close()      # it ends when its input does
        except (OSError, ValueError):
            pass
        try:
            self.process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            self.process.kill()


def shutdown():
    """Close the open helper (it holds its own files open, which blocks updating the add-on)."""
    global _SERVER
    with _SERVER_LOCK:
        if _SERVER is not None:
            _SERVER.close()
            _SERVER = None


atexit.register(shutdown)


def unregister():
    shutdown()


def _server() -> Optional[_HelperServer]:
    """The open helper for the current CodeX and game folders, started if there is none."""
    global _SERVER
    from .rdr_textures import helper_args, helper_env, helper_exe

    args = helper_args()
    if args is None:
        return None
    exe = helper_exe()
    key = (exe, os.path.getmtime(exe), tuple(args))
    if _SERVER is not None and (_SERVER.key != key or _SERVER.process.poll() is not None):
        shutdown()
    if _SERVER is None:
        try:
            _SERVER = _HelperServer(key, [exe, "serve", "-"] + args, helper_env())
        except OSError as e:
            logger.warning(f"Could not start the CodeX helper: {e}")
    return _SERVER


def _idle_later(server: _HelperServer):
    if server.timer is not None:
        server.timer.cancel()
    server.timer = threading.Timer(_SERVER_IDLE, shutdown)
    server.timer.daemon = True
    server.timer.start()


def warm_up():
    """Start the CodeX helper in the background, so the first import does not wait for it."""
    if _SERVER is not None and _SERVER.process.poll() is None:
        return
    if getattr(_settings(), "rdr_game_files_tool", "AUTO") == "OPENRDR2" or not codex_ready():
        return
    with _SERVER_LOCK:
        server = _server()
        if server is not None:
            _idle_later(server)


def _serve(mode: str, out: str, list_file: str) -> Optional[str]:
    """Ask the open helper. None when it cannot: the caller then runs one for this request."""
    with _SERVER_LOCK:
        server = _server()
        if server is None:
            return None
        if server.timer is not None:
            server.timer.cancel()
        try:
            result = server.request(mode, os.path.abspath(out), list_file)
        except BaseException:
            shutdown()      # a request left half answered would be read as the next one's
            raise
        if result is None:
            shutdown()
        else:
            _idle_later(server)
        return result


def _codex_run(mode: str, out: str, lines: list[str]) -> str:
    from .rdr_textures import helper_args, helper_env, helper_exe

    args = helper_args()
    if args is None:
        return ""
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8") as f:
        f.write("\n".join(lines))
        list_file = f.name
    try:
        result = _serve(mode, out, list_file)
        if result is None:
            result = _run([helper_exe(), mode, out, list_file] + args, env=helper_env())
        return result
    finally:
        try:
            os.remove(list_file)
        except OSError:
            pass


def _archive_path(path: str) -> str:
    """A game path without the folders inside its archives: the archives and the file name.
    Newer OpenRDR2 versions name files this way, CodeX and older ones keep the folders."""
    parts = path.replace("/", "\\").split("\\")
    first = next((i for i, p in enumerate(parts) if p.lower().endswith(".rpf")), None)
    if first is None:
        return "\\".join(parts)
    # Up to the first archive these are folders on disk; after it only the archives count.
    inside = [p for p in parts[first + 1:-1] if p.lower().endswith(".rpf")]
    return "\\".join(parts[:first + 1] + inside + parts[first + 1:][-1:])


def _openrdr2_export(out: str, paths: list[str]) -> list[tuple[str, Optional[str], str]]:
    """[(path, xml file or None, the line OpenRDR2 printed)] for each path."""
    cli = openrdr2_cli()
    game = _game_folder()
    if cli is None or game is None:
        return []
    args = [cli, "--game", game]
    names = openrdr2_name_lists()
    if not names:
        _warn_once("OpenRDR2 has no name lists, so it cannot find the game's files by name. Add CodeX's "
                   "CodeX.Games.RDR2.strings.txt with File > Add name lists in OpenRDR2.")
    for n in names:
        args += ["--names", n]
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8") as f:
        # Ask for both spellings; the one this OpenRDR2 does not use comes back as FAIL.
        f.write("\n".join(dict.fromkeys(p for path in paths for p in (path, _archive_path(path)))))
        list_file = f.name
    try:
        text = _run(args + ["export-paths", out, "@" + list_file])
    finally:
        try:
            os.remove(list_file)
        except OSError:
            pass
    result = []
    for line in text.splitlines():
        if line.startswith("OK ") and "\t" in line:
            path, xml = line[3:].split("\t", 1)
            result.append((path, xml, line))
        elif line.startswith("FAIL "):
            result.append((line[5:].split("\t", 1)[0], None, line))
        elif line.lower().startswith("error"):
            result.append(("", None, "ERROR " + line))
    if not result and text.strip():
        result.append(("", None, "ERROR " + text.strip().splitlines()[-1]))
    return result


def _openrdr2_export_requested(out: str, paths: list[str]) -> list[tuple[str, Optional[str], str]]:
    """_openrdr2_export with one entry per requested path, spelled as it was asked for."""
    found = {}
    errors = []
    for p, xml, line in _openrdr2_export(out, paths):
        if not p:
            errors.append(("", None, line))
            continue
        key = os.path.normcase(_archive_path(p))
        if xml is not None or key not in found:
            found[key] = (xml, line)
    result = list(errors)
    for path in paths:
        xml, line = found.get(os.path.normcase(_archive_path(path)), (None, f"FAIL {path} not exported"))
        result.append((path, xml, f"OK {path}\t{xml}" if xml is not None else line))
    return result


def run_fetch(cache: str, lines: list[str]) -> str:
    """Export the textures of texture dictionaries into the cache. See the module notes."""
    which = tool()
    if which == "CODEX":
        return _codex_run("fetch", cache, lines)
    if which != "OPENRDR2":
        return ""
    keep: dict[str, Optional[set]] = {}
    for line in lines:
        path, _, names = line.strip().partition("\t")
        if not path:
            continue
        wanted = {n.strip().lower() for n in names.split(",") if n.strip()} if names else None
        if path in keep and (keep[path] is None or wanted is None):
            keep[path] = None
        elif path in keep:
            keep[path] |= wanted
        else:
            keep[path] = wanted
    # Standard dictionaries first, "+hi" last: where both have a texture, the high
    # resolution one is what stays in the cache.
    order = sorted(keep, key=lambda p: (p.lower().endswith("+hi.ytd"), p.lower()))
    temp = tempfile.mkdtemp(prefix="sz_rdr_openrdr2_")
    out = []
    try:
        os.makedirs(cache, exist_ok=True)
        for path, xml, line in _openrdr2_export_requested(temp, order):
            if xml is None:
                out.append(line)
                continue
            # The textures go in a folder named like the XML without its two endings.
            folder = os.path.join(os.path.dirname(xml), os.path.basename(xml).split(".")[0])
            hi = " hi" if path.lower().endswith("+hi.ytd") else ""
            n = 0
            for dds in sorted(glob.glob(os.path.join(folder, "*.dds"))):
                name = os.path.splitext(os.path.basename(dds))[0]
                if keep[path] is not None and name.lower() not in keep[path]:
                    continue
                shutil.copyfile(dds, os.path.join(cache, os.path.basename(dds)))
                out.append(f"OK {name}{hi}")
                n += 1
            if n == 0:
                out.append(f"FAIL {path} no textures written")
    except Exception as e:
        out.append(f"ERROR {e}")
    finally:
        shutil.rmtree(temp, ignore_errors=True)
    return "\n".join(out)


def run_files(out: str, paths: list[str]) -> str:
    """Export game files as XML into numbered folders under out. See the module notes."""
    which = tool()
    if which == "CODEX":
        return _codex_run("files", out, paths)
    if which != "OPENRDR2":
        return ""
    os.makedirs(out, exist_ok=True)
    return "\n".join(line for _, _, line in _openrdr2_export_requested(out, paths))


def run_loose(out: str, paths: list[str]) -> dict:
    """{loose game file (a mod's .ydd, .ytd, .yld or binary .ymt): the XML written for it}.
    Files that could not be converted are left out."""
    which = tool()
    result = {}
    if which == "CODEX":
        from .rdr_textures import codex_folder
        helper = os.path.join(os.path.dirname(os.path.dirname(__file__)), "rdr_data", "ycd_helper", "sz_rdr_ycd.exe")
        if not os.path.isfile(helper):
            _warn_once("sz_rdr_ycd.exe is missing from the add-on, so the mod's files cannot be converted.")
            return result
        with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8") as f:
            f.write("\n".join(paths))
            list_file = f.name
        env = dict(os.environ)
        env.setdefault("DOTNET_ROLL_FORWARD", "Major")     # built for .NET 10, like current CodeX
        try:
            text = _run([helper, "xml", out, list_file, f"codex={codex_folder()}"], env=env)
        except (OSError, subprocess.TimeoutExpired) as e:
            logger.warning(f"Could not convert the mod's files with CodeX: {e}")
            return result
        finally:
            os.remove(list_file)
        for line in text.splitlines():
            if line.startswith("OK ") and "\t" in line:
                path, xml = line[3:].split("\t", 1)
                result[path] = xml
            elif line.startswith(("FAIL", "ERROR")):
                logger.warning(f"Loose file: {line}")
    elif which == "OPENRDR2":
        cli = openrdr2_cli()
        game = openrdr2_game_folder() or _game_folder()
        start = [cli] + (["--game", game] if game else [])
        for n in openrdr2_name_lists():     # shader and bone names are stored as hashes
            start += ["--names", n]
        for i, path in enumerate(paths):     # one folder each: mod files can share a name
            folder = os.path.join(out, str(i))
            os.makedirs(folder, exist_ok=True)
            try:
                text = _run(start + ["xml", folder, path])
            except (OSError, subprocess.TimeoutExpired) as e:
                logger.warning(f"Could not convert '{os.path.basename(path)}' with OpenRDR2: {e}")
                continue
            made = os.path.join(folder, os.path.basename(path) + ".xml")
            if not os.path.isfile(made):
                found = glob.glob(os.path.join(folder, "*.xml"))
                made = found[0] if found else None
            if made:
                result[path] = made
            else:
                logger.warning(f"OpenRDR2 did not convert '{os.path.basename(path)}': {text.strip()[-200:]}")
    return result


def ready_for_fetch() -> bool:
    """tool() and the game folder, for callers that want to say why nothing was fetched."""
    which = tool()
    if which is None:
        return False
    if which == "OPENRDR2":
        return _game_folder() is not None
    from .rdr_textures import helper_args
    return helper_args() is not None

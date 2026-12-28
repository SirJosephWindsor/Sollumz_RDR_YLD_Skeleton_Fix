"""Pictures for Import From Game. They are made by a second, hidden Blender (rdr_picture_worker)
so that nothing in the open file changes, and kept for the next time."""
import json
import os
import re
import subprocess
import tempfile

import bpy
import bpy.utils.previews

from .. import logger
from ..ydr import rdr_textures

PER_PAGE = 12
WORKER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "rdr_picture_worker.py")

_previews = None
_running = None          # (Popen, [picture paths], job file, log file handle)
_queued: list = []       # models asked for while the worker was busy
_assets: list = []       # models waiting to be added to the Asset Browser
_adding: dict = {}       # {asset .blend: model name} asked for and not yet reported
last_report = ""         # what the last additions to the Asset Browser came to


def folder() -> str:
    return os.path.join(rdr_textures.cache_dir(), "pictures")


def picture_path(model) -> str:
    owner = f"{model.mod}_" if model.mod else ""
    return os.path.join(folder(), re.sub(r"[^\w.+-]", "_", f"{owner}{model.kind}_{model.name}") + ".png")


def _outdated(model, path: str) -> bool:
    """A mod's model that changed after its picture was made."""
    try:
        return bool(model.mod) and os.path.getmtime(model.path) > os.path.getmtime(path)
    except OSError:
        return False


def state(model) -> str:
    """"ready", "failed", "making" or "none"."""
    path = picture_path(model)
    if os.path.isfile(path) and not _outdated(model, path):
        return "ready"
    if os.path.isfile(path + ".failed") and not _outdated(model, path + ".failed"):
        return "failed"
    if _running is not None and path in _running[1]:
        return "making"
    return "none"


def icon_id(model) -> int:
    """The picture as an icon for the UI, or 0."""
    if _previews is None or state(model) != "ready":
        return 0
    path = picture_path(model)
    key = f"{path}|{os.path.getmtime(path)}"
    preview = _previews.get(key)
    if preview is None:
        preview = _previews.load(key, path, "IMAGE")
    return preview.icon_id


def busy() -> bool:
    return _running is not None


def log_file() -> str:
    return os.path.join(folder(), "last_run.log")


def _job(models: list, assets: bool) -> dict:
    from . import rdr_asset_library
    from ..sollumz_preferences import get_import_settings

    imp = get_import_settings()
    return {
        "package": __package__.rsplit(".", 1)[0],
        "settings": {
            "rdr_game_files_tool": imp.rdr_game_files_tool,
            "rdr_codex_folder": rdr_textures.codex_folder() or "",
            "rdr_game_folder": rdr_textures.game_folder() or "",
            "rdr_openrdr2_folder": getattr(imp, "rdr_openrdr2_folder", ""),
            "rdr_texture_cache": rdr_textures.cache_dir(),
            "rdr_auto_textures": True,
        },
        "models": [{"name": m.name, "kind": m.kind, "path": m.path, "mod": m.mod, "inside": m.inside,
                    "picture": picture_path(m), "asset": rdr_asset_library.asset_path(m) if assets else ""}
                   for m in models],
    }


def make(models: list) -> int:
    """Start making the pictures that are missing. Returns how many are on their way."""
    global _queued

    wanted = [m for m in models if state(m) == "none"]
    if _running is not None:
        _queued = wanted          # only what is on screen last matters
        return len(wanted)
    return _start(wanted, assets=False) if wanted else 0


def make_assets(models: list) -> int:
    """Add the models to the Asset Browser's library, after what is being made now."""
    from . import rdr_asset_library
    global last_report

    last_report = ""
    fresh = [m for m in models if rdr_asset_library.asset_path(m) not in _adding]
    _adding.update({rdr_asset_library.asset_path(m): m.name for m in fresh})
    _assets.extend(fresh)
    if _running is None:
        _next()
    return len(fresh)


def adding() -> int:
    """How many models are still on their way into the Asset Browser."""
    return sum(1 for path in _adding if not os.path.isfile(path))


def _next():
    global _assets, _queued
    if _assets:
        models, _assets = _assets, []
        if not _start(models, assets=True):
            _report_assets()
    elif _queued:
        models, _queued = _queued, []
        make(models)


def _start(wanted: list, assets: bool) -> int:
    global _running

    os.makedirs(folder(), exist_ok=True)
    job = _job(wanted, assets)
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as f:
        json.dump(job, f)
        job_file = f.name
    env = dict(os.environ)
    # its own settings, so that nothing it writes lands in the user's; the add-ons stay where they are
    env["BLENDER_USER_RESOURCES"] = os.path.join(rdr_textures.cache_dir(), "picture_blender")
    env["BLENDER_USER_EXTENSIONS"] = bpy.utils.user_resource("EXTENSIONS")
    log = open(log_file(), "w", encoding="utf-8", errors="replace")
    try:
        process = subprocess.Popen(
            [bpy.app.binary_path, "-b", "--factory-startup", "--python", WORKER, "--", job_file],
            stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=env,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0) | getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0))
    except OSError as e:
        log.close()
        logger.warning(f"Pictures could not be made: {e}")
        return 0
    _running = (process, {entry["picture"] for entry in job["models"]}, job_file, log)
    if not bpy.app.timers.is_registered(_watch):
        bpy.app.timers.register(_watch, first_interval=1.0)
    return len(wanted)


def _redraw():
    for window in getattr(bpy.context.window_manager, "windows", []):
        for area in window.screen.areas:
            if area.type == "VIEW_3D":
                area.tag_redraw()


def _finish():
    global _running
    process, pictures, job_file, log = _running
    _running = None
    log.close()
    try:
        os.remove(job_file)
    except OSError:
        pass
    if process.returncode:
        logger.warning(f"Making pictures stopped early (see {log_file()})")


def _report_assets():
    """Once nothing is left to add: say what came of it and show it."""
    from . import rdr_asset_library
    global last_report
    if not _adding or _assets:
        return
    failed = [name for path, name in _adding.items() if not os.path.isfile(path)]
    added = len(_adding) - len(failed)
    _adding.clear()
    last_report = f"{added} added to the Asset Browser" + (f", {len(failed)} could not be" if failed else "")
    logger.info(last_report + (f": {', '.join(failed)} (see {log_file()})" if failed else ""))
    rdr_asset_library.refresh_browsers()


def _watch():
    if _running is None:
        return None
    if _running[0].poll() is not None:
        _finish()
        if _adding and not _assets:
            _report_assets()
        _next()
    _redraw()
    return 1.0 if _running is not None else None


def stop():
    global _queued, _assets
    _queued, _assets = [], []
    _adding.clear()
    if _running is not None:
        _running[0].kill()
        _running[0].wait(timeout=10)
        _finish()


def register():
    global _previews
    _previews = bpy.utils.previews.new()


def unregister():
    global _previews
    if bpy.app.timers.is_registered(_watch):
        bpy.app.timers.unregister(_watch)
    stop()
    if _previews is not None:
        bpy.utils.previews.remove(_previews)
        _previews = None

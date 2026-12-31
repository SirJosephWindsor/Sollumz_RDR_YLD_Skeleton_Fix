"""Check the fork's GitHub for a newer release, and install it over this copy when asked.

A copy installed from a zip has no online source, so Blender's own updater never looks for it."""

import hashlib
import json
import os
import re
import ssl
import tempfile
import tomllib
import urllib.error
import urllib.request
from functools import lru_cache
from typing import Optional

import bpy
from bpy.types import Operator

from . import logger

PKG_ID = "sollumz_rdr_dev"
INDEX_URL = ("https://raw.githubusercontent.com/SirJosephWindsor/Ultimate_Sollumz_RDR_YLD_Skeleton_Fix/"
             "sirjoseph/.github/index.json")
DOWNLOADS = "https://github.com/SirJosephWindsor/"      # nothing else is downloaded

_state: dict = {}       # "latest": the newest release's entry, once checked


@lru_cache(maxsize=1)             # the panel asks on every redraw
def installed_version() -> str:
    with open(os.path.join(os.path.dirname(__file__), "blender_manifest.toml"), "rb") as f:
        return tomllib.load(f)["version"]


def version_key(version: str) -> tuple:
    """2.7.2-sirjoseph.18.1 is newer than 2.7.2-sirjoseph.18, which is newer than .9."""
    return tuple(int(n) for n in re.findall(r"\d+", version))


def label(version: str) -> str:
    """The number the release goes by: 2.7.2-sirjoseph.18 is 1.18."""
    return "1." + version.split("sirjoseph.")[1] if "sirjoseph." in version else version


def own_repository():
    """The Blender extension repository this copy is installed in, or None."""
    parts = __package__.split(".")
    if len(parts) != 3 or parts[0] != "bl_ext" or parts[2] != PKG_ID:
        return None
    return next((r for r in bpy.context.preferences.extensions.repos if r.module == parts[1]), None)


def _get(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "Sollumz-RDR-updater"})
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            return response.read()
    except urllib.error.URLError as e:
        if not isinstance(e.reason, ssl.SSLCertVerificationError):
            raise
    # Blender 4.4's Python can reject github.com through Windows' certificate list ("certificate has
    # expired"): check it against the list Blender ships instead
    import certifi
    context = ssl.create_default_context(cafile=certifi.where())
    with urllib.request.urlopen(request, timeout=30, context=context) as response:
        return response.read()


def fetch_latest() -> dict:
    if not bpy.app.online_access:
        raise ValueError("turn on Allow Online Access first (Edit > Preferences > System > Network)")
    try:
        data = json.loads(_get(INDEX_URL))
        return next(e for e in data["data"] if e["id"] == PKG_ID)
    except (OSError, ValueError, KeyError, StopIteration) as e:
        raise ValueError(f"could not read the update list from GitHub ({e or type(e).__name__})")


def download(entry: dict) -> str:
    """The release zip, checked against the size and fingerprint the update list gives."""
    url = entry["archive_url"]
    if not url.startswith(DOWNLOADS):
        raise ValueError(f"the update list points somewhere unexpected: {url}")
    try:
        data = _get(url)
    except OSError as e:
        raise ValueError(f"the download failed ({e})")
    if len(data) != entry["archive_size"] or "sha256:" + hashlib.sha256(data).hexdigest() != entry["archive_hash"]:
        raise ValueError("the download does not match the update list (try again in a few minutes)")
    path = os.path.join(tempfile.mkdtemp(prefix="sollumz_update_"), url.rsplit("/", 1)[1])
    with open(path, "wb") as f:
        f.write(data)
    return path


def install_soon(path: str, repository: str, name: str):
    """Install once the calling operator has finished: installing unloads this very add-on."""
    def install():
        def say(title, text):
            bpy.context.window_manager.popup_menu(lambda menu, _: menu.layout.label(text=text), title=title,
                                                  icon="INFO")

        try:
            result = bpy.ops.extensions.package_install_files("EXEC_DEFAULT", filepath=path, repo=repository,
                                                              enable_on_install=True)
        except RuntimeError as e:
            result = {"CANCELLED"}
            print(f"Sollumz RDR update failed: {e}")
        if not bpy.app.background:
            if "FINISHED" in result:
                say("Sollumz RDR updated", f"Version {name} is installed. Restart Blender to finish.")
            else:
                say("Sollumz RDR was not updated", "Install the zip with Get Extensions > Install from Disk.")
        return None

    bpy.app.timers.register(install, first_interval=0.1)


class SOLLUMZ_OT_rdr_update_check(Operator):
    bl_idname = "sollumz.rdr_update_check"
    bl_label = "Check for Updates"
    bl_description = "Ask the fork's GitHub page whether there is a newer version"

    def execute(self, context):
        try:
            _state["latest"] = latest = fetch_latest()
        except ValueError as e:
            self.report({"ERROR"}, f"Update check: {e}")
            return {"CANCELLED"}
        if version_key(latest["version"]) > version_key(installed_version()):
            self.report({"INFO"}, f"Version {label(latest['version'])} is out")
        else:
            self.report({"INFO"}, "You have the latest version")
        return {"FINISHED"}


class SOLLUMZ_OT_rdr_update_install(Operator):
    bl_idname = "sollumz.rdr_update_install"
    bl_label = "Install Update"
    bl_description = "Download the newer version from GitHub and install it over this one. Your settings are kept"

    def invoke(self, context, event):
        return context.window_manager.invoke_confirm(self, event)

    def execute(self, context):
        from .ydr import rdr_cloth_preview

        repository = own_repository()
        latest = _state.get("latest")
        if repository is None or repository.use_remote_url or latest is None:
            self.report({"ERROR"}, "Update: check for updates first")
            return {"CANCELLED"}
        if context.window:
            context.window.cursor_set("WAIT")
        try:
            path = download(latest)
        except ValueError as e:
            self.report({"ERROR"}, f"Update: {e}")
            return {"CANCELLED"}
        finally:
            if context.window:
                context.window.cursor_set("DEFAULT")
        rdr_cloth_preview.stop(context)
        logger.info(f"Installing Sollumz RDR {label(latest['version'])}")
        install_soon(path, repository.module, label(latest["version"]))
        return {"FINISHED"}


def _newer() -> Optional[dict]:
    latest = _state.get("latest")
    if latest is not None and version_key(latest["version"]) > version_key(installed_version()):
        return latest
    return None


def draw(layout, context):
    current = installed_version()
    row = layout.split(factor=0.35)
    row.label(text=f"Version {label(current)}")
    row.operator(SOLLUMZ_OT_rdr_update_check.bl_idname, icon="FILE_REFRESH")
    if "latest" not in _state:
        return
    newer = _newer()
    if newer is None:
        layout.label(text="You have the latest version", icon="CHECKMARK")
        return
    repository = own_repository()
    if repository is not None and not repository.use_remote_url:
        layout.operator(SOLLUMZ_OT_rdr_update_install.bl_idname, icon="IMPORT",
                        text=f"Update to {label(newer['version'])}")
    elif repository is not None:
        layout.label(text=f"{label(newer['version'])} is out: update it in Get Extensions", icon="INFO")
    else:
        layout.label(text=f"{label(newer['version'])} is out on GitHub", icon="INFO")

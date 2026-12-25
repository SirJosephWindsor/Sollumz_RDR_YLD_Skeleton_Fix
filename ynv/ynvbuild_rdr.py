"""Game .ynv from an exported .ynv.xml, through the user's own CodeX or OpenRDR2 (Game Files Tool).

Neither touches the game. CodeX is run by the add-on's helper that also builds .ycd files
(source in dev/rdr_ycd_helper).
"""
import os
import shutil
import subprocess
import tempfile
from typing import Optional

from .. import logger
from ..ycd.rdr_ycd_build import HELPER_EXE

_TIMEOUT = 300


def build(xml_path: str) -> Optional[str]:
    """Write <name>.ynv next to <name>.ynv.xml. Returns its path, or None (with a warning)."""
    from ..ydr.rdr_game_files import tool

    out = xml_path[:-len(".xml")]
    which = tool()
    try:
        if which == "OPENRDR2":
            error = _openrdr2(xml_path, out)
        elif which == "CODEX":
            error = _codex(xml_path, out)
        else:
            error = "set the CodeX Folder or the OpenRDR2 Folder in the Sollumz import settings (RDR2 Textures)"
    except (OSError, subprocess.TimeoutExpired) as ex:
        error = str(ex)
    if error:
        # both ways only write the file when it worked, so one that is there is from before
        stale = " The .ynv already in that folder is from an earlier export." if os.path.isfile(out) else ""
        logger.warning(f"'{os.path.basename(out)}' was not built: {error.rstrip('.')}. The .ynv.xml was exported."
                       f"{stale}")
        return None
    logger.info(f"Built the game .ynv: {out}")
    return out


def _openrdr2(xml_path: str, out: str) -> Optional[str]:
    """None when it worked, otherwise what went wrong."""
    from ..ydr.rdr_game_files import openrdr2_cli, _run

    temp = tempfile.mkdtemp(prefix="sz_rdr_ynv_")
    try:
        text = _run([openrdr2_cli(), "build", temp, xml_path])
        made = os.path.join(temp, os.path.basename(out))
        if not os.path.isfile(made):
            return f"OpenRDR2 wrote no file: {text.strip()[-400:]}"
        shutil.move(made, out)
        return None
    finally:
        shutil.rmtree(temp, ignore_errors=True)


def _codex(xml_path: str, out: str) -> Optional[str]:
    """None when it worked, otherwise what went wrong."""
    from ..ydr.rdr_textures import codex_folder

    if not os.path.isfile(HELPER_EXE):
        return f"the add-on's CodeX helper is missing ({HELPER_EXE})"
    before = os.path.getmtime(out) if os.path.isfile(out) else None
    env = dict(os.environ)
    env.setdefault("DOTNET_ROLL_FORWARD", "Major")   # built for .NET 10; run on a newer one too
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    result = subprocess.run([HELPER_EXE, "ynv", xml_path, out, f"codex={codex_folder()}"], capture_output=True,
                            text=True, timeout=_TIMEOUT, creationflags=flags, env=env)
    text = (result.stdout or "") + (result.stderr or "")
    ok = any(line.startswith("OK ") for line in text.splitlines())
    if result.returncode != 0 or not ok or not os.path.isfile(out) or os.path.getmtime(out) == before:
        detail = next((line for line in text.splitlines() if line.startswith("ERROR")), text.strip()[-400:])
        if "System.Runtime" in text or "framework" in text.lower():
            detail += " (the helper needs the .NET 10 runtime, which CodeX 29 also uses)"
        return detail or "CodeX wrote no file"
    return None

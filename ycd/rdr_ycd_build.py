"""Game-ready RDR2 .ycd from an exported .ycd.xml, through the user's own CodeX.

CodeX's own XML import writes clip dictionaries the game cannot use (clips filed under the
wrong lookup key, compressed channels it cannot rebuild, empty animation names). The add-on's
helper (rdr_data/ycd_helper/sz_rdr_ycd.exe, source in dev/rdr_ycd_helper) loads the user's
CodeX libraries and writes the file with those corrected. It never touches the game.
"""

import os
import subprocess
from typing import Optional

from .. import logger

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "rdr_data")
HELPER_EXE = os.path.join(DATA_DIR, "ycd_helper", "sz_rdr_ycd.exe")
_TIMEOUT = 300


def to_xml(ycd_path: str, xml_path: str) -> bool:
    """Game .ycd -> .ycd.xml through the helper: CodeX's export with the game's IncrementalFloat
    channels decoded correctly (CodeX's own XML has impossible values in a third of the
    game's rotations). Returns False (with a warning) when it could not be done."""
    from ..ydr.rdr_textures import codex_folder

    if not os.path.isfile(HELPER_EXE):
        logger.warning(f"Cannot read '{os.path.basename(ycd_path)}': the add-on's animation helper is missing.")
        return False
    codex = codex_folder()
    if codex is None:
        logger.warning(f"Cannot read '{os.path.basename(ycd_path)}': CodeX was not found. Set the CodeX folder in "
                       "the Sollumz import settings (RDR2 Textures).")
        return False
    env = dict(os.environ)
    env.setdefault("DOTNET_ROLL_FORWARD", "Major")
    try:
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        result = subprocess.run([HELPER_EXE, "toxml", ycd_path, xml_path, f"codex={codex}"], capture_output=True,
                                text=True, timeout=_TIMEOUT, creationflags=flags, env=env)
    except (OSError, subprocess.TimeoutExpired) as ex:
        logger.warning(f"Cannot read '{os.path.basename(ycd_path)}': {ex}")
        return False
    text = (result.stdout or "") + (result.stderr or "")
    if result.returncode != 0 or not os.path.isfile(xml_path):
        detail = next((line for line in text.splitlines() if line.startswith("ERROR")), text.strip()[-400:])
        logger.warning(f"Cannot read '{os.path.basename(ycd_path)}': {detail}")
        return False
    return True


def ycd_path_for(xml_path: str) -> str:
    return xml_path[:-4] if xml_path.lower().endswith(".xml") else xml_path + ".ycd"


def build(xml_path: str, compress: bool = True) -> Optional[str]:
    """Write <name>.ycd next to <name>.ycd.xml. Returns its path, or None (with a warning)."""
    from ..ydr.rdr_textures import codex_folder

    if not os.path.isfile(HELPER_EXE):
        logger.warning("The game .ycd was not built: the add-on's animation helper is missing "
                       f"({HELPER_EXE}). The .ycd.xml was exported.")
        return None
    codex = codex_folder()
    if codex is None:
        logger.warning("The game .ycd was not built: CodeX was not found. Set the CodeX folder in the "
                       "Sollumz import settings (RDR2 Textures). The .ycd.xml was exported; do not convert "
                       "it with CodeX itself, the game cannot use that file.")
        return None
    out = ycd_path_for(xml_path)
    args = [HELPER_EXE, "ycd", xml_path, out] + ([] if compress else ["raw"]) + [f"codex={codex}"]
    env = dict(os.environ)
    env.setdefault("DOTNET_ROLL_FORWARD", "Major")   # built for .NET 10; run on a newer one too
    try:
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        result = subprocess.run(args, capture_output=True, text=True, timeout=_TIMEOUT,
                                creationflags=flags, env=env)
    except (OSError, subprocess.TimeoutExpired) as ex:
        logger.warning(f"The game .ycd was not built: {ex}")
        return None
    text = (result.stdout or "") + (result.stderr or "")
    ok = [line for line in text.splitlines() if line.startswith("OK ")]
    if result.returncode != 0 or not ok or not os.path.isfile(out):
        detail = next((line for line in text.splitlines() if line.startswith("ERROR")), text.strip()[-400:])
        if "System.Runtime" in text or "framework" in text.lower():
            detail += " (the helper needs the .NET 10 runtime, which CodeX 29 also uses)"
        logger.warning(f"The game .ycd was not built: {detail}")
        return None
    logger.info(f"Built the game .ycd: {out}")
    return out

"""RDR2: find a drawable's cloth (.yld) in the game when it is not next to the .ydd.

Every cloth file in the game is named after the drawable it belongs to -- for a merged
ped that is the item inside the merge (cs_famousgunslinger_04_ms1_coat_000.yld next to
cs_famousgunslinger_04_ms1_merge.ydd), not the merge. rdr_data/rdr_ylds.json.xz (built by
Sollumz Test Files/_harness/_build_yld_index.py) lists where each one lives. Drawables that
have cloth-driven vertices but no cloth item from the import folder are looked up there,
exported through the user's CodeX with the bundled helper into the cache (Texture Cache
folder, "cloth" subfolder), and imported as if the .yld.xml had been next to the .ydd.

Many items have several copies: the base game's and updated ones in DLC patch packs, and
they are not interchangeable (accs_mr1_033: 1459 vs 813 items). The copy used is the one
whose list of cloth-driven positions (MorphController) fits the drawable's cloth-driven
vertices, newest first; if none fits (the .ydd was edited) the closest one, with a warning.

Nothing here writes to the game; without CodeX the import simply has no cloth, as before.
"""

import json
import lzma
import os
import re
import shutil
import subprocess
import tempfile
from functools import lru_cache
from typing import Iterable, Optional

import numpy as np

from .. import logger
from ..ydr import rdr_textures

INDEX_FILE = os.path.join(rdr_textures.DATA_DIR, "rdr_ylds.json.xz")

# A copy fits when every cloth-driven vertex of the drawable is this close (metres) to the
# copy's list of them. Merged peds store positions about 1e-4 off that list.
FIT_TOLERANCE = 1e-3


@lru_cache(maxsize=1)
def _index() -> dict:
    with lzma.open(INDEX_FILE, "rt", encoding="utf-8") as f:
        return json.load(f)


def available() -> bool:
    return os.path.isfile(INDEX_FILE) and os.path.isfile(rdr_textures.HELPER_EXE)


def cache_dir() -> str:
    return os.path.join(rdr_textures.cache_dir(), "cloth")


def drawable_names(drawable_xml) -> list[str]:
    """Names a drawable may have its cloth file under: in a merge the item name is in
    <Hash> (<Name> is the merge's own); unnamed ones are hash_XXXXXXXX."""
    names = []
    for raw in (getattr(drawable_xml, "hash", None), getattr(drawable_xml, "name", None)):
        name = str(raw or "").strip().lower()
        if name.endswith(".#dd"):
            name = name[:-4]
        if not name:
            continue
        m = re.fullmatch(r"(?:hash_|0x)([0-9a-f]{1,8})", name)
        if m:
            name = _index().get("hashes", {}).get(m.group(1).zfill(8), "")
        if name and name not in names:
            names.append(name)
    return names


def cloth_points(drawable_xml) -> Optional[tuple[np.ndarray, int]]:
    """(positions of the drawable's cloth-driven vertices, highest sim vertex they use),
    from its high LOD, or None if it has none (then it needs no cloth file)."""
    points, max_index = [], -1
    lods = getattr(drawable_xml, "drawable_models_high", None)
    models = getattr(lods, "models", lods) or []
    for model in models:
        for geom in getattr(model, "geometries", None) or []:
            data = getattr(geom, "vertices", None)          # RDR2 geometry
            if data is None or not hasattr(data, "dtype"):
                data = getattr(getattr(geom, "vertex_buffer", None), "data", None)
            if data is None or data.dtype.names is None or "BlendIndices" not in data.dtype.names or "BlendWeights" not in data.dtype.names:
                continue
            indices = np.asarray(data["BlendIndices"], dtype=np.int64)
            total = np.asarray(data["BlendWeights"], dtype=np.int64).sum(axis=1)
            if "BlendWeights1" in data.dtype.names:
                total = total + np.asarray(data["BlendWeights1"], dtype=np.int64).sum(axis=1)
            mask = (indices[:, 0] == 255) & (total != 255)
            if "BlendIndices1" in data.dtype.names:
                # sim vertices past 255: high byte in the second index set
                indices = indices.copy()
                indices[:, 1:4] += 256 * np.asarray(data["BlendIndices1"], dtype=np.int64)[:, 1:4]
            if mask.any():
                points.append(np.asarray(data["Position"], dtype=np.float64)[mask])
                max_index = max(max_index, int(indices[mask][:, 1:4].max()))
    if not points:
        return None
    return np.concatenate(points), max_index


def _cached_file(archive_path: str) -> str:
    """Where a copy is kept: one folder per archive, so copies never overwrite each other,
    and the file keeps the game's name (export writes the yld under that name)."""
    import hashlib

    folder, name = archive_path.rsplit("\\", 1)
    parts = folder.lower().split("\\")
    pack = parts[parts.index("dlcpacks") + 1] if "dlcpacks" in parts else parts[0].replace(".rpf", "")
    key = f"{pack}_{hashlib.md5(folder.lower().encode('utf-8')).hexdigest()[:8]}"   # short: Windows paths max 260
    return os.path.join(cache_dir(), key, name + ".xml")


def _fetch(archive_paths: Iterable[str]) -> None:
    """Export the copies not cached yet through CodeX. Never raises."""
    missing = [p for p in dict.fromkeys(archive_paths) if not os.path.isfile(_cached_file(p))]
    if not missing:
        return
    args = rdr_textures.helper_args()
    if args is None:
        logger.warning(f"{len(missing)} cloth file(s) could not be imported from the game.")
        return
    temp = tempfile.mkdtemp(prefix="sz_rdr_cloth_")
    list_file = os.path.join(temp, "list.txt")
    try:
        with open(list_file, "w", encoding="utf-8") as f:
            f.write("\n".join(missing))
        logger.info(f"Fetching {len(missing)} cloth file(s) from the game through CodeX...")
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        result = subprocess.run([rdr_textures.HELPER_EXE, "files", os.path.join(temp, "out"), list_file] + args,
                                capture_output=True, text=True,
                                timeout=600, creationflags=flags, env=rdr_textures.helper_env())
        for line in (result.stdout or "").splitlines():
            if line.startswith("OK ") and "\t" in line:
                path, written = line[3:].split("\t", 1)
                dest = _cached_file(path)
                os.makedirs(os.path.dirname(dest), exist_ok=True)
                shutil.move(written, dest)
            elif line.startswith(("FAIL", "ERROR")):
                logger.warning(f"Cloth fetch: {line}")
    except Exception as e:
        logger.warning(f"Could not fetch cloth files from the game: {e}")
    finally:
        shutil.rmtree(temp, ignore_errors=True)


def _cloth_item(path: str, names: list[str]):
    """(cloth item element, sim vertex count, cloth-driven positions) from a cached copy."""
    from xml.etree import ElementTree as ET
    from ..ydr.rdr_cloth_binding import _parse_morph_positions

    try:
        root = ET.parse(path).getroot()
    except Exception:
        return None
    clothes = root.find("Clothes")
    for item in (clothes.findall("Item") if clothes is not None else []):
        name = (item.findtext("Name") or "").strip().lower()
        ctrl = item.find("Controller")
        if name in names and ctrl is not None:
            verts = ctrl.find("VerletCloth1/Vertices")
            sim_count = len(verts) if verts is not None else 0
            return item, sim_count, _parse_morph_positions(ctrl.find("MorphController"))
    return None


def _pick(names: list[str], points: np.ndarray, max_index: int, copies: list[str]) -> Optional[str]:
    from ..ydr.rdr_cloth_binding import nearest_distances

    fits, others = [], []
    for archive_path in copies:          # oldest first, as the game layers them
        path = _cached_file(archive_path)
        found = _cloth_item(path, names) if os.path.isfile(path) else None
        if found is None:
            continue
        _, sim_count, morph = found
        if sim_count <= max_index:
            continue                     # the drawable points at sim vertices this copy lacks
        if len(morph):
            dist = nearest_distances(points, morph)
            (fits if dist.max() <= FIT_TOLERANCE else others).append((archive_path, path, float(np.median(dist))))
        else:
            others.append((archive_path, path, float("inf")))
    if fits:
        return fits[-1][1]               # newest copy that fits
    if others:
        best = min(others, key=lambda e: e[2])
        logger.warning(f"Cloth '{names[0]}': no copy in the game matches this drawable exactly (was it "
                       f"edited?); using the closest one, {best[0]}.")
        return best[1]
    return None


def find_game_cloth(drawables, matched_names: set[str]) -> list:
    """Cloth items from the game for the drawables that have cloth-driven vertices but no
    cloth item yet (matched_names: lower-case names already covered)."""
    from xml.etree import ElementTree as ET
    from ..cwxml.cloth import RDR2ClothDictionary

    if not available():
        return []
    ylds = _index().get("ylds", {})
    wanted = []                          # (names, points, max index, copies)
    for drawable in drawables:
        names = drawable_names(drawable)
        if not names or any(n in matched_names for n in names):
            continue
        name = next((n for n in names if n in ylds), None)
        if name is None:
            continue
        cloth = cloth_points(drawable)
        if cloth is None:
            continue
        wanted.append(([name] + [n for n in names if n != name], cloth[0], cloth[1], ylds[name]))
    if not wanted:
        return []

    _fetch(p for *_, copies in wanted for p in copies)

    items = []
    for names, points, max_index, copies in wanted:
        path = _pick(names, points, max_index, copies)
        if path is None:
            if any(os.path.isfile(_cached_file(p)) for p in copies):
                logger.warning(f"Cloth '{names[0]}' is in the game but none of its copies could be used.")
            continue
        try:
            loaded = RDR2ClothDictionary.from_xml(ET.parse(path).getroot())
        except Exception as e:
            logger.warning(f"Could not read cloth file {path}: {e}")
            continue
        for item in loaded:
            if (item.name or "").lower() in names:
                item._yld_source_path = path
                items.append(item)
                logger.info(f"Cloth '{item.name}': imported from the game ({path}).")
    return items

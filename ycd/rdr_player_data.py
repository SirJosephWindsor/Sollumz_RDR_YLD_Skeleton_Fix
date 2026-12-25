"""RDR2 Animation Player: finding, fetching and sampling clips (no posing here).

The game's clip dictionaries are listed in rdr_data/rdr_ycds.json.xz (built by Sollumz Test
Files/_harness/_build_ycd_index.py) as {folder: [names]}. One is fetched into the texture
cache's "anims2" folder through CodeX (the ycd helper's "grab") or OpenRDR2 the first time it
is chosen.

A game clip is a window into up to three long animations that run side by side (body, face and
other channels): each link has a start, an end and a speed. sample() reads only the frames a
clip needs, at the game's 30 frames a second.
"""

import json
import lzma
import os
import shutil
import subprocess
import tempfile
import xml.etree.ElementTree as ET
from functools import lru_cache
from typing import Optional

import numpy as np

from .. import logger
from ..cwxml import clipdictionary as ycdxml
from ..sollumz_properties import SollumzGame, set_import_export_current_game
from ..ydr import rdr_textures
from . import rdr_tracks, rdr_ycd_build

INDEX_FILE = os.path.join(rdr_textures.DATA_DIR, "rdr_ycds.json.xz")
FPS = 30.0
POSITION, ROTATION, SCALE, MOVER_POSITION, MOVER_ROTATION, FACE = 0, 1, 2, 5, 6, 25
BONE_TRACKS = (POSITION, ROTATION, SCALE, MOVER_POSITION, MOVER_ROTATION)


# ---- the game's list -------------------------------------------------------------------

@lru_cache(maxsize=1)
def index() -> list[tuple[str, str]]:
    """[(dictionary name, folder)], shortest names first."""
    if not os.path.isfile(INDEX_FILE):
        return []
    with lzma.open(INDEX_FILE, "rt", encoding="utf-8") as f:
        data = json.load(f)
    return sorted(((n, folder) for folder, names in data.items() for n in names), key=lambda e: (len(e[0]), e[0]))


def search(text: str, limit: int = 200) -> tuple[list[tuple[str, str]], int]:
    """(the first `limit` dictionaries whose name has every word of text, how many there are)."""
    words = text.lower().split()
    if not words:
        return [], 0
    found = [e for e in index() if all(w in e[0].lower() for w in words)]
    return found[:limit], len(found)


# ---- fetching --------------------------------------------------------------------------

def cache_dir() -> str:
    # "anims2": XML cached in "anims" lacks the frame timing of indirect channels
    return os.path.join(rdr_textures.cache_dir(), "anims2")


def fetch(name: str, folder: str) -> str:
    """The dictionary's XML, taken from the game when it is not cached. Raises RuntimeError."""
    from ..ydr.rdr_game_files import tool, _openrdr2_export_requested

    target = os.path.join(cache_dir(), folder.replace("/", "_"), name + ".ycd.xml")
    if os.path.isfile(target):
        return target
    which = tool()
    if which is None:
        raise RuntimeError("CodeX or OpenRDR2 is needed to take animations from the game (see the import settings)")
    path = f"{folder}/{name}.ycd"
    os.makedirs(os.path.dirname(target), exist_ok=True)
    temp = tempfile.mkdtemp(prefix="sz_rdr_anim_")
    try:
        made = None
        if which == "CODEX":
            made, why = _grab(temp, path)
        else:
            why = "not exported"
            for _, xml, line in _openrdr2_export_requested(temp, [path.replace("/", "\\")]):
                made, why = (xml, why) if xml else (made, line)
        if not made or not os.path.isfile(made):
            raise RuntimeError(f"Could not get {name}.ycd from the game: {why}")
        shutil.move(made, target)
    finally:
        shutil.rmtree(temp, ignore_errors=True)
    return target


def _grab(out: str, path: str) -> tuple[Optional[str], str]:
    """(XML file or None, why not) from the ycd helper's grab."""
    args = rdr_textures.helper_args()
    if args is None or not os.path.isfile(rdr_ycd_build.HELPER_EXE):
        return None, "CodeX, the game folder or the add-on's animation helper is missing"
    listing = os.path.join(out, "list.txt")
    with open(listing, "w", encoding="utf-8") as f:
        f.write(path)
    env = dict(os.environ)
    env.setdefault("DOTNET_ROLL_FORWARD", "Major")     # built for .NET 10, like current CodeX
    try:
        result = subprocess.run([rdr_ycd_build.HELPER_EXE, "grab", out, listing] + args, capture_output=True,
                                text=True, encoding="utf-8", errors="replace", timeout=600,
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0), env=env)
    except (OSError, subprocess.TimeoutExpired) as e:
        return None, str(e)
    text = (result.stdout or "") + (result.stderr or "")
    for line in text.splitlines():
        if line.startswith("OK ") and "\t" in line:
            return line.split("\t", 1)[1], ""
    why = next((line for line in text.splitlines() if line.startswith(("FAIL", "ERROR"))), text.strip()[-300:])
    if "framework" in text.lower() and "install" in text.lower():
        why += " (the helper needs the .NET 10 runtime, which CodeX 29 also uses)"
    return None, why


def xml_of(filepath: str) -> str:
    """The XML of the user's own .ycd or .ycd.xml. Raises RuntimeError."""
    if filepath.lower().endswith(".xml"):
        return filepath
    stat = os.stat(filepath)
    name = os.path.basename(filepath)[:-4]
    target = os.path.join(cache_dir(), "files", f"{name}_{stat.st_size}_{int(stat.st_mtime)}.ycd.xml")
    if not os.path.isfile(target):
        os.makedirs(os.path.dirname(target), exist_ok=True)
        if not rdr_ycd_build.to_xml(filepath, target):
            raise RuntimeError(f"Could not read {os.path.basename(filepath)} (see the system console)")
    return target


# ---- a dictionary ----------------------------------------------------------------------

class Dictionary:
    """The clips of a .ycd.xml; animations are parsed when a clip needs them."""

    def __init__(self, path: str):
        root = ET.parse(path).getroot()
        if root.tag != "RDR2ClipDictionary":
            raise RuntimeError("Not an RDR2 animation file")
        set_import_export_current_game(SollumzGame.RDR)
        clips = root.find("Clips")
        self.clips = {}         # name -> [(seconds, [(animation, start, end, speed)])] one entry per part
        for clip in ([] if clips is None else ycdxml.RDRClipsList.from_xml(clips).value):
            name = clip.hash or clip.name
            name = name.replace("pack:/", "").removesuffix(".clip")
            parts = []
            if isinstance(clip, ycdxml.RDRMultiClip):
                for part in clip.parts:
                    links = [(a.animation_hash, a.start_time, a.end_time, a.rate or 1.0) for a in part.clips]
                    parts.append((float(part.duration), links))
            elif hasattr(clip, "animations"):
                links = [(a.animation_hash, a.start_time, a.end_time, 1.0) for a in clip.animations]
                parts.append((float(clip.duration), links))
            else:
                rate = clip.rate or 1.0
                parts.append((float(clip.end_time - clip.start_time) / rate,
                              [(clip.animation_hash, clip.start_time, clip.end_time, rate)]))
            self.clips[name] = parts
        self._elements = {}
        for anim_dict in root.findall("AnimDict"):
            for element in anim_dict.find("Animations"):
                key = (element.findtext("Name") or "").removeprefix("pack:/").removesuffix(".anim")
                self._elements[key] = element
        self._animations = {}

    def seconds(self, clip: str) -> float:
        return sum(p[0] for p in self.clips.get(clip, []))

    def animation(self, name: str):
        if name not in self._animations:
            element = self._elements.get(name)
            if element is None:
                return None
            set_import_export_current_game(SollumzGame.RDR)
            self._animations[name] = ycdxml.RDRAnimation.from_xml(element)
        return self._animations[name]

    def contents(self, clip: str) -> tuple[bool, bool]:
        """(the clip moves bones, the clip has face controls)."""
        bones = face = False
        for _, links in self.clips.get(clip, []):
            for name, *_ in links:
                element = self._elements.get(name)
                ids = None if element is None else element.find("BoneIds")
                for item in ([] if ids is None else ids):
                    track = item.find("TrackId")
                    if track is None:
                        continue
                    value = int(track.get("value"))
                    bones = bones or value in BONE_TRACKS
                    face = face or value == FACE
        return bones, face


@lru_cache(maxsize=4)
def _load(path: str, mtime: float) -> Dictionary:
    return Dictionary(path)


def load(path: str) -> Dictionary:
    return _load(path, os.path.getmtime(path))


# ---- sampling --------------------------------------------------------------------------

class Sample:
    """A clip at 30 frames a second.

    bones: {(bone tag, track): array (frames, 3 or 4)}, rotations as (w, x, y, z);
    face: {control id: array (frames, 2)}; most controls are one number, some (the jaw) two."""

    def __init__(self, frames: int):
        self.frames = frames
        self.bones: dict = {}
        self.face: dict = {}


def _frames_of(animation):
    """A reader for one animation: (track index, frame) -> (kind, components)."""
    sequences = list(animation.sequences)
    datas = [list(s.sequence_data) for s in sequences]
    limit = int(animation.sequence_frame_limit) if len(sequences) > 1 else int(animation.frame_count) + 30
    limit = max(limit, 1)

    def read(index: int, frame: int):
        s = min(frame // limit, len(sequences) - 1)
        if index >= len(datas[s]):
            return None
        kind, components, _ = rdr_tracks._track_frame(datas[s][index], frame - s * limit)
        return kind, components
    return read


def sample(dictionary: Dictionary, clip: str) -> Sample:
    parts = dictionary.clips.get(clip)
    if not parts:
        raise RuntimeError(f"No clip '{clip}' in this file")
    counts = [max(int(round(seconds * FPS)), 1) for seconds, _ in parts]
    counts[-1] += 1                 # the last frame of the clip as well
    out = Sample(sum(counts))
    offset = 0
    for (seconds, links), count in zip(parts, counts):
        for name, start, end, speed in links:
            animation = dictionary.animation(name)
            if animation is None:
                logger.warning(f"Clip '{clip}' links to '{name}', which the file does not have.")
                continue
            last = max(int(animation.frame_count) - 1, 0)
            duration = float(animation.duration) or 1.0
            times = np.minimum(start + np.arange(count) / FPS * speed, max(end, start))
            positions = np.clip(times / duration * last, 0.0, last)
            low = np.floor(positions + 1e-4).astype(int)
            high = np.minimum(low + 1, last)
            blend = np.clip(positions - low, 0.0, 1.0)
            read = _frames_of(animation)
            for index, bone in enumerate(animation.bone_ids):
                track = int(bone.track)
                if track not in BONE_TRACKS and track != FACE:
                    continue
                values = _sample_track(read, index, track, low, high, blend)
                if values is None:
                    continue
                if track == FACE:
                    column = out.face.setdefault(int(bone.bone_id), np.zeros((out.frames, 2)))
                    column[offset:offset + count] = values
                else:
                    key = (int(bone.bone_id), track)
                    if key not in out.bones:
                        out.bones[key] = np.tile(values[0], (out.frames, 1))
                    out.bones[key][offset:offset + count] = values
                    out.bones[key][offset + count:] = values[-1]
        offset += count
    return out


def _sample_track(read, index, track, low, high, blend) -> Optional[np.ndarray]:
    rotation = track in (ROTATION, MOVER_ROTATION)
    cache = {}

    def at(frame):
        value = cache.get(frame)
        if value is None:
            got = read(index, frame)
            if got is None:
                return None
            components = got[1]
            # the four float layout is for helper rotations Blender cannot show, except the
            # mover's, which is a whole quaternion stored that way
            if got[0] == "c2" and not (track == MOVER_ROTATION and len(components) == 4
                                       and abs(np.linalg.norm(components) - 1.0) < 0.01):
                return None
            if rotation:
                if len(components) < 4:
                    return None
                x, y, z, w = components[:4]
                value = np.array((w, x, y, z), dtype=float)
            elif track == FACE:
                value = np.array((list(components) + [0.0, 0.0])[:2], dtype=float)
            else:
                value = np.array((list(components) + [0.0, 0.0, 0.0])[:3], dtype=float)
            cache[frame] = value
        return value

    rows = []
    for a, b, t in zip(low.tolist(), high.tolist(), blend.tolist()):
        first = at(a)
        if first is None:
            return None
        if t > 1e-4 and b != a:
            second = at(b)
            if rotation and float(np.dot(first, second)) < 0:
                second = -second
            first = first + (second - first) * t
            if rotation:
                first = first / (np.linalg.norm(first) or 1.0)
        rows.append(first)
    return np.array(rows)

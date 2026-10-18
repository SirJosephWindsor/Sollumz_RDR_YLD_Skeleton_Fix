"""Built-in RDR2 meta_base skeletons, and picking the right one for a drawable dictionary.

The add-on ships every meta_base_*.yft.xml of the game, unmodified (rdr_data/
meta_base_skeletons.tar.xz, built by Sollumz Test Files/_harness/_build_rdr_data.py),
plus an index of which ped model wears which drawable (the game's per-ped outfit files,
metapeds*.rpf) and which skeleton each ped model uses (metapeds.ymt FragName).

A meta_base file next to the .ydd.xml always wins, as before; the built-in ones are
only used when the folder has none. Choosing one:

1. the ped model the drawables belong to, from the outfit index or the name
   (cs_dutch_ms1_hat_000 -> cs_dutch, player_zero_coat_009 -> player_zero), mapped to
   the skeleton the game loads for it (metapeds.ymt FragName: cs_dutch -> meta_base_dutch,
   cs_javierescuella -> meta_base_javier), or by name for peds the game does not list;
2. the generic skeleton for the item's gender: _mr1_/_ms1_ male, _fr1_/_fs1_ female,
   mp_ items the MP ones;
3. meta_base_male.

Every candidate is checked against the bone tags the drawables are weighted to: the first
one that has all of them is used, so a wrong guess cannot silently leave bones missing.

Face bones are not in any meta_base skeleton: a ped's head drawable carries them (a 10-bone
neck skeleton and a 178-bone FACIAL_ extra skeleton), and beards, moustaches and the like
are weighted to them without carrying them. When such an item is imported without its head,
the face rig is added from rdr_data/face_rigs.json.xz (built by Sollumz Test Files/_harness/
_build_face_rigs.py): the ped's own if it is there, otherwise a male or female one. Every
head has the same bones and tags; only their positions differ, by a couple of centimetres.
"""

import io
import json
import lzma
import os
import re
import tarfile
from functools import lru_cache
from typing import Optional

from .. import logger

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "rdr_data")
SKELETON_ARCHIVE = os.path.join(DATA_DIR, "meta_base_skeletons.tar.xz")
INDEX_FILE = os.path.join(DATA_DIR, "rdr_index.json.xz")
FACE_RIG_FILE = os.path.join(DATA_DIR, "face_rigs.json.xz")

# <model>_<gender><kind><n>_<item>: cs_dutch_ms1_hat_000, a_m_m_..._mr1_..., cs_mary_fs1_...
_MODEL_PREFIX = re.compile(r"^(.*?)_(?:m|f)(?:r|s)\d+_")
_FEMALE_MARK = re.compile(r"(?:^|_)f(?:r|s)\d+(?:_|$)")
_MALE_MARK = re.compile(r"(?:^|_)m(?:r|s)\d+(?:_|$)")
_FEMALE_MODEL = re.compile(r"^(?:mp_)?[a-z]+_f_")


def builtin_available() -> bool:
    return os.path.isfile(SKELETON_ARCHIVE) and os.path.isfile(INDEX_FILE)


@lru_cache(maxsize=1)
def _index() -> dict:
    with lzma.open(INDEX_FILE, "rt", encoding="utf-8") as f:
        data = json.load(f)
    data["skeleton_tags"] = {name: set(tags) for name, tags in data["skeletons"].items()}
    return data


def skeleton_names() -> set[str]:
    return set(_index()["skeletons"])


def load_skeleton_xml(name: str) -> Optional[bytes]:
    member = f"{name.lower()}.yft.xml"
    with tarfile.open(SKELETON_ARCHIVE, "r:xz") as tar:
        try:
            f = tar.extractfile(member)
        except KeyError:
            return None
        return f.read() if f is not None else None


def load_skeleton_fragment(name: str):
    """The built-in meta_base skeleton as a Fragment, exactly as if read from a .yft.xml."""
    from xml.etree import ElementTree as ET
    from ..cwxml.fragment_RDR import RDRFragment
    from ..sollumz_properties import SollumzGame, set_import_export_current_game

    data = load_skeleton_xml(name)
    if data is None:
        return None
    set_import_export_current_game(SollumzGame.RDR)
    return RDRFragment.from_xml(ET.ElementTree(ET.fromstring(data)).getroot())


def _skeleton_for_model(model: str, names: set[str]) -> Optional[str]:
    model = model.lower()
    # The game's own answer: metapeds.ymt FragName (cs_javierescuella -> meta_base_javier,
    # cs_joebutler -> meta_base_genstorymale, player_three -> meta_base_player).
    frag = _index().get("models", {}).get(model)
    if frag and frag in names:
        return frag
    # Models the game file does not list (modded peds): go by the name.
    candidates = [model]
    if model.startswith("cs_"):
        candidates.append(model[3:])
    if model.startswith("a_c_"):
        candidates.append(model[4:])
    if model.startswith("player_zero"):
        candidates.append("player")
    for c in candidates:
        for variant in (c, c.replace("_", "")):
            if f"meta_base_{variant}" in names:
                return f"meta_base_{variant}"
    return None


def _model_from_name(name: str) -> Optional[str]:
    name = name.lower()
    if name.startswith("player_zero"):
        return "player_zero"
    if name.startswith("player_three"):
        return "player_three"
    m = _MODEL_PREFIX.match(name)
    return m.group(1) if m else None


def drawable_required_tags(ydd_drawables) -> set[int]:
    """Bone tags the drawables expect the external skeleton to provide: every tag they
    are weighted to (BoneMapping), minus bones their own skeletons bring along, plus the
    bones their own skeletons attach to."""
    required, own = set(), set()
    for drawable in ydd_drawables:
        skeleton = getattr(drawable, "skeleton", None)
        if skeleton is not None and getattr(skeleton, "bones", None):
            own.update(int(b.tag) for b in skeleton.bones)
            if getattr(skeleton, "parent_bone_tag", None):
                required.add(int(skeleton.parent_bone_tag))
        for extra in getattr(drawable, "extra_skeletons", None) or []:
            own.update(int(b.tag) for b in getattr(extra, "bones", []) or [])
            if getattr(extra, "parent_bone_tag", None):
                required.add(int(extra.parent_bone_tag))
        models = drawable.all_models() if callable(getattr(drawable, "all_models", None)) else getattr(drawable, "all_models", [])
        for model in models or []:
            for tag in getattr(model, "bone_mapping", None) or []:
                required.add(int(tag))
    return required - own


def choose_builtin_skeleton(file_stem: str, drawable_names: list[str], required_tags: set[int]):
    """(skeleton name, explanation) for the best built-in skeleton, or (None, reason)."""
    index = _index()
    names = set(index["skeletons"])
    item_names = [n.lower() for n in [file_stem, *drawable_names] if n]

    candidates: list[tuple[str, str]] = []

    def add(skel, why):
        if skel and skel in names and all(skel != c for c, _ in candidates):
            candidates.append((skel, why))

    models = []
    for n in item_names:
        for model in index["drawables"].get(n, []):
            models.append((model, f"'{n}' is worn by {model}"))
        model = _model_from_name(n)
        if model:
            models.append((model, f"'{n}' belongs to {model}"))
    for model, why in models:
        add(_skeleton_for_model(model, names), why)

    female_votes = sum(1 for n in item_names if _FEMALE_MARK.search(n))
    female_votes += sum(1 for m, _ in models if _FEMALE_MODEL.match(m))
    male_votes = sum(1 for n in item_names if _MALE_MARK.search(n))
    male_votes += sum(1 for m, _ in models if re.match(r"^(?:mp_)?[a-z]+_m_", m))
    female = female_votes > male_votes
    # MP skeletons only for MP items: generic _mr1_/_fr1_ clothing is worn by story and MP
    # peds alike, and the story meta_base_male/female is what it is normally edited on.
    worn_by = [m for m, _ in models]
    mp = any(n.startswith("mp_") for n in item_names) or (bool(worn_by) and all(m.startswith("mp_") for m in worn_by))
    order = ["female", "male"] if female else ["male", "female"]
    gender_why = "female item" if female else "male item"
    if mp:
        for g in order:
            add(f"meta_base_mp_{g}", f"MP {gender_why}")
    for g in order:
        add(f"meta_base_{g}", gender_why if g == order[0] else "fallback")

    tags_of = index["skeleton_tags"]
    for skel, why in candidates:
        if required_tags <= tags_of[skel]:
            return skel, why
    if not candidates:
        return None, "no candidate skeleton"
    best = max(candidates, key=lambda c: len(required_tags & tags_of[c[0]]))
    missing = len(required_tags - tags_of[best[0]])
    return best[0], f"{best[1]}; closest match, still missing {missing} of the item's bones"


@lru_cache(maxsize=1)
def _face_rigs() -> dict:
    if not os.path.isfile(FACE_RIG_FILE):
        return {}
    with lzma.open(FACE_RIG_FILE, "rt", encoding="utf-8") as f:
        return json.load(f)


def _face_rig_model(names: list[str]) -> Optional[str]:
    data = _face_rigs()
    rigs = data.get("rigs", {})
    if not rigs:
        return None
    names = [n.lower() for n in names if n]
    for n in names:
        model = _model_from_name(n)
        if model in rigs:
            return model
    female = any(_FEMALE_MARK.search(n) for n in names) and not any(_MALE_MARK.search(n) for n in names)
    model = data.get("default_female" if female else "default_male")
    return model if model in rigs else next(iter(rigs))


def face_rig_skeletons(names: list[str], missing_tags: set[int]):
    """(head name, [neck skeleton, face extra skeleton]) to add to the armature when the
    item is weighted to face bones nothing else provides, or None.

    The skeletons are parsed the same way as the ones in a .ydd.xml, so they go through the
    usual merged-armature code, attached to their parent bones by tag."""
    if not missing_tags:
        return None
    model = _face_rig_model(names)
    if model is None:
        return None
    from xml.etree import ElementTree as ET
    from ..cwxml.drawable import Skeleton, ExtraSkeletons
    from ..sollumz_properties import SollumzGame, set_import_export_current_game

    rig = _face_rigs()["rigs"][model]
    set_import_export_current_game(SollumzGame.RDR)   # also used outside an import (Fix Face Bones)
    skeletons = [Skeleton.from_xml(ET.fromstring(rig["skeleton"])),
                 ExtraSkeletons.from_xml(ET.fromstring(rig["extra"]))]
    tags = {int(b.tag) for s in skeletons for b in s.bones}
    if not (tags & missing_tags):
        return None
    return rig["head"], skeletons


def find_folder_skeleton(directory: str, file_stem: str, drawable_names: list[str], required_tags: set[int]):
    """Path of the meta_base .yft.xml to use from the folder, or None if it has none.

    With one .yft.xml it is used, as always. With several, the one the built-in choice
    would also pick (by name) is preferred, then any that has all the item's bones, and
    otherwise the first one, as before.
    """
    yfts = sorted(f for f in os.listdir(directory) if f.lower().endswith(".yft.xml"))
    if not yfts:
        return None
    if len(yfts) == 1 or not builtin_available():
        return os.path.join(directory, yfts[0])

    preferred, _ = choose_builtin_skeleton(file_stem, drawable_names, required_tags)
    if preferred:
        for f in yfts:
            if f.lower() == f"{preferred}.yft.xml":
                return os.path.join(directory, f)
    tags_of = _index()["skeleton_tags"]
    for f in yfts:
        name = f.lower()[:-len(".yft.xml")]
        if name in tags_of and required_tags <= tags_of[name]:
            return os.path.join(directory, f)
    return os.path.join(directory, yfts[0])

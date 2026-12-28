"""The animation player's props: what the ped holds during a clip (bottle, cigarette, broom ...).

rdr_data/rdr_props.json.xz (built by Sollumz Test Files/_harness/_build_prop_index.py) has, from
the game, the props of each scenario's clip dictionaries (its *_CA.meta files) and the moments a
clip's own tags create and take away a prop. A prop id is a model name with the hand that holds
it (p_mugcoffee01x_ph_r_hand).

The models are imported from the game, stuck to the ped's prop bones and removed again on Stop.
They are part of the preview only: they cannot be selected.
"""

import json
import lzma
import os
import re
from functools import lru_cache

import bpy

from .. import logger
from ..ydr import rdr_textures

INDEX_FILE = os.path.join(rdr_textures.DATA_DIR, "rdr_props.json.xz")
PROP_KEY = "sz_rdr_anim_prop"            # on every object of a prop: its id
EVENTS_KEY = "sz_rdr_anim_prop_events"   # on them too: [[phase, what]], what 0 = gone from here
COLLECTION = "RDR2 Animation Props"
_HAND = re.compile(r"_?(ph|xh)_([rl])_hand(_?\d+)?$")


@lru_cache(maxsize=1)
def index() -> dict:
    try:
        with lzma.open(INDEX_FILE, "rt", encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        logger.warning("Animation Player: the prop list of the add-on could not be read")
        return {"scenario": {}, "clips": {}}


def dictionary_name(path: str) -> str:
    name = os.path.basename(path).lower().removesuffix(".xml").removesuffix(".ycd")
    return re.sub(r"_\d+_\d{9,}$", "", name)      # the cache's copy of the user's own .ycd


def split_id(prop: str):
    """(model, bone the model is held by) or None when the id names no hand."""
    match = _HAND.search(prop)
    if match is None:
        return None
    side = match.group(2).upper()
    bone = f"PH_{side}_Hand" if match.group(1) == "ph" else f"XH_{side}_Hand00"
    return prop[:match.start()], bone


def _scenario_props(name: str) -> list:
    scenario = index()["scenario"]
    if name not in scenario and "@react_" in name:       # looking round mid-scenario: what it was holding
        base = name.split("@react_")[0]
        return next((scenario[n] for n in (f"{base}@idle_a", f"{base}@base") if n in scenario), [])
    return scenario.get(name, [])


def wanted(path: str, clip: str) -> list:
    """[(prop id, model, bone, [[phase, what]])] for a clip."""
    name = dictionary_name(path)
    events: dict = {}
    for phase, prop, what in sorted(index()["clips"].get(name, {}).get(clip.lower(), []), key=lambda e: e[0]):
        events.setdefault(prop, []).append([phase, what])
    out, hands = [], set()
    for prop, own in events.items():
        parts = split_id(prop)
        if parts is not None:
            out.append((prop, *parts, own))
            hands.add(parts[1])
    # what the scenario puts in the hand for all its clips; of several to choose from, the first
    for prop in _scenario_props(name):
        parts = split_id(prop)
        if parts is not None and prop not in events and parts[1] not in hands:
            out.append((prop, *parts, []))
            hands.add(parts[1])
    return out


def objects() -> list:
    return [o for o in bpy.data.objects if PROP_KEY in o]


def _delete(objs: list):
    datas = []
    for obj in objs:
        _drop_keys(obj)
        if obj.data is not None:
            datas.append(obj.data)
        bpy.data.objects.remove(obj)
    for datablock in set(datas):
        if datablock.users == 0:
            bpy.data.batch_remove([datablock])


def remove(scene):
    """Take every prop out of the file."""
    _delete(objects())
    collection = bpy.data.collections.get(COLLECTION)
    if collection is not None and not collection.objects:
        bpy.data.collections.remove(collection)


def _collection(scene):
    collection = bpy.data.collections.get(COLLECTION) or bpy.data.collections.new(COLLECTION)
    if collection.name not in scene.collection.children:
        scene.collection.children.link(collection)
    return collection


def _find_model(name: str):
    from ..ydd import rdr_import_game as game

    for kind in game.KINDS:
        path = game.game_models()[kind].get(name)
        if path is not None:
            return game.Model(name, kind, path)
    return None


def _import(context, model_name: str) -> list:
    """The model's objects, imported, leaving the selection as it was. Raises ValueError."""
    from ..ydd import rdr_import_game as game

    model = _find_model(model_name)
    if model is None:
        raise ValueError("not in the game's model list")
    view_layer = context.view_layer
    active = view_layer.objects.active
    selected = [o for o in view_layer.objects if o.select_get()]
    before = set(bpy.data.objects)
    try:
        return game.import_model(context, model)
    except Exception:
        _delete([o for o in bpy.data.objects if o not in before])      # half an import
        raise
    finally:
        if context.object is not None and context.object.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")
        for obj in view_layer.objects:
            obj.select_set(False)
        for obj in selected:
            obj.select_set(True)
        view_layer.objects.active = active


def _holder(arms: list, bone: str):
    for arm in arms:
        found = next((b.name for b in arm.data.bones if b.name.lower() == bone.lower()), None)
        if found is not None:
            return arm, found
    return None, None


def show(context, arms: list, path: str, clip: str) -> tuple[list, list]:
    """Put the clip's props in the ped's hands. Returns (models shown, problems)."""
    scene = context.scene
    want = {prop: (model, bone, events) for prop, model, bone, events in wanted(path, clip)}
    _delete([o for o in objects() if o[PROP_KEY] not in want])
    shown, problems = [], []
    for prop, (model, bone, events) in want.items():
        arm, bone_name = _holder(arms, bone)
        if arm is None:
            problems.append(f"{model}: the skeleton has no {bone} bone")
            continue
        own = [o for o in objects() if o[PROP_KEY] == prop]
        if not own:
            try:
                own = _import(context, model)
            except Exception as e:
                problems.append(f"{model}: {e}")
                continue
            # the collision shapes would show as boxes around the model
            bounds = [o for o in own if str(getattr(o, "sollum_type", "")).startswith("sollumz_bound")]
            own = [o for o in own if o not in bounds]
            _delete(bounds)
            collection = _collection(scene)
            for obj in own:
                for other in list(obj.users_collection):
                    other.objects.unlink(obj)
                collection.objects.link(obj)
                obj[PROP_KEY] = prop
                obj.hide_select = True
        for obj in own:
            obj[EVENTS_KEY] = json.dumps(events)
            if obj.parent is None or PROP_KEY not in obj.parent:
                stick = obj.constraints.get(COLLECTION) or obj.constraints.new("COPY_TRANSFORMS")
                stick.name = COLLECTION
                stick.target, stick.subtarget = arm, bone_name
        shown.append(model)
    return shown, problems


def _drop_keys(obj):
    """Remove the visibility animation the player keyed."""
    anim = obj.animation_data
    if anim is not None and anim.action is not None:
        action = anim.action
        anim.action = None
        if action.users == 0:
            bpy.data.actions.remove(action)


def timing(frames: int, step: float):
    """Key each prop's visibility over the clip as it now plays (frames game frames, step apart)."""
    for obj in objects():
        _drop_keys(obj)
        events = json.loads(obj.get(EVENTS_KEY, "[]"))
        # a prop the clip creates is not there before that
        visible = not events or events[0][1] != 1
        keys = [(0.0, visible)]
        for phase, what in events:
            keys.append((phase, what != 0))
        if all(v for _, v in keys):
            obj.hide_viewport = obj.hide_render = False
            continue
        for phase, value in keys:
            frame = round(1 + phase * (frames - 1) * step)
            obj.hide_viewport = obj.hide_render = not value
            obj.keyframe_insert("hide_viewport", frame=frame)
            obj.keyframe_insert("hide_render", frame=frame)

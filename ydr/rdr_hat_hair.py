"""Hair flattening under hats.

The game squashes hair under a hat by scaling nine "HairScale" bones under SKEL_Head (top, and
front/back/left/right with a lower "ramp" bone each). The hat's `hairprojection` expression works
out their sizes from where the hat sits. A haircut flattens only where it is weighted to those
bones, so adding the weights is all a haircut needs.

rdr_data/rdr_hat_hair.json.xz (Sollumz Test Files/_harness/_build_hat_hair.py) holds:
- for each sex a map around the head of how much weight the game's own haircuts give each
  HairScale bone, and
- the `hairprojection` program, run here for the preview.
"""
import base64
import json
import lzma
import math
import os
from functools import lru_cache

import numpy as np

DATA_FILE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "rdr_data",
                         "rdr_hat_hair.json.xz")

LOC_BONE = "HairScale_loc"
LOC_TAG = 21399
HEAD_TAG = 21030
HAT_LOC_TAG = 16799
HAT_TURN_TAG = 29570
# Where the hair bones rest, above SKEL_Head (metres, the same in every base skeleton).
BONE_HEIGHTS = {"HairScale_T": 0.117, "HairScale_F": 0.099, "HairScale_B": 0.099, "HairScale_L": 0.099,
                "HairScale_R": 0.099, "HairScale_F_Ramp": 0.031, "HairScale_B_Ramp": 0.031,
                "HairScale_L_Ramp": 0.031, "HairScale_R_Ramp": 0.031}
# Which of the adjustment sliders each of the nine bones follows.
BONE_SIDE = ("top", "front", "front", "back", "back", "sides", "sides", "sides", "sides")
# Never give the hair bones all of a vertex: it has to stay on the head too.
MOST = 0.95

# What a hat tells the program (channel 33, by bone number): how far down it sits, how it is
# tipped, and so on. These are the values most of the game's hats carry.
HAT_HEIGHT, HAT_TIP, HAT_LEAN, HAT_PRESS = 19421, 56273, 57778, 52512
TYPICAL_HAT = {HAT_HEIGHT: -0.87, HAT_TIP: -0.463, HAT_LEAN: 0.104, 6853: 0.0, 24990: 0.0, 55535: 0.0}


def available() -> bool:
    return os.path.isfile(DATA_FILE)


@lru_cache(maxsize=1)
def data() -> dict:
    with lzma.open(DATA_FILE, "rt", encoding="utf-8") as f:
        return json.load(f)


def bone_names() -> list[str]:
    return data()["bones"]


def bone_tags() -> list[int]:
    return data()["tags"]


@lru_cache(maxsize=2)
def _field(sex: str) -> np.ndarray:
    d = data()
    raw = np.frombuffer(base64.b64decode(d["fields"][sex]), dtype=np.uint8)
    return raw.reshape(tuple(d["shape"]) + (len(d["bones"]),)).astype(np.float64) / 255.0


def head_height(sex: str) -> float:
    return data()["head"][sex][2]


def sample(sex: str, from_head: np.ndarray, reach: float = 0.0) -> np.ndarray:
    """The weight share of each hair bone at points given relative to SKEL_Head: (n, 9).
    reach moves the whole map down (metres), so flattening starts lower."""
    d = data()
    grid = _field(sex)
    shape = np.array(d["shape"])
    at = (np.asarray(from_head, dtype=np.float64) + (0.0, 0.0, reach) - np.array(d["low"])) / d["cell"]
    at = np.clip(at, 0, shape - 1.001)
    base = at.astype(int)
    f = at - base
    out = np.zeros((len(at), grid.shape[-1]))
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                weight = ((f[:, 0] if dx else 1 - f[:, 0]) * (f[:, 1] if dy else 1 - f[:, 1])
                          * (f[:, 2] if dz else 1 - f[:, 2]))
                out += weight[:, None] * grid[base[:, 0] + dx, base[:, 1] + dy, base[:, 2] + dz]
    return out


def scaled(base: np.ndarray, strength: float, sides: dict) -> np.ndarray:
    """The shares after the adjustment sliders, never more than MOST per vertex."""
    factors = np.array([strength * sides.get(side, 1.0) for side in BONE_SIDE])
    out = base * factors
    total = out.sum(axis=1, keepdims=True)
    return out * np.where(total > MOST, MOST / np.maximum(total, 1e-9), 1.0)


# ---- the hat's program -------------------------------------------------------------------
# The same kind of stack machine as ydr/rdr_expressions, but every value is four numbers and
# turns are real quaternions, which this program needs: it places points around the hat.

def _q_mul(a, b):
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return (aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz)


def _q_rotate(q, v):
    x, y, z, w = q
    tx, ty, tz = 2 * (y * v[2] - z * v[1]), 2 * (z * v[0] - x * v[2]), 2 * (x * v[1] - y * v[0])
    return (v[0] + w * tx + y * tz - z * ty, v[1] + w * ty + z * tx - x * tz,
            v[2] + w * tz + x * ty - y * tx, 0.0)


def q_from_euler(v):
    """Turns about x, then y, then z, as one quaternion (x, y, z, w)."""
    out = (0.0, 0.0, 0.0, 1.0)
    for axis in (2, 1, 0):
        q = [0.0, 0.0, 0.0, math.cos(v[axis] / 2)]
        q[axis] = math.sin(v[axis] / 2)
        out = _q_mul(out, tuple(q))
    return out


def _all(x):
    return (x, x, x, x)


def _power(x, y):
    try:
        out = abs(x) ** y
    except (OverflowError, ZeroDivisionError):
        return 0.0
    return out if y % 2 == 0 or x >= 0 else -out


def _normal(a):
    length = math.sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2])
    return (a[0] / length, a[1] / length, a[2] / length, 0.0) if length else _all(0.0)


_EACH = {
    "VectorAdd": lambda x, y: x + y, "VectorSub": lambda x, y: x - y, "VectorMul": lambda x, y: x * y,
    "VectorMin": min, "VectorMax": max,
    "VectorGreaterThan": lambda x, y: float(x > y), "VectorLessThan": lambda x, y: float(x < y),
    "VectorEqual": lambda x, y: float(x == y), "VectorNotEqual": lambda x, y: float(x != y),
    "Unknown4F": _power,
}
_ONE = {
    "VectorAbs": lambda a: tuple(map(abs, a)),
    "VectorNeg": lambda a: tuple(-x for x in a),
    "VectorRcp": lambda a: tuple(1.0 / x if x else 0.0 for x in a),
    "VectorSquare": lambda a: tuple(x * x for x in a),
    "VectorDeg2Rad": lambda a: tuple(map(math.radians, a)),
    "VectorRad2Deg": lambda a: tuple(map(math.degrees, a)),
    "FromEuler": q_from_euler,
    "DefineSpring": lambda a: _all(a[2]),     # CodeX's names; they take one part of a value
    "Unknown0C": lambda a: _all(a[0]),
    "Unknown0D": lambda a: _all(a[1]),
    "Unknown4A": lambda a: _all(math.sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2])),
    "Unknown4B": _normal,
    "Unknown18": lambda a: tuple(math.acos(max(-1.0, min(1.0, x))) for x in a),
}


def run(program: list, channels: dict) -> dict:
    """{(bone tag, track): (value, is offset)} the program writes. channels: {(tag, track): number}
    for what the hat sets; bones are at rest."""
    stack, registers, variables, bones = [], {}, {}, {}
    push, pop = stack.append, stack.pop

    def read(tag, track, offset):
        if track > 2:
            return _all(channels.get((tag, track), 0.0))
        rest = (0.0, 0.0, 0.0, 1.0) if track == 1 else _all(0.0 if track == 0 else 1.0)
        written = bones.get((tag, track))
        if written is None:
            return (0.0, 0.0, 0.0, 1.0) if offset and track == 1 else _all(0.0) if offset else rest
        return written[0]

    i, n = 0, len(program)
    while i < n:
        ins = program[i]
        kind = ins[0]
        i += 1
        if kind in _EACH:
            b, a = pop(), pop()
            f = _EACH[kind]
            push(tuple(f(x, y) for x, y in zip(a, b)))
        elif kind in _ONE:
            push(_ONE[kind](pop()))
        elif kind in ("TrackGet", "TrackGetOffset"):
            push(read(ins[2], ins[1], kind == "TrackGetOffset"))
        elif kind == "TrackGetComp":
            push(_all(read(ins[2], ins[1], False)[ins[3]]))
        elif kind == "TrackValid":
            push(_all(float((ins[2], ins[1]) in channels)))
        elif kind in ("TrackSet", "TrackSetOffset"):
            bones[(ins[2], ins[1])] = (pop(), kind == "TrackSetOffset")
        elif kind == "TrackSetComp":
            channels[(ins[2], ins[1])] = pop()[0]
        elif kind in ("GetVariable", "Unknown67"):
            push(variables.get(ins[1], _all(0.0)))
        elif kind == "SetVariable":
            variables[ins[1]] = pop()
        elif kind == "PushVector":
            push(tuple(ins[1:5]))
        elif kind == "PushFloat":
            push(_all(ins[1]))
        elif kind == "Push0":
            push(_all(0.0))
        elif kind == "Push1":
            push(_all(1.0))
        elif kind == "Unknown70":
            if not pop()[0]:
                i += ins[1]
        elif kind == "Jump":
            i += ins[1]
        elif kind == "Unknown52":
            registers[ins[1]] = pop()[0]
        elif kind == "VectorMad":
            c, b, a = pop(), pop(), pop()
            push(tuple(x * y + z for x, y, z in zip(a, b, c)))
        elif kind == "VectorClamp":
            high, low, a = pop(), pop(), pop()
            push(tuple(min(max(x, lo), hi) for x, lo, hi in zip(a, low, high)))
        elif kind == "ToVector":
            c, b, a = pop(), pop(), pop()
            push((a[0], b[0], c[0], 0.0))
        elif kind == "VectorTransform":
            turn, v = pop(), pop()
            push(_q_rotate(turn, v))
        elif kind == "QuatMul":
            b, a = pop(), pop()
            push(_q_mul(a, b))
        elif kind == "Unknown65":
            b, a = pop(), pop()
            push(_all(a[0] * b[0] + a[1] * b[1] + a[2] * b[2]))
        elif kind == "End":
            break
        else:
            raise ValueError(f"hat program instruction {i - 1}: {kind} is not known")
    return bones


def under_hat(height: float = 0.0, tip: float = 0.0, press: float = 0.0) -> dict:
    """run() for a typical game hat. height: centimetres lower than usual; tip: added to how far
    it is tipped; press: the hat's extra press (hairscalemodifier)."""
    values = dict(TYPICAL_HAT)
    # Hat_Loc moves 0.1 m for each 1.0 of the height value.
    values[HAT_HEIGHT] -= height * 0.1
    values[HAT_TIP] += tip
    values[HAT_PRESS] = press
    return run(data()["program"], {(tag, 33): float(v) for tag, v in values.items()})


def hair_sizes(result: dict) -> dict:
    """{hair bone tag: (x, y, z) size} from a run."""
    return {tag: tuple(result[(tag, 2)][0][:3]) for tag in bone_tags() if (tag, 2) in result}

"""How the game fits what a ped wears: every item asks for expressions to run while it is worn and
the values to run them with (how low and how tilted a hat sits, how much hair it presses flat,
what a coat pushes aside).

rdr_data/rdr_fit.json.xz (Sollumz Test Files/_harness/_build_fit.py) holds, from the game:
which set of expressions and which values each drawable has, what each set runs, and the
programs themselves. This module runs them: a stack machine over values of four numbers that
reads the outfit's settings and the ped's bones and writes where bones should go. No Blender
here; rdr_fit_ui poses the armature.

The instruction meanings and the order things run in are a port of OpenRDR2 (MIT License,
Copyright (c) 2026 OpenRDR2 contributors: face/program.rs, face.rs, fitting.rs, peds.rs). What
several instructions do is not known: their results are kept as unknown, and nothing worked
out from an unknown value is written to a bone.

Vectors are (x, y, z, w) tuples; rotations are quaternions in the same order.
"""

import json
import lzma
import math
import os
from functools import lru_cache

from . import rdr_textures

DATA_FILE = os.path.join(rdr_textures.DATA_DIR, "rdr_fit.json.xz")

SETTINGS = 64          # the channel the outfit's sliders arrive on
WORN = 33              # the channel for what clothes ask for
HAIR_SET = "expr_set_hairscale"

FARTHEST = 0.25        # movements past this are taken to be misread instructions
SIZES = (-1.0, 3.0)    # hair under a hat is pressed to nothing, or by a little more than that
DEEPEST = 256

ZERO = (0.0, 0.0, 0.0, 0.0)
ONE = (1.0, 1.0, 1.0, 1.0)
IDENTITY = (0.0, 0.0, 0.0, 1.0)

# the usual place of a hat the game does not list, as a mod's
_HAT_PLACE = {"hat_on": 1.0, 19421: -0.87, 56273: -0.463, 57778: 0.104}


def joaat(text: str) -> int:
    h = 0
    for c in text.lower().encode("utf-8"):
        h = (h + c) & 0xFFFFFFFF
        h = (h + (h << 10)) & 0xFFFFFFFF
        h ^= h >> 6
    h = (h + (h << 3)) & 0xFFFFFFFF
    h ^= h >> 11
    return (h + (h << 15)) & 0xFFFFFFFF


def channel(name: str) -> int:
    """The number a name has as a bone or channel."""
    h = 0
    for c in name.upper().encode("utf-8"):
        h = ((h << 4) + c) & 0xFFFFFFFF
        top = h & 0xF0000000
        h = (h ^ (top >> 24)) & ~top & 0xFFFFFFFF
    return h % 0xFE8F + 0x170


@lru_cache(maxsize=1)
def data() -> dict:
    with lzma.open(DATA_FILE, "rt", encoding="utf-8") as f:
        return json.load(f)


# ---- what is worn ----------------------------------------------------------------------

def is_hat(name: str) -> bool:
    return name.startswith("hat_") or "_hat_" in name


def fit_of(name: str):
    """(set hash, [[channel, value], ...]) for a drawable, or None when it asks for nothing."""
    name = name.lower().split(".")[0]
    entry = data()["drawables"].get("%08x" % joaat(name))
    if entry is not None:
        return entry[0], entry[1]
    if not is_hat(name):
        return None
    woman = any(mark in name for mark in ("_fr", "_fs", "female"))
    values = [[channel("hat_on"), 1.0], [channel("hat_gender"), 2.0 if woman else 1.0]]
    values += [[k, v] for k, v in _HAT_PLACE.items() if isinstance(k, int)]
    return "%08x" % joaat(HAIR_SET), values


def plan(worn: list, female: bool, online: bool) -> tuple[list, list, dict]:
    """(programs for the body alone, programs with the clothes, {channel: value} they ask for)."""
    programs = data()["programs"]
    body = "meta_base_female" if female else "meta_base_male"
    prefix = "mp_" if online else ""
    base = [f"{body}/{prefix}meta_cust", f"{body}/bcustom", f"{body}/{prefix}muscles"]
    base = [p for p in base if p in programs]
    full = list(base)
    values: dict = {}
    for name in worn:
        fit = fit_of(name)
        if fit is None:
            continue
        for key, value in fit[1]:
            values[key] = value
        full += data()["sets"].get(fit[0], [])
    full = list(dict.fromkeys(full))
    return base, full, values


# ---- quaternions -----------------------------------------------------------------------

def multiply(a, b):
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return (aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
            aw * bw - ax * bx - ay * by - az * bz)


def conjugate(q):
    return -q[0], -q[1], -q[2], q[3]


def rotate(q, v):
    x, y, z, _ = multiply(multiply(q, (v[0], v[1], v[2], 0.0)), conjugate(q))
    return x, y, z


def from_euler(v):
    """Turns about each axis in turn as one rotation."""
    out = IDENTITY
    for axis in (0, 1, 2):
        q = [0.0, 0.0, 0.0, math.cos(v[axis] / 2.0)]
        q[axis] = math.sin(v[axis] / 2.0)
        out = multiply(tuple(q), out)
    return out


def to_euler(q):
    x, y, z, w = q
    return (math.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y)),
            math.asin(max(-1.0, min(1.0, 2.0 * (w * y - z * x)))),
            math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)),
            0.0)


def slerp(a, b, t):
    dot = sum(x * y for x, y in zip(a, b))
    if dot < 0.0:
        b, dot = tuple(-x for x in b), -dot
    if dot > 0.9995:
        out = tuple(x + (y - x) * t for x, y in zip(a, b))
    else:
        angle = math.acos(dot)
        s = math.sin(angle)
        out = tuple((x * math.sin((1.0 - t) * angle) + y * math.sin(t * angle)) / s for x, y in zip(a, b))
    length = math.sqrt(sum(x * x for x in out)) or 1.0
    return tuple(x / length for x in out)


# ---- operations ------------------------------------------------------------------------

def _power(x, y):
    return math.copysign(abs(x) ** y, 1.0 if y % 2.0 == 0.0 else x)


def _length3(a):
    return math.sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2])


def _normalize(a):
    n = _length3(a)
    return ZERO if n == 0.0 else (a[0] / n, a[1] / n, a[2] / n, 0.0)


def _each(f):
    return lambda a: (f(a[0]), f(a[1]), f(a[2]), f(a[3]))


_UNARY = {
    "abs": _each(abs), "neg": _each(lambda x: -x), "rcp": _each(lambda x: 0.0 if x == 0.0 else 1.0 / x),
    "sqrt": _each(lambda x: math.sqrt(max(x, 0.0))), "sq": _each(lambda x: x * x),
    "rad": _each(math.radians), "deg": _each(math.degrees), "sat": _each(lambda x: max(0.0, min(1.0, x))),
    "len": lambda a: (_length3(a),) * 4, "euler": from_euler,
    "x": lambda a: (a[0],) * 4, "y": lambda a: (a[1],) * 4, "z": lambda a: (a[2],) * 4,
    "norm": _normalize, "acos": _each(lambda x: math.acos(max(-1.0, min(1.0, x)))),
}


def _pair(f):
    return lambda a, b: (f(a[0], b[0]), f(a[1], b[1]), f(a[2], b[2]), f(a[3], b[3]))


_BINARY = {
    "add": _pair(lambda x, y: x + y), "sub": _pair(lambda x, y: x - y), "mul": _pair(lambda x, y: x * y),
    "min": _pair(min), "max": _pair(max), "gt": _pair(lambda x, y: float(x > y)),
    "lt": _pair(lambda x, y: float(x < y)), "ge": _pair(lambda x, y: float(x >= y)),
    "le": _pair(lambda x, y: float(x <= y)), "eq": _pair(lambda x, y: float(x == y)),
    "ne": _pair(lambda x, y: float(x != y)), "pow": _pair(_power), "qmul": multiply,
    "rot": lambda a, b: rotate(b, a) + (0.0,),
    "dot": lambda a, b: (a[0] * b[0] + a[1] * b[1] + a[2] * b[2],) * 4,
}

_TERNARY = {
    "clamp": lambda a, b, c: tuple(min(max(a[i], b[i]), c[i]) for i in range(4)),
    "lerp": lambda a, b, c: tuple(b[i] + (c[i] - b[i]) * a[i] for i in range(4)),
    "slerp": lambda a, b, c: slerp(b, c, a[0]),
    "mad": lambda a, b, c: tuple(a[i] * b[i] + c[i] for i in range(4)),
    "gather": lambda a, b, c: (a[0], b[0], c[0], 0.0),
}


def _safe(function, *values):
    """None when a value is unknown or the sum cannot be done."""
    if None in values:
        return None
    try:
        return function(*values)
    except (ArithmeticError, ValueError):
        return None


# ---- the machine -----------------------------------------------------------------------

class Bone:
    """A bone at rest: within its parent, and within the whole ped."""

    __slots__ = ("parent", "position", "rotation", "place", "facing")

    def __init__(self, parent, position, rotation, place, facing):
        self.parent, self.position, self.rotation = parent, position, rotation
        self.place, self.facing = place, facing

    def value(self, track: int):
        if track == 0:
            return self.position
        return self.rotation if track == 1 else ONE


def _combine(track, still, offset):
    return multiply(still, offset) if track == 1 else tuple(s + o for s, o in zip(still, offset))


def _apart(track, still, now):
    return multiply(conjugate(still), now) if track == 1 else tuple(n - s for n, s in zip(now, still))


class State:
    def __init__(self, settings: dict, worn: dict):
        self.channels = {(k, SETTINGS): (v,) * 4 for k, v in settings.items()}
        self.channels.update({(k, WORN): (v,) * 4 for k, v in worn.items()})
        self.bones: dict = {}          # (tag, track) -> (value, is an offset)

    def read(self, rig: dict, tag: int, track: int, how: int):
        """how: 0 the value now, 1 its offset from rest, 2 within the whole ped."""
        if track > 2:
            return self.channels.get((tag, track), ZERO)
        bone = rig.get(tag)
        still = bone.value(track) if bone else (ZERO, IDENTITY, ONE)[track]
        if how == 2:
            if track == 0:
                return bone.place if bone else ZERO
            if track == 1:
                return bone.facing if bone else IDENTITY
            return still
        written = self.bones.get((tag, track))
        if how == 1 and written is not None and written[1]:
            return written[0]
        now = still if written is None else _combine(track, still, written[0]) if written[1] else written[0]
        return now if how == 0 else _apart(track, still, now)

    def write(self, rig: dict, tag: int, track: int, how: int, part: int, value):
        """how: 0 the value, 1 an offset, 2 one part of the value, 3 one part of the offset."""
        if track > 2:
            if how < 2:
                self.channels[tag, track] = value
            else:
                held = list(self.channels.get((tag, track), (value[0],) * 4))
                held[part] = value[0]
                self.channels[tag, track] = tuple(held)
        elif how < 2:
            self.bones[tag, track] = (value, how == 1)
        else:
            old = self.read(rig, tag, track, 0 if how == 2 else 1)
            parts = list(to_euler(old) if track == 1 else old)
            parts[part] = value[0]
            new = from_euler(parts) if track == 1 else tuple(parts)
            self.bones[tag, track] = (new, how == 3)


def run(program: list, rig: dict, state: State):
    stack: list = []
    variables: dict = {}
    registers: dict = {}
    at, end = 0, len(program)
    pop = lambda: stack.pop() if stack else None
    while at < end:
        op = program[at]
        at += 1
        kind = op[0]
        if kind == "p":
            stack.append((op[1],) * 4)
        elif kind == "pv":
            stack.append(tuple(op[1]))
        elif kind == "g":
            _, tag, track, how, part = op
            value = state.read(rig, tag, track, how)
            if part >= 0:
                value = ((to_euler(value) if track == 1 else value)[part],) * 4
            stack.append(value)
        elif kind == "b":
            b, a = pop(), pop()
            stack.append(_safe(_BINARY[op[1]], a, b))
        elif kind == "u":
            stack.append(_safe(_UNARY[op[1]], pop()))
        elif kind == "t":
            c, b, a = pop(), pop(), pop()
            stack.append(_safe(_TERNARY[op[1]], a, b, c))
        elif kind == "r":
            registers[op[1]] = pop()
        elif kind == "c":
            # a constant plus, for each of three parts, some registers times some weights
            total = list(op[1])
            for numbers, weights in op[2]:
                for lane, number in enumerate(numbers):
                    if total is None or all(w[lane] == 0.0 for w in weights):
                        continue
                    held = registers.get(number)
                    if held is None:
                        total = None
                        continue
                    for part, w in enumerate(weights):
                        total[part] += w[lane] * held[0]
            stack.append(None if total is None else tuple(total))
        elif kind == "s":
            _, tag, track, how, part = op
            value = pop()
            if value is not None and all(math.isfinite(x) for x in value):
                state.write(rig, tag, track, how, part, value)
        elif kind == "j":
            at += op[1]
        elif kind == "ju":
            value = pop()
            if value is None or value[0] == 0.0:
                at += op[1]
        elif kind == "ji":
            value = pop()
            if value is not None and value[0] != 0.0:
                at += op[1]
        elif kind == "l":
            stack.append(variables.get(op[1], ZERO))
        elif kind == "st":
            variables[op[1]] = pop()
        elif kind == "pop" or kind == "drop":
            pop()
        elif kind == "dup":
            stack.append(stack[-1] if stack else None)
        elif kind == "valid":
            stack.append((float((op[1], op[2]) in state.channels),) * 4)
        elif kind == "x":
            if op[1]:
                del stack[-op[1]:]
            stack.append(None)
        if len(stack) > DEEPEST:
            return


def pose(names: list, rig: dict, settings: dict, worn: dict) -> dict:
    """Run these programs in order. Returns {tag: (position, rotation, scale)} of every bone a
    program wrote, within its parent; scale is relative to rest."""
    programs = data()["programs"]
    state = State(settings, worn)
    for name in names:
        program = programs.get(name)
        if program is not None:
            run(program, rig, state)
    out = {}
    for tag, track in state.bones:
        if tag in out or tag not in rig:
            continue
        bone = rig[tag]
        values = []
        for t, still in ((0, bone.position), (1, bone.rotation), (2, ONE)):
            written = state.bones.get((tag, t))
            now = still
            if written is not None:
                value = _combine(t, still, written[0]) if written[1] else written[0]
                if t == 0 and all(abs(value[i] - still[i]) <= FARTHEST for i in range(3)):
                    now = value
                elif t == 1 and abs(sum(x * x for x in value) - 1.0) < 0.05:
                    now = value
                elif t == 2 and all(SIZES[0] <= value[i] <= SIZES[1] for i in range(3)):
                    now = tuple(max(0.0, x) for x in value)
            values.append(now)
        out[tag] = tuple(values)
    return out


def changes(worn_names: list, rig: dict, settings: dict, female: bool, online: bool) -> dict:
    """What wearing these changes: {tag: (move (x, y, z), turn (quaternion), grow (x, y, z))},
    the move within the parent, the turn and the growth in the bone's own space, on top of what
    the body's sliders do."""
    base_names, full_names, values = plan(worn_names, female, online)
    base = pose(base_names, rig, settings, {})
    full = pose(full_names, rig, settings, values)
    out = {}
    for tag in set(base) | set(full):
        bone = rig[tag]
        still = (bone.position, bone.rotation, ONE)
        a, b = base.get(tag, still), full.get(tag, still)
        move = tuple(b[0][i] - a[0][i] for i in range(3))
        turn = multiply(conjugate(a[1]), b[1])
        grow = tuple(b[2][i] / a[2][i] if a[2][i] > 1e-6 else b[2][i] for i in range(3))
        if (max(map(abs, move)) > 1e-5 or abs(abs(turn[3]) - 1.0) > 1e-7
                or max(abs(g - 1.0) for g in grow) > 1e-4):
            out[tag] = (move, turn, grow)
    return out

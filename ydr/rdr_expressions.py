"""RDR2 face and body expressions (the YMT outfit sliders: FACE WIDTH, NOSE LENGTH, UPPER ARMS...).

The game shapes a ped from those sliders with small programs in its expression dictionaries
(META_Base_Male.yed / META_Base_Female.yed): "bcustom" for the face, "meta_cust" (story men) or
"mp_meta_cust" (women and online men) and "muscles" for the body. They read each slider as
track 64 of the slider's id and move, turn or scale bones (by bone tag). The programs are
bundled in rdr_data/rdr_expressions.json.xz (built by Sollumz Test Files/_harness/
_build_expressions.py) and run here; the result is applied to the armature's pose bones as
offsets from their rest pose (see rdr_expressions_ui).

The program is a stack machine. Several instructions are not named in CodeX; their meaning
here was worked out from how they are used and checked on the game's faces:
- Unknown52 register: pop a value into a register.
- Unknown50 base [registers] [weights]: push base + a blend of the registers (groups of 4
  registers, each group weighting three vectors).
- Unknown70 skip: pop; when it is 0, skip forward (the "if" of an if/else; Jump is the else).
- Unknown67 name: push a variable (as GetVariable).
- Unknown4F: power (base, exponent).
- TrackValid: whether the ped has that value at all (a slider: whether the outfit sets it).
- QuatMul rest, FromEuler(angles): the hat's turn is its rest turn times the slider angles; the
  rest turn cancels against the rest pose, so only the angles are kept.
- Unknown5C: turns a bone to face a point (eyes, muscles); Unknown57/71/72 copy another
  bone's place or turn. They follow the animated pose, which does not exist here; their
  values at rest cancel out because the rest result is subtracted.
"""

import json
import lzma
import math
import os
from functools import lru_cache
from typing import Optional

DATA_FILE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "rdr_data",
                         "rdr_expressions.json.xz")

HAT_Z = 0x9519      # Hat Z - Up / Down: the game uses the hat sliders only while it is below 0

SET_ITEMS = [
    ("male", "Story Male", "Story men (expr_set_BCustom): face, META_Cust body and muscles"),
    ("male_mp", "Online Male", "Online men (expr_set_MP_BCustom): face, MP_META_Cust body and muscles"),
    ("female", "Female", "Women (expr_set_BCustom_Female and online): face, MP_META_Cust body and muscles"),
]

TRANSLATION, ROTATION, SCALE = 0, 1, 2


def available() -> bool:
    return os.path.isfile(DATA_FILE)


@lru_cache(maxsize=1)
def data() -> dict:
    with lzma.open(DATA_FILE, "rt", encoding="utf-8") as f:
        return json.load(f)


def slider_name(slider_id: int) -> str:
    return data()["names"].get(str(slider_id)) or f"Unknown 0x{slider_id:04X}"


def sliders(set_name: str) -> list[tuple[int, str, str]]:
    """[(id, name, "face", "body" or "hat")] for an expression set: body, face, hat, then by name."""
    items = data()["sets"][set_name]["sliders"]
    out = [(int(k), slider_name(int(k)), g) for k, g in items.items()]
    order = {"body": 0, "face": 1, "hat": 2}
    out.sort(key=lambda s: (order.get(s[2], 3), s[1].startswith("Unknown"), s[1].lower()))
    return out


# ---- the stack machine -----------------------------------------------------------------

def _num(x):
    return x[0] if isinstance(x, tuple) else x


def _vec(x):
    return x if isinstance(x, tuple) else (x, x, x, x)


def _binary(f):
    def op(a, b):
        if isinstance(a, tuple) or isinstance(b, tuple):
            a, b = _vec(a), _vec(b)
            return tuple(f(p, q) for p, q in zip(a, b))
        return f(a, b)
    return op


def _unary(f):
    def op(a):
        return tuple(f(p) for p in a) if isinstance(a, tuple) else f(a)
    return op


def _pow(a, b):
    try:
        return math.copysign(abs(a) ** b, a) if a < 0 and b != int(b) else a ** b
    except (OverflowError, ZeroDivisionError, ValueError):
        return 0.0


_ADD = _binary(lambda a, b: a + b)
_SUB = _binary(lambda a, b: a - b)
_MUL = _binary(lambda a, b: a * b)
_MIN = _binary(min)
_MAX = _binary(max)
_LT = _binary(lambda a, b: float(a < b))
_GT = _binary(lambda a, b: float(a > b))
_EQ = _binary(lambda a, b: float(a == b))
_POW = _binary(_pow)
_ABS = _unary(abs)
_SQUARE = _unary(lambda a: a * a)
_RCP = _unary(lambda a: 1.0 / a if a else 0.0)
_DEG = _unary(math.degrees)
_RAD = _unary(math.radians)


def run(program: list, state: dict, out: dict) -> None:
    """Run one program. state: {(track, bone, component): value}, read and written (sliders are
    (64, id, 0)). out: {(track, bone): (x, y, z)} gets what TrackSetOffset/TrackSet write."""
    stack, regs, variables = [], {}, {}
    push, pop = stack.append, stack.pop
    i, n = 0, len(program)
    while i < n:
        ins = program[i]
        kind = ins[0]
        i += 1
        if kind == "TrackGetComp":
            push(state.get((ins[1], ins[2], ins[3]), 0.0))
        elif kind == "VectorMul":
            b = pop()
            push(_MUL(pop(), b))
        elif kind == "Push0":
            push(0.0)
        elif kind == "PushFloat":
            push(ins[1])
        elif kind in ("GetVariable", "Unknown67"):
            push(variables.get(ins[1], 0.0))
        elif kind == "Unknown70":
            if not _num(pop()):
                i += ins[1]
        elif kind == "Jump":
            i += ins[1]
        elif kind == "Unknown52":
            regs[ins[1]] = float(_num(pop()))
        elif kind == "VectorGreaterThan":
            b = pop()
            push(_GT(pop(), b))
        elif kind == "Push1":
            push(1.0)
        elif kind in ("TrackSetOffset", "TrackSet"):
            v = _vec(pop())
            out[(ins[1], ins[2])] = (v[0], v[1], v[2])
        elif kind == "Unknown50":
            base, reg_ids, weights = ins[1], ins[2], ins[3]
            v = list(base)
            for g in range(len(weights) // 3):
                r = [regs.get(reg_ids[g * 4 + k], 0.0) for k in range(4)]
                for c in range(3):
                    w = weights[g * 3 + c]
                    v[c] += r[0] * w[0] + r[1] * w[1] + r[2] * w[2] + r[3] * w[3]
            push(tuple(v))
        elif kind == "VectorAdd":
            b = pop()
            push(_ADD(pop(), b))
        elif kind == "VectorMad":      # a * b + c
            c, b = pop(), pop()
            push(_ADD(_MUL(pop(), b), c))
        elif kind == "VectorRad2Deg":
            push(_DEG(pop()))
        elif kind == "VectorLessThan":
            b = pop()
            push(_LT(pop(), b))
        elif kind == "ToVector":
            z, y = _num(pop()), _num(pop())
            push((_num(pop()), y, z, 0.0))
        elif kind == "FromEuler":
            pass        # the turn stays as its three angles (radians)
        elif kind == "VectorSquare":
            push(_SQUARE(pop()))
        elif kind == "SetVariable":
            variables[ins[1]] = pop()
        elif kind == "TrackGetObject":
            push(0.0)
        elif kind == "VectorMin":
            b = pop()
            push(_MIN(pop(), b))
        elif kind == "VectorClamp":
            hi, lo = pop(), pop()
            push(_MIN(hi, _MAX(lo, pop())))
        elif kind == "VectorMax":
            b = pop()
            push(_MAX(pop(), b))
        elif kind == "Unknown4F":
            b = pop()
            push(_POW(pop(), b))
        elif kind == "VectorRcp":
            push(_RCP(pop()))
        elif kind == "VectorSub":
            b = pop()
            push(_SUB(pop(), b))
        elif kind == "Unknown5C":
            del stack[-4:]
            push(0.0)
        elif kind == "TrackSetObject":
            pop()
        elif kind in ("Unknown71", "Unknown72", "Unknown57"):
            push(0.0)
        elif kind == "VectorEqual":
            b = pop()
            push(_EQ(pop(), b))
        elif kind == "VectorDeg2Rad":
            push(_RAD(pop()))
        elif kind == "VectorAbs":
            push(_ABS(pop()))
        elif kind == "PushVector":
            push(tuple(ins[1:5]))
        elif kind == "TrackValid":
            push(1.0 if (ins[1], ins[2], ins[3]) in state else 0.0)
        elif kind == "QuatMul":
            b = pop()
            pop()
            push(b)
        elif kind == "TrackGet":
            push(0.0)
        elif kind == "VectorTransform":
            pop()
            push(_vec(pop()))
        elif kind == "VectorNeg":
            push(_MUL(pop(), -1.0))
        elif kind == "TrackSetComp":
            state[(ins[1], ins[2], ins[3])] = float(_num(pop()))
        elif kind == "End":
            break
        else:
            raise ValueError(f"expression instruction {i - 1}: {kind} is not known")


def evaluate(set_name: str, values: dict, rest_state: Optional[dict] = None) -> dict:
    """{(track, bone tag): (x, y, z)} for slider values {id: value}, as raw program output."""
    state = dict(rest_state or {})
    for k, v in values.items():
        state[(64, int(k), 0)] = float(v)
    out = {}
    programs = data()["programs"]
    for key in data()["sets"][set_name]["programs"]:
        run(programs[key], state, out)
    return out


@lru_cache(maxsize=8)
def _rest(set_name: str) -> dict:
    return evaluate(set_name, {})


def offsets(set_name: str, values: dict, rest_state: Optional[dict] = None) -> dict:
    """{bone tag: {0: move, 1: turn (euler XYZ, radians), 2: scale change}} away from the rest
    result (all sliders 0). Channels that do not change are left out."""
    rest = _rest(set_name) if rest_state is None else evaluate(set_name, {}, rest_state)
    return _difference(evaluate(set_name, values, rest_state), rest)


def _difference(got: dict, rest: dict) -> dict:
    result: dict[int, dict[int, tuple]] = {}
    for (track, bone), v in got.items():
        if track not in (TRANSLATION, ROTATION, SCALE):
            continue
        r = rest.get((track, bone), (0.0, 0.0, 0.0))
        d = (v[0] - r[0], v[1] - r[1], v[2] - r[2])
        if max(abs(d[0]), abs(d[1]), abs(d[2])) > 1e-7:
            result.setdefault(bone, {})[track] = d
    return result


@lru_cache(maxsize=8)
def _face_programs(set_name: str) -> tuple[list, frozenset]:
    """(the set's programs that read face controls (track 25), what later programs write)."""
    programs = data()["programs"]
    keys = data()["sets"][set_name]["programs"]
    face = [k for k in keys if any(i[0] in ("TrackGetComp", "TrackValid") and i[1] == 25 for i in programs[k])]
    later = {(i[1], i[2]) for k in keys[keys.index(face[-1]) + 1:] for i in programs[k]
             if i[0] in ("TrackSet", "TrackSetOffset")} if face else set()
    return face, frozenset(later)


def animated_offsets(set_name: str, values: dict, faces: list) -> list[dict]:
    """offsets() for each frame of a face animation: faces is [{control id: (x, y)}], values the
    sliders. Only the programs that read face controls are run for every frame."""
    rest = _rest(set_name)
    base = evaluate(set_name, values)
    programs, later = _face_programs(set_name)
    out, last, last_result = [], None, None
    for face in faces:
        if face != last:
            state = {(25, int(k), c): float(v) for k, parts in face.items() for c, v in enumerate(parts)}
            for k, v in values.items():
                state[(64, int(k), 0)] = float(v)
            got = {}
            for key in programs:
                run(data()["programs"][key], state, got)
            merged = dict(base)
            merged.update((k, v) for k, v in got.items() if k not in later)
            last, last_result = face, _difference(merged, rest)
        out.append(last_result)
    return out


def bones_moved_by(set_name: str, slider_id: int) -> set[int]:
    """Bone tags a slider moves (at -1 or +1)."""
    tags = set()
    for v in (1.0, -1.0):
        tags |= set(offsets(set_name, {slider_id: v}))
    return tags

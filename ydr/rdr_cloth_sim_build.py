"""RDR2 cloth: build a .yld simulation from the cloth simulation mesh in Blender.

The yld export used to patch only the vertex positions into the original file. Everything
else in it -- the springs between simulation vertices, which vertices are pinned, the
triangles, each vertex's bone skinning and the per-vertex bridge data -- refers to vertices by
their number, so a new proxy mesh (other vertices, other order) exported as an exploded
cloth. This rebuilds all of that from the mesh when its vertices or faces changed.

Rules, measured on 382 of the game's cloth items (see RDR2 Cloth Format Notes.md):
- the pinned vertices come first, VerletCloth1/UnknownA2 says how many;
- one spring (Constraints) per mesh edge except between two pinned vertices: length^2,
  Unknown08 = share of the correction for the first vertex (free-free 0.5, pinned first 0,
  free first and pinned second 1), Unknown10 = 0.75 (91% of springs);
- no bend springs (Constraints2): 62% of the game's items have none;
- Controller/Vertices UnknownC/E = 0 (38% of all game sim vertices);
- BridgeSimGfx Unknown160 = 0..N-1, Unknown1A0 = the vertex's strongest skinning bone;
- the other per-vertex values (pin radius, inflation, weights, ...) and, unless the mesh says
  otherwise, the pinning and bone skinning come from the nearest vertex of the original sim.

The mesh can say otherwise with vertex groups: PINNED (weight > 0.5 = pinned) and one group per
bone (its name, or BONE.#<tag>). The importer creates both on the simulation mesh.

UnknownD0 (next to BoneIds) is not the bone's index in any meta_base skeleton (it differs per
ped for the same bone): bones the original sim used keep the game's value, new bones get their
index in the item's armature, which follows the ped skeleton's order.
"""

from typing import Optional
from xml.etree import ElementTree as ET

import bmesh
import bpy
import numpy as np

from .. import logger

PINNED_GROUP = "PINNED"
SKIN_TOLERANCE = 1e-3
MAX_SKIN_BONES = 8

# what export does with a simulation mesh
SAME = "same"           # only positions changed (or nothing): patch positions, as before
SKIN = "skin"           # same vertices and pinning, other bone skinning: patch the skinning
REBUILD = "rebuild"     # other vertices, faces or pinning: rebuild the simulation


# --------------------------------------------------------------------------------------------
# reading
# --------------------------------------------------------------------------------------------

def _num(el, tag, default=0.0):
    e = el.find(tag)
    return float(e.get("value")) if e is not None and e.get("value") is not None else default


def _floats(el) -> list[float]:
    return [float(x) for x in (el.text or "").split()] if el is not None else []


def _ints(el) -> list[int]:
    return [int(float(x)) for x in (el.text or "").split()] if el is not None else []


def template_controller(sim_obj) -> Optional[ET.Element]:
    """The cloth item's Controller element from the yld it was imported from."""
    item = template_item(sim_obj)
    return item.find("Controller") if item is not None else None


def template_item(sim_obj) -> Optional[ET.Element]:
    """The cloth item's element from the yld it was imported from."""
    import os

    root = None
    text = sim_obj.get("sz_cloth_yld_source")
    try:
        if text:
            root = ET.fromstring(text)
        else:
            path = sim_obj.get("sz_cloth_yld_path", "")
            if path and os.path.isfile(path):
                root = ET.parse(path).getroot()
    except ET.ParseError:
        return None
    if root is None or root.find("Clothes") is None:
        return None
    name = sim_obj.get("sz_rdr_cloth_name")
    for item in root.find("Clothes").findall("Item"):
        if (item.findtext("Name") or "").strip() == name:
            return item
    return None


class OldSim:
    """What the original simulation had, per vertex."""

    def __init__(self, ctrl: ET.Element):
        v1 = ctrl.find("VerletCloth1")
        self.positions = np.array([[float(p.find("Position").get(c)) for c in "xyz"] for p in v1.find("Vertices")],
                                  dtype=np.float64)
        self.n = len(self.positions)
        self.pinned = int(_num(v1, "UnknownA2"))
        tris = _ints(v1.find("Unknown160"))
        self.tris = np.array(tris[:len(tris) // 3 * 3], dtype=np.int64).reshape((-1, 3))
        self.bone_ids = _ints(ctrl.find("BoneIds"))
        self.d0 = _ints(ctrl.find("UnknownD0"))
        self.skin_w = np.zeros((self.n, MAX_SKIN_BONES))
        self.skin_i = np.zeros((self.n, MAX_SKIN_BONES), dtype=np.int64)
        bwi = ctrl.find("BoneWeightsInds")
        for row, item in enumerate(list(bwi) if bwi is not None else []):
            if row >= self.n:
                break
            for child in item:
                slot = child.tag[-1]
                if not slot.isdigit() or int(slot) >= MAX_SKIN_BONES:
                    continue
                if child.tag.startswith("Weight"):
                    self.skin_w[row, int(slot)] = float(child.get("value", 0))
                elif child.tag.startswith("Index"):
                    self.skin_i[row, int(slot)] = int(child.get("value", 0))
        bsg = ctrl.find("BridgeSimGfx")
        # per-vertex bridge lists: (tag, occurrence) -> (values, values per vertex)
        self.bridge = {}
        seen = {}
        for el in list(bsg) if bsg is not None else []:
            k = seen.get(el.tag, 0)
            seen[el.tag] = k + 1
            vals = _floats(el)
            if self.n and len(vals) % self.n == 0 and len(vals) >= self.n:
                self.bridge[(el.tag, k)] = (vals, len(vals) // self.n)

    def skin_by_tag(self) -> np.ndarray:
        """(n, len(bone_ids)) weights."""
        out = np.zeros((self.n, max(len(self.bone_ids), 1)))
        for slot in range(MAX_SKIN_BONES):
            idx = np.clip(self.skin_i[:, slot], 0, max(len(self.bone_ids) - 1, 0))
            np.add.at(out, (np.arange(self.n), idx), self.skin_w[:, slot])
        return out


def sim_positions(sim_obj) -> np.ndarray:
    mat = sim_obj.matrix_world
    return np.array([tuple(mat @ v.co) for v in sim_obj.data.vertices], dtype=np.float64).reshape((-1, 3))


def mesh_triangles(mesh) -> np.ndarray:
    mesh.calc_loop_triangles()
    tris = np.empty(len(mesh.loop_triangles) * 3, dtype=np.int64)
    mesh.loop_triangles.foreach_get("vertices", tris)
    return tris.reshape((-1, 3))


def _tri_keys(tris: np.ndarray) -> set:
    return {tuple(sorted(t)) for t in tris.tolist()}


def _nearest(points: np.ndarray, targets: np.ndarray) -> np.ndarray:
    from mathutils.kdtree import KDTree
    tree = KDTree(len(targets))
    for k, p in enumerate(targets):
        tree.insert(p, k)
    tree.balance()
    return np.array([tree.find(p)[1] for p in points], dtype=np.int64)


def item_armature(sim_obj):
    drawable = sim_obj.get("sz_rdr_cloth_drawable")
    if drawable is None:
        return None
    for obj in [drawable, *drawable.children_recursive]:
        if obj.type == "MESH":
            arm = obj.find_armature()
            if arm is not None:
                return arm
    parent = drawable.parent
    while parent is not None:
        if parent.type == "ARMATURE":
            return parent
        parent = parent.parent
    return None


def _group_weights(obj, group) -> np.ndarray:
    w = np.zeros(len(obj.data.vertices))
    for v in obj.data.vertices:
        for g in v.groups:
            if g.group == group.index:
                w[v.index] = g.weight
    return w


def pinned_mask(sim_obj, positions: np.ndarray, old: OldSim, nearest: np.ndarray) -> np.ndarray:
    group = sim_obj.vertex_groups.get(PINNED_GROUP)
    if group is not None:
        return _group_weights(sim_obj, group) > 0.5
    return nearest < old.pinned


def mesh_skinning(sim_obj, armature) -> Optional[tuple[list[int], np.ndarray]]:
    """(bone tags, (n, len(tags)) weights) from the mesh's bone vertex groups, or None."""
    tag_by_name = {b.name: int(b.bone_properties.tag) for b in armature.data.bones} if armature else {}
    groups = []
    for g in sim_obj.vertex_groups:
        tag = tag_by_name.get(g.name)
        if tag is None and g.name.startswith("BONE.#") and g.name[6:].isdecimal():
            tag = int(g.name[6:])
        if tag is not None:
            groups.append((g, tag))
    if not groups:
        return None
    tags = []
    for _, tag in groups:
        if tag not in tags:
            tags.append(tag)
    w = np.zeros((len(sim_obj.data.vertices), len(tags)))
    for g, tag in groups:
        w[:, tags.index(tag)] += _group_weights(sim_obj, g)
    if not w.any():
        return None
    return tags, w


def unheld_pieces(mesh, pinned: np.ndarray) -> int:
    """Separate pieces of the mesh without a pinned vertex: nothing holds them in-game."""
    parent = list(range(len(mesh.vertices)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for edge in mesh.edges:
        a, b = edge.vertices
        parent[root(a)] = root(b)
    held = {root(int(i)) for i in np.nonzero(pinned)[0]}
    return len({root(i) for i in range(len(parent))} - held)


def loose_pieces_warning(name: str, count: int) -> str:
    return (f"Cloth simulation mesh '{name}': {count} separate piece(s) have no pinned vertex, so nothing holds "
            f"them and they would fall off in-game. A mesh cut from a game model is split along its texture "
            f"seams: in Edit Mode select all and Merge by Distance (M, then B), or pin a vertex of each piece.")


def classify(sim_obj, old: OldSim, armature, mode: str) -> str:
    """What export has to do with this simulation mesh (see SAME / SKIN / REBUILD)."""
    if mode == "ALWAYS":
        return REBUILD
    n = len(sim_obj.data.vertices)
    if n != old.n or _tri_keys(mesh_triangles(sim_obj.data)) != _tri_keys(old.tris):
        return REBUILD
    group = sim_obj.vertex_groups.get(PINNED_GROUP)
    if group is not None:
        pinned = _group_weights(sim_obj, group) > 0.5
        if not np.array_equal(pinned, np.arange(n) < old.pinned):
            return REBUILD
    skin = mesh_skinning(sim_obj, armature)
    if skin is not None:
        tags, w = skin
        old_w = old.skin_by_tag()
        old_sums = old_w.sum(axis=1, keepdims=True)
        old_w = np.divide(old_w, old_sums, out=np.zeros_like(old_w), where=old_sums > 0)
        cmp = np.zeros_like(w)
        for k, tag in enumerate(tags):
            if tag in old.bone_ids:
                cmp[:, k] = old_w[:, old.bone_ids.index(tag)]
        sums = w.sum(axis=1, keepdims=True)
        w = np.divide(w, sums, out=np.zeros_like(w), where=sums > 0)
        if np.abs(w - cmp).max() > SKIN_TOLERANCE or old_w.sum() - cmp.sum() > SKIN_TOLERANCE * n:
            return SKIN
    return SAME


# --------------------------------------------------------------------------------------------
# preparing the mesh (before the item is exported: its re-bind reads the mesh in this order)
# --------------------------------------------------------------------------------------------

def put_pinned_first(sim_obj, pinned: np.ndarray) -> bool:
    """Reorder the mesh's vertices so the pinned ones come first (keeping their order)."""
    n = len(pinned)
    order = list(np.nonzero(pinned)[0]) + list(np.nonzero(~pinned)[0])
    if order == list(range(n)):
        return False
    bm = bmesh.new()
    bm.from_mesh(sim_obj.data)
    bm.verts.ensure_lookup_table()
    for new_index, old_index in enumerate(order):
        bm.verts[int(old_index)].index = new_index
    bm.verts.sort()
    bm.to_mesh(sim_obj.data)
    bm.free()
    sim_obj.data.update()
    return True


def prepare(sim_obj, mode: str) -> Optional[str]:
    """Called at the start of an RDR2 .ydd export for each simulation mesh. Decides what to do,
    and for a rebuild puts the pinned vertices first and records the mesh's own triangles, so
    the item's cloth vertices are bound to exactly the simulation the yld will hold."""
    ctrl = template_controller(sim_obj)
    if ctrl is None:
        return None
    old = OldSim(ctrl)
    armature = item_armature(sim_obj)
    action = classify(sim_obj, old, armature, mode)
    if action == REBUILD and mode == "POSITIONS":
        logger.error(
            f"Cloth simulation mesh '{sim_obj.name}' no longer matches its .yld (other vertices, faces "
            f"or pinning), and RDR Cloth Sim Mesh is set to Positions Only: its .yld is not exported, "
            f"because only moving the original vertices would make the cloth explode in-game. Set it to "
            f"Auto to build the simulation from the mesh.")
        sim_obj["_sz_sim_action"] = "refuse"
        return "refuse"
    if action == REBUILD:
        positions = sim_positions(sim_obj)
        nearest = _nearest(positions, old.positions) if old.n else np.zeros(len(positions), dtype=np.int64)
        pinned = pinned_mask(sim_obj, positions, old, nearest)
        loose = unheld_pieces(sim_obj.data, pinned)
        if loose:
            logger.warning(loose_pieces_warning(sim_obj.name, loose))
        put_pinned_first(sim_obj, pinned)
        sim_obj["sz_cloth_tri_indices"] = [int(i) for i in mesh_triangles(sim_obj.data).ravel()]
        sim_obj["sz_cloth_pinned_count"] = int(pinned.sum())
    sim_obj["_sz_sim_action"] = action
    return action


# --------------------------------------------------------------------------------------------
# writing
# --------------------------------------------------------------------------------------------

def _fmt(v: float) -> str:
    v = float(v)
    if v == int(v) and abs(v) < 1e15:
        return str(int(v))
    return f"{v:.9g}"


def _set_text(el: ET.Element, values, per_line: int = 0):
    vals = [_fmt(v) for v in values]
    el.text = " ".join(vals)


def _clear(el: ET.Element):
    for child in list(el):
        el.remove(child)


def _value_item(parent: ET.Element, tag: str, value):
    ET.SubElement(parent, tag, {"value": _fmt(value)})


def _write_vertices(el: ET.Element, positions: np.ndarray, c: int, e: int, digits: int):
    _clear(el)
    for p in positions:
        item = ET.SubElement(el, "Item")
        ET.SubElement(item, "Position", {"x": f"{p[0]:.{digits}f}", "y": f"{p[1]:.{digits}f}", "z": f"{p[2]:.{digits}f}"})
        _value_item(item, "UnknownC", c)
        _value_item(item, "UnknownE", e)


def _skinning(sim_obj, positions, old: OldSim, nearest, armature) -> tuple[list[int], list[int], np.ndarray, np.ndarray]:
    """(BoneIds, UnknownD0, weights (n, 8), indices (n, 8))."""
    skin = mesh_skinning(sim_obj, armature)
    if skin is None:
        tags = list(old.bone_ids)
        w = old.skin_by_tag()[nearest] if old.n else np.zeros((len(positions), max(len(tags), 1)))
    else:
        tags, w = skin
    w = w[:, :len(tags)] if tags else np.zeros((len(positions), 0))
    # bones nothing is weighted to are dropped; the original sim's order first
    used = [k for k in range(len(tags)) if w[:, k].any()]
    order = sorted(used, key=lambda k: (tags[k] not in old.bone_ids,
                                        old.bone_ids.index(tags[k]) if tags[k] in old.bone_ids else k))
    tags = [tags[k] for k in order]
    w = w[:, order] if order else np.zeros((len(positions), 0))
    arm_index = {int(b.bone_properties.tag): i for i, b in enumerate(armature.data.bones)} if armature else {}
    old_d0 = dict(zip(old.bone_ids, old.d0))
    d0 = [old_d0.get(t, arm_index.get(t, 0)) for t in tags]
    out_w = np.zeros((len(positions), MAX_SKIN_BONES))
    out_i = np.zeros((len(positions), MAX_SKIN_BONES), dtype=np.int64)
    for row in range(len(positions)):
        if not len(tags):
            break
        best = np.argsort(-w[row])[:MAX_SKIN_BONES]
        vals = w[row, best]
        total = vals.sum()
        if total <= 0:
            out_w[row, 0] = 1.0                      # nothing: follow the first bone
            continue
        out_w[row, :len(best)] = vals / total
        out_i[row, :len(best)] = best
    return tags, d0, out_w, out_i


def _write_skinning(ctrl: ET.Element, tags, d0, w, idx, bridge_tag_el: Optional[ET.Element]):
    ids = ctrl.find("BoneIds")
    if ids is None:
        ids = ET.SubElement(ctrl, "BoneIds")
    _set_text(ids, tags)
    d0_el = ctrl.find("UnknownD0")
    if d0_el is None:
        d0_el = ET.SubElement(ctrl, "UnknownD0")
    _set_text(d0_el, d0)
    bwi = ctrl.find("BoneWeightsInds")
    if bwi is None:
        bwi = ET.SubElement(ctrl, "BoneWeightsInds")
    _clear(bwi)
    for row in range(len(w)):
        item = ET.SubElement(bwi, "Item")
        for slot in range(MAX_SKIN_BONES):           # the game's files leave out zero values
            if w[row, slot] > 0:
                _value_item(item, f"Weight{slot}", round(float(w[row, slot]), 6))
        for slot in range(MAX_SKIN_BONES):
            if w[row, slot] > 0 and idx[row, slot]:
                _value_item(item, f"Index{slot}", int(idx[row, slot]))
    if bridge_tag_el is not None and len(tags):
        dominant = [tags[int(idx[row, int(np.argmax(w[row]))])] for row in range(len(w))]
        _set_text(bridge_tag_el, dominant)


def patch_skinning(ctrl: ET.Element, sim_obj) -> bool:
    """Same simulation, other bone skinning: rewrite only the skinning."""
    old = OldSim(ctrl)
    armature = item_armature(sim_obj)
    positions = sim_positions(sim_obj)
    tags, d0, w, idx = _skinning(sim_obj, positions, old, np.arange(len(positions)), armature)
    bsg = ctrl.find("BridgeSimGfx")
    _write_skinning(ctrl, tags, d0, w, idx, bsg.find("Unknown1A0") if bsg is not None else None)
    return True


def same_mesh(old: OldSim, positions: np.ndarray, tris: np.ndarray) -> Optional[np.ndarray]:
    """For every vertex the original's vertex, when the mesh is the original's own (the same
    triangles), moved or reordered. None when it is another mesh."""
    n = len(positions)
    if n != old.n or not n:
        return None
    real = {key for key in _tri_keys(old.tris) if len(set(key)) == 3}
    nearest, identity = _nearest(positions, old.positions), np.arange(n)
    unmoved = np.abs(positions - old.positions[nearest]).max() < 1e-4
    for mapping in ((nearest, identity) if unmoved else (identity, nearest)):
        if len(np.unique(mapping)) == n and _tri_keys(mapping[tris]) == real:
            return mapping
    return None


def _share(a: int, b: int, pinned: int) -> float:
    """How much of a spring's correction its first point takes (a pinned point takes none)."""
    return 0.0 if a < pinned else 1.0 if b < pinned else 0.5


def _write_spring(item: ET.Element, a: int, b: int, rest: float, share: float, other: dict):
    """The game's files leave out zero values."""
    _clear(item)
    values = {"Unknown00": a, "Unknown02": b, "Unknown04": rest, "Unknown08": share, **other}
    for tag, value in values.items():
        if value:
            _value_item(item, tag, value)


def _keep_springs(v1: ET.Element, old: OldSim, mapping: np.ndarray, positions: np.ndarray, pinned: int,
                  edges: set):
    """The mesh is the original's: keep its own springs, the bending ones too, with the rest
    lengths stretched as far as their points moved apart."""
    new_of = np.empty(old.n, dtype=np.int64)
    new_of[mapping] = np.arange(old.n)
    have = set()
    for name in ("Constraints", "Constraints2"):
        springs = v1.find(name)
        for item in list(springs) if springs is not None else []:
            was_a, was_b = int(_num(item, "Unknown00")), int(_num(item, "Unknown02"))
            a, b = int(new_of[was_a]), int(new_of[was_b])
            rest = _num(item, "Unknown04")
            if rest > 1e6:                              # the game's "does nothing", between pinned points
                if a >= pinned or b >= pinned:
                    springs.remove(item)
                    continue
            else:
                before = float(np.sum((old.positions[was_a] - old.positions[was_b]) ** 2))
                if before > 1e-12:
                    rest *= float(np.sum((positions[a] - positions[b]) ** 2)) / before
            other = {c.tag: float(c.get("value", 0)) for c in item
                     if c.tag not in ("Unknown00", "Unknown02", "Unknown04", "Unknown08")}
            _write_spring(item, a, b, rest, _share(a, b, pinned), other)
            if name == "Constraints":
                have.add((min(a, b), max(a, b)))
    cons = v1.find("Constraints")
    for a, b in sorted(edges - have):                   # edges that were between pinned points
        if a >= pinned or b >= pinned:
            _write_spring(ET.SubElement(cons, "Item"), a, b, float(np.sum((positions[a] - positions[b]) ** 2)),
                          _share(a, b, pinned), {"Unknown10": 0.75})


def rebuild_controller(ctrl: ET.Element, sim_obj) -> dict:
    """Rebuild everything in the cloth controller that depends on the simulation's vertices
    from the (already prepared) simulation mesh. Returns a summary."""
    old = OldSim(ctrl)
    armature = item_armature(sim_obj)
    positions = sim_positions(sim_obj)
    n = len(positions)
    pinned = int(sim_obj.get("sz_cloth_pinned_count", 0))
    tris = mesh_triangles(sim_obj.data)
    mapping = same_mesh(old, positions, tris)
    if mapping is not None:
        nearest = mapping                               # each point keeps its own data
    else:
        nearest = _nearest(positions, old.positions) if old.n else np.zeros(n, dtype=np.int64)

    v1 = ctrl.find("VerletCloth1")
    # pinned vertices first, how many
    a2 = v1.find("UnknownA2")
    if a2 is None:
        a2 = ET.SubElement(v1, "UnknownA2")
    a2.set("value", str(pinned))
    # triangles (both lists)
    for el in (v1.find("Unknown160"), ctrl.find("UnknownA0")):
        if el is not None:
            _set_text(el, tris.ravel())
    # positions
    for tag in ("Vertices", "Vertices2"):
        el = v1.find(tag)
        if el is None:
            el = ET.SubElement(v1, tag)
        _write_vertices(el, positions, 512, 8200, 8)
    cv = ctrl.find("Vertices")
    if cv is not None:
        _write_vertices(cv, positions, 0, 0, 6)
    # springs: the original's on its own mesh, else one for every edge but pinned-pinned
    edges = np.empty(len(sim_obj.data.edges) * 2, dtype=np.int64)
    sim_obj.data.edges.foreach_get("vertices", edges)
    edges = {tuple(sorted(e)) for e in edges.reshape((-1, 2)).tolist()}
    for a, b, c in tris.tolist():                     # loose faces without edges in the mesh data
        edges |= {tuple(sorted(p)) for p in ((a, b), (b, c), (c, a))}
    cons = v1.find("Constraints")
    if cons is None:
        cons = ET.SubElement(v1, "Constraints")
    c2 = v1.find("Constraints2")
    if mapping is not None:
        _keep_springs(v1, old, mapping, positions, pinned, edges)
    else:
        _clear(cons)
        for a, b in sorted(edges):
            if a < pinned and b < pinned:
                continue
            _write_spring(ET.SubElement(cons, "Item"), a, b,
                          round(float(np.sum((positions[a] - positions[b]) ** 2)), 6),
                          _share(a, b, pinned), {"Unknown10": 0.75})
        if c2 is not None:
            _clear(c2)
    # per-vertex bridge data from the nearest original vertex
    bsg = ctrl.find("BridgeSimGfx")
    if bsg is not None:
        seen = {}
        for el in list(bsg):
            k = seen.get(el.tag, 0)
            seen[el.tag] = k + 1
            if el.tag == "Unknown160":
                _set_text(el, range(n))
            elif el.tag == "Unknown1A0":
                continue                                # written with the skinning
            elif (el.tag, k) in old.bridge:
                vals, per = old.bridge[(el.tag, k)]
                _set_text(el, [vals[int(j) * per + q] for j in nearest for q in range(per)])
    # skinning
    tags, d0, w, idx = _skinning(sim_obj, positions, old, nearest, armature)
    _write_skinning(ctrl, tags, d0, w, idx, bsg.find("Unknown1A0") if bsg is not None else None)
    return {"vertices": n, "pinned": pinned, "triangles": len(tris), "springs": len(cons), "bones": len(tags),
            "bending springs": len(c2) if c2 is not None else 0, "kept springs": mapping is not None,
            "original vertices": old.n}


# --------------------------------------------------------------------------------------------
# import side and the "use as cloth sim" operator
# --------------------------------------------------------------------------------------------

def add_sim_vertex_groups(sim_obj, ctrl: ET.Element, armature) -> None:
    """PINNED and one group per skinning bone on an imported simulation mesh, so the pinning and
    the simulation's bone weights can be seen, edited and transferred to a new proxy mesh."""
    old = OldSim(ctrl)
    n = len(sim_obj.data.vertices)
    if n != old.n:
        return
    if old.pinned:
        g = sim_obj.vertex_groups.get(PINNED_GROUP) or sim_obj.vertex_groups.new(name=PINNED_GROUP)
        g.add(list(range(old.pinned)), 1.0, "REPLACE")
    if not old.bone_ids:
        return
    name_by_tag = {int(b.bone_properties.tag): b.name for b in armature.data.bones} if armature else {}
    w = old.skin_by_tag()
    for k, tag in enumerate(old.bone_ids):
        rows = np.nonzero(w[:, k] > 0)[0]
        if not len(rows):
            continue
        name = name_by_tag.get(tag, f"BONE.#{tag}")
        g = sim_obj.vertex_groups.get(name) or sim_obj.vertex_groups.new(name=name)
        for r in rows:
            g.add([int(r)], float(w[r, k]), "REPLACE")


SIM_PROPS = ("sz_rdr_cloth_sim", "sz_rdr_cloth_name", "sz_rdr_cloth_drawable", "sz_cloth_yld_path",
             "sz_cloth_yld_source")
STALE_PROPS = ("sz_cloth_tri_indices", "sz_cloth_constraints", "sz_cloth_constraints2", "sz_cloth_unkc",
               "sz_cloth_unke", "sz_cloth_pinned_count", "_sz_sim_action")


def only_mesh_of_item(obj) -> bool:
    """obj is the one mesh of its drawable: the item itself, not a proxy made from it."""
    from ..sollumz_properties import SollumType
    drawable = obj.parent
    return (obj.sollum_type == SollumType.DRAWABLE_MODEL and drawable is not None and
            not any(o != obj and o.sollum_type == SollumType.DRAWABLE_MODEL and "sz_rdr_cloth_sim" not in o
                    for o in drawable.children))


def as_plain_mesh(obj) -> bool:
    """A proxy cut or copied from the item is still a model of the drawable, with its armature and
    materials. Take that away, so it is only a simulation mesh. True when something was."""
    from ..lods import LODLevel
    from ..sollumz_properties import SollumType

    changed = False
    if obj.data.users > 1:              # a linked copy: the item keeps its own mesh as it is
        obj.data = obj.data.copy()
    if obj.parent is not None:
        world = obj.matrix_world.copy()
        obj.parent = None
        obj.matrix_world = world
        changed = True
    for modifier in [m for m in obj.modifiers if m.type == "ARMATURE"]:
        obj.modifiers.remove(modifier)
        changed = True
    if obj.sollum_type == SollumType.DRAWABLE_MODEL:
        lods = obj.sz_lods
        for level in LODLevel:          # the other levels still point at the item's meshes
            if level != lods.active_lod_level and lods.get_lod(level).mesh is not None:
                lods.get_lod(level).mesh = None
        obj.sollum_type = SollumType.NONE
        changed = True
    if obj.data.materials:
        obj.data.materials.clear()
        changed = True
    return changed


def use_as_cloth_sim(new_obj, old_obj) -> dict:
    """Make new_obj the cloth simulation mesh in place of old_obj."""
    detached = as_plain_mesh(new_obj)
    for prop in SIM_PROPS:
        if prop in old_obj:
            new_obj[prop] = old_obj[prop]
    for prop in STALE_PROPS:
        if prop in new_obj:
            del new_obj[prop]
    old_obj["sz_rdr_cloth_sim"] = False
    from . import rdr_cloth_values                  # edited capsules stay with the item
    for capsule in rdr_cloth_values.capsule_objects(old_obj):
        capsule.sz_rdr_capsule.sim = new_obj
    if rdr_cloth_values.LOADED in old_obj:
        new_obj[rdr_cloth_values.LOADED] = old_obj[rdr_cloth_values.LOADED]
    if not old_obj.name.endswith("_old"):
        old_obj.name = old_obj.name + "_old"
    new_obj.display_type = "WIRE"

    # starting pinning and bone weights: from the nearest old vertex, unless the mesh has its own
    ctrl = template_controller(new_obj)
    pos_new = sim_positions(new_obj)
    pos_old = sim_positions(old_obj)
    nearest = _nearest(pos_new, pos_old) if len(pos_old) else np.zeros(len(pos_new), dtype=np.int64)
    copied = []
    for g_old in old_obj.vertex_groups:
        if new_obj.vertex_groups.get(g_old.name) is not None:
            continue
        w_old = _group_weights(old_obj, g_old)
        w = w_old[nearest]
        if not w.any():
            continue
        g = new_obj.vertex_groups.new(name=g_old.name)
        for r in np.nonzero(w > 0)[0]:
            g.add([int(r)], float(w[r]), "REPLACE")
        copied.append(g_old.name)
    pinned = 0
    loose = 0
    group = new_obj.vertex_groups.get(PINNED_GROUP)
    if group is not None:
        mask = _group_weights(new_obj, group) > 0.5
        pinned = int(mask.sum())
        loose = unheld_pieces(new_obj.data, mask)
    return {"loose": loose, "groups": copied, "pinned": pinned, "has yld": ctrl is not None, "detached": detached,
            "modifiers": [m.name for m in new_obj.modifiers]}


class SOLLUMZ_OT_rdr_use_as_cloth_sim(bpy.types.Operator):
    bl_idname = "sollumz.rdr_use_as_cloth_sim"
    bl_label = "Use Selected Mesh as Cloth Sim"
    bl_description = ("Replace this cloth simulation mesh with the other selected mesh (a new proxy): it takes "
                      "over the cloth item and its .yld, and starts with the pinning (PINNED group) and bone "
                      "weights of the nearest old vertices. Export then builds the simulation from it. The old "
                      "mesh is kept, renamed _old")
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        old = context.active_object
        return (old is not None and bool(old.get("sz_rdr_cloth_sim")) and
                any(o.type == "MESH" and o != old for o in context.selected_objects))

    def execute(self, context):
        old = context.active_object
        new = next(o for o in context.selected_objects if o.type == "MESH" and o != old)
        if context.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")
        if not new.data.polygons:
            self.report({"ERROR"}, f"'{new.name}' has no faces: a cloth proxy needs them")
            return {"CANCELLED"}
        if only_mesh_of_item(new):
            self.report({"ERROR"}, f"'{new.name}' is the item's own mesh. Duplicate it (Shift+D), simplify the "
                                   f"copy and use that as the proxy")
            return {"CANCELLED"}
        result = use_as_cloth_sim(new, old)
        if not result["has yld"]:
            self.report({"WARNING"}, f"'{new.name}' took over, but the cloth item's .yld was not found: relink it "
                                     f"(Relink Cloth YLD) before exporting")
        msg = (f"'{new.name}' is now the cloth simulation mesh of '{new.get('sz_rdr_cloth_name')}' "
               f"({len(new.data.vertices)} vertices, {result['pinned']} pinned); copied groups: "
               f"{', '.join(result['groups'][:6]) or 'none'}. '{old.name}' is kept and no longer used")
        if result["detached"]:
            msg += f". '{new.name}' was taken out of the drawable (materials and armature removed)"
        if result["modifiers"]:
            self.report({"WARNING"}, f"'{new.name}' has modifiers that are not applied "
                                     f"({', '.join(result['modifiers'])}): the simulation is built from the mesh "
                                     f"without them")
        logger.info(msg)
        self.report({"INFO"}, msg)
        if result["loose"]:
            self.report({"WARNING"}, loose_pieces_warning(new.name, result["loose"]))
        context.view_layer.objects.active = new
        return {"FINISHED"}

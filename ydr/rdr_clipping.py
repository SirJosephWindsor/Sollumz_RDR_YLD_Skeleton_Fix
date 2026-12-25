"""Sollumz Tools > Sir Joseph's Fork Options > RDR2 Clipping Finder: where does an item poke
through the others, and the others through it?

Click one item and Find Clipping: it is checked against everything else that is shown. For
each thing it touches the finder works out which of the two is on top (from what the items
are, or from how most of the two surfaces lie) and reports what of the lower one comes
through the upper one. The meshes are taken as they are shown, so a pose, an animation frame
or expression sliders count; cloth is not simulated in Blender, so it is tested where the
skeleton puts it. Hair, beards and eyes are cut into the skin on purpose and are left out
unless asked for.

A point of the lower mesh pokes through when the upper mesh is just behind it (within
Depth, facing the same way) and nothing of the upper mesh is in front of it. It has to be
possible to see it from outside, past every item that is shown, and where it is deep the two
surfaces have to lie on each other. Only surfaces
that face away from the skeleton count, on both meshes: the lining of a sleeve and the
inside of a collar face the bone and are not something one can poke through from outside.
Upper vertices sunk under the lower surface are found the same way round, which catches the
places where the lower mesh has too few vertices to show it.

The result is a red overlay (not part of the model, never exported) and can be selected on
the mesh. With the animation option every frame of the scene range is tried and the worst
one is shown. The buttons (rdr_clipping_fix) move either item out or in out of the way, or
the clicked item away from everything at once; pressing one again starts from the shape the
item had before that press, so Gap and Smooth can be tried.
"""

import re
from collections import Counter
from functools import cached_property
from math import pi

import bpy
import numpy as np
from bpy.props import BoolProperty, CollectionProperty, EnumProperty, FloatProperty, IntProperty, PointerProperty, StringProperty
from bpy.types import Operator, Panel, PropertyGroup
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

from .. import logger
from ..sollumz_properties import SollumType

OVERLAY = "sz_rdr_clipping"
EPSILON = 0.0002       # a point this close to the other surface is touching it, not through
LIFT = 0.0015          # how far the overlay floats above the mesh
ALIGNED = 0.2          # dot product above which the two surfaces face the same way
LAYERED = 0.6          # ... and lie on each other if it is more than SHALLOW through: deep and at an
SHALLOW = 0.008        # angle is the side of a hem or a lapel tucked under, on purpose
OUTWARD = -0.1         # cosine to the direction away from the bone below which a surface faces it
ACCESSORY = 0.1        # square metres: smaller items (a chain, a badge, buttons) are worn on the others

# What goes over what, by the word in the item's name. Two items with different numbers are
# layered by them; for any other pair (pants and boots...) the shapes decide.
LAYERS = {"head": 0, "hand": 0, "hands": 0, "body": 0, "torso": 0, "teeth": 0, "shirt": 2, "tie": 3,
          "necktie": 3, "neckwear": 3, "neckerchief": 3, "cravat": 3, "vest": 4, "waistcoat": 4, "chain": 5,
          "watch": 5, "badge": 5, "coat": 6, "jacket": 6, "hat": 7}
OTHER_WORDS = {"pants", "legs", "boot", "boots", "gloves", "belt", "gunbelt", "holster", "suspenders", "skirt",
               "poncho", "spurs", "hair", "beard", "goatee", "mustache", "eyebrows", "eyes", "mask", "scarf"}


def is_skin(obj) -> bool:
    for material in obj.data.materials:
        properties = getattr(material, "shader_properties", None)
        name = (getattr(properties, "filename", "") or "").lower()
        if "skin" in name or "head" in name:
            return True
    return False


def _usable(obj) -> bool:
    return (obj.type == "MESH" and len(obj.data.polygons) > 0 and not obj.get(OVERLAY)
            and not obj.get("sz_rdr_cloth_sim") and not obj.sz_rdr_capsule.is_capsule)


def _shaders(obj) -> list:
    return [(getattr(getattr(m, "shader_properties", None), "filename", "") or "").lower()
            for m in obj.data.materials if m is not None]


def is_hair(obj) -> bool:
    """Hair, beards, eyebrows and eyes: they sit inside the skin on purpose."""
    names = _shaders(obj)
    return bool(names) and all("hair" in n or "eye" in n for n in names)


def _drawable(obj):
    parent = obj
    while parent is not None:
        if parent.sollum_type == SollumType.DRAWABLE:
            return parent
        parent = parent.parent
    return None


def _label(obj) -> str:
    drawable = _drawable(obj)
    return drawable.name if drawable is not None else obj.name


def _words(label: str) -> list:
    return [w for w in re.split(r"[^a-z]+", label.lower()) if w]


def layer_of(label: str):
    return next((LAYERS[w] for w in reversed(_words(label)) if w in LAYERS), None)


def short_names(labels: list) -> dict:
    """"CS_Joseph_Windsor_Shirt_01" -> "Shirt", for the buttons; the full name where two
    items would be called the same."""
    word = {label: next((w.capitalize() for w in reversed(_words(label)) if w in LAYERS or w in OTHER_WORDS), label)
            for label in labels}
    taken = Counter(word.values())
    return {label: name if taken[name] == 1 else label for label, name in word.items()}


def pick(context, hair: bool = False) -> tuple[list, dict]:
    """(the meshes of the clicked item, {name: meshes} of every other item shown).
    Raises ValueError."""
    active = context.active_object
    if active is None:
        raise ValueError("Click the item to check first")
    shown = [o for o in context.view_layer.objects if o.visible_get() and _usable(o)]
    clicked = _drawable(active) if active.type != "ARMATURE" or active.sollum_type == SollumType.DRAWABLE else None
    chosen = [o for o in shown if clicked is not None and _drawable(o) == clicked]
    if not chosen:
        if not _usable(active):
            raise ValueError("Click the item to check first (its mesh, not the skeleton)")
        chosen = [active]
    others: dict = {}
    for obj in shown:
        if obj not in chosen and (hair or not is_hair(obj)):
            others.setdefault(_label(obj), []).append(obj)
    if not others:
        raise ValueError("Nothing else is shown to check it against")
    return chosen, others


def _segments(obj):
    """The skeleton the mesh is bound to, as (starts, ends) of bone-to-child lines in world
    space; None without one."""
    armature = next((m.object for m in obj.modifiers if m.type == "ARMATURE" and m.object), None)
    if armature is None:
        return None
    matrix = armature.matrix_world
    starts, ends = [], []
    for bone in armature.pose.bones:
        if not bone.name.startswith("SKEL_") or bone.name == "SKEL_ROOT":
            continue
        for child in bone.children:
            if child.name.startswith("SKEL_"):
                starts.append(matrix @ bone.head)
                ends.append(matrix @ child.head)
    if not starts:
        return None
    return np.array(starts, dtype=np.float64), np.array(ends, dtype=np.float64)


def _faces_outward(points, normals, segments) -> np.ndarray:
    """True where the surface does not face its nearest bone."""
    if segments is None:
        return np.ones(len(points), dtype=bool)
    starts, ends = segments
    along = ends - starts
    length = np.maximum((along * along).sum(axis=1), 1e-12)
    out = np.empty(len(points), dtype=bool)
    for i in range(0, len(points), 2048):
        p = points[i:i + 2048]
        t = np.clip(((p[:, None, :] - starts) * along).sum(axis=2) / length, 0.0, 1.0)
        away = p[:, None, :] - (starts + t[:, :, None] * along)
        nearest = (away * away).sum(axis=2).argmin(axis=1)
        away = away[np.arange(len(p)), nearest]
        away /= np.maximum(np.linalg.norm(away, axis=1, keepdims=True), 1e-12)
        out[i:i + 2048] = (away * normals[i:i + 2048]).sum(axis=1) > OUTWARD
    return out


class _Shape:
    """A mesh as it is shown, in world space."""

    def __init__(self, obj, depsgraph, segments=None):
        evaluated = obj.evaluated_get(depsgraph)
        mesh = evaluated.to_mesh()
        try:
            count = len(mesh.vertices)
            co = np.empty(count * 3, dtype=np.float64)
            normals = np.empty(count * 3, dtype=np.float64)
            flat = np.empty(count * 3, dtype=np.float32)
            mesh.vertices.foreach_get("co", flat)
            co[:] = flat
            mesh.vertices.foreach_get("normal", flat)
            normals[:] = flat
            matrix = np.array(evaluated.matrix_world, dtype=np.float64)
            rotation = np.linalg.inv(matrix[:3, :3]).T
            normals = normals.reshape((-1, 3)) @ rotation.T
            normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
            self.co = co.reshape((-1, 3)) @ matrix[:3, :3].T + matrix[:3, 3]
            self.normals = normals
            # the faces as arrays: one face at a time in Python is most of the search's time
            self._corners = np.empty(len(mesh.loops), dtype=np.int32)
            self._starts = np.empty(len(mesh.polygons), dtype=np.int32)
            self._totals = np.empty(len(mesh.polygons), dtype=np.int32)
            mesh.loops.foreach_get("vertex_index", self._corners)
            mesh.polygons.foreach_get("loop_start", self._starts)
            mesh.polygons.foreach_get("loop_total", self._totals)
        finally:
            evaluated.to_mesh_clear()
        corners = self._corners.tolist()
        self.faces = [tuple(corners[s:s + n]) for s, n in zip(self._starts.tolist(), self._totals.tolist())]
        self.tree = BVHTree.FromPolygons(self.co.tolist(), self.faces)
        self._segments = segments

    # worked out when first asked for: an item that only hides others needs none of these

    def _per_face(self, values: np.ndarray) -> np.ndarray:
        """The sum over each face's corners of one row per corner."""
        return np.add.reduceat(values, self._starts, axis=0) if len(self._starts) else np.empty((0, 3))

    @cached_property
    def outward(self) -> np.ndarray:
        return _faces_outward(self.co, self.normals, self._segments)

    @cached_property
    def face_outward(self) -> np.ndarray:
        centres = self._per_face(self.co[self._corners]) / self._totals[:, None]
        normals = self._per_face(self.normals[self._corners])
        normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
        return _faces_outward(centres, normals, self._segments)

    @cached_property
    def area(self) -> float:
        following = np.arange(len(self._corners)) + 1
        following[self._starts + self._totals - 1] = self._starts
        crosses = np.cross(self.co[self._corners], self.co[self._corners[following]])
        return float(np.linalg.norm(self._per_face(crosses), axis=1).sum() / 2)


def _covered(tree, point, normal, reach: float) -> bool:
    """Is there a surface of the upper mesh in front of the point?"""
    return tree.ray_cast(point + normal * EPSILON, normal, reach)[0] is not None


def _seen(trees: tuple, point, normal) -> bool:
    """Can the point be looked at from outside: does one of a cone of rays get away from both
    meshes? False deep in an armpit or between two layers."""
    side = normal.orthogonal().normalized()
    cone = [normal]
    for k in range(8):
        turned = Matrix.Rotation(k * pi / 4, 3, normal) @ side
        cone.append((normal + turned).normalized())
    return any(all(tree.ray_cast(point + way * EPSILON * 5, way, 1.0)[0] is None for tree in trees) for way in cone)


def _layered(a, b, distance: float) -> bool:
    return a.dot(b) >= (ALIGNED if distance < SHALLOW else LAYERED)


def pokes(inner: _Shape, outer: _Shape, reach: float, hides: tuple = ()) -> tuple[list, list]:
    """What shows through: (inner vertex, outer face it came through, how far) and
    (outer vertex, inner face it is sunk under, how far). hides: trees of the other items
    shown, which can cover it up."""
    through, sunk = [], []
    trees = (inner.tree, outer.tree, *hides)
    points = [Vector(p) for p in inner.co]
    normals = [Vector(n) for n in inner.normals]
    lo, hi = outer.co.min(axis=0) - reach, outer.co.max(axis=0) + reach
    near = np.nonzero(((inner.co >= lo) & (inner.co <= hi)).all(axis=1) & inner.outward)[0]
    for i in near.tolist():
        point, normal = points[i], normals[i]
        hit, hit_normal, face, distance = outer.tree.ray_cast(point - normal * EPSILON, -normal, reach)
        if hit is None or not _layered(hit_normal, normal, distance) or not outer.face_outward[face]:
            continue
        if not _covered(outer.tree, point, normal, reach) and _seen(trees, point, normal):
            through.append((i, face, distance))

    # the other way round: upper vertices under the lower surface
    for i in np.nonzero(outer.outward)[0].tolist():
        point, normal = Vector(outer.co[i]), Vector(outer.normals[i])
        hit, hit_normal, face, distance = inner.tree.ray_cast(point + normal * EPSILON, normal, reach)
        if hit is None or not _layered(hit_normal, normal, distance) or not inner.face_outward[face]:
            continue
        if not _covered(outer.tree, hit, hit_normal, reach) and _seen(trees, hit, hit_normal):
            sunk.append((i, face, distance))
    return through, sunk


def clipped(inner: _Shape, outer: _Shape, reach: float, hides: tuple = ()) -> tuple[set, set]:
    """(vertices of inner that are through outer, faces of inner that are)."""
    through, sunk = pokes(inner, outer, reach, hides)
    verts = {i for i, _, _ in through}
    faces = {face for _, face, _ in sunk}
    shown = {index for index, face in enumerate(inner.faces)
             if inner.face_outward[index] and any(v in verts for v in face)}
    for index in faces:                     # found from above: their corners are the points
        verts.update(inner.faces[index])
    return verts, faces | shown


def _near(a: _Shape, b: _Shape, reach: float) -> bool:
    return bool((a.co.min(axis=0) <= b.co.max(axis=0) + reach).all()
                and (b.co.min(axis=0) <= a.co.max(axis=0) + reach).all())


def _votes(a: _Shape, b: _Shape, reach: float) -> tuple[int, int]:
    """How many points of a lie on top of b, and how many under it."""
    over = under = 0
    lo, hi = b.co.min(axis=0) - reach, b.co.max(axis=0) + reach
    near = np.nonzero(((a.co >= lo) & (a.co <= hi)).all(axis=1) & a.outward)[0]
    for i in near[::len(near) // 800 + 1].tolist():       # enough for a majority
        point, normal = Vector(a.co[i]), Vector(a.normals[i])
        down = b.tree.ray_cast(point - normal * EPSILON, -normal, reach)
        up = b.tree.ray_cast(point + normal * EPSILON, normal, reach)
        below = down[0] is not None and down[1].dot(normal) >= ALIGNED
        above = up[0] is not None and up[1].dot(normal) >= ALIGNED
        over += below and not above
        under += above and not below
    return over, under


def _shapes(context, objects: list) -> dict:
    depsgraph = context.evaluated_depsgraph_get()
    segments = next((s for s in (_segments(o) for o in objects) if s is not None), None)
    return {o.name: _Shape(o, depsgraph, segments) for o in objects}


def _area(shapes: list) -> float:
    return sum(shape.area for shape in shapes)


def layering(context, chosen: list, others: dict, reach: float) -> dict:
    """{name: True where the chosen item is on top of that one, False where it is under it}, for
    the items it lies against."""
    shapes = _shapes(context, [*chosen, *(o for group in others.values() for o in group)])
    mine = layer_of(_label(chosen[0]))
    small = _area([shapes[o.name] for o in chosen]) < ACCESSORY
    out = {}
    for name, group in others.items():
        over = under = 0
        for a in chosen:
            for b in group:
                if _near(shapes[a.name], shapes[b.name], reach):
                    above, below = _votes(shapes[a.name], shapes[b.name], reach)
                    over, under = over + above, under + below
                    above, below = _votes(shapes[b.name], shapes[a.name], reach)
                    over, under = over + below, under + above
        if not over + under:
            continue
        theirs = layer_of(name)
        if None not in (mine, theirs) and mine != theirs:
            out[name] = mine > theirs
        elif small != (_area([shapes[o.name] for o in group]) < ACCESSORY):
            out[name] = small       # a chain, a badge, a button is worn on the garment
        else:
            out[name] = over >= under
    return {name: bool(on_top) for name, on_top in out.items()}


def measure(context, chosen: list, groups: dict, hair: bool, reach: float) -> dict:
    """{name of the other item: {lower mesh name: (vertices, faces, shape)}} of the current
    frame; only what clips. groups: {name: (meshes, chosen is on top)}."""
    involved = [*chosen, *(o for meshes, _ in groups.values() for o in meshes)]
    hiding = [o for o in context.view_layer.objects
              if o.visible_get() and _usable(o) and (hair or not is_hair(o)) and o not in involved]
    shapes = _shapes(context, involved + hiding)
    found: dict = {}
    for name, (meshes, on_top) in groups.items():
        lower, upper = (meshes, chosen) if on_top else (chosen, meshes)
        for inner in lower:
            for outer in upper:
                a, b = shapes[inner.name], shapes[outer.name]
                if not _near(a, b, reach):
                    continue
                hides = tuple(s.tree for n, s in shapes.items() if n not in (inner.name, outer.name))
                verts, faces = clipped(a, b, reach, hides)
                if verts:
                    entry = found.setdefault(name, {}).setdefault(inner.name, (set(), set(), a))
                    entry[0].update(verts)
                    entry[1].update(faces)
    return found


def clear_overlay():
    for obj in [o for o in bpy.data.objects if o.get(OVERLAY)]:
        mesh = obj.data
        bpy.data.objects.remove(obj)
        if mesh.users == 0:
            bpy.data.meshes.remove(mesh)


def _overlay_material():
    material = bpy.data.materials.get(OVERLAY)
    if material is None:
        material = bpy.data.materials.new(OVERLAY)
        material.diffuse_color = (1.0, 0.02, 0.02, 1.0)
        material.use_nodes = True
        nodes = material.node_tree.nodes
        nodes.clear()
        emission = nodes.new("ShaderNodeEmission")
        emission.inputs["Color"].default_value = (1.0, 0.02, 0.02, 1.0)
        output = nodes.new("ShaderNodeOutputMaterial")
        material.node_tree.links.new(emission.outputs["Emission"], output.inputs["Surface"])
    return material


def show_overlay(context, found: dict):
    """One red mesh over every face that pokes through. found: what measure() returns."""
    clear_overlay()
    coords, faces = [], []
    marked: dict = {}
    for meshes in found.values():
        for name, (_, inner_faces, shape) in meshes.items():
            marked.setdefault(name, (set(), shape))[0].update(inner_faces)
    for inner_faces, shape in marked.values():
        lifted = shape.co + shape.normals * LIFT
        used: dict = {}
        for index in sorted(inner_faces):
            face = []
            for v in shape.faces[index]:
                if v not in used:
                    used[v] = len(coords)
                    coords.append(tuple(lifted[v]))
                face.append(used[v])
            faces.append(face)
    if not faces:
        return None
    mesh = bpy.data.meshes.new("Clipping (preview)")
    mesh.from_pydata(coords, [], faces)
    mesh.materials.append(_overlay_material())
    obj = bpy.data.objects.new("Clipping (preview)", mesh)
    obj[OVERLAY] = True
    obj.color = (1.0, 0.02, 0.02, 1.0)
    obj.show_in_front = True
    obj.hide_select = True
    obj.hide_render = True
    context.scene.collection.objects.link(obj)
    return obj


def poses(context, objects: list, frames) -> list:
    """One frame for every different shape the objects take over these frames, the current one
    first. Trying a frame again in a pose already tried finds nothing new."""
    scene = context.scene
    now = scene.frame_current
    seen: set = set()
    out: list = []
    try:
        for frame in (now, *frames):
            scene.frame_set(frame)
            depsgraph = context.evaluated_depsgraph_get()
            shape: list = []
            for obj in objects:
                evaluated = obj.evaluated_get(depsgraph)
                if not obj.visible_get():
                    shape.append(None)
                    continue
                co = np.empty(len(evaluated.data.vertices) * 3, dtype=np.float32)
                evaluated.data.vertices.foreach_get("co", co)
                shape.append((co.tobytes(), np.array(evaluated.matrix_world, dtype=np.float32).tobytes()))
            key = tuple(shape)
            if key not in seen:
                seen.add(key)
                out.append(frame)
    finally:
        scene.frame_set(now)
    return out


def find(context, chosen: list, groups: dict, hair: bool, reach: float, frames=None) -> tuple[dict, dict, int]:
    """({name: {mesh: vertices}} over all frames, what the worst frame shows, that frame).

    frames: the frame numbers to try; None: only what is shown now."""
    scene = context.scene
    clear_overlay()
    union: dict = {}

    def add(found):
        for name, meshes in found.items():
            for mesh, (verts, _, _) in meshes.items():
                union.setdefault(name, {}).setdefault(mesh, set()).update(verts)
        return sum(len(v[0]) for meshes in found.values() for v in meshes.values())

    if frames is None:
        found = measure(context, chosen, groups, hair, reach)
        add(found)
        return union, found, scene.frame_current
    worst, worst_count, worst_frame = {}, -1, scene.frame_current
    start = scene.frame_current
    wm = context.window_manager
    wm.progress_begin(0, len(frames))
    try:
        for i, frame in enumerate(frames):
            scene.frame_set(frame)
            found = measure(context, chosen, groups, hair, reach)
            count = add(found)
            if count > worst_count:
                worst, worst_count, worst_frame = found, count, frame
            wm.progress_update(i)
    finally:
        wm.progress_end()
        scene.frame_set(worst_frame if worst_count > 0 else start)
    return union, worst, worst_frame


# ---- UI --------------------------------------------------------------------------------

_VERTICES: dict = {}     # name of the other item -> {lower mesh: vertex indices} (too many for ID properties)
_LAST: dict = {}         # what the last search compared, see search()


def _groups() -> tuple[list, dict]:
    """The meshes of the last search that are still there."""
    def meshes(names):
        return [o for n in names if (o := bpy.data.objects.get(n)) is not None]

    chosen = meshes(_LAST.get("chosen", []))
    groups = {name: (found, on_top) for name, (names, on_top) in _LAST.get("groups", {}).items()
              if (found := meshes(names))}
    return chosen, groups


class RDRClippingItem(PropertyGroup):
    name: StringProperty()       # the other item
    count: IntProperty()
    on_top: BoolProperty()       # the clicked item is the upper one of the two


class RDRClippingSettings(PropertyGroup):
    depth: FloatProperty(name="Depth", subtype="DISTANCE", default=0.03, min=0.002, soft_max=0.1,
                         description="How far through the upper item something is still counted. Larger finds "
                                     "bigger pokes; too large finds the far side of loose clothing")
    animation: BoolProperty(name="Whole Animation", default=False,
                            description="Try every frame of the scene's frame range and show the worst one")
    step: IntProperty(name="Every Nth Frame", default=3, min=1, max=100)
    hair: BoolProperty(name="Also Check Hair", default=False,
                       description="Check against hair, beards, eyebrows and eyes too. They sit inside the skin "
                                   "on purpose, so expect a lot of points there")
    gap: FloatProperty(name="Gap", subtype="DISTANCE", default=0.002, min=0.0, soft_max=0.01,
                       description="How far apart Move leaves the two surfaces")
    falloff: FloatProperty(name="Smooth", subtype="DISTANCE", default=0.03, min=0.01, soft_max=0.1,
                           description="How gradually the moved item bends. Larger keeps its shape better but moves "
                                       "more of it")
    results: CollectionProperty(type=RDRClippingItem)
    summary: StringProperty()


class SOLLUMZ_OT_rdr_find_clipping(Operator):
    bl_idname = "sollumz.rdr_find_clipping"
    bl_label = "Find Clipping"
    bl_description = ("Check the clicked item against everything else that is shown, and mark in red what pokes "
                      "through")
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        settings = context.scene.sz_rdr_clipping
        if context.object is not None and context.object.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")
        clear_overlay()
        _LAST.clear()       # a new search: forget what the last one had listed
        if context.window:
            context.window.cursor_set("WAIT")
        try:
            chosen, others = pick(context, settings.hair)
            over = layering(context, chosen, others, settings.depth)
        except ValueError as e:
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}
        finally:
            if context.window:
                context.window.cursor_set("DEFAULT")
        search(context, chosen, {name: (others[name], on_top) for name, on_top in over.items()})
        self.report({"WARNING"} if any(r.count for r in settings.results) else {"INFO"}, settings.summary)
        return {"FINISHED"}


def _frames(scene, settings):
    return range(scene.frame_start, scene.frame_end + 1, settings.step) if settings.animation else None


def search(context, chosen: list, groups: dict) -> int:
    """Find the clipping and fill the overlay and the list. Returns how many points are through."""
    scene = context.scene
    settings = scene.sz_rdr_clipping
    frames = _frames(scene, settings)
    if frames is not None:
        frames = poses(context, [o for o in context.view_layer.objects if _usable(o)], frames)
    union, worst, frame = find(context, chosen, groups, settings.hair, settings.depth, frames)
    show_overlay(context, worst)

    # places fixed since Find Clipping stay listed, so their buttons can be pressed again
    seen = [r.name for r in settings.results] if _LAST.get("chosen") == [o.name for o in chosen] else []
    settings.results.clear()
    _VERTICES.clear()
    _LAST.clear()
    _LAST.update(chosen=[o.name for o in chosen], label=_label(chosen[0]),
                 groups={name: ([o.name for o in meshes], on_top) for name, (meshes, on_top) in groups.items()})
    counts = {name: sum(map(len, meshes.values())) for name, meshes in union.items()}
    listed = {name: 0 for name in seen if name in groups} | counts
    for name, count in sorted(listed.items(), key=lambda kv: -kv[1]):
        item = settings.results.add()
        item.name, item.count, item.on_top = name, count, groups[name][1]
        _VERTICES[name] = {mesh: sorted(verts) for mesh, verts in union.get(name, {}).items()}
    total = sum(counts.values())
    short = short_names([_LAST["label"], *groups])[_LAST["label"]]
    if not total:
        settings.summary = (f"{short}: no clipping against {len(groups)} item" + ("" if len(groups) == 1 else "s")
                            if groups else f"{short} does not lie against anything shown")
        return 0
    settings.summary = f"{short}: {total} points in {len(counts)} place" + ("" if len(counts) == 1 else "s")
    if frames is not None:
        settings.summary += f" (worst frame {frame}, shown)" if len(frames) > 1 else " (nothing moves over the frames)"
    logger.info(f"Clipping: {settings.summary}: " + ", ".join(f"{n} {c}" for n, c in counts.items()))
    return total


class SOLLUMZ_OT_rdr_fix_clipping(Operator):
    bl_idname = "sollumz.rdr_fix_clipping"
    bl_label = "Move Clipping Item"
    bl_options = {"REGISTER", "UNDO"}

    name: StringProperty(name="Against", description="The other item of the pair; empty for all of them")
    move: EnumProperty(name="Move", items=[
        ("CHOSEN", "Checked Item", "Move the item that was checked"),
        ("OTHER", "The Other", "Move the other item of the pair")])

    @classmethod
    def description(cls, context, properties):
        if not properties.name:
            return ("Bend the checked item out over what is under it and in under what is over it. "
                    "Nothing else moves. Ctrl+Z undoes it")
        chosen_on_top = _LAST.get("groups", {}).get(properties.name, (None, True))[1]
        out = chosen_on_top == (properties.move == "CHOSEN")
        return ("Bend this item outwards until it sits on top of the other"
                if out else "Bend this item inwards until it is hidden under the other") + ". Ctrl+Z undoes it"

    @classmethod
    def poll(cls, context):
        from . import rdr_clipping_fix

        if "chosen" in _LAST and (context.scene.sz_rdr_clipping.results or rdr_clipping_fix.moved_items()):
            return True
        cls.poll_message_set("Press Find Clipping first")
        return False

    def execute(self, context):
        from . import rdr_clipping_fix

        settings = context.scene.sz_rdr_clipping
        chosen, groups = _groups()
        if not chosen or not groups or (self.name and self.name not in groups):
            self.report({"WARNING"}, "Search for clipping again")
            return {"CANCELLED"}
        # [(mesh to move, [(what it has to get clear of, outwards or not)])]
        if not self.name:       # everything at once, moving only the checked item
            pairs = [(r.name, groups[r.name]) for r in settings.results if r.name in groups]
            under = [o for _, (meshes, on_top) in pairs if on_top for o in meshes]
            over = [o for _, (meshes, on_top) in pairs if not on_top for o in meshes]
            steps = [(others, out) for others, out in ((under, True), (over, False)) if others]
            jobs = [(obj, steps) for obj in chosen]
        else:
            meshes, on_top = groups[self.name]
            moving, still = (chosen, meshes) if self.move == "CHOSEN" else (meshes, chosen)
            out = on_top == (self.move == "CHOSEN")
            jobs = [(obj, [(still, out)]) for obj in moving]
        if not jobs or not jobs[0][1]:
            self.report({"WARNING"}, "Nothing is left to fix")
            return {"CANCELLED"}
        if context.object is not None and context.object.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")
        clear_overlay()
        before = sum(item.count for item in settings.results)
        action = f"{self.move}:{self.name}"
        moved = 0
        try:
            for obj, steps in jobs:
                moved += rdr_clipping_fix.apply(context, obj, action, steps, settings.depth, settings.gap,
                                                settings.falloff, _frames(context.scene, settings))
        except ValueError as e:
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}
        left = search(context, chosen, groups)
        logger.info(f"Clipping fix: {action}, {moved} vertices moved, {before} -> {left} points")
        if not moved:
            self.report({"WARNING"}, "Nothing needed moving: try a larger Depth")
            return {"FINISHED"}
        settings.summary = ("Moved: no clipping left" if not left else f"Moved: {left} points still through")
        self.report({"INFO"}, f"{moved} vertices moved; {left} points still through")
        return {"FINISHED"}


class SOLLUMZ_OT_rdr_put_back(Operator):
    bl_idname = "sollumz.rdr_clipping_put_back"
    bl_label = "Put Back"
    bl_description = "Give this item the shape it had before the clipping buttons moved it"
    bl_options = {"REGISTER", "UNDO"}

    name: StringProperty()

    def execute(self, context):
        from . import rdr_clipping_fix

        if context.object is not None and context.object.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")
        obj = bpy.data.objects.get(self.name)
        if obj is None or not rdr_clipping_fix.put_back(obj):
            self.report({"WARNING"}, "It has been edited since: use Ctrl+Z instead")
            return {"CANCELLED"}
        chosen, groups = _groups()
        if chosen and groups:
            context.view_layer.update()
            search(context, chosen, groups)
        self.report({"INFO"}, f"{_label(obj)} is as it was")
        return {"FINISHED"}


class SOLLUMZ_OT_rdr_clipping_swap(Operator):
    bl_idname = "sollumz.rdr_clipping_swap"
    bl_label = "Swap Which Is On Top"
    bl_description = "The finder took these two the wrong way round: treat the other one as the upper item"
    bl_options = {"REGISTER", "UNDO"}

    name: StringProperty()

    def execute(self, context):
        chosen, groups = _groups()
        if not chosen or self.name not in groups:
            self.report({"WARNING"}, "Search for clipping again")
            return {"CANCELLED"}
        meshes, on_top = groups[self.name]
        groups[self.name] = (meshes, not on_top)
        search(context, chosen, groups)
        self.report({"INFO"}, context.scene.sz_rdr_clipping.summary)
        return {"FINISHED"}


class SOLLUMZ_OT_rdr_clipping_select(Operator):
    bl_idname = "sollumz.rdr_clipping_select"
    bl_label = "Select"
    bl_description = "Select the points that poke through here, in edit mode"
    bl_options = {"REGISTER", "UNDO"}

    name: StringProperty()

    def execute(self, context):
        from .rdr_export_check import select_elements

        meshes = _VERTICES.get(self.name, {})
        mesh = max(meshes, key=lambda m: len(meshes[m]), default=None)
        obj = bpy.data.objects.get(mesh) if mesh else None
        if obj is None:
            self.report({"WARNING"}, "Search for clipping again")
            return {"CANCELLED"}
        if context.object is not None and context.object.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")
        lods = getattr(obj, "sz_lods", None)
        level = lods.active_lod_level if lods is not None else ""
        n = select_elements(context, obj, level, "VERT", meshes[mesh])
        self.report({"INFO"}, f"Selected {n} vertices of {_label(obj)}")
        return {"FINISHED"}


class SOLLUMZ_OT_rdr_clipping_clear(Operator):
    bl_idname = "sollumz.rdr_clipping_clear"
    bl_label = "Clear"
    bl_description = "Remove the red overlay and the list"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        clear_overlay()
        context.scene.sz_rdr_clipping.results.clear()
        context.scene.sz_rdr_clipping.summary = ""
        _VERTICES.clear()
        _LAST.clear()
        return {"FINISHED"}


class SOLLUMZ_PT_rdr_clipping(Panel):
    bl_idname = "SOLLUMZ_PT_rdr_clipping"
    bl_label = "RDR2 Clipping Finder"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_options = {"DEFAULT_CLOSED"}
    bl_parent_id = "SOLLUMZ_PT_rdr_fork"
    bl_order = 4

    def draw_header(self, context):
        self.layout.label(text="", icon="MOD_PHYSICS")

    def draw(self, context):
        layout = self.layout
        settings = context.scene.sz_rdr_clipping
        col = layout.column(align=True)
        col.label(text="Click one item: it is checked")
        col.label(text="against everything else shown.")
        layout.prop(settings, "depth")
        row = layout.row()
        row.prop(settings, "animation")
        sub = row.row()
        sub.enabled = settings.animation
        sub.prop(settings, "step", text="Step")
        layout.prop(settings, "hair")
        row = layout.row()
        row.scale_y = 1.2
        row.operator(SOLLUMZ_OT_rdr_find_clipping.bl_idname, icon="VIEWZOOM")
        if not settings.summary:
            return
        layout.label(text=settings.summary, icon="ERROR" if any(r.count for r in settings.results) else "CHECKMARK",
                     translate=False)

        from . import rdr_clipping_fix

        groups = _LAST.get("groups", {})
        mine = _LAST.get("label", "")
        short = short_names([mine, *groups])
        for item in settings.results:
            box = layout.box()
            upper, lower = (mine, item.name) if item.on_top else (item.name, mine)
            row = box.row()
            pair = f"{short.get(lower, lower)} through {short.get(upper, upper)}"
            if item.count:
                row.label(text=f"{pair}: {item.count}", icon="MESH_DATA", translate=False)
                row.operator(SOLLUMZ_OT_rdr_clipping_select.bl_idname, text="",
                             icon="RESTRICT_SELECT_OFF").name = item.name
            else:
                row.label(text=f"{pair}: none", icon="CHECKMARK", translate=False)
            row.operator(SOLLUMZ_OT_rdr_clipping_swap.bl_idname, text="",
                         icon="ARROW_LEFTRIGHT").name = item.name
            row = box.row(align=True)
            for move, label, out in (("CHOSEN", mine, item.on_top), ("OTHER", item.name, not item.on_top)):
                op = row.operator(SOLLUMZ_OT_rdr_fix_clipping.bl_idname,
                                  text=f"{'Lift' if out else 'Tuck'} {short.get(label, label)} {'Out' if out else 'In'}",
                                  icon="TRIA_UP" if out else "TRIA_DOWN", translate=False)
                op.name, op.move = item.name, move

        done = rdr_clipping_fix.moved_items()
        if "chosen" in _LAST and (settings.results or done):
            if len(settings.results) > 1:
                row = layout.row()
                row.scale_y = 1.3
                op = row.operator(SOLLUMZ_OT_rdr_fix_clipping.bl_idname,
                                  text=f"Fix All by Moving {short.get(mine, mine)}", icon="CHECKMARK", translate=False)
                op.name, op.move = "", "CHOSEN"
            row = layout.row(align=True)
            row.prop(settings, "gap")
            row.prop(settings, "falloff")
            if done:
                for name in sorted(done):
                    obj = bpy.data.objects.get(name)
                    if obj is not None:
                        layout.operator(SOLLUMZ_OT_rdr_put_back.bl_idname, text=f"Put {_label(obj)} Back",
                                        icon="LOOP_BACK", translate=False).name = name
                layout.label(text="Changed Gap or Smooth? Press again.")
        layout.operator(SOLLUMZ_OT_rdr_clipping_clear.bl_idname, icon="X")


def register():
    bpy.types.Scene.sz_rdr_clipping = PointerProperty(type=RDRClippingSettings)


def unregister():
    del bpy.types.Scene.sz_rdr_clipping

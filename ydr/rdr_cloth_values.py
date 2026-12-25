"""The parts of a cloth simulation that cannot be read off a mesh: the values of each point
(pin radius, weight, inflation) and the collision capsules the cloth bumps into.

Point values are float attributes of the simulation mesh, taken from the item's .yld and
written back on export:

    pin radius   BridgeSimGfx/Unknown20 (first set)  how far a point may stray from its bone
    weight       BridgeSimGfx/Unknown60              where GTA V keeps the mass per vertex;
                                                     game items hold 0, 0.5 or 1 here
    inflation    BridgeSimGfx/UnknownA0 (both)

Capsules become wire objects that follow their bone. A capsule runs along its own Y axis:
two spheres, radius A at -Y and radius B at +Y, their centres `length` apart. The item's
Bounds/BoneIds are rewritten only if something about them was changed.
"""

import copy
import math
import xml.etree.ElementTree as ET
from typing import Optional

import bmesh
import bpy
import numpy as np
from bpy.props import BoolProperty, EnumProperty, FloatProperty, IntProperty, PointerProperty, StringProperty
from bpy.types import Operator, PropertyGroup
from mathutils import Matrix, Vector

from .. import logger
from . import rdr_cloth_sim_build as build
from .rdr_cloth_binding import find_cloth_sim_for_drawable

LOADED = "sz_rdr_capsules_loaded"      # on the simulation mesh

# key: (mesh attribute, element of BridgeSimGfx, label)
VALUES = {
    "pin_radius": ("sz_pin_radius", "Unknown20", "Pin Radius"),
    "weight": ("sz_cloth_weight", "Unknown60", "Weight (Mass)"),
    "inflation": ("sz_inflation", "UnknownA0", "Inflation"),
}


# ---- point values --------------------------------------------------------------------------

def _yld_values(ctrl: ET.Element, tag: str, count: int) -> Optional[np.ndarray]:
    """The first value of every point of the yld's simulation."""
    bsg = ctrl.find("BridgeSimGfx")
    el = bsg.find(tag) if bsg is not None else None
    values = build._floats(el)
    if not count or not values or len(values) % count:
        return None
    return np.array(values[:count])


def ensure_point_values(sim_obj) -> bool:
    """Give the simulation mesh the attributes, from its .yld. False if that cannot be read."""
    mesh = sim_obj.data
    missing = {key: spec for key, spec in VALUES.items() if spec[0] not in mesh.attributes}
    if not missing:
        return True
    ctrl = build.template_controller(sim_obj)
    if ctrl is None:
        return False
    old = build.OldSim(ctrl)
    editing = sim_obj.mode == "EDIT"
    bm = bmesh.from_edit_mesh(mesh) if editing else None
    positions = (np.array([v.co for v in bm.verts]) if editing else np.array([v.co for v in mesh.vertices]))
    if not old.n or not len(positions):
        return False
    nearest = np.arange(old.n) if len(positions) == old.n else build._nearest(positions, old.positions)
    for spec in missing.values():
        values = _yld_values(ctrl, spec[1], old.n)
        if values is None:
            continue
        values = values[nearest].astype(np.float32)
        if editing:
            layer = bm.verts.layers.float.new(spec[0])
            for v in bm.verts:
                v[layer] = float(values[v.index])
        else:
            mesh.attributes.new(spec[0], "FLOAT", "POINT").data.foreach_set("value", values)
    if editing:
        bmesh.update_edit_mesh(mesh)
    return True


def write_point_values(ctrl: ET.Element, sim_obj):
    """Export: the mesh's values into the controller, whose points are the mesh's vertices."""
    mesh = sim_obj.data
    bsg = ctrl.find("BridgeSimGfx")
    count = len(mesh.vertices)
    if bsg is None or not count:
        return
    for key, (name, tag, _) in VALUES.items():
        attribute = mesh.attributes.get(name)
        if attribute is None or len(attribute.data) != count:
            continue
        values = np.empty(count, dtype=np.float32)
        attribute.data.foreach_get("value", values)
        for el in bsg.findall(tag):
            old = np.array(build._floats(el))
            if not len(old) or len(old) % count:
                continue
            new = old.copy()
            new[:count] = values
            if key == "inflation":          # a new point without a value keeps the nearest one's
                new[:count] = np.where(values > 0, values, old[:count])
            if not np.allclose(new, old, atol=1e-6):
                build._set_text(el, np.round(new, 6))


def selected_values(sim_obj, key: str) -> Optional[np.ndarray]:
    """The values of the points selected in edit mode."""
    bm = bmesh.from_edit_mesh(sim_obj.data)
    layer = bm.verts.layers.float.get(VALUES[key][0])
    if layer is None:
        return None
    return np.array([v[layer] for v in bm.verts if v.select])


class RDRClothValueSettings(PropertyGroup):
    pin_radius: FloatProperty(name="Pin Radius", default=0.3, min=0.0, soft_max=1.0, max=10.0, precision=3,
                              description="How far a point may stray from where its bone holds it, in metres. "
                                          "0 sticks to the bone")
    weight: FloatProperty(name="Weight (Mass)", default=1.0, min=0.0, soft_max=1.0, max=100.0, precision=4,
                          description="The value GTA V calls mass per vertex. Game items use 0, 0.5 or 1; what "
                                      "it does in RDR2 is not tested")
    inflation: FloatProperty(name="Inflation", default=1.5, min=0.0, soft_max=2.5, max=10.0, precision=3,
                             description="Inflation scale of the point. Game items use 1 to 2.5 mostly")


class SOLLUMZ_OT_rdr_cloth_value(Operator):
    bl_idname = "sollumz.rdr_cloth_value"
    bl_label = "Set on Selected Points"
    bl_options = {"REGISTER", "UNDO"}

    key: EnumProperty(name="Value", items=[(k, spec[2], "") for k, spec in VALUES.items()])
    action: EnumProperty(items=[("SET", "Set", ""), ("GET", "Get", "")], default="SET")

    @classmethod
    def description(cls, context, properties):
        label = VALUES[properties.key][2]
        return (f"Write this {label} on the selected grid points" if properties.action == "SET" else
                f"Take the {label} of the selected grid points into the field")

    @classmethod
    def poll(cls, context):
        from .rdr_cloth_tools import _grid_in_edit

        if _grid_in_edit(context) is None:
            cls.poll_message_set("Press Physics Grid first and select points")
            return False
        return True

    def execute(self, context):
        from .rdr_cloth_tools import _grid_in_edit

        sim = _grid_in_edit(context)
        if not ensure_point_values(sim):
            self.report({"ERROR"}, "The item's .yld cannot be read")
            return {"CANCELLED"}
        settings = context.scene.sz_rdr_cloth_values
        bm = bmesh.from_edit_mesh(sim.data)
        name, _, label = VALUES[self.key]
        layer = bm.verts.layers.float.get(name)
        selected = [v for v in bm.verts if v.select]
        if layer is None or not selected:
            self.report({"WARNING"}, "Select grid points first")
            return {"CANCELLED"}
        if self.action == "GET":
            setattr(settings, self.key, sum(v[layer] for v in selected) / len(selected))
            return {"FINISHED"}
        value = getattr(settings, self.key)
        for v in selected:
            v[layer] = value
        bmesh.update_edit_mesh(sim.data)
        self.report({"INFO"}, f"{label} {value:.4g} on {len(selected)} points")
        return {"FINISHED"}


# ---- capsules: the yld side ----------------------------------------------------------------

def _value(item: ET.Element, tag: str, default=0.0) -> float:
    el = item.find(tag)
    return float(el.get("value")) if el is not None else default


def _read_capsule(item: ET.Element) -> dict:
    t = [float(x) for x in item.find("Transform").text.split()]
    matrix = Matrix(((t[0], t[4], t[8], t[12]), (t[1], t[5], t[9], t[13]), (t[2], t[6], t[10], t[14]),
                     (0.0, 0.0, 0.0, 1.0)))
    margin = _value(item, "Margin")
    if item.get("type") == "TaperedCapsule":
        a, b, length = _value(item, "HalfHeight"), _value(item, "Unknown74"), _value(item, "Unknown78")
    else:
        a = b = margin
        length = max(2.0 * (_value(item, "SphereRadius") - margin), 0.0)
    return {"matrix": matrix, "a": a, "b": b, "length": length}


def _volume(a: float, b: float, length: float) -> float:
    return math.pi * length * (a * a + a * b + b * b) / 3 + 2 * math.pi * (a ** 3 + b ** 3) / 3


def _write_capsule(item: ET.Element, matrix: Matrix, a: float, b: float, length: float):
    old = _read_capsule(item)
    tapered = item.get("type") == "TaperedCapsule" or abs(a - b) > 1e-4
    length = max(length, abs(a - b) + 0.001)        # one sphere cannot swallow the other

    def put(tag, value):
        el = item.find(tag)
        if el is None:
            el = ET.SubElement(item, tag)
        el.set("value", build._fmt(value))

    transform = item.find("Transform")
    numbers = [float(x) for x in transform.text.split()]
    for column in range(4):
        for row in range(3):
            numbers[column * 4 + row] = matrix[row][column]     # the fourth of each line stays
    transform.text = "\n" + "\n".join(" ".join(build._fmt(v) for v in numbers[i:i + 4]) for i in range(0, 16, 4)) + "\n"

    big = max(a, b)
    half = length / 2 + big
    put("SphereRadius", half)
    put("Margin", min(a, b))
    for tag, sign in (("BoxMin", -1), ("BoxMax", 1)):
        el = item.find(tag)
        if el is None:
            el = ET.SubElement(item, tag)
        el.attrib.update(x=build._fmt(sign * big), y=build._fmt(sign * half), z=build._fmt(sign * big))
    if tapered:
        item.set("type", "TaperedCapsule")
        sine = (a - b) / length
        put("HalfHeight", a)
        put("Unknown74", b)
        put("Unknown78", length)
        put("Unknown80", math.sqrt(max(1.0 - sine * sine, 0.0)))
        if abs(sine) > 1e-6:
            put("Unknown7C", sine)
        elif (el := item.find("Unknown7C")) is not None:
            item.remove(el)
    # mass and inertia of a solid of this size, from what the capsule had
    ratio = _volume(a, b, length) / max(_volume(old["a"], old["b"], old["length"]), 1e-9)
    size = half / max(old["length"] / 2 + max(old["a"], old["b"]), 1e-9)
    if item.find("Mass") is not None:
        put("Mass", _value(item, "Mass") * ratio)
    inertia = item.find("Inertia")
    if inertia is not None:
        for axis in "xyz":
            inertia.set(axis, build._fmt(float(inertia.get(axis)) * ratio * size * size))


def capsule_objects(sim_obj) -> list:
    found = [o for o in bpy.data.objects
             if o.sz_rdr_capsule.is_capsule and o.sz_rdr_capsule.sim == sim_obj and o.users_scene]
    return sorted(found, key=lambda o: (o.sz_rdr_capsule.source_index < 0, o.sz_rdr_capsule.source_index, o.name))


def _shape_of(obj) -> tuple[Matrix, float, float, float]:
    """(place on the bone, radius A, radius B, length) with the object's scale counted in."""
    location, rotation, scale = obj.matrix_basis.decompose()
    around = math.sqrt(abs(scale.x * scale.z))
    data = obj.sz_rdr_capsule
    matrix = Matrix.Translation(location) @ rotation.to_matrix().to_4x4()
    return matrix, data.radius_a * around, data.radius_b * around, data.length * abs(scale.y)


def write_capsules(item: ET.Element, sim_obj):
    """Export: the capsule objects into the yld item, if anything about them was changed."""
    if not sim_obj.get(LOADED):
        return
    bounds = item.find("Bounds")
    holder = bounds.find("Bounds") if bounds is not None else None
    if holder is None:
        return
    originals = list(holder)
    ids = build._ints(item.find("BoneIds"))
    objects = capsule_objects(sim_obj)
    if not objects:
        logger.warning(f"Cloth '{sim_obj.get('sz_rdr_cloth_name')}': every collision capsule was removed; the "
                       f"ones from its .yld are kept, as the game expects some")
        return

    def unchanged(index, obj) -> bool:
        data = obj.sz_rdr_capsule
        if data.source_index != index or data.tag != (ids[index] if index < len(ids) else 0):
            return False
        was = _read_capsule(originals[index])
        matrix, a, b, length = _shape_of(obj)
        same = all(abs(x - y) < 2e-5 for x, y in ((a, was["a"]), (b, was["b"]), (length, was["length"])))
        return same and all(abs(matrix[r][c] - was["matrix"][r][c]) < 2e-4 for r in range(3) for c in range(4))

    if len(objects) == len(originals) and all(unchanged(i, o) for i, o in enumerate(objects)):
        return
    items = []
    for obj in objects:
        index = obj.sz_rdr_capsule.source_index
        new = copy.deepcopy(originals[index if 0 <= index < len(originals) else 0])
        _write_capsule(new, *_shape_of(obj))
        items.append(new)
    for child in originals:
        holder.remove(child)
    holder.extend(items)
    bone_ids = item.find("BoneIds")
    if bone_ids is None:
        bone_ids = ET.SubElement(item, "BoneIds")
    bone_ids.text = " ".join(str(o.sz_rdr_capsule.tag) for o in objects)
    logger.info(f"Cloth '{sim_obj.get('sz_rdr_cloth_name')}': wrote {len(items)} collision capsules")


# ---- capsules: the Blender side ------------------------------------------------------------

def _capsule_mesh(mesh, a: float, b: float, length: float, segments: int = 16):
    """Two spheres along Y and the cone that touches both."""
    a, b, length = max(a, 1e-4), max(b, 1e-4), max(length, 1e-4)
    touch = math.asin(max(min((a - b) / max(length, abs(a - b) + 1e-6), 1.0), -1.0))
    profile = []
    for radius, centre, start, end in ((a, -length / 2, -math.pi / 2, touch), (b, length / 2, touch, math.pi / 2)):
        for i in range(5):
            angle = start + (end - start) * i / 4
            profile.append((radius * math.cos(angle), centre + radius * math.sin(angle)))
    rings = profile[1:-1]
    verts = [(0.0, profile[0][1], 0.0)]
    for radius, y in rings:
        verts.extend((radius * math.cos(2 * math.pi * s / segments), y, radius * math.sin(2 * math.pi * s / segments))
                     for s in range(segments))
    verts.append((0.0, profile[-1][1], 0.0))
    ring = lambda r, s: 1 + r * segments + s % segments
    faces = [(0, ring(0, s), ring(0, s + 1)) for s in range(segments)]
    faces += [(ring(r, s), ring(r + 1, s), ring(r + 1, s + 1), ring(r, s + 1))
              for r in range(len(rings) - 1) for s in range(segments)]
    faces += [(len(verts) - 1, ring(len(rings) - 1, s + 1), ring(len(rings) - 1, s)) for s in range(segments)]
    mesh.clear_geometry()
    mesh.from_pydata(verts, [], faces)
    mesh.update()


def _reshape(data, context):
    obj = data.id_data
    if data.is_capsule and obj.type == "MESH":
        _capsule_mesh(obj.data, data.radius_a, data.radius_b, data.length)


def _bone_tags(armature) -> dict:
    return {int(b.bone_properties.tag): b.name for b in armature.data.bones}


def _rebind(data, context):
    """Another bone was picked."""
    obj = data.id_data
    constraint = next((c for c in obj.constraints if c.type == "CHILD_OF"), None)
    if not data.is_capsule or constraint is None or constraint.target is None:
        return
    bone = constraint.target.data.bones.get(data.bone)
    if bone is not None:
        constraint.subtarget = bone.name
        data.tag = int(bone.bone_properties.tag)


class RDRCapsule(PropertyGroup):
    is_capsule: BoolProperty()
    sim: PointerProperty(type=bpy.types.Object)
    source_index: IntProperty(default=-1)
    tag: IntProperty()
    bone: StringProperty(name="Bone", description="The bone the capsule follows", update=_rebind)
    radius_a: FloatProperty(name="Radius A", subtype="DISTANCE", min=0.005, soft_max=0.5, update=_reshape,
                            description="Thickness of one end")
    radius_b: FloatProperty(name="Radius B", subtype="DISTANCE", min=0.005, soft_max=0.5, update=_reshape,
                            description="Thickness of the other end")
    length: FloatProperty(name="Length", subtype="DISTANCE", min=0.001, soft_max=1.0, update=_reshape,
                          description="Distance between the two round ends' centres")


def _item_of(sim_obj) -> Optional[ET.Element]:
    item = build.template_item(sim_obj)
    if item is None or item.find("Bounds") is None or item.find("Bounds").find("Bounds") is None:
        return None
    return item


def remove_capsules(sim_obj):
    for obj in capsule_objects(sim_obj):
        mesh = obj.data
        bpy.data.objects.remove(obj)
        if mesh.users == 0:
            bpy.data.meshes.remove(mesh)


def load_capsules(context, sim_obj) -> list:
    """A wire object for every capsule of the item, on its bone. Raises ValueError."""
    item = _item_of(sim_obj)
    if item is None:
        raise ValueError("The item's .yld has no collision capsules")
    armature = build.item_armature(sim_obj)
    if armature is None:
        raise ValueError("The item's skeleton is not in the scene")
    remove_capsules(sim_obj)
    names = _bone_tags(armature)
    ids = build._ints(item.find("BoneIds"))
    collection = sim_obj.users_collection[0] if sim_obj.users_collection else context.scene.collection
    out = []
    for index, child in enumerate(item.find("Bounds").find("Bounds")):
        shape = _read_capsule(child)
        tag = ids[index] if index < len(ids) else 0
        bone = names.get(tag, "")
        name = f"capsule {bone or tag}"
        mesh = bpy.data.meshes.new(name)
        obj = bpy.data.objects.new(name, mesh)
        collection.objects.link(obj)
        obj.display_type = "WIRE"
        obj.show_in_front = True
        obj.hide_render = True
        obj.color = (0.1, 0.9, 0.3, 1.0)
        data = obj.sz_rdr_capsule
        data.sim, data.source_index, data.tag, data.bone = sim_obj, index, tag, bone
        data.radius_a, data.radius_b, data.length = shape["a"], shape["b"], shape["length"]
        data.is_capsule = True
        _capsule_mesh(mesh, shape["a"], shape["b"], shape["length"])
        constraint = obj.constraints.new("CHILD_OF")      # its own transform is then the place on the bone
        constraint.target, constraint.subtarget = armature, bone
        constraint.inverse_matrix = Matrix.Identity(4)
        obj.matrix_basis = shape["matrix"]
        out.append(obj)
    sim_obj[LOADED] = True
    return out


def _sim_of(context):
    """The simulation the active object belongs to."""
    from .rdr_cloth_tools import drawable_of

    obj = context.active_object
    if obj is None:
        return None
    if obj.sz_rdr_capsule.is_capsule:
        return obj.sz_rdr_capsule.sim
    if obj.get("sz_rdr_cloth_sim"):
        return obj
    drawable = drawable_of(obj)
    return find_cloth_sim_for_drawable(drawable) if drawable is not None else None


class SOLLUMZ_OT_rdr_capsules(Operator):
    bl_idname = "sollumz.rdr_capsules"
    bl_label = "Collision Capsules"
    bl_options = {"REGISTER", "UNDO"}

    action: EnumProperty(items=[
        ("SHOW", "Edit", "Show the capsules the cloth bumps into, to move, turn and resize them"),
        ("HIDE", "Hide", "Hide the capsules"),
        ("ADD", "Add", "Add a copy of the selected capsule"),
        ("REMOVE", "Remove", "Remove the selected capsule"),
        ("RESET", "Reset", "Put the capsules back as the .yld has them")])

    @classmethod
    def description(cls, context, properties):
        return cls.bl_rna.properties["action"].enum_items[properties.action].description

    @classmethod
    def poll(cls, context):
        return _sim_of(context) is not None

    def execute(self, context):
        sim = _sim_of(context)
        active = context.active_object
        if active is not None and active.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")
        is_capsule = active is not None and active.sz_rdr_capsule.is_capsule
        if self.action in ("ADD", "REMOVE") and not is_capsule:
            self.report({"WARNING"}, "Select a capsule first")
            return {"CANCELLED"}
        if self.action == "HIDE":
            for obj in capsule_objects(sim):
                obj.hide_set(True)
            return {"FINISHED"}
        if self.action == "REMOVE":
            mesh = active.data
            bpy.data.objects.remove(active)
            if mesh.users == 0:
                bpy.data.meshes.remove(mesh)
            rest = capsule_objects(sim)
            if rest:
                context.view_layer.objects.active = rest[0]
                rest[0].select_set(True)
            return {"FINISHED"}
        if self.action == "ADD":
            new = active.copy()
            new.data = active.data.copy()
            new.sz_rdr_capsule.source_index = -1
            active.users_collection[0].objects.link(new)
            new.location.z += 0.05
            chosen = [new]
        else:
            try:
                existing = capsule_objects(sim)
                chosen = (load_capsules(context, sim) if self.action == "RESET" or not sim.get(LOADED)
                          or not existing else existing)
            except ValueError as e:
                self.report({"ERROR"}, str(e))
                return {"CANCELLED"}
        for obj in context.view_layer.objects:
            obj.select_set(False)
        for obj in chosen:
            obj.hide_set(False)
            obj.select_set(True)
        context.view_layer.objects.active = chosen[0]
        return {"FINISHED"}


# ---- panel -----------------------------------------------------------------------------------

def draw(layout, context, sim):
    """The part of the RDR2 Cloth panel for one simulation."""
    from .rdr_cloth_tools import _grid_in_edit

    editing = _grid_in_edit(context) == sim
    settings = context.scene.sz_rdr_cloth_values
    box = layout.box()
    box.label(text="Point values (select grid points):")
    for key, (_, _, label) in VALUES.items():
        row = box.row(align=True)
        row.prop(settings, key)
        op = row.operator(SOLLUMZ_OT_rdr_cloth_value.bl_idname, text="", icon="EYEDROPPER")
        op.key, op.action = key, "GET"
        op = row.operator(SOLLUMZ_OT_rdr_cloth_value.bl_idname, text="Set")
        op.key, op.action = key, "SET"
        if editing:
            values = selected_values(sim, key)
            if values is not None and len(values):
                low, high = float(values.min()), float(values.max())
                text = f"{low:.4g}" if high - low < 1e-6 else f"{low:.4g} to {high:.4g}"
                box.label(text=f"    selected now: {text}", translate=False)

    box = layout.box()
    box.label(text="Collision capsules (cloth bumps into):")
    loaded = sim.get(LOADED) and capsule_objects(sim)
    if not loaded:
        box.operator(SOLLUMZ_OT_rdr_capsules.bl_idname, text="Edit Capsules", icon="MESH_CAPSULE").action = "SHOW"
        return
    row = box.row(align=True)
    for action, text in (("SHOW", "Show"), ("HIDE", "Hide"), ("RESET", "Reset")):
        row.operator(SOLLUMZ_OT_rdr_capsules.bl_idname, text=text).action = action
    obj = context.active_object
    if obj is None or not obj.sz_rdr_capsule.is_capsule:
        box.label(text="Click a capsule to change it")
        return
    data = obj.sz_rdr_capsule
    col = box.column(align=True)
    for name in ("radius_a", "radius_b", "length"):
        col.prop(data, name)
    constraint = next((c for c in obj.constraints if c.type == "CHILD_OF"), None)
    if constraint is not None and constraint.target is not None:
        box.prop_search(data, "bone", constraint.target.data, "bones")
    box.label(text="Move with G, turn with R")
    row = box.row(align=True)
    row.operator(SOLLUMZ_OT_rdr_capsules.bl_idname, text="Add Copy", icon="ADD").action = "ADD"
    row.operator(SOLLUMZ_OT_rdr_capsules.bl_idname, text="Remove", icon="REMOVE").action = "REMOVE"


def register():
    bpy.types.Object.sz_rdr_capsule = PointerProperty(type=RDRCapsule)
    bpy.types.Scene.sz_rdr_cloth_values = PointerProperty(type=RDRClothValueSettings)


def unregister():
    del bpy.types.Scene.sz_rdr_cloth_values
    del bpy.types.Object.sz_rdr_capsule

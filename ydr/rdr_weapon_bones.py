"""Show Weapon Placements: draw a weapon on each RDR2 weapon/attachment bone of an armature.

The game puts a weapon's model origin (its grip) on these bones: revolvers on PH_L_Hip/PH_R_Hip
(holsters) and PH_L_Hand/PH_R_Hand (in hand), the long arm on PH_Rifle (across the back), the bow
on PH_Bow, knives on PH_Belt_Melee, PH_R_MPKnife, PH_R_Boot and PH_Belt_Thrower, the lantern on
PH_Lantern and the satchel on PH_Satchel.

Imported bones carry the game's own transforms, so a shape modelled in a weapon's model space
(barrel along +X, top along +Z, origin at the grip; knives: blade along +Z) and drawn in the
bone's space at its real size sits where the game draws the weapon. The shapes are simple
outlines of the game's weapons (cattleman revolver, carbine repeater, knife), sized from them.

Display only: the shapes are bone custom shapes, which are not exported, and the shape meshes
are kept out of every collection. Clicking again removes them.
"""

import math

import bpy
from bpy.types import Operator

from .. import logger

SHAPE_PREFIX = "SZ Weapon Shape "
MARK_PROP = "sz_weapon_shape"

# bone -> (shape, bone color)
WEAPON_BONES = {
    "PH_L_Hip": ("Revolver", "THEME01"),
    "PH_R_Hip": ("Revolver", "THEME01"),
    "PH_L_Hand": ("Revolver", "THEME01"),
    "PH_R_Hand": ("Revolver", "THEME01"),
    "PH_Rifle": ("Long Arm", "THEME03"),
    "PH_Bow": ("Bow", "THEME03"),
    "PH_Belt_Melee": ("Knife", "THEME09"),
    "PH_R_MPKnife": ("Knife", "THEME09"),
    "PH_R_Boot": ("Knife", "THEME09"),
    "PH_Belt_Thrower": ("Knife", "THEME09"),
    "PH_Lantern": ("Lantern", "THEME04"),
    "PH_Satchel": ("Satchel", "THEME04"),
}


# ----------------------------------------------------------------------------- shape building

class _Mesh:
    def __init__(self):
        self.verts: list[tuple] = []
        self.faces: list[tuple] = []

    def prism(self, outline, y0, y1):
        """A side outline in the XZ plane, extruded across Y from y0 to y1."""
        base = len(self.verts)
        n = len(outline)
        self.verts += [(x, y0, z) for x, z in outline] + [(x, y1, z) for x, z in outline]
        self.faces.append(tuple(base + i for i in reversed(range(n))))
        self.faces.append(tuple(base + n + i for i in range(n)))
        for i in range(n):
            j = (i + 1) % n
            self.faces.append((base + i, base + j, base + n + j, base + n + i))

    def box(self, x0, x1, y0, y1, z0, z1):
        self.prism([(x0, z0), (x1, z0), (x1, z1), (x0, z1)], y0, y1)

    def tube(self, axis, start, end, center, radius, sides=8):
        """A cylinder along axis 'X' or 'Z' from start to end; center = the other two coordinates."""
        base = len(self.verts)
        for t in (start, end):
            for k in range(sides):
                a = 2 * math.pi * k / sides
                u, v = center[0] + radius * math.cos(a), center[1] + radius * math.sin(a)
                self.verts.append((t, u, v) if axis == "X" else (u, v, t))
        self.faces.append(tuple(base + k for k in reversed(range(sides))))
        self.faces.append(tuple(base + sides + k for k in range(sides)))
        for k in range(sides):
            j = (k + 1) % sides
            self.faces.append((base + k, base + j, base + sides + j, base + sides + k))


def _revolver():
    m = _Mesh()
    m.prism([(-0.035, 0.025), (0.005, 0.0), (-0.105, -0.072), (-0.150, -0.058)], -0.014, 0.014)  # grip
    m.box(-0.035, 0.065, -0.017, 0.017, -0.005, 0.068)                                           # frame
    m.tube("X", -0.005, 0.050, (0.0, 0.040), 0.021)                                              # cylinder
    m.tube("X", 0.050, 0.200, (0.0, 0.058), 0.008)                                               # barrel
    m.prism([(-0.005, 0.0), (0.020, 0.0), (0.010, -0.025)], -0.004, 0.004)                       # trigger guard
    return m


def _long_arm():
    m = _Mesh()
    m.prism([(-0.31, -0.083), (-0.30, 0.040), (-0.07, 0.050), (-0.05, 0.000), (-0.17, -0.035)], -0.020, 0.020)  # stock
    m.box(-0.06, 0.16, -0.018, 0.018, -0.005, 0.090)                                             # receiver
    m.box(0.16, 0.42, -0.015, 0.015, 0.035, 0.065)                                               # forend
    m.tube("X", 0.16, 0.56, (0.0, 0.078), 0.009)                                                 # barrel
    m.tube("X", 0.16, 0.50, (0.0, 0.050), 0.007)                                                 # magazine tube
    return m


def _knife():
    m = _Mesh()
    m.box(-0.016, 0.016, -0.012, 0.012, -0.070, 0.030)                                           # handle
    m.box(-0.030, 0.030, -0.012, 0.012, 0.030, 0.042)                                            # guard
    m.prism([(-0.004, 0.042), (0.022, 0.042), (0.020, 0.200), (-0.002, 0.268), (-0.010, 0.220)], -0.003, 0.003)  # blade
    return m


def _bow():
    # limbs along Z (about 1.1 m tip to tip), bending towards +X; the string runs straight
    m = _Mesh()
    arc = [(0.13 * math.cos(a) - 0.05, 0.55 * math.sin(a)) for a in
           [math.radians(d) for d in range(-80, 81, 10)]]
    outline = [(x, z) for x, z in arc] + [(x - 0.02, z) for x, z in reversed(arc)]
    m.prism(outline, -0.008, 0.008)                                                              # limbs
    m.box(arc[0][0] - 0.003, arc[0][0] + 0.003, -0.002, 0.002, arc[0][1], arc[-1][1])              # string
    return m


def _lantern():
    m = _Mesh()
    m.box(-0.055, 0.055, -0.055, 0.055, -0.24, -0.04)                                            # body
    m.tube("Z", -0.04, 0.0, (0.0, 0.0), 0.012)                                                   # handle
    return m


def _satchel():
    m = _Mesh()
    m.box(-0.13, 0.13, -0.10, 0.0, -0.18, 0.04)
    return m


SHAPES = {
    "Revolver": _revolver,
    "Long Arm": _long_arm,
    "Knife": _knife,
    "Bow": _bow,
    "Lantern": _lantern,
    "Satchel": _satchel,
}


def shape_object(kind: str) -> bpy.types.Object:
    """The (shared) shape object for a weapon kind; created on first use, linked to no collection."""
    name = SHAPE_PREFIX + kind
    obj = bpy.data.objects.get(name)
    if obj is not None and obj.type == "MESH":
        return obj
    built = SHAPES[kind]()
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(built.verts, [], built.faces)
    mesh.validate()
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    return obj


# ----------------------------------------------------------------------------- applying

def target_armature(context):
    obj = context.active_object
    if obj is None:
        return None
    if obj.type == "ARMATURE":
        return obj
    if obj.type == "MESH":
        return obj.find_armature()
    return None


def weapon_bones(armature) -> list:
    return [pb for pb in armature.pose.bones if pb.name in WEAPON_BONES]


def shown(armature) -> bool:
    return any(pb.get(MARK_PROP) for pb in armature.pose.bones)


def show(armature) -> list[str]:
    done = []
    for pb in weapon_bones(armature):
        kind, color = WEAPON_BONES[pb.name]
        pb[MARK_PROP] = kind
        pb.custom_shape = shape_object(kind)
        pb.use_custom_shape_bone_size = False   # the shape at its real size in the bone's space
        pb.custom_shape_scale_xyz = (1.0, 1.0, 1.0)
        pb.custom_shape_translation = (0.0, 0.0, 0.0)
        pb.custom_shape_rotation_euler = (0.0, 0.0, 0.0)
        if hasattr(pb, "color"):
            pb.color.palette = color
        pb.bone.hide = False
        done.append(pb.name)
    return done


def hide(armature) -> int:
    n = 0
    for pb in armature.pose.bones:
        if not pb.get(MARK_PROP):
            continue
        if pb.custom_shape is not None and pb.custom_shape.name.startswith(SHAPE_PREFIX):
            pb.custom_shape = None
        if hasattr(pb, "color"):
            pb.color.palette = "DEFAULT"
        del pb[MARK_PROP]
        n += 1
    # shape objects nothing uses any more
    for obj in [o for o in bpy.data.objects if o.name.startswith(SHAPE_PREFIX) and o.users == 0]:
        mesh = obj.data
        bpy.data.objects.remove(obj)
        if mesh is not None and mesh.users == 0:
            bpy.data.meshes.remove(mesh)
    return n


def show_on_new_armatures(names_before) -> None:
    """After an import with the 'Show Weapon Placements' setting on: show them on the new skeletons."""
    for obj in bpy.data.objects:
        if obj.type == "ARMATURE" and obj.name not in names_before and not shown(obj):
            done = show(obj)
            if done:
                logger.info(f"Showing weapon placements on {len(done)} bones of '{obj.name}'")


def apply_to_all(on: bool) -> None:
    """The setting was turned on or off: add or remove the shapes on every skeleton in the file."""
    for obj in bpy.data.objects:
        if obj.type != "ARMATURE":
            continue
        if on and not shown(obj):
            show(obj)
        elif not on and shown(obj):
            hide(obj)


class SOLLUMZ_OT_rdr_weapon_placements(Operator):
    bl_idname = "sollumz.rdr_weapon_placements"
    bl_label = "Show Weapon Placements"
    bl_description = ("Draw a revolver, long arm, bow, knife, lantern or satchel on the RDR2 bones the game puts "
                      "them on (holsters, hands, back, belt, boot), at their real size and angle. Display only: "
                      "nothing is exported. Click again to remove them")
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return target_armature(context) is not None

    def execute(self, context):
        armature = target_armature(context)
        if shown(armature):
            n = hide(armature)
            self.report({"INFO"}, f"Removed the weapon placements from {n} bones of '{armature.name}'")
            return {"FINISHED"}
        done = show(armature)
        if not done:
            self.report({"WARNING"}, f"'{armature.name}' has none of the RDR2 weapon bones "
                                     f"({', '.join(list(WEAPON_BONES)[:4])}...). Import the ped's skeleton "
                                     f"(meta_base .yft) or a ped with it")
            return {"CANCELLED"}
        msg = f"Showing weapon placements on {len(done)} bones of '{armature.name}': {', '.join(done)}"
        logger.info(msg)
        self.report({"INFO"}, msg)
        return {"FINISHED"}

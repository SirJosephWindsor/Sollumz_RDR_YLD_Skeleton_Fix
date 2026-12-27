"""Pure-XML helpers for the RDR2 fragment exporter.

The RDR2 fragment exporter works by *patching* the fragment XML that was originally imported: everything Sollumz can
not (yet) rebuild from Blender data (skeleton, joints, physics, collision bounds, bone transforms, glass...) is kept
exactly as it was in the source file, and only the parts that are edited in Blender (shader group, drawable models,
extents, physics group values, bone positions and rotations) are replaced.

This module intentionally has no ``bpy``/``mathutils`` dependency so it can be unit tested outside Blender.
"""
import base64
import zlib
from typing import Iterable, Optional
from xml.etree import ElementTree as ET

# Source files bigger than this are not embedded in the .blend, the exporter falls back to the source file path.
MAX_EMBED_BYTES = 16 * 1024 * 1024

ROOT_TAG = "RDR2Fragment"

LOD_TAGS = ("LodHigh", "LodMed", "LodLow", "LodVeryLow")
EXTENT_TAGS = ("BoundingSphereCenter", "BoundingSphereRadius", "BoundingBoxMin", "BoundingBoxMax")
# The render buckets each LOD draws in (1 opaque, 2 alpha, 4 decal, 8 cutout), worked out by the drawable
# exporter from the shaders the LOD uses. Replaced like the extents: only where the source file has them.
FLAG_TAGS = ("FlagsHigh", "FlagsMed", "FlagsLow", "FlagsVlow")
MAIN_DRAWABLE_TAGS = ("ShaderGroup", *LOD_TAGS, *EXTENT_TAGS, *FLAG_TAGS)
CHILD_DRAWABLE_TAGS = (*LOD_TAGS, *EXTENT_TAGS, *FLAG_TAGS)

# (xml tag, GroupProperties attribute)
GROUP_VALUE_MAP = (
    ("Strength", "strength"),
    ("ForceTransmissionScaleUp", "force_transmission_scale_up"),
    ("ForceTransmissionScaleDown", "force_transmission_scale_down"),
    ("JointStiffness", "joint_stiffness"),
    ("MinSoftAngle1", "min_soft_angle_1"),
    ("MaxSoftAngle1", "max_soft_angle_1"),
    ("MaxSoftAngle2", "max_soft_angle_2"),
    ("MaxSoftAngle3", "max_soft_angle_3"),
    ("RotationSpeed", "rotation_speed"),
    ("RotationStrength", "rotation_strength"),
    ("RestoringStrength", "restoring_strength"),
    ("RestoringMaxTorque", "restoring_max_torque"),
    ("MinDamageForce", "min_damage_force"),
    ("DamageHealth", "damage_health"),
    ("WeaponHealth", "weapon_health"),
    ("WeaponScale", "weapon_scale"),
    ("VehicleScale", "vehicle_scale"),
    ("PedScale", "ped_scale"),
    ("RagdollScale", "ragdoll_scale"),
    ("ExplosionScale", "explosion_scale"),
    ("ObjectScale", "object_scale"),
    ("PedInvMassScale", "ped_inv_mass_scale"),
    ("MeleeScale", "melee_scale"),
)
GROUP_FLAGS_TAG = "Unknown00"  # RDRPhysicsGroup.flags


# --------------------------------------------------------------------------------------------------------------------
# Template storage
# --------------------------------------------------------------------------------------------------------------------

def encode_template(xml_bytes: bytes) -> Optional[str]:
    """Compress and base64 encode source XML so it can be stored in a Blender custom property."""
    if len(xml_bytes) > MAX_EMBED_BYTES:
        return None
    return base64.b64encode(zlib.compress(xml_bytes, 9)).decode("ascii")


def decode_template(encoded: str) -> bytes:
    return zlib.decompress(base64.b64decode(encoded.encode("ascii")))


def parse_template(xml_bytes: bytes) -> Optional[ET.Element]:
    """Parse source XML. Returns ``None`` if it is not an RDR2 fragment."""
    try:
        root = ET.fromstring(xml_bytes)
    except ET.ParseError:
        return None
    if root.tag != ROOT_TAG:
        return None
    return root


# --------------------------------------------------------------------------------------------------------------------
# Patching
# --------------------------------------------------------------------------------------------------------------------

def replace_child(parent: ET.Element, new_child: ET.Element) -> None:
    """Replace the child of ``parent`` with the same tag as ``new_child`` (keeping its position), or append it."""
    for i, existing in enumerate(list(parent)):
        if existing.tag == new_child.tag:
            new_child.tail = existing.tail
            parent[i] = new_child
            return
    parent.append(new_child)


def patch_drawable_element(orig: ET.Element, new: ET.Element, tags: Iterable[str]) -> None:
    """Copy the ``tags`` sub-elements of the freshly exported drawable ``new`` into the original drawable ``orig``.

    - LOD elements that exist in the original but have no models in ``new`` are emptied (so a LOD removed in Blender
      is removed in the file).
    - Other elements are only replaced if they exist in ``new``. Extents are only replaced if they already existed.
    """
    for tag in tags:
        new_child = new.find(tag)
        if tag in LOD_TAGS:
            if new_child is None:
                if orig.find(tag) is not None:
                    new_child = ET.Element(tag)
                else:
                    continue
            replace_child(orig, new_child)
        elif tag in EXTENT_TAGS or tag in FLAG_TAGS:
            if new_child is not None and orig.find(tag) is not None:
                replace_child(orig, new_child)
        else:
            if new_child is not None:
                replace_child(orig, new_child)


def get_physics_lod1(root: ET.Element) -> Optional[ET.Element]:
    return root.find("PhysicsLODGroup/PhysicsLOD1")


def get_child_bone_tags(root: ET.Element) -> list[Optional[int]]:
    """Bone tag of each physics child (index = child index), ``None`` where it can not be resolved."""
    lod = get_physics_lod1(root)
    if lod is None:
        return []

    bone_ids: list[Optional[int]] = []
    for group in lod.findall("Groups/Item"):
        bone_id = group.find("BoneId")
        try:
            bone_ids.append(int(bone_id.get("value")))
        except (AttributeError, TypeError, ValueError):
            bone_ids.append(None)

    indices_el = lod.find("ChildrenGroupIndices")
    if indices_el is None or not (indices_el.text or "").strip():
        return []

    tags: list[Optional[int]] = []
    for token in indices_el.text.split():
        try:
            gi = int(float(token))
        except ValueError:
            tags.append(None)
            continue
        tags.append(bone_ids[gi] if 0 <= gi < len(bone_ids) else None)
    return tags


def get_child_drawable_elements(root: ET.Element) -> list[Optional[ET.Element]]:
    """Item elements of ``Drawables1`` (index = child index). ``None`` for null / empty entries."""
    lod = get_physics_lod1(root)
    if lod is None:
        return []
    drawables = lod.find("Drawables1")
    if drawables is None:
        return []
    out: list[Optional[ET.Element]] = []
    for item in drawables.findall("Item"):
        out.append(None if item.get("type") == "null" else item)
    return out


def child_drawable_has_models(item: Optional[ET.Element]) -> bool:
    if item is None:
        return False
    for tag in LOD_TAGS:
        lod = item.find(tag)
        if lod is not None and lod.find("Models") is not None and len(lod.find("Models")) > 0:
            return True
    return False


def _fmt(value: float) -> str:
    if float(value).is_integer():
        return str(int(value))
    return f"{value:.9g}"


def _differs(orig_text: Optional[str], new_value: float) -> bool:
    try:
        orig = float(orig_text)
    except (TypeError, ValueError):
        return True
    return abs(orig - new_value) > 1e-6 * max(1.0, abs(orig), abs(new_value))


def patch_group_item(item: ET.Element, values: dict[str, float], flags_bits: Optional[list[bool]] = None) -> int:
    """Patch a physics ``Groups/Item``. Only values that actually changed are written, so untouched groups stay
    identical to the source file. Returns the number of changed values."""
    changed = 0
    for tag, new_value in values.items():
        el = item.find(tag)
        if el is None:
            continue  # never invent elements the source file didn't have
        if _differs(el.get("value"), new_value):
            el.set("value", _fmt(new_value))
            changed += 1

    if flags_bits is not None:
        el = item.find(GROUP_FLAGS_TAG)
        if el is not None:
            try:
                orig_flags = int(float(el.get("value")))
            except (TypeError, ValueError):
                orig_flags = None
            if orig_flags is not None:
                new_flags = orig_flags
                for i, bit in enumerate(flags_bits):
                    if bit:
                        new_flags |= (1 << i)
                    else:
                        new_flags &= ~(1 << i)
                if new_flags != orig_flags:
                    el.set("value", str(new_flags))
                    changed += 1
    return changed


def skeleton_bone_items(root: ET.Element) -> list[ET.Element]:
    """The bones of the main drawable's skeleton, in file order."""
    return root.findall("Drawable/Skeleton/Bones/Item")


def is_skeleton_only(root: ET.Element) -> bool:
    """A meta_base style fragment: the skeleton is the content, the drawable a 25 m placeholder square with the
    "default" shader. All of the game's 437 meta_base files are built this way, and the square must stay as it is."""
    shaders = [s.findtext("Name") for s in root.findall("Drawable/ShaderGroup/Shaders/Item")]
    low, high = root.find("Drawable/BoundingBoxMin"), root.find("Drawable/BoundingBoxMax")
    if not shaders or any(name != "default" for name in shaders) or low is None or high is None:
        return False
    return [float(e.get(c)) for e in (low, high) for c in "xy"] == [-12.5, -12.5, 12.5, 12.5]


def bone_rest(item: ET.Element) -> tuple[int, int, tuple[float, float, float], tuple[float, float, float, float]]:
    """(tag, parent index, position xyz, rotation wxyz) of a skeleton bone."""
    pos, rot = item.find("Position"), item.find("Rotation")
    return (int(item.find("Tag").get("value")), int(item.find("ParentIndex").get("value")),
            tuple(float(pos.get(c)) for c in "xyz"), tuple(float(rot.get(c)) for c in "wxyz"))


def set_bone_rest(item: ET.Element, position: Iterable[float], rotation_wxyz: Iterable[float]) -> None:
    """Write a bone's position and rotation (relative to its parent). Everything else stays."""
    pos, rot = item.find("Position"), item.find("Rotation")
    for c, v in zip("xyz", position):
        pos.set(c, _fmt(v))
    w, x, y, z = rotation_wxyz
    for c, v in zip("xyzw", (x, y, z, w)):
        rot.set(c, _fmt(v))


def find_group_items(root: ET.Element) -> dict[str, ET.Element]:
    """Physics groups by lowercase name."""
    lod = get_physics_lod1(root)
    if lod is None:
        return {}
    out = {}
    for item in lod.findall("Groups/Item"):
        name_el = item.find("Name")
        if name_el is not None and name_el.text:
            out[name_el.text.strip().lower()] = item
    return out

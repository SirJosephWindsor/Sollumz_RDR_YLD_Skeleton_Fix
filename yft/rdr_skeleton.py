"""Editing the skeleton inside an RDR2 .yft.xml (meta_base_*), pure XML, no bpy.

What holds in every meta_base of the game, and is kept here:
- a bone's <Index> is its position; its parent comes before it
- a bone's children, and theirs, follow it directly in one block
- <NextSiblingIndex> is the next bone with the same parent (-1 for the last one)
- <LastSiblingIndex> is the first bone after that block; the root's is the bone count
- <BoneTransforms> has one (identity) matrix per bone
- a bone's <Tag> is a hash of its name (SKEL_ROOT is 0); vanilla skeletons repeat a few names

In a skeleton-only file (the meta_base ones) added and re-parented bones are filed inside their
parent's block and the bones after them move up: the game, clothing and animations find bones by
tag (SKEL_Head is number 197 in one game skeleton and 92 in another). In a fragment with real
meshes, which point at bones by number, new bones go at the end instead. Only bones at the very end
can be removed.
"""
import copy
import re
from collections import Counter
from typing import NamedTuple, Optional
from xml.etree import ElementTree as ET

from . import rdr_frag_patch as patch

IDENTITY_ROW = "1 0 0 0 0 1 0 0 0 0 1 0"
DEFAULT_FLAGS = "RotX, RotY, RotZ, TransX, TransY, TransZ, Unk2, Unk3, Unk4"
DEFAULT_TRANSFORM_UNK = (0.0, 0.0, 1.0, 0.0)
_SUFFIX = re.compile(r"\.\d{3}$")


class Bone(NamedTuple):
    index: int
    name: str
    tag: int
    parent: int
    position: tuple
    rotation: tuple         # w x y z
    flags: str
    transform_unk: tuple    # x y z w


class NewBone(NamedTuple):
    name: str
    parent: str             # name of an existing bone (as base_names gives them) or of another new one
    position: tuple
    rotation: tuple         # w x y z, both relative to the parent
    flags: str = DEFAULT_FLAGS
    transform_unk: tuple = DEFAULT_TRANSFORM_UNK
    tag: Optional[int] = None


def tag_for(name: str) -> int:
    h = 0
    for char in name.upper():
        h = (h << 4) + ord(char)
        x = h & 0xF0000000
        if x:
            h ^= x >> 24
        h &= ~x
    return h % 0xFE8F + 0x170


def strip_suffix(name: str) -> str:
    return _SUFFIX.sub("", name)


def base_names(names: list[str]) -> list[str]:
    """The names Blender gives bones created in this order (a repeated name gets .001, .002...)."""
    used, out = set(), []
    for name in names:
        candidate, n = name, 0
        while candidate in used:
            n += 1
            candidate = f"{name}.{n:03d}"
        used.add(candidate)
        out.append(candidate)
    return out


def _value(item, tag: str) -> int:
    return int(item.find(tag).get("value"))


def _set_value(item, tag: str, value: int):
    item.find(tag).set("value", str(value))


def bones(root: ET.Element) -> list[Bone]:
    out = []
    for i, item in enumerate(patch.skeleton_bone_items(root)):
        tag, parent, position, rotation = patch.bone_rest(item)
        unk = item.find("TransformUnk")
        out.append(Bone(i, item.findtext("Name") or "", tag, parent, position, rotation,
                        (item.findtext("Flags") or "").strip(),
                        tuple(float(unk.get(c)) for c in "xyzw") if unk is not None else DEFAULT_TRANSFORM_UNK))
    return out


def referenced_tags(root: ET.Element) -> set[int]:
    """Bone tags the fragment's physics and joints name."""
    out = set()
    for element in root.iter("BoneId"):
        try:
            out.add(int(element.get("value")))
        except (TypeError, ValueError):
            pass
    return out


def _append_like(parent: ET.Element, child: ET.Element):
    """Append child with the indentation its siblings have."""
    existing = list(parent)
    if existing:
        child.tail = existing[-1].tail
        existing[-1].tail = existing[-2].tail if len(existing) > 1 else parent.text
    parent.append(child)


def _remove_tail(root, count: int):
    """Drop the bones from index count on (they have no children before them)."""
    skeleton = root.find("Drawable/Skeleton/Bones")
    transforms = root.find("BoneTransforms")
    for container in (skeleton, transforms):
        if container is None:
            continue
        items = list(container)
        if len(items) <= count:
            continue
        closing = items[-1].tail
        for item in items[count:]:
            container.remove(item)
        if count:
            container[-1].tail = closing
    for item in skeleton:
        if _value(item, "NextSiblingIndex") >= count:
            _set_value(item, "NextSiblingIndex", -1)
        if _value(item, "LastSiblingIndex") > count:
            _set_value(item, "LastSiblingIndex", count)


def _relink_children(items, parent: int):
    children = [i for i, item in enumerate(items) if _value(item, "ParentIndex") == parent]
    for here, after in zip(children, children[1:] + [-1]):
        _set_value(items[here], "NextSiblingIndex", after)


def _ordered(added: list[NewBone]) -> list[NewBone]:
    """New bones depth first, so each new branch stays together and parents come first."""
    names = {b.name for b in added}
    children: dict = {}
    for bone in added:
        children.setdefault(bone.parent if bone.parent in names else None, []).append(bone)
    out, stack = [], list(reversed(children.get(None, [])))
    while stack:
        bone = stack.pop()
        out.append(bone)
        stack.extend(reversed(children.get(bone.name, [])))
    if len(out) != len(added):
        raise ValueError("The new bones are each other's parents")
    return out


def _depth_first(root: ET.Element, last: set):
    """Put every bone's children straight after it, as in the game's files, and renumber. last: items
    that go after their new siblings (re-parented ones)."""
    skeleton = root.find("Drawable/Skeleton/Bones")
    items = list(skeleton)
    parents = [_value(item, "ParentIndex") for item in items]
    children: dict = {}
    for i, parent in enumerate(parents):
        children.setdefault(parent, []).append(i)
    for kids in children.values():
        kids.sort(key=lambda i: (items[i] in last, i))
    order, stack = [], children.get(-1, [])[::-1]
    while stack:
        i = stack.pop()
        order.append(i)
        stack.extend(reversed(children.get(i, [])))
    if len(order) != len(items):
        raise ValueError("Some bones are each other's parents")

    size = [1] * len(items)
    for i in reversed(order):
        if parents[i] >= 0:
            size[parents[i]] += size[i]
    place = {old: new for new, old in enumerate(order)}
    after = {here: following for kids in children.values() for here, following in zip(kids, kids[1:])}
    for old, new in place.items():
        _set_value(items[old], "Index", new)
        _set_value(items[old], "ParentIndex", place.get(parents[old], -1))
        _set_value(items[old], "NextSiblingIndex", place.get(after.get(old), -1))
        _set_value(items[old], "LastSiblingIndex", new + size[old])

    for container in (skeleton, root.find("BoneTransforms")):
        if container is None or len(container) != len(items):
            continue
        entries, tails = list(container), [entry.tail for entry in container]
        container[:] = [entries[old] for old in order]
        for entry, tail in zip(container, tails):
            entry.tail = tail


def apply_edits(root: ET.Element, moved: dict = None, added: list = None, removed: set = None,
                reparented: dict = None) -> dict:
    """Change the skeleton of a parsed fragment in place.

    moved: {index: (position, rotation wxyz)}; reparented: {index: new parent index};
    added: [NewBone]; removed: indices to delete. Returns {"moved", "added", "reparented",
    "removed": [names], "kept": [(name, why)]}; raises ValueError when an edit cannot be made
    (the tree is then partly changed: parse the file again)."""
    moved, added, removed, reparented = moved or {}, list(added or []), set(removed or ()), reparented or {}
    skeleton = root.find("Drawable/Skeleton/Bones")
    if skeleton is None or not len(skeleton):
        raise ValueError("This file has no skeleton")
    items = list(skeleton)
    before = bones(root)
    ordered = patch.is_skeleton_only(root)
    moved_under = {items[i] for i in reparented}
    report = {"moved": [], "added": [], "reparented": [], "removed": [], "kept": []}

    for index, (position, rotation) in moved.items():
        patch.set_bone_rest(items[index], position, rotation)
        report["moved"].append(before[index].name)

    for index, parent in reparented.items():
        if not 0 <= parent < (len(items) if ordered else index) or parent == index:
            raise ValueError(f"'{before[index].name}' cannot hang from a bone that comes after it in the file")
        old = _value(items[index], "ParentIndex")
        _set_value(items[index], "ParentIndex", parent)
        _relink_children(items, old)
        _relink_children(items, parent)
        report["reparented"].append(before[index].name)

    # ---- removing: only from the end, and nothing the physics or joints use
    used = referenced_tags(root)
    count = len(items)
    while count - 1 in removed and before[count - 1].tag not in used:
        count -= 1
    for index in sorted(removed):
        if index < count:
            why = "the physics or joints use it" if before[index].tag in used else \
                "removing it would renumber the bones after it"
            report["kept"].append((before[index].name, why))
    if count < len(items):
        report["removed"] = [b.name for b in before[count:]]
        _remove_tail(root, count)
        items = list(skeleton)

    # ---- adding at the end
    if added:
        names = base_names([b.name for b in before[:count]])
        where = {name: i for i, name in enumerate(names)}
        taken_names = {b.name.upper() for b in before[:count]}
        taken_tags = {b.tag: b.name for b in before[:count]}
        transforms = root.find("BoneTransforms")
        first = len(items)
        for bone in _ordered(added):
            tag = tag_for(bone.name) if bone.tag is None else bone.tag
            if bone.name.upper() in taken_names:
                raise ValueError(f"There is already a bone called '{bone.name}'")
            if tag in taken_tags:
                raise ValueError(f"'{bone.name}' would get the same tag as '{taken_tags[tag]}'; pick another name")
            if bone.parent not in where:
                raise ValueError(f"'{bone.name}': its parent '{bone.parent}' is not in the skeleton")
            index, parent = len(items), where[bone.parent]
            siblings = [i for i, item in enumerate(items) if _value(item, "ParentIndex") == parent]
            item = copy.deepcopy(items[0])
            item.find("Name").text = bone.name
            item.find("Flags").text = bone.flags
            for field, value in (("Tag", tag), ("Index", index), ("ParentIndex", parent),
                                 ("NextSiblingIndex", -1), ("LastSiblingIndex", index + 1)):
                _set_value(item, field, value)
            patch.set_bone_rest(item, bone.position, bone.rotation)
            for c in "xyz":
                item.find("Scale").set(c, "1")
            unk = item.find("TransformUnk")
            if unk is not None:
                for c, v in zip("xyzw", bone.transform_unk):
                    unk.set(c, patch._fmt(v))
            _append_like(skeleton, item)
            items.append(item)
            if siblings:
                _set_value(items[siblings[-1]], "NextSiblingIndex", index)
            if transforms is not None:
                row = ET.Element("Item")
                row.text = IDENTITY_ROW
                _append_like(transforms, row)
            where[bone.name] = index
            taken_names.add(bone.name.upper())
            taken_tags[tag] = bone.name
            report["added"].append(bone.name)
        # a new bone's own branch is in one piece, so its range covers its new children
        end = {}
        for index in range(len(items) - 1, first - 1, -1):
            end[index] = end.get(index, index + 1)
            _set_value(items[index], "LastSiblingIndex", end[index])
            parent = _value(items[index], "ParentIndex")
            if parent >= first:
                end[parent] = max(end.get(parent, parent + 1), end[index])

    _set_value(items[0], "LastSiblingIndex", len(items))
    if ordered and (report["added"] or report["reparented"]):
        _depth_first(root, moved_under)
    return report


def check(root: ET.Element) -> list[str]:
    """What is wrong with the skeleton's bookkeeping, empty when nothing is."""
    items = patch.skeleton_bone_items(root)
    if not items:
        return ["no skeleton"]
    problems = []
    count = len(items)
    transforms = root.find("BoneTransforms")
    if transforms is not None and len(transforms) != count:
        problems.append(f"{len(transforms)} bone transforms for {count} bones")
    if _value(items[0], "LastSiblingIndex") != count:
        problems.append("the root bone's LastSiblingIndex is not the bone count")
    parents = [_value(item, "ParentIndex") for item in items]
    for i, item in enumerate(items):
        name = item.findtext("Name")
        if _value(item, "Index") != i:
            problems.append(f"{name}: Index is not its position")
        if not (-1 <= parents[i] < i):
            problems.append(f"{name}: its parent does not come before it")
        after = _value(item, "NextSiblingIndex")
        if after != -1 and not (i < after < count and parents[after] == parents[i]):
            problems.append(f"{name}: NextSiblingIndex does not lead to a later sibling")
        if not i < _value(item, "LastSiblingIndex") <= count:
            problems.append(f"{name}: LastSiblingIndex is out of range")
    if patch.is_skeleton_only(root):
        below: list = [set() for _ in items]
        for i in range(count - 1, 0, -1):
            if 0 <= parents[i] < i:
                below[parents[i]] |= below[i] | {i}
        for i, item in enumerate(items):
            end = i + 1 + len(below[i])
            if below[i] != set(range(i + 1, end)):
                problems.append(f"{item.findtext('Name')}: its child bones are not in one block after it")
            elif _value(item, "LastSiblingIndex") != end:
                problems.append(f"{item.findtext('Name')}: LastSiblingIndex does not end its block")
    return problems


def new_problems(before: list[str], root: ET.Element) -> list[str]:
    """Problems the edits caused. Hand-merged skeletons can carry odd values that work in game: what
    check() already said before the edits is left to their author."""
    return list((Counter(check(root)) - Counter(before)).elements())


def to_bytes(root: ET.Element) -> bytes:
    return b'<?xml version="1.0" encoding="UTF-8"?>\n' + ET.tostring(root, encoding="utf-8")

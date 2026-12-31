"""Export Check's optional comparison with the game's own clothing: how heavy is this item next to
others of its kind?

The figures come from a sample of game items (rdr_data/rdr_item_stats.json, built by
Sollumz Test Files/_harness/_build_item_stats.py): the middle value and the value 9 in 10 of
them stay under, for the triangles of the closest level of detail and for the largest side of
the colour texture.
"""

import json
import os
import re

from ..sollumz_properties import LODLevel

DATA_FILE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "rdr_data",
                         "rdr_item_stats.json")
# a word in the item's name -> the kind it is compared with
WORDS = {"coat": "coat", "closecoat": "coat", "combocoat": "coat", "jacket": "coat", "vest": "vest",
         "combovest": "vest", "waistcoat": "vest", "shirt": "shirt", "comboshirt": "shirt",
         "shirtsleeves": "shirt", "pant": "pants", "pants": "pants", "pantcombo": "pants", "chaps": "chaps",
         "skirt": "skirt", "hat": "hat", "boot": "boots", "boots": "boots", "glov": "gloves",
         "glove": "gloves", "gloves": "gloves", "tie": "neckwear", "necktie": "neckwear", "scarf": "neckwear",
         "necklace": "neckwear", "neckwear": "neckwear", "neckerchief": "neckwear", "belt": "belt",
         "hair": "hair", "beard": "beard"}
NAMES = {"coat": "coats", "vest": "vests", "shirt": "shirts", "pants": "pants", "chaps": "chaps",
         "skirt": "skirts", "hat": "hats", "boots": "boots", "gloves": "gloves", "neckwear": "neckwear",
         "belt": "belts", "hair": "haircuts", "beard": "beards"}
HEAVY = 2.0             # this many times what 9 in 10 game items stay under is worth a warning

_stats = None


def stats() -> dict:
    global _stats
    if _stats is None:
        with open(DATA_FILE, encoding="utf-8") as f:
            _stats = json.load(f)
    return _stats


def kind_of(name: str) -> str:
    """"cs_joseph_coat_000.001" -> "coat"; "" for what there is nothing to compare with."""
    return next((WORDS[w] for w in re.split(r"[^a-z]+", name.lower()) if w in WORDS), "")


def _high_meshes(models: list) -> list:
    meshes = (model.sz_lods.get_lod(LODLevel.HIGH).mesh for model in models)
    return [m for m in meshes if m is not None]


def triangle_count(models: list) -> int:
    total = 0
    for mesh in _high_meshes(models):
        mesh.calc_loop_triangles()
        total += len(mesh.loop_triangles)
    return total


def colour_texture_size(models: list) -> int:
    """The longest side of the largest colour texture on the item, 0 if none is loaded."""
    largest = 0
    for mesh in _high_meshes(models):
        for mat in mesh.materials:
            node = mat.node_tree.nodes.get("diffusetex") if mat is not None and mat.node_tree else None
            image = getattr(node, "image", None)
            if image is not None:
                largest = max(largest, *image.size)
    return largest


def compare(name: str, models: list) -> list:
    """[(heavy, title, detail)] for one drawable, nothing if its kind is not known."""
    kind = kind_of(name)
    figures = stats().get(kind)
    if not figures or not models:
        return []
    out = []
    what = NAMES[kind]
    count = triangle_count(models)
    if count:
        middle, high = figures["triangles"]
        heavy = count > high * HEAVY
        place = ("far more than game " + what if heavy else
                 "more than most game " + what if count > high else "in the game's range")
        out.append((heavy, f"Triangles: {count:,} (game {what} {middle:,})",
                    f"{count:,} triangles, {place}. Half of the game {what} sampled have {middle:,} or fewer, "
                    f"and 9 in 10 have {high:,} or fewer."
                    + (" Decimate the mesh, or make LODs, to keep the game smooth." if heavy else "")))
    size = colour_texture_size(models)
    if size and figures["texture"]:
        middle, high = figures["texture"]
        heavy = size > high * HEAVY
        out.append((heavy, f"Colour texture: {size} px (game {what} {middle})",
                    f"The largest colour texture is {size} pixels. Game {what} use {middle}, and 9 in 10 use "
                    f"{high} or less." + (" A smaller one saves memory with little visible loss." if heavy else "")))
    return out

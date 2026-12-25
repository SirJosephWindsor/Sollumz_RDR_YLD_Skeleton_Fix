"""The work behind the RDR2 Clothing Wizard (rdr_wizard_ui.py): put your own mesh into a game item.

The game item is imported and kept as the thing that gets exported: its drawable, names, skeleton
and settings. Only the geometry is swapped. A hidden copy of the game's mesh stays in the scene to
take weights, vertex colours and detail level sizes from.
"""

import os

import bmesh
import bpy
import numpy as np
from mathutils.kdtree import KDTree

from .. import logger
from ..lods import LODLevel
from ..sollumz_properties import SollumType, SollumzGame
from ..tools.meshhelper import create_color_attr, get_uv_map_name, get_color_attr_name
from . import rdr_cloth_tools as cloth
from .rdr_cloth_binding import SAVED_SIM_TRIS_PROP, SAVED_SIM_VERTS_PROP, find_cloth_sim_for_drawable
from .rdr_export_check import _in_texture_cache
from .rdr_export_fix import TYPICAL_COLOUR
from .rdr_textures import cache_dir
from .rdr_transfer_weights import MAX_BONES_PER_VERTEX, _limit_and_normalize, transfer_weights

REFERENCE_PROP = "sz_rdr_wizard_reference"
# node of the game's ped shaders -> what the user's material calls it
BASE, NORMAL = "diffusetex", "bumptex"


def drawable_name(drawable_obj) -> str:
    head, _, tail = drawable_obj.name.rpartition(".")
    return (head if head and tail.isdigit() else drawable_obj.name).lower()


def models_of(drawable_obj) -> list:
    return [o for o in drawable_obj.children if o.type == "MESH" and o.sollum_type == SollumType.DRAWABLE_MODEL]


def lod_meshes(model) -> dict:
    return {level: mesh for level in LODLevel if (mesh := model.sz_lods.get_lod(level).mesh) is not None}


def top_mesh(model):
    meshes = lod_meshes(model)
    return next(iter(meshes.values())) if meshes else model.data


def is_done(drawable_obj) -> bool:
    return drawable_obj is not None and drawable_obj.get("sz_rdr_wizard") is not None


def reference_of(drawable_obj):
    """The hidden copy of the game's mesh, once the user's is in."""
    name = drawable_obj.get("sz_rdr_wizard") if drawable_obj is not None else None
    return bpy.data.objects.get(name) if name else None


def set_hidden(obj, hidden: bool):
    if obj.name in bpy.context.view_layer.objects:
        obj.hide_set(hidden)


# ---- the user's mesh -------------------------------------------------------------------

def _evaluated_copy(context, obj) -> bpy.types.Mesh:
    """The mesh as seen (modifiers applied), but not posed by an armature."""
    armatures = [m for m in obj.modifiers if m.type == "ARMATURE" and m.show_viewport]
    for m in armatures:
        m.show_viewport = False
    try:
        depsgraph = context.evaluated_depsgraph_get()
        return bpy.data.meshes.new_from_object(obj.evaluated_get(depsgraph), preserve_all_data_layers=True,
                                               depsgraph=depsgraph)
    finally:
        for m in armatures:
            m.show_viewport = True


def _placed(context, custom, model) -> bpy.types.Mesh:
    """The user's mesh, in the model's own space, where the user put it."""
    context.view_layer.update()
    mesh = _evaluated_copy(context, custom)
    matrix = model.matrix_world.inverted() @ custom.matrix_world
    mesh.transform(matrix)
    if matrix.determinant() < 0:
        mesh.flip_normals()
    mesh.update()
    return mesh


def _name_layers(mesh):
    """The game's names for the UV maps: the user's first map is the main one."""
    wanted = [get_uv_map_name(0), get_uv_map_name(1)]
    if not mesh.uv_layers:
        raise ValueError("your mesh has no UV map: unwrap it first")
    if wanted[0] not in mesh.uv_layers:
        mesh.uv_layers[0].name = wanted[0]
    if wanted[1] not in mesh.uv_layers:
        values = np.empty(len(mesh.loops) * 2, dtype=np.float32)
        mesh.uv_layers[wanted[0]].data.foreach_get("uv", values)
        mesh.uv_layers.new(name=wanted[1], do_init=False)
        mesh.uv_layers[wanted[1]].data.foreach_set("uv", values)


def _take_colours(mesh, reference):
    """The vertex colour layers the game item has, each vertex from the nearest of its."""
    source = reference.data
    tree = KDTree(len(source.vertices))
    for v in source.vertices:
        tree.insert(v.co, v.index)
    tree.balance()
    nearest = [tree.find(v.co)[1] for v in mesh.vertices]
    loop_vertex = np.empty(len(source.loops), dtype=np.int64)
    source.loops.foreach_get("vertex_index", loop_vertex)
    for index in (0, 1):
        name = get_color_attr_name(index)
        old = source.color_attributes.get(name)
        if old is None:
            values = [TYPICAL_COLOUR.get(index, (0.0, 0.0, 0.0, 0.0))] * len(mesh.loops)
        else:
            colours = np.empty(len(old.data) * 4, dtype=np.float32)
            old.data.foreach_get("color_srgb", colours)
            colours = colours.reshape((-1, 4))
            if old.domain == "CORNER":
                per_vertex = np.zeros((len(source.vertices), 4), dtype=np.float32)
                per_vertex[loop_vertex] = colours
            else:
                per_vertex = colours
            values = [tuple(per_vertex[nearest[loop.vertex_index]]) for loop in mesh.loops]
        if name in mesh.color_attributes:
            mesh.color_attributes.remove(mesh.color_attributes[name])
        create_color_attr(mesh, index, initial_values=np.array(values, dtype=np.float32))


# ---- materials -------------------------------------------------------------------------

def _linked_image(material, socket_name: str):
    """The image feeding this input of the material's Principled shader, through any nodes."""
    if material is None or material.node_tree is None:
        return None
    shader = next((n for n in material.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
    if shader is None:
        return None
    queue, seen = [link.from_node for link in shader.inputs[socket_name].links], set()
    while queue:
        node = queue.pop(0)
        if node in seen:
            continue
        seen.add(node)
        if node.type == "TEX_IMAGE" and node.image is not None:
            return node.image
        queue += [link.from_node for socket in node.inputs for link in socket.links]
    return None


def images_of(material) -> dict:
    nodes = material.node_tree.nodes if material is not None and material.node_tree is not None else None
    if nodes is not None and nodes.get(BASE) is not None:       # already a game shader: it says which is which
        return {k: nodes[k].image for k in (BASE, NORMAL) if nodes.get(k) is not None and nodes[k].image is not None}
    found = {BASE: _linked_image(material, "Base Color"), NORMAL: _linked_image(material, "Normal")}
    if found[BASE] is None and material is not None and material.node_tree is not None:
        others = [n.image for n in material.node_tree.nodes
                  if n.type == "TEX_IMAGE" and n.image is not None and n.image != found[NORMAL]]
        found[BASE] = others[0] if len(others) == 1 else None
    return {k: v for k, v in found.items() if v is not None}


def _on_disk(image, folder: str) -> bpy.types.Image:
    """An image with a file of its own (export names textures after files)."""
    if image.filepath and os.path.isfile(bpy.path.abspath(image.filepath)) and image.packed_file is None:
        return image
    os.makedirs(folder, exist_ok=True)
    stem = bpy.path.clean_name(os.path.splitext(image.name)[0]).lower()
    copy = image.copy()
    copy.filepath_raw = os.path.join(folder, f"{stem}.png")
    copy.file_format = "PNG"
    copy.save()
    if copy.packed_file is not None:
        copy.unpack(method="REMOVE")
    return copy


def _plain_shader(material):
    """The version of the shader without cloth (the cloth step puts it back)."""
    plain = {v: k for k, v in cloth.CLOTH_SHADERS.items()}
    base = material.shader_properties.filename.replace(".sps", "")
    if base in plain:
        cloth.change_shader_keeping(material, plain[base])


def _game_material(model):
    """The game item's main material: the one on the most faces."""
    mesh = top_mesh(model)
    count: dict = {}
    for p in mesh.polygons:
        count[p.material_index] = count.get(p.material_index, 0) + 1
    usable = [i for i in count if i < len(mesh.materials) and mesh.materials[i] is not None]
    if not usable:
        raise ValueError("the game item has no material")
    return mesh.materials[max(usable, key=count.get)]


def _materials(mesh, template, name: str, keep_names: bool) -> list[str]:
    """Replace each of the user's materials by the game's, with the user's textures in it.
    Returns lines saying which textures the mod has to ship."""
    folder = os.path.join(cache_dir(), "wizard", name)
    originals = {}
    for node_name in (BASE, NORMAL):
        node = template.node_tree.nodes.get(node_name)
        originals[node_name] = node.sollumz_texture_name if node is not None else ""
    ship = []
    if not len(mesh.materials):
        mesh.materials.append(None)
    for slot, own in enumerate(list(mesh.materials)):
        material = template.copy()
        material.name = own.name if own is not None else f"{name}_{slot}"
        _plain_shader(material)
        for node_name, image in images_of(own).items():
            node = material.node_tree.nodes.get(node_name)
            if node is None:
                continue
            saved = bpy.path.abspath(image.filepath) if image.packed_file is None and image.filepath else ""
            game_texture = bool(saved) and os.path.isfile(saved) and _in_texture_cache(saved) \
                and not os.path.normcase(saved).startswith(os.path.normcase(os.path.dirname(folder)))   # nothing to ship
            image = _on_disk(image, folder)
            stem = os.path.splitext(bpy.path.basename(image.filepath))[0]
            node.image = image
            node.texture_properties.embedded = False
            for key in ("sz_outfit_image", "sz_outfit_original"):
                if key in node:
                    del node[key]
            if game_texture:
                continue
            target = stem
            if keep_names and originals[node_name]:
                node["sz_outfit_image"] = stem
                node["sz_outfit_original"] = target = originals[node_name]
            what = "colour" if node_name == BASE else "normal map"
            line = f"{target}  ({what}: {bpy.path.basename(image.filepath)})"
            if line not in ship:
                ship.append(line)
        mesh.materials[slot] = material
    return ship


# ---- detail levels ---------------------------------------------------------------------

def _decimated(context, model, mesh, ratio: float) -> bpy.types.Mesh:
    temp = model.copy()
    temp.data = mesh.copy()
    temp.modifiers.clear()
    context.scene.collection.objects.link(temp)
    try:
        modifier = temp.modifiers.new("Decimate", "DECIMATE")
        modifier.ratio = ratio
        modifier.use_collapse_triangulate = True
        depsgraph = context.evaluated_depsgraph_get()
        out = bpy.data.meshes.new_from_object(temp.evaluated_get(depsgraph), preserve_all_data_layers=True,
                                              depsgraph=depsgraph)
    finally:
        data = temp.data
        bpy.data.objects.remove(temp)
        if data.users == 0:
            bpy.data.meshes.remove(data)
    return out


# ---- the steps -------------------------------------------------------------------------

def put_mesh_in(context, drawable_obj, custom, keep_names: bool = True, lower_lods: bool = True) -> dict:
    """Swap the game item's geometry for the user's mesh: weights, colours, UV maps, materials and
    detail levels. Returns what was done."""
    if is_done(drawable_obj):
        raise ValueError("your mesh is already in this item: undo (Ctrl+Z) or import the item again")
    models = models_of(drawable_obj)
    if not models:
        raise ValueError("the game item has no drawable model")
    if custom in models or custom.parent == drawable_obj:
        raise ValueError("pick your own mesh, not the game item's")
    if custom.type != "MESH" or not len(custom.data.polygons):
        raise ValueError("your object has no faces")
    if context.object is not None and context.object.mode != "OBJECT":
        bpy.ops.object.mode_set(mode="OBJECT")

    name = drawable_name(drawable_obj)
    model = max(models, key=lambda o: len(top_mesh(o).vertices))
    lods = lod_meshes(model)
    top = next(iter(lods), LODLevel.HIGH)
    model.sz_lods.active_lod_level = top
    set_hidden(model, False)
    mesh = _placed(context, custom, model)
    _name_layers(mesh)

    # the game's mesh, kept aside
    reference = model.copy()
    reference.data = model.data.copy()
    reference.name = f"{name}_game_reference"
    context.scene.collection.objects.link(reference)
    for level in LODLevel:
        if level != top:
            reference.sz_lods.get_lod(level).mesh = None
    reference.sollum_type = SollumType.NONE
    matrix = model.matrix_world.copy()
    reference.parent = None
    reference.matrix_world = matrix
    reference[REFERENCE_PROP] = True

    template = _game_material(model)
    _take_colours(mesh, reference)
    ship = _materials(mesh, template, name, keep_names)

    # swap
    old_meshes = dict(lods)
    mesh.name = old_meshes.get(top, model.data).name
    for level in LODLevel:
        if level != top:
            model.sz_lods.get_lod(level).mesh = None
    model.data = mesh
    for key in [k for k in model.keys() if k.startswith(("sz_orig_blend", "sz_rdr_bone_mapping"))
                or k in (SAVED_SIM_VERTS_PROP, SAVED_SIM_TRIS_PROP)]:
        del model[key]
    for extra in [o for o in models if o != model]:     # one model is enough; the others are kept aside
        matrix = extra.matrix_world.copy()
        extra.sollum_type = SollumType.NONE
        extra.parent = None
        extra.matrix_world = matrix
        set_hidden(extra, True)

    # the vanilla cloth no longer matches: retire it (the cloth step makes a new one)
    sim = find_cloth_sim_for_drawable(drawable_obj)
    had_cloth = sim is not None
    if had_cloth:
        drawable_obj["sz_rdr_wizard_cloth"] = sim.get("sz_cloth_yld_path", "")
        cloth._retire_old_sim(drawable_obj)

    weights = transfer_weights(reference, model)

    made = []
    if lower_lods:
        full = len(mesh.vertices)
        game_full = len(old_meshes[top].vertices) if top in old_meshes else len(reference.data.vertices)
        for level, old in old_meshes.items():
            if level == top:
                continue
            ratio = min(1.0, len(old.vertices) / max(game_full, 1), len(old.vertices) / full)
            lower = _decimated(context, model, mesh, ratio)
            lower.name = old.name
            model.sz_lods.get_lod(level).mesh = lower
            model.sz_lods.active_lod_level = level       # thinning blends weights: 8 at most again
            _limit_and_normalize(model, MAX_BONES_PER_VERTEX)
            model.sz_lods.active_lod_level = top
            made.append(len(lower.vertices))

    set_hidden(reference, True)
    set_hidden(custom, True)
    drawable_obj["sz_rdr_wizard"] = reference.name
    for o in context.selected_objects:
        o.select_set(False)
    model.select_set(True)
    context.view_layer.objects.active = model
    for line in ship:
        logger.info(f"Clothing wizard: put in your mod's .ytd: {line}")
    return {"model": model, "vertices": len(mesh.vertices), "game_vertices": len(reference.data.vertices),
            "lods": made, "ship": ship, "unweighted": weights["unweighted"], "had_cloth": had_cloth}


def add_cloth(context, drawable_obj) -> dict:
    """The game item's cloth on the new mesh."""
    source = drawable_obj.get("sz_rdr_wizard_cloth", "")
    if not (source and os.path.isfile(source)):
        source = drawable_name(drawable_obj)
    return cloth.transfer_cloth(context, drawable_obj, source, fit=True, reach=0.03)

"""Sollumz Tools > Sir Joseph's Fork Options > RDR2 Wear & Weather: see clothing wet, muddy,
bloody and snowed on.

A preview only, and a likeness: the game works these out in its own shaders. It is one node
group, put between each material and its shader, so the four sliders change everything at once.
Nothing is exported, and Remove takes it all away again.

Mud and snow use the game's own dirt and snow textures, taken from the user's game through CodeX
or OpenRDR2; without them Blender's noise stands in. Where the dirt sits comes from the mesh
itself (its unposed positions, so it stays put when the character moves): mud climbs from the
feet up, blood splashes the upper body, snow lies on what faces the sky.
"""

import os

import bpy
from bpy.props import FloatProperty, PointerProperty
from bpy.types import Operator, Panel, PropertyGroup

from .. import logger
from ..sollumz_properties import MaterialType
from .rdr_ped_materials import is_eye_shader, normalize

GROUP = "sz_rdr_wear"
NODE = "sz_rdr_wear"
NORMAL_NODE = "sz_rdr_wear_normal"
REST_FLAG = "sz_rdr_wear_rest"
GAME_YTDS = ("update_4.rpf\\x64\\textures\\graphics.ytd", "textures_0.rpf\\textures\\graphics.ytd")
GAME_TEXTURES = ("ped_dirt_masks", "snow_coverage_noise", "snowdiffusemap")
AMOUNTS = ("Wet", "Mud", "Blood", "Snow")


# ---- the game's textures ---------------------------------------------------------------

def _cached(name: str) -> str:
    from . import rdr_textures
    path = os.path.join(rdr_textures.cache_dir(), f"{name}.dds")
    return path if os.path.isfile(path) else ""


def game_images(fetch: bool = True) -> dict:
    """{texture name: image} of the dirt and snow textures that could be had."""
    from . import rdr_textures

    for ytd in GAME_YTDS:
        missing = [n for n in GAME_TEXTURES if not _cached(n)]
        if not missing or not fetch:
            break
        rdr_textures.fetch_ytd_textures(ytd, missing)
    images = {}
    for name in GAME_TEXTURES:
        path = _cached(name)
        if not path:
            continue
        try:
            image = bpy.data.images.load(path, check_existing=True)
        except RuntimeError as e:
            logger.warning(f"Wear preview: {name} could not be read: {e}")
            continue
        if name != "snowdiffusemap":
            image.colorspace_settings.is_data = True
        images[name] = image
    return images


# ---- the node group ---------------------------------------------------------------------

class _Builder:
    def __init__(self, tree):
        self.tree = tree

    def node(self, kind: str, **values):
        node = self.tree.nodes.new(kind)
        for key, value in values.items():
            setattr(node, key, value)
        return node

    def link(self, source, target):
        self.tree.links.new(source, target)

    def math(self, operation: str, a, b=None, clamp: bool = False):
        node = self.node("ShaderNodeMath", operation=operation, use_clamp=clamp)
        for socket, value in zip(node.inputs, (a, b)):
            if value is None:
                continue
            if isinstance(value, (int, float)):
                socket.default_value = value
            else:
                self.link(value, socket)
        return node.outputs[0]

    def ramp(self, value, low, high):
        """0 below low, 1 above high, smooth between."""
        node = self.node("ShaderNodeMapRange", interpolation_type="SMOOTHSTEP")
        self.link(value, node.inputs["Value"])
        for socket, edge in (("From Min", low), ("From Max", high)):
            if isinstance(edge, (int, float)):
                node.inputs[socket].default_value = edge
            else:
                self.link(edge, node.inputs[socket])
        return node.outputs["Result"]

    def mix_colour(self, factor, a, b, blend: str = "MIX"):
        node = self.node("ShaderNodeMix", data_type="RGBA", blend_type=blend)
        for index, value in ((0, factor), (6, a), (7, b)):
            socket = node.inputs[index]
            if isinstance(value, (int, float)):
                socket.default_value = value
            elif isinstance(value, tuple):
                socket.default_value = (*value, 1.0)
            else:
                self.link(value, socket)
        return node.outputs[2]

    def mix(self, factor, a, b):
        """a towards b by factor, for plain values."""
        node = self.node("ShaderNodeMix", data_type="FLOAT")
        for index, value in ((0, factor), (2, a), (3, b)):
            if isinstance(value, (int, float)):
                node.inputs[index].default_value = value
            else:
                self.link(value, node.inputs[index])
        return node.outputs[0]

    def pattern(self, position, image, scale: float, noise_scale: float):
        """A tiling grey pattern on the surface: the game's texture, or noise without it."""
        if image is not None:
            mapping = self.node("ShaderNodeVectorMath", operation="SCALE")
            mapping.inputs["Scale"].default_value = scale
            self.link(position, mapping.inputs[0])
            texture = self.node("ShaderNodeTexImage", image=image, projection="BOX", projection_blend=0.25)
            self.link(mapping.outputs[0], texture.inputs["Vector"])
            return texture.outputs["Color"]
        noise = self.node("ShaderNodeTexNoise")
        noise.inputs["Scale"].default_value = noise_scale
        noise.inputs["Detail"].default_value = 6.0
        noise.inputs["Roughness"].default_value = 0.65
        self.link(position, noise.inputs["Vector"])
        return noise.outputs["Fac"]

    def noise(self, position, scale: float, detail: float = 4.0, offset: float = 0.0):
        shift = self.node("ShaderNodeVectorMath", operation="ADD")
        shift.inputs[1].default_value = (offset, offset * 1.7, offset * 2.3)
        self.link(position, shift.inputs[0])
        noise = self.node("ShaderNodeTexNoise")
        noise.inputs["Scale"].default_value = scale
        noise.inputs["Detail"].default_value = detail
        noise.inputs["Roughness"].default_value = 0.6
        self.link(shift.outputs[0], noise.inputs["Vector"])
        return noise.outputs["Fac"]


def build_group(images: dict) -> bpy.types.ShaderNodeTree:
    old = bpy.data.node_groups.get(GROUP)
    if old is not None:
        return old
    tree = bpy.data.node_groups.new(GROUP, "ShaderNodeTree")
    for name, kind in (("Color", "NodeSocketColor"), ("Roughness", "NodeSocketFloat"), ("Normal", "NodeSocketVector")):
        tree.interface.new_socket(name, in_out="INPUT", socket_type=kind)
        tree.interface.new_socket(name, in_out="OUTPUT", socket_type=kind)
    b = _Builder(tree)
    given = b.node("NodeGroupInput").outputs
    result = b.node("NodeGroupOutput").inputs

    amount = {}
    for name in AMOUNTS:
        value = b.node("ShaderNodeValue", name=name, label=name)
        value.outputs[0].default_value = 0.0
        amount[name] = value.outputs[0]
    floor = b.node("ShaderNodeValue", name="Floor", label="Floor")
    floor.outputs[0].default_value = -1.0

    position = b.node("ShaderNodeAttribute", attribute_name="rest_position").outputs["Vector"]
    split = b.node("ShaderNodeSeparateXYZ")
    b.link(position, split.inputs[0])
    height = b.math("SUBTRACT", split.outputs["Z"], floor.outputs[0])       # metres above the feet

    colour, rough, normal = given["Color"], given["Roughness"], given["Normal"]

    def bump(normal_in, height_map, strength):
        node = b.node("ShaderNodeBump")
        node.inputs["Distance"].default_value = 0.004
        b.link(strength, node.inputs["Strength"])
        b.link(height_map, node.inputs["Height"])
        b.link(normal_in, node.inputs["Normal"])
        return node.outputs["Normal"]

    def present(name):
        return b.math("GREATER_THAN", amount[name], 0.001)

    # ---- blood: blots and fine spatter over the upper body
    blots = b.ramp(b.noise(position, 6.0, offset=3.1), b.math("SUBTRACT", 0.72, b.math("MULTIPLY", amount["Blood"], 0.23)),
                   b.math("SUBTRACT", 0.75, b.math("MULTIPLY", amount["Blood"], 0.23)))
    spatter = b.ramp(b.noise(position, 55.0, 2.0, offset=9.4),
                     b.math("SUBTRACT", 0.76, b.math("MULTIPLY", amount["Blood"], 0.14)),
                     b.math("SUBTRACT", 0.78, b.math("MULTIPLY", amount["Blood"], 0.14)))
    upper = b.ramp(height, 0.6, 1.25)
    blood = b.math("MULTIPLY", b.math("MAXIMUM", blots, spatter, clamp=True), b.mix(upper, 0.35, 1.0))
    blood = b.math("MULTIPLY", blood, present("Blood"), clamp=True)
    colour = b.mix_colour(b.math("MULTIPLY", blood, 0.92), colour, (0.070, 0.002, 0.002))
    rough = b.mix(blood, rough, 0.3)

    # ---- mud: from the ground up, higher and thicker with the slider
    patches = b.pattern(position, images.get("ped_dirt_masks"), 2.2, 9.0)
    ragged = b.noise(position, 5.0, 5.0)
    reach = b.math("ADD", 0.25, b.math("MULTIPLY", amount["Mud"], 1.55))     # how high it climbs
    low = b.math("SUBTRACT", 1.0, b.math("DIVIDE", height, reach), clamp=True)
    mud = b.math("ADD", b.math("MULTIPLY", low, 1.35), b.math("MULTIPLY", b.math("SUBTRACT", ragged, 0.5), 2.2))
    mud = b.math("ADD", mud, b.math("MULTIPLY", b.math("SUBTRACT", patches, 0.75), 0.9))
    mud = b.ramp(mud, b.math("SUBTRACT", 0.85, b.math("MULTIPLY", amount["Mud"], 0.45)), 0.95)
    mud = b.math("MULTIPLY", mud, present("Mud"), clamp=True)
    earth = b.mix_colour(b.ramp(b.noise(position, 23.0, offset=5.0), 0.35, 0.65), (0.050, 0.028, 0.014),
                         (0.130, 0.082, 0.042))
    colour = b.mix_colour(b.math("MULTIPLY", mud, 0.94), colour, earth)
    rough = b.mix(mud, rough, 0.92)
    normal = bump(normal, patches, b.math("MULTIPLY", mud, 0.6))

    # ---- wet: darker and glossy, the mud with it
    soaked = b.math("MULTIPLY", amount["Wet"], b.mix(b.ramp(b.noise(position, 3.5, offset=1.3), 0.3, 0.7), 0.75, 1.0),
                    clamp=True)
    colour = b.mix_colour(soaked, colour, b.mix_colour(1.0, colour, (0.33, 0.33, 0.35), blend="MULTIPLY"))
    rough = b.mix(soaked, rough, 0.33)

    # ---- snow: on what faces the sky (as posed), thicker with the slider
    sky = b.node("ShaderNodeSeparateXYZ")
    b.link(b.node("ShaderNodeNewGeometry").outputs["Normal"], sky.inputs[0])
    clumps = b.pattern(position, images.get("snow_coverage_noise"), 3.0, 14.0)
    snow = b.math("ADD", sky.outputs["Z"], b.math("MULTIPLY", b.math("SUBTRACT", clumps, 0.4), 0.85))
    edge = b.math("SUBTRACT", 0.95, b.math("MULTIPLY", amount["Snow"], 0.95))
    snow = b.ramp(snow, edge, b.math("ADD", edge, 0.3))
    flakes = b.ramp(b.noise(position, 70.0, 1.0, offset=7.7),
                    b.math("SUBTRACT", 0.80, b.math("MULTIPLY", amount["Snow"], 0.14)),
                    b.math("SUBTRACT", 0.82, b.math("MULTIPLY", amount["Snow"], 0.14)))
    falls_on = b.ramp(sky.outputs["Z"], -0.35, 0.1)
    snow = b.math("MAXIMUM", snow, b.math("MULTIPLY", flakes, falls_on), clamp=True)
    snow = b.math("MULTIPLY", snow, present("Snow"), clamp=True)
    if "snowdiffusemap" in images:
        white = b.pattern(position, images["snowdiffusemap"], 1.5, 1.0)
    else:
        white = (0.82, 0.85, 0.90)
    colour = b.mix_colour(snow, colour, white)
    rough = b.mix(snow, rough, 0.65)
    normal = bump(normal, clumps, snow)

    for name, socket in (("Color", colour), ("Roughness", rough), ("Normal", normal)):
        b.link(socket, result[name])
    return tree


# ---- the materials -----------------------------------------------------------------------

def _shader(material):
    tree = material.node_tree
    if tree is None:
        return None
    return next((n for n in tree.nodes if n.bl_idname == "ShaderNodeBsdfPrincipled"), None)


def wants(material) -> bool:
    """RDR2 materials that get dirty: everything with a shader of its own but the eyes."""
    if material is None or material.sollum_type == MaterialType.NONE:
        return False
    filename = normalize(getattr(material.shader_properties, "filename", ""))
    return not is_eye_shader(filename) and "teeth" not in filename and _shader(material) is not None


def add_to_material(material, group) -> bool:
    tree = material.node_tree
    if tree.nodes.get(NODE) is not None:
        return False
    shader = _shader(material)
    node = tree.nodes.new("ShaderNodeGroup")
    node.name, node.label, node.node_tree = NODE, "Wear & Weather (preview)", group
    node.location = (shader.location.x - 200, shader.location.y + 260)
    for name, socket_name in (("Color", "Base Color"), ("Roughness", "Roughness"), ("Normal", "Normal")):
        target = shader.inputs[socket_name]
        if target.is_linked:
            tree.links.new(target.links[0].from_socket, node.inputs[name])
        elif name == "Normal":
            geometry = tree.nodes.new("ShaderNodeNewGeometry")
            geometry.name = NORMAL_NODE
            tree.links.new(geometry.outputs["Normal"], node.inputs[name])
        else:
            node.inputs[name].default_value = target.default_value
        tree.links.new(node.outputs[name], target)
    return True


def remove_from_material(material):
    tree = material.node_tree
    node = tree.nodes.get(NODE) if tree else None
    if node is None:
        return
    shader = _shader(material)
    for name, socket_name in (("Color", "Base Color"), ("Roughness", "Roughness"), ("Normal", "Normal")):
        source = node.inputs[name]
        if shader is None or not node.outputs[name].is_linked:
            continue
        if source.is_linked and source.links[0].from_node.name != NORMAL_NODE:
            tree.links.new(source.links[0].from_socket, shader.inputs[socket_name])
        else:
            for link in list(shader.inputs[socket_name].links):
                tree.links.remove(link)
    for name in (NODE, NORMAL_NODE):
        extra = tree.nodes.get(name)
        if extra is not None:
            tree.nodes.remove(extra)


def is_on() -> bool:
    return bpy.data.node_groups.get(GROUP) is not None


def floor_of(lowest: float) -> float:
    """Where the feet are, from the lowest point of what is shown. Game ped meshes have their origin at
    the hips, so a lone hat still has its ground a metre below the origin."""
    if lowest < -0.6 or -0.05 <= lowest <= 0.05:
        return lowest
    return -1.0


def apply(context, fetch: bool = True) -> int:
    """Put the preview on everything shown (again, for what was added since). Returns how many
    materials got it."""
    from .rdr_showcase import shown_meshes

    meshes = [o for o in shown_meshes(context) if any(wants(m) for m in o.data.materials)]
    if not meshes:
        return 0
    group = build_group(game_images(fetch))
    lowest = min(min((o.matrix_world @ v.co).z for v in o.data.vertices) for o in meshes)
    group.nodes["Floor"].outputs[0].default_value = floor_of(lowest)
    added = 0
    for obj in meshes:
        if not obj.add_rest_position_attribute:
            obj.add_rest_position_attribute = True
            obj[REST_FLAG] = True
        for material in obj.data.materials:
            if wants(material):
                added += add_to_material(material, group)
    _push(context.scene.sz_rdr_wear)
    return added


def remove():
    for material in bpy.data.materials:
        if material.node_tree is not None:
            remove_from_material(material)
    for obj in bpy.data.objects:
        if obj.get(REST_FLAG):
            obj.add_rest_position_attribute = False
            del obj[REST_FLAG]
    group = bpy.data.node_groups.get(GROUP)
    if group is not None:
        bpy.data.node_groups.remove(group)


# ---- UI ----------------------------------------------------------------------------------

def _push(settings):
    group = bpy.data.node_groups.get(GROUP)
    if group is None:
        return
    for name in AMOUNTS:
        group.nodes[name].outputs[0].default_value = getattr(settings, name.lower())


def _update(self, context):
    _push(self)


class RDRWearSettings(PropertyGroup):
    wet: FloatProperty(name="Wet", min=0.0, max=1.0, subtype="FACTOR", update=_update,
                       description="Rain or a swim: darker and glossy")
    mud: FloatProperty(name="Mud", min=0.0, max=1.0, subtype="FACTOR", update=_update,
                       description="Mud from the boots up")
    blood: FloatProperty(name="Blood", min=0.0, max=1.0, subtype="FACTOR", update=_update,
                         description="Blots and spatter, mostly on the upper body")
    snow: FloatProperty(name="Snow", min=0.0, max=1.0, subtype="FACTOR", update=_update,
                        description="Snow lying on what faces the sky")


class SOLLUMZ_OT_rdr_wear_add(Operator):
    bl_idname = "sollumz.rdr_wear_add"
    bl_label = "Add Wear & Weather"
    bl_description = ("Put the wet, mud, blood and snow preview on everything shown. Run it again for items "
                      "added later. Nothing of it is exported")
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        if context.object is not None and context.object.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")
        was_on = is_on()
        added = apply(context)
        if not added and not was_on:
            self.report({"ERROR"}, "Nothing shown has an RDR2 material to put it on")
            return {"CANCELLED"}
        if not was_on:
            settings = context.scene.sz_rdr_wear
            if not any(getattr(settings, n.lower()) for n in AMOUNTS):
                settings.mud = 0.5          # so that something is seen at once
        if len(game_images(fetch=False)) < len(GAME_TEXTURES):
            self.report({"WARNING"}, "The game's dirt and snow textures could not be fetched (set up CodeX or "
                                     "OpenRDR2): plain noise stands in")
        else:
            self.report({"INFO"}, f"Added to {added} materials. It shows in Material Preview and renders")
        return {"FINISHED"}


class SOLLUMZ_OT_rdr_wear_remove(Operator):
    bl_idname = "sollumz.rdr_wear_remove"
    bl_label = "Remove"
    bl_description = "Take the wear and weather preview off every material"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        remove()
        for name in AMOUNTS:
            context.scene.sz_rdr_wear.property_unset(name.lower())
        return {"FINISHED"}


class SOLLUMZ_PT_rdr_wear(Panel):
    bl_idname = "SOLLUMZ_PT_rdr_wear"
    bl_label = "RDR2 Wear & Weather"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_options = {"DEFAULT_CLOSED"}
    bl_parent_id = "SOLLUMZ_PT_rdr_fork"
    bl_order = 6

    def draw_header(self, context):
        self.layout.label(text="", icon="MOD_FLUIDSIM")

    def draw(self, context):
        layout = self.layout
        if not is_on():
            layout.label(text="A preview. Nothing is exported.")
            layout.operator(SOLLUMZ_OT_rdr_wear_add.bl_idname, icon="ADD")
            return
        col = layout.column(align=True)
        for name in AMOUNTS:
            col.prop(context.scene.sz_rdr_wear, name.lower(), slider=True)
        if context.space_data is not None and context.space_data.shading.type == "SOLID":
            layout.label(text="Switch to Material Preview to see it.", icon="INFO")
        row = layout.row(align=True)
        row.operator(SOLLUMZ_OT_rdr_wear_add.bl_idname, text="Add to New Items", icon="FILE_REFRESH")
        row.operator(SOLLUMZ_OT_rdr_wear_remove.bl_idname, icon="TRASH")


def register():
    bpy.types.Scene.sz_rdr_wear = PointerProperty(type=RDRWearSettings)


def unregister():
    del bpy.types.Scene.sz_rdr_wear

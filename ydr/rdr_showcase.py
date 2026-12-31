"""Sollumz Tools > Sir Joseph's Fork Options > RDR2 Showcase Render: pictures of what is shown, ready
for a mod page or a chat.

Everything shown is rendered from the front, three quarters, side and back, lit the same from
every side, plus an optional close-up of the clicked item and an optional turning video. It is all
done in a temporary scene that links the shown meshes, so the user's scene, camera and settings
are left as they are.
"""

import math
import os

import bpy
import numpy as np
from bpy.props import BoolProperty, EnumProperty, PointerProperty, StringProperty
from bpy.types import Operator, Panel, PropertyGroup
from mathutils import Vector

from .. import logger
from ..sollumz_properties import SollumType

# where the camera is, seen from the figure (it faces -Y, its left is +X)
VIEWS = (("FRONT", "Front", (0.0, -1.0, 0.0)), ("ANGLE", "Three Quarters", (0.64, -0.77, 0.0)),
         ("SIDE", "Side", (1.0, 0.0, 0.0)), ("BACK", "Back", (0.0, 1.0, 0.0)))
BACKGROUNDS = {"DARK": (0.11, 0.11, 0.12), "LIGHT": (0.80, 0.79, 0.77), "PARCHMENT": (0.78, 0.69, 0.54),
               "NONE": (0.11, 0.11, 0.12)}
SHAPES = {"PORTRAIT": (3, 4), "SQUARE": (1, 1), "WIDE": (16, 9)}
LENS, SENSOR = 85.0, 36.0
MARGIN = 1.08
TURN_FRAMES, TURN_FPS = 96, 24


def _usable(obj) -> bool:
    return (obj.type == "MESH" and len(obj.data.polygons) > 0 and not obj.get("sz_rdr_clipping")
            and not obj.get("sz_rdr_cloth_sim") and not obj.sz_rdr_capsule.is_capsule)


def shown_meshes(context) -> list:
    return [o for o in context.view_layer.objects if o.visible_get() and not o.hide_render and _usable(o)]


def _drawable(obj):
    while obj is not None and obj.sollum_type != SollumType.DRAWABLE:
        obj = obj.parent
    return obj


def _linear(srgb) -> tuple:
    return tuple(c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in srgb)


def _points(depsgraph, objects: list) -> np.ndarray:
    """World positions of the objects as they are posed."""
    out = []
    for obj in objects:
        evaluated = obj.evaluated_get(depsgraph)
        mesh = evaluated.to_mesh()
        co = np.empty(len(mesh.vertices) * 3, dtype=np.float32)
        mesh.vertices.foreach_get("co", co)
        world = np.array(evaluated.matrix_world)
        out.append(co.reshape((-1, 3)) @ world[:3, :3].T + world[:3, 3])
        evaluated.to_mesh_clear()
    return np.concatenate(out)


def _basis(toward: Vector) -> tuple:
    """(toward the camera, right, up) as arrays, for a camera that looks level."""
    d = Vector(toward).normalized()
    right = Vector((0, 0, 1)).cross(d).normalized()
    return np.array(d), np.array(right), np.array(d.cross(right))


def fit_distance(points: np.ndarray, centre: np.ndarray, toward, aspect: float) -> float:
    """How far a camera looking at centre has to be for every point to be in the picture."""
    d, right, up = _basis(Vector(toward))
    rel = points - centre
    long = SENSOR / 2 / LENS                            # the sensor covers the longer side
    tan_x, tan_y = (long, long / aspect) if aspect >= 1 else (long * aspect, long)
    need = rel @ d + MARGIN * np.maximum(np.abs(rel @ right) / tan_x, np.abs(rel @ up) / tan_y)
    return float(need.max())


def closeup_direction(item: np.ndarray, everything: np.ndarray) -> Vector:
    """From outside the figure towards the item: a satchel is seen from its hip, not through the body."""
    offset = (item.min(axis=0) + item.max(axis=0) - everything.min(axis=0) - everything.max(axis=0))[:2] / 2
    if np.linalg.norm(offset) < 0.06:
        return Vector(VIEWS[1][2])
    out = Vector((float(offset[0]), float(offset[1]), 0.0)).normalized()
    return (out + Vector((0, 0, 0.12))).normalized()


class Studio:
    """The temporary scene: the shown meshes, a camera and lights that go round with it."""

    def __init__(self, context, objects: list, background: str, size: tuple):
        source = context.scene
        self.made = []
        self.scene = scene = bpy.data.scenes.new("sz_showcase")
        for obj in objects:
            scene.collection.objects.link(obj)
            armature = obj.find_armature()
            if armature is not None and armature.name not in scene.collection.objects:
                scene.collection.objects.link(armature)
        scene.frame_set(source.frame_current)

        render = scene.render
        for engine in ("BLENDER_EEVEE_NEXT", "BLENDER_EEVEE"):
            try:
                render.engine = engine
                break
            except TypeError:
                continue
        render.resolution_x, render.resolution_y = size
        render.resolution_percentage = 100
        render.film_transparent = background == "NONE"
        render.image_settings.file_format = "PNG"
        render.image_settings.color_mode = "RGBA" if background == "NONE" else "RGB"
        scene.view_settings.view_transform = "Standard"      # textures in their own colours

        world = self._new(bpy.data.worlds, "sz_showcase")
        if world.node_tree is None:
            world.use_nodes = True
        nodes, links = world.node_tree.nodes, world.node_tree.links
        nodes.clear()
        out = nodes.new("ShaderNodeOutputWorld")
        mix, path = nodes.new("ShaderNodeMixShader"), nodes.new("ShaderNodeLightPath")
        ambient, backdrop = nodes.new("ShaderNodeBackground"), nodes.new("ShaderNodeBackground")
        ambient.inputs["Color"].default_value = (0.35, 0.36, 0.38, 1.0)      # what lights the figure
        backdrop.inputs["Color"].default_value = (*_linear(BACKGROUNDS[background]), 1.0)   # what is seen
        links.new(path.outputs["Is Camera Ray"], mix.inputs[0])
        links.new(ambient.outputs[0], mix.inputs[1])
        links.new(backdrop.outputs[0], mix.inputs[2])
        links.new(mix.outputs[0], out.inputs["Surface"])
        scene.world = world

        camera = self._new(bpy.data.cameras, "sz_showcase")
        camera.lens, camera.sensor_width, camera.sensor_fit = LENS, SENSOR, "AUTO"
        self.camera = self._object("sz_showcase_camera", camera)
        scene.camera = self.camera
        # key, fill and rim: (strength, colour, where it comes from as (right, up, toward the camera))
        self.lights = []
        for strength, colour, where in ((2.8, (1.0, 0.95, 0.88), (-0.6, 0.6, 0.55)),
                                        (0.9, (0.85, 0.90, 1.0), (0.8, 0.1, 0.55)),
                                        (2.2, (1.0, 0.92, 0.80), (0.5, 0.55, -0.70))):
            light = self._new(bpy.data.lights, "sz_showcase", "SUN")
            light.energy, light.color, light.angle = strength, colour, math.radians(20)
            self.lights.append((self._object("sz_showcase_light", light), where))

    def _new(self, collection, name, *args):
        block = collection.new(name, *args)
        self.made.append((collection, block))
        return block

    def _object(self, name, data):
        obj = self._new(bpy.data.objects, name, data)
        self.scene.collection.objects.link(obj)
        return obj

    def depsgraph(self):
        layer = self.scene.view_layers[0]
        layer.update()
        return layer.depsgraph

    def aim(self, centre: np.ndarray, toward, distance: float):
        d, right, up = _basis(Vector(toward))
        self.camera.location = Vector(centre + d * distance)
        self.camera.rotation_euler = Vector(-d).to_track_quat("-Z", "Y").to_euler()
        for light, (x, y, z) in self.lights:
            where = Vector(right * x + up * y + d * z).normalized()
            light.rotation_euler = (-where).to_track_quat("-Z", "Y").to_euler()

    def still(self, path: str):
        self.scene.render.filepath = path
        bpy.ops.render.render(write_still=True, scene=self.scene.name)

    def turn(self, path: str, centre: np.ndarray, points: np.ndarray, aspect: float):
        """One full turn round the figure as an .mp4."""
        scene = self.scene
        angles = [math.radians(360 * k / TURN_FRAMES) for k in range(TURN_FRAMES)]
        towards = [Vector((math.sin(a), -math.cos(a), 0.0)) for a in angles]
        distance = max(fit_distance(points, centre, t, aspect) for t in towards[::4])
        for k, toward in enumerate(towards):
            self.aim(centre, toward, distance)
            for obj in (self.camera, *(light for light, _ in self.lights)):
                obj.keyframe_insert("location", frame=k + 1)
                obj.keyframe_insert("rotation_euler", frame=k + 1)
        scene.frame_start, scene.frame_end, scene.render.fps = 1, TURN_FRAMES, TURN_FPS
        settings = scene.render.image_settings
        if hasattr(settings, "media_type"):
            settings.media_type = "VIDEO"
        settings.file_format = "FFMPEG"
        scene.render.ffmpeg.format = "MPEG4"
        scene.render.ffmpeg.codec = "H264"
        scene.render.ffmpeg.constant_rate_factor = "HIGH"
        scene.render.film_transparent = False           # a video cannot be see-through
        settings.color_mode = "RGB"
        scene.render.use_file_extension = False
        scene.render.filepath = path
        bpy.ops.render.render(animation=True, scene=scene.name)

    def close(self):
        actions = [o.animation_data.action for c, o in self.made
                   if c == bpy.data.objects and o.animation_data and o.animation_data.action]
        bpy.data.scenes.remove(self.scene)
        for collection, block in reversed(self.made):
            collection.remove(block)
        for action in actions:
            bpy.data.actions.remove(action)


def _side_by_side(paths: list, out: str, background: str):
    """The pictures in one row, for posting as a single image."""
    images = [bpy.data.images.load(p) for p in paths]
    try:
        rows = max(i.size[1] for i in images)
        fill = (*BACKGROUNDS[background], 0.0 if background == "NONE" else 1.0)
        sheet = np.empty((rows, sum(i.size[0] for i in images), 4), dtype=np.float32)
        sheet[:] = fill
        at = 0
        for image in images:
            width, height = image.size
            pixels = np.empty(width * height * 4, dtype=np.float32)
            image.pixels.foreach_get(pixels)
            sheet[:height, at:at + width] = pixels.reshape((height, width, 4))
            at += width
        result = bpy.data.images.new("sz_showcase_sheet", sheet.shape[1], rows, alpha=True)
        result.pixels.foreach_set(sheet.ravel())
        result.filepath_raw, result.file_format = out, "PNG"
        result.save()
        bpy.data.images.remove(result)
    finally:
        for image in images:
            bpy.data.images.remove(image)


def _free_stem(folder: str, stem: str) -> str:
    """A name no earlier picture in the folder starts with."""
    there = os.listdir(folder)
    name, n = stem, 1
    while any(f.startswith(name + "_") for f in there):
        n += 1
        name = f"{stem}{n}"
    return name


def default_folder() -> str:
    if bpy.data.filepath:
        return os.path.join(os.path.dirname(bpy.data.filepath), "showcase")
    return os.path.join(os.path.expanduser("~"), "Pictures", "Sollumz Showcase")


def render(context, settings) -> dict:
    """Make the pictures: {"folder", "files"}. Raises ValueError."""
    objects = shown_meshes(context)
    if not objects:
        raise ValueError("nothing is shown that could be rendered")
    views = [v for v in VIEWS if v[0] in settings.views]
    if not views and not settings.closeup and not settings.turntable:
        raise ValueError("pick at least one view")

    active = context.active_object
    item = _drawable(active) if active is not None else None
    chosen = [o for o in objects if item is not None and _drawable(o) == item]
    if not chosen and active in objects:
        chosen = [active]
    if settings.closeup and not chosen:
        raise ValueError("click the item for the close-up, or untick Close-Up")

    folder = bpy.path.abspath(settings.folder) if settings.folder else default_folder()
    os.makedirs(folder, exist_ok=True)
    named = item
    if named is not None and not settings.closeup:       # the whole look: the file or outfit it came in
        while named.parent is not None and named.parent.sollum_type != SollumType.NONE:
            named = named.parent
    name = named.name if named is not None else (bpy.path.display_name_from_filepath(bpy.data.filepath) or "showcase")
    stem = _free_stem(folder, bpy.path.clean_name(name.lower().removesuffix(".#dd")))

    across, down = SHAPES[settings.shape]
    long = int(settings.size)
    size = (long, round(long * down / across)) if across >= down else (round(long * across / down), long)
    size = (size[0] // 2 * 2, size[1] // 2 * 2)       # video needs even sides
    aspect = size[0] / size[1]

    files = []
    studio = Studio(context, objects, settings.background, size)
    try:
        depsgraph = studio.depsgraph()
        points = _points(depsgraph, objects)
        centre = (points.min(axis=0) + points.max(axis=0)) / 2
        for key, _, toward in views:
            studio.aim(centre, toward, fit_distance(points, centre, toward, aspect))
            files.append(os.path.join(folder, f"{stem}_{key.lower()}.png"))
            studio.still(files[-1])
        if settings.sheet and len(files) > 1:
            sheet = os.path.join(folder, f"{stem}_all.png")
            _side_by_side(files, sheet, settings.background)
            files.append(sheet)
        if settings.closeup:
            close = _points(depsgraph, chosen)
            middle = (close.min(axis=0) + close.max(axis=0)) / 2
            toward = closeup_direction(close, points)
            studio.aim(middle, toward, fit_distance(close, middle, toward, aspect))
            files.append(os.path.join(folder, f"{stem}_closeup.png"))
            studio.still(files[-1])
        if settings.turntable:
            files.append(os.path.join(folder, f"{stem}_turn.mp4"))
            studio.turn(files[-1], centre, points, aspect)
    finally:
        studio.close()
    return {"folder": folder, "files": files}


# ---- ui --------------------------------------------------------------------------------------

class RDRShowcaseSettings(PropertyGroup):
    views: EnumProperty(name="Views", options={"ENUM_FLAG"}, items=[(k, n, "") for k, n, _ in VIEWS],
                        default={"FRONT", "ANGLE", "SIDE", "BACK"}, description="Shift click picks more than one")
    closeup: BoolProperty(name="Close-Up of the Clicked Item", default=False,
                          description="One more picture of just the clicked item, seen from its side of the body")
    sheet: BoolProperty(name="One Image with All Views", default=True,
                        description="Also put the views side by side in one picture")
    turntable: BoolProperty(name="Turning Video", default=False,
                            description="Also a 4 second video that goes once round (takes a while)")
    background: EnumProperty(name="Background", default="DARK", items=[
        ("DARK", "Dark", ""), ("LIGHT", "Light", ""), ("PARCHMENT", "Parchment", ""),
        ("NONE", "See-Through", "No background in the pictures")])
    shape: EnumProperty(name="Shape", default="PORTRAIT", items=[
        ("PORTRAIT", "Portrait (3:4)", ""), ("SQUARE", "Square", ""), ("WIDE", "Wide (16:9)", "")])
    size: EnumProperty(name="Size", default="1440", items=[
        ("1080", "Small (1080)", "Longest side in pixels"), ("1440", "Medium (1440)", "Longest side in pixels"),
        ("2160", "Large (2160)", "Longest side in pixels")])
    folder: StringProperty(name="Save To", subtype="DIR_PATH",
                           description="Empty: a showcase folder beside the .blend, or in your Pictures")


class SOLLUMZ_OT_rdr_showcase(Operator):
    bl_idname = "sollumz.rdr_showcase"
    bl_label = "Render Showcase"
    bl_description = "Render everything that is shown from the chosen sides and save the pictures"

    def execute(self, context):
        if context.object is not None and context.object.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")
        if context.window:
            context.window.cursor_set("WAIT")
        try:
            result = render(context, context.scene.sz_rdr_showcase)
        except (ValueError, OSError, RuntimeError) as e:
            self.report({"ERROR"}, f"Showcase: {e}")
            return {"CANCELLED"}
        finally:
            if context.window:
                context.window.cursor_set("DEFAULT")
        global _last_folder
        _last_folder = result["folder"]
        logger.info("Showcase: " + ", ".join(result["files"]))
        self.report({"INFO"}, f"Showcase: {len(result['files'])} files saved to {result['folder']}")
        return {"FINISHED"}


_last_folder = ""


class SOLLUMZ_PT_rdr_showcase(Panel):
    bl_idname = "SOLLUMZ_PT_rdr_showcase"
    bl_label = "RDR2 Showcase Render"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_options = {"DEFAULT_CLOSED"}
    bl_parent_id = "SOLLUMZ_PT_rdr_fork"
    bl_order = 7

    def draw_header(self, context):
        self.layout.label(text="", icon="RENDER_STILL")

    def draw(self, context):
        layout = self.layout
        settings = context.scene.sz_rdr_showcase
        col = layout.column(align=True)
        col.label(text="Pictures of everything shown.")
        col.prop(settings, "views")
        layout.prop(settings, "sheet")
        layout.prop(settings, "closeup")
        layout.prop(settings, "turntable")
        layout.prop(settings, "background")
        layout.prop(settings, "shape")
        layout.prop(settings, "size")
        layout.prop(settings, "folder")
        row = layout.row()
        row.scale_y = 1.2
        row.operator(SOLLUMZ_OT_rdr_showcase.bl_idname, icon="RENDER_STILL")
        if _last_folder:
            layout.operator("wm.path_open", text="Open the Folder", icon="FILE_FOLDER").filepath = _last_folder


def register():
    bpy.types.Scene.sz_rdr_showcase = PointerProperty(type=RDRShowcaseSettings)


def unregister():
    del bpy.types.Scene.sz_rdr_showcase

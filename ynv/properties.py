import bpy
from ..cwxml.navmesh_rdr import POLY_FLAGS


class NavmeshProperties(bpy.types.PropertyGroup):
    """Header data of an RDR2 navmesh, stored on the root (NavMesh) object."""
    area_id: bpy.props.IntProperty(name="Area ID", min=0, max=65534,
                                   description="Navmesh tile ID. Polygons in this tile are referenced by this ID")
    build_id: bpy.props.IntProperty(name="Build ID", min=0)
    content_flags: bpy.props.IntProperty(name="Content Flags", min=0, default=1)
    aabb_min: bpy.props.FloatVectorProperty(name="Bounds Min", size=3,
                                            description="Tile bounds. X/Y are the tile's grid cell; Z is recomputed on export")
    aabb_max: bpy.props.FloatVectorProperty(name="Bounds Max", size=3)
    adj_area_ids: bpy.props.StringProperty(name="Adjacent Area IDs",
                                           description="Space-separated area IDs (this tile, 65535, then neighbours)")


def _make_flag_props():
    ann = {}
    for name in POLY_FLAGS:
        ann[f"f_{name}"] = bpy.props.BoolProperty(name=name)
    ann["audio"] = bpy.props.IntProperty(name="Audio", min=0, max=15)
    ann["water_depth"] = bpy.props.IntProperty(name="Water Depth", min=0, max=7)
    return ann


NavPolyEditProperties = type("NavPolyEditProperties", (bpy.types.PropertyGroup,),
                             {"__annotations__": _make_flag_props(),
                              "__doc__": "Scratch values edited in the navmesh poly panel"})


class NavSpecialLinkProperties(bpy.types.PropertyGroup):
    link_index: bpy.props.IntProperty(name="Original Index", default=-1)
    link_type: bpy.props.IntProperty(name="Type", min=0, max=255)
    angle: bpy.props.IntProperty(name="Angle", min=0, max=255, description="Heading, 0-255 = 0-360 degrees")
    area_id1: bpy.props.IntProperty(name="Area ID 1", min=0, max=65535)
    area_id2: bpy.props.IntProperty(name="Area ID 2", min=0, max=65535)
    poly_id1: bpy.props.IntProperty(name="Poly ID 1", min=0, max=65535,
                                    description="Original poly. Remapped (or re-found from position) on export")
    poly_id2: bpy.props.IntProperty(name="Poly ID 2", min=0, max=65535)


def register():
    bpy.types.Object.sz_navmesh = bpy.props.PointerProperty(type=NavmeshProperties)
    bpy.types.Object.sz_nav_link = bpy.props.PointerProperty(type=NavSpecialLinkProperties)
    bpy.types.Scene.sz_nav_poly_edit = bpy.props.PointerProperty(type=NavPolyEditProperties)


def unregister():
    del bpy.types.Object.sz_navmesh
    del bpy.types.Object.sz_nav_link
    del bpy.types.Scene.sz_nav_poly_edit

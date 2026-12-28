"""Keep the textures inside the .blend, so the file can be moved or sent to someone and nothing
goes missing. Export writes a packed texture out when its file is not there."""

import os

import bpy
from bpy.types import Operator

from .. import logger


def pack(images) -> tuple:
    """Returns (how many were packed, their size in bytes, how many have no file to pack)."""
    count = size = missing = 0
    for image in images:
        if image.source != "FILE" or image.library or image.packed_file is not None or not image.filepath:
            continue
        path = bpy.path.abspath(image.filepath)
        if not os.path.isfile(path):
            missing += 1
            continue
        try:
            image.pack()
        except RuntimeError as e:
            logger.warning(f"Could not pack '{image.name}': {e}")
            missing += 1
            continue
        count += 1
        size += os.path.getsize(path)
    return count, size, missing


def write_packed(image, path: str) -> bool:
    """Write a packed texture to the file the export wants."""
    data = image.packed_file.data
    if path.lower().endswith(".dds") and data[:4] != b"DDS ":
        logger.warning(f"Texture '{image.name}' was changed in Blender and is no longer a DDS file: "
                       f"save it as DDS and load it again")
        return False
    with open(path, "wb") as f:
        f.write(data)
    return True


class SOLLUMZ_OT_rdr_pack_textures(Operator):
    bl_idname = "sollumz.rdr_pack_textures"
    bl_label = "Pack Textures Into .blend"
    bl_description = ("Store every texture inside the .blend, so it can be moved or shared without textures "
                      "going missing. Save the file afterwards")
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        count, size, missing = pack([i for i in bpy.data.images if i.users])
        if missing:
            self.report({"WARNING"}, f"Packed {count} textures ({size / 2 ** 20:.0f} MB). {missing} have no file, "
                                     f"so they could not be packed")
        elif count:
            self.report({"INFO"}, f"Packed {count} textures ({size / 2 ** 20:.0f} MB). Save the file to keep them")
        else:
            self.report({"INFO"}, "Every texture is already packed")
        return {"FINISHED"}

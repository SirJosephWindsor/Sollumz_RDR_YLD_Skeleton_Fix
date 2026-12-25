
from abc import ABC as AbstractClass, abstractmethod
from collections.abc import MutableSequence, Sequence
from collections import defaultdict
from mathutils import Vector
from xml.etree import ElementTree as ET
from .element import (
    Element,
    AttributeProperty,
    ElementTree,
    ElementProperty,
    FlagsProperty,
    ListProperty,
    MatrixProperty,
    ValueProperty,
    VectorProperty,
    Vector4Property,
    TextProperty,
    TextListProperty,
    InlineValueListProperty,
    Vector4ListProperty,
)
from .drawable import Drawable
from .bound import BoundComposite


class YLD:

    file_extension = ".yld.xml"

    @staticmethod
    def from_xml_file(filepath):
        import xml.etree.ElementTree as ET_detect
        tree = ET_detect.parse(filepath)
        root = tree.getroot()
        if root.tag == "RDR2ClothDictionary":
            from . import cloth as _cloth_mod
            return _cloth_mod.RDR2ClothDictionary.from_xml(root)
        return ClothDictionary.from_xml_file(filepath)

    @staticmethod
    def write_xml(cloth_dict_file, filepath):
        return cloth_dict_file.write_xml(filepath)


class ClothDictionary(MutableSequence, Element):
    tag_name = "ClothDictionary"

    def __init__(self, value=None):
        super().__init__()
        self._value = value or []

    def __getitem__(self, key):
        return self._value[key]

    def __setitem__(self, key, value):
        self._value[key] = value

    def __delitem__(self, key):
        del self._value[key]

    def __iter__(self):
        return iter(self._value)

    def __len__(self):
        return len(self._value)

    def insert(self, index, value):
        self._value.insert(index, value)

    def sort(self, key):
        self._value.sort(key=key)

    @classmethod
    def from_xml(cls, element: ET.Element):
        new = cls()
        for child in element.findall("Item"):
            cloth = CharacterCloth.from_xml(child)
            new.append(cloth)

        return new

    def to_xml(self):
        element = ET.Element(self.tag_name)
        for cloth in self._value:
            assert isinstance(cloth, CharacterCloth)
            cloth.tag_name = "Item"
            element.append(cloth.to_xml())

        return element


class ClothBridgeSimGfx(ElementTree):
    tag_name = "BridgeSimGfx"

    def __init__(self):
        super().__init__()
        self.vertex_count_high = ValueProperty("VertexCount", 0)
        self.vertex_count_med = ValueProperty("Unknown14", 0)
        self.vertex_count_low = ValueProperty("Unknown18", 0)
        self.vertex_count_vlow = ValueProperty("Unknown1C", 0)  # not imported/exported by CW
        self.pin_radius_high = InlineValueListProperty("Unknown20")
        self.pin_radius_med = InlineValueListProperty("Unknown30")
        self.pin_radius_low = InlineValueListProperty("Unknown40")
        self.pin_radius_vlow = InlineValueListProperty("Unknown50")  # not imported/exported by CW
        self.vertex_weights_high = InlineValueListProperty("Unknown60")
        self.vertex_weights_med = InlineValueListProperty("Unknown70")  # imported/exported as uint32 array by CW
        self.vertex_weights_low = InlineValueListProperty("Unknown80")  # imported/exported as uint32 array by CW
        self.vertex_weights_vlow = InlineValueListProperty("Unknown90")  # not imported/exported by CW
        self.inflation_scale_high = InlineValueListProperty("UnknownA0")
        self.inflation_scale_med = InlineValueListProperty("UnknownB0")  # imported/exported as uint32 array by CW
        self.inflation_scale_low = InlineValueListProperty("UnknownC0")  # imported/exported as uint32 array by CW
        self.inflation_scale_vlow = InlineValueListProperty("UnknownD0")  # not imported/exported by CW
        self.display_map_high = InlineValueListProperty("UnknownE0")  # mesh vertex index -> cloth vertex index map
        self.display_map_med = InlineValueListProperty("UnknownF0")
        self.display_map_low = InlineValueListProperty("Unknown100")
        self.display_map_vlow = InlineValueListProperty("Unknown110")  # not imported/exported by CW
        self.pinnable_list = InlineValueListProperty("Unknown128")  # actually a bitset


class MorphMapData(ElementTree):
    tag_name = None

    def __init__(self, tag_name="MorphMapData"):
        super().__init__()
        self.tag_name = tag_name
        self.poly_count = ValueProperty("Unknown180", 0)
        self.morph_map_high_weights = Vector4ListProperty("Unknown0")  # not imported/exported by CW
        self.morph_map_high_vertex_index = InlineValueListProperty("Unknown10")  # not imported/exported by CW
        self.morph_map_high_index0 = InlineValueListProperty("Unknown20")  # not imported/exported by CW
        self.morph_map_high_index1 = InlineValueListProperty("Unknown30")  # not imported/exported by CW
        self.morph_map_high_index2 = InlineValueListProperty("Unknown40")  # not imported/exported by CW
        self.morph_map_med_weights = Vector4ListProperty("Unknown50")
        self.morph_map_med_vertex_index = InlineValueListProperty("Unknown60")
        self.morph_map_med_index0 = InlineValueListProperty("Unknown70")
        self.morph_map_med_index1 = InlineValueListProperty("Unknown80")
        self.morph_map_med_index2 = InlineValueListProperty("Unknown90")
        self.morph_map_low_weights = Vector4ListProperty("UnknownA0")
        self.morph_map_low_vertex_index = InlineValueListProperty("UnknownB0")
        self.morph_map_low_index0 = InlineValueListProperty("UnknownC0")
        self.morph_map_low_index1 = InlineValueListProperty("UnknownD0")
        self.morph_map_low_index2 = InlineValueListProperty("UnknownE0")
        self.morph_map_vlow_weights = Vector4ListProperty("UnknownF0")  # not imported/exported by CW
        self.morph_map_vlow_vertex_index = InlineValueListProperty("Unknown100")  # not imported/exported by CW
        self.morph_map_vlow_index0 = InlineValueListProperty("Unknown110")  # not imported/exported by CW
        self.morph_map_vlow_index1 = InlineValueListProperty("Unknown120")  # not imported/exported by CW
        self.morph_map_vlow_index2 = InlineValueListProperty("Unknown130")  # not imported/exported by CW
        self.index_map_high = InlineValueListProperty("Unknown140")  # not imported/exported by CW
        self.index_map_med = InlineValueListProperty("Unknown150")
        self.index_map_low = InlineValueListProperty("Unknown160")
        self.index_map_vlow = InlineValueListProperty("Unknown170")  # not imported/exported by CW


class MorphController(ElementTree):
    tag_name = "MorphController"

    def __init__(self):
        super().__init__()
        self.map_data_high = MorphMapData("Unknown18")
        self.map_data_med = MorphMapData("Unknown20")
        self.map_data_low = MorphMapData("Unknown28")
        self.map_data_vlow = MorphMapData("Unknown30")  # not imported/exported by CW


class VerletClothVerticesProperty(ElementProperty):
    """List of Vector3s including a padding NaN component"""
    value_types = (list)

    def __init__(self, tag_name: str = "Vertices", value=None):
        super().__init__(tag_name, value or [])

    @staticmethod
    def from_xml(element: ET.Element):
        new = VerletClothVerticesProperty(element.tag, [])
        text = element.text.strip().split("\n")
        if len(text) > 0:
            for line in text:
                coords = line.strip().split(",")
                if not len(coords) == 4:
                    return VerletClothVerticesProperty.read_value_error(element)

                new.value.append(Vector((float(coords[0]), float(coords[1]), float(coords[2]))))  # coords[3] is padding

        return new

    def to_xml(self):
        element = ET.Element(self.tag_name)
        text = ["\n"]

        if not self.value:
            return

        for vertex in self.value:
            if not isinstance(vertex, Vector):
                raise TypeError(
                    f"VerletClothVerticesProperty can only contain Vector objects, not '{type(self.value)}'!")
            # text.append(f"{vertex.x}, {vertex.y}, {vertex.z}, NaN\n")  # padding component exported by CW
            text.append(f"{vertex.x}, {vertex.y}, {vertex.z}, 0.0\n")  # set padding to 0.0 for now, not all arrays have NaN here

        element.text = "".join(text)

        return element


class VerletClothEdge(ElementTree):
    tag_name = "Item"

    def __init__(self):
        super().__init__()
        self.vertex0 = ValueProperty("Unknown0", 0)
        self.vertex1 = ValueProperty("Unknown2", 0)
        self.length_sqr = ValueProperty("Unknown4", 0.0)
        self.weight0 = ValueProperty("Unknown8", 0.5)
        self.compression_weight = ValueProperty("UnknownC", 0.25)


class VerletClothEdgeList(ListProperty):
    list_type = VerletClothEdge
    tag_name = "Constraints"

    def __init__(self, tag_name="Constraints"):
        super().__init__()
        self.tag_name = tag_name


class VerletCloth(ElementTree):
    tag_name = None

    def __init__(self, tag_name="VerletCloth"):
        super().__init__()
        self.tag_name = tag_name
        self.bb_min = VectorProperty("BBMin")
        self.bb_max = VectorProperty("BBMax")
        # self.unknown_3C = ValueProperty("Unknown3C")  # BBMin padding
        # self.unknown_4C = ValueProperty("Unknown4C")  # BBMax padding
        # self.unknown_50 = ValueProperty("Unknown50")  # rage::phClothData vftable pointer 4 lower bytes, not a float
        self.switch_distance_up = ValueProperty("UnknownA8", 9999.0)
        self.switch_distance_down = ValueProperty("UnknownAC", 9999.0)
        self.pinned_vertices_count = ValueProperty("UnknownE8")  # padding
        self.flags = ValueProperty("UnknownFA", 0)
        self.dynamic_pin_list_size = ValueProperty("Unknown148", 1)  # min: 1 - max: 31
        self.cloth_weight = ValueProperty("Unknown158", 1.0)
        self.vertex_positions = VerletClothVerticesProperty("Vertices")
        self.vertex_normals = VerletClothVerticesProperty("Vertices2")
        self.edges = VerletClothEdgeList("Constraints")
        self.custom_edges = VerletClothEdgeList("Constraints2")
        self.bounds = BoundComposite()

    @classmethod
    def from_xml(cls, element: ET.Element) -> "VerletCloth":
        new: VerletCloth = super().from_xml(element)
        if not element.find(BoundComposite.tag_name):
            # If there is no bounds in the xml, remove the default one
            new.bounds = None
        return new

    def to_xml(self):
        element = super().to_xml()

        # The pointer that CW calls Behaviour is actually the elements pointer of the uint32 array CollisionInst. If the
        # tag is present, CW allocates a struct of 0x40 bytes for this pointer, which is equivalent to an array with
        # capacity 16.
        # Since CW hardcodes this array capacity to 16 (`ulong Unknown_138h = 0x100000;`), this tag should always be
        # present.
        element.append(ET.Element("Behaviour"))

        # Unknown140 is a similar case but with the DynamicPinList bits pointer. When present CW allocates a struct of
        # 16 bytes. More than enough to always fit dynamic_pin_list_size number of bits if the range from 1 to 31
        # documented in CW source is accurate.
        element.append(ET.Element("Unknown140"))

        return element


class ClothController(ElementTree):
    tag_name = "Controller"

    def __init__(self):
        super().__init__()
        self.name = TextProperty("Name")
        self.flags = ValueProperty("Type")
        self.bridge = ClothBridgeSimGfx()
        self.morph_controller = MorphController()
        self.cloth_high = VerletCloth("VerletCloth1")
        self.cloth_med = VerletCloth("VerletCloth2")
        self.cloth_low = VerletCloth("VerletCloth3")
        # self.cloth_vlow = VerletCloth("VerletCloth4")  # not exported/imported by CW and unsupported by the game anyways


class ClothInstanceTuning(ElementTree):
    tag_name = "InstanceTuning"

    def __init__(self):
        super().__init__()

        self.rotation_rate = ValueProperty("Unknown10", 0.0)
        self.angle_threshold = ValueProperty("Unknown14", 0.0)
        self.extra_force_x = ValueProperty("Unknown20", 0.0)
        self.extra_force_y = ValueProperty("Unknown24", 0.0)
        self.extra_force_z = ValueProperty("Unknown28", 0.0)
        self.extra_force_w = ValueProperty("Unknown2C", 0.0)  # just padding, extra_force is Vec3V
        self.flags = ValueProperty("Flags", 0)
        self.weight = ValueProperty("Unknown34", 0.0)
        self.distance_threshold = ValueProperty("Unknown38", 0.0)
        self.pin_verts_packed = ValueProperty("Unknown3C", 0)

    @property
    def extra_force(self) -> Vector:
        return Vector((self.extra_force_x, self.extra_force_y, self.extra_force_z))

    @extra_force.setter
    def extra_force(self, value: Vector):
        self.extra_force_x = value.x
        self.extra_force_y = value.y
        self.extra_force_z = value.z

    @property
    def pin_vert(self) -> int:
        return self.pin_verts_packed & 0xFF

    @pin_vert.setter
    def pin_vert(self, value: int):
        self.pin_verts_packed = (self.pin_verts_packed & 0xFFFFFF00) | (value & 0xFF)

    @property
    def non_pin_vert0(self) -> int:
        return (self.pin_verts_packed >> 8) & 0xFF

    @non_pin_vert0.setter
    def non_pin_vert0(self, value: int):
        self.pin_verts_packed = (self.pin_verts_packed & 0xFFFF00FF) | ((value & 0xFF) << 8)

    @property
    def non_pin_vert1(self) -> int:
        return (self.pin_verts_packed >> 16) & 0xFF

    @non_pin_vert1.setter
    def non_pin_vert1(self, value: int):
        self.pin_verts_packed = (self.pin_verts_packed & 0xFF00FFFF) | ((value & 0xFF) << 16)


class EnvironmentCloth(ElementTree):
    tag_name = "Item"

    def __init__(self):
        super().__init__()
        self.flags = ValueProperty("Unknown78", 0)
        self.user_data = TextProperty("UnknownData")
        self.controller = ClothController()
        self.tuning = ClothInstanceTuning()
        self.drawable = Drawable()

    @classmethod
    def from_xml(cls, element: ET.Element) -> "EnvironmentCloth":
        new: EnvironmentCloth = super().from_xml(element)
        if not element.find(ClothInstanceTuning.tag_name):
            # If there is no tuning in the xml, remove the default one
            new.tuning = None
        return new


class EnvironmentClothList(ListProperty):
    list_type = EnvironmentCloth
    tag_name = "Cloths"


class CharacterClothBinding(ElementTree):
    tag_name = "Item"

    def __init__(self):
        super().__init__()
        self.weights = Vector4Property("Weights")
        self.index0 = ValueProperty("Index0")  # indices into bone_ids/bone_indices arrays
        self.index1 = ValueProperty("Index1")
        self.index2 = ValueProperty("Index2")
        self.index3 = ValueProperty("Index3")

    @property
    def indices(self) -> tuple[int, int, int, int]:
        return self.index0, self.index1, self.index2, self.index3

    @indices.setter
    def indices(self, values: Sequence[int]):
        self.index0, self.index1, self.index2, self.index3 = values


class CharacterClothBindingList(ListProperty):
    list_type = CharacterClothBinding
    tag_name = "BoneWeightsIndices"


class CharacterClothController(ClothController):
    tag_name = "Controller"

    def __init__(self):
        super().__init__()
        self.pin_radius_scale = ValueProperty("Unknown78")
        self.pin_radius_threshold = ValueProperty("UnknownA0")
        self.wind_scale = ValueProperty("UnknownDC")
        self.vertices = VerletClothVerticesProperty("Vertices")
        self.indices = InlineValueListProperty("Indices")
        self.bone_indices = InlineValueListProperty("UnknownB0")
        self.bone_ids = InlineValueListProperty("BoneIDs")
        self.bindings = CharacterClothBindingList()


class CharacterCloth(ElementTree):
    tag_name = "Item"

    def __init__(self):
        super().__init__()
        self.name = TextProperty("Name")
        self.parent_matrix = MatrixProperty("Transform")
        self.poses = Vector4ListProperty("Unknown10")
        self.bounds_bone_ids = InlineValueListProperty("Unknown30")
        self.bounds_bone_indices = InlineValueListProperty("Unknown90")
        self.controller = CharacterClothController()
        self.bounds = BoundComposite()


# ---------------------------------------------------------------------------
# RDR2 VerletCloth sim mesh helpers
# ---------------------------------------------------------------------------

class RDR2VerletVertex:
    """A single RDR2 cloth simulation vertex."""
    def __init__(self, x=0.0, y=0.0, z=0.0, unkc=512, unke=8200):
        self.x = x
        self.y = y
        self.z = z
        self.unkc = unkc  # always 512 - preserve as-is
        self.unke = unke  # always 8200 - preserve as-is

    @classmethod
    def from_xml(cls, element: ET.Element) -> "RDR2VerletVertex":
        pos = element.find("Position")
        unkc_elem = element.find("UnknownC")
        unke_elem = element.find("UnknownE")
        x = float(pos.get("x", 0)) if pos is not None else 0.0
        y = float(pos.get("y", 0)) if pos is not None else 0.0
        z = float(pos.get("z", 0)) if pos is not None else 0.0
        unkc = int(unkc_elem.get("value", 512)) if unkc_elem is not None else 512
        unke = int(unke_elem.get("value", 8200)) if unke_elem is not None else 8200
        return cls(x, y, z, unkc, unke)

    def to_xml(self) -> ET.Element:
        item = ET.Element("Item")
        pos = ET.SubElement(item, "Position")
        pos.set("x", f"{self.x:.8f}")
        pos.set("y", f"{self.y:.8f}")
        pos.set("z", f"{self.z:.8f}")
        unkc = ET.SubElement(item, "UnknownC")
        unkc.set("value", str(self.unkc))
        unke = ET.SubElement(item, "UnknownE")
        unke.set("value", str(self.unke))
        return item


class RDR2VerletConstraint:
    """A spring constraint between two sim vertices."""
    def __init__(self, v0: int, v1: int, rest_length: float, stiffness: float = 0.75,
                 unk08=None, unk0c=None):
        self.v0 = v0
        self.v1 = v1
        self.rest_length = rest_length
        self.stiffness = stiffness
        self.unk08 = unk08  # optional
        self.unk0c = unk0c  # optional (Constraints2 only)

    @classmethod
    def from_xml(cls, element: ET.Element) -> "RDR2VerletConstraint":
        def gv(tag, default=None):
            e = element.find(tag)
            return float(e.get("value")) if e is not None else default
        def gi(tag, default=0):
            e = element.find(tag)
            return int(e.get("value")) if e is not None else default
        return cls(
            v0=gi("Unknown00"),
            v1=gi("Unknown02"),
            rest_length=gv("Unknown04", 0.0),
            stiffness=gv("Unknown10", 0.75),
            unk08=gv("Unknown08"),
            unk0c=gv("Unknown0C"),
        )

    def to_xml(self) -> ET.Element:
        item = ET.Element("Item")
        def sv(tag, val, fmt="{:.6f}"):
            e = ET.SubElement(item, tag)
            e.set("value", str(val) if isinstance(val, int) else fmt.format(val))
        sv("Unknown00", self.v0, "{:d}")
        sv("Unknown02", self.v1, "{:d}")
        sv("Unknown04", self.rest_length)
        if self.unk08 is not None:
            sv("Unknown08", self.unk08)
        if self.unk0c is not None:
            sv("Unknown0C", self.unk0c)
        sv("Unknown10", self.stiffness)
        return item


class RDR2VerletClothMesh:
    """Parsed VerletCloth1 simulation mesh from an RDR2 .yld.xml file."""

    def __init__(self):
        self.vertices: list[RDR2VerletVertex] = []
        self.vertices2: list[RDR2VerletVertex] = []  # mirrored copy, kept in sync
        self.constraints: list[RDR2VerletConstraint] = []
        self.constraints2: list[RDR2VerletConstraint] = []
        self.triangle_indices: list[int] = []  # flat list, groups of 3
        # Preserve unknown scalar fields verbatim
        self._raw_fields: dict = {}

    @classmethod
    def from_controller_xml(cls, controller_element: ET.Element) -> "RDR2VerletClothMesh":
        """Parse from the Controller XML element (child of Clothes/Item)."""
        vc = controller_element.find("VerletCloth1")
        if vc is None:
            return None
        mesh = cls()
        # Parse vertices
        verts_elem = vc.find("Vertices")
        if verts_elem is not None:
            mesh.vertices = [RDR2VerletVertex.from_xml(item) for item in verts_elem.findall("Item")]
        verts2_elem = vc.find("Vertices2")
        if verts2_elem is not None:
            mesh.vertices2 = [RDR2VerletVertex.from_xml(item) for item in verts2_elem.findall("Item")]
        # Parse constraints
        constr_elem = vc.find("Constraints")
        if constr_elem is not None:
            mesh.constraints = [RDR2VerletConstraint.from_xml(item) for item in constr_elem.findall("Item")]
        constr2_elem = vc.find("Constraints2")
        if constr2_elem is not None:
            mesh.constraints2 = [RDR2VerletConstraint.from_xml(item) for item in constr2_elem.findall("Item")]
        # Parse triangle indices
        u160 = vc.find("Unknown160")
        if u160 is not None and u160.text:
            mesh.triangle_indices = [int(x) for x in u160.text.split()]
        # Preserve raw scalar fields
        for tag in ("UnknownA2", "UnknownA8", "UnknownAC", "Unknown174"):
            elem = vc.find(tag)
            mesh._raw_fields[tag] = elem.text if elem is not None else None
        return mesh

    def update_rest_lengths(self):
        """Recalculate spring rest lengths from current vertex positions.
        Call after editing vertex positions."""
        import math
        def dist(a: RDR2VerletVertex, b: RDR2VerletVertex) -> float:
            return math.sqrt((a.x-b.x)**2 + (a.y-b.y)**2 + (a.z-b.z)**2)

        for c in self.constraints:
            if 0 <= c.v0 < len(self.vertices) and 0 <= c.v1 < len(self.vertices):
                c.rest_length = dist(self.vertices[c.v0], self.vertices[c.v1])
        for c in self.constraints2:
            if 0 <= c.v0 < len(self.vertices) and 0 <= c.v1 < len(self.vertices):
                c.rest_length = dist(self.vertices[c.v0], self.vertices[c.v1])

    def sync_vertices2(self):
        """Keep Vertices2 in sync with Vertices (they appear to be identical copies)."""
        self.vertices2 = [RDR2VerletVertex(v.x, v.y, v.z, v.unkc, v.unke) for v in self.vertices]

    def write_to_controller_xml(self, controller_element: ET.Element):
        """Patch vertex positions in the controller XML element in-place.
        Scales constraint Unknown04 values proportionally to vertex distance changes."""
        import math

        vc = controller_element.find("VerletCloth1")
        if vc is None:
            return

        # Read original vertex positions from the existing XML (before updating)
        orig_positions = {}
        verts_elem = vc.find("Vertices")
        if verts_elem is not None:
            for i, item in enumerate(verts_elem.findall("Item")):
                pos = item.find("Position")
                if pos is not None:
                    orig_positions[i] = (float(pos.get("x")), float(pos.get("y")), float(pos.get("z")))

        def orig_dist(v0, v1):
            if v0 in orig_positions and v1 in orig_positions:
                a, b = orig_positions[v0], orig_positions[v1]
                return math.sqrt((a[0]-b[0])**2 + (a[1]-b[1])**2 + (a[2]-b[2])**2)
            return 0.0

        def new_dist(v0, v1):
            if v0 < len(self.vertices) and v1 < len(self.vertices):
                a, b = self.vertices[v0], self.vertices[v1]
                return math.sqrt((a.x-b.x)**2 + (a.y-b.y)**2 + (a.z-b.z)**2)
            return 0.0

        # Update VerletCloth1/Vertices positions
        if verts_elem is not None:
            for i, v in enumerate(self.vertices):
                items = verts_elem.findall("Item")
                if i < len(items):
                    pos = items[i].find("Position")
                    if pos is not None:
                        pos.set("x", f"{v.x:.8f}")
                        pos.set("y", f"{v.y:.8f}")
                        pos.set("z", f"{v.z:.8f}")

        # Update VerletCloth1/Vertices2 (mirror of Vertices)
        verts2_elem = vc.find("Vertices2")
        if verts2_elem is not None:
            for i, v in enumerate(self.vertices):
                items2 = verts2_elem.findall("Item")
                if i < len(items2):
                    pos = items2[i].find("Position")
                    if pos is not None:
                        pos.set("x", f"{v.x:.8f}")
                        pos.set("y", f"{v.y:.8f}")
                        pos.set("z", f"{v.z:.8f}")

        # Scale constraint Unknown04 proportionally to distance change
        def scale_constraints(constr_elem):
            if constr_elem is None:
                return
            for item in constr_elem.findall("Item"):
                children = {c.tag: c for c in item}
                v0_e = children.get("Unknown00")
                v1_e = children.get("Unknown02")
                rl_e = children.get("Unknown04")
                if rl_e is None:
                    continue
                v0 = int(v0_e.get("value")) if v0_e is not None else 0      # zeros are left out
                v1 = int(v1_e.get("value")) if v1_e is not None else 0
                od = orig_dist(v0, v1)
                nd = new_dist(v0, v1)
                if od > 0.0001 and nd > 0.0001:
                    # Unknown04 = dist^2, so scale by (new_dist/orig_dist)^2
                    scale = (nd / od) ** 2
                    orig_rl = float(rl_e.get("value"))
                    rl_e.set("value", f"{orig_rl * scale:.6f}")

        scale_constraints(vc.find("Constraints"))
        scale_constraints(vc.find("Constraints2"))

        # Update Controller/Vertices (top-level) — game reads this directly
        ctrl_verts = controller_element.find("Vertices")
        if ctrl_verts is not None:
            items_cv = ctrl_verts.findall("Item")
            for i, v in enumerate(self.vertices):
                if i < len(items_cv):
                    pos = items_cv[i].find("Position")
                    if pos is not None:
                        pos.set("x", f"{v.x:.6f}")
                        pos.set("y", f"{v.y:.6f}")
                        pos.set("z", f"{v.z:.6f}")


# ---------------------------------------------------------------------------
# RDR2 cloth XML classes (RDR2ClothDictionary, RDR2CharacterCloth, controller)
# ---------------------------------------------------------------------------

class RDR2CharacterClothController(ElementTree):
    """Minimal RDR2 cloth controller — stores raw XML data for pass-through."""
    tag_name = "Controller"

    def __init__(self):
        super().__init__()
        self.name = ""
        self.bone_tags = []
        self._xml_element = None  # raw XML for sim mesh access

    @classmethod
    def from_xml(cls, element: ET.Element) -> "RDR2CharacterClothController":
        # Do NOT call super().from_xml() — the GTA ElementTree parser
        # would pick up wrong values from RDR2-specific fields and corrupt them.
        new = cls()
        # Store raw XML element so sim mesh can be parsed later
        new._xml_element = element
        # Read name
        n_elem = element.find("Name")
        if n_elem is not None and n_elem.text:
            new.name = n_elem.text.strip()
        # Read bone tags directly from BridgeSimGfx/Unknown1A0
        bridge = element.find("BridgeSimGfx")
        if bridge is not None:
            u1a0 = bridge.find("Unknown1A0")
            if u1a0 is not None and u1a0.text:
                new.bone_tags = [int(x) for x in u1a0.text.split()]
        return new

    @property
    def vertices(self):
        return []

    @property
    def indices(self):
        return []

    @property
    def bindings(self):
        return []

    def to_xml(self) -> ET.Element:
        return ET.Element("Controller")


class RDR2CharacterCloth(ElementTree):
    """RDR2 character cloth item — maps to <Item> inside <Clothes>."""
    tag_name = "Item"

    def __init__(self):
        super().__init__()
        self.name = ""
        self.controller = RDR2CharacterClothController()
        self.bounds_bone_ids = InlineValueListProperty("BoneIds")

    @classmethod
    def from_xml(cls, element: ET.Element) -> "RDR2CharacterCloth":
        # Do NOT call super().from_xml() — avoids GTA parser corrupting RDR2 fields
        new = cls()
        n_elem = element.find("Name")
        if n_elem is not None and n_elem.text:
            new.name = n_elem.text.strip()
        # Parse controller
        ctrl_elem = element.find("Controller")
        if ctrl_elem is not None:
            new.controller = RDR2CharacterClothController.from_xml(ctrl_elem)
        return new

    def to_xml(self) -> ET.Element:
        # Pass-through: not needed for import-only use
        return ET.Element("Item")


class RDR2ClothDictionary(MutableSequence, Element):
    """Parser for <RDR2ClothDictionary> files."""
    tag_name = "RDR2ClothDictionary"

    def __init__(self, value=None):
        super().__init__()
        self._value = value or []

    def __getitem__(self, key):
        return self._value[key]

    def __setitem__(self, key, value):
        self._value[key] = value

    def __delitem__(self, key):
        del self._value[key]

    def __iter__(self):
        return iter(self._value)

    def __len__(self):
        return len(self._value)

    def insert(self, index, value):
        self._value.insert(index, value)

    @classmethod
    def from_xml(cls, element: ET.Element) -> "RDR2ClothDictionary":
        new = cls()
        clothes_elem = element.find("Clothes")
        if clothes_elem is None:
            return new
        for child in clothes_elem.findall("Item"):
            cloth = RDR2CharacterCloth.from_xml(child)
            new.append(cloth)
        return new

    def to_xml(self) -> ET.Element:
        root = ET.Element(self.tag_name)
        root.set("version", "0")
        clothes = ET.SubElement(root, "Clothes")
        for cloth in self._value:
            clothes.append(cloth.to_xml() if hasattr(cloth, 'to_xml') else ET.Element("Item"))
        return root


class YLD:
    """Updated YLD that handles both GTA and RDR2 cloth dictionaries."""
    file_extension = ".yld.xml"

    @staticmethod
    def from_xml_file(filepath):
        tree = ET.parse(filepath)
        root = tree.getroot()
        if root.tag == "RDR2ClothDictionary":
            return RDR2ClothDictionary.from_xml(root)
        return ClothDictionary.from_xml_file(filepath)

    @staticmethod
    def write_xml(cloth_dict_file, filepath):
        return cloth_dict_file.write_xml(filepath)

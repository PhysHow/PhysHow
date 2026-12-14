"""The asset being built: a joint tree of parts with visuals, collision pieces and sites, the
materials, and excluded part pairs.  Metres, Z up.  A part's frame is its parent's translated
to the part's anchor (never rotated); its contents are in its own frame, its joint in the parent's.
"""

from dataclasses import dataclass, field
from pathlib import Path
import shutil
import subprocess

import bpy
import numpy as np


@dataclass(frozen=True)
class Material:
    name: str
    density: float
    friction: float | None


@dataclass(frozen=True)
class Mimic:
    """A joint that follows `joint`: its value is `offset + multiplier * value of joint`."""
    joint: str
    multiplier: float = 1.0
    offset: float = 0.0


@dataclass(frozen=True)
class Joint:
    """Hinge (range in rad) or slide (range in m) along `axis` through `anchor`; range None is
    unlimited.  `damping` viscous, `friction` dry, `stiffness` a spring towards `springref`."""
    kind: str
    axis: tuple
    anchor: tuple
    range: tuple | None
    damping: float
    friction: float
    stiffness: float
    springref: float
    mimic: Mimic | None


def Hinge(axis, anchor, range=None, *, damping=0.0, friction=0.0, stiffness=0.0, springref=0.0, mimic=None):
    return _joint("revolute", axis, anchor, range, damping, friction, stiffness, springref, mimic)


def Slide(axis, anchor, range=None, *, damping=0.0, friction=0.0, stiffness=0.0, springref=0.0, mimic=None):
    return _joint("prismatic", axis, anchor, range, damping, friction, stiffness, springref, mimic)


def _joint(kind, axis, anchor, range, damping, friction, stiffness, springref, mimic):
    axis = np.asarray(axis, float)
    assert axis.shape == (3,) and np.linalg.norm(axis) > 0.0, f"a joint axis is a 3-vector, not {axis}"
    if range is not None:
        range = tuple(map(float, range))
        assert range[0] < range[1], f"a joint range runs from low to high, not {range}"
    for value in (damping, friction, stiffness):
        assert np.isfinite(value) and value >= 0.0, f"joint damping, friction and stiffness are >= 0, not {value}"
    return Joint(kind, tuple(axis / np.linalg.norm(axis)), tuple(map(float, anchor)), range,
                 float(damping), float(friction), float(stiffness), float(springref), mimic)


@dataclass
class Part:
    name: str
    parent: str | None
    pos: tuple                                        # the frame's origin in the parent's frame
    joint: Joint | None                               # None on a child part: welded to its parent
    visuals: list = field(default_factory=list)       # Blender object names
    collisions: list = field(default_factory=list)    # dicts, see `collide`
    sites: dict = field(default_factory=dict)         # name -> {pos, quat, half}


@dataclass
class Asset:
    out_dir: str
    parts: dict = field(default_factory=dict)
    materials: dict = field(default_factory=dict)
    owner: dict = field(default_factory=dict)         # visual object name -> part name
    material_of: dict = field(default_factory=dict)   # visual object name -> material name
    excludes: list = field(default_factory=list)      # sorted part pairs that do not collide


ASSET = None


def start(out_dir):
    """Begin the asset in an empty Blender scene."""
    global ASSET
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    for collection in (bpy.data.meshes, bpy.data.materials, bpy.data.images):
        for block in list(collection):
            collection.remove(block)
    ASSET = Asset(out_dir)


def asset():
    assert ASSET is not None, "call fa.parameters(...) before building the asset"
    return ASSET


def font(family, *, bold=False):
    """Resolve a label font with Fontconfig or use Blender's built-in typeface."""
    match = shutil.which("fc-match")
    if match:
        style = "Bold" if bold else "Book"
        result = subprocess.run([match, "-f", "%{family}\\n%{file}", f"{family}:style={style}"],
                                capture_output=True, text=True)
        names, _, filename = result.stdout.partition("\n")
        if result.returncode == 0 and family in names.split(",") and Path(filename).is_file():
            return bpy.data.fonts.load(filename, check_existing=True)

    curve = bpy.data.curves.new("default_font", "FONT")
    default = curve.font
    bpy.data.curves.remove(curve)
    return default


def material(name, color, density, *, friction=None, shader=None):
    """A material: baked RGB `color`, or `shader(nodes, links)` returning a colour socket;
    `density` kg/m^3; `friction` of its visuals' collision pieces (None: the global one)."""
    model = asset()
    assert name not in model.materials, f"two materials are called {name}"
    assert density > 0.0, f"material {name} has density {density}"
    blender = bpy.data.materials.new(name)
    blender.use_nodes = True
    nodes, links = blender.node_tree.nodes, blender.node_tree.links
    bsdf = nodes["Principled BSDF"]
    if shader is None:
        bsdf.inputs["Base Color"].default_value = (*color, 1.0)
    else:
        links.new(shader(nodes, links), bsdf.inputs["Base Color"])
    model.materials[name] = Material(name, float(density), None if friction is None else float(friction))
    return model.materials[name]


def part(name, parent=None, joint=None, at=(0.0, 0.0, 0.0)):
    """Add a part: the root (no parent), one on `parent` by `joint`, or one welded to `parent`
    with its frame `at` a point of the parent's.  Returns its name."""
    model = asset()
    assert name not in model.parts, f"two parts are called {name}"
    if parent is None:
        assert joint is None and not model.parts, "the root part is the first part and has no joint"
        assert np.allclose(at, 0.0), "the root part stands at the asset's origin"
    else:
        assert parent in model.parts, f"part {name} hangs on {parent}, which is no part yet"
    pos = joint.anchor if joint is not None else tuple(map(float, at))
    model.parts[name] = Part(name, parent, pos, joint)
    return name


def frame_of(part):
    """A part's frame origin in the asset's frame."""
    model = asset()
    pos, one = np.zeros(3), model.parts[part]
    while one is not None:
        pos += one.pos
        one = model.parts.get(one.parent)
    return pos


def mesh_object(name, vertices, faces, material):
    """A Blender object of a mesh given as arrays, carrying `material`."""
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(np.asarray(vertices, float).tolist(), [], [list(map(int, f)) for f in faces])
    mesh.validate()
    obj = bpy.data.objects.new(name, mesh)
    assert obj.name == name, f"two Blender objects are called {name}"
    bpy.context.scene.collection.objects.link(obj)
    mesh.materials.append(bpy.data.materials[material.name])
    return obj


def visual(part, obj, material=None):
    """Hang the closed, consistently wound mesh object `obj` (part frame) on `part` as a visual;
    `material` replaces the one it carries."""
    model = asset()
    assert part in model.parts, f"{part} is no part"
    assert obj.type == "MESH", f"{obj.name} is a {obj.type}, not a mesh"
    assert obj.name not in model.owner, f"{obj.name} is already a visual of {model.owner[obj.name]}"
    if material is not None:
        obj.data.materials.clear()
        obj.data.materials.append(bpy.data.materials[material.name])
    assert len(obj.data.materials) == 1 and obj.data.materials[0].name in model.materials, \
        f"{obj.name} carries no single material of the asset's"
    model.parts[part].visuals.append(obj.name)
    model.owner[obj.name] = part
    model.material_of[obj.name] = obj.data.materials[0].name
    return obj


def collide(part, of, kind, *, friction=None, **piece):
    """Add a collision piece of visual `of` to `part`: `box`/`sphere`/`capsule`/`cylinder` with
    MuJoCo `size` (half extents; radius; radius, half length along z) at `pos`, `quat` (wxyz);
    `hull` of `points` (n x 3); or `mesh`, a closed convex mesh object.  `friction` None takes
    the material's."""
    model = asset()
    assert part in model.parts and model.owner.get(of) == part, \
        f"collision of {of}: {of} is no visual of part {part}"
    if kind == "hull":
        points = np.asarray(piece.pop("points"), float)
        assert points.ndim == 2 and points.shape[1] == 3 and len(points) >= 4, \
            f"a hull piece of {of} needs 4 or more 3D points"
        entry = {"type": "hull", "points": points}
    elif kind == "mesh":
        obj = piece.pop("mesh")
        assert obj.type == "MESH", f"a mesh piece of {of} is a mesh object, not {obj.type}"
        entry = {"type": "mesh", "object": obj.name}
    else:
        size = np.atleast_1d(np.asarray(piece.pop("size"), float))
        assert kind in ("box", "sphere", "capsule", "cylinder") \
            and len(size) == {"box": 3, "sphere": 1, "capsule": 2, "cylinder": 2}[kind], \
            f"a {kind} piece of {of} with size {size}"
        entry = {"type": kind, "size": size.tolist(),
                 "pos": list(map(float, piece.pop("pos", (0.0, 0.0, 0.0)))),
                 "quat": list(map(float, piece.pop("quat", (1.0, 0.0, 0.0, 0.0))))}
    assert not piece, f"unknown fields {sorted(piece)} of a collision piece of {of}"
    entry["of"] = of
    if friction is not None:
        entry["friction"] = float(friction)
    model.parts[part].collisions.append(entry)


def site(part, name, pos, quat, half):
    """A named box on `part` (centre `pos`, `quat` wxyz, half extents `half`); names are unique."""
    model = asset()
    assert part in model.parts, f"site {name}: {part} is no part"
    assert all(name not in one.sites for one in model.parts.values()), f"two sites are called {name}"
    model.parts[part].sites[name] = {"pos": list(map(float, pos)), "quat": list(map(float, quat)),
                                     "half": list(map(float, half))}


def exclude(first, second):
    """The two parts never collide with each other."""
    model = asset()
    assert first in model.parts and second in model.parts and first != second, \
        f"exclude takes two different parts, not {first}, {second}"
    pair = tuple(sorted((first, second)))
    if pair not in model.excludes:
        model.excludes.append(pair)


def bounds(name):
    """`(low, high)` of a visual, or of all of a part's visuals, in the part's frame."""
    model = asset()
    names = model.parts[name].visuals if name in model.parts else [name]
    assert names, f"part {name} has no visuals to measure"
    points = np.concatenate([world_vertices(bpy.data.objects[one]) for one in names])
    return points.min(axis=0), points.max(axis=0)


def world_vertices(obj):
    """A mesh object's evaluated vertices (modifiers applied) under its transform, as exported."""
    evaluated = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    matrix = np.array(evaluated.matrix_world)
    local = np.array([vertex.co for vertex in evaluated.to_mesh().vertices])
    evaluated.to_mesh_clear()
    return local @ matrix[:3, :3].T + matrix[:3, 3]

"""Write the asset into the output directory: `model.json`, `meshes/<visual>.obj` (part frame,
with UVs), `meshes/<part>.<visual>.<k>.obj` (convex collision piece), `textures/<visual>.png`
(Base Color baked with Cycles into the visual's own UV atlas) and `model.blend` (the visuals
only, as objects named after them with their full materials and packed images; each object's
vertices are its OBJ's, in the part frame, under an identity transform, with no modifiers).
"""

import json
import math
import re
import shutil
from pathlib import Path

import bpy
from mathutils import Matrix
import numpy as np

from physhow import constants
from .model import asset, frame_of
from .shapes import hull_mesh

# Texture side: pixels per metre of sqrt(visual area), rounded to a power of two within TEXTURE_SIZES.
TEXELS_PER_METRE = 1024
TEXTURE_SIZES = (64, 4096)
# Pixels each baked island bleeds past its edge.
BAKE_MARGIN = 4
NAME = re.compile(r"[A-Za-z][A-Za-z0-9_]*$")


def _write_obj(path, vertices, faces, uv=None):
    """An OBJ of triangles; with `uv`, one (u, v) per triangle corner."""
    lines = [f"v {x:.7f} {y:.7f} {z:.7f}" for x, y, z in vertices]
    if uv is None:
        lines += [f"f {a + 1} {b + 1} {c + 1}" for a, b, c in faces]
    else:
        lines += [f"vt {u:.6f} {v:.6f}" for u, v in uv]
        lines += [f"f {a + 1}/{3 * k + 1} {b + 1}/{3 * k + 2} {c + 1}/{3 * k + 3}"
                  for k, (a, b, c) in enumerate(faces)]
    Path(path).write_text("\n".join(lines) + "\n")


def _realize(obj):
    """Give `obj` its own mesh: the evaluated one (modifiers applied), with its transform baked into
    the vertices (faces rewound under a mirroring one), under an identity transform."""
    evaluated = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    matrix = evaluated.matrix_world.copy()
    mesh = bpy.data.meshes.new_from_object(evaluated)
    mesh.transform(matrix)
    if matrix.determinant() < 0.0:
        mesh.flip_normals()
    obj.modifiers.clear()
    obj.data = mesh
    obj.matrix_world = Matrix.Identity(4)


def _triangles(obj, uv=True):
    """`(vertices in the part frame, triangles, uv per corner or None)` of a realized mesh object."""
    mesh = obj.data
    mesh.calc_loop_triangles()
    vertices = np.array([v.co for v in mesh.vertices])
    faces = [tuple(t.vertices) for t in mesh.loop_triangles]
    if not uv:
        return vertices, faces, None
    layer = mesh.uv_layers.active.data
    uv = [tuple(layer[loop].uv) for t in mesh.loop_triangles for loop in t.loops]
    return vertices, faces, uv


def _area(obj):
    return sum(face.area for face in obj.data.polygons)


def _bake(obj, path):
    """Unwrap `obj` into its own atlas and bake its Base Color into `path`: each Principled BSDF stands in
    as an Emission of its Base Color for the bake."""
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.smart_project(angle_limit=math.radians(66.0), island_margin=0.004, scale_to_bounds=False)
    bpy.ops.object.mode_set(mode="OBJECT")
    side = math.sqrt(_area(obj)) * TEXELS_PER_METRE
    size = int(np.clip(2 ** round(math.log2(max(side, 1.0))), *TEXTURE_SIZES))
    image = bpy.data.images.new(f"{obj.name}_bake", size, size)
    tree = obj.data.materials[0].node_tree
    nodes, links = tree.nodes, tree.links
    swaps = []
    for bsdf in [node for node in nodes if node.type == "BSDF_PRINCIPLED"]:
        emission = nodes.new("ShaderNodeEmission")
        color = bsdf.inputs["Base Color"]
        emission.inputs["Color"].default_value = color.default_value
        if color.links:
            links.new(color.links[0].from_socket, emission.inputs["Color"])
        targets = [link.to_socket for link in bsdf.outputs["BSDF"].links]
        for target in targets:
            links.new(emission.outputs["Emission"], target)
        swaps.append((bsdf, emission, targets))
    node = nodes.get("physhow_bake") or nodes.new("ShaderNodeTexImage")
    node.name = "physhow_bake"
    node.image = image
    nodes.active = node
    bpy.ops.object.bake(type="EMIT", use_clear=True, margin=BAKE_MARGIN)
    for bsdf, emission, targets in swaps:
        nodes.remove(emission)
        for target in targets:
            links.new(bsdf.outputs["BSDF"], target)
    image.filepath_raw = str(path)
    image.file_format = "PNG"
    image.save()


def _volume(vertices, faces):
    """The volume a closed triangle mesh encloses."""
    a, b, c = (vertices[np.asarray(faces)[:, k]] for k in range(3))
    return abs(float(np.einsum("ij,ij->", a, np.cross(b, c)))) / 6.0


def export():
    """Write `model.json`, meshes, textures and `model.blend`. Each joint takes its moving part's name.
    Each collision piece uses the link's material density averaged by visual volume."""
    model = asset()
    out = Path(model.out_dir)
    assert model.parts, "the asset has no parts"
    for name in [*model.parts, *model.owner]:
        assert NAME.match(name), f"{name!r}: a part or visual name is a letter, then letters, digits or _"
    for directory in ("meshes", "textures"):
        shutil.rmtree(out / directory, ignore_errors=True)
        (out / directory).mkdir(parents=True)

    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 1
    for name in {*model.owner, *(piece["object"] for part in model.parts.values()
                                 for piece in part.collisions if piece["type"] == "mesh")}:
        _realize(bpy.data.objects[name])
    links = {name: _link(out, name, part) for name, part in model.parts.items()}
    joints = {name: _joint(name, part) for name, part in model.parts.items() if part.parent is not None}
    for name, joint in joints.items():
        mimic = joint.get("mimic")
        if mimic is None:
            continue
        leader = joints.get(mimic["joint"], {})
        assert leader.get("type") in ("revolute", "prismatic"), \
            f"{name} follows {mimic['joint']}, which is no moving joint"
        if leader["range"] is None or joint["range"] is None:
            continue
        # The judge's joint tolerance is the slack.
        tol = constants.HINGE_TOL if joint["type"] == "revolute" else constants.SLIDE_TOL
        mapped = sorted(mimic["offset"] + mimic["multiplier"] * end for end in leader["range"])
        assert joint["range"][0] - tol <= mapped[0] and mapped[1] <= joint["range"][1] + tol, \
            f"{name} follows {mimic['joint']} over {mapped}, outside its range {joint['range']}"
    record = {"links": links, "joints": joints, "excludes": [list(pair) for pair in model.excludes]}
    (out / "model.json").write_text(json.dumps(record, indent=1) + "\n")
    _save_blend(out / "model.blend", model)


def _save_blend(path, model):
    """Keep only the visuals, without the bake images, and save them to `path`."""
    for obj in list(bpy.data.objects):
        if obj.name not in model.owner:
            bpy.data.objects.remove(obj, do_unlink=True)
    for obj in bpy.data.objects:
        nodes = obj.data.materials[0].node_tree.nodes
        if "physhow_bake" in nodes:
            bpy.data.images.remove(nodes["physhow_bake"].image)
            nodes.remove(nodes["physhow_bake"])
    bpy.data.orphans_purge(do_recursive=True)
    bpy.ops.file.pack_all()
    # Blender serializes fixed-size path buffers, including the bytes after the
    # terminator. Overwrite the old directory before writing a shorter path.
    for screen in bpy.data.screens:
        for area in screen.areas:
            for space in area.spaces:
                if space.type == "FILE_BROWSER" and space.params:
                    space.params.directory = b" " * len(space.params.directory)
                    space.params.directory = b"//"
    for scene in bpy.data.scenes:
        scene.render.filepath = " " * len(scene.render.filepath.encode())
        scene.render.filepath = "//"
    for image in bpy.data.images:
        if image.source == "FILE" and image.filepath and image.packed_files:
            relative = bpy.path.relpath(image.filepath, start=str(path.parent.resolve()))
            image.filepath_raw = " " * len(image.filepath.encode())
            image.filepath_raw = relative
            for packed in image.packed_files:
                if packed.filepath:
                    relative = bpy.path.relpath(packed.filepath, start=str(path.parent.resolve()))
                    packed.filepath = " " * len(packed.filepath.encode())
                    packed.filepath = relative
    path.unlink(missing_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(path))


def _link(out, name, part):
    """One link's record; writes its visuals, textures and collision pieces into `out`."""
    model = asset()
    assert part.visuals, f"part {name} has no visuals"
    visuals, mass, volume = [], 0.0, 0.0
    for obj in (bpy.data.objects[one] for one in part.visuals):
        _bake(obj, out / "textures" / f"{obj.name}.png")
        vertices, faces, uv = _triangles(obj)
        _write_obj(out / "meshes" / f"{obj.name}.obj", vertices, faces, uv)
        visuals.append({"mesh": f"meshes/{obj.name}.obj", "rgba": None, "texture": f"textures/{obj.name}.png",
                        "object": obj.name})
        size = _volume(vertices, faces)
        mass += size * model.materials[model.material_of[obj.name]].density
        volume += size
    collisions = []
    for index, piece in enumerate(part.collisions):
        if piece["type"] in ("hull", "mesh"):
            if piece["type"] == "hull":
                vertices, faces = hull_mesh(piece["points"])
            else:
                vertices, faces, _ = _triangles(bpy.data.objects[piece["object"]], uv=False)
            record = {"mesh": f"meshes/{name}.{piece['of']}.{index}.obj"}
            _write_obj(out / record["mesh"], vertices, faces)
        else:
            record = {key: piece[key] for key in ("type", "size", "pos", "quat")}
        friction = piece.get("friction", model.materials[model.material_of[piece["of"]]].friction)
        if friction is not None:
            record["friction"] = friction
        collisions.append(record)
    assert volume > 0.0, f"part {name}: its visuals enclose no volume"
    record = {"pos": frame_of(name).tolist(), "quat": [1.0, 0.0, 0.0, 0.0], "density": mass / volume,
              "visual": visuals, "collision": collisions, "sites": part.sites}
    if not collisions:
        # A drawn-only part: nothing collides with it; its visuals' mass as a point at their centre.
        points = np.concatenate([_triangles(bpy.data.objects[one], uv=False)[0] for one in part.visuals])
        record["inertial"] = {"mass": mass, "com": points.mean(axis=0).tolist(),
                              "inertia": [mass * 1e-6] * 3 + [0.0] * 3}
    return record


def _joint(name, part):
    entry = {"parent": part.parent, "child": name, "pos": frame_of(name).tolist()}
    joint = part.joint
    if joint is None:
        return {"type": "fixed", **entry}
    return {"type": joint.kind, **entry, "axis": list(joint.axis),
            "range": None if joint.range is None else list(joint.range),
            "damping": joint.damping, "frictionloss": joint.friction,
            "stiffness": joint.stiffness, "springref": joint.springref,
            "mimic": None if joint.mimic is None else vars(joint.mimic)}

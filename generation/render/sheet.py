"""Blender side of `python -m generation.inspect`: draw an asset's visuals from its `model.blend` and
render each shot `job.json` lists, the pieces at the shot's poses from its view, with Cycles under
even light on a transparent film.

    blender -b --python sheet.py -- <work dir>

Writes `<work dir>/<shot>.png`, RGBA.
"""

from pathlib import Path
import json
import sys

import bpy
from mathutils import Matrix, Vector

sys.path.insert(0, str(Path(__file__).parent))
import studio  # noqa: E402

AMBIENT = 0.8  # uniform white world light
KEY_STRENGTH = 2.0  # sun irradiance, W/m^2
KEY_FROM = (0.5, -0.7, 0.8)  # direction towards the sun: front-right, above
KEY_ANGLE = 0.5  # sun's angular diameter, rad: soft shadows


def lights():
    scene = bpy.context.scene
    world = bpy.data.worlds.new("Even")
    world.use_nodes = True
    background = world.node_tree.nodes["Background"]
    background.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
    background.inputs["Strength"].default_value = AMBIENT
    scene.world = world
    sun = bpy.data.lights.new("Key", "SUN")
    sun.energy, sun.angle = KEY_STRENGTH, KEY_ANGLE
    key = bpy.data.objects.new("Key", sun)
    key.rotation_euler = Vector((0.0, 0.0, 1.0)).rotation_difference(Vector(KEY_FROM)).to_euler()
    scene.collection.objects.link(key)


def main():
    work = Path(sys.argv[-1])
    job = json.loads((work / "job.json").read_text())
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    print("device", ", ".join(studio.devices()), flush=True)
    scene.cycles.samples = job["samples"]
    scene.cycles.use_denoising = True
    scene.cycles.denoising_use_gpu = True
    scene.render.use_persistent_data = True
    scene.render.film_transparent = True
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.render.resolution_x = scene.render.resolution_y = job["size"]
    scene.render.resolution_percentage = 100
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.look = studio.LOOK
    scene.view_settings.exposure = studio.EXPOSURE
    lights()
    appended, objects = {}, []
    for piece in job["pieces"]:
        obj = studio.asset_piece(piece, appended)
        if obj.name not in scene.collection.objects:
            scene.collection.objects.link(obj)
        objects.append(obj)
    lens = bpy.data.cameras.new("view")
    lens.sensor_fit = "VERTICAL"
    lens.clip_start = job["near"]
    camera = scene.camera = bpy.data.objects.new("view", lens)
    scene.collection.objects.link(camera)
    for name, shot in job["shots"].items():
        for obj, pose in zip(objects, shot["poses"]):
            obj.matrix_world = Matrix(pose)
        studio.aim(camera, shot["view"])
        scene.render.filepath = str(work / f"{name}.png")
        bpy.ops.render.render(write_still=True)


main()

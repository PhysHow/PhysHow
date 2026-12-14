"""Render wide and detail inspection images of one pose with Cycles."""

from math import radians
from pathlib import Path
import json
import sys

import bpy
from mathutils import Color, Matrix, Vector
import numpy as np

SKY_COLOR = (0.78, 0.82, 0.9)  # uniform world background, linear RGB
SKY_STRENGTH = 0.6  # world background emission
SUN_STRENGTH = 3.0  # sun irradiance, W/m^2
SUN_ROTATION = (radians(40.0), 0.0, radians(30.0))  # sun direction: tilted 40 degrees from straight down
SUN_ANGLE = radians(4.0)  # sun's angular diameter, softens shadows
EXPOSURE = -0.3  # AgX exposure, stops
LOOK = "AgX - Medium High Contrast"  # tone curve over AgX
ROBOT_ROUGHNESS = 0.4  # every robot material: its MuJoCo colour, this roughness, no metal
BOUNCES = 12  # light path bounces, enough for light through a few glass walls


def devices():
    """Use OptiX GPUs, else CUDA GPUs, else the CPU; returns the device names in use."""
    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.get_devices()
    for kind in ("OPTIX", "CUDA"):
        if any(device.type == kind for device in prefs.devices):
            prefs.compute_device_type = kind
            for device in prefs.devices:
                device.use = device.type == kind
            bpy.context.scene.cycles.device = "GPU"
            return [device.name for device in prefs.devices if device.use]
    return ["CPU"]


def cycles(samples):
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    print("device", ", ".join(devices()), flush=True)
    scene.cycles.samples = samples
    scene.cycles.use_denoising = True
    scene.cycles.denoising_use_gpu = True
    scene.cycles.max_bounces = scene.cycles.transmission_bounces = scene.cycles.glossy_bounces = BOUNCES
    scene.cycles.transparent_max_bounces = BOUNCES
    scene.render.use_persistent_data = True
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.look = LOOK
    scene.view_settings.exposure = EXPOSURE
    world = bpy.data.worlds.new("Sky")
    world.use_nodes = True
    background = world.node_tree.nodes["Background"]
    background.inputs["Color"].default_value = (*SKY_COLOR, 1.0)
    background.inputs["Strength"].default_value = SKY_STRENGTH
    scene.world = world
    sun = bpy.data.lights.new("Sun", "SUN")
    sun.energy, sun.angle = SUN_STRENGTH, SUN_ANGLE
    light = bpy.data.objects.new("Sun", sun)
    light.rotation_euler = SUN_ROTATION
    scene.collection.objects.link(light)


def asset_piece(piece, appended):
    """The visual object `piece` names in its `model.blend`; a second use of one is a copy."""
    if piece["blend"] not in appended:
        with bpy.data.libraries.load(piece["blend"], link=False) as (source, target):
            names = list(source.objects)
            target.objects = list(names)
        appended[piece["blend"]] = {name: [obj, False] for name, obj in zip(names, target.objects)}
    entry = appended[piece["blend"]][piece["object"]]
    obj = entry[0].copy() if entry[1] else entry[0]
    entry[1] = True
    return obj


def robot_piece(piece, arrays, materials):
    """A robot geom's mesh in its own frame, in one material per colour."""
    index = piece["robot"]
    mesh = bpy.data.meshes.new(f"robot{index}")
    mesh.from_pydata(arrays[f"v{index}"].tolist(), [], arrays[f"f{index}"].tolist())
    mesh.shade_smooth()
    mesh.set_sharp_from_angle(angle=radians(30.0))
    rgba = tuple(piece["rgba"])
    if rgba not in materials:
        material = materials[rgba] = bpy.data.materials.new(f"robot{len(materials)}")
        material.use_nodes = True
        shader = material.node_tree.nodes["Principled BSDF"]
        # MuJoCo colours are display (sRGB) values; Cycles shades in linear light.
        shader.inputs["Base Color"].default_value = (*Color(rgba[:3]).from_srgb_to_scene_linear(), 1.0)
        shader.inputs["Alpha"].default_value = rgba[3]
        shader.inputs["Roughness"].default_value = ROBOT_ROUGHNESS
    mesh.materials.append(materials[rgba])
    return bpy.data.objects.new(mesh.name, mesh)


def make_camera(job):
    """One camera serves every view, aimed at each in turn and made the scene's camera once: Cycles keeps every mesh's
    BVH when the camera moves, and rebuilds them all whenever `scene.camera` is assigned, even the same object again."""
    scene = bpy.context.scene
    scene.render.resolution_x, scene.render.resolution_y = job["width"], job["height"]
    scene.render.resolution_percentage = round(100 * job["scale"])
    lens = bpy.data.cameras.new("camera")
    lens.sensor_fit = "VERTICAL"
    lens.clip_start = job["near"]
    camera = bpy.data.objects.new("camera", lens)
    scene.collection.objects.link(camera)
    scene.camera = camera
    return camera


def aim(camera, view):
    """Stand `camera` at a `cameras.json` entry: it looks down its -z with +y up, like MuJoCo's."""
    back = -Vector(view["forward"]).normalized()
    side = Vector(view["up"]).cross(back).normalized()
    turn = Matrix((side, back.cross(side), back)).transposed()
    camera.matrix_world = Matrix.Translation(view["position"]) @ turn.to_4x4()
    camera.data.angle_y = radians(view["fovy"])


def main():
    work, samples = Path(sys.argv[-2]), int(sys.argv[-1])
    job = json.loads((work / "job.json").read_text())
    arrays = np.load(work / "poses.npz")
    bpy.ops.wm.read_factory_settings(use_empty=True)
    cycles(samples)
    scene = bpy.context.scene
    appended, materials = {}, {}
    for piece, pose in zip(job["pieces"], arrays["poses"], strict=True):
        obj = asset_piece(piece, appended) if "blend" in piece else robot_piece(piece, arrays, materials)
        if obj.name not in scene.collection.objects:
            scene.collection.objects.link(obj)
        obj.matrix_world = Matrix(pose.tolist())
    camera = make_camera(job)
    for name, view in job["views"].items():
        aim(camera, view)
        scene.render.filepath = str(work / f"0000_{name}.png")
        bpy.ops.render.render(write_still=True)


if __name__ == "__main__":
    main()

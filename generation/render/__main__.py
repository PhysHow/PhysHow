"""Inspect the initial scene or first recorded frame with Blender Cycles."""

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

import h5py
import mujoco
import numpy as np
import trimesh

from generation import BLENDER
from physhow import constants
from physhow.env import Env
from physhow.sim.cameras import VIDEO_HEIGHT, VIEW_WIDTH
from physhow.sim.render import Renderer
from physhow.sim.world import World

SAMPLES = 32  # Cycles samples per pixel by default
SIDES = 48  # edges round a drawn cylinder
G = mujoco.mjtGeom
# A geom's rgba other than MuJoCo's default overrides its material's.
DEFAULT_RGBA = np.array([0.5, 0.5, 0.5, 1.0], np.float32)
# Each primitive's surface from its `size`, in its geom frame.
PRIMITIVES = {
    G.mjGEOM_BOX: lambda size: trimesh.creation.box(extents=2.0 * size),
    G.mjGEOM_SPHERE: lambda size: trimesh.creation.icosphere(radius=size[0]),
    G.mjGEOM_CAPSULE: lambda size: trimesh.creation.capsule(height=2.0 * size[1], radius=size[0]),
    G.mjGEOM_CYLINDER: lambda size: trimesh.creation.cylinder(radius=size[0], height=2.0 * size[1], sections=SIDES),
    G.mjGEOM_ELLIPSOID: lambda size: trimesh.creation.icosphere().apply_scale(size),
}


def matrix(pos, mat):
    """A 4x4 pose from a position and a flat 3x3 rotation."""
    pose = np.eye(4)
    pose[:3, :3], pose[:3, 3] = np.reshape(mat, (3, 3)), pos
    return pose


def robot_geoms(world):
    """The robot's drawn geoms: `[(geom, vertices, triangles, rgba)]`, vertices in the geom frame."""
    model, found = world.model, []
    for geom in range(model.ngeom):
        if model.geom_bodyid[geom] not in world.robot.bodies or model.geom_group[geom] != constants.VISUAL_GROUP:
            continue
        rgba, material = model.geom_rgba[geom], model.geom_matid[geom]
        if material >= 0:
            assert (model.mat_texid[material] < 0).all(), f"{model.geom(geom).name}: Cycles draws no texture"
            if (rgba == DEFAULT_RGBA).all():
                rgba = model.mat_rgba[material]
        kind = G(model.geom_type[geom])
        if kind == G.mjGEOM_MESH:
            mesh = model.geom_dataid[geom]
            vert, face = model.mesh_vertadr[mesh], model.mesh_faceadr[mesh]
            vertices = model.mesh_vert[vert:vert + model.mesh_vertnum[mesh]]
            triangles = model.mesh_face[face:face + model.mesh_facenum[mesh]]
        else:
            shape = PRIMITIVES[kind](model.geom_size[geom])
            vertices, triangles = shape.vertices, shape.faces
        found.append((geom, vertices, triangles, rgba.tolist()))
    return found


def prepare(env, out, scene, work, scale):
    """Export one pose and the two inspection cameras for Cycles."""
    world = World(out / "scene.json", env.physics)
    model, data = world.model, world.data
    if not scene:
        with h5py.File(out / "episode.hdf5") as episode:
            data.qpos[:] = episode["data/demo_0/obs/qpos"][0]
    world.forward()
    world.robot.dress(data)
    cameras = out / "cameras.json"
    if cameras.is_file():
        recorded = json.loads(cameras.read_text())
        views = {name: frames[0] for name, frames in recorded["views"].items()}
        width, height = recorded["width"], recorded["height"]
    else:
        renderer = Renderer(world)
        try:
            views = renderer.views.at(0)
        finally:
            renderer.close()
        width, height = VIEW_WIDTH, VIDEO_HEIGHT

    pieces, bodies = [], []
    for obj in world.objects.values():
        for link, info in obj.link_info.items():
            body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, obj.links[link])
            for visual in info["visual"]:
                pieces.append({"blend": str(obj.asset_dir / "model.blend"), "object": visual["object"]})
                bodies.append(body)
    robot = robot_geoms(world)
    arrays = {}
    for index, (geom, vertices, triangles, rgba) in enumerate(robot):
        pieces.append({"robot": index, "rgba": rgba})
        arrays[f"v{index}"], arrays[f"f{index}"] = vertices, triangles

    poses = [matrix(data.xpos[b], data.xmat[b]) for b in bodies]
    poses.extend(matrix(data.geom_xpos[g], data.geom_xmat[g]) for g, *_ in robot)
    np.savez(work / "poses.npz", poses=poses, **arrays)
    job = {"pieces": pieces, "views": views, "width": width, "height": height,
           "near": constants.CAMERA_NEAR, "scale": scale}
    (work / "job.json").write_text(json.dumps(job))


def render(path, seed, scene, samples=SAMPLES, scale=1.0, target=None):
    env = Env(path)
    out = env.results / str(seed)
    target = out if target is None else Path(target)
    with tempfile.TemporaryDirectory() as work:
        work = Path(work)
        prepare(env, out, scene, work, scale)
        command = [BLENDER, "--background", "--factory-startup", "--python-exit-code", "1",
                   "--python", str(Path(__file__).with_name("studio.py")), "--", str(work), str(samples)]
        subprocess.run(command, check=True)
        pictures = target / ("scene" if scene else "stills")
        pictures.mkdir(parents=True, exist_ok=True)
        for view in ("wide", "detail"):
            shutil.move(work / f"0000_{view}.png", pictures / f"0000_{view}.png")
        print(pictures)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("env", help="environment directory envs/<name>")
    parser.add_argument("--seed", type=int, default=0, help="the seed whose results/<seed>/ is rendered")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--stills", action="store_true", help="only the first frame")
    mode.add_argument("--scene", action="store_true", help="only the seed's scene instance, no run")
    parser.add_argument("--samples", type=int, default=SAMPLES, help=f"Cycles samples per pixel, {SAMPLES} by default")
    parser.add_argument("--scale", type=float, default=1.0, help="picture size, times the cameras' own")
    parser.add_argument("--out", help="directory written in place of results/<seed>/")
    args = parser.parse_args()
    render(args.env, args.seed, args.scene, args.samples, args.scale, args.out)


if __name__ == "__main__":
    main()

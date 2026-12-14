"""`python -m generation.inspect <asset dir> [--reference <png>] [--out DIR]`: the numbers and images
of one built asset on its own.  Prints its box, masses, V1, each joint's range, direction of
travel and contacts over its travel, and the contacts of each pair of joints; writes `sheet.png`
(the reference sheet's four views, Cycles), `joints.png` (each joint at its range ends, Cycles)
and, with `--reference`, `compare.png` (the reference beside the sheet)."""

import argparse
import itertools
import json
from pathlib import Path
import subprocess
import tempfile
import time

import mujoco
import numpy as np
from PIL import Image, ImageDraw

from generation import BLENDER
from generation.asset_check import v1
from physhow import constants
from physhow.sim.objects import Object, exceeds
from physhow.sim.physics import physics_spec
from physhow.sim.state import geom_points

NAME = "asset"  # the object's name in the model; printed body and joint names drop it
# The asset's front faces -y and its right +x; up is +z.
FRONT, RIGHT, UP = np.array([0.0, -1.0, 0.0]), np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0])
SIDES = {"front": FRONT, "back": -FRONT, "right": RIGHT, "left": -RIGHT, "up": UP, "down": -UP}
# The sheet's panels in reading order: name, azimuth from the front towards the right and
# elevation, degrees.
VIEWS = (("three_quarter", 45.0, 25.0), ("front", 0.0, 0.0), ("right", 90.0, 0.0), ("back", 180.0, 0.0))
FOVY = 10.0  # vertical field of view of every camera, degrees: a long lens
FILL = 0.78  # share of a panel the object's widest view fills
PANEL = 768  # sheet panel side, px
JOINT_PANEL = 480  # joints.png panel side, px
SAMPLES = 32  # Cycles samples per pixel of the sheet
SWEEP = 9  # samples over one joint's range
GRID = 5  # samples per joint over a pair's ranges
STEP = 1e-3  # finite step for the direction of travel, rad or m


def load(asset_dir, fixed=True):
    """The asset alone at the origin, in the scene's physics options: `(obj, model, data)`."""
    spec = physics_spec()
    obj = Object(NAME, asset_dir, fixed)
    obj.build(spec, [0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0])
    model = spec.compile()
    data = mujoco.MjData(model)
    obj.bind(model)
    mujoco.mj_forward(model, data)
    return obj, model, data


def part(model, body):
    return model.body(body).name.removeprefix(f"{NAME}/")


def visual_points(model, data):
    """Every visual mesh vertex in the world."""
    return np.concatenate([geom_points(model, data, geom) for geom in range(model.ngeom)
                           if model.geom_group[geom] == constants.VISUAL_GROUP])


def travel(obj, joint):
    """The values a joint is swept over: its range, or one turn for an endless hinge."""
    info = obj.joint_info[joint]
    if info["range"] is not None:
        return tuple(info["range"])
    assert info["type"] == "revolute", f"{joint}: a slide without a range"
    return (-np.pi, np.pi)


def pose(obj, model, data, values):
    """Forward the asset with `values` `{joint: value}` and every other joint at rest."""
    data.qpos[:] = model.qpos0
    for joint, value in values.items():
        obj.set_joint_values(data.qpos, joint, value)
    mujoco.mj_forward(model, data)


def penetrations(model, data):
    """`{(part, part): depth, m}` of the contacts overlapping by more than GEOM_TOL, as V2 counts them."""
    found = {}
    for contact in data.contact[:data.ncon]:
        if exceeds(model, -contact.dist, constants.GEOM_TOL):
            pair = tuple(sorted(part(model, model.geom_bodyid[g]) for g in contact.geom))
            found[pair] = max(found.get(pair, 0.0), -contact.dist)
    return found


def said(found):
    return ", ".join(f"{a} × {b} {1000 * depth:.2f} mm" for (a, b), depth in sorted(found.items())) or "none"


def side(direction):
    """The asset side `direction` points to most."""
    return max(SIDES, key=lambda name: SIDES[name] @ direction)


def report_joints(obj, model, data, unit):
    """Each joint's range, direction of travel and contacts over its travel; each pair's contacts."""
    leaders = [joint for joint, info in obj.joint_info.items() if not info.get("mimic")]
    for joint, info in obj.joint_info.items():
        mimic = info.get("mimic")
        print(f"{joint}: {info['type']}, range {info['range'] and [round(v, 4) for v in info['range']]} {unit[joint]}"
              + (f", follows {mimic['joint']} × {mimic['multiplier']:g} + {mimic['offset']:g}" if mimic else ""))
        body = model.body(obj.links[obj.info["joints"][joint]["child"]]).id
        pose(obj, model, data, {})
        rest = data.xipos[body].copy()
        pose(obj, model, data, {joint: STEP})
        moved = (data.xipos[body] - rest) / STEP
        speed = np.linalg.norm(moved)
        if speed < 1e-6:
            print(f"  + turns about its axis {np.round(info['axis'], 3).tolist()} through its centre of mass")
        else:
            direction = moved / speed
            print(f"  + moves the part's centre of mass towards {np.round(direction, 3).tolist()} ({side(direction)})")
        if mimic:
            continue
        for value in np.linspace(*travel(obj, joint), SWEEP):
            pose(obj, model, data, {joint: value})
            print(f"  {value:+.4f}: {said(penetrations(model, data))}")
    for one, two in itertools.combinations(leaders, 2):
        lines = []
        for a, b in itertools.product(np.linspace(*travel(obj, one), GRID), np.linspace(*travel(obj, two), GRID)):
            pose(obj, model, data, {one: a, two: b})
            found = penetrations(model, data)
            if found:
                lines.append(f"  {one} {a:+.4f}, {two} {b:+.4f}: {said(found)}")
        print(f"{one} × {two}: {len(lines)} of {GRID * GRID} poses with contact")
        for line in lines:
            print(line)


def camera(centre, azimuth, elevation, distance):
    """`{position, forward, up, fovy, lookat}` of a camera `distance` from `centre`, `azimuth` degrees
    from the front towards the right and `elevation` degrees above it."""
    a, e = np.radians(azimuth), np.radians(elevation)
    back = np.cos(e) * (np.cos(a) * FRONT + np.sin(a) * RIGHT) + np.sin(e) * UP
    forward = -back
    right = np.cross(forward, UP)
    right /= np.linalg.norm(right)
    return {"position": (centre + distance * back).tolist(), "forward": forward.tolist(),
            "up": np.cross(right, forward).tolist(), "fovy": FOVY, "lookat": centre.tolist()}


def fitted(points, centre, angles):
    """One distance from `centre` at which `points` fill at most FILL of a square panel from every
    `(azimuth, elevation)`."""
    tan = FILL * np.tan(np.radians(FOVY) / 2.0)
    offsets, distance = points - centre, 0.0
    for azimuth, elevation in angles:
        view = camera(centre, azimuth, elevation, 1.0)
        forward, up = np.array(view["forward"]), np.array(view["up"])
        lateral = np.maximum(np.abs(offsets @ np.cross(forward, up)), np.abs(offsets @ up))
        distance = max(distance, np.max(lateral / tan - offsets @ forward))
    return distance


def pieces(obj, model):
    """`(pieces, bodies)`: each visual object of `model.blend` and the body it rides on."""
    found = [({"blend": str(obj.asset_dir / "model.blend"), "object": visual["object"]}, model.body(obj.links[link]).id)
             for link, info in obj.link_info.items() for visual in info["visual"]]
    return [piece for piece, _ in found], [body for _, body in found]


def placed(data, bodies):
    """Each body's world pose, 4x4."""
    return [np.block([[data.xmat[body].reshape(3, 3), data.xpos[body][:, None]], [np.zeros(3), 1.0]]).tolist()
            for body in bodies]


def blender(drawn, shots, size, samples):
    """Render `shots` `{name: {view, poses}}` of the pieces `drawn` with Cycles through
    `render/sheet.py`; returns `{name: RGBA image}`."""
    with tempfile.TemporaryDirectory() as work:
        work = Path(work)
        (work / "job.json").write_text(json.dumps({"pieces": drawn, "shots": shots, "size": size,
                                                    "samples": samples, "near": constants.CAMERA_NEAR}))
        command = [BLENDER, "--background", "--factory-startup", "--python-exit-code", "1",
                   "--python", str(Path(__file__).with_name("render") / "sheet.py"), "--", str(work)]
        done = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        assert done.returncode == 0, "Blender failed:\n" + "\n".join(done.stdout.splitlines()[-60:])
        return {name: Image.open(work / f"{name}.png").convert("RGBA") for name in shots}


def sheet(obj, model, data, out, samples):
    """Render the four views at rest with Cycles into `out/sheet.png`; returns the cameras."""
    pose(obj, model, data, {})
    points = visual_points(model, data)
    centre = (points.min(axis=0) + points.max(axis=0)) / 2.0
    distance = fitted(points, centre, [(a, e) for _, a, e in VIEWS])
    views = {name: camera(centre, a, e, distance) for name, a, e in VIEWS}
    drawn, bodies = pieces(obj, model)
    rest = placed(data, bodies)
    panels = blender(drawn, {name: {"view": view, "poses": rest} for name, view in views.items()}, PANEL, samples)
    image = Image.new("RGB", (2 * PANEL, 2 * PANEL), "white")
    for index, (name, _, _) in enumerate(VIEWS):
        image.paste(panels[name], (index % 2 * PANEL, index // 2 * PANEL), panels[name])
    image.save(out / "sheet.png")
    return views


def joints(obj, model, data, out, samples):
    """Each leader joint at its range ends, one row each, min left and max right, from the sheet's
    three-quarter view at one scale with Cycles into `out/joints.png`; returns the camera."""
    _, azimuth, elevation = VIEWS[0]
    leaders = [joint for joint, info in obj.joint_info.items() if not info.get("mimic")]
    if not leaders:
        return {}
    drawn, bodies = pieces(obj, model)
    shots, labels, points = {}, {}, []
    for row, joint in enumerate(leaders):
        for column, value in enumerate(travel(obj, joint)):
            pose(obj, model, data, {joint: value})
            points.append(visual_points(model, data))
            shots[f"{row}_{column}"] = {"poses": placed(data, bodies)}
            labels[f"{row}_{column}"] = f"{joint} {value:+.4f}"
    pose(obj, model, data, {})
    points = np.concatenate(points)
    centre = (points.min(axis=0) + points.max(axis=0)) / 2.0
    view = camera(centre, azimuth, elevation, fitted(points, centre, [(azimuth, elevation)]))
    for shot in shots.values():
        shot["view"] = view
    panels = blender(drawn, shots, JOINT_PANEL, samples)
    image = Image.new("RGB", (2 * JOINT_PANEL, len(leaders) * JOINT_PANEL), "white")
    draw = ImageDraw.Draw(image)
    for name, panel in panels.items():
        row, column = map(int, name.split("_"))
        image.paste(panel, (column * JOINT_PANEL, row * JOINT_PANEL), panel)
        draw.text((column * JOINT_PANEL + 8, row * JOINT_PANEL + 8), labels[name], fill="black")
    image.save(out / "joints.png")
    return {"three_quarter": view}


def compare(reference, out):
    """The reference sheet and `sheet.png` side by side at the same height into `out/compare.png`."""
    ours = Image.open(out / "sheet.png").convert("RGB")
    theirs = Image.open(reference).convert("RGB")
    theirs = theirs.resize((round(theirs.width * ours.height / theirs.height), ours.height), Image.LANCZOS)
    image = Image.new("RGB", (theirs.width + ours.width, ours.height), "white")
    image.paste(theirs, (0, 0))
    image.paste(ours, (theirs.width, 0))
    image.save(out / "compare.png")


def inspect(asset_dir, reference=None, out=None, samples=SAMPLES):
    asset_dir = Path(asset_dir).resolve()
    out = Path(out or f"/tmp/inspect/{asset_dir.name}")
    out.mkdir(parents=True, exist_ok=True)
    obj, model, data = load(asset_dir)
    unit = {joint: "rad" if info["type"] == "revolute" else "m" for joint, info in obj.joint_info.items()}
    clock = time.perf_counter()

    def timed(title):
        nonlocal clock
        now = time.perf_counter()
        print(f"({now - clock:.1f} s)\n\n{title}" if title else f"({now - clock:.1f} s)", flush=True)
        clock = now

    print(f"{asset_dir}\n\nbox at rest, visuals")
    points = visual_points(model, data)
    low, high = points.min(axis=0), points.max(axis=0)
    print(f"  low {np.round(low, 4).tolist()}, high {np.round(high, 4).tolist()}, size {np.round(high - low, 4).tolist()} m")
    print("\nmass")
    for link in obj.link_info:
        print(f"  {link}: {model.body_mass[model.body(obj.links[link]).id]:.4f} kg")
    print(f"  total: {model.body_mass.sum():.4f} kg")
    timed("V1")
    result = v1(asset_dir)
    print(f"  {'ok' if result['ok'] else 'FAIL'}: visible->collision {result['visible_to_collision_mm']:.3f} mm, "
          f"collision->visual {result['collision_to_visual_mm']:.3f} mm")
    for line in result["lines"]:
        print("  " + line)
    timed("joints: range, + travel at rest, penetrations with the other joints at rest")
    report_joints(obj, model, data, unit)
    timed("images")
    cameras = {"sheet " + name: view for name, view in sheet(obj, model, data, out, samples).items()}
    print(f"  {out / 'sheet.png'}", end=" ")
    timed(None)
    cameras |= {"joints " + name: view for name, view in joints(obj, model, data, out, samples).items()}
    if len(cameras) > len(VIEWS):
        print(f"  {out / 'joints.png'}", end=" ")
        timed(None)
    if reference:
        compare(reference, out)
        print(f"  {out / 'compare.png'}")
    print("\ncameras: position -> look-at, m")
    for name, view in cameras.items():
        print(f"  {name}: {np.round(view['position'], 4).tolist()} -> {np.round(view['lookat'], 4).tolist()}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("asset", help="a built asset directory")
    parser.add_argument("--reference", help="the reference sheet png, for compare.png")
    parser.add_argument("--out", help="output directory (default /tmp/inspect/<asset name>)")
    parser.add_argument("--samples", type=int, default=SAMPLES)
    args = parser.parse_args()
    inspect(args.asset, args.reference, args.out, args.samples)


if __name__ == "__main__":
    main()

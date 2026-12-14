"""The robot as a policy meets it: its own state and its cameras, nothing of the scene.

The tool's orientation is two world-frame unit vectors, `approach` (where the fingers point)
and `jaw` (the direction they close along); the base's joints are `COORDINATES`, slides in
metres and hinges in degrees.
"""

import mujoco
import numpy as np

from physhow.robot.model import CHASSIS, GROUPS, PREFIX
from physhow.robot.sensors import CAMERAS as SENSORS
from physhow.sim.render import camera_options, render_rgb

CAMERAS = {key.removesuffix("_camera"): key for key in SENSORS}

# Per joint kind: the unit a policy uses, and the conversions from and to the configuration.
UNITS = {"slide": ("m", float, float), "hinge": ("deg", np.degrees, np.radians)}
# The base's joints as a policy names them, `{key: (dof, configuration index)}`.
COORDINATES = dict(zip(["base_" + dof.name for dof in CHASSIS.drive] + [CHASSIS.lift.name],
                       zip(CHASSIS.dofs, np.concatenate([GROUPS["drive"], GROUPS["posture"]]))))


def reading(dof, value):
    """A configuration entry of the base joint `dof` in the units a policy reads it in."""
    return float(UNITS[dof.kind][1](value))


def commanded(dof, value):
    """A policy's value for the base joint `dof` as its configuration entry."""
    return float(UNITS[dof.kind][2](value))


def tool_frame(world):
    """The tool's world position and its approach and jaw axes."""
    robot, data = world.robot, world.data
    rot = data.site_xmat[robot.site].reshape(3, 3)
    return np.array(data.site_xpos[robot.site]), rot[:, 2].copy(), rot[:, 1].copy()


def proprioception(world):
    """The robot's own state, as the policy reads it."""
    robot = world.robot
    pos, approach, jaw = tool_frame(world)
    q = robot.q()
    base = {key: reading(dof, q[index]) for key, (dof, index) in COORDINATES.items()}
    return {"tool": {"x": pos[0], "y": pos[1], "z": pos[2],
                     "approach": approach.tolist(), "jaw": jaw.tolist()},
            "base": base,
            "arm_joints_rad": q[robot.groups["arm"]].tolist(),
            "gripper": {"width_m": robot.width(),
                        "force_n": abs(robot.squeeze())},
            "hand_force_n": robot.wrench()[:3].tolist()}


class Cameras:
    """The robot's cameras shown to a policy, `{its name: model camera}`, rendered in colour
    at each camera's own resolution."""

    def __init__(self, world):
        self.world = world
        self.names = {name: PREFIX + key for name, key in CAMERAS.items()}
        self.renderers = {}
        for camera in self.names:
            width, height = self.size(camera)
            if (width, height) not in self.renderers:
                self.renderers[width, height] = mujoco.Renderer(world.model, height=height, width=width)
        self.options = camera_options()

    def size(self, camera):
        """The camera's picture width and height, pixels."""
        index = mujoco.mj_name2id(self.world.model, mujoco.mjtObj.mjOBJ_CAMERA, self.names[camera])
        return tuple(int(n) for n in self.world.model.cam_resolution[index])

    def rgb(self, camera):
        renderer = self.renderers[self.size(camera)]
        return render_rgb(self.world, renderer, self.names[camera], self.options)

    def close(self):
        for renderer in self.renderers.values():
            renderer.close()

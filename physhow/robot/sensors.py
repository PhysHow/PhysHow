"""The robot's own cameras: a head camera above the mast looking ahead, and a wrist camera on
the hand aimed between the fingertips.  A camera sits on a robot body at a pose in its frame,
looking down its -z with +y up."""

from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation


@dataclass(frozen=True, eq=False)
class Camera:
    body: str
    pos: np.ndarray
    quat: np.ndarray
    fovy: float                   # degrees
    resolution: tuple[int, int]   # width, height, pixels


def looking(forward, right):
    """The orientation of a camera looking along `forward` with `right` to its right."""
    z = -np.asarray(forward, float) / np.linalg.norm(forward)
    x = np.asarray(right, float) - (np.asarray(right, float) @ z) * z
    x = x / np.linalg.norm(x)
    return Rotation.from_matrix(np.stack([x, np.cross(z, x), z], axis=1)).as_quat(scalar_first=True)


RESOLUTION = (640, 480)
HEAD_POS = np.array([-0.2, 0.0, 1.15])
HEAD_PITCH = np.radians(45.0)
WRIST_POS = np.array([0.07, 0.0, 0.03])
WRIST_AIM = np.array([0.0, 0.0, 0.16])

CAMERAS = {
    "head_camera": Camera("mast", HEAD_POS, looking([np.cos(HEAD_PITCH), 0.0, -np.sin(HEAD_PITCH)], [0.0, -1.0, 0.0]),
                          70.0, RESOLUTION),
    "wrist_camera": Camera("hand", WRIST_POS, looking(WRIST_AIM - WRIST_POS, [0.0, 1.0, 0.0]), 75.0, RESOLUTION),
}

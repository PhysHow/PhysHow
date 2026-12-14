"""Geometry for demonstration scripts: poses, IK, collision checks, planning and timing; nothing
here moves the robot.  A pose is `(pos, quat)` in the world, quaternion wxyz; `q` is the whole
configuration (`robot.names`); a row is one control frame's target for `robot.move`."""

import numpy as np

from physhow.geom.motion import drive_path, joint_path, time_parametrise
from physhow.robot.model import ARM
from physhow.transforms import mat_to_quat, pose_between, pose_mul, quat_conj, quat_mul, quat_to_mat


def hand(approach, jaw):
    """The tool orientation pointing along `approach` (+z) and closing along `jaw` (+y,
    squared to `approach`)."""
    z = np.asarray(approach, float) / np.linalg.norm(approach)
    y = np.asarray(jaw, float) - (np.asarray(jaw, float) @ z) * z
    y = y / np.linalg.norm(y)
    return mat_to_quat(np.stack([np.cross(y, z), y, z], axis=1))


def swing(anchor, axis, angle, pose):
    """`pose` turned by `angle`, rad, right-handed about `axis` through `anchor`."""
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    turn = np.concatenate([[np.cos(angle / 2.0)], np.sin(angle / 2.0) * axis])
    pos, quat = pose
    return (np.asarray(anchor, float) + quat_to_mat(turn) @ (np.asarray(pos, float) - anchor),
            quat_mul(turn, np.asarray(quat, float)))


def line(a, b, n):
    """`n` poses evenly from `a` to `b` inclusive, turning the shortest way."""
    (pos0, quat0), (pos1, quat1) = ((np.asarray(pos, float), np.asarray(quat, float)) for pos, quat in (a, b))
    relative = quat_mul(quat_conj(quat0), quat1)
    if relative[0] < 0.0:
        relative = -relative
    angle = 2.0 * np.arctan2(np.linalg.norm(relative[1:]), relative[0])
    axis = relative[1:] / max(np.linalg.norm(relative[1:]), 1e-12)
    poses = []
    for fraction in np.linspace(0.0, 1.0, n):
        half = fraction * angle / 2.0
        poses.append((pos0 + fraction * (pos1 - pos0),
                      quat_mul(quat0, np.concatenate([[np.cos(half)], np.sin(half) * axis]))))
    return poses


def carry(held_in_tool, target):
    """The tool pose that puts an object gripped at `held_in_tool` (its pose in the tool frame)
    at `target`."""
    return pose_mul(target, pose_between(held_in_tool, (np.zeros(3), np.array([1.0, 0.0, 0.0, 0.0]))))


def ik(robot, pose, seed=None, free=None):
    """A configuration putting the tool at `pose`, moving the lift and arm (the entries `free`
    indexes where given) from `seed` (the current configuration where None); None where it does
    not converge.  No collision check."""
    pos, quat = pose
    return robot.ik(np.asarray(pos, float), np.asarray(quat, float), robot.q() if seed is None else seed, free)


def along(robot, poses, seed=None, free=None):
    """`ik` through `poses` in turn, each seeded by the last; None where one fails."""
    path, q = [], robot.q() if seed is None else np.asarray(seed, float)
    for pose in poses:
        q = ik(robot, pose, q, free)
        if q is None:
            return None
        path.append(q)
    return path


def timed(robot, waypoints):
    """Rows from the current command (`robot.target`) through `waypoints`, straight in joint
    space, rest to rest under the joint caps; the start is left out unless it is all."""
    rows = time_parametrise(robot, np.array([robot.target(), *np.atleast_2d(waypoints)]))
    return rows[1:] if len(rows) > 1 else rows


def collides(robot, q, width, held=None):
    """`{(robot or held body, other body): depth}` the robot at `q`, jaw open `width`,
    carrying `held` in its current grip, penetrates; empty where nothing."""
    return robot.collides(np.asarray(q, float), float(width), held)


def plan(robot, q_goal, width, held=None):
    """A collision-free path of configurations from the current one to `q_goal`, jaw open
    `width`, carrying `held` in its current grip, or None.  A base move goes arm home, drive,
    then lift and arm to the goal.  Waypoints only; `timed` makes rows."""
    start, goal = robot.q(), np.asarray(q_goal, float)
    drive, legs = robot.groups["drive"], []
    if not np.allclose(start[drive], goal[drive]):
        folded = start.copy()
        folded[robot.groups["arm"]] = ARM.home
        tuck = joint_path(robot, start, folded, width, held)
        if tuck is None:
            return None
        drive = drive_path(robot, tuck[-1], goal[drive], width, held)
        if drive is None:
            return None
        legs = [tuck, drive]
    transit = joint_path(robot, legs[-1][-1] if legs else start, goal, width, held)
    if transit is None:
        return None
    return [q for q in np.concatenate([*legs, transit])]

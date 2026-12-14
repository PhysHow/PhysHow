"""RRT-Connect paths, checked every PLAN_STEP: a drive moves the chassis `(x, y, yaw)`, a
transit the lift and arm.  `time_parametrise` turns waypoints into control-rate rows."""

import numpy as np
from ompl import base as ob
from ompl import geometric as og
from ompl import util as ou

from physhow.constants import CONTROL_DT, MOTION_TIMEOUT, PLAN_STEP
from physhow.deadline import check_deadline

ou.setLogLevel(ou.LOG_ERROR)


def _path(robot, start, goal, moving, bounds, width, held):
    """Waypoints from `start` to `goal` moving only the entries `moving` within `bounds`,
    clear of collisions (`Robot.collides`), or None."""
    deadline = robot.world.deadline
    grip = robot.grip_pose(held) if held is not None else None

    def free(values):
        q = start.copy()
        q[moving] = values
        return not robot.collides(q, width, held, grip=grip)

    if not free(start[moving]) or not free(goal[moving]):
        return None
    # Every plan restarts OMPL's seed sequence, so its path depends on its inputs alone;
    # OMPL reports the restart as an error, silenced here.
    ou.setLogLevel(ou.LOG_NONE)
    ou.RNG.setSeed(1)
    ou.setLogLevel(ou.LOG_ERROR)
    space = ob.RealVectorStateSpace(len(moving))
    limits = ob.RealVectorBounds(len(moving))
    for axis, (low, high) in enumerate(bounds):
        limits.setLow(axis, float(low))
        limits.setHigh(axis, float(high))
    space.setBounds(limits)
    setup = og.SimpleSetup(space)
    dimension = range(len(moving))
    setup.setStateValidityChecker(lambda state: free(np.array([state[axis] for axis in dimension])))
    setup.getSpaceInformation().setStateValidityCheckingResolution(min(1.0, PLAN_STEP / space.getMaximumExtent()))
    ends = []
    for values in (start[moving], goal[moving]):
        ends.append(space.allocState())
        for axis in dimension:
            ends[-1][axis] = float(values[axis])
    setup.getProblemDefinition().addStartState(ends[0])
    setup.setGoalState(ends[1])
    setup.setPlanner(og.RRTConnect(setup.getSpaceInformation()))
    if setup.solve(min(MOTION_TIMEOUT, check_deadline(deadline))).getStatus() != ob.PlannerStatus.EXACT_SOLUTION:
        return None
    # Shortcutting runs to its own iteration limits, with no clock.
    setup.simplifySolution()
    path = setup.getSolutionPath()
    waypoints = np.tile(start, (path.getStateCount(), 1))
    waypoints[:, moving] = [[path.getState(index)[axis] for axis in dimension] for index in range(path.getStateCount())]
    return waypoints


def joint_path(robot, start, goal, width, held):
    """A collision-free path of the lift and the arm from `start` to `goal` over a still
    chassis, as waypoints, or None."""
    start, goal = np.asarray(start, float), robot.clip(goal)
    moving = np.concatenate([robot.groups["posture"], robot.groups["arm"]])
    # Bounds widened to the start, which may stand past a soft limit.
    bounds = np.column_stack([np.minimum(robot.limits[0][moving], start[moving]),
                              np.maximum(robot.limits[1][moving], start[moving])])
    return _path(robot, start, goal, moving, bounds, width, held)


def drive_path(robot, start, stand, width, held):
    """A collision-free path of the chassis from `start` to the planar pose `stand`, the
    lift and arm held as `start` has them, as waypoints, or None."""
    start, drive = np.asarray(start, float), robot.groups["drive"]
    goal = start.copy()
    goal[drive] = stand
    if np.allclose(start[drive], goal[drive]):
        return np.array([start])
    # The chassis stays within the model's extent; yaw is a plain coordinate, wide enough
    # to turn either way.
    centre, extent = robot.world.model.stat.center, robot.world.model.stat.extent
    yaw = sorted((start[drive][2], goal[drive][2]))
    bounds = [(centre[0] - extent, centre[0] + extent), (centre[1] - extent, centre[1] + extent),
              (yaw[0] - np.pi, yaw[1] + np.pi)]
    return _path(robot, start, goal, drive, bounds, width, held)


def time_parametrise(robot, waypoints) -> np.ndarray:
    """Waypoints resampled to the control rate along one speed profile, from rest to rest,
    under each joint's velocity and acceleration caps; a corner caps the speed by how far
    the direction turns in one control period."""
    waypoints = np.atleast_2d(np.asarray(waypoints, dtype=float))
    steps = np.diff(waypoints, axis=0)
    lengths = np.linalg.norm(steps, axis=1)
    keep = lengths > 1e-9
    if not np.any(keep):
        return waypoints[:1]
    waypoints = np.concatenate([waypoints[:1], waypoints[1:][keep]])
    lengths = lengths[keep]
    direction = steps[keep] / lengths[:, None]
    with np.errstate(divide="ignore"):
        segment_speed = np.min(robot.vel_max / np.abs(direction), axis=1)
        segment_acc = np.min(robot.acc_max / np.abs(direction), axis=1)
        turn = np.abs(np.diff(direction, axis=0))
        corner_speed = np.min(robot.acc_max * CONTROL_DT / turn, axis=1)
    # The speed allowed at every waypoint: rest at both ends, the corner cap between,
    # then what the neighbouring segments can accelerate to and brake from.
    allowed = np.concatenate([[0.0], corner_speed, [0.0]])
    allowed[1:-1] = np.minimum(allowed[1:-1], np.minimum(segment_speed[:-1], segment_speed[1:]))
    for index in range(len(lengths)):
        allowed[index + 1] = min(allowed[index + 1],
                                 np.sqrt(allowed[index] ** 2 + 2.0 * segment_acc[index] * lengths[index]))
    for index in reversed(range(len(lengths))):
        allowed[index] = min(allowed[index],
                             np.sqrt(allowed[index + 1] ** 2 + 2.0 * segment_acc[index] * lengths[index]))
    # Each segment: accelerate from its start speed, cruise at its own cap, brake to its
    # end speed -- a run of constant-acceleration pieces, sampled at the control rate.
    pieces = []  # (time it starts, distance it starts at, speed it starts at, acceleration, duration)
    clock, along = 0.0, 0.0
    for index, length in enumerate(lengths):
        start, end, cruise, acc = allowed[index], allowed[index + 1], segment_speed[index], segment_acc[index]
        peak = min(cruise, np.sqrt((start ** 2 + end ** 2) / 2.0 + acc * length))
        up, down = (peak ** 2 - start ** 2) / (2.0 * acc), (peak ** 2 - end ** 2) / (2.0 * acc)
        # The durations come from the speeds, which are known at both ends of every piece;
        # solving them from the distances takes a root of a difference that rounds negative
        # where a piece brakes almost to rest.
        for run, speed, rate, duration in ((up, start, acc, (peak - start) / acc),
                                           (length - up - down, peak, 0.0, (length - up - down) / peak),
                                           (down, peak, -acc, (peak - end) / acc)):
            if run > 1e-12:
                pieces.append((clock, along, speed, rate, duration))
                clock, along = clock + duration, along + run
    starts = np.array([piece[0] for piece in pieces])
    samples = np.arange(0.0, clock + CONTROL_DT, CONTROL_DT)
    which = np.minimum(np.searchsorted(starts, samples, side="right") - 1, len(pieces) - 1)
    travelled = np.array([pieces[k][1] + pieces[k][2] * tau + 0.5 * pieces[k][3] * tau * tau
                          for k, tau in zip(which, np.minimum(samples - starts[which],
                                                              [pieces[k][4] for k in which]))])
    knots = np.concatenate([[0.0], np.cumsum(lengths)])
    return np.column_stack([np.interp(travelled, knots, waypoints[:, axis])
                            for axis in range(waypoints.shape[1])])

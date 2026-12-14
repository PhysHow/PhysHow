"""The commands an LLM policy drives the robot with: a straight-line move, a planned travel, the
jaw, and a wait.

A move interpolates the tool pose and the base's joints linearly, solves the arm by IK and
times the rows under the speed caps (`physhow.geom.timed`), stretched evenly in time when it
is asked to take longer; nothing plans around the scene.  A travel picks a collision-free goal
configuration and runs the collision-free path `physhow.geom.plan` finds to it.
A move and the jaw return once their own frames have run, the world possibly still moving; a
wait holds the robot and lets time pass.
"""

import numpy as np

from physhow import constants, geom
from physhow.eval.robot import COORDINATES, commanded, tool_frame
from physhow.robot.commands import Rejected
from physhow.robot.model import ARM, HAND
from physhow.transforms import quat_angle

TOOL = ("x", "y", "z", "approach", "jaw")
# Longest motion one command may ask for, s of simulated time.
MOVE_SECONDS_MAX = 10.0
# Tool travel and turn between IK waypoints of a straight line, m and rad.
LINE_STEP = 0.01
LINE_TURN = np.radians(3.0)
# Arm seeds a travel tries for its goal configuration after the current arm and ARM.home, as
# fractions of each joint's range.
TRAVEL_SEEDS = np.random.default_rng(0).random((16, len(ARM.joints)))


def _vector(name, value):
    value = np.asarray(value, float)
    if value.shape != (3,) or not np.all(np.isfinite(value)) or np.linalg.norm(value) < 1e-6:
        raise Rejected(f"{name} must be a non-zero vector of three finite numbers")
    return value / np.linalg.norm(value)


def _number(name, value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value):
        raise Rejected(f"{name} must be a finite number")
    return float(value)


def tool_line(robot, pose, goal, posed):
    """IK waypoints of a straight tool line from `robot.target()` to `pose`; the drive and the
    posture entries `posed` interpolate to `goal`, the rest is solved from the current joint configuration.
    Refused where a waypoint has no solution near the previous one."""
    start = robot.target()
    drive, posed = robot.groups["drive"], np.asarray(posed, int)
    free = np.setdiff1d(np.concatenate([robot.groups["posture"], robot.groups["arm"]]), posed)
    here, there = start[drive], goal[drive]
    begin = robot.fk(start)
    steps = max(1, int(np.ceil(max(np.linalg.norm(pose[0] - begin[0]) / LINE_STEP,
                                   quat_angle(begin[1], pose[1]) / LINE_TURN,
                                   np.linalg.norm(there[:2] - here[:2]) / LINE_STEP,
                                   abs(there[2] - here[2]) / LINE_TURN))))
    waypoints, q = [], start
    for step, (pos, quat) in enumerate(geom.line(begin, pose, steps + 1)[1:], 1):
        fraction = step / steps
        seed = q.copy()
        seed[drive] = start[drive] + fraction * (goal[drive] - start[drive])
        seed[posed] = start[posed] + fraction * (goal[posed] - start[posed])
        q = robot.ik(pos, quat, seed, free=free)
        if q is None:
            raise Rejected("the arm cannot reach the target tool pose from its current joint configuration"
                           " and this base pose" if step == steps else
                           f"the arm cannot follow the straight line from its current joint configuration"
                           f" and this base pose {fraction:.0%} of the way")
        waypoints.append(q)
    return waypoints


def slowed(start, rows, seconds):
    """`rows` from `start` played along the same path over at least `seconds`, the speed scaled
    down evenly; unchanged if they already take that long."""
    count = int(np.ceil(seconds / constants.CONTROL_DT - 1e-9))
    if count <= len(rows):
        return rows
    path = np.vstack([start, rows])
    times = np.arange(len(path)) * constants.CONTROL_DT
    samples = np.arange(1, count + 1) * (len(rows) / count) * constants.CONTROL_DT
    return np.column_stack([np.interp(samples, times, column) for column in path.T])


def _goal(world, targets):
    """What `targets` ask for: the configuration with the base's joints at their targets and the
    rest as now commanded, the posture entries they name, and the tool pose (or None)."""
    robot = world.robot
    base = COORDINATES
    unknown = set(targets) - set(TOOL) - set(base)
    if not targets or unknown:
        raise Rejected(f"targets must name some of {', '.join(TOOL + tuple(base))}"
                       + (f"; unknown: {', '.join(sorted(unknown))}" if unknown else ""))
    drive, posture = robot.groups["drive"], robot.groups["posture"]
    start = robot.target()
    goal = start.copy()
    for key, (dof, entry) in base.items():
        if key in targets:
            value = commanded(dof, _number(key, targets[key]))
            # A hinge without end turns the short way round to its target.
            if dof.kind == "hinge" and dof.range is None:
                value = start[entry] + (value - start[entry] + np.pi) % (2.0 * np.pi) - np.pi
            goal[entry] = value
    # A base joint stops at the ends of its travel.
    moved = np.concatenate([drive, posture])
    goal[moved] = np.clip(goal[moved], robot.limits[0][moved], robot.limits[1][moved])
    # Posture entries the move names go to their targets; the arm and the rest are solved.
    posed = np.array([entry for key, (_, entry) in base.items() if key in targets and entry in posture], dtype=int)
    asked = None
    if any(key in targets for key in TOOL):
        pos0, approach0, jaw0 = tool_frame(world)
        pos1 = np.array([_number(key, targets[key]) if key in targets else pos0[i]
                         for i, key in enumerate("xyz")])
        approach = _vector("approach", targets["approach"]) if "approach" in targets else approach0
        jaw = _vector("jaw", targets["jaw"]) if "jaw" in targets else jaw0
        if abs(approach @ jaw) > 0.999:
            raise Rejected("jaw must not be parallel to approach")
        asked = pos1, geom.hand(approach, jaw)
    return goal, posed, asked


def plan(world, targets, seconds=None):
    """The rows a move runs, over at least `seconds` if given, and the tool pose it was asked
    for (or None)."""
    robot = world.robot
    goal, posed, asked = _goal(world, targets)
    waypoints = [goal] if asked is None else tool_line(robot, asked, goal, posed)
    rows = geom.timed(robot, waypoints)
    if len(rows) * constants.CONTROL_DT > MOVE_SECONDS_MAX:
        raise Rejected(f"this motion takes {len(rows) * constants.CONTROL_DT:.1f} s, more than "
                       f"{MOVE_SECONDS_MAX:.0f} s; split it into shorter moves")
    if seconds is not None:
        rows = slowed(robot.target(), rows, _number("seconds", seconds))
    return rows, asked


def _force(max_force):
    max_force = _number("max_force", max_force)
    limit = ARM.reflex_force
    if not 0.0 < max_force <= limit:
        raise Rejected(f"max_force must lie in (0, {limit:.0f}] N")
    return max_force


def move(world, targets, max_force, seconds=None):
    """Run one move, over at least `seconds` if given (`run`)."""
    max_force = _force(max_force)
    rows, asked = plan(world, targets, seconds)
    return run(world, rows, asked, max_force)


def held(world):
    """The movable object both finger pads touch while the jaw squeezes, or None."""
    robot, model, data = world.robot, world.model, world.data
    if robot.squeeze() >= 0.0:
        return None
    owner = {body: name for name, obj in world.objects.items() if not obj.fixed for body in world.body_ids(name)}
    touched = {pad: set() for pad in robot.pads}
    for contact in data.contact[:data.ncon]:
        if contact.dist < 0.0:
            one, two = model.geom_bodyid[contact.geom]
            for pad, other in ((one, two), (two, one)):
                if pad in touched and other in owner:
                    touched[pad].add(owner[other])
    both = set.intersection(*touched.values())
    if len(both) > 1:
        raise Rejected(f"the jaw holds {len(both)} objects at once; travel carries one")
    return next(iter(both), None)


def travel(world, targets, max_force):
    """Run a collision-free path (`geom.plan`) to the configuration `targets` ask for, carrying
    what the jaw holds (`held`) (`run`).  With a tool pose, the arm's goal is the first
    collision-free IK solution at the commanded base pose, seeded by the current arm, then
    `ARM.home`, then `TRAVEL_SEEDS`."""
    robot = world.robot
    max_force = _force(max_force)
    goal, posed, asked = _goal(world, targets)
    width, carried = robot.width(), held(world)
    if asked is None:
        q = goal
        if geom.collides(robot, q, width, carried):
            raise Rejected("the robot collides with the scene at the target base pose")
    else:
        arm = robot.groups["arm"]
        free = np.setdiff1d(np.concatenate([robot.groups["posture"], arm]), posed)
        low, high = robot.limits[0][arm], robot.limits[1][arm]
        solved = False
        for seed_arm in (goal[arm], ARM.home, *(low + TRAVEL_SEEDS * (high - low))):
            seed = goal.copy()
            seed[arm] = seed_arm
            q = robot.ik(asked[0], asked[1], seed, free=free)
            if q is not None:
                solved = True
                if not geom.collides(robot, q, width, carried):
                    break
        else:
            raise Rejected("every arm configuration found for the target tool pose at this base pose collides with"
                           " the scene" if solved else
                           "no arm configuration puts the tool at the target pose at this base pose")
    path = geom.plan(robot, q, width, carried)
    if path is None:
        raise Rejected("no collision-free path found from the current configuration to the targets")
    return run(world, geom.timed(robot, path), asked, max_force)


def saturated(robot, reports):
    """The joints that pushed at their torque limit in any of `reports` (`Robot.move`), in
    configuration order and named as a policy knows them: the base's `COORDINATES`, then the
    arm's joints."""
    names = dict(zip(robot.names, robot.names))
    names.update({robot.names[entry]: key for key, (_, entry) in COORDINATES.items()})
    hit = {name for report in reports for name in report["saturated"]}
    return [names[name] for name in robot.names if name in hit]


def run(world, rows, asked, max_force):
    """Run `rows` one by one, stopping where the hand force rises more than `max_force` above
    its start or at the collision reflex; why it stopped, the joints that saturated
    (`saturated`) and the tool's error from `asked` (none where None)."""
    robot = world.robot
    baseline, stopped, reports = robot.wrench()[:3], None, []
    for row in rows:
        reports.append(robot.move(row[None]))
        if reports[-1]["stopped"] is not None:
            stopped = {"kind": "collision_reflex", "force_n": reports[-1]["stopped"]["force_n"]}
            break
        rise = float(np.linalg.norm(robot.wrench()[:3] - baseline))
        if rise > max_force:
            reports.append(robot.move(robot.q()[None]))
            stopped = {"kind": "hand_force_limit", "force_n": round(rise, 1)}
            break
    outcome = {"stopped": stopped, "saturated": saturated(robot, reports)}
    if asked is not None:
        pos, quat = robot.fk(robot.q())
        outcome["tool_error"] = {"position_mm": round(1000.0 * float(np.linalg.norm(pos - asked[0])), 1),
                                 "rotation_deg": round(float(np.degrees(quat_angle(quat, asked[1]))), 1)}
    return outcome


def gripper(world, width, force=HAND.grip_force):
    """Open the jaw to `width` m, or close it when `width` is 0, with the servo's force limit
    `force` N until the next jaw command (the grip force at most), holding
    the configuration over the frames the jaw takes to get there (as `Robot.grip` does, without
    its wait for stillness); whether the collision reflex stopped it and the joints that
    saturated (`saturated`)."""
    robot = world.robot
    width, force = _number("width", width), _number("force", force)
    frames = max(round(HAND.seconds(robot.jaw(), width) / constants.CONTROL_DT), 1)
    report = robot.move(np.tile(robot.target(), (frames, 1)), width, force=force)
    stopped = report["stopped"]
    return {"stopped": stopped and {"kind": "collision_reflex", "force_n": stopped["force_n"]},
            "saturated": saturated(robot, [report])}


def wait(world, seconds):
    """Hold the robot for `seconds` of simulated time, or until the world stands still
    (`World.stand_still`); what is left of `seconds` then passes in one frame that skips it
    (the action's `skip`, as `Robot.wait` skips)."""
    seconds = _number("seconds", seconds)
    if seconds <= 0.0:
        raise Rejected("seconds must be positive")
    robot, begun = world.robot, world.frame
    frames = int(np.ceil(seconds / constants.CONTROL_DT - 1e-9))
    if world.stand_still(frames) and world.frame - begun < frames:
        world.step_frame(robot.target(), world.action[robot.nq], robot.grip_force,
                         skip=seconds - (world.frame - begun) * constants.CONTROL_DT, phase="wait")
    return {}

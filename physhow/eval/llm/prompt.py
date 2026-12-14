"""What an LLM policy is told: the robot, the tools and the task.  Every name and number is
read from the declarations the simulation runs on (`physhow.robot.model`, `physhow.robot.sensors`)."""

import numpy as np
from scipy.spatial.transform import Rotation

from physhow.eval.llm.control import MOVE_SECONDS_MAX
from physhow.eval.robot import CAMERAS, COORDINATES, UNITS, reading
from physhow.robot.model import ARM, CHASSIS, HAND, PAYLOAD
from physhow.robot.sensors import CAMERAS as SENSORS


def _listed(names):
    """`a`, `a and b`, `a, b and c`."""
    names = list(names)
    return " and ".join(filter(None, [", ".join(names[:-1]), *names[-1:]]))


def _offset(vector, words):
    """`vector` as distances along its axes, each named by the pair of `words` for its
    positive and negative sense: `0.20 m behind and 1.15 m above`."""
    return _listed(f"{abs(value):.2f} m {positive if value > 0 else negative}"
                   for value, (positive, negative) in zip(vector, words) if round(abs(value), 2))


def _base(unit):
    """The chassis: what the arm stands on, the base's frame, and the shoulder height
    `(metres, what adds to it)`."""
    lift = CHASSIS.lift
    key = lift.name
    mast = (f"the mast's {key}, which ranges over [{reading(lift, lift.range[0]):.2g}, "
            f"{reading(lift, lift.range[1]):.2g}] {unit[key]} (a {key} beyond that stops at the end of its travel)")
    what = (f"bolted on top of a round telescoping mast that rises out of an omnidirectional chassis. The "
            f"chassis is a {2 * CHASSIS.half[0]:.2f} m long, {2 * CHASSIS.half[1]:.2f} m wide box whose centre "
            f"lies {CHASSIS.behind:.2f} m behind the arm's base; the arm's base stands "
            f"{CHASSIS.shoulder:.2f} m above the floor plus {mast}.")
    x, y, yaw = ("base_" + dof.name for dof in CHASSIS.drive)
    frame = (f"{x}, {y} are the point under the arm's base, which {yaw} turns about; {yaw} ({unit[yaw]}, "
             f"counter-clockwise from world +x) is the chassis heading, which is also the arm's forward direction.")
    return what, frame, (CHASSIS.shoulder, f" + {key}")


def _gripper():
    """What the policy is told of the jaw."""
    return [
        f"- The gripper is a parallel-jaw gripper whose two fingers slide straight towards each other. The jaw opens "
        f"to at most {HAND.max_width:.3f} m at {HAND.rate:.2g} m/s. Commanding width 0 closes it and squeezes "
        f"whatever is between the fingers with the commanded force, at most {HAND.grip_force:.0f} N. The finger pads are about "
        f"{HAND.depth * 100:.0f} cm long, so the jaw can take hold of an edge at most that deep. The shut "
        f"fingertips reach {HAND.fingertip_standout * 100:.1f} cm beyond the tool point along approach. The hand "
        f"carries at most {PAYLOAD:.2g} kg. The two fingers are alike: with nothing held, jaw and its opposite "
        f"grip the same way, and the wrist may turn to one when it cannot turn to the other.",
    ]


def _camera(name, camera, body, shoulder):
    """What the policy is told of the camera `camera`, shown to it as `name`."""
    rot = Rotation.from_quat(camera.quat, scalar_first=True).as_matrix()
    # A camera looks down its own -z, image right its +x.
    ahead, right = -rot[:, 2], rot[:, 0]
    width, height = camera.resolution
    focal = height / 2.0 / np.tan(np.radians(camera.fovy) / 2.0)
    optics = (f"{width}x{height} RGB, vertical field of view {camera.fovy:.0f} deg (focal length {focal:.0f} px).")
    if camera.body == HAND.hand:
        # Hand frame: +z along approach, +y along the jaw; `aim` is where the line of sight
        # passes nearest the tool axis.
        tcp = HAND.tcp[0]
        offset = camera.pos - tcp
        along = ahead[2]
        aim = (offset[2] - along * (ahead @ offset)) / (1.0 - along ** 2)
        return (f"- {name}: on the hand, {np.linalg.norm(offset[:2]) * 100:.1f} cm to the side of the tool axis and "
                f"{-offset[2] * 100:.1f} cm behind the tool point, aimed at the point {aim * 100:.0f} cm beyond the "
                f"tool point along approach. Image right is {'the' if right[1] > 0 else 'against the'} jaw "
                f"direction. {optics}")
    # Elsewhere a camera is placed in the arm base's frame: +x forward, +z up.
    turn = np.degrees(np.arctan2(ahead[1], ahead[0]))
    pitch = np.degrees(np.arcsin(-ahead[2]))
    where = _offset(camera.pos, (("ahead of", "behind"), ("left of", "right of"), ("above", "below")))
    floor = f" (so {shoulder[0] + camera.pos[2]:.2f} m{shoulder[1]} above the floor)"
    looking = "the arm's forward direction" + (f" turned {abs(turn):.0f} deg to the {'left' if turn > 0 else 'right'}"
                                               if round(turn) else "")
    return (f"- {name}: on the {camera.body}, {where} the arm's base{floor}, looking along {looking}, pitched "
            f"{pitch:.0f} deg down. {optics}" + (f" It moves with {_listed(body)}." if body else ""))


def system(budget):
    """What the policy driving the robot within `budget` is told."""
    body = COORDINATES
    unit = {key: UNITS[dof.kind][0] for key, (dof, _) in body.items()}
    what, frame, shoulder = _base(unit)
    shown = {name: SENSORS[model] for name, model in CAMERAS.items()}
    first = next(iter(shown))
    speeds = ", ".join([f"{np.max(ARM.vel_max):.2g} rad/s arm joints"]
                       + [f"{reading(dof, dof.vel_max):.2g} {unit[key]}/s {key}" for key, (dof, _) in body.items()])
    targets = f"x, y, z, approach, jaw (the tool pose) and {', '.join(body)} (the body)"
    follow = (" while the body travels linearly to its targets; the arm is solved along the way. If the tool "
              f"pose is named, the arm (and {CHASSIS.lift.name}, unless named) keeps the tool on that line; if it "
              "is not named, the arm keeps its joint angles and the tool rides along with the body.")
    refused = ("The arm follows the line from its current joint configuration; a move it cannot follow from there "
               "and the given base pose is refused and the robot does not move: then move the base, change the pose, "
               "or travel there first.")
    lines = [
        f"You are controlling a simulated mobile manipulator through tools. You only see what its {_listed(shown)} camera{'s' if len(shown) > 1 else ''} see{'' if len(shown) > 1 else 's'} and read what its own sensors report; nothing else about the scene is available.",
        "",
        "ROBOT",
        f"- The {ARM.name} arm ({len(ARM.joints)} joints) is {what}",
        f"- World frame: metres, +z up, the floor at z = 0. {frame}",
        "- The tool point is the point midway between the two fingertips. Its orientation is two world-frame unit vectors: approach, the direction the fingers point (from the hand towards the fingertips), and jaw, the direction the fingers close along. approach = [0, 0, -1] points the fingers straight down.",
        *_gripper(),
        f"- The arm reaches roughly {ARM.reach:.2f} m from its shoulder. Joint speeds are limited ({speeds}); a move runs as fast as they allow unless it is given seconds.",
        f"- Collision reflex: the arm stops where the external force at the tool, estimated from the joint torques, exceeds {ARM.reflex_force:.0f} N. A move goes straight and meets whatever is in its way; a travel plans its path around the scene.",
        "",
        "CAMERAS (returned after every tool call)",
        *(_camera(name, camera, body, shoulder) for name, camera in shown.items()),
        "",
        "STATE (returned after every tool call)",
        "- tool: x, y, z of the tool point and its approach and jaw vectors; "
        f"base: {', '.join(body)}; "
        "arm_joints_rad (read-only); gripper: measured width_m and the gripper motor's force_n; hand_force_n: the external force on the hand as the arm's joint torque sensors read it (a squeeze cancels in it, a push or a held weight does not); remaining budgets.",
        "- outcome of the command: tool_error (how far the tool point ended from the commanded pose), stopped (why a move, travel or gripper command ended early, if it did: hand_force_limit or collision_reflex, with the force) and saturated (the joints that pushed at their torque limit on the way, so may have fallen behind or given way: base coordinates by their names, arm joints as joint1 to joint7 in arm_joints_rad order).",
        "",
        "TOOLS",
        f"- travel(targets, max_force): takes the arm and the body to the targets along a planned path that avoids the scene, for getting somewhere. targets and max_force are as for move. The path is not a straight line: the arm configuration at the targets is chosen for you, and when the body drives the arm folds in first. Whatever the closed jaw holds is carried along. A travel for which no collision-free arm configuration at the targets or no path to it is found is refused, with the reason, and the robot does not move.",
        f"- move(targets, max_force, seconds): one straight-line motion from the current arm configuration, for approaching, contacting and moving held or attached things. targets names any of {targets}; anything not named keeps its current value. The tool point travels a straight line and turns evenly{follow} {refused} max_force (N, default and at most the reflex limit) stops the move as soon as the force on the hand rises that much above what it was when the move began: use it to touch, press or push gently. seconds (optional) makes the move take at least that many simulated seconds along the same path, slower throughout; it cannot make a move faster than the speed limits. At full speed one move may take at most "
        f"{MOVE_SECONDS_MAX:.0f} s; split longer motions.",
        f"- gripper(width, force): open the jaw to width metres, or close it with width 0; the fingers push with at most force N (default and at most {HAND.grip_force:.0f}) until the next gripper command.",
        "- wait(seconds): hold the robot still and let seconds (> 0) of simulated time pass while the world goes on under physics. Once everything has come to rest, what is left of seconds passes at once; use it for processes that take time, such as drying, heating or a timer running out. Time passed at once does not count against the simulated-time budget.",
        "- observe(): the current state and pictures without doing anything.",
        "- give_up(reason): end the episode as a failure. Use it only when you are certain the task cannot be completed.",
        "",
        "EPISODE",
        "- Every command returns as soon as it has been carried out; the world may still be moving then (something settling, a motor running). To let time pass or to see where things come to rest, call wait.",
        "- The environment decides success by itself and ends the episode on its own once the task is done and has stayed done for a moment.",
        f"- Budgets: {budget['calls']} robot tool calls, {budget['sim_seconds']:.0f} s of simulated time. Running out of either ends the episode as a failure. Time does not pass while you think or run code.",
        "- Do the task in as few robot tool calls as you can: the number of calls an episode takes is reported alongside its outcome.",
        "- Call exactly one robot tool at a time and look at its result before deciding the next command.",
        "- Work until the task is done; do not stop to ask for confirmation.",
        "",
        "PICTURES AND CODE",
        "- Every tool result contains camera images; look at every one of them. Each is also a file, "
        f"/observations/<NNN>_<camera>.png, where NNN is the observation number in the state written with three digits (the {first} picture of observation 7 is /observations/007_{first}.png).",
        "- You may run code on the pictures you have received: Python 3 with numpy, opencv-python (cv2), pillow and scipy, for example to segment an image or to locate a point from both cameras with the camera parameters above. /observations is read-only; keep your own files in /scratch, the working directory. Code has no network and cannot drive the robot: only the tool calls above do.",
    ]
    return "\n".join(lines)


def task(instruction):
    return f"TASK: {instruction}\n\nStart by calling observe()."

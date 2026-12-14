"""Check scene initialization (V2) and the idle-robot baseline (V3)."""

import json

import numpy as np

from physhow import constants
from physhow.deadline import BudgetExceeded
from physhow.sim.physics import joint_read
from physhow.sim.state import State
from physhow.sim.stepping import PhysicsViolation, Recorder
from physhow.task.rules import text


def _overlapping(found):
    """`World.overlaps` as text lines."""
    return [f"{one} × {two} {depth * 1000:.3f} mm" for one, two, depth in found]


def v2(world):
    """V2: `{"ok": True}` or `{"ok": False, "stage", "said"}`.  Stage "overlap": initial
    interpenetration, fixed objects' included; "support": a fixed object rests on no chain of
    fixed objects down to the lowest (`World.unsupported`); "initialize" (`World.initialize`):
    the scene does not settle, moves from where it was put, overlaps once settled, or breaks the
    physics."""
    overlaps = _overlapping(world.overlaps() + world.fixed_overlaps() + world.robot_overlaps())
    if overlaps:
        return {"ok": False, "stage": "overlap", "said": overlaps}
    unsupported = world.unsupported()
    if unsupported:
        return {"ok": False, "stage": "support", "said": [f"{name} is not supported" for name in unsupported]}
    try:
        stood, restless, departed, sunk = world.initialize()
        violation = [] if stood or restless else ["does not stand before the deadline"]
    except PhysicsViolation as error:
        stood, restless, departed, sunk, violation = False, (), {}, [], [str(error)]
    if stood and not departed and not sunk:
        return {"ok": True}
    return {"ok": False, "stage": "initialize", "said": violation + [
        f"{name} does not stand" for name in restless] + [
        f"{name} moves {move['slid'] * 1000:.1f} mm {np.degrees(move['turned']):.1f}°"
        + "".join(f", {joint} {drift:+.4f}" for joint, drift in move["joints"].items())
        for name, move in departed.items()] + _overlapping(sunk)}


class _GoalWatch(Recorder):
    """A recorder that reads the task's goal at every frame and keeps the first it holds at."""

    def __init__(self, world, task):
        super().__init__(world)
        self.task, self.state, self.first = task, State(world), None

    def frame(self, qpos=None, time_s=None):
        super().frame(qpos, time_s)
        if self.first is None and self.task.holds(self.task.goal, self.state):
            self.first = len(self.qpos) - 1


def _same(a, b):
    """Whether the internal variables `a` and `b` (as JSON) agree, numbers within VAR_TOL."""
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(_same(a[key], b[key]) for key in a)
    if isinstance(a, list):
        return isinstance(b, list) and len(a) == len(b) and all(map(_same, a, b))
    if isinstance(a, float) or isinstance(b, float):
        return isinstance(a, (int, float)) and isinstance(b, (int, float)) and abs(a - b) <= constants.VAR_TOL
    return a == b


class _ProbeState(State):
    """Override one joint reading while keeping geometry, contacts and other readings fixed."""

    def __init__(self, world):
        super().__init__(world)
        self.reads = set()
        self.override = {}

    def joint(self, *joint):
        name = "/".join(joint)
        self.reads.add(name)
        if name in self.override:
            return self.override[name]
        return super().joint(*joint)


def stop_sensitivity(world, task):
    """Goal and safety atoms whose answer flips just beyond a soft stop. Review these
    against the task: a raw overtravel measurement may be intentional. No physics is stepped."""
    state = _ProbeState(world)
    findings = []
    for atom in task.atoms():
        predicate = task.predicates[atom[0]]
        args = atom[1:]
        state.reads.clear()
        predicate(state, *args)
        for name in sorted(state.reads):
            joint = state.names.joint(name)
            if not world.model.jnt_limited[joint]:
                continue
            low, high = world.model.jnt_range[joint]
            unit, tolerance = joint_read(world.model, joint)
            delta = min(0.1 * tolerance, 0.02 * (high - low))
            for limit, offset in ((low, -delta), (high, delta)):
                state.override[name] = limit
                at_stop = bool(predicate(state, *args))
                state.override[name] = limit + offset
                beyond = bool(predicate(state, *args))
                if at_stop != beyond:
                    findings.append(dict(atom=text(atom), joint=name, limit=float(limit),
                                         offset=float(offset), unit=unit, at_stop=at_stop, beyond=beyond))
            state.override.clear()
    return findings


def v3(world, task, skips):
    """V3 on a freshly opened `world`: hold the robot, reading the goal each frame, one frame per
    entry of `skips` up to the last that skips time, then until everything stands still
    (`World.stand_still`) with `s.vars` unchanged over that same window (numbers within VAR_TOL), or only stands still
    once `len(skips)` frames have run.  `{"ok", "frames", "first"}`, `frames` the frame it
    stopped at, `first` the first frame the goal holds (None if never), plus "error" if the
    physics stopped first."""
    watch = world.recorder = _GoalWatch(world, task)
    watch.phase = "start"
    watch.frame()
    nq, action = world.robot.nq, world.action
    skipped = [index for index, skip in enumerate(skips) if skip]
    window = round(constants.STABLE_SECONDS * constants.CONTROL_FREQ)
    error = None
    try:
        for skip in skips[:skipped[-1] + 1 if skipped else 0]:
            if watch.first is not None:
                break
            world.step_frame(action[:nq], action[nq], action[nq + 1], skip, phase="hold")
        while watch.first is None:
            world.stand_still()
            last = json.loads(watch.vars[-1])
            if len(watch.qpos) > len(skips) or all(_same(json.loads(one), last) for one in watch.vars[-window:]):
                break
    except (PhysicsViolation, BudgetExceeded) as stopped:
        error = f"{type(stopped).__name__}: {stopped}"
    result = {"ok": watch.first is None and error is None, "frames": len(watch.qpos) - 1, "first": watch.first}
    return result if error is None else {**result, "error": error}

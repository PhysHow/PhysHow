"""The robot's commands `move`, `grip`, `wait`.  A row is one control frame's configuration
target; the collision reflex (`World.collision`) stops a move.  Each command reports what the
robot senses."""

import functools
import inspect
import pickle

import numpy as np

from physhow import constants
from physhow.robot.model import HAND
from physhow.transforms import quat_angle


class Rejected(ValueError):
    """A command the robot refused without moving."""


def _grip_force(force):
    force = float(force)
    if not 0.0 < force <= HAND.grip_force:
        raise Rejected(f"force must lie in (0, {HAND.grip_force:g}] N")
    return force


def command(method):
    """A robot command, run through `World.resume` where a run sets it (`physhow.sim.resume`),
    known there by its name and arguments."""
    signature = inspect.signature(method)

    @functools.wraps(method)
    def run(robot, *args, **kwargs):
        resume = robot.world.resume
        if resume is None:
            return method(robot, *args, **kwargs)
        bound = signature.bind(robot, *args, **kwargs)
        bound.apply_defaults()
        asked = pickle.dumps((method.__name__, list(bound.arguments.items())[1:]))
        return resume(asked, lambda: method(robot, *args, **kwargs))
    return run


class Commands:
    """Mixed into `Robot`."""

    @command
    def move(self, rows, widths=None, *, force=None):
        """Run `rows`, `(frames, nq)`, one per control frame, with jaw targets `widths` (one per
        row, one for all, or the current target where None). `force` sets the jaw force limit
        in newtons until changed. None keeps the current limit. If the collision reflex fires,
        the rest is dropped and the robot is held where it stands for one frame."""
        world = self.world
        rows = np.atleast_2d(np.asarray(rows, float))
        if not len(rows) or rows.shape[1] != self.nq or not np.isfinite(rows).all():
            raise Rejected(f"a move is one row or more, each {self.nq} finite joint targets, {', '.join(self.names)}")
        widths = np.broadcast_to(world.action[self.nq] if widths is None else np.asarray(widths, float), len(rows))
        if not ((widths >= 0.0) & (widths <= HAND.max_width)).all():
            raise Rejected(f"a width lies in [0, {HAND.max_width}] m")
        force = self.grip_force if force is None else _grip_force(force)
        strained, stopped = np.zeros(self.nq, bool), None
        for index, (q, width) in enumerate(zip(rows, widths)):
            world.step_frame(q, width, force, phase="move")
            strained |= world.strained
            hit = world.collision()
            if hit is not None:
                stopped = {"frame": index, "force_n": round(hit["force_n"], 1)}
                world.step_frame(self.q(), width, force, phase="reflex")
                strained |= world.strained
                break
        return self._report(strained, stopped, rows[-1])

    @command
    def grip(self, width, force=None):
        """Move the jaw to `width` m (0 shuts and squeezes) with servo force limit `force` N
        (the grip force where None), holding the configuration, then wait for stillness."""
        world = self.world
        width = float(width)
        if not 0.0 <= width <= HAND.max_width:
            raise Rejected(f"width must lie in [0, {HAND.max_width}] m; 0 closes the jaw")
        force = HAND.grip_force if force is None else _grip_force(force)
        target = self.target()
        strained = np.zeros(self.nq, bool)
        for _ in range(max(round(HAND.seconds(self.jaw(), width) / constants.CONTROL_DT), 1)):
            world.step_frame(target, width, force, phase="grip")
            strained |= world.strained
        world.stand_still()
        return {**self._report(strained, None, target), "width_m": round(self.width(), 4),
                "squeeze_n": round(abs(self.squeeze()), 1)}

    @command
    def wait(self, seconds=None):
        """Hold every target until the world stands still; with `seconds`, then run one frame
        that skips that much time (the action's `skip`)."""
        world = self.world
        world.stand_still()
        if seconds:
            world.step_frame(self.target(), world.action[self.nq], self.grip_force,
                             skip=float(seconds), phase="wait")

    def target(self):
        """The configuration target of the last row run."""
        return self.world.action[:self.nq].copy()

    def wrench(self):
        """The external force and torque at the tool (world axes) the arm's joints felt over the
        last control frame, as the collision reflex reads it."""
        return self.world.felt[1].copy()

    def _report(self, strained, stopped, asked):
        """Where the reflex stopped, which joints saturated, the configuration reached, and the
        tool's distance from where `asked` puts it."""
        q = self.q()
        (pos, quat), (goal, turn) = self.fk(q), self.fk(asked)
        return {"stopped": stopped, "saturated": [name for name, hit in zip(self.names, strained) if hit],
                "q": np.round(q, 4).tolist(),
                "tool_error": {"position_mm": round(1000.0 * float(np.linalg.norm(pos - goal)), 1),
                               "rotation_deg": round(float(np.degrees(quat_angle(quat, turn))), 1)}}

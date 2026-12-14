"""Model-independent policy environment backed by the standard evaluation episode."""

import tempfile
from pathlib import Path

import numpy as np

from physhow import constants
from physhow.eval.episode import Episode
from physhow.robot.model import HAND


def make(task_id, *, interface="joint", studio_dir=None, **kwargs):
    """Load a PhysHow-Studio task by ID. Call reset before stepping."""
    if interface != "joint":
        raise ValueError("The Python interface supports interface='joint'. Use the MCP runner for tools.")
    task_id = str(task_id).strip()
    if not task_id or "/" in task_id or "\\" in task_id or task_id in (".", ".."):
        raise ValueError(f"Invalid task_id: {task_id!r}")
    name = f"{int(task_id):03d}" if task_id.isdigit() else task_id
    root = Path(studio_dir) if studio_dir is not None else constants.STUDIO
    return PolicyEnv(root / "envs" / name, **kwargs)


class PolicyEnv:
    """reset/step/close API; absolute joint targets at the simulator's control frequency.

    This is a Python interface, not a gymnasium.Env subclass. Without output_dir,
    the evaluator's temporary files are deleted on reset/close. Instances and their
    rendering contexts must be used on the same thread; use processes for parallelism.
    """

    def __init__(self, env, *, max_steps=18000, sim_seconds=600.0, output_dir=None):
        if isinstance(max_steps, bool) or not isinstance(max_steps, (int, np.integer)) or max_steps <= 0:
            raise ValueError("max_steps must be a positive integer")
        if not np.isfinite(sim_seconds) or sim_seconds <= 0:
            raise ValueError("sim_seconds must be positive and finite")
        self.env = Path(env).resolve()
        if not (self.env / "task.pddl").is_file():
            raise FileNotFoundError(f"Task not found: {self.env}")
        self.max_steps, self.sim_seconds = int(max_steps), float(sim_seconds)
        self.output_dir = None if output_dir is None else Path(output_dir).resolve()
        self._episode = self._temporary = None
        self._steps = 0

    def reset(self, *, seed=0):
        """Start a fresh seeded episode; return (observation, info)."""
        if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or seed < 0:
            raise ValueError("seed must be a nonnegative integer")
        self.close()
        self._steps = 0
        if self.output_dir is None:
            self._temporary = tempfile.TemporaryDirectory(prefix="physhow-policy-")
            out = Path(self._temporary.name)
        else:
            self.output_dir.mkdir(parents=True, exist_ok=True)
            out = Path(tempfile.mkdtemp(prefix=f"{self.env.name}-seed{seed}-", dir=self.output_dir))
        try:
            self._episode = Episode(self.env, out, seed=int(seed), sim_seconds=self.sim_seconds)
            if self._episode.result is not None:
                result = self._episode.result
                raise RuntimeError(f"Episode ended during reset: {result['reason']}: {result['note']}")
            self._seed = int(seed)
            return self._observation(), self._info()
        except BaseException:
            self.close()
            raise

    @property
    def action_spec(self):
        """Joint order, units and limits; available after reset. All arrays are copies."""
        robot = self._active().world.robot
        return {"joint_names": tuple(robot.names),
                "joint_units": ("m", "m", "rad", "m") + ("rad",) * 7,
                "joint_lower": robot.limits[0].copy(), "joint_upper": robot.limits[1].copy(),
                "gripper_width_range": (0.0, HAND.max_width), "control_hz": constants.CONTROL_FREQ}

    def step(self, action):
        """Apply one target row; return (obs, reward, terminated, truncated, info).

        action = {"joint_positions": array(11), "gripper_width": float metres}.
        Invalid actions raise ValueError before advancing physics or spending a step.
        """
        episode = self._active()
        if episode.result is not None:
            raise RuntimeError("Episode has ended; call reset before step")
        if not isinstance(action, dict) or set(action) != {"joint_positions", "gripper_width"}:
            raise ValueError("action must contain exactly joint_positions and gripper_width")
        robot = episode.world.robot
        q = np.asarray(action["joint_positions"], dtype=float)
        width = np.asarray(action["gripper_width"], dtype=float)
        if q.shape != (robot.nq,) or not np.isfinite(q).all():
            raise ValueError(f"joint_positions must contain {robot.nq} finite values")
        if np.any(q < robot.limits[0]) or np.any(q > robot.limits[1]):
            raise ValueError("joint_positions exceed action_spec joint limits")
        if width.shape != () or not np.isfinite(width) or not 0 <= width <= HAND.max_width:
            raise ValueError(f"gripper_width must be a scalar in [0, {HAND.max_width}] metres")
        self._steps += 1
        episode.used["actions"] += 1
        episode.recorder.step = self._steps - 1
        outcome = episode.run(robot.move, q[None, :], float(width))
        if episode.result is None and self._steps >= self.max_steps:
            episode.finish("max_steps")
        result = episode.result
        truncated = result is not None and result["reason"] in {"max_steps", "sim_budget"}
        terminated = result is not None and not truncated
        info = self._info()
        if outcome is not None:
            info["reflex"] = outcome["stopped"]
        return self._observation(), float(info["success"]), terminated, truncated, info

    def _active(self):
        if self._episode is None:
            raise RuntimeError("Call reset before accessing the environment")
        return self._episode

    def _observation(self):
        episode = self._active()
        robot = episode.world.robot
        return {"images": {name: episode.cameras.rgb(name).copy() for name in episode.cameras.names},
                "joint_positions": robot.q().copy(), "joint_targets": robot.target(),
                "gripper_width": float(robot.width()),
                "gripper_target": float(episode.world.action[robot.nq]),
                "hand_force": robot.wrench()[:3].copy()}

    def _info(self):
        episode = self._active()
        result = episode.result or {}
        return {"task_id": self.env.name, "instruction": episode.task.instruction, "seed": self._seed,
                "steps": self._steps, "sim_seconds": episode.sim_seconds(),
                "success": bool(result.get("success", False)), "reason": result.get("reason")}

    def close(self):
        """Release renderers and discard temporary records. Safe to call more than once."""
        try:
            if self._episode is not None:
                try:
                    if self._episode.result is None:
                        self._episode.finish("closed", note="Policy environment closed before termination.")
                finally:
                    self._episode.cameras.close()
        finally:
            self._episode = None
            if self._temporary is not None:
                self._temporary.cleanup()
                self._temporary = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

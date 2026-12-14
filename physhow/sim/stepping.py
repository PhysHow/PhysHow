"""Stepping a world: control frames and their checked physics steps, waiting for stillness,
the collision reflex, and the `Recorder` of every frame and the action it ran on (replaying
the recorded actions reproduces the run)."""

import json
from itertools import count

import mujoco
import numpy as np

from physhow import constants
from physhow.deadline import BudgetExceeded, check_deadline
from physhow.robot.model import ARM, ROBOT
from physhow.sim.physics import free_contacts, joint_read
from physhow.sim.state import seat
from physhow.sim.stillness import Window
from physhow.transforms import mat_to_quat, pose_between, quat_angle, quat_to_mat


# MuJoCo's integration state: time, qpos, qvel, act, ctrl and applied forces, eq_active,
# mocap, plugin state and the solver's warm start.
_INTEGRATION = mujoco.mjtState.mjSTATE_INTEGRATION
# MuJoCo warnings for a state it cannot integrate.
_BAD_WARNINGS = [int(warning) for warning in (mujoco.mjtWarning.mjWARN_BADQPOS, mujoco.mjtWarning.mjWARN_BADQVEL,
                                              mujoco.mjtWarning.mjWARN_BADQACC, mujoco.mjtWarning.mjWARN_BADCTRL)]


class PhysicsViolation(RuntimeError):
    """The physics failed in `phase` at control frame `frame` (-1: at rest) and physics step `substep`."""

    def __init__(self, phase, frame, substep, reports):
        self.phase = phase
        self.frame = frame
        self.reports = tuple(dict(report) for report in reports)
        details = "; ".join(report["message"] for report in self.reports)
        super().__init__(f"{phase} frame {frame} substep {substep}: {details}")


def _centred(pos, quat):
    """The pose `pos, quat` (in a thread follower's frame) moved onto the axis: its origin to the
    axis at the same height, its z turned the shortest way onto the axis (up or down, whichever is
    nearer), its turn about the axis kept."""
    rot = quat_to_mat(quat)
    z = rot[:, 2]
    target = np.array([0.0, 0.0, np.sign(z[2])])
    cross = np.cross(z, target)
    skew = np.array([[0.0, -cross[2], cross[1]], [cross[2], 0.0, -cross[0]], [-cross[1], cross[0], 0.0]])
    swing = np.eye(3) + skew + skew @ skew / (1.0 + z @ target)
    return np.array([0.0, 0.0, pos[2]]), mat_to_quat(swing @ rot)


class Stepping:
    """Mixed into `physhow.sim.world.World`."""

    def step_frame(self, q, width, force, skip=0.0, phase="move"):
        """Run one control frame on the action `(q, width, force, skip)`: configuration target,
        jaw target, grip force limit (N), and `skip` seconds the physics extension advances by
        in one call before the frame (its forces discarded).  The joint reference runs linearly
        from the previous target to `q` over the frame.  The frame is recorded under `phase`;
        this is the only way anything drives the robot."""
        self._skip = float(skip)
        self._target_q = np.array(q, float)
        self._target_width = float(width)
        self.robot.grip_force = float(force)
        if self._skip and self.physics is not None:
            self.state.dt = self._skip
            self.physics.step(self.state, self.forces)
            self.state.dt = self.model.opt.timestep
        self._control_frame(self.recorder, phase, self.frame)
        self._skip = 0.0

    @property
    def frame(self):
        """The control frame index of the current simulation time."""
        return int(np.floor(self.data.time / constants.CONTROL_DT + 0.5 / self.substeps))

    def initialize(self):
        """Run the scene with the robot held until it stands still, within the deadline.
        Returns `(stood, restless, departures, overlaps)`: whether it stood, what broke the last
        stillness window, what moved from where the scene put it, and overlaps once standing.
        Raises (`check_rest`) where a joint stands past its stops or off its coupling."""
        nominal = self.poses()
        try:
            stood, restless, fallen = self._observe("initialize", frozenset(self.objects), record=False)
        except BudgetExceeded:
            stood, restless, fallen = False, (), ()
        if stood:
            self.check_rest("initialize")
        return stood, fallen or restless, self.departures(nominal), self.overlaps()

    def departures(self, nominal):
        """Objects away from `nominal` (`poses`) beyond POSE_TOL_* or a joint tolerance:
        `{name: {"slid": m, "turned": rad, "joints": {joint: drift}}}`."""
        pos, quat, q = nominal
        slid = np.linalg.norm(self.data.xpos[self._root_bodies] - pos, axis=1)
        turned = np.array([quat_angle(was, now) for was, now in zip(quat, self.data.xquat[self._root_bodies])])
        drift = self.data.qpos[self._joint_qadr] - q
        off = np.abs(drift) > self._joint_tol
        found = {}
        for index, name in enumerate(self._object_names):
            joints = {joint.partition("/")[2]: float(value) for joint, value, moved
                      in zip(self._joint_names, drift, off) if moved and joint.partition("/")[0] == name}
            if slid[index] > constants.POSE_TOL_POS or turned[index] > constants.POSE_TOL_ROT or joints:
                found[name] = {"slid": float(slid[index]), "turned": float(turned[index]), "joints": joints}
        return found

    def validation_seconds(self):
        """Bound for a pending physical test and the judge's final stability window."""
        duration = getattr(self.physics, "validation_seconds", None)
        if duration is None:
            return 0.0
        seconds = duration(self.state)
        if seconds or getattr(self.recorder, "held", 0):
            return seconds + constants.STABLE_SECONDS
        return 0.0

    def stand_still(self, frames=None):
        """Hold the robot until everything stands still for STABLE_SECONDS, for at most `frames`
        control frames where given; whether it stood.  Raises where an object falls below
        everything fixed."""
        rested, _, fallen = self._observe("rest", frozenset(self.objects), frames=frames)
        if fallen:
            raise PhysicsViolation("rest", -1, self.substeps, [{
                "kind": "fell", "objects": list(fallen),
                "message": f"{', '.join(fallen)} fell below everything that could bear it"}])
        return rested

    def _observe(self, phase, objects, record=True, frames=None):
        """Step until the robot and `objects` stand still for STABLE_SECONDS (`Window`), one
        falls below everything fixed, or `frames` control frames have run where given.  Returns
        `(stood, what broke the last window, what fell)`."""
        recorder = self.recorder if record else None
        if recorder is not None:
            recorder.phase = phase
        names = [name for name in self._object_names if name in objects]
        roots = self._root_bodies[[name in objects for name in self._object_names]]
        joints = np.array([name.partition("/")[0] in objects for name in self._joint_names], bool)
        joint_names, joint_tol = np.array(self._joint_names)[joints], self._joint_tol[joints]
        robot, robot_tol = self.robot.stands
        window = Window(np.concatenate([joint_tol, robot_tol]),
                        names + list(joint_names) + [ROBOT] * len(robot))
        owners = self._body_object[self.model.geom_bodyid]
        geoms = np.isin(owners, [index for index, name in enumerate(self._object_names) if name in objects])
        owners = owners[geoms]
        unread = np.full(len(self._object_names), np.inf)
        unread[np.unique(owners)] = -np.inf
        restless = ()
        for frame in count() if frames is None else range(frames):
            self._control_frame(recorder, phase, frame)
            pos, quat = self.data.xpos[roots], self.data.xquat[roots]
            q = self.data.qpos[self._joint_qadr[joints]]
            tops = unread.copy()
            np.maximum.at(tops, owners, self.data.geom_xpos[geoms, 2] + self.model.geom_rbound[geoms])
            fallen = tuple(np.array(self._object_names)[tops < self._bottom])
            if fallen:
                return False, restless, fallen
            values = np.concatenate([q, self.data.qpos[robot]])
            window.drifted = ()
            if window(pos, quat, values) and (phase != "rest" or not self.validation_seconds()):
                return True, (), ()
            restless = window.drifted or restless
        return False, restless, ()

    def _clear_bad_warnings(self):
        warnings = self.data.warning
        warnings.number[_BAD_WARNINGS] = 0
        warnings.lastinfo[_BAD_WARNINGS] = 0

    def _sound(self, include_warnings):
        """Quick check that `_physics_reports` is empty: a sum is finite only if every term is."""
        data = self.data
        total = data.qpos.sum() + data.qvel.sum() + data.qacc.sum() + data.act.sum() + data.ctrl.sum()
        if not np.isfinite(total):
            return False
        return not include_warnings or not data.warning.number[_BAD_WARNINGS].any()

    def _physics_reports(self, include_warnings=False):
        """Every non-finite state value and, with `include_warnings`, every bad-state MuJoCo warning."""
        if self._sound(include_warnings):
            return []
        reports = []
        arrays = {"qpos": self.data.qpos, "qvel": self.data.qvel,
                  "qacc": self.data.qacc, "act": self.data.act, "ctrl": self.data.ctrl}
        for kind, values in arrays.items():
            bad = np.flatnonzero(~np.isfinite(values))
            for index in bad:
                value = float(values[index])
                raw = "nan" if np.isnan(value) else ("inf" if value > 0.0 else "-inf")
                reports.append({"kind": f"nonfinite_{kind}", "index": int(index),
                                "raw": raw, "message": f"{kind}[{index}]={raw}"})
        if include_warnings:
            for index in _BAD_WARNINGS:
                if self.data.warning[index].number:
                    name = mujoco.mjtWarning(index).name.removeprefix("mjWARN_")
                    info = int(self.data.warning[index].lastinfo)
                    reports.append({"kind": "mujoco_warning", "warning": name, "index": info,
                                    "message": f"MuJoCo {name} warning at index {info}"})
        return reports

    def check_physics(self, phase, frame, substep, include_warnings=False):
        """Raise `PhysicsViolation` where the state cannot be integrated."""
        reports = self._physics_reports(include_warnings)
        if reports:
            raise PhysicsViolation(phase, frame, substep, reports)

    def check_rest(self, phase):
        """Raise where a joint stands past its stops, or a mimic follower off its leader, by more
        than the joint tolerance.  Only meaningful at rest: stops and couplings are soft
        constraints that are briefly overshot under impact."""
        reports = []
        ids, addresses, lowest, highest = self._stops
        values = self.data.qpos[addresses]
        past = (values < lowest) | (values > highest)
        for joint, value, low, high in zip(ids[past], values[past], lowest[past], highest[past]):
            name = self.model.joint(int(joint)).name
            unit = joint_read(self.model, int(joint))[0]
            reports.append({"kind": "past_stop", "joint": name, "value": float(value),
                            "message": f"{name} at {value:.4f} {unit} is past its stops, "
                                       f"read to [{low:.4f}, {high:.4f}]"})
        ids, followers, leaders, offsets, ratios, (rest, lead_rest), tol = self._couplings
        slip = (self.data.qpos[followers] - rest
                - offsets - ratios * (self.data.qpos[leaders] - lead_rest))
        # A thread's helix is a coupling only while its bond holds.
        off = (np.abs(slip) > tol) & self.data.eq_active[ids].astype(bool)
        for coupling, value, limit in zip(ids[off], slip[off], tol[off]):
            follower = int(self.model.eq_obj1id[coupling])
            name, leader = self.model.joint(follower).name, self.model.joint(int(self.model.eq_obj2id[coupling])).name
            unit = joint_read(self.model, follower)[0]
            reports.append({"kind": "coupling_slip", "joint": name, "slip": float(value),
                            "message": f"{name} stands {value:.4f} {unit} off where {leader} puts it, "
                                       f"read to {limit:.4f}"})
        if reports:
            raise PhysicsViolation(phase, -1, self.substeps, reports)

    def forward(self):
        """`mj_forward`, with immobile and bonded contact rows freed (`free_contacts`)."""
        mujoco.mj_forward(self.model, self.data)
        if free_contacts(self.model, self.data, self._bond_ids):
            mujoco.mj_fwdConstraint(self.model, self.data)

    def forward_checked(self, phase, frame):
        """`forward`, checking the state before and after."""
        self.check_physics(phase, frame, 0)
        self._clear_bad_warnings()
        self.forward()
        self.check_physics(phase, frame, 0, True)

    def collision(self):
        """The collision reflex: `{"kind": "collision_reflex", "force_n", "limit_n"}` where the
        tool force estimated from the last frame's mean external joint torques (`felt`) exceeds
        `ARM.reflex_force`, else None."""
        force = float(np.linalg.norm(self.felt[1][:3]))
        limit = ARM.reflex_force
        if force <= limit:
            return None
        return {"kind": "collision_reflex", "force_n": force, "limit_n": limit}

    def _control_frame(self, recorder, phase, frame):
        """The physics steps of one control frame, then `felt`, `forward` and the record."""
        self.strained = np.zeros(self.robot.nq, bool)
        felt = np.zeros(self.robot.nq)
        axial = dict.fromkeys(self.threads, 0.0)
        for substep in range(self.substeps):
            self._substep(phase, frame, substep)
            felt += self.robot.external()
            for name, thread in self.threads.items():
                axial[name] += self._helix_force(thread)
        felt /= self.substeps
        self.felt = felt, self.robot.tool_wrench(felt)
        # A thread strips where the frame's mean axial force exceeds its `strip`.
        for name, thread in self.threads.items():
            self.axial[name] = axial[name] / self.substeps
            if abs(self.axial[name]) > thread.strip:
                self.stripped.add(name)
        self._held_q = self._target_q
        # Everything read at the frame's end sees a forwarded state.
        self.forward()
        if recorder is not None:
            recorder.phase = phase
            recorder.frame()

    def _substep(self, phase, frame, substep):
        """One physics step, checked after it runs; the joint reference interpolates from
        `_held_q` to `_target_q` across the frame."""
        check_deadline(self.deadline)
        self._clear_bad_warnings()
        # The physics extension and the bonds read the poses and velocities now, and the contact
        # forces of the last solved step; the extension's forces act on this step.
        self.forces.qfrc[:] = 0.0
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_comPos(self.model, self.data)
        mujoco.mj_comVel(self.model, self.data)
        if self.physics is not None:
            self.physics.step(self.state, self.forces)
        self._bond()
        self.data.qfrc_applied[:] = self.forces.qfrc
        mujoco.mj_step1(self.model, self.data)
        free_contacts(self.model, self.data, self._bond_ids)
        start, end = self._held_q, self._target_q
        self.robot.actuate(start + (substep + 1) / self.substeps * (end - start), (end - start) / constants.CONTROL_DT,
                           self._target_width)
        self.strained |= self.robot.saturated
        mujoco.mj_step2(self.model, self.data)
        self.check_physics(phase, frame, substep, True)
        check_deadline(self.deadline)

    def _helix_force(self, thread):
        """The force a thread's helix bore along the axis on the follower in the last solved step, N."""
        data = self.data
        rows = (data.efc_type == mujoco.mjtConstraint.mjCNSTR_EQUALITY) & (data.efc_id == thread.helix)
        return float(data.efc_force[rows].sum())

    def _bond(self, start=False):
        """Set each weld bond to its variable and each thread bond to `_threaded`; a weld turning on
        anchors the current relative pose, a thread's the part's turn about the axis and its place
        along it, with the part's origin on the axis and its z along it (`_thread` switches the
        helix)."""
        if start:
            mujoco.mj_kinematics(self.model, self.data)
        switches = [(name, eq, bool(self.vars[name])) for name, eq in self._bonds.items()]
        switches += [(name, thread.weld, self._threaded(name, thread)) for name, thread in self.threads.items()]
        for name, eq, on in switches:
            if on == bool(self.data.eq_active[eq]):
                continue
            if name in self.threads:
                self._thread(self.threads[name], on)
            if on:
                mujoco.mj_kinematics(self.model, self.data)
                one, two = self.model.eq_obj1id[eq], self.model.eq_obj2id[eq]
                pos, quat = pose_between((self.data.xpos[one], self.data.xquat[one]),
                                         (self.data.xpos[two], self.data.xquat[two]))
                if name in self.threads:
                    pos, quat = _centred(pos, quat)
                # Body two's origin is held at `pos` in body one's frame, its orientation at `quat`.
                self.model.eq_data[eq, :10] = [0.0, 0.0, 0.0, *pos, *quat]
            self.data.eq_active[eq] = on

    def _threaded(self, name, thread):
        """Whether a thread holds, from the poses now: until it strips, an engaged thread
        holds while the part stands no more than THREAD_AXIAL past the mouth (`pos + length *
        axis`), and a free one catches a part coaxial with it (THREAD_RADIAL, THREAD_TILT) that
        stands between seat (less THREAD_AXIAL) and mouth while no rival holds a part.  The thread
        has no crests: a part reaching the mouth is in its thread and goes on only by turning."""
        if name in self.stripped:
            return False
        depth, radial, tilt = seat(self.data, thread)
        if self.data.eq_active[thread.weld]:
            return depth <= thread.length + constants.THREAD_AXIAL
        return bool(radial <= constants.THREAD_RADIAL and tilt <= constants.THREAD_TILT
                    and -constants.THREAD_AXIAL <= depth <= thread.length
                    and not any(self.data.eq_active[self.threads[rival].weld] for rival in thread.rivals))

    def _thread(self, thread, on):
        """Switch a thread's helix, and its follower's rest weld the other way; the follower starts
        at the seat point, at rest, and turning on it turns with the part's spin about the axis
        relative to the follower's body and advances `lead` times that, so the weld that then
        anchors takes only the part's motion off the helix."""
        dofs, follower = thread.dofs, thread.follower
        self.data.eq_active[thread.helix], self.data.eq_active[thread.rest] = on, not on
        self.data.qpos[thread.qpos] = 0.0
        self.data.qvel[dofs] = 0.0
        if not on:
            return
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_comPos(self.model, self.data)
        mujoco.mj_comVel(self.model, self.data)
        spin = np.zeros((2, 6))
        for velocity, body in zip(spin, (thread.part, follower)):
            mujoco.mj_objectVelocity(self.model, self.data, mujoco.mjtObj.mjOBJ_BODY, body, velocity, 0)
        turn = float((spin[0, :3] - spin[1, :3]) @ self.data.xmat[follower].reshape(3, 3)[:, 2])
        self.data.qvel[dofs] = [thread.lead * turn, turn]

    def saved(self):
        """Everything stepping carries from one frame to the next: MuJoCo's integration state,
        the bond anchors and jaw force limit written into the model, `vars`, the threads' axial
        forces and stripping, the action targets, `strained`, `felt`, and the robot's grip force
        and saturation (`restore`); the live objects, to be copied before the world steps on."""
        state = np.empty(mujoco.mj_stateSize(self.model, _INTEGRATION))
        mujoco.mj_getState(self.model, self.data, state, _INTEGRATION)
        return {"state": state, "eq_data": self.model.eq_data.copy(),
                "forcerange": self.model.actuator_forcerange.copy(), "vars": self.vars,
                "threads": (dict(self.axial), set(self.stripped)),
                "action": (self._target_q, self._held_q, self._target_width, self._skip),
                "strained": self.strained, "felt": self.felt,
                "robot": (self.robot.grip_force, self.robot.saturated)}

    def restore(self, saved):
        """Continue from what `saved` returned, forwarded as a control frame leaves the state."""
        mujoco.mj_setState(self.model, self.data, saved["state"], _INTEGRATION)
        self.model.eq_data[:] = saved["eq_data"]
        self.model.actuator_forcerange[:] = saved["forcerange"]
        self.vars.clear()
        self.vars.update(saved["vars"])
        axial, stripped = saved["threads"]
        self.axial.update(axial)
        self.stripped.clear()
        self.stripped.update(stripped)
        self._target_q, self._held_q, self._target_width, self._skip = saved["action"]
        self.strained, self.felt = saved["strained"], saved["felt"]
        self.robot.grip_force, self.robot.saturated = saved["robot"]
        self.forward()

    def poses(self):
        """Every object's root pose and every object joint's value (`departures`)."""
        return (self.data.xpos[self._root_bodies].copy(), self.data.xquat[self._root_bodies].copy(),
                self.data.qpos[self._joint_qadr].copy())


class Recorder:
    """Per control frame: qpos, time, action (`World.action`), internal variables as JSON, and
    the tag `(step, call, phase)`; `step` and `call` are set by an evaluation loop, `phase` by
    the command that stepped the frame."""

    # The per-frame lists.
    FRAMES = ("qpos", "times", "action", "vars", "tags")

    def __init__(self, world):
        self.world = world
        self.fps = constants.CONTROL_FREQ
        self.qpos = []
        self.times = []
        self.action = []
        self.vars = []
        self.tags = []
        self.step = 0
        self.call = ""
        self.phase = ""

    def saved(self, start):
        """The frames from `start` on and the current tags (`restore`)."""
        return {"frames": [getattr(self, name)[start:] for name in self.FRAMES],
                "tags": (self.step, self.call, self.phase)}

    def restore(self, saved):
        """Append the frames `saved` returned and take its tags."""
        for name, frames in zip(self.FRAMES, saved["frames"]):
            getattr(self, name).extend(frames)
        self.step, self.call, self.phase = saved["tags"]

    def frame(self, qpos=None, time_s=None):
        self.qpos.append(np.array(self.world.data.qpos if qpos is None else qpos))
        self.times.append(float(self.world.data.time if time_s is None else time_s))
        self.action.append(self.world.action)
        self.vars.append(json.dumps(self.world.vars))
        self.tags.append((self.step, self.call, self.phase))

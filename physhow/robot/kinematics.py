"""The robot in a world: its configuration, FK, IK and collision queries; its controller and
commands are mixed in from `control` and `commands`."""

import copy
import math
from functools import cached_property

import mujoco
import numpy as np

from physhow import constants
from physhow.robot.commands import Commands
from physhow.robot.control import Control
from physhow.robot.model import ARM, CHASSIS, GROUPS, HAND, NAMES, PREFIX, SERVO, TCP_SITE
from physhow.transforms import mat_to_quat, pose_between, pose_mul


# The classes of body `Robot.collides` tells apart: the robot off the tool, the robot rigid with
# the tool, the carried bodies and the rest of the world.  It reads the contacts of every pair of
# classes but rest-rest, carried-carried and tool-carried.
ROBOT, TOOL, CARRIED, REST = range(4)
# A narrowed geom's contype is its original contype copied into the copies `CONTYPE` names for its
# class, its conaffinity likewise by `CONAFFINITY`: two geoms meet where their original masks meet
# and `collides` reads their pair of classes.
CONTYPE = ((0,), (1, 2), (1, 4), (1, 3))
CONAFFINITY = ((0, 1), (0, 2, 3), (0, 3), (0, 2, 4))
COPIES = 5


class Narrowed:
    """A copy of the world's model whose contact bitmasks pass only the pairs `Robot.collides`
    reads (`select`), with its own data.  The world's model keeps its kinematic and collision
    fields as loaded, so the copy collides every pair it passes as the world's model does."""

    def __init__(self, model, robot, tool):
        self.model = copy.copy(model)
        self.data = mujoco.MjData(self.model)
        self.contype, self.conaffinity = model.geom_contype.astype(np.int64), model.geom_conaffinity.astype(np.int64)
        masks = np.concatenate([self.contype, self.conaffinity, model.flex_contype, model.flex_conaffinity])
        self.bits = max(1, int(np.bitwise_or.reduce(masks)).bit_length())
        assert COPIES * self.bits <= 32, "the contact bitmasks are too wide to copy"
        self.geom_body = model.geom_bodyid
        self.kind = np.full(model.nbody, REST)
        self.kind[list(robot)] = ROBOT
        self.kind[list(tool)] = TOOL
        self.model.flex_contype[:] = self._copied(model.flex_contype, CONTYPE[REST])
        self.model.flex_conaffinity[:] = self._copied(model.flex_conaffinity, CONAFFINITY[REST])
        self.carried = None

    def _copied(self, mask, copies):
        """`mask` copied into each of `copies`, as int32 bit patterns."""
        out = np.zeros(len(mask), np.int64)
        for index in copies:
            out |= np.asarray(mask, np.int64) << (index * self.bits)
        return out.astype(np.uint32).view(np.int32)

    def select(self, carried):
        """Set the masks for the robot carrying the bodies `carried`; a body's masks are the OR of
        its geoms', as MuJoCo compiles them."""
        if carried == self.carried:
            return
        kind = self.kind.copy()
        kind[list(carried)] = CARRIED
        kind = kind[self.geom_body]
        model = self.model
        for one in range(4):
            mine = kind == one
            model.geom_contype[mine] = self._copied(self.contype[mine], CONTYPE[one])
            model.geom_conaffinity[mine] = self._copied(self.conaffinity[mine], CONAFFINITY[one])
        for geom_mask, body_mask in ((model.geom_contype, model.body_contype),
                                     (model.geom_conaffinity, model.body_conaffinity)):
            body_mask[:] = 0
            np.bitwise_or.at(body_mask, self.geom_body, geom_mask)
        self.carried = carried


class Robot(Control, Commands):
    """The robot in a world.  The configuration is `nq` joint values named by `names` and grouped
    in `groups`: drive (x, y, yaw), posture (lift), arm."""

    def __init__(self, world):
        self.world = world
        model = world.model
        self.names, self.groups = NAMES, GROUPS
        self.nq = len(self.names)
        self.joint_ids = np.array([self._joint(model, name) for name in self.names])
        self.qadr = model.jnt_qposadr[self.joint_ids]
        self.dof = model.jnt_dofadr[self.joint_ids]
        # The drawn sleeves, each with how far it rises per metre of lift, and the lift's address.
        self.sleeves = [(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, PREFIX + f"sleeve{index}_visual"),
                         CHASSIS.sleeve_rise(index)) for index in range(CHASSIS.sleeves)]
        self.lift_qadr = model.jnt_qposadr[self._joint(model, CHASSIS.lift.joint)]
        lower, upper = model.jnt_range[self.joint_ids[self.groups["arm"]]].T
        dofs = CHASSIS.dofs
        travel = np.reshape([(-np.inf, np.inf) if dof.range is None else dof.range for dof in dofs], (-1, 2))
        self.limits = (np.concatenate([travel[:, 0], lower]), np.concatenate([travel[:, 1], upper]))
        self.vel_max = np.concatenate([[dof.vel_max for dof in dofs], ARM.vel_max])
        self.acc_max = np.concatenate([[dof.acc_max for dof in dofs], ARM.acc_max])
        self.force_max = np.concatenate([[dof.force for dof in dofs], ARM.torque])
        # The jaw servo's force limit, N, lowered by a grip command that asks for less.
        self.grip_force = HAND.grip_force
        jaw = [self._joint(model, name) for name in HAND.joints]
        self.jaw_qadr = model.jnt_qposadr[jaw]
        # The qpos addresses of every driven and jaw joint, with the tolerance each is read to.
        joints = np.concatenate([self.joint_ids, jaw]).astype(int)
        hinges = model.jnt_type[joints] == mujoco.mjtJoint.mjJNT_HINGE
        self.stands = (model.jnt_qposadr[joints], np.where(hinges, constants.HINGE_TOL, constants.SLIDE_TOL))
        self.actuators = np.array([
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, PREFIX + name)
            for name in self.names])
        self.gripper_actuator = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, PREFIX + SERVO)
        self.site = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, PREFIX + TCP_SITE)
        self.bodies = frozenset(
            body for body in range(model.nbody)
            if mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body).startswith(PREFIX))
        # The hand is the body bolted to the flange and all that hangs from it.
        hand = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, PREFIX + HAND.hand)
        self.hand_body = hand
        self.hand = frozenset(body for body in self.bodies if body == hand or self._descends(body, hand))
        self.pads = frozenset(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, PREFIX + name)
                              for name in HAND.pads)
        self._is_robot = np.zeros(model.nbody, bool)
        self._is_robot[list(self.bodies)] = True
        # The arm is held by joint impedance; the chassis is tracked rigidly (`actuate`).
        self.compliant = np.zeros(self.nq, bool)
        self.compliant[self.groups["arm"]] = True
        self.stiffness = np.zeros(self.nq)
        self.damping = np.zeros(self.nq)
        self.stiffness[self.groups["arm"]], self.damping[self.groups["arm"]] = ARM.stiffness, ARM.damping
        # Which drives gave all their rated force at the last physics step (`actuate`).
        self.saturated = np.zeros(self.nq, bool)
        self._accel = np.zeros(model.nv)
        # The implicit step's damping force per unit of acceleration (`_step_inertia`).
        self._step_damping = model.opt.timestep * model.dof_damping
        self._inertial = np.zeros(model.nv)
        self._jacp, self._jacr = np.zeros((3, model.nv)), np.zeros((3, model.nv))
        self._fk_data = mujoco.MjData(model)
        # The IK's weighted least-norm step: a unit of drive costs `ik_weight` arm units.
        self._ik_metric = np.ones(self.nq)
        self._ik_metric[self.groups["drive"]] = CHASSIS.ik_weight ** -2
        # The IK's default free entries (posture and arm), its Jacobian and its damping.
        self._ik_free = np.concatenate([self.groups["posture"], self.groups["arm"]])
        self._ik_jac = np.zeros((6, model.nv))
        self._ik_damping = constants.IK_DAMPING ** 2 * np.eye(6)

    @staticmethod
    def _joint(model, name):
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, PREFIX + name)
        assert jid >= 0, f"the model has no joint {PREFIX + name}"
        return jid

    def clip(self, q):
        """`q` brought inside its stops: the base's travel and the arm joints' limits."""
        return np.clip(np.asarray(q, float), *self.limits)

    def put(self, qpos, q):
        """Write the configuration `q` into the state `qpos`."""
        qpos[self.qadr] = q

    def dress(self, data):
        """Place the drawn sleeves in `data` (kinematics computed), right before rendering."""
        model, lift = self.world.model, data.qpos[self.lift_qadr]
        for geom, rise in self.sleeves:
            body = model.geom_bodyid[geom]
            turn = data.xmat[body].reshape(3, 3)
            data.geom_xpos[geom] = data.xpos[body] + turn @ (model.geom_pos[geom] + [0.0, 0.0, rise * lift])

    def q(self):
        """The configuration the robot is in."""
        return self.world.data.qpos[self.qadr]

    def width(self):
        """The jaw's opening now, m."""
        return float(self.world.data.qpos[self.jaw_qadr].sum())

    def put_width(self, qpos, width):
        """Write the jaw opened to `width` into the state `qpos`."""
        qpos[self.jaw_qadr] = HAND.travel(width)

    def jaw(self):
        """The jaw servo's target opening now, m: below zero while it squeezes."""
        return float(self.world.data.ctrl[self.gripper_actuator])

    def fk(self, q):
        """The world pose of the tool (`tcp`, between the shut fingertips) at configuration `q`."""
        data = self._fk_data
        self.put(data.qpos, q)
        mujoco.mj_kinematics(self.world.model, data)
        return np.array(data.site_xpos[self.site]), mat_to_quat(data.site_xmat[self.site])

    def ik(self, pos, quat, q0, free=None, tol_pos=constants.RESOLUTION, tol_rot=constants.IK_TOL_ROT, qpos=None):
        """One damped least-squares IK solve seeded by `q0`, no collision check, or None.  `free`
        indexes the entries it may change (posture and arm when None); drive motion costs
        `ik_weight`.  A configuration revisited exactly ends the solve."""
        if free is None:
            free = self._ik_free
        model, data = self.world.model, self._fk_data
        data.qpos[:] = self.world.data.qpos if qpos is None else qpos
        q = self.clip(q0)
        data.qpos[self.qadr] = q
        moved, x = self.qadr[free], q[free]
        dof = self.dof[free]
        low, high = self.limits[0][free], self.limits[1][free]
        metric = self._ik_metric[free]
        jac, damping = self._ik_jac, self._ik_damping
        pos, quat, site = np.asarray(pos, float), np.asarray(quat, float), self.site
        at, turn = data.site_xpos[site], data.site_xmat[site]
        current, error = np.empty(4), np.empty(4)
        residual = np.empty(6)
        offset, twist = residual[:3], residual[3:]
        visits = set()

        def step_with(weights):
            weighted = jacobian * weights
            normal = weighted @ jacobian.T + damping
            step = weighted.T @ np.linalg.solve(normal, residual)
            return np.clip(step, -constants.IK_STEP_MAX, constants.IK_STEP_MAX)

        for _ in range(constants.IK_ITERATIONS):
            key = x.tobytes()
            if key in visits:
                break
            visits.add(key)
            data.qpos[moved] = x
            mujoco.mj_kinematics(model, data)
            mujoco.mj_comPos(model, data)
            np.subtract(pos, at, out=offset)
            # The rotation vector from the site's orientation to `quat`, in place.
            mujoco.mju_mat2Quat(current, turn)
            mujoco.mju_negQuat(current, current)
            mujoco.mju_mulQuat(error, quat, current)
            if error[0] < 0.0:
                np.negative(error, out=error)
            length = math.sqrt(error[1:].dot(error[1:]))
            np.multiply(error[1:], 2.0 if length < 1e-12 else 2.0 * np.arctan2(length, error[0]) / length, out=twist)
            if math.sqrt(offset.dot(offset)) <= tol_pos and math.sqrt(twist.dot(twist)) <= tol_rot:
                q[free] = x
                return q
            mujoco.mj_jacSite(model, data, jac[:3], jac[3:], site)
            jacobian = jac[:, dof]
            step = step_with(metric)
            stuck = ((x <= low) & (step < 0.0)) | ((x >= high) & (step > 0.0))
            if stuck.any():
                step = step_with(np.where(stuck, 0.0, metric))
            x = np.clip(x + step, low, high)
        return None

    def _descends(self, body, ancestor):
        """Whether `body` lies strictly beyond `ancestor` in the kinematic tree."""
        model = self.world.model
        while body > 0:
            body = int(model.body_parentid[body])
            if body == ancestor:
                return True
        return False

    @cached_property
    def tool_bodies(self):
        """The robot's bodies rigid with the tool: the hand and the link it is welded to."""
        weld = self.world.model.body_weldid
        return frozenset(body for body in self.bodies
                         if body in self.hand or weld[body] == weld[self.hand_body])

    def grip_pose(self, obj):
        """The free object's current pose in the tool frame."""
        address = self.world.free_address(obj)
        state = self.world.data.qpos
        return pose_between(self.fk(self.q()), (state[address:address + 3], state[address + 3:address + 7]))

    def candidate_qpos(self, q, width, held=None, grip=None):
        """The world's qpos with the robot at `q`, the jaw open `width` (each finger moved by an
        equal share of the change from its measured place), and `held` carried at `grip` (its
        current grip where None)."""
        state = self.world.data.qpos.copy()
        self.put(state, q)
        state[self.jaw_qadr] += (width - self.width()) / len(self.jaw_qadr)
        if held is not None:
            pose = pose_mul(self.fk(q), self.grip_pose(held) if grip is None else grip)
            address = self.world.free_address(held)
            state[address:address + 7] = np.concatenate(pose)
        return state

    @cached_property
    def _narrowed(self):
        return Narrowed(self.world.model, self.bodies, self.tool_bodies)

    def _depths(self, qpos, carried):
        """`{frozenset((body, body)): depth}` of every contact `collides` reads at `qpos`,
        carrying the bodies `carried`, deepest per pair, m."""
        narrowed = self._narrowed
        narrowed.select(carried)
        model, data = narrowed.model, narrowed.data
        data.qpos[:] = qpos
        mujoco.mj_kinematics(model, data)
        mujoco.mj_collision(model, data)
        depths = {}
        bodies = model.geom_bodyid[data.contact.geom[:data.ncon]].tolist()
        for (one, two), dist in zip(bodies, data.contact.dist[:data.ncon].tolist()):
            pair = frozenset((one, two))
            depths[pair] = max(depths.get(pair, 0.0), -dist)
        return depths

    @cached_property
    def _existing(self):
        """`[(qpos bytes, carried bodies), _depths]` of the world when `collides` last read it."""
        return [None, {}]

    def collides(self, q, width, held=None, *, grip=None) -> dict:
        """What the robot at `q`, jaw open `width`, carrying `held`, penetrates:
        `{(robot or held body, other body): depth}`.  A contact present now may stay up to its
        present depth (at most GEOM_TOL); the tool touching `held` is not a collision."""
        model = self.world.model
        carried = frozenset() if held is None else self.world.body_ids(held)
        active = self.bodies | carried
        if self._existing[0] != (key := (self.world.data.qpos.tobytes(), carried)):
            self._existing[:] = key, self._depths(self.world.data.qpos, carried)
        existing = self._existing[1]
        met = {}
        for pair, depth in self._depths(self.candidate_qpos(q, width, held, grip), carried).items():
            if not pair & active or pair <= carried or (pair & self.tool_bodies and pair & carried):
                continue
            if depth - min(existing.get(pair, 0.0), constants.GEOM_TOL) <= model.opt.ccd_tolerance:
                continue
            mine, other = sorted(pair, key=lambda body: body not in active)
            met[(model.body(mine).name, model.body(other).name)] = depth
        return met

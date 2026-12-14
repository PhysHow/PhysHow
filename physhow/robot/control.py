"""The robot's controller: arm joint impedance, rigid chassis tracking, the jaw servo, and the
external torques the joints feel."""

import mujoco
import numpy as np

from physhow import constants
from physhow.robot.model import HAND


class Control:
    """Mixed into `Robot`."""

    def actuate(self, q_target, rate, width_target):
        """Drive the joints toward `q_target` at velocity `rate`, and the jaw toward `width_target`.
        Arm: tau = K (q* - q) + D (dq* - dq) + bias, as libfranka's joint impedance.  Chassis:
        computed torque critically damped at TRACKING_BANDWIDTH.  Forces are clipped to the
        rated limits (`saturated`); the jaw target moves at the fingers' rated speed."""
        model, data = self.world.model, self.world.data
        dof = self.dof
        error, slip = q_target - data.qpos[self.qadr], rate - data.qvel[dof]
        force = np.empty(self.nq)
        soft = self.compliant
        force[soft] = (self.stiffness[soft] * error[soft] + self.damping[soft] * slip[soft]
                       + data.qfrc_bias[dof[soft]])
        rigid = ~soft
        if rigid.any():
            bandwidth = constants.TRACKING_BANDWIDTH
            self._accel[:] = 0.0
            self._accel[dof[rigid]] = bandwidth ** 2 * error[rigid] + 2.0 * bandwidth * slip[rigid]
            self._step_inertia(self._accel, self._inertial)
            modelled = data.qfrc_passive[dof[rigid]] - data.qfrc_bias[dof[rigid]]
            force[rigid] = self._inertial[dof[rigid]] - modelled
        self.saturated = np.abs(force) >= self.force_max
        data.ctrl[self.actuators] = np.clip(force, -self.force_max, self.force_max)
        servo, reach = self.gripper_actuator, HAND.rate * model.opt.timestep
        data.ctrl[servo] += np.clip(HAND.goal(width_target) - data.ctrl[servo], -reach, reach)
        model.actuator_forcerange[servo] = (-self.grip_force, self.grip_force)

    def external(self):
        """Each configuration joint's torque from contacts between the robot and the rest of the
        world at the last physics step, through the contact Jacobians: what joint torque
        sensors read of the outside.  A squeeze cancels in it."""
        model, data = self.world.model, self.world.data
        felt = np.zeros(self.nq)
        if not data.ncon:
            return felt
        bodies = model.geom_bodyid[data.contact.geom[:data.ncon]]
        robot = self._is_robot[bodies]
        wrench = np.zeros(6)
        frames, points, dof = data.contact.frame, data.contact.pos, self.dof
        for index in np.flatnonzero(robot[:, 0] != robot[:, 1]).tolist():
            mujoco.mj_contactForce(model, data, index, wrench)
            # On the second geom's body, from the first's, in world coordinates.
            frame = frames[index].reshape(3, 3).T
            sign, part = (1.0, bodies[index, 1]) if robot[index, 1] else (-1.0, bodies[index, 0])
            mujoco.mj_jac(model, data, self._jacp, self._jacr, points[index], int(part))
            felt += sign * (self._jacp[:, dof].T @ (frame @ wrench[:3]) + self._jacr[:, dof].T @ (frame @ wrench[3:]))
        return felt

    def tool_wrench(self, felt):
        """The tool wrench (world axes) estimated from the arm's external torques `felt`, through
        the pseudo-inverse of the tool Jacobian's transpose, as a Franka arm estimates it."""
        model, data = self.world.model, self.world.data
        arm = self.groups["arm"]
        mujoco.mj_jacSite(model, data, self._jacp, self._jacr, self.site)
        jacobian = np.concatenate([self._jacp[:, self.dof[arm]], self._jacr[:, self.dof[arm]]])
        return np.linalg.pinv(jacobian.T) @ felt[arm]

    def squeeze(self):
        """The jaw servo's force now, N: below zero while it closes."""
        return float(self.world.data.actuator_force[self.gripper_actuator])

    def _step_inertia(self, accel, force):
        """Into `force`, the force giving acceleration `accel` over one implicit step: M accel
        plus the joint damping the implicit step applies at the end velocity."""
        model, data = self.world.model, self.world.data
        mujoco.mj_mulM(model, data, force, accel)
        force += self._step_damping * accel

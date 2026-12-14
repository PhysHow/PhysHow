"""Stillness, read from positions over a stretch of time rather than from velocities."""

import numpy as np

from physhow import constants
from physhow.transforms import quat_angle


class Window:
    """Whether poses `(pos (n, 3), quat (n, 4))` and `values` (m,), fed once a control frame,
    have stayed within POSE_TOL_* / `tol` for STABLE_SECONDS; `drifted` names what broke it."""

    def __init__(self, tol=(), names=()):
        self.tol, self.names = np.asarray(tol, float), tuple(names)
        self.required = round(constants.STABLE_SECONDS * constants.CONTROL_FREQ)
        self.frames, self.drifted = 0, ()

    def __call__(self, pos, quat, values=()):
        pos, quat, values = (np.array(one, float) for one in (pos, quat, values))
        if self.frames:
            self.low, self.high = np.minimum(self.low, values), np.maximum(self.high, values)
            slid = np.linalg.norm(pos - self.pos, axis=-1) > constants.POSE_TOL_POS
            turned = np.array([quat_angle(was, now) > constants.POSE_TOL_ROT for was, now in zip(self.quat, quat)],
                              bool)
            off = np.concatenate([slid | turned, self.high - self.low > self.tol])
            if off.any():
                self.frames = 0
                self.drifted = tuple(dict.fromkeys(name for name, moved in zip(self.names, off) if moved))
        if not self.frames:
            self.pos, self.quat, self.low, self.high = pos, quat, values, values
        self.frames += 1
        return self.frames >= self.required

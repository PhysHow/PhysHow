"""Quaternion and frame arithmetic, on `(w, x, y, z)` quaternions."""

import mujoco
import numpy as np


def quat_mul(a, b):
    out = np.empty(4)
    mujoco.mju_mulQuat(out, np.asarray(a, float), np.asarray(b, float))
    return out


def quat_conj(q):
    out = np.empty(4)
    mujoco.mju_negQuat(out, np.asarray(q, float))
    return out


def quat_angle(left, right):
    """The rotation angle between two wxyz quaternions, rad."""
    relative = quat_mul(quat_conj(left), right)
    return 2.0 * np.arctan2(np.linalg.norm(relative[1:]), abs(relative[0]))


def quat_to_mat(q):
    mat = np.empty(9)
    mujoco.mju_quat2Mat(mat, np.asarray(q, float))
    return mat.reshape(3, 3)


def mat_to_quat(mat):
    out = np.empty(4)
    mujoco.mju_mat2Quat(out, np.asarray(mat, float).reshape(9))
    return out


def pose_mul(outer, inner):
    """The pose `inner`, given relative to `outer`, in the frame `outer` is given in."""
    return outer[0] + quat_to_mat(outer[1]) @ inner[0], quat_mul(outer[1], inner[1])


def pose_between(frame, pose):
    """The pose `pose` expressed relative to the frame `frame`."""
    return quat_to_mat(frame[1]).T @ (pose[0] - frame[0]), quat_mul(quat_conj(frame[1]), pose[1])

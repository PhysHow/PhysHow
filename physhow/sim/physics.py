"""Simulation options, constraint hardness, immobile contacts, and joint stops and couplings."""

import mujoco
import numpy as np

from physhow import constants
from physhow.sim.cameras import CAMERA_FOVY, VIDEO_HEIGHT, VIEW_WIDTH
from physhow.robot.model import PREFIX


# Single precision, as mesh geometry is stored.
_SINGLE = float(np.finfo(np.float32).eps)


def joint_read(model, joint: int) -> tuple[str, float]:
    """`("rad", HINGE_TOL)` for a hinge, `("m", SLIDE_TOL)` for a slide."""
    kind = mujoco.mjtJoint(model.jnt_type[joint])
    assert kind in (mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_SLIDE), \
        f"joint {joint} is a {kind}, neither a hinge nor a slide"
    return (("rad", constants.HINGE_TOL) if kind == mujoco.mjtJoint.mjJNT_HINGE
            else ("m", constants.SLIDE_TOL))


def joint_tol(model, joint: int) -> float:
    """A joint's value tolerance."""
    return joint_read(model, joint)[1]


def stops(model):
    """Limited joints as `(ids, qpos addresses, low, high)`, ranges widened by the joint tolerance."""
    ids = np.array([joint for joint in range(model.njnt) if model.jnt_limited[joint]
                    and (model.jnt_type[joint] == mujoco.mjtJoint.mjJNT_HINGE
                         or model.jnt_type[joint] == mujoco.mjtJoint.mjJNT_SLIDE)], dtype=int)
    tol = np.array([joint_tol(model, joint) for joint in ids])
    lo, hi = model.jnt_range[ids].T
    return ids, model.jnt_qposadr[ids], lo - tol, hi + tol


def couplings(model):
    """Non-robot mimic couplings as `(ids, followers, leaders, offsets, ratios, rest qpos, tolerances)`."""
    ids = np.array([eq for eq in range(model.neq) if model.eq_type[eq] == mujoco.mjtEq.mjEQ_JOINT
                    and not model.joint(model.eq_obj1id[eq]).name.startswith(PREFIX)], dtype=int)
    followers, leaders = model.jnt_qposadr[model.eq_obj1id[ids]], model.jnt_qposadr[model.eq_obj2id[ids]]
    tol = np.array([joint_tol(model, joint) for joint in model.eq_obj1id[ids]])
    return (ids, followers, leaders, model.eq_data[ids, 0], model.eq_data[ids, 1],
            (model.qpos0[followers], model.qpos0[leaders]), tol)


def welds(model):
    """Ids of all non-robot welds."""
    return np.array([eq for eq in range(model.neq) if model.eq_type[eq] == mujoco.mjtEq.mjEQ_WELD
                     and not model.eq(eq).name.startswith(PREFIX)], dtype=int)


def harden(model):
    """Set contacts, joint stops and non-robot equalities to SOLREF/SOLIMP, and dry friction to
    `mjMAXIMP` impedance.  A friction row still yields at speed `(1 - mjMAXIMP) * PHYSICS_DT * load
    / inertia`, so each friction-held joint gets the armature under which its friction load moves
    it at most half its tolerance in STABLE_SECONDS.  A joint spring is integrated explicitly, so
    each sprung joint gets the armature under which its `omega * PHYSICS_DT` is at most
    SPRING_STEP."""
    friction = (mujoco.mjMAXIMP, mujoco.mjMAXIMP, *constants.SOLIMP[2:])
    one_dof = (model.jnt_type == mujoco.mjtJoint.mjJNT_HINGE) | (model.jnt_type == mujoco.mjtJoint.mjJNT_SLIDE)
    dofs = np.array([dof for dof in np.flatnonzero(model.dof_frictionloss > 0)
                     if one_dof[model.dof_jntid[dof]]], dtype=int)
    tol = np.array([joint_tol(model, joint) for joint in model.dof_jntid[dofs]])
    floor = (1 - mujoco.mjMAXIMP) * constants.PHYSICS_DT * model.dof_frictionloss[dofs] \
        * constants.STABLE_SECONDS / (tol / 2)
    model.dof_armature[dofs] = np.maximum(model.dof_armature[dofs], floor)
    # Derived constants on a scratch data: mj_setConst leaves the data it is given at qpos_spring.
    mujoco.mj_setConst(model, mujoco.MjData(model))
    sprung = np.flatnonzero(one_dof & (model.jnt_stiffness > 0))
    dofs = model.jnt_dofadr[sprung]
    # dof_M0 holds the armature; the spring's omega is sqrt(stiffness / dof_M0).
    short = model.jnt_stiffness[sprung] * (constants.PHYSICS_DT / constants.SPRING_STEP) ** 2 - model.dof_M0[dofs]
    model.dof_armature[dofs] += np.maximum(short, 0.0)
    mujoco.mj_setConst(model, mujoco.MjData(model))
    model.geom_solref[:], model.geom_solimp[:] = constants.SOLREF, constants.SOLIMP
    model.jnt_solref[:], model.jnt_solimp[:] = constants.SOLREF, constants.SOLIMP
    model.dof_solref[:], model.dof_solimp[:] = constants.SOLREF, friction
    model.tendon_solref_fri[:], model.tendon_solimp_fri[:] = constants.SOLREF, friction
    ids = np.concatenate([couplings(model)[0], welds(model)])
    model.eq_solref[ids], model.eq_solimp[ids] = constants.SOLREF, constants.SOLIMP


def free_contacts(model, data, bonds):
    """Zero the rows of contacts neither body can move along (`efc_diagA` below single precision
    of the bodies' `body_invweight0`), which the solver would otherwise push apart with huge
    force, and of contacts between the two bodies of an active weld in `bonds`, which the weld
    holds together; returns whether any.  Call between constraint assembly and solve."""
    if not data.ncon or not data.nefc:
        return False
    contacts = data.contact
    rows = contacts.efc_address
    bodies = model.geom_bodyid[contacts.geom]
    lever = np.square(contacts.pos[:, None, :] - data.xipos[bodies]).sum(axis=2)
    weight = model.body_invweight0[bodies]
    scale = (weight[..., 0] + weight[..., 1] * lever).sum(axis=1)
    freed = data.efc_diagA[rows] <= _SINGLE * scale
    active = bonds[data.eq_active[bonds].astype(bool)]
    if len(active):
        pairs = np.sort(np.stack([model.eq_obj1id[active], model.eq_obj2id[active]], axis=1), axis=1)
        freed |= (np.sort(bodies, axis=1)[:, None, :] == pairs).all(axis=2).any(axis=1)
    freed = np.flatnonzero(freed & (rows >= 0))
    for index in freed:
        dim = contacts.dim[index]
        count = dim if model.opt.cone == mujoco.mjtCone.mjCONE_ELLIPTIC or dim == 1 else 2 * (dim - 1)
        span = np.arange(rows[index], rows[index] + count)
        data.efc_D[span] = 0.0
        # The island solver works on its own copy of the rows.
        if data.nisland:
            data.iefc_D[data.map_efc2iefc[span]] = 0.0
    return bool(len(freed))


def physics_spec():
    """An empty spec with the simulation options, headlight and offscreen buffer."""
    spec = mujoco.MjSpec()
    spec.option.timestep = constants.PHYSICS_DT
    spec.option.gravity = [0.0, 0.0, -constants.GRAVITY]
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.impratio = constants.IMPRATIO
    spec.option.enableflags |= int(mujoco.mjtEnableBit.mjENBL_DIAGEXACT)
    spec.option.disableflags &= ~int(mujoco.mjtDisableBit.mjDSBL_MULTICCD)
    # Adjacent links of an articulated object collide; the robot excludes its own.
    spec.option.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_FILTERPARENT)
    spec.compiler.degree = False
    spec.memory = constants.ARENA_MEMORY
    spec.visual.headlight.ambient = [0.4, 0.4, 0.4]
    spec.visual.headlight.diffuse = [0.6, 0.6, 0.6]
    spec.visual.global_.fovy = CAMERA_FOVY
    spec.visual.global_.offwidth = VIEW_WIDTH
    spec.visual.global_.offheight = VIDEO_HEIGHT
    return spec

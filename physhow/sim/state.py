"""`State`, the read-only readings predicates and physics extensions get, and `Forces`, the
physics extension's write port.

Bodies are `<object>/<link>` (an object name alone is its root link), joints `<object>/<joint>`;
a name may also be given in parts, `pose("<object>", "<link>")`.
"""

from collections import namedtuple

import mujoco
import numpy as np

from physhow.sim.physics import joint_tol
from physhow.transforms import mat_to_quat, pose_mul, quat_to_mat

SIGNS = np.array([[x, y, z] for x in (-1.0, 1.0) for y in (-1.0, 1.0) for z in (-1.0, 1.0)])
# A cylinder's rims are each enclosed by a polygon of this many sides (`geom_points`).
RIM_SIDES = 32

# `force` is what `b` exerts on `a`, `normal` points from `a` to `b`, `dist` < 0 is penetration.
Contact = namedtuple("Contact", "a b pos normal force dist")
Robot = namedtuple("Robot", "q width tcp")
Thread = namedtuple("Thread", "engaged depth force stripped")


class Site(namedtuple("Site", "pos quat half")):
    """A named box in the world: centre, orientation and half extents."""

    def contains(self, points):
        """Whether every point (one point or an array of them) lies inside the box."""
        local = (np.atleast_2d(points) - self.pos) @ quat_to_mat(self.quat)
        return bool(np.all(np.abs(local) <= self.half))


class Names:
    """Resolves body, object and joint names of a model to ids."""

    def __init__(self, model):
        self.model = model
        self._bodies = {}

    def body(self, *name):
        """The body id `name` stands for: the body itself, or an object's root body."""
        return min(self.bodies(*name))

    def bodies(self, *name):
        """The body ids `name` stands for: the body itself, or all of an object's bodies,
        root first."""
        name = "/".join(name)
        if name not in self._bodies:
            model, found = self.model, mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, name)
            self._bodies[name] = frozenset([found]) if found >= 0 else frozenset(
                body for body in range(model.nbody) if model.body(body).name.startswith(name + "/"))
            assert self._bodies[name], f"no body or object {name}"
        return self._bodies[name]

    def joint(self, *name):
        found = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "/".join(name))
        assert found >= 0, f"no joint {'/'.join(name)}"
        return found


def geom_points(model, data, geom):
    """World points whose hull encloses a geom: a mesh's vertices, polygons round a cylinder's
    rims, or the corners of any other primitive's bounding box."""
    kind = model.geom_type[geom]
    if kind == mujoco.mjtGeom.mjGEOM_MESH:
        mesh = model.geom_dataid[geom]
        first = model.mesh_vertadr[mesh]
        local = model.mesh_vert[first:first + model.mesh_vertnum[mesh]].astype(float)
    elif kind == mujoco.mjtGeom.mjGEOM_CYLINDER:
        radius, half = model.geom_size[geom][:2]
        angle = np.linspace(0.0, 2.0 * np.pi, RIM_SIDES, endpoint=False)
        rim = radius / np.cos(np.pi / RIM_SIDES) * np.stack([np.cos(angle), np.sin(angle)], axis=1)
        local = np.concatenate([np.column_stack([rim, np.full(RIM_SIDES, end)]) for end in (-half, half)])
    else:
        aabb = model.geom_aabb[geom]
        local = aabb[:3] + SIGNS * aabb[3:]
    return data.geom_xpos[geom] + local @ data.geom_xmat[geom].reshape(3, 3).T


def seat(data, thread):
    """`(depth, radial, tilt)` of a thread bond's part (`physhow.sim.world.Thread`): how far its
    origin stands out of the seat along the axis and off the axis, m, and the angle between its z
    and the axis line, rad."""
    rot = data.xmat[thread.boss].reshape(3, 3)
    local = rot.T @ (data.xpos[thread.part] - data.xpos[thread.boss]) - thread.pos
    depth = float(local @ thread.axis)
    z = rot.T @ data.xmat[thread.part].reshape(3, 3)[:, 2]
    tilt = float(np.arccos(min(1.0, abs(z @ thread.axis))))
    return depth, float(np.linalg.norm(local - depth * thread.axis)), tilt


class State:
    """Read-only readings of a world; `dt` is the time step the physics extension advances by."""

    def __init__(self, world):
        self.world, self.names = world, Names(world.model)
        self.dt = world.model.opt.timestep

    @property
    def vars(self):
        """The world's internal variables, which a physics extension may change in place."""
        return self.world.vars

    @property
    def model(self):
        return self.world.model

    @property
    def data(self):
        return self.world.data

    @property
    def t(self):
        return float(self.data.time)

    def pose(self, *body):
        """`(pos, quat)` of a body's frame in the world."""
        body = self.names.body(*body)
        return self.data.xpos[body].copy(), self.data.xquat[body].copy()

    def vel(self, *body):
        """`(linear, angular)` velocity of a body's frame origin in the world."""
        found = np.zeros(6)
        mujoco.mj_objectVelocity(self.model, self.data, mujoco.mjtObj.mjOBJ_XBODY,
                                 self.names.body(*body), found, 0)
        return found[3:], found[:3]

    def joint(self, *joint):
        """A joint's position, rad or m."""
        joint = self.names.joint(*joint)
        address = self.model.jnt_qposadr[joint]
        return float(self.data.qpos[address])

    def joint_travel(self, *joint):
        """Position for classifying a mechanical setting. Read a slightly compressed stop
        as the stop itself; leave gross overtravel visible. Forces and damage use joint()."""
        value = self.joint(*joint)
        index = self.names.joint(*joint)
        if self.model.jnt_limited[index]:
            low, high = self.model.jnt_range[index]
            if value < low and low - value <= joint_tol(self.model, index):
                return float(low)
            if value > high and value - high <= joint_tol(self.model, index):
                return float(high)
        return value

    def jointvel(self, *joint):
        """A joint's velocity, rad/s or m/s."""
        joint = self.names.joint(*joint)
        return float(self.data.qvel[self.model.jnt_dofadr[joint]])

    def contacts(self, a=None, b=None):
        """Contacts between different bodies as `Contact`s, each oriented so that its `a`
        is in `a` and its `b` in `b` (body or object names; None matches anything)."""
        model, data = self.model, self.data
        mine = None if a is None else self.names.bodies(a)
        theirs = None if b is None else self.names.bodies(b)
        found, wrench = [], np.zeros(6)
        for index in range(data.ncon):
            contact = data.contact[index]
            first, second = (int(model.geom_bodyid[geom]) for geom in contact.geom)
            if first == second:
                continue
            for one, two, sign in ((first, second, 1.0), (second, first, -1.0)):
                if (mine is None or one in mine) and (theirs is None or two in theirs):
                    break
            else:
                continue
            mujoco.mj_contactForce(model, data, index, wrench)
            # The contact frame's normal points from geom1 to geom2; its force acts on geom2.
            frame = contact.frame.reshape(3, 3)
            found.append(Contact(model.body(one).name, model.body(two).name, contact.pos.copy(),
                                 sign * frame[0], -sign * (frame.T @ wrench[:3]), float(contact.dist)))
        return found

    def force(self, on, by=None):
        """The total contact force `by` exerts on `on` (body or object names), N, world frame."""
        return sum((contact.force for contact in self.contacts(on, by)), np.zeros(3))

    def thread(self, bond):
        """`Thread(engaged, depth, force, stripped)` of a thread bond: whether it holds; how far the
        part's origin stands out of its seat along the axis, m; the force the thread bore along the
        axis on the part, averaged over the last control frame, N, positive along the axis; whether
        it has stripped."""
        world = self.world
        thread = world.threads[bond]
        return Thread(bool(self.data.eq_active[thread.weld]), seat(self.data, thread)[0], world.axial[bond],
                      bond in world.stripped)

    def pads_on(self, obj):
        """Whether both of the robot's pads touch `obj` (body or object), to the precision
        MuJoCo measures distances to."""
        model, data = self.model, self.data
        reach = model.opt.ccd_tolerance
        theirs = self._collision_geoms(self.names.bodies(obj))
        return all(any(mujoco.mj_geomDistance(model, data, mine, geom, reach, None) < reach
                       for mine in self._collision_geoms({pad}) for geom in theirs)
                   for pad in self.world.robot.pads)

    def collision_vertices(self, *name):
        """World points whose hull is every collision geom of a body, or of an object's bodies."""
        geoms = self._collision_geoms(self.names.bodies(*name))
        return np.concatenate([geom_points(self.model, self.data, geom) for geom in geoms])

    def site(self, obj, name):
        """The object's named site in the world."""
        link, pos, quat, half = self.world.objects[obj].sites[name]
        pos, quat = pose_mul(self.pose(obj, link), (np.asarray(pos, float), np.asarray(quat, float)))
        return Site(pos, quat, np.asarray(half, float))

    @property
    def robot(self):
        """The robot's configuration, jaw opening and tool pose."""
        robot, data = self.world.robot, self.data
        tcp = data.site_xpos[robot.site].copy(), mat_to_quat(data.site_xmat[robot.site])
        return Robot(np.array(robot.q()), float(robot.width()), tcp)

    def _collision_geoms(self, bodies):
        model = self.model
        return [geom for geom in range(model.ngeom) if model.geom_bodyid[geom] in bodies
                and (model.geom_contype[geom] or model.geom_conaffinity[geom])]


class Forces:
    """The physics extension's write port: forces and torques summed into `qfrc`, cleared each
    physics step and applied as `qfrc_applied`."""

    def __init__(self, world):
        self.model, self.data, self.names = world.model, world.data, Names(world.model)
        self.qfrc = np.zeros(world.model.nv)

    def body(self, body, force, torque=(0.0, 0.0, 0.0), point=None):
        """Apply a world-frame force and torque to a body at a world point, its centre of
        mass by default."""
        body = self.names.body(body)
        point = self.data.xipos[body] if point is None else point
        mujoco.mj_applyFT(self.model, self.data, np.asarray(force, float), np.asarray(torque, float),
                          np.asarray(point, float), body, self.qfrc)

    def joint(self, joint, tau):
        """Apply a generalized force along a hinge or slide joint, N m or N."""
        self.qfrc[self.model.jnt_dofadr[self.names.joint(joint)]] += tau

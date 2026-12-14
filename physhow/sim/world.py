"""The world: a scene instance built into one MuJoCo model and its data; stepping is in
`physhow.sim.stepping`, readings in `physhow.sim.state`."""

import copy
import json
from collections import namedtuple
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.distance import cdist

from physhow import constants
from physhow.deadline import check_deadline
from physhow.robot.kinematics import Robot
from physhow.robot.model import HAND, attach as attach_robot
from physhow.robot.sensors import CAMERAS, Camera
from physhow.sim.objects import Object, exceeds
from physhow.sim.physics import couplings, harden, joint_tol, physics_spec, stops
from physhow.sim.state import Forces, State
from physhow.sim.stepping import Stepping
from physhow.transforms import pose_mul


def _weld(spec, bond):
    """A weld of `bodies[1]` to `bodies[0]`."""
    spec.add_equality(type=mujoco.mjtEq.mjEQ_WELD, objtype=mujoco.mjtObj.mjOBJ_BODY, name=bond["name"],
                      name1=bond["bodies"][0], name2=bond["bodies"][1], active=False)


def _thread(spec, bond):
    """A thread: the follower, a body of `bodies[0]` at `pos` with its z along `axis` (that body's
    frame), turns about the axis (joint `<name>/turn`, against `friction`) and advances along it
    (`<name>/advance`) by `lead` m per radian (the joint equality `<name>/helix`); the part
    `bodies[1]` is welded to it.  While the thread is off, the weld `<name>/rest` holds the
    follower at `pos`, the seat point."""
    name = bond["name"]
    quat = np.zeros(4)
    mujoco.mju_quatZ2Vec(quat, np.asarray(bond["axis"], float))
    # Mass and inertia are the part's, set once the model is compiled (`_followers`).
    follower = spec.body(bond["bodies"][0]).add_body(name=name, pos=bond["pos"], quat=quat, gravcomp=1.0,
                                                     mass=1.0, inertia=[1.0, 1.0, 1.0], explicitinertial=True)
    follower.add_joint(name=f"{name}/advance", type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[0.0, 0.0, 1.0])
    follower.add_joint(name=f"{name}/turn", type=mujoco.mjtJoint.mjJNT_HINGE, axis=[0.0, 0.0, 1.0],
                       frictionloss=bond["friction"])
    spec.add_equality(type=mujoco.mjtEq.mjEQ_JOINT, objtype=mujoco.mjtObj.mjOBJ_JOINT, name=f"{name}/helix",
                      name1=f"{name}/advance", name2=f"{name}/turn", active=False,
                      data=[0.0, bond["lead"]] + [0.0] * (mujoco.mjNEQDATA - 2))
    spec.add_equality(type=mujoco.mjtEq.mjEQ_WELD, objtype=mujoco.mjtObj.mjOBJ_BODY, name=name,
                      name1=name, name2=bond["bodies"][1], active=False)
    spec.add_equality(type=mujoco.mjtEq.mjEQ_WELD, objtype=mujoco.mjtObj.mjOBJ_BODY, name=f"{name}/rest",
                      name1=name, name2=bond["bodies"][0], active=True)


# A thread bond as stepping reads it: its equalities, the follower's joints' qpos and dof
# addresses, the bodies' ids, `pos` and unit `axis` in the boss's frame, `lead`, `length`, `strip`
# (inf where absent) and the other threads at the same place on the same boss.
Thread = namedtuple("Thread", "helix rest weld qpos dofs follower part boss pos axis lead length strip rivals")


def _followers(model, threads):
    """Give each thread's follower the part's mass and the part's inertia about the axis, so the
    helix and the weld are as stiff as a weld on the part (a constraint yields in proportion to
    the inverse inertia it acts on); `{name: Thread}`."""
    found = {}
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    for bond in threads:
        name = bond["name"]
        follower, part = model.body(name).id, model.body(bond["bodies"][1]).id
        axis = data.xmat[follower].reshape(3, 3)[:, 2]
        model.body_mass[follower] = model.body_mass[part]
        model.body_inertia[follower] = np.square(data.ximat[part].reshape(3, 3).T @ axis) @ model.body_inertia[part]
        joints = [model.joint(f"{name}/{joint}").id for joint in ("advance", "turn")]
        rivals = tuple(other["name"] for other in threads if other is not bond
                       and other["bodies"][0] == bond["bodies"][0]
                       and np.linalg.norm(np.subtract(other["pos"], bond["pos"])) <= constants.THREAD_RADIAL)
        found[name] = Thread(model.equality(f"{name}/helix").id, model.equality(f"{name}/rest").id,
                             model.equality(name).id, model.jnt_qposadr[joints], model.jnt_dofadr[joints],
                             follower, part, model.body(bond["bodies"][0]).id, np.asarray(bond["pos"], float),
                             np.asarray(bond["axis"], float) / np.linalg.norm(bond["axis"]), float(bond["lead"]),
                             float(bond["length"]), float(bond.get("strip", np.inf)), rivals)
    return found


def instance(scene):
    """The scene `scene` as one instance: each object's pose in the world, without `on`.  An
    object's `pos`/`quat` are in the frame of the object it is `on` (the world's without)."""
    objects = {entry["name"]: entry for entry in scene["objects"]}
    placed = {}

    def place(name, below=()):
        assert name not in below, f"objects on each other in a cycle: {' on '.join(below + (name,))}"
        if name not in placed:
            entry = objects[name]
            pos, quat = list(map(float, entry["pos"])), list(map(float, entry["quat"]))
            parent = entry.get("on")
            if parent is not None:
                assert parent in objects, f"{name} is on {parent}, which the scene does not list"
                pos, quat = map(np.ndarray.tolist, pose_mul(place(parent, below + (name,)), (np.array(pos), quat)))
            placed[name] = pos, quat
        return placed[name]

    drawn = []
    for name, entry in objects.items():
        pos, quat = place(name)
        joints = {joint: float(value) for joint, value in entry.get("joints", {}).items()}
        drawn.append({**{key: value for key, value in entry.items() if key not in ("on", "joints")},
                      "pos": pos, "quat": quat, **({"joints": joints} if joints else {})})
    return {**scene, "objects": drawn}


class World(Stepping):
    """Objects, robot and bonds in one model; physics at PHYSICS_FREQ, control at CONTROL_FREQ."""

    def __init__(self, scene, physics=None, deadline=float("inf"), sensors=None, root=None):
        """The instance `scene` (`instance`, kept as `config`) with model paths relative to the
        directory `root`, or where `root` is None the instance file at `scene` with model paths
        relative to its directory, under the physics extension module `physics` (or None); the
        robot carries its own cameras and `sensors`, `{name: Camera or site}`."""
        sensors = sensors or {}
        if root is None:
            root, scene = Path(scene).parent, json.loads(Path(scene).read_text())
        self.root = Path(root).resolve()
        self.physics = physics
        self.deadline = deadline
        # Records every control frame once a run sets it (`physhow.sim.stepping.Recorder`).
        self.recorder = None
        # Runs every robot command once a run sets it (`physhow.sim.resume.Resume`).
        self.resume = None
        check_deadline(deadline)
        config = self.config = scene
        # `base` is `[x, y, yaw, lift]`, `q` the arm, `width` the jaw opening.
        placed = config["robot"]
        self.vars = copy.deepcopy({**getattr(physics, "VARS", {}), **config.get("vars", {})})
        spec = physics_spec()
        self.objects = {}
        # `model` is the asset directory, relative to `root`.
        for entry in config["objects"]:
            check_deadline(deadline)
            obj = Object(entry["name"], self.root / entry["model"], entry["fixed"])
            obj.build(spec, entry["pos"], entry["quat"])
            self.objects[obj.name] = obj
        attach_robot(spec, sensors)
        # Each weld bond is off until its variable is true; each thread follows its part (`Stepping._bond`).
        for bond in config.get("bonds", []):
            {"weld": _weld, "thread": _thread}[bond.get("kind", "weld")](spec, bond)
        # The offscreen buffer fits the largest robot camera.
        for sensor in (CAMERAS | sensors).values():
            if isinstance(sensor, Camera):
                width, height = sensor.resolution
                spec.visual.global_.offwidth = max(spec.visual.global_.offwidth, width)
                spec.visual.global_.offheight = max(spec.visual.global_.offheight, height)
        # Objects carry their own friction (`Object`); the robot's is the global one.
        for geom in spec.geoms:
            if geom.contype or geom.conaffinity:
                geom.condim = constants.CONDIM
                geom.margin = constants.GEOM_MARGIN
                if geom.name.partition("/")[0] not in self.objects:
                    geom.friction = constants.GEOM_FRICTION

        check_deadline(deadline)
        self.model = spec.compile()
        self.threads = _followers(self.model, [bond for bond in config.get("bonds", [])
                                               if bond.get("kind") == "thread"])
        # MuJoCo's near plane scales with the model extent; keep it at CAMERA_NEAR in metres.
        self.model.vis.map.znear = constants.CAMERA_NEAR / self.model.stat.extent
        # Caches of `body_ids` and `free_address`.
        self._body_ids, self._free_addresses = {}, {}
        check_deadline(deadline)
        self.data = mujoco.MjData(self.model)
        self._stops = stops(self.model)
        self._couplings = couplings(self.model)
        self.substeps = round(constants.CONTROL_DT / constants.PHYSICS_DT)

        for obj in self.objects.values():
            obj.bind(self.model)
        harden(self.model)
        for obj in self.objects.values():
            for joint, info in obj.joint_info.items():
                if not info.get("mimic"):
                    obj.set_joint_values(self.data.qpos, joint,
                                         self.data.qpos[obj.joints[joint].address])
        for entry in config["objects"]:
            check_deadline(deadline)
            for joint, value in entry.get("joints", {}).items():
                self.objects[entry["name"]].set_joint_values(self.data.qpos, joint, value)
        self.robot = Robot(self)
        self.robot.put(self.data.qpos, np.concatenate([placed["base"], placed["q"]]))
        self.robot.put_width(self.data.qpos, placed["width"])
        self.data.ctrl[self.robot.gripper_actuator] = HAND.goal(placed["width"])
        # Current action targets (`action`) and the previous frame's target (`_held_q`).
        self._target_q = self._held_q = self.robot.q().copy()
        self._target_width = float(placed["width"])
        self._skip = 0.0
        # Drives saturated in the current frame; external joint torques over the last frame
        # and the tool wrench they imply (`collision`).
        self.strained = np.zeros(self.robot.nq, bool)
        self.felt = np.zeros(self.robot.nq), np.zeros(6)
        self._bonds = {bond["name"]: self.model.equality(bond["name"]).id for bond in config.get("bonds", [])
                       if bond.get("kind", "weld") == "weld"}
        self._bond_ids = np.array(list(self._bonds.values()), int)
        for name in self._bonds:
            assert name in self.vars, f"bond {name} has no variable {name} in physics.VARS or the scene's vars"
        # Each thread's axial force averaged over the last control frame, N, and the stripped threads.
        self.axial = dict.fromkeys(self.threads, 0.0)
        self.stripped = set()
        # The physics extension's read and write ports.
        self.state, self.forces = State(self), Forces(self)

        # Stillness is read from each object's root body and each object joint with its tolerance.
        self._root_bodies = np.array(
            [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, obj.links[obj.root_link])
             for obj in self.objects.values()], int)
        self._object_names = list(self.objects)
        refs = [ref for obj in self.objects.values() for ref in obj.joints.values()]
        self._joint_names = [f"{name}/{joint}" for name, obj in self.objects.items()
                             for joint in obj.joints]
        self._joint_qadr = np.array([ref.address for ref in refs], int)
        self._joint_tol = np.array([joint_tol(self.model, ref.id) for ref in refs])
        # Index into `_object_names` of each body's object, -1 for none.
        self._body_object = np.full(self.model.nbody, -1, int)
        for index, name in enumerate(self._object_names):
            self._body_object[list(self.body_ids(name))] = index

        self._bond(start=True)
        self.forward_checked("initial", 0)
        # The lowest point of any fixed object, m; anything wholly below it is falling.
        owner = self._body_object[self.model.geom_bodyid]
        fixed = np.array([self.objects[name].fixed for name in self._object_names], bool)[owner] & (owner >= 0)
        self._bottom = float(np.min(self.data.geom_xpos[fixed, 2] - self.model.geom_rbound[fixed]))

    def snapshot(self):
        """The world as it stands as an instance (`instance`, as `config` holds one): each object's
        root pose and leading joint values, and the variables; robot and bonds as `config` has them."""
        self.forward()
        objects = []
        for entry in self.config["objects"]:
            obj = self.objects[entry["name"]]
            body = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, obj.links[obj.root_link])
            joints = {joint: float(self.data.qpos[ref.address]) for joint, ref in obj.joints.items()
                      if not obj.joint_info[joint].get("mimic")}
            objects.append({**{key: value for key, value in entry.items() if key != "joints"},
                            "pos": self.data.xpos[body].tolist(), "quat": self.data.xquat[body].tolist(),
                            **({"joints": joints} if joints else {})})
        return {**copy.deepcopy(self.config), "objects": objects, "vars": copy.deepcopy(self.vars)}

    @property
    def action(self):
        """The current action: configuration targets, jaw target, grip force and `skip` (`step_frame`)."""
        return np.concatenate([self._target_q, [self._target_width, self.robot.grip_force, self._skip]])

    @property
    def action_columns(self):
        """Column names of `action`."""
        return self.robot.names + ("width", "force", "skip")

    def body_ids(self, obj):
        """The body ids of one object's links."""
        if obj not in self._body_ids:
            self._body_ids[obj] = frozenset(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, body)
                                            for body in self.objects[obj].links.values())
        return self._body_ids[obj]

    def free_address(self, obj):
        """The qpos address of a movable object's free joint."""
        if obj not in self._free_addresses:
            jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"{obj}/root")
            self._free_addresses[obj] = int(self.model.jnt_qposadr[jid])
        return self._free_addresses[obj]

    def body_name(self, geom):
        """The name of the body one geom belongs to."""
        return mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY,
                                 int(self.model.geom_bodyid[geom]))

    def overlaps(self):
        """`(geom, geom, depth)` of collision geom pairs of two objects overlapping by more than
        GEOM_TOL, deepest first; leaves the data forwarded."""
        return self._deepest(lambda owners, robot: (owners >= 0).all() and owners[0] != owners[1])

    def robot_overlaps(self):
        """`overlaps` between the robot and objects."""
        return self._deepest(lambda owners, robot: robot.sum() == 1 and owners[~robot][0] >= 0)

    def fixed_overlaps(self):
        """`overlaps` between the static collision geoms of two objects (`_static_distances`)."""
        return self._ranked((pair, distance) for *pair, distance in self._static_distances())

    def unsupported(self):
        """The fixed objects no chain of touching fixed objects (static collision geoms within
        GEOM_TOL, `_static_distances`) joins to a grounded one, whose lowest static collision point
        is within GEOM_TOL of the lowest of all."""
        static = self._static_geoms()
        owner = self._body_object[self.model.geom_bodyid[static]]
        # Each geom's lowest point by its bounding box.
        up = self.data.geom_xmat[static, 6:9]
        aabb = self.model.geom_aabb[static]
        low = (self.data.geom_xpos[static, 2] + np.einsum("ij,ij->i", up, aabb[:, :3])
               - np.einsum("ij,ij->i", np.abs(up), aabb[:, 3:]))
        lowest = np.full(len(self._object_names), np.inf)
        np.minimum.at(lowest, owner, low)
        reached = set(np.flatnonzero(~exceeds(self.model, lowest - lowest.min(), constants.GEOM_TOL)))
        touching = [self._body_object[self.model.geom_bodyid[[one, two]]]
                    for one, two, distance in self._static_distances()
                    if not exceeds(self.model, distance, constants.GEOM_TOL)]
        while (grown := reached | {other for pair in touching if set(pair) & reached for other in pair}) != reached:
            reached = grown
        return [name for index, name in enumerate(self._object_names)
                if self.objects[name].fixed and index not in reached]

    def _static_geoms(self):
        """The collision geoms of objects on bodies welded to the world."""
        body = self.model.geom_bodyid
        return np.flatnonzero((self._body_object[body] >= 0) & (self.model.body_weldid[body] == 0)
                              & (self.model.geom_group == constants.COLLISION_GROUP))

    def _static_distances(self):
        """`(geom, geom, distance)` of `_static_geoms` pairs of two objects whose bounding spheres
        are within 2 GEOM_TOL, by `mj_geomDistance` (at most 2 GEOM_TOL): MuJoCo never collides
        two bodies welded to the world."""
        static = self._static_geoms()
        owner = self._body_object[self.model.geom_bodyid[static]]
        reach = 2.0 * constants.GEOM_TOL
        centre, radius = self.data.geom_xpos[static], self.model.geom_rbound[static]
        gap = cdist(centre, centre) - radius[:, None] - radius[None]
        ones, twos = np.nonzero(np.triu((gap <= reach) & (owner[:, None] != owner[None])))
        return [(int(one), int(two), mujoco.mj_geomDistance(self.model, self.data, int(one), int(two), reach, None))
                for one, two in zip(static[ones], static[twos])]

    def _deepest(self, counted):
        """Geom pairs overlapping by more than GEOM_TOL that `counted(owners, robot)` accepts
        (each body's object index, -1 for none, and whether it is the robot's), deepest first."""
        self.forward()
        found = []
        for contact in self.data.contact[:self.data.ncon]:
            bodies = self.model.geom_bodyid[contact.geom]
            if counted(self._body_object[bodies], np.isin(bodies, list(self.robot.bodies))):
                found.append((contact.geom, contact.dist))
        return self._ranked(found)

    def _ranked(self, found):
        """`(geom, geom, depth)` of the `(geoms, distance)` in `found` overlapping by more than
        GEOM_TOL, one per pair at its deepest, deepest first."""
        deepest = {}
        for geoms, distance in found:
            if not exceeds(self.model, -distance, constants.GEOM_TOL):
                continue
            # Unnamed geoms (the robot's) go by their body's name.
            pair = tuple(sorted(self.model.geom(int(geom)).name or self.body_name(int(geom)) for geom in geoms))
            deepest[pair] = max(deepest.get(pair, 0.0), -float(distance))
        return sorted(((*pair, depth) for pair, depth in deepest.items()), key=lambda one: -one[2])

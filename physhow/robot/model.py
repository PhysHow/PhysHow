"""The robot: a Franka Emika Panda with the Franka Hand on an Omron LD-60-shaped chassis whose
round mast lifts the arm; its parameters, names and MuJoCo model.  The hand frame has +z along the approach and
+y along the closing axis."""

import math
from dataclasses import dataclass

import mujoco
import numpy as np

from physhow import constants
from physhow.robot.sensors import CAMERAS, Camera

# Menagerie's models draw in geom group 2 and collide in group 3.
MENAGERIE_VISUAL_GROUP = 2
# How far each stage of the mast stays inside the one below it at full lift, m.
STAGE_OVERLAP = 0.05
# How far each sleeve's top stands below that of the stage it holds with the lift down, so
# their faces do not coincide, m.
SLEEVE_STEP = 0.001
# The two greys the nested stages of the mast alternate in.
STAGE_GREYS = ([0.80, 0.80, 0.82, 1.0], [0.70, 0.70, 0.72, 1.0])
JOINT_KINDS = {"slide": mujoco.mjtJoint.mjJNT_SLIDE, "hinge": mujoco.mjtJoint.mjJNT_HINGE}


@dataclass(frozen=True, eq=False)
class Dof:
    """A rigidly tracked chassis joint: `"slide"` along `axis` (m) or `"hinge"` about it (rad);
    `range` None where unbounded; `force` the drive limit; `vel_max`, `acc_max` timing caps."""
    name: str
    kind: str
    axis: tuple
    range: tuple | None
    force: float
    vel_max: float
    acc_max: float

    @property
    def joint(self):
        return "base_" + self.name


@dataclass(frozen=True, eq=False)
class Arm:
    name: str
    model: str
    joints: tuple
    # The body the hand is bolted to.
    flange: str
    home: np.ndarray
    # Rated joint torques, N m.
    torque: np.ndarray
    # Rated payload at the flange, kg.
    payload: float
    # Caps paths are timed to, rad/s and rad/s^2.
    vel_max: np.ndarray
    acc_max: np.ndarray
    reach: float
    # External force at the tool at which the collision reflex stops the arm, N.
    reflex_force: float
    # Joint impedance, N m/rad and N m s/rad.
    stiffness: np.ndarray
    damping: np.ndarray

    def spec(self):
        """The arm's MJCF without its keyframes, actuators and gravity compensation."""
        spec = mujoco.MjSpec.from_file(self.model)
        for element in [*spec.keys, *spec.actuators]:
            spec.delete(element)
        for body in spec.bodies:
            body.gravcomp = 0.0
        return spec


@dataclass(frozen=True, eq=False)
class Chassis:
    """A box of half extents `half`, drawn by `meshes` (`(file, rgba)`), `gap` above z = 0 on
    planar joints `drive` (x, y, yaw) about the arm's vertical axis, its centre `behind` that
    axis.  A round mast on the vertical slide `lift` carries the arm on its top face, level with
    the box's top with the lift down.  The mast's axis stands `column_behind` the arm's; it
    telescopes out of `sleeves` nested sleeves, visual only, each rising an even share of the
    lift, their radii stepping evenly from `column_radius` (outermost) to the mast's
    `mast_radius`."""
    drive: tuple
    lift: Dof
    half: np.ndarray
    meshes: tuple
    mass: float
    gap: float
    behind: float
    column_behind: float
    column_radius: float
    mast_radius: float
    lift_mass: float
    # How much dearer a metre or radian of drive is than a radian of arm in the IK.
    ik_weight: float

    @property
    def dofs(self):
        return self.drive + (self.lift,)

    @property
    def shoulder(self):
        """Height of the arm's base above z = 0 with the lift down, m."""
        return self.gap + 2.0 * self.half[2]

    @property
    def sleeves(self):
        """How many sleeves the mast telescopes out of: enough that every stage, as tall as the
        box, keeps STAGE_OVERLAP inside the one below at full lift."""
        return math.ceil(self.lift.range[1] / (2.0 * self.half[2] - STAGE_OVERLAP)) - 1

    def sleeve_rise(self, index):
        """How far sleeve `index` (0 outermost) rises per metre of lift."""
        return (index + 1) / (self.sleeves + 1)

    def sleeve_radius(self, index):
        """The radius of sleeve `index` (0 outermost), m."""
        return self.column_radius - index * (self.column_radius - self.mast_radius) / self.sleeves

    def build(self, spec, prefix):
        """Add the chassis and mast to `spec`; return the chassis body and the arm's mounting frame."""
        chassis = spec.worldbody.add_body(name=prefix + "chassis")
        half, cylinder = self.half, mujoco.mjtGeom.mjGEOM_CYLINDER
        visual = dict(mass=0.0, contype=0, conaffinity=0, group=constants.VISUAL_GROUP)
        centre = [-self.behind, 0.0, self.gap + half[2]]
        chassis.add_geom(name=prefix + "chassis", type=mujoco.mjtGeom.mjGEOM_BOX, pos=centre, size=half,
                         mass=self.mass, group=constants.COLLISION_GROUP)
        for index, (path, rgba) in enumerate(self.meshes):
            spec.add_mesh(name=prefix + f"chassis{index}", file=str(path))
            chassis.add_geom(name=prefix + f"chassis{index}_visual", type=mujoco.mjtGeom.mjGEOM_MESH,
                             meshname=prefix + f"chassis{index}", pos=centre, rgba=rgba, **visual)
        # The mast's frame is the arm's mounting face; the column hangs below it inside the chassis.
        mast = chassis.add_body(name=prefix + "mast", pos=[0.0, 0.0, self.shoulder])
        column = [self.mast_radius, half[2], 0.0]
        mast.add_geom(name=prefix + "mast", type=cylinder, pos=[-self.column_behind, 0.0, -half[2]],
                      size=column, mass=self.lift_mass, group=constants.COLLISION_GROUP)
        mast.add_geom(name=prefix + "mast_visual", type=cylinder, pos=[-self.column_behind, 0.0, -half[2]],
                      size=column, rgba=STAGE_GREYS[self.sleeves % 2], **visual)
        # The sleeves stand inside the chassis with the lift down; `Robot.dress` raises them.
        for index in range(self.sleeves):
            sleeve = half[2] - SLEEVE_STEP * (self.sleeves - index) / 2.0
            chassis.add_geom(name=prefix + f"sleeve{index}_visual", type=cylinder,
                             pos=[-self.column_behind, 0.0, self.gap + sleeve],
                             size=[self.sleeve_radius(index), sleeve, 0.0], rgba=STAGE_GREYS[index % 2], **visual)
        for dof, carrier in [*((dof, chassis) for dof in self.drive), (self.lift, mast)]:
            joint = carrier.add_joint(name=prefix + dof.joint, type=JOINT_KINDS[dof.kind], axis=list(dof.axis))
            joint.limited = mujoco.mjtLimited.mjLIMITED_FALSE if dof.range is None else mujoco.mjtLimited.mjLIMITED_TRUE
            if dof.range is not None:
                joint.range = list(dof.range)
            actuator = spec.add_actuator(
                name=prefix + dof.joint, trntype=mujoco.mjtTrn.mjTRN_JOINT, target=prefix + dof.joint,
                gaintype=mujoco.mjtGain.mjGAIN_FIXED, gainprm=[1.0] + [0.0] * 9,
                biastype=mujoco.mjtBias.mjBIAS_NONE, biasprm=[0.0] * 10)
            actuator.ctrlrange = actuator.forcerange = [-dof.force, dof.force]
        return chassis, mast.add_frame()


@dataclass(frozen=True, eq=False)
class Hand:
    """A parallel jaw: two fingers on slides `joints`, each 0 (shut) to `max_width`/2, driven by
    a position servo on the opening (gains `kp`, `kd`, force limit the grip force)."""
    model: str
    hand: str
    pads: tuple
    joints: tuple
    max_width: float
    grip_force: float
    # Distance from the hand frame to the point between the fingertips, m.
    tcp_offset: float
    # How deep the pads take a bite, m.
    depth: float
    # How far the shut fingertips stand beyond the TCP along +z, m.
    fingertip_standout: float
    mass: float
    # Rated speed of each finger, m/s.
    speed: float
    kp: float = 2000.0
    kd: float = 100.0

    def spec(self):
        """The hand's MJCF without actuator, tendon and keyframes; the fingers excluded from
        contact with each other (their slide stops are where they meet)."""
        spec = mujoco.MjSpec.from_file(self.model)
        for actuator in list(spec.actuators):
            if actuator.trntype == mujoco.mjtTrn.mjTRN_TENDON:
                spec.delete(spec.tendon(actuator.target))
            spec.delete(actuator)
        for key in list(spec.keys):
            spec.delete(key)
        for body in spec.bodies:
            body.gravcomp = 0.0
        first, second = ([body, *body.find_all(mujoco.mjtObj.mjOBJ_BODY)]
                         for body in (spec.joint(joint).parent for joint in self.joints))
        for one in first:
            for two in second:
                spec.add_exclude(bodyname1=one.name, bodyname2=two.name)
        return spec

    @property
    def tcp(self):
        """The tool frame in the hand frame, `(pos, quat)`."""
        return np.array([0.0, 0.0, self.tcp_offset]), np.array([1.0, 0.0, 0.0, 0.0])

    @property
    def rate(self):
        """How fast the servo's target opening moves, m/s: both fingers at rated speed."""
        return 2.0 * self.speed

    @property
    def shut(self):
        """The servo target for a shut jaw: past zero by the grip force over `kp`, so it
        squeezes whatever it closes on with the grip force."""
        return -self.grip_force / self.kp

    def goal(self, command):
        """The servo target a jaw command comes to, m: 0 shuts the jaw."""
        return min(command, self.max_width) if command > 0.0 else self.shut

    def seconds(self, start, command):
        """How long the target takes from `start` to `command`'s goal, s."""
        return abs(self.goal(command) - start) / self.rate

    def travel(self, width):
        """Each finger's slide at opening `width`."""
        return np.full(len(self.joints), width / len(self.joints))


# MuJoCo Menagerie's Franka Emika Panda arm and hand.
PANDA = constants.CODE_ROOT / "assets" / "robot" / "panda"
# robosuite's Omron LD-60 visual meshes and the colours of their materials.
OMRON = constants.CODE_ROOT / "assets" / "robot" / "omron"
OMRON_RGBA = ([0.627, 0.627, 0.627, 1.0], [0.098, 0.090, 0.106, 1.0], [0.725, 0.725, 0.725, 1.0],
              [0.502, 0.502, 0.502, 1.0], [0.745, 0.745, 0.745, 1.0], [1.0, 1.0, 1.0, 1.0],
              [0.792, 0.820, 0.925, 1.0], [0.251, 0.251, 0.251, 1.0])

ARM = Arm(name="Franka Emika Panda",
          model=str(PANDA / "panda_nohand.xml"),
          joints=tuple(f"joint{i}" for i in range(1, 8)),
          flange="attachment",
          home=np.array([0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785]),
          torque=np.array([87.0, 87.0, 87.0, 87.0, 12.0, 12.0, 12.0]),
          payload=3.0,
          # Working caps below the datasheet limits (2.175-2.61 rad/s, 7.5-20 rad/s^2).
          vel_max=np.full(7, 1.0), acc_max=np.full(7, 2.0),
          reach=0.855,
          reflex_force=150.0,
          # libfranka's joint_impedance_control example.
          stiffness=np.array([600.0, 600.0, 600.0, 600.0, 250.0, 150.0, 50.0]),
          damping=np.array([50.0, 50.0, 50.0, 20.0, 20.0, 20.0, 10.0]))

CHASSIS = Chassis(drive=(Dof("x", "slide", (1.0, 0.0, 0.0), None, force=300.0, vel_max=0.5, acc_max=0.5),
                         Dof("y", "slide", (0.0, 1.0, 0.0), None, force=300.0, vel_max=0.5, acc_max=0.5),
                         Dof("yaw", "hinge", (0.0, 0.0, 1.0), None, force=100.0, vel_max=1.0, acc_max=1.0)),
                  lift=Dof("lift", "slide", (0.0, 0.0, 1.0), (0.0, 1.0), force=600.0, vel_max=0.3, acc_max=0.5),
                  half=np.array([0.35, 0.25, 0.19]),
                  meshes=tuple((OMRON / f"omron_{index}.obj", rgba) for index, rgba in enumerate(OMRON_RGBA)),
                  mass=40.0, gap=0.01, behind=0.20,
                  # robosuite's omron_mobile_base: the column 0.05 m behind the mount, its stages
                  # 0.12 m (fixed) to 0.1125 m (carrier) in radius.
                  column_behind=0.05, column_radius=0.12, mast_radius=0.1125,
                  lift_mass=10.0, ik_weight=3.0)

HAND = Hand(model=str(PANDA / "hand.xml"),
            hand="hand", pads=("left_finger", "right_finger"), joints=("finger_joint1", "finger_joint2"),
            max_width=0.08,
            # Franka Hand datasheet: continuous grasping force, mass, 50 mm/s per finger.
            grip_force=70.0,
            tcp_offset=0.1034,
            depth=0.04,
            # The pad box reaches z = 0.1114 in the hand frame.
            fingertip_standout=0.008,
            mass=0.73,
            speed=0.05)

# What the hand carries at most, kg.
PAYLOAD = ARM.payload - HAND.mass


ROBOT = "robot"
PREFIX = ROBOT + "/"
TCP_SITE = "tcp"
# The jaw's servo, and the tendon whose length is the opening.
SERVO = "gripper"
WIDTH_TENDON = "width"

# The configuration's entries (chassis x, y, yaw, lift, then the arm), and each group's indices.
NAMES = tuple(dof.joint for dof in CHASSIS.dofs) + ARM.joints
GROUPS = {"drive": np.arange(3), "posture": np.arange(3, 4), "arm": np.arange(4, 4 + len(ARM.joints))}


def spec(option):
    """The arm with the hand on its flange, torque-driven joints and the jaw's position servo."""
    robot, hand = ARM.spec(), HAND.spec()
    robot.option = hand.option = option
    # The arm's and the hand's materials may share names.
    for geom in hand.geoms:
        if geom.material:
            geom.material = f"{HAND.hand}/{geom.material}"
    for material in hand.materials:
        material.name = f"{HAND.hand}/{material.name}"
    tendon = hand.add_tendon(name=WIDTH_TENDON)
    for joint in HAND.joints:
        tendon.wrap_joint(joint, 1.0)
    robot.attach(hand, prefix="", frame=robot.body(ARM.flange).add_frame())
    tcp_pos, tcp_quat = HAND.tcp
    robot.body(HAND.hand).add_site(name=TCP_SITE, pos=tcp_pos, quat=tcp_quat)
    for geom in robot.geoms:
        geom.group = constants.VISUAL_GROUP if geom.group == MENAGERIE_VISUAL_GROUP else constants.COLLISION_GROUP

    for joint, torque in zip(ARM.joints, ARM.torque):
        actuator = robot.add_actuator(
            name=joint, trntype=mujoco.mjtTrn.mjTRN_JOINT, target=joint,
            gaintype=mujoco.mjtGain.mjGAIN_FIXED, gainprm=[1.0] + [0.0] * 9,
            biastype=mujoco.mjtBias.mjBIAS_NONE, biasprm=[0.0] * 10)
        actuator.ctrlrange = actuator.forcerange = [-torque, torque]

    # The jaw: a position servo on the opening; `Control.actuate` moves its target.
    servo = robot.add_actuator(
        name=SERVO, trntype=mujoco.mjtTrn.mjTRN_TENDON, target=WIDTH_TENDON,
        gaintype=mujoco.mjtGain.mjGAIN_FIXED, biastype=mujoco.mjtBias.mjBIAS_AFFINE,
        gainprm=[HAND.kp] + [0.0] * 9, biasprm=[0.0, -HAND.kp, -HAND.kd] + [0.0] * 7)
    servo.ctrlrange = [HAND.shut, HAND.max_width]
    servo.forcerange = [-HAND.grip_force, HAND.grip_force]
    return robot


def exclude_adjacent(spec, root):
    """Keep every rigid group under `root` out of contact with the group it hangs from."""
    def weld(body):
        while not body.joints and body.parent.name != "world":
            body = body.parent
        return body

    bodies = [root, *root.find_all(mujoco.mjtObj.mjOBJ_BODY)]
    members = {}
    for body in bodies:
        members.setdefault(weld(body).name, []).append(body.name)
    for body in bodies:
        if body.joints and body.parent.name != "world":
            for one in members[weld(body.parent).name]:
                for two in members[body.name]:
                    spec.add_exclude(bodyname1=one, bodyname2=two)


def attach(world_spec, sensors):
    """Add the robot to `world_spec` with its own cameras and the further `sensors`,
    `{name: Camera or site}`."""
    root, frame = CHASSIS.build(world_spec, PREFIX)
    world_spec.attach(spec(world_spec.option), prefix=PREFIX, frame=frame)
    exclude_adjacent(world_spec, root)
    for name, sensor in (CAMERAS | sensors).items():
        carrier = world_spec.body(PREFIX + sensor.body)
        if isinstance(sensor, Camera):
            carrier.add_camera(name=PREFIX + name, pos=sensor.pos, quat=sensor.quat, fovy=sensor.fovy,
                               resolution=sensor.resolution)
        else:
            carrier.add_site(name=PREFIX + name, pos=sensor.pos, quat=sensor.quat)

"""Physical, control, planning and judging constants, and paths of outside resources."""

import os
from pathlib import Path

import numpy as np

# paths
CODE_ROOT = Path(__file__).resolve().parent.parent
STUDIO = Path(os.environ.get("PHYSHOW_STUDIO", CODE_ROOT / "PhysHow-Studio")).resolve()

# sim
PHYSICS_FREQ = 720.0
CONTROL_FREQ = 30.0
# How many times real time `video.mp4` plays: it shows every VIDEO_SPEED-th control frame at the control rate.
VIDEO_SPEED = 3
PHYSICS_DT = 1.0 / PHYSICS_FREQ
CONTROL_DT = 1.0 / CONTROL_FREQ
GRAVITY = 9.81
# The most a joint spring's omega * PHYSICS_DT may be: explicit integration of a spring diverges past 2.
SPRING_STEP = 1.0

# Contact model: elliptic cones, near-rigid tangential response, rolling friction everywhere.
IMPRATIO = 100.0
CONDIM = 6
GEOM_MARGIN = 0.0
# Sliding, torsional and rolling friction of every collision geom.
GEOM_FRICTION = (1.0, 0.005, 0.0001)
# Every constraint: critically damped over two physics steps, impedance 0.99 -> 0.999 over 0.1 mm.
SOLREF = (2.0 * PHYSICS_DT, 1.0)
SOLIMP = (0.99, 0.999, 1e-4, 0.5, 2.0)
# A thread bond holds a part whose origin lies within THREAD_RADIAL of the axis and between seat
# (less THREAD_AXIAL) and mouth, its z within THREAD_TILT of the axis; it lets go THREAD_AXIAL
# past the mouth.
THREAD_RADIAL = 0.003
THREAD_AXIAL = 0.001
THREAD_TILT = np.radians(5.0)
# Overlap between two solids beyond this counts as interpenetration, m.
GEOM_TOL = 1e-3
# Arena memory preallocated per MjData, bytes.
ARENA_MEMORY = 256 * 1024 * 1024

# Geom groups: collision pieces are hidden, visual meshes are drawn.
COLLISION_GROUP = 0
VISUAL_GROUP = 1
# Camera near plane, m.
CAMERA_NEAR = 0.005

# robot
# Critically damped tracking bandwidth of joints without declared impedance, rad/s.
TRACKING_BANDWIDTH = 20.0
# Damped least squares inverse kinematics.
IK_DAMPING = 1e-3
IK_STEP_MAX = 0.2
IK_ITERATIONS = 120
# IK position tolerance, m, and rotation tolerance, rad.
RESOLUTION = 1e-4
IK_TOL_ROT = 1e-3

# plan
# Joint-space distance between collision checks along a planned motion, rad or m.
PLAN_STEP = 0.01
# RRT-Connect time after which a motion with no path found fails, s.
MOTION_TIMEOUT = 5.0

# judge
# Pose tolerance, m and rad.
POSE_TOL_POS = 0.005
POSE_TOL_ROT = np.radians(5.0)
# Joint value tolerance: hinge, rad; slide, m.
HINGE_TOL = np.radians(2.0)
SLIDE_TOL = 0.002

# run
# Seconds everything must stay within POSE_TOL_* / joint tolerances to count as still.
STABLE_SECONDS = 1.0
# Change of a numeric internal variable (`s.vars`) across that window counted as none.
VAR_TOL = 1e-5
# A run draws the scene with seeds 0 .. SEEDS - 1; the environment is valid where all of them
# pass V2–V4.  A seed tries up to SCENE_DRAWS draws for one that passes V2.
SEEDS = 5
SCENE_DRAWS = 20

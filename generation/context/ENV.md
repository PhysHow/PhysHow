# Writing an Environment

An environment is one directory, `{{paths.env}}`: the objects a mobile Franka Panda acts on and the distribution of scenes they start in, a language instruction, a goal and rules of damage judged from the physical state alone, and a demonstration program that achieves the goal from every scene drawn. This is the full contract for its files, the readings and commands a program can use, and the tools that build and check it.

```
{{paths.env}}/
  assets/<model>/program.py   a Blender program; builds model.json, meshes/, textures/, model.blend beside it
  scene.json                  the nominal scene
  scene.py                    `draw`: one initial state of the distribution per call
  task.pddl                   instruction, objects, goal, rules
  predicates.py               the task's predicates
  physics.py                  the physics extension, only where rigid-body physics cannot express the task
  solution.py                 the demonstration
  results/                    written by `python -m physhow.run` and `python -m generation.render`
```

Units are metres, kilograms, seconds and radians. The world is Z-up and every quaternion is `(w, x, y, z)`. Task code uses `physhow`, NumPy, SciPy and the standard library. Asset programs run in Blender and import `generation.author`. Keep each environment self-contained.

## Assets: `assets/<model>/program.py`

Each model is a Blender program built with `generation.author`:

```python
import generation.author as fa

fa.parameters()                                   # first call: starts the asset
wood = fa.material("wood", (0.8, 0.6, 0.3), 500.0)
body = fa.part("body")                            # the root part, at the asset's origin
fa.box(body, "cube", (0.05, 0.05, 0.05), wood)    # the visual and its collision piece
fa.export()                                       # last call: writes the files
```

`python -m generation.build {{paths.env}}/assets/<model>` runs it and writes `model.json`, `meshes/`, `textures/` and `model.blend` into the same directory. `model.blend` holds the visuals with the program's material nodes intact, for Cycles inspection. Draw the asset in the pose it rests in. A new asset has its front facing −y, its right side +x and its top +z (Blender's front view looks at its front).

- `material(name, color, density, *, friction=None, shader=None)`: `color` is RGB in [0, 1], `density` is kg/m³, `friction` is the sliding friction of the collision pieces of visuals made of it (None: the global 1.0). `shader(nodes, links)` builds Blender shader nodes and returns the socket fed to Base Color; it is baked into the texture.
- `part(name, parent=None, joint=None, at=(0, 0, 0))`: the first part is the root and sits at the origin. A later part hangs on `parent` by `joint`, or is welded to it with its frame at `at` when `joint` is None. Positions are in the parent part's frame; every part frame keeps the asset's axes. The part's name is also its link name and the name of the joint that moves it.
- `Hinge(axis, anchor, range=None, *, damping=0.0, friction=0.0, stiffness=0.0, springref=0.0, mimic=None)` and `Slide(...)` with the same arguments: `anchor` is the part's frame origin, `range` the travel in rad or m, ended by hard stops, `friction` a constant resisting torque or force, `damping` a resistance proportional to speed. `mimic=Mimic(joint, multiplier=1.0, offset=0.0)` makes the joint follow another.
- Shapes draw a visual and its collision pieces from the same dimensions, in the part's frame. `{{paths.code}}/generation/author/shapes.py` documents every argument.
  - `box(part, name, size, material, at=(0, 0, 0), quat=(1, 0, 0, 0))`: full extents `size`.
  - `panels(part, name, boxes, material)`: axis-aligned boxes `(centre, full size)` as one visual; they must not overlap.
  - `box_shell(part, name, size, wall, material, at=(0, 0, 0), open="+z", bottom=None)`: an open box, face `open` missing.
  - `cylinder(part, name, radius, length, material, at=(0, 0, 0), axis=(0, 0, 1))`.
  - `sphere(part, name, radius, material, at=(0, 0, 0))`.
  - `capsule(part, name, radius, start, end, material)`: round the segment between its end centres.
  - `block(part, name, points, material)`: the convex hull of `points`.
  - `revolve_solid(part, name, profile, material, at=(0, 0, 0), axis=(0, 0, 1))`: `profile` is `(r, z)` bottom to top.
  - `revolve_shell(part, name, profile, wall, bottom, material, at=(0, 0, 0), lip="round")`: a vessel open at the top, outer `profile` from z = 0.
  - `sweep(part, name, path, radius, material, ends="flat")`: a round bar along the polyline `path`.
- Other shapes: `mesh_object(name, vertices, faces, material)` makes a closed mesh, `visual(part, obj)` hangs it on a part, and `collide(part, of, kind, ...)` adds a convex collision piece to visual `of`: `"box"`, `"sphere"`, `"capsule"` or `"cylinder"` with MuJoCo `size` (half extents), `pos`, `quat`; `"hull"` with `points`; `"mesh"` with a closed convex `mesh`.
- `site(part, name, pos, quat, half)`: a named box (half extents `half`) that predicates read with `s.site(obj, name)`.
- `exclude(a, b)`: parts `a` and `b` never collide. Parts welded together (no joint between them) never collide with each other; every other pair of parts collides, including the two parts on either side of a joint.
- `bounds(name)`: `(low, high)` of a visual or of a part's visuals.
- `parameters(**declared)` takes `Length(min, max, default)`, `Count(min, max, default)`, `Choice(values, default)` and `Depends(on, **ranges)`, and returns their values; `generation.build` uses the defaults.

Each link's density is the volume-weighted average of its visuals' material densities. MuJoCo multiplies it by the sum of the collision piece volumes, counting overlaps twice. For a link without collision pieces, the exporter records the sum of the visual masses in `inertial.mass` in `model.json`, alongside `com` and `inertia` ordered as `xx yy zz xy xz yz`.

The limits an object sets on the robot's travel and force are in the asset: a joint `range` where the real part stops, joint `friction` where it is stiff or slips (a cap too tight to turn), `damping` where it resists speed, a solid bottom under what rests on it. A stop holds against 150 N, the force at which the robot's collision reflex fires: a joint's `range` does, and a collision piece is thick enough that the hand does not push through it.

V1 checks that the visual surface and the collision pieces (each taken as its convex hull) lie within 1 mm of each other both ways. Use the measured gaps to refine collision pieces.

## `scene.json`

```json
{"robot": {"base": [0.0, 0.0, 0.0, 0.3], "q": [0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785], "width": 0.08},
 "objects": [{"name": "alarm", "model": "assets/smoke_alarm", "pos": [0.7, 0.0, 0.75], "quat": [1, 0, 0, 0],
              "fixed": false, "joints": {"lid": 0.0}}],
 "bonds": [{"name": "lid_latch", "bodies": ["alarm/shell", "alarm/lid"]}],
 "vars": {"lid_latch": false}}
```

- `robot.base` is `[x, y, yaw, lift]` of the chassis, `q` the seven arm joint angles, `width` the jaw opening in [0, 0.08] m.
- `objects[].model` is an asset directory relative to `{{paths.env}}`. A `fixed` object is welded to the world; any other has a free joint. `joints` sets initial joint values and may be left out.
- `on` (optional) names another object; `pos` and `quat` are then in that object's frame, and the object moves with it: what stands on a counter goes where the counter goes, what hangs on a wall goes with the wall. Without `on` they are in the world frame.
- A body is named `<object>/<part>` and a joint `<object>/<part>`; the robot's names begin with `robot/`.
- An object that stands on or hangs from another is placed `on` it.
- The world holds only what the scene lists. The ground, the walls and the furniture are objects, and at least one object is fixed. An object falling below every fixed object fails the run.
- For indoor tasks, copy `{{paths.code}}/generation/templates/room` to `assets/room`, build it and list it first as a fixed object. Its floor is at z = 0. Set `LENGTH` and `WIDTH` so walls are at least about 2.5 m from the work area for the wide camera. Enable `ceiling` for suspended objects.
- Place functional walls against the room walls or use them in place of a room wall. Mount fixtures `on` their supports. Use a large room for a garage and a ground slab with only necessary walls for outdoor tasks.
- Preserve the natural setting, including installation and support relationships. Adjust the robot pose for access. Keep backgrounds uncluttered.
- An instance of the scene is at rest as drawn (V2): every object stands on its support, nothing penetrates anything by more than 1 mm, fixed objects included, every fixed object touches (within 1 mm) a chain of fixed objects down to the lowest one, and with the robot held still nothing moves from where the scene puts it.
- `bonds` and `vars` may be left out; see `physics.py`.

## `scene.py`

```python
import numpy as np

from physhow.transforms import quat_mul

def draw(rng, scene):
    block = next(entry for entry in scene["objects"] if entry["name"] == "block")
    block["pos"][0] += rng.uniform(-0.05, 0.05)     # ±5 cm along x and y of the table it is on
    block["pos"][1] += rng.uniform(-0.05, 0.05)
    half = rng.uniform(-0.2, 0.2) / 2               # ±0.2 rad about the table's z
    block["quat"] = quat_mul([np.cos(half), 0, 0, np.sin(half)], block["quat"]).tolist()
    return scene
```

- `draw(rng, scene)` takes a `np.random.Generator` and a copy of `scene.json`, and returns one initial state in the same form. It may change poses, joint values and `vars`, and may drop an object's `on` and give its pose in the world. A shift adds to `pos` and a turn multiplies `quat`, both in the frame `pos` is given in. Where nothing varies, `draw` returns `scene`.
- An object whose place the task does not fix varies: furniture by a few centimetres and degrees in the room, an object on its support. Ranges are ones a person finds ordinary (a few cm, 5–15°), set from the gaps between the objects the arm works between. Parts held together by a bond, and an object whose place the task defines (a part already fitted), do not vary apart.
- How the scene varies is the environment's choice. An initial state that physics forms (a heap poured into a container, an object fallen over) is drawn by dropping the objects from random poses and letting them settle: in `draw`, `world = World(instance(scene), physics, root=Path(__file__).parent)` (from `physhow.sim.world`; `physics` is the environment's `physics.py` loaded by `physhow.env.load_module`, or None), `world.stand_still()`, and `world.snapshot()` returns the settled world as an instance, every pose in the world frame.
- The environment is the distribution `draw` gives. `physhow.run` draws one instance per seed: seed `k` calls `draw` on fresh copies of `scene.json` with one `np.random.default_rng(k)`, places the objects parent first and takes the first of up to 20 instances that passes V2; a `draw` that takes no random number is called once. A seed none of whose instances pass fails V2, and a `draw` that raises fails the run. V3 runs on the seed's instance. The same `solution.py` runs on every instance, so it reads where things are from `s`.

## `task.pddl`

```lisp
(define (problem replace_smoke_alarm_battery)
  (:instruction "Replace the battery in the smoke alarm.")
  (:objects table alarm old_battery new_battery)
  (:goal (and (in_bay new_battery alarm) (not (in_bay old_battery alarm)) (lid_closed alarm)))
  (:constraints (always (not (crushed new_battery)))))
```

- `:objects` are object names from `scene.json`.
- An atom is `(<predicate> <object> ...)`, the predicate being the top-level function of that name in `predicates.py`. Formulas join atoms with `and`, `or`, `not` and `imply`.
- `:constraints` is one rule `(always A)`, or several under `and`; A holds in every frame. A rule marks irreversible damage or danger (QUALITY.md, Rules). It may be left out, and most environments have none.
- `;` starts a comment.

The goal and the rules are read at the end of every control frame. The run ends, damaged, at the first frame a rule breaks; it ends, passed, at the frame where the goal has held for 1 s on end with no joint past its stops or off its coupling. Nothing needs to stand still for that.

## `predicates.py`

```python
def lid_closed(s, alarm):
    return s.joint(alarm, "lid") < 0.05

def in_bay(s, battery, alarm):
    return s.site(alarm, "bay").contains(s.collision_vertices(battery)) and not s.pads_on(battery)
```

A predicate is `def <name>(s, *objects) -> bool`, taking as many objects as its atoms in `task.pddl`. It only reads the `State` `s`.

## `physics.py`

```python
VARS = {"cut_length": 0.0, "halves_joined": True}   # initial values; scene.json's vars override them

def step(s, out):
    ...   # read s; write out.body(...) / out.joint(...); change s.vars
```

- `step` runs before every physics step (720 Hz) and reads the state the previous step solved; `s.dt` is the step's length.
- `out.body(body, force, torque=(0, 0, 0), point=None)` applies a world-frame force and torque at `point` (the centre of mass when None). `out.joint(joint, tau)` applies a generalised force along a joint, N·m or N. Both last for this step only.
- `s.vars` is a dict of JSON values that `step` changes in place. Each variable is a physical quantity or state: an amount of gas, a charge, a cut's length, whether a bond holds. A rule that depends on the past reads the quantity the past left behind (the gas collected while a burner was open, the charge left in a capacitor); no variable only records whether something was done.
- `robot.wait(seconds)` calls `step` once with `s.dt = seconds` and discards its forces, so a variable that advances by `s.dt` catches up with the skipped time.
- A bond in `scene.json` welds two bodies while the variable of the same name in `s.vars` is true; that variable must exist. The weld keeps the relative pose the bodies have at the step it turns true and releases when it turns false. Gluing, latching and cutting are bonds.
- A bond with `"kind": "thread"` is a screw thread, kept by the harness with no variable: `{"name": ..., "kind": "thread", "bodies": [<boss>, <part>], "pos": [x, y, z], "axis": [x, y, z], "lead": m_per_rad, "length": m, "friction": N_m, "strip": N}`, `pos` and `axis` in the boss body's frame. `pos` is where the part's origin stands screwed fully home, `axis` points out of the thread, and the mouth lies `length` out from `pos`; the part's origin lies on its own thread axis and its z runs along it. While the thread holds, the part turns about the axis against `friction` and advances `lead` along `axis` per radian it turns about `axis` (negative `lead`: a left-hand thread); its origin is held on the axis and its z along it, and the axial direction is as rigid as a weld. A part held on the axis (within 3 mm and 5°) anywhere between seat (less 1 mm) and mouth is in its thread, unless another part already holds the same thread: the thread has no crests, so a part reaching the mouth is caught there and goes further only by turning. It lets go once the part is turned out more than 1 mm past the mouth, and for good once its axial force averaged over a control frame exceeds `strip` (left out: it never strips). The seat is the asset's contact surface: a part turned down onto it is clamped, and friction keeps the clamp once the turning torque is gone. A part screwed home stands at depth 0; its clamp force moves by newtons with micrometre errors of the solver, so a goal reads the depth, not the force.
- The extension responds to the physical state only: it does not read the robot's commands, does not set poses, and moves things only through forces.

## `solution.py`

```python
from physhow import geom

def solve(robot, s):
    ...   # drive the robot with its commands; s is the read-only State
```

The demonstration changes the world only through the robot's commands and may read the whole State. It is a function of the State: every target, every chassis stand and every path comes from the poses it reads, with no world coordinates, fixed stands or recorded paths. A stand is derived from the furniture or the grasp pose it serves, the same simple way throughout; there is no search over stands, no list of candidate stands and no layer of defensive checks.

A demonstration holds when what comes before it lands a little differently:
- A step that touches, inserts, pulls, presses, turns or lets go reads the measured state as it goes (the part's pose, a joint's value, a contact or a force) and corrects or stops on it. A step run from poses computed once at its start fails as soon as an earlier step leaves something a millimetre off.
- A move between places goes by `geom.plan`; a straight line is for approaching and for contact.
- A grip opening, a fit or a release keeps a few millimetres from what it must not touch, and a reading the demonstration stops on is aimed inside its range, away from the edge.
- It works by the task's mechanism, with margins it chooses: not by a coincidence of the hand's shape (a gap between the finger pads, an edge that only just clears), a posture that only just solves, or a constant tried until the seeds passed. The same seeds pass for the wrong reasons; ask of each step why it works, and make that reason one that holds for any reasonable hand and instance.

Pitfalls of a demonstration that runs on every instance:
- **Whole poses in the object's frame.** A grasp, an approach, an insertion axis and a retreat are poses and directions in the object's frame carried to the world, `T_WG = T_WO · T_OG`; pushing along a fixed world axis fails once the object turns. A chassis stand is derived the same way, from the furniture or from the grasp pose it serves: where the grasp direction follows the object's yaw, so does the stand.
- **Angles.** A stand's yaw is the parent's yaw plus a fixed angle, and every difference of headings is wrapped to (−π, π]. `arctan2` of a direction jumps by 2π near ±π (`arctan2(-0.0, -1)` is −π).
- **The jaw is symmetric.** A grasp closing along +d and one closing along −d hold the object alike, and they differ by half a turn of the last joint. Take the sign whose closing direction is nearer the hand's current one (`s.robot.tcp`); a sign fixed in the object's frame runs joint 7 into its stop once the object turns.
- **Read the grip after gripping.** The object shifts in the hand while it is clamped, pulled out or carried; an insertion aims from `robot.grip_pose` read after the grip, not from the pose planned before it.
- **A release is a state.** After opening, check that the object rests on its support, the fingers are wide enough and no finger still touches it, and that the way back is clear; a thin edge can stay caught on one finger and leave with the hand.
- **IK for the whole sequence.** Choose a grasp posture together with the lift, carry, insertion and retreat that follow it; a posture that solves only at the grasp can strand the arm at a joint limit later. Postures near a joint limit in the nominal scene are the first to fail on other instances.
- **Bounded feedback.** A correction (re-seating a plug, a further push) is triggered by a measured offset and has a maximum size and count; the original approach, grasp, insertion, final push, release and retreat stay.
- **Diagnose at the first divergence.** Compare the planned and the measured tool pose and the object-in-hand pose where the run first departs from the passing instances, in the object's frame, and change one cause at a time. Friction, the controller, collision protection and the judge are not tuned to fix a demonstration.
- **A still nominal scene.** Before `draw` varies anything, hold the robot still in the nominal scene for several seconds and check that every free object stays put; V2's stillness window lets a slowly rolling part through.
- **Ranges by relative gaps.** Two objects varying independently can close the gap the arm works through; set ranges from the spacing between the objects the arm passes between.

## State

A body or joint is named whole (`"alarm/lid"`) or in parts (`s.pose("alarm", "lid")`). An object name alone means its root body in `pose`, `vel` and `site`, and all its bodies in `contacts`, `force`, `pads_on` and `collision_vertices`.

| Reading | Returns |
|---|---|
| `s.t`, `s.dt` | simulation time, s; the physics step, s (the skipped time during a `wait`) |
| `s.vars` | the internal variables |
| `s.pose(body)` | `(pos, quat)` in the world |
| `s.vel(body)` | `(linear, angular)` at the body's origin, world frame |
| `s.joint_travel(joint)` | position for classifying an end-of-travel setting; small overtravel reads as the stop. Use raw `joint` for forces, slip and damage. |
| `s.joint(joint)`, `s.jointvel(joint)` | joint value, rad or m, and its rate |
| `s.contacts(a=None, b=None)` | `Contact(a, b, pos, normal, force, dist)`s with `a` in `a` and `b` in `b`; `normal` points from a to b, `force` is b's force on a, `dist < 0` is penetration; None matches any body |
| `s.force(on, by=None)` | total contact force of `by` on `on`, N |
| `s.thread(bond)` | `Thread(engaged, depth, force, stripped)` of a thread bond: whether it holds the part, how far the part's origin stands out of its seat along `axis` (m), the force the thread bore along `axis` on the part averaged over the last control frame (N, negative pulling it in), whether it has stripped |
| `s.pads_on(obj)` | whether both finger pads touch `obj` |
| `s.collision_vertices(obj_or_body)` | collision piece vertices, world frame, `(n, 3)`; their hull is the collision geometry |
| `s.site(obj, name)` | `Site(pos, quat, half)`; `.contains(points)` is whether one point or all of `(n, 3)` lie in the box |
| `s.robot` | `Robot(q, width, tcp)`: configuration, jaw opening, tool pose |
| `s.model`, `s.data` | Raw MuJoCo objects. Treat them as read-only. |

## The robot

A Franka Panda with the Franka Hand stands on a round telescoping lift in an Omron LD-60–shaped base, a 0.70 m long, 0.50 m wide box that drives holonomically in x, y and yaw. `(x, y)` is the point under the arm's base, which yaw turns about; the base's centre lies 0.20 m behind it. The arm's base is 0.39 m + lift above z = 0, so 0.39–1.39 m. The hand carries at most 2.27 kg.

The configuration `q` has 11 entries, named in `robot.names`: `base_x`, `base_y`, `base_yaw`, `base_lift` (0 to 1.0 m), `joint1` to `joint7`. `robot.groups` splits it into `drive` (x, y, yaw), `posture` (lift) and `arm`. The tool frame (TCP) lies between the fingertips, +z along the approach, +y along the closing direction; the shut fingertips reach 8 mm beyond it.

Commands:

- `robot.move(rows, widths=None, *, force=None)`: each row is one control frame's (1/30 s) 11-entry configuration target, so the number of rows sets the speed. `widths` is the jaw target per row or for all rows (None keeps the current one). The optional `force` sets the jaw force limit in newtons until changed. An external force above 150 N at the tool fires the collision reflex: the remaining rows are dropped and the robot holds for one frame. Returns `{"stopped", "saturated", "q", "tool_error"}`: where the reflex fired, which joints hit their torque limit, the configuration reached, and the tool's distance from the last row's pose.
- `robot.grip(width, force=None)`: moves the jaw to `width` (0 shuts and squeezes) with a force limit of at most 70 N, holding the configuration, then waits until the scene stands still. Returns the same fields plus `width_m` and `squeeze_n`.
- `robot.wait(seconds=None)`: holds the targets until the scene stands still, then skips `seconds` (see `physics.py`).
- Invalid jaw widths and force limits raise `Rejected` before motion begins.
- `robot.q()`, `robot.width()`, `robot.target()` (the last row's configuration), `robot.wrench()` (external force and torque at the tool over the last frame), `robot.fk(q)` (tool pose), `robot.grip_pose(obj)` (a free object's pose in the tool frame), `robot.limits` (lower and upper bounds of `q`).

## Geometry: `physhow.geom`

Nothing here moves the robot or changes the world. A pose is `(pos, quat)`.

| Function | Returns |
|---|---|
| `hand(approach, jaw)` | the tool orientation with +z along `approach` and +y along `jaw` |
| `swing(anchor, axis, angle, pose)` | `pose` turned by `angle` about `axis` through `anchor` |
| `line(a, b, n)` | `n` poses from `a` to `b`, both included |
| `carry(held_in_tool, target)` | the tool pose that puts an object held at `held_in_tool` at `target` |
| `ik(robot, pose, seed=None, free=None)` | a configuration putting the tool at `pose`, moving lift and arm, or only the entries `free` indexes (e.g. `robot.groups["arm"]` holds the lift); None where it does not converge; no collision check |
| `along(robot, poses, seed=None, free=None)` | `ik` of each pose, seeded by the previous one; None where one fails |
| `timed(robot, waypoints)` | `move` rows from `robot.target()` through `waypoints` under the joint speed and acceleration caps |
| `collides(robot, q, width, held=None)` | `{(robot or held body, other body): depth}` at `q`; empty where nothing penetrates |
| `plan(robot, q_goal, width, held=None)` | collision-free waypoints to `q_goal` (RRT-Connect), folding the arm before a base move; None where it fails |

`physhow.transforms` has `quat_mul`, `quat_conj`, `quat_angle`, `quat_to_mat`, `mat_to_quat`, `pose_mul` and `pose_between`.

## Checking your work

```bash
python -m generation.build {{paths.env}}/assets/<model>
python -m generation.inspect {{paths.env}}/assets/<model> [--reference <png>] [--out <dir>]
python -m generation.asset_check {{paths.env}}/assets/<model>
python -m physhow.run {{paths.env}} --seed 0
python -m generation.render {{paths.env}} --scene
python -m physhow.run {{paths.env}} --v1
python -m generation.render {{paths.env}} --stills
```

Inspection reports bounds, masses, V1 errors, joint motion and penetrations. It checks nine positions per independent joint and a 5 × 5 grid for each joint pair. Find the four-view sheet, joint views when applicable and optional comparison in `/tmp/inspect/<model>/` or the specified output directory.

| Check | Criterion |
|---|---|
| V1 | Compare visual and collision surfaces in both directions. Report errors over 1 mm for review. |
| V2 | The scene settles without excessive penetration or displacement. Fixed objects have a chain of supports to the ground. |
| V3 | The goal stays false with the robot idle on the same scene. Replay the demonstration’s time skips and observe the scene until it settles. |
| V4 | The reference solution holds the goal for 30 consecutive control frames without breaking a rule. If the solution returns early, the robot holds its last targets until the judge ends the run or the scene settles with the goal unmet. |

A full run replaces `results/` and runs seeds 0–4 in parallel. In `results/checks.json`, each individual check has `ok`, each seed has `valid` for V2–V4, and the overall `valid` requires all five seeds. `--v1` adds per-asset diagnostics outside the validity decision.

Use `--seed k` to replace only that seed’s results and clear the aggregate report. `--resume` saves and reuses matching command sequences while only `solution.py` changes. After other edits and for final validation, run without `--resume`. Use `--no-video` to skip video encoding.

| Output under `results/<seed>/` | Contents |
|---|---|
| `scene.json` | Initial world poses, joint values and relative asset paths |
| `result.json` | Demonstration `success`, seed `valid`, solution frame count, unmet goals, broken rules and failure details |
| `checks.json` | V2–V4, validity, goal changes at joint limits and `stop_sensitivity` findings |
| `timeline.json`, `episode.hdf5` | Atom spans, rule violations, states and actions through the final hold |
| `log.txt` | Diagnostics and tracebacks |
| `video.mp4`, `cameras.json` | Successful run at 3× speed and camera poses for each control frame |
| `stop.png` | Last renderable state on a failed demonstration |
| `resume.pkl` | Command cache when `--resume` is enabled |

Blender renders two views per inspection. `--scene` uses the sampled scene at the starting pose and writes to `scene/`. `--stills` uses the first recorded frame and writes to `stills/`. Both default to seed 0 and accept `--seed k`.

## Example: a block placed in a marked square

```
/tmp/place_block/
  assets/room/program.py      copied from {{paths.code}}/generation/templates/room, LENGTH = 7.0
  assets/table/program.py
  assets/block/program.py
  scene.json  scene.py  task.pddl  predicates.py  solution.py
```

`assets/table/program.py` draws a blue square on the tabletop and defines the matching goal region.

```python
import generation.author as fa

fa.parameters()
wood = fa.material("wood", (0.55, 0.4, 0.25), 700.0)
paint = fa.material("blue", (0.02, 0.15, 0.8), 1100.0)
top = fa.part("top")
fa.box(top, "slab", (0.8, 1.0, 0.75), wood, at=(0.0, 0.0, 0.375))
x, y, side, height = -0.2, -0.2, 0.12, 0.0004
vertices, faces = fa.box_mesh((side, side, height))
fa.visual(top, fa.mesh_object("square", vertices + [x, y, 0.75 + height / 2], faces, paint))
fa.site(top, "goal", (x, y, 0.8), (1, 0, 0, 0), (side / 2, side / 2, 0.06))
fa.export()
```

`assets/block/program.py`:

```python
import generation.author as fa

fa.parameters()
wood = fa.material("wood", (0.8, 0.6, 0.3), 500.0)
body = fa.part("body")
fa.box(body, "cube", (0.05, 0.05, 0.05), wood)
fa.export()
```

`scene.json`:

```json
{"robot": {"base": [0.0, 0.0, 0.0, 0.3], "q": [0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785], "width": 0.08},
 "objects": [{"name": "room", "model": "assets/room", "pos": [0.4, 0.0, 0.0], "quat": [1, 0, 0, 0], "fixed": true},
             {"name": "table", "model": "assets/table", "pos": [0.75, 0.0, 0.0], "quat": [1, 0, 0, 0], "fixed": true},
             {"name": "block", "model": "assets/block", "on": "table", "pos": [-0.2, 0.2, 0.775], "quat": [1, 0, 0, 0],
              "fixed": false}]}
```

`scene.py` is the one in the `scene.py` section above.

`task.pddl`:

```lisp
(define (problem place_block)
  (:instruction "Put the wooden block in the blue square on the table.")
  (:objects table block)
  (:goal (in_square block table)))
```

`predicates.py`:

```python
def in_square(s, block, table):
    square = s.site(table, "goal")
    return square.contains(s.collision_vertices(block)) and not s.pads_on(block)
```

`solution.py`:

```python
import numpy as np

from physhow import geom
from physhow.transforms import pose_mul, quat_to_mat

STAND = (np.array([-0.75, 0.0, 0.0]), np.array([1.0, 0.0, 0.0, 0.0]))   # the chassis in the table's frame


def need(found, what):
    """`found`; None (no IK or no path) ends `solve` with `what` in the log."""
    if found is None:
        raise RuntimeError(f"no solution for {what}")
    return found


def stand(s):
    """The chassis (x, y, yaw) facing the table, carried with it."""
    pos, quat = pose_mul(s.pose("table"), STAND)
    frame = quat_to_mat(quat)
    return pos[0], pos[1], np.arctan2(frame[1, 0], frame[0, 0])


def go(robot, s, pose, width):
    """Plan a collision-free path to `pose` with the chassis at the stand and run it."""
    seed = robot.q()
    seed[robot.groups["drive"]] = stand(s)
    q = need(geom.ik(robot, pose, seed), "the tool pose")
    robot.move(geom.timed(robot, need(geom.plan(robot, q, width), "the path")), width)


def straight(robot, start, end, frames=30):
    """Move the tool in a straight line."""
    robot.move(geom.timed(robot, need(geom.along(robot, geom.line(start, end, frames)), "the line")))


def solve(robot, s):
    pos, quat = s.pose("block")
    jaw = quat_to_mat(quat)[:, 1]
    jaw = jaw if jaw @ quat_to_mat(s.robot.tcp[1])[:, 1] > 0 else -jaw     # the side nearer the hand's: the jaw is symmetric
    down = geom.hand((0, 0, -1), jaw)     # fingertips down, closing along the block's y
    grasp, lift = (pos, down), (pos + [0, 0, 0.12], down)
    go(robot, s, lift, 0.08)
    straight(robot, lift, grasp)
    robot.grip(0.0)

    square = s.site("table", "goal")
    put = (np.array([*square.pos[:2], pos[2] + 0.002]), down)
    over = (put[0] + [0, 0, 0.12], down)
    straight(robot, grasp, lift)
    straight(robot, lift, over, 60)
    straight(robot, over, put)
    robot.grip(0.08)
    if s.contacts("block", "robot") or not s.contacts("block", "table"):
        raise RuntimeError("the block is not resting on the table, free of the fingers")
    straight(robot, put, over)
```

```bash
python -m generation.build /tmp/place_block/assets/room /tmp/place_block/assets/table /tmp/place_block/assets/block
python -m physhow.run /tmp/place_block --v1
```

Check that `results/checks.json` reports `valid: true` and review the V1 measurements.

# What Makes a Good Environment

Compare the environment with the request, source images and simulation results. All five seeds must pass V2–V4. Review the physical mechanisms and visual details below even when the checks pass.

## Task

`:goal` in `task.pddl` says what the request's method achieves, and nothing else.

- Every atom of `:goal` holds in the end state the request's last step leaves.
- For each respect the request cares about (the part fully inserted, the lid shut, the right object moved), a state that differs from that end state only in that respect fails some atom of `:goal`.
- `:goal` describes only the end state. A step whose effect a later step undoes or covers (opening a lid that is closed again) leaves no atom of its own.
- An atom reads what the end state is, not how still it is (the judge already requires the goal to hold for 1 s on end), and claims nothing about an object keeping its starting state.
- Every step of the request that changes the physical state is accounted for by an atom of `:goal` or by the assets and physics: a step the request does first is needed because the mechanism blocks the later one without it (the new battery cannot enter the bay while the old one is in it), and the way the request does a step is needed because another way fails in physics (a block pulled out fast topples the tower). A step with no physical result (listening for a beep, reading a date) is left out.
- When the request leaves an object resting by itself, the atom about that object fails while the gripper still holds it.
- Thresholds in `predicates.py` separate done from not done the way the request does: a lid within a few degrees of shut is closed, a lid open by a finger's width is not. None is tighter than the judge's own tolerances: 2° on a hinge, 2 mm on a slide, 5 mm and 5° on a pose.
- A setting reached by turning or pushing a part to the end of its travel (a dial turned all the way to slow) has a band that contains that joint's stop. For these settings check both directions: an inserted plug stays seated under slight compression of its stop and becomes unseated when withdrawn. Use the same reading in the predicate and in any physics switch. Stops and band edges are round numbers.
- `scene.json` starts where the request starts: every object the steps use is present, in the state the first step finds it in.

## Rules

The agent evaluated in an environment sees only its camera images and its own body's sensing, and observes and explores the way a person does. It is not told `:constraints`; a run that breaks a rule ends there, damaged. Rules are few, and most environments have none.

- A rule marks damage or danger that is irreversible in the real world: a fragile object dropped and broken, an electric shock, a short circuit, gas set alight, a part bent or snapped, a cut from a blade.
- It breaks only where the real thing would be damaged. Its predicate reads the quantity that does the damage (the height a glass falls from, the force on a slide) with a threshold physics supports, loose rather than strict, and no stand-in measure.
- `always` is the only rule, with `imply`, `and`, `or` and `not` inside it. A danger that depends on the state at the moment of an action is `(always (imply <the action under way> <the safe state that must hold now>))`, such as `(always (imply (blade_on_cable cutter cable) (unplugged lamp)))`. A danger that depends on the past reads a physical quantity `physics.py` keeps (the gas collected while a burner was open, the charge left in a capacitor).
- None of these is a rule: a required order of steps; touching something harmless; holding an object at a preferred place; forbidding a second try; requiring a check once done; a step physics already forces; a way of doing a step whose consequence physics already gives.
- A limit of force or travel is the asset's: a joint stop, a solid bottom, joint friction (a lid too tight to turn, a grip that slips), damping. Each stop holds against the robot's 150 N. A rule does not cap the robot's force; a rule about force names the force at which the part really breaks.

## Instruction

`:instruction` is one sentence a person would say to someone doing the job for them.

- It asks for the request's result, in words a person uses: "Replace the battery in the smoke alarm."
- It contains no predicate, object, link, joint, site, variable or file name, no coordinates, and no number the request does not state.
- Every result `:goal` checks is either asked for in the sentence or is part of doing the job the way the request describes it (closing the lid after changing the battery).
- Every result the sentence asks for is checked by `:goal`.
- A state the sentence takes as a starting point agrees with `scene.json`: a valve that starts open is not turned "back on".

## Identifiable objects

Every object named in `:goal` can be picked out from the instruction and the picture alone.

- Reading the instruction and looking at the still of the scene at rest, a person can point to each object named in `:goal` without `scene.json` or `task.pddl`.
- Two objects of one kind that `:goal` treats differently differ visibly or by where they are, and the instruction or the request ties that difference to their role (the old battery is the one in the bay).
- Objects of one kind and one look that the instruction does not tell apart are interchangeable: `:goal` holds whichever of them the robot uses.

## Physics extensions

`physics.py` stands in for a phenomenon that rigid bodies, joints, joint springs, joint friction and contact cannot produce. Hinges, drawers, stacking and friction grips are built in the assets.

- It reads only the state `s`, which holds no robot command. The robot affects it only through the physical state it produces.
- It changes the world only through `out.body`, `out.joint` and `s.vars`.
- Each variable in `s.vars` is a physical quantity or state (an amount of gas, a charge, a temperature, whether a bond holds); none only records whether the robot has done something.
- It behaves roughly the way the real phenomenon does: it responds to what the robot actually does to the objects, so the goal comes about because of the robot's actions (glue sets once the robot has pressed the parts together). Approximations are fine.

## Assets

The setting should be recognizable as a natural place for this activity. Preserve where objects are installed and supported; a convincing background alone does not make a detached fixture faithful to its task.

Every object, including the floor, the walls and the furniture, reads as its kind and plays its role in the task.

- A person shown a still names each object's kind correctly without the scene file. A flat single-colour block does not read as the product it stands in for.
- Sizes are consistent with each other, with the furniture and with the robot, so each step of the request means what it says: a battery fits its bay, a cup is smaller than the kettle that fills it. Read the dimensions in `assets/*/program.py`, or in `assets/*/model.json` and the meshes where an asset has no program; compare sizes against each other and against the robot in the stills.
- Parts the request handles (lids, buttons, handles, bays, caps) exist as separate parts where objects of that kind have them, sit where they sit on such objects, and move the way they move on them: hinge or slide, over a range that lets each step of the request be done, stopping and resisting where the real part stops and resists.
- Check each object's total mass in the compiled MuJoCo model against the real product, including its contents. A full pot or toolbox should resist a light push.
- Colour and surface tell each object's kind and each part the request names apart from the rest: a lid differs from its body, a button from its panel. Markings the task depends on (labels, scale marks, polarity signs) are present.
- The scene stands in the template room, or on a ground slab with only the walls it needs for an outdoor task, as ENV.md's `scene.json` section sets it, and objects stand on the furniture the request implies (a counter, a desk, a shelf), each placed `on` it.
- What the robot sees is what it touches: no gap between visual and collision geometry shows in the pictures, such as fingers sinking into a visible surface or an object resting on air. The size of each asset's gap is in `v1` of `checks.json`.

## Distribution

`scene.py` draws a distribution of initial states from the nominal scene in `scene.json`, and `solution.py` works from any of them (ENV.md, `scene.json`, `scene.py` and `solution.py`).

- `draw` varies every object whose place the task does not fix: furniture in the room, objects on their support. The ranges are ordinary for the scene (a few cm, 5–15°), set from the gaps the arm works between; an object `draw` leaves in place or moves too little to matter keeps the scene fixed.
- An initial state that physics forms (a heap poured into a container, an object fallen over) is drawn by dropping the objects from random poses in `draw` and letting them settle.
- Parts held by a bond and objects whose place the task defines do not vary apart.
- Every target, chassis stand and path in `solution.py` comes from poses it reads from the State. A world-coordinate constant, a fixed stand or a recorded path is a fault.
- Each stand is derived from the furniture or the grasp pose it serves, the same simple way throughout. A search over stands, a list of candidate stands or layers of defensive checks is a fault.

## Demonstration

`solution.py` does the job the way the request does it, and `video.mp4` shows only what a real robot could do.

- Each change to an object that `:goal` reads happens while the robot, or something it holds or pushes, is in contact with that object, or follows from a mechanism the robot set going (a released spring, an object the robot let go falling where the request drops it). Find in `timeline.json` the frame from which each goal atom holds, and see the cause in `video.mp4` at that frame.
- It uses the tools the request uses and performs each step with the action the request describes: pressing, turning, sliding, cutting.
- No object passes through another, jumps, spins up or shakes; a held object stays between the finger pads; nothing is knocked over or flung unless the request does so.
- It works with room to spare, as a person would, never at the edge of what the robot or the parts allow: each arm joint stays at least 0.15 rad inside `robot.limits`, the base parks with each target well within reach, objects are grasped near their centre of mass, a part enters a hole with clearance it finds without an exact pose, and `saturated` joints appear only where pressing or turning hard is the step.
- `robot.wait(seconds)` skips only time the request spends waiting (glue setting, paint drying), and `seconds` is roughly the duration the request gives, or the time the real process takes when it gives none.

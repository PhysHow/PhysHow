---
name: simulation-pitfalls
description: Use when setting an asset's joints, masses, springs, damping, joint friction, contact friction, collision pieces of moving parts and the clearance of fits, when writing a spring, damper or friction in physics.py, when reviewing an environment's assets, and whenever a run shows a part creeping, oscillating, blowing up, sagging, jamming, wedging or deflecting at random. States the few properties of MuJoCo at 720 Hz that these follow from: near-rigid constraints whose stiffness scales with the mass they move, freedoms that need inertia, and friction that is what the asset writes; and which of these the build or the harness already handles.
---

# Simulation pitfalls

Every scene steps at 720 Hz (`dt` = 1/720 s) with MuJoCo's implicitfast integrator and elliptic friction cones. Nothing is tuned per asset after the build, so the numbers in the asset and in `physics.py` simulate as written. A part that jams, creeps, jolts or blows up is almost always a model that breaks one of the three properties below, not a solver to tune around: find which, and fix the model. Each principle gives the rule, why MuJoCo behaves so, and the cases that showed it.

## 1. Every constraint is near rigid, and as stiff as the mass it moves

Every contact, joint stop, Mimic coupling and bond corrects its error over two steps (`SOLREF`, `physhow/constants.py`). Its stiffness in N/m is therefore proportional to the mass it moves, and each contact row is set as if it carried the load alone.

**One holder per direction.** Give each direction of a part one thing that holds it. Where two near-rigid constraints hold the same direction, any disagreement between them is settled with large forces: the part jams, wedges or jolts.
- A part held by its joints does not also collide with the surface they hold it on: exclude that pair. Across a joint no collision pieces overlap at rest or over the travel (parts-and-joints, "Contact without interpenetration").
- A Mimic-driven part presses on something only through a sprung slide whose stiffness gives the real force at the end of the drive.
- A fit the robot assembles (a key in its slot, a plug in its socket, a pin in its hole) has about 0.5 mm of clearance a side or more in its collision pieces, more than the hand's pose error, and a lead-in at its mouth; the visual may stay tighter within V1's 1 mm. The same holds for the Panda's fingertips: each carries two columns of pads 1.5 mm proud with a 5 mm slot between them, so an edge the fingertips close on is at least about 1 mm away from 5 mm thick.
- Cases: a wooden instrument bridge held by joints while also colliding with the top plate rocked until that pair was excluded; Mimic-coupled brake pads jammed an adjustment knob with 440 N on the rim; a keyed shaft jammed at 0.15 mm clearance per side, cable plugs at 0.3 mm with no lead-in, and 5 mm filter fins caught in the gripper's 5 mm pad slot.
- Harness: contacts that neither body can move along, and contacts between the two bodies of an active bond, are freed before each solve. The build rejects a Mimic follower whose own `range` does not contain `offset + multiplier ×` the leader's range by the joint tolerance.

**Load-bearing parts are heavy enough, and touch with one piece per face.** A small moving part that bears load at a stop or a contact (a snap tab, a latch, a clip's lever, a cable link) gets the mass of its real material, steel at 7850 kg/m³ where it is spring steel, or a declared inertia; its look and size stay. A light moving part has one collision piece per face that touches something; relief, icons and facets coplanar or concentric with that face are visual only (blender-forms, the relief rule).
- Why: a stop on a light part gives way under a push a heavy one barely feels, and n pieces touching together make n rows, n times stiffer, which on a light sprung part outruns 720 Hz.
- Cases: 2.8 g plastic snap tabs flapped past their stops; a 0.56 g power button oscillated on a dozen contacts from raised icon pieces; a 6.7 g clip lever whose jaw groove was built from eight strips that all touched the jack was pushed open by a 1 N tug on the cable.

## 2. Every declared freedom needs inertia that 720 Hz resolves

**Only real freedoms.** Declare a joint only where the real part moves at the asset's scale. A slender part (cable, cord, rope, tube) bends at its hinges and does not twist about its own length; a plug on a stiff lead does not roll; two axes at one place are two joints on the same body, with no geometry-less body between them. A direction that is rigid in the real part (a thread's axis and radius, a bayonet's lugs) is a joint, a stop or a bond, not a spring, which yields F / k under every load; a screw thread on a free part is a thread bond (ENV.md, `physics.py`), whose catch, run-out, turning friction and stripping the harness keeps.
- Why: a freedom the real part lacks usually moves almost no inertia (a twist about a 1.8 mm cable link: 5e-10 kg·m²), so ordinary forces divided by it spin it up far beyond what 720 Hz resolves, or let it slip where the real part would hold.
- Cases: test leads with a twist hinge per link and 1e-6 kg connector bodies blew up (`BADQACC`) and ran cleanly once rebuilt with bend hinges only; stiff cable plugs rolled freely about their leads; cover screws modelled with a spring instead of a thread bond sank 0.9 mm under a screwdriver's push.

**Springs against inertia.** Keep each spring's ω·dt well below 2, with ω = √(k / I) and I the inertia (a slide's mass) of what it moves; for a light link that must stay stiff, raise I by density or a declared inertia.
- Why: MuJoCo integrates joint stiffness explicitly, so an undamped spring goes unstable at ω·dt = 2. Joint `damping` is implicit and widens the bound to (ω·dt)² < 4 + 2·dt·b / I. A spring-damper written in `physics.py` is explicit in both terms and needs (ω·dt)² + 2·dt·b / I < 4.
- Cases: a pushrod spring blew up at ω·dt = 2.0 and held at 1.88; cable gimbal links stabilized once their declared inertia was raised from 2e-9 to 3e-6 kg·m².
- Harness: for joint `stiffness`, the harness raises the joint's armature until ω·dt ≤ 1 (`SPRING_STEP`). A spring in `physics.py` is not covered.

## 3. Friction is what the asset writes

**Contact friction.** Give both pieces of every pair that slides, rolls or is pushed past the other (rollers in a track, a cell past its contacts, a socket over a bolt head, a ball on a lane) the real pair's friction with `material(..., friction=...)`.
- Why: a collision piece without a material friction has 1.0, a contact takes the larger of its two pieces' values, and the elliptic cone at impratio 100 does not slip below μ·N. At 1.0 a fit pressed sideways binds, and a push meets a drag as large as itself, so the sideways remainder of two large forces decides where the part goes.
- Cases: track rollers, battery cells in a compartment and a socket over a bolt head jammed at friction 1.0 and ran cleanly at 0.02–0.3; a ball left the hand up to 1° off its aim at 1.0 and within 0.35° at 0.3.

**Dry joint friction holds no standing load alone.** Hold a standing load (gravity on a part, a spring's preload, a cable's pull) with a stop, a contact or a detent, and give joint `friction` a margin of several times over any load it carries alone.
- Why: MuJoCo's dry friction is a soft constraint that yields at (1 − mjMAXIMP)·dt·load / inertia, so a part held by friction alone creeps, the faster the lighter it is.
- Cases: parked cable plugs crept 1–3 cm within seconds, and a 36 kg door leaf sank at 0.01 rad/s on its hinge screws before adding the harness armature below.
- Harness: each friction-held hinge and slide, a thread bond's `friction` included, gets an armature under which a load equal to its friction moves it at most half the joint tolerance in STABLE_SECONDS. It then reads still in V2 and V3, but the creep adds up over a run. Friction written in `physics.py` gets none.

---
name: parts-and-joints
description: Use when an asset has two or more parts or any Hinge or Slide joint. Covers splitting an object into parts with fa.part, where fixed detail goes, which part pairs collide and when to fa.exclude one, flush contact without interpenetration, joint axis, anchor and range (which way positive travel moves a part), which point of the travel the part rests at, Mimic couplings, and checking clearance over the whole travel with a MuJoCo sweep and V2. Read it before writing a multi-part asset program and whenever V2 reports a joint drifting, a joint past its stops or an object moving.
license: Apache-2.0
metadata:
  source: "adapted from 3DCodeVerse (Apache-2.0)"
---

# Parts and joints

An asset is a tree of parts. Each part is one rigid body: the root sits at the asset's origin, and every other part hangs on its parent by a `Hinge`, a `Slide`, or a weld (`joint=None`, frame at `at`). This sheet covers how to split an object into parts, where joints go, and how to check that parts meet without passing through each other at rest and over the whole travel.

## The part tree

| Rule | Reason |
|---|---|
| Make one part per piece that moves relative to its neighbour, or that the task reads as a body. | Every other piece is a shape on the part it belongs to. |
| Fixed detail (knob, handle, hinge barrel, rim, foot, runner) is another shape call on the part it moves with. | A knob put on the body instead of the door stays behind when the door swings. |
| Shapes of one part may touch or sink into each other. | They never collide with each other, and V1 measures the visible surface only: a knob box sunk 2 mm into a door passes V1 at 0 mm. |
| A jointed part's frame origin is its joint's `anchor`, given in the parent's frame; draw its shapes relative to that anchor. | Every part frame keeps the asset's axes. `fa.bounds(part)` reports a part's visuals in its own frame. |
| A welded part's frame is at `at` in the parent's frame. | Use a welded part only when a separate frame or body name is needed. |
| A part's name is also its joint's name. | `scene.json` `joints`, `s.joint(obj, "<part>")` and `Mimic(joint)` refer to it. |

## Which pairs collide

| Pair | Collides |
|---|---|
| Two parts with a Hinge or Slide anywhere on the path between them: parent and child, siblings, a door and a part welded to the body | yes |
| Parts joined only by welds | never: a weld chain is one body for contact, so a welded shelf sunk 5 mm into the carcass walls makes no contact |
| A pair given to `fa.exclude(a, b)` | never, anywhere in the travel |
| Parts of two different objects | yes; V2 fails an overlap deeper than `GEOM_TOL` (1 mm, `physhow/constants.py`) |

Call `fa.exclude(a, b)` for the two parts that meet at the hinge itself: a knuckle around a pin, a barrel in its socket, a leaf edge that turns inside a rebate of its frame. Their collision pieces touch or overlap at the pivot through the whole travel, and that contact fights the joint.

After an exclude, the joint's `range` is the only thing that stops the pair. Set the closing end of the range exactly where their closed contact would have been.

Leave a pair colliding when its parts meet only at an end of the travel (a door against the carcass front, a drawer against its back stop, two doors meeting in the middle): that contact is a stop and a support.

## Contact without interpenetration

Two collision pieces are in contact at distance 0. Across a joint inside one asset, any overlap at rest throws the part: on a lid hinged to a carcass, a 0.5 mm overlap with the rim kicked the lid to its upper stop and a 3 mm overlap drove it past its stops, and V2 failed both. The same lid hanging on its range end 2 mm above the rim passed V2.

| Where | Target |
|---|---|
| Two parts across a joint, at rest | flush (distance 0) or a gap; no overlap |
| Two parts across a joint, anywhere in the travel | no penetration at any swept pose |
| Shapes inside one part | free to touch or overlap |
| Two objects in the scene, at the start | overlap at most `GEOM_TOL` (1 mm) |

Compute each mating coordinate from the neighbour's dimensions (the carcass front plane, the rim height) instead of typing a second literal, so the faces stay flush when a dimension changes.

## Axis, anchor, range

`Hinge(axis, anchor, range)` turns the part by the right-hand rule about `axis` through `anchor`: positive travel moves a point `p` of the part along `axis × (p − anchor)`. `Slide(axis, anchor, range)` moves the part along `axis` for positive travel. Range is in rad for a hinge and m for a slide.

| Choice | Rule |
|---|---|
| Axis sign | Compute `axis × (centroid − anchor)` before writing the axis and pick the sign that makes positive travel open. Front at −y: a door hinged on its left edge opens with axis `(0, 0, −1)`, its mirror on the right with `(0, 0, 1)`; a lid hinged on its back edge opens upward with `(−1, 0, 0)`. |
| Wrong direction | Negate `axis`. Never swap or negate `range` to compensate. |
| Anchor | A point on the physical hinge line: the leaf edge that lies on the outer corner of the face it closes against. An anchor inside the leaf swings its back edge into the neighbour: a 20 mm thick lid hinged 10 mm inside its back edge and 10 mm above its underside cut up to 4 mm into the back wall over its travel; hinged on its outer back-bottom edge it cleared the whole 0–1.8 rad. |
| Range | `(low, high)` with `low < high`, containing 0; `None` for a part that turns without end (a wheel, a spinning knob). |
| Drawn pose | The program draws every joint at 0. Draw closed things closed, so 0 is the closing end of the range. |

## Rest: which point of the travel

V2 requires the scene to stand still as written: each joint stays within 2° (hinge) or 2 mm (slide) of the value the scene's instance gives it (`joints` as `scene.py`'s `draw` sets them), 0 when it gives none. A joint stays only where something holds it:

| Holder | Example |
|---|---|
| a range end that gravity pushes the part against | a closed lid at `low = 0` |
| contact with another part | a door closed flush on the carcass front |
| no gravity load along the joint | a door on a vertical axis at any angle, a drawer on a horizontal slide |
| dry joint `friction` above the gravity torque at that value | a 1.44 kg lid opened to 1.0 rad (gravity torque about 1.1 N·m) fell shut with `friction=0` and stood with `friction=2.0` |

## Mimic

`Mimic(joint, multiplier, offset)` on a follower's Hinge or Slide ties `follower = offset + multiplier × leader` by an equality constraint. Use it for a mechanism driven by one input: double doors, scissor links, meshing gears (multiplier `−teeth_driver / teeth_follower` for parallel axes of the same sign).

| Rule | Reason |
|---|---|
| The leader is a moving joint of the same asset; chains are allowed, cycles are not. | The build rejects a leader that is no moving joint. |
| The follower's `range` contains `offset + multiplier ×` the leader's `range`. | Both ranges are stops; a leader driven past the follower's stop slips the coupling, which the judge reports as a joint off its coupling. The build rejects a follower range exceeded by more than the joint tolerance (2° or 2 mm). |
| Choose the follower's axis so that the multiplier sign gives the intended motion. | Mirrored doors with mirrored axes take multiplier 1. |
| Keep `offset` 0. | The drawn pose is every joint at 0; a nonzero offset displaces the follower from where it is drawn. |
| `scene.json` `joints` may set any joint of a coupling. | The others take their coupled values. |

## Checking

1. `python -m generation.build <asset dir>`, then `python -m generation.asset_check <asset dir>`.
2. `python -m generation.inspect <asset dir>` sweeps each moving joint and each pair of joints over their ranges, lists the penetrating contacts, and prints which way positive travel moves each part; `references/sweep.md` reads its output.
3. Place the asset in a scene and run `python -m physhow.run <env>`; `results/checks.json` `seeds.<seed>.v2.said` names what moves. `references/sweep.md` maps each V2 message to its cause.
